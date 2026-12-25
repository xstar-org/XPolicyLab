"""Keep BF16 attention history in pinned pages, recurrent state resident per environment."""

import copy
import os
from collections import defaultdict

import torch
from XPolicyLab.policy.Ora.model import Stream, decode, instruction

PAGE = 2048
BUDGET = int(os.getenv("ORA_KV_BUDGET", "140000"))


def split(cache, streams, added):
    for r, s in enumerate(streams):
        if not hasattr(s, "pages"):
            s.pages = []
        s.cache = copy.copy(cache)
        s.cache.layers = []
        for i, layer in enumerate(cache.layers):
            new = copy.copy(layer)
            s.cache.layers.append(new)
            if hasattr(layer, "conv_states"):
                for field in ("conv_states", "recurrent_states"):
                    d = getattr(layer, field)
                    setattr(
                        new,
                        field,
                        {
                            k: None if x is None else x[r : r + 1].clone()
                            for k, x in d.items()
                        },
                    )
            else:
                new.keys = new.values = None
                h, dim = layer.keys.shape[1], layer.keys.shape[-1]
                pos = s.length
                while pos < s.length + added:
                    page, off = divmod(pos, PAGE)
                    if len(s.pages) <= page:
                        s.pages.append({})
                    pages = s.pages[page]
                    if i not in pages:
                        pages[i] = torch.empty(
                            2,
                            PAGE,
                            h,
                            dim,
                            dtype=layer.keys.dtype,
                            device="cpu",
                            pin_memory=layer.keys.is_cuda,
                        )
                    n = min(PAGE - off, s.length + added - pos)
                    a = layer.keys.shape[2] - added + pos - s.length
                    for j, x in enumerate((layer.keys, layer.values)):
                        pages[i][j, off : off + n].copy_(
                            x[r, :, a : a + n].transpose(0, 1).contiguous(),
                            non_blocking=True,
                        )
                    pos += n
    if cache.layers and streams[0].pending is not None and streams[0].pending.is_cuda:
        torch.cuda.current_stream().synchronize()


def join(streams, device):
    length = max(s.length for s in streams)
    if not length:
        return None
    cache = copy.copy(streams[0].cache)
    cache.layers = []
    for i, layer in enumerate(streams[0].cache.layers):
        new = copy.copy(layer)
        cache.layers.append(new)
        if hasattr(layer, "conv_states"):
            for field in ("conv_states", "recurrent_states"):
                setattr(
                    new,
                    field,
                    {
                        k: None
                        if x is None
                        else torch.cat(
                            [getattr(s.cache.layers[i], field)[k] for s in streams]
                        )
                        for k, x in getattr(layer, field).items()
                    },
                )
        else:
            ref = streams[0].pages[0][i]
            for j, field in enumerate(("keys", "values")):
                x = torch.zeros(
                    len(streams), length, *ref.shape[2:], dtype=ref.dtype, device=device
                )
                for r, s in enumerate(streams):
                    for p, pg in enumerate(s.pages):
                        n = min(PAGE, s.length - p * PAGE)
                        a = length - s.length + p * PAGE
                        x[r, a : a + n].copy_(pg[i][j, :n], non_blocking=True)
                setattr(new, field, x.transpose(1, 2))
    return cache


def batches(groups):
    for items in groups.values():
        batch = []
        for item in sorted(items, key=lambda x: x[1].length):
            if batch and (
                len(batch) >= 10 or (len(batch) + 1) * (item[1].length + 512) > BUDGET
            ):
                yield batch
                batch = []
            batch.append(item)
        if batch:
            yield batch


@torch.inference_mode()
def predict(self, ids=None):
    ids = list(self.observations) if ids is None else list(ids)
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= self.observations.keys():
        raise ValueError("invalid batch")
    try:
        return infer(self, ids)
    except Exception:
        self.reset()
        raise


def infer(self, ids):
    f = self.fmt
    groups = defaultdict(list)
    anchors = {}
    for i in ids:
        o = self.observations.pop(i)
        task = instruction(o)
        s = self.streams.get(i)
        if s is None or s.instruction != task:
            s = Stream(task)
        a, b = f.turn(o, not s.turns)
        prefix = s.pending.size(1) if s.turns else 0
        if s.length + prefix + b.input_ids.size(1) + f.steps + len(f.end) > self.limit:
            s = Stream(task)
            a, b = f.turn(o, True)
            if b.input_ids.size(1) + f.steps + len(f.end) > self.limit:
                raise ValueError("context too short")
        anchors[i] = a
        self.streams[i] = s
        groups[bool(s.turns), b.input_ids.size(1), s.length // 4096].append((i, s, b))
    out = {}
    for group in batches(groups):
        streams = [s for i, s, b in group]
        past = max(s.length for s in streams)
        cache = join(streams, self.device)
        pad = (
            torch.tensor([past - s.length for s in streams], device=self.device)[
                :, None
            ]
            if any(s.length != past for s in streams)
            else None
        )
        if hasattr(self, "profile"):
            self.profile(group, past)

        def pack(key):
            return torch.cat([b[key] for i, s, b in group]).to(self.device)

        x = pack("input_ids")
        types = pack("mm_token_type_ids")
        if streams[0].turns:
            pending = torch.cat([s.pending for s in streams])
            x = torch.cat([pending, x], 1)
            types = torch.cat([torch.zeros_like(pending), types], 1)
        grid = pack("image_grid_thw")
        model = self.model
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        pos, delta = base.model.get_rope_index(
            input_ids=x, mm_token_type_ids=types, image_grid_thw=grid
        )
        offsets = torch.tensor([s.position for s in streams], device=x.device).view(
            1, -1, 1
        )
        absolute = torch.arange(x.size(1), device=x.device)[None, None, :] + past
        position = torch.cat([absolute.expand(1, len(group), -1), pos + offsets])
        extra = dict(pixel_values=pack("pixel_values"), image_grid_thw=grid)
        tokens = []
        valid = []
        n = past + x.size(1)
        next_pos = offsets + delta.reshape(1, -1, 1) + x.size(1)
        for j in range(f.steps):
            mask = (
                None
                if pad is None
                else torch.arange(n + j, device=x.device)[None, :] >= pad
            )
            result = model(
                attention_mask=mask,
                input_ids=x,
                position_ids=position,
                use_cache=True,
                past_key_values=cache,
                logits_to_keep=1,
                **extra,
            )
            cache = result.past_key_values
            scores = result.logits[:, -1, f.start : f.start + f.size]
            valid.append(torch.isfinite(scores).all())
            x = scores.argmax(-1, keepdim=True) + f.start
            tokens.append(x)
            extra = {}
            position = torch.cat(
                [torch.full_like(offsets, n + j), (next_pos + j).expand(3, -1, -1)]
            )
        if not torch.stack(valid).all():
            raise FloatingPointError("nonfinite action logits")
        pending = torch.cat([x, x.new_tensor([f.end]).expand(len(group), -1)], 1)
        positions = (next_pos + f.steps - 1).flatten().tolist()
        codes = torch.cat(tokens, 1)
        added = n + f.steps - 1 - past
        split(cache, streams, added)
        codes = codes.cpu()
        del cache, result, scores
        for row, (i, s, b) in enumerate(group):
            s.row = row
            s.width = len(group)
            s.position = positions[row]
            s.pending = pending[row : row + 1]
            s.length += added
            s.turns += 1
            out[i] = codes[row : row + 1]
    self.last_codes = out
    return [decode(anchors[i], f.actions(out[i])) for i in ids]
