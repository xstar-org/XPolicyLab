"""One Qwen hybrid cache per rollout. Never share model-global RoPE deltas."""

from dataclasses import dataclass

import torch


@dataclass
class Stream:
    instruction: str
    cache: object = None
    length: int = 0
    position: int = 0
    pending: object = None
    turns: int = 0


def append(model, stream, ids, *, positions=None, **media):
    """Append one unpadded segment with separate causal and M-RoPE positions."""
    n = ids.shape[1]
    absolute = torch.arange(n, device=ids.device).view(1, 1, n)
    if positions is None:
        positions = absolute.expand(3, 1, n)
    position_ids = torch.cat(
        [absolute + stream.length, positions + stream.position], dim=0
    )
    result = model(
        input_ids=ids,
        position_ids=position_ids,
        use_cache=True,
        past_key_values=stream.cache,
        logits_to_keep=1,
        **media,
    )
    stream.cache = result.past_key_values
    stream.length += n
    return result.logits[:, -1]


def sample(model, stream, inputs, fmt):
    """Fold the final action and assistant delimiter into the next prefill."""
    ids = inputs["input_ids"]
    types = inputs["mm_token_type_ids"]
    if stream.pending is not None:
        ids = torch.cat([stream.pending, ids], dim=1)
        types = torch.cat([torch.zeros_like(stream.pending), types], dim=1)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    positions, delta = base.model.get_rope_index(
        input_ids=ids, mm_token_type_ids=types, image_grid_thw=inputs["image_grid_thw"]
    )
    logits = append(
        model,
        stream,
        ids,
        positions=positions,
        pixel_values=inputs["pixel_values"],
        image_grid_thw=inputs["image_grid_thw"],
    )
    stream.position += ids.shape[1] + int(delta.item())
    tokens = []
    finite = []
    for i in range(fmt.steps):
        if i:
            logits = append(model, stream, tokens[-1])
            stream.position += 1
        scores = logits[:, fmt.start : fmt.start + fmt.size]
        finite.append(torch.isfinite(scores).all())
        tokens.append(scores.argmax(dim=-1, keepdim=True) + fmt.start)
    if not torch.stack(finite).all():
        raise FloatingPointError("Non-finite Ora action logits")
    stream.pending = torch.cat([tokens[-1], ids.new_tensor([fmt.end])], dim=1)
    stream.turns += 1
    return torch.cat(tokens, dim=1)
