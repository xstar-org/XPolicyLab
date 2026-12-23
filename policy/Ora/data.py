"""Build an index of XPolicyLab training demonstrations and teacher-forced turns."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from XPolicyLab.utils.process_data import decode_image_bit

from .action_adapter import ARMS, CAMERAS, encode, targets

KEYS = tuple(f"{arm}_ee_{k}" for arm in ARMS for k in ("pose", "joint_state"))


def index(root, output, limit=None):
    records = []
    for file in sorted(root.rglob("episode_*.hdf5")):
        if limit is not None and len(records) >= limit:
            break
        with h5py.File(file, "r") as f:
            n = len(f["state/left_ee_poses"])
            if n < 6:
                continue
            for name in [f"state/{key}s" for key in KEYS] + [
                f"vision/{key}/colors" for key in CAMERAS.values()
            ]:
                if len(f[name]) != n:
                    raise ValueError(f"Misaligned trajectory {file} {name}")
            if not f["instruction"][()]:
                raise ValueError(f"No instruction in {file}")
            records.append(
                {
                    "file": str(file.resolve()),
                    "frames": n,
                    "hz": int(f["additional_info/frequency"][()]),
                }
            )
    if not records:
        raise ValueError(f"No valid X5 training episodes under {root}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2))
    print(f"Indexed {len(records)} episodes in {output}")


def example(fmt, f, start, turns):
    # Keep the simulator's native 25 Hz step indexing. Each decision predicts
    # five achieved poses relative to the same observation-time anchor.
    n = turns * fmt.steps + 1
    states = {key: f[f"state/{key}s"][start : start + n] for key in KEYS}
    if any(len(x) != n for x in states.values()):
        raise ValueError("Window crosses an episode boundary")

    def state(i):
        return {key: val[i] for key, val in states.items()}

    def read_rgb(key, t):
        return decode_image_bit(f[f"vision/{key}/colors"][start + t])

    return encode_window(fmt, turns, state, read_rgb, f["instruction"][()])


def encode_window(fmt, turns, state, read_rgb, text):
    """Teacher-force a contiguous window from an RGB and measured-state source."""
    n = turns * fmt.steps + 1
    ids, types, pixels, grids, labels, indices = [], [], [], [], [], []
    cursor = 0
    for t in range(0, n - 1, fmt.steps):
        vision = {key: {"color": read_rgb(key, t)} for key in CAMERAS.values()}
        anchor, inputs = fmt.turn(
            {"state": state(t), "vision": vision, "instruction": text}, t == 0
        )
        future = np.stack([encode(state(t + j + 1)) for j in range(fmt.steps)])
        motion = (targets(anchor, future) - fmt.offset) / fmt.scale
        normalized = np.clip(motion, -4, 4)
        with torch.no_grad():
            local = fmt.codec.encode_policy_tokens(
                torch.from_numpy(normalized).unsqueeze(0)
            ).long()
        tokens = local + fmt.start
        tail = torch.cat([tokens, torch.tensor([fmt.end])], dim=1)
        ids.extend([inputs.input_ids, tail])
        types.extend([inputs.mm_token_type_ids, torch.zeros_like(tail)])
        pixels.append(inputs.pixel_values)
        grids.append(inputs.image_grid_thw)
        cursor += inputs.input_ids.shape[1]
        indices.extend(range(cursor - 1, cursor - 1 + fmt.steps))
        cursor += tail.shape[1]
        labels.append(local)
    return {
        "input_ids": torch.cat(ids, 1),
        "mm_token_type_ids": torch.cat(types, 1),
        "pixel_values": torch.cat(pixels),
        "image_grid_thw": torch.cat(grids),
        "logits_to_keep": torch.tensor(indices),
    }, torch.cat(labels, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    index(args.root, args.output, args.limit)
