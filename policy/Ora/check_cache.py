"""CPU regression for the hybrid cache using the real processor and a tiny random Qwen."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

from .action_adapter import CAMERAS, decode
from .obs_adapter import Format
from .streaming import Stream, sample


def tiny(root):
    torch.manual_seed(6)
    cfg = Qwen3_5Config.from_pretrained(root)
    t = cfg.text_config
    t.hidden_size = 32
    t.intermediate_size = 64
    t.num_hidden_layers = 2
    t.layer_types = ["linear_attention", "full_attention"]
    t.num_attention_heads = 2
    t.num_key_value_heads = 1
    t.head_dim = 16
    t.linear_num_key_heads = t.linear_num_value_heads = 2
    t.linear_key_head_dim = t.linear_value_head_dim = 16
    t.rope_parameters.update(partial_rotary_factor=1.0, mrope_section=[2, 3, 3])
    v = cfg.vision_config
    v.hidden_size = v.out_hidden_size = 32
    v.intermediate_size = 64
    v.depth = 1
    v.num_heads = 2
    return Qwen3_5ForConditionalGeneration(cfg).float().eval()


@torch.inference_mode()
def verify(root):
    model = tiny(root)
    fmt = Format(root)
    rng = np.random.default_rng(6)
    state = {}
    for side in ["left", "right"]:
        state[side + "_ee_pose"] = [0.5, 0.2, 0.9, 1, 0, 0, 0]
        state[side + "_ee_joint_state"] = [0.3]
    streams = [Stream("pick"), Stream("place")]
    # Independent full replays include the chosen actions and the assistant delimiter.
    history = [([], [], [], []) for _ in streams]
    for i in range(3):
        for s, (ids, types, pixels, grids) in zip(streams, history):
            vision = {
                k: {"color": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)}
                for k in CAMERAS.values()
            }
            anchor, b = fmt.turn(
                {"state": state, "vision": vision, "instruction": s.instruction}, i == 0
            )
            tokens = sample(model, s, b, fmt)
            assert len(decode(anchor, fmt.actions(tokens))) == fmt.steps
            ids.append(b.input_ids)
            types.append(b.mm_token_type_ids)
            pixels.append(b.pixel_values)
            grids.append(b.image_grid_thw)
            all_ids = torch.cat([*ids, tokens[:, :-1]], 1)
            token_types = torch.cat([*types, torch.zeros_like(tokens[:, :-1])], 1)
            assert all_ids.shape[1] == s.length == s.cache.get_seq_length()
            output = model(
                input_ids=all_ids,
                pixel_values=torch.cat(pixels),
                image_grid_thw=torch.cat(grids),
                mm_token_type_ids=token_types,
                logits_to_keep=fmt.steps,
                use_cache=False,
            )
            expected = (
                output.logits[:, :, fmt.start : fmt.start + fmt.size].argmax(-1)
                + fmt.start
            )
            torch.testing.assert_close(tokens, expected)
            ids.append(torch.cat([tokens, torch.tensor([fmt.end])], 1))
            types.append(torch.zeros_like(ids[-1]))
    assert streams[0].cache is not streams[1].cache
    print("Both interleaved caches matched full replay on every turn.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    verify(parser.parse_args().checkpoint)
