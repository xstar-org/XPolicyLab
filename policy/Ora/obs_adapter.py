"""Ora direct_action_v1 input framing, normalization and frozen FSQ codec."""

import hashlib
import json

import numpy as np
from PIL import Image

from .action_adapter import CAMERAS, encode


def instruction(obs):
    value = obs.get("instruction", obs.get("instructions", obs.get("task_instruction")))
    if value is None or not np.size(value):
        raise ValueError("Missing task instruction")
    text = np.asarray(value).reshape(-1)[0]
    if isinstance(text, bytes):
        text = text.decode()
    if not str(text).strip():
        raise ValueError("Empty task instruction")
    return str(text)


class Format:
    def __init__(self, root):
        from fsq import load_fsq_codec
        from transformers import AutoProcessor

        cfg = json.loads((root / "action_config.json").read_text())
        layout = cfg["token_layout"]
        self.start = layout["action_token_offset"]
        self.size = layout["action_token_count"]
        self.steps = cfg["action_horizon"]
        tok = cfg["action_tokenizer"]
        if (
            cfg["action_protocol"] != "direct_action_v1"
            or self.steps != 5
            or tok["expected_slot_offsets"] != [0] * self.steps
            or tok["expected_slot_sizes"] != [self.size] * self.steps
        ):
            raise ValueError("Unsupported Ora action schedule")
        path = root / cfg["norm_stats"]["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != cfg["norm_stats"]["sha256"]:
            raise ValueError("Ora statistics checksum mismatch")
        stats = json.loads(path.read_text())[
            "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
        ]
        self.lo, self.hi = [
            np.asarray(stats["state"][k], np.float32) for k in ("q01", "q99")
        ]
        low, high, self.offset, grip = [
            np.asarray(stats["action"][k], np.float32)
            for k in ("q01", "q99", "offset", "gripper_mask")
        ]
        self.scale = np.where(
            grip, 1, np.maximum(abs(low - self.offset), abs(high - self.offset))
        )
        ckpt = cfg["action_tokenizer_checkpoint"]
        self.codec = load_fsq_codec(str(root / ckpt["path"]), ckpt["sha256"]).eval()
        self.processor = AutoProcessor.from_pretrained(root, local_files_only=True)
        self.end = self.processor.tokenizer.encode(
            "<|im_end|>\n", add_special_tokens=False
        )

    def turn(self, obs, opening, trace=None):
        anchor = encode(obs["state"])
        norm = (anchor - self.lo) / (self.hi - self.lo + 1e-6) * 2 - 1
        bins = np.clip(np.digitize(norm, np.linspace(-1, 1, 257)[:-1]) - 1, 0, 255)
        content, images = [], []
        for name, key in CAMERAS.items():
            rgb = np.asarray(obs["vision"][key]["color"])
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(
                    f"Expected uint8 RGB at {key}, got {rgb.dtype} {rgb.shape}"
                )
            images.append(
                Image.fromarray(rgb).resize(
                    (400, 300) if key == "cam_head" else (256, 256)
                )
            )
            content.extend([{"type": "text", "text": name + ": "}, {"type": "image"}])
        content.append(
            {
                "type": "text",
                "text": "State: " + " ".join(f"{x:03}" for x in bins) + ";",
            }
        )
        if opening:
            content.append({"type": "text", "text": instruction(obs)})
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            is_action_generation=True,
        )
        inputs = self.processor(text=[prompt], images=images, return_tensors="pt")
        if trace is not None:
            merge = self.processor.image_processor.merge_size
            trace["images"] = {
                name: int(t * h * w // (merge * merge))
                for name, (t, h, w) in zip(CAMERAS, inputs["image_grid_thw"].tolist())
            }
            trace["state"] = bins.tolist()
        return anchor, inputs

    def actions(self, ids):
        local = ids.detach().cpu() - self.start
        if not ((local >= 0) & (local < self.size)).all():
            raise ValueError("Action token outside codec vocabulary")
        return (
            self.codec.decode_policy_tokens(local)[0].numpy() * self.scale + self.offset
        )
