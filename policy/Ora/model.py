"""Ora direct-action inference with episode-scoped multimodal history."""

import json
import os
import time
from pathlib import Path

import torch

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from .action_adapter import decode
from .obs_adapter import Format, instruction
from .streaming import Stream, sample


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        from transformers import Qwen3_5ForConditionalGeneration

        self.model_cfg = model_cfg
        env = model_cfg["env_cfg_type"]
        if env != "arx_x5" or model_cfg["action_type"] != "ee":
            raise ValueError("Ora supports arx_x5 ee only")
        dims = get_robot_action_dim_info(env)
        if len(dims["arm_dim"]) != 2 or dims["ee_dim"] != [1, 1]:
            raise ValueError(f"Expected bimanual gripper configuration, got {dims}")
        folder = Path(__file__).resolve().parent
        root = resolve_checkpoint_root(
            model_cfg, folder / "checkpoints", policy_dir=folder
        )
        adapter = model_cfg.get("adapter_path") or os.getenv("ORA_ADAPTER")
        if (root / "adapter_config.json").is_file():
            if adapter:
                raise ValueError("Provide either an adapter checkpoint or adapter_path")
            adapter = root
            recipe = json.loads((root / "recipe.json").read_text())
            root = Path(os.environ.get("ORA_BASE") or recipe["base"])
        self.fmt = Format(root)
        self.device = torch.device(model_cfg.get("device", "cuda:0"))
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            root,
            local_files_only=True,
            device_map={"": self.device},
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).eval()
        self.pin_opening = model_cfg.get("pin_opening", False) is True
        self.limit = int(model_cfg.get("context_tokens", 65536))
        if not 0 < self.limit <= self.model.config.text_config.max_position_embeddings:
            raise ValueError("Invalid Ora context_tokens")
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter).eval()
        self.reset()

    def reset(self):
        self.streams = {}
        self.observations = {}

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        batch = {}
        for obs in obs_list:
            if len(obs_list) > 1 and "env_idx" not in obs:
                raise ValueError("Batch observations require env_idx")
            idx = int(obs.get("env_idx", 0))
            if idx in batch:
                raise ValueError("Duplicate env_idx")
            batch[idx] = obs
        self.observations = batch
        self.streams = {i: s for i, s in self.streams.items() if i in batch}

    def get_action(self):
        if len(self.observations) != 1:
            raise ValueError("Expected one observation")
        return self.get_action_batch()[0]

    def get_action_batch(self, env_idx_list=None):
        # A plain list keeps the standard action-only response. Request
        # decoder metadata explicitly, in the same timed inference call.
        trace = isinstance(env_idx_list, dict) and env_idx_list.get("trace") is True
        if trace:
            env_idx_list = env_idx_list["ids"]
        ids = (
            list(self.observations)
            if env_idx_list is None
            else [int(x) for x in env_idx_list]
        )
        if (
            not ids
            or len(ids) != len(set(ids))
            or not set(ids) <= self.observations.keys()
        ):
            raise ValueError("Invalid active environment list")
        try:
            if trace:
                return [
                    self._predict(i, self.observations.pop(i), capture=True)
                    for i in ids
                ]
            return [self._predict(i, self.observations.pop(i)) for i in ids]
        except Exception:
            # A partial forward can mutate both recurrent and attention states.
            self.reset()
            raise

    def infer_isolated_batch(self, observations):
        self.update_obs_batch(observations)
        return self.get_action_batch()

    @torch.inference_mode()
    def _predict(self, idx, obs, capture=False):
        start = time.perf_counter()
        trace = {} if capture else None
        task = instruction(obs)
        stream = self.streams.get(idx)
        if stream is None or stream.instruction != task:
            stream = Stream(task)
        anchor, inputs = self.fmt.turn(obs, stream.turns == 0, trace)
        reserve = self.fmt.steps + len(self.fmt.end)
        prefix = 0 if stream.pending is None else stream.pending.shape[1]
        if stream.length + prefix + inputs["input_ids"].shape[1] + reserve > self.limit:
            print(
                f"Ora context rollover env={idx} turns={stream.turns} tokens={stream.length}",
                flush=True,
            )
            stream = Stream(task)
            anchor, inputs = self.fmt.turn(obs, True, trace)
            if inputs["input_ids"].shape[1] + reserve > self.limit:
                raise ValueError("context_tokens too small for an opening observation")
        tokens = sample(
            self.model,
            stream,
            inputs.to(self.device),
            self.fmt,
            pin_opening=self.pin_opening,
        )
        self.streams[idx] = stream
        if stream.turns in (1, 2) or stream.turns % 50 == 0:
            print(
                f"Ora env={idx} turns={stream.turns} cached={stream.length} position={stream.position}",
                flush=True,
            )
        relative = self.fmt.actions(tokens)
        actions = decode(anchor, relative)
        if trace is None:
            return actions
        trace.update(
            step=stream.turns - 1,
            prompt=task,
            cached=stream.length,
            position=stream.position,
            lat_ms=round((time.perf_counter() - start) * 1000, 1),
            local_tokens=[x - self.fmt.start for x in tokens[0].tolist()],
            L=(relative[:, :3] * 1000).tolist(),
            R=(relative[:, 10:13] * 1000).tolist(),
            g=relative[:, [9, 19]].tolist(),
        )
        return {"actions": actions, "trace": trace}
