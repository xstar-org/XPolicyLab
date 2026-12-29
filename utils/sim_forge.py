"""Read an isolated Sim Forge policy launch request without importing the model."""

import json
import os
from pathlib import Path
import re

from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root


def request(default_checkpoint):
    spec = json.loads(Path(os.environ["SF_SPEC"]).read_text())
    root = Path(os.environ["SF_ROOT"])
    checkpoints = root / "artifacts/checkpoints"
    weights = resolve_checkpoint_root(
        {
            "model_path": str(
                checkpoints / (spec.get("ckpt_path") or default_checkpoint)
            )
        },
        checkpoints,
    )
    params = spec.get("policy_params", {})
    reserved = (
        "host port protocol relay_url gpu gpu_id device ckpt ckpt_path ckpt_name ckpt_dir "
        "bundle wan policy_name allow_dummy_policy bench_name task_name action_type action_dim "
        "env_cfg_type seed task bench env_cfg dry_run model_path checkpoint_path model_dir pretrained_path"
    ).split()
    for key in params:
        if (
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
            or key in reserved
            or key.endswith(("_root", "_deploy_config"))
        ):
            raise ValueError(f"Invalid or reserved policy option: {key}")
    return spec, root, weights, params
