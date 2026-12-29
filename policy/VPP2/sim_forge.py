"""Translate branch-owned VPP2 options to its native launcher."""

import os
from pathlib import Path
import sys


def command():
    from XPolicyLab.utils.sim_forge import request

    spec, root, weights, params = request("joint2b_s100000")
    flags = {
        "num_inference_steps": "steps",
        "sigma_shift": "shift",
        "replan_steps": "replan",
        "steps": "steps",
        "shift": "shift",
        "replan": "replan",
    }
    options = {}
    for key, value in params.items():
        if key not in flags or flags[key] in options:
            raise ValueError(f"Unknown or duplicate VPP2 option: {key}")
        options[flags[key]] = value
    devices = os.environ["CUDA_VISIBLE_DEVICES"]
    if len(devices.split(",")) != 3:
        raise ValueError("VPP2 requires three visible devices")
    deps = root / "code/deps"
    env = dict(
        os.environ,
        VPP2_VIDEO_DEVICES="cuda:1,cuda:2",
        PYTHONPATH=os.pathsep.join(
            [
                os.environ.get("PYTHONPATH", ""),
                str(deps / "vpp2/src"),
                str(deps / "site-packages"),
            ]
        ),
    )
    args = [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("launch_policy.py")),
        "--port",
        os.environ["SF_PORT"],
        "--gpu",
        devices,
        "--task",
        os.environ["SF_TASK"],
        "--seed",
        str(spec["seed"]),
        "--bundle",
        str(weights),
        "--wan",
        str(root / "artifacts/checkpoints/Wan2.1-I2V-14B-480P"),
        *(f"--{k}={v}" for k, v in options.items()),
    ]
    return args, env


if __name__ == "__main__":
    args, env = command()
    os.execve(sys.executable, args, env)
