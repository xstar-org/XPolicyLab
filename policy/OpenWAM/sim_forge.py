"""Launch OpenWAM on the device assigned to this persistent policy server."""

import os
from pathlib import Path
import sys


def capture_interval(spec):
    return int(spec.get("policy_params", {}).get("replan_steps", 32))


def command():
    from XPolicyLab.utils.sim_forge import request
    from XPolicyLab.utils.process_data import get_action_dim

    spec, root, weights, params = request("job-36-60000")
    engine = Path(os.getenv("OPENWAM_ROOT", root / "code/deps/OpenWAM"))
    overrides = dict(
        params,
        policy_name="OpenWAM",
        bench_name="RoboDojo",
        task_name=os.environ["SF_TASK"],
        env_cfg_type="arx_x5",
        seed=spec["seed"],
        action_type="ee",
        action_dim=get_action_dim("arx_x5"),
        ckpt_name=weights.name,
        ckpt_dir=str(weights),
        openwam_root=str(engine),
        openwam_deploy_config=os.getenv(
            "OPENWAM_DEPLOY_CONFIG", str(engine / "configs/deploy.yaml")
        ),
        device="cuda:0",
        allow_dummy_policy=False,
    )
    policy = Path(__file__).resolve().parent
    return [
        sys.executable,
        "-u",
        str(policy.parents[1] / "setup_policy_server.py"),
        "--config_path",
        str(policy / "deploy.yml"),
        "--host",
        "127.0.0.1",
        "--port",
        os.environ["SF_PORT"],
        "--protocol",
        "ws",
        "--overrides",
        *(f"{k}={v!r}" for k, v in overrides.items()),
    ]


if __name__ == "__main__":
    os.execv(sys.executable, command())
