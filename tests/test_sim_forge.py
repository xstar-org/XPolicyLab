import json
import runpy
from pathlib import Path
import sys
import types

import pytest


@pytest.mark.parametrize("name,width", [("OpenWAM", 1), ("VPP2", 3)])
def test_sim_launch(tmp_path, monkeypatch, name, width):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root.parent))
    monkeypatch.setitem(
        sys.modules,
        "XPolicyLab.utils.process_data",
        types.SimpleNamespace(get_action_dim=lambda _: 17),
    )
    folder = root / "policy" / name
    cfg = json.loads((folder / "sim_forge.json").read_text())
    assert cfg["policy_gpus"] == width
    path = tmp_path / "spec.json"
    weights = tmp_path / "my checkpoint"
    weights.mkdir()
    spec = dict(ckpt_path=str(weights), seed=1, policy_params=dict(replan_steps=8))
    path.write_text(json.dumps(spec))
    for k, v in dict(
        SF_SPEC=path,
        SF_TASK="stack",
        SF_PORT=9012,
        SF_ROOT=tmp_path,
        CUDA_VISIBLE_DEVICES="2,5,7" if width == 3 else "2",
    ).items():
        monkeypatch.setenv(k, str(v))
    module = runpy.run_path(str(folder / "sim_forge.py"))
    launch = module["command"]
    if name == "VPP2":
        args, env = launch()
        assert "--replan=8" in args and str(weights) in args and "2,5,7" in args
        assert env["VPP2_VIDEO_DEVICES"] == "cuda:1,cuda:2"
    else:
        args = launch()
        assert "action_dim=17" in args and f"ckpt_dir={str(weights)!r}" in args
        assert module["capture_interval"](spec) == 8
    assert "9012" in args
    for key in ("host", "device", "port", "ckpt_dir", "--gpu", "port=33"):
        path.write_text(json.dumps(spec | dict(policy_params={key: 123})))
        with pytest.raises(ValueError):
            launch()
