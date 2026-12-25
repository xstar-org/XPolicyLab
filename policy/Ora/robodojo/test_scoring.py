"""Check the deployment plans and score validation without Isaac Sim."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("plan,total", [("standard", 2100), ("memory", 600)])
def test_scoring(plan, total, tmp_path, monkeypatch):
    for key in ("BASE", "RUN", "ORA_DEPS", "ORA_NAME"):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setenv("ORA_SUITE", plan)
    monkeypatch.setitem(
        sys.modules,
        "gpu_mapping",
        SimpleNamespace(cuda_adapters=None, vulkan_adapters=None),
    )
    monkeypatch.setitem(
        sys.modules, "websockets.asyncio.client", SimpleNamespace(connect=None)
    )
    runner = runpy.run_path(str(Path(__file__).with_name("run.py")))
    tasks = runner["tasks"]
    assert sum(tasks.values()) == total
    task = next(iter(tasks))
    path = tmp_path / "results.json"
    rows = {"a": dict(layout_id=0, success=True), "b": dict(layout_id=1, success=False)}
    data = dict(details=rows, eval_time=2, score=0, success_rate=0.5)
    path.write_text(json.dumps(data))
    result = runner["read_result"](path, task)
    assert result["successes"] == 1 and result["success_rate"] == 0.5
    rows["b"]["layout_id"] = 0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        runner["read_result"](path, task)
