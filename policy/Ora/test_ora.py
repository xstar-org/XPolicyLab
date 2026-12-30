"""Run with python -m pytest XPolicyLab/policy/Ora from the benchmark root."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from XPolicyLab.policy.Ora.action_adapter import ARMS, decode, encode, targets
from XPolicyLab.policy.Ora.deploy import eval_one_episode_batch
from XPolicyLab.policy.Ora.model import Model


def poses(rng):
    obs = {}
    for arm in ARMS:
        obs[arm + "_ee_pose"] = np.r_[
            rng.random(3), Rotation.random(random_state=rng).as_quat()
        ]
        obs[arm + "_ee_joint_state"] = [rng.random()]
    return obs


def test_reference_frames():
    obs = {}
    for arm, x in zip(ARMS, [-0.3, 0.3]):
        obs[arm + "_ee_pose"] = [x, -0.45, 0.765, 2**-0.5, 0, 0, 2**-0.5]
        obs[arm + "_ee_joint_state"] = [1.0]
    a = encode(obs)
    np.testing.assert_allclose(a[:3], [0.3975, 0.3, 0.75], atol=1e-6)
    np.testing.assert_allclose(a[10:13], [0.3975, -0.3, 0.75], atol=1e-6)
    assert a[9] == a[19] == 0
    same = targets(a, [a] * 5)
    same[:, 0] = 0.02
    same[:, 9] = 1
    for command in decode(a, same):
        np.testing.assert_allclose(
            command["left_ee_pose"][:3], [-0.3, -0.43, 0.765], atol=1e-6
        )
        assert command["left_ee_joint_state"][0] == 0


def test_anchor_roundtrip():
    rng = np.random.default_rng(52)
    for _ in range(100):
        anchor = encode(poses(rng))
        future = np.stack([encode(poses(rng)) for _ in range(5)])
        native = decode(anchor, targets(anchor, future))
        np.testing.assert_allclose([encode(o) for o in native], future, atol=5e-7)
    with pytest.raises(ValueError):
        decode(anchor, np.zeros((5, 20)))


def test_routing():
    m = Model.__new__(Model)
    m.reset()
    m._predict = lambda i, o: (i, o["env_idx"])
    m.update_obs_batch([{"env_idx": 9}, {"env_idx": 1}])
    assert m.get_action_batch([1, 9]) == [(1, 1), (9, 9)]
    with pytest.raises(ValueError):
        m.get_action_batch([1])
    m.streams = {9: object(), 1: object()}
    m.update_obs_batch([{"env_idx": 9}])
    assert list(m.streams) == [9]
    m.reset()
    assert not m.streams and not m.observations
    with pytest.raises(ValueError):
        m.update_obs_batch([{"env_idx": 4}, {"env_idx": 4}])


def test_finished_env_removed_mid_chunk():
    history = []
    env = SimpleNamespace(
        is_episode_end=lambda: len(history) == 3,
        get_running_env_idx_list=lambda: [3, 7] if not history else [7],
        get_obs_batch=lambda ids: ids,
        take_action_batch=lambda actions, ids: history.append((actions, ids)),
    )

    def call(func_name, obs=None):
        if func_name == "get_action_batch":
            return [[30, 31, 32], [70, 71, 72]]

    eval_one_episode_batch(env, SimpleNamespace(call=call))
    assert history == [([30, 70], [3, 7]), ([71], [7]), ([72], [7])]


def test_pin_opening_retains_recurrent_and_rotary_state():
    import torch

    from .streaming import Stream, pin_first_turn

    layer = SimpleNamespace(keys=torch.ones(1, 2, 3, 4), values=torch.zeros(1, 2, 3, 4))
    recurrent = SimpleNamespace(state=42)
    cache = SimpleNamespace(
        layers=[recurrent, layer], get_seq_length=lambda: layer.keys.shape[2]
    )
    stream = Stream("test", cache=cache, position=17)
    pin_first_turn(stream)
    layer.keys = torch.cat([layer.keys, layer.values], dim=2)
    layer.values = torch.cat([layer.values, layer.values], dim=2)
    pin_first_turn(stream)
    assert layer.keys.shape == layer.values.shape == (1, 2, 3, 4)
    assert layer.keys.min() == 1 and stream.length == 3
    assert recurrent.state == 42 and stream.position == 17


def test_record_predictions_by_env_before_step():
    import json

    records, steps = {}, []

    def record(idx, output, html):
        assert not steps
        records[idx] = json.loads(json.dumps(output)), html

    env = SimpleNamespace(
        is_episode_end=lambda: bool(steps),
        get_running_env_idx_list=lambda: [3, 7],
        get_obs_batch=lambda ids: ids,
        record_forward=record,
        take_action_batch=lambda actions, ids: steps.append(actions),
    )

    def call(func_name, obs=None):
        if func_name == "get_action_batch":
            assert obs == {"ids": [3, 7], "trace": True}
            return [
                {
                    "actions": [
                        {
                            f"{arm}_ee_{field}": np.full(size, i, dtype=np.float32)
                            for arm in ("left", "right")
                            for field, size in (("pose", 7), ("joint_state", 1))
                        }
                    ],
                    "trace": {
                        "step": 0,
                        "prompt": "<img>",
                        "state": [3],
                        "images": {},
                        "local_tokens": [i],
                        "L": [[i, 0, 0]],
                        "R": [[0, 0, 0]],
                        "g": [[0, 1]],
                        "cached": 388,
                        "position": 192,
                        "lat_ms": 424.1,
                    },
                }
                for i in obs["ids"]
            ]

    eval_one_episode_batch(env, SimpleNamespace(call=call))
    for i in (3, 7):
        output, html = records[i]
        assert output["actions"][0]["left_ee_pose"] == [i] * 7
        assert f"a{i}</td>" in html and "388" in html and "424.1" in html
        assert "&lt;img&gt;" in html and "<img>" not in html


def test_trace_uses_decoder_tokens_without_changing_commands(monkeypatch):
    import torch

    from . import model
    from .obs_adapter import Format
    from .replay import render_turn

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        image_processor = SimpleNamespace(merge_size=2)

        def apply_chat_template(self, *args, **kwargs):
            return "test"

        def __call__(self, **kwargs):
            return Inputs(
                input_ids=torch.zeros((1, 2)),
                image_grid_thw=torch.tensor([[1, 18, 24], [1, 16, 16], [1, 16, 16]]),
            )

    def sample(network, stream, *args, **kwargs):
        stream.turns += 1
        stream.length = 388
        stream.position += 172
        return torch.arange(501, 506)[None, :]

    monkeypatch.setattr(model, "sample", sample)
    m = Model.__new__(Model)
    m.model, m.device, m.limit, m.pin_opening = None, "cpu", 105000, True
    m.fmt = Format.__new__(Format)
    m.fmt.processor = Processor()
    m.fmt.lo, m.fmt.hi = -1, 1
    m.fmt.start, m.fmt.steps, m.fmt.end = 500, 5, [1]
    relative = np.tile([0.01, 0, 0, 1, 0, 0, 0, 1, 0, 0.25], (5, 2))
    m.fmt.actions = lambda tokens: relative
    obs = {
        "env_idx": 3,
        "instruction": "pick",
        "state": poses(np.random.default_rng(4)),
        "vision": {
            k: {"color": np.zeros((4, 4, 3), np.uint8)}
            for k in ("cam_head", "cam_left_wrist", "cam_right_wrist")
        },
    }
    m.reset()
    m.update_obs(obs)
    baseline = m.get_action_batch([3])[0]
    m.reset()
    m.update_obs(obs)
    item = m.get_action_batch({"ids": [3], "trace": True})[0]
    for a, b in zip(item["actions"], baseline):
        for k in b:
            np.testing.assert_array_equal(a[k], b[k])
    t = item["trace"]
    assert t["local_tokens"] == [1, 2, 3, 4, 5]
    assert t["L"][0] == t["R"][0] == [10, 0, 0]
    assert t["cached"] == 388 and t["position"] == 172
    assert t["g"][0] == [0.25, 0.25]
    assert list(t["images"].values()) == [108, 64, 64] and len(t["state"]) == 20
    assert render_turn(t).count("data-tone='violet'") == 5


def test_portable_replay_ignores_supplied_html(tmp_path):
    import json

    from .replay import export

    video = tmp_path / "video.mp4"
    video.write_bytes(b"demo")
    source, dest = tmp_path / "trace.json", tmp_path / "out.html"
    output = {
        "step": 0,
        "prompt": "</script><img>",
        "local_tokens": [1],
        "images": {},
        "state": [],
        "L": [[1, 2, 3]],
        "R": [[4, 5, 6]],
        "g": [[0, 0]],
    }
    row = {"output": output, "frame": 0, "html": "<script>untrusted()</script>"}
    source.write_text(
        json.dumps({"tracks": [{"schema": "model.forward@1", "records": [row]}]})
    )
    export(source, [video], dest, 25)
    text = dest.read_text()
    assert "untrusted()" not in text and "<img>" not in text
    assert "a1" in text and "__ORA_DATA__" not in text
