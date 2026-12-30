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
            return [
                [
                    {
                        f"{arm}_ee_{field}": np.full(size, i, dtype=np.float32)
                        for arm in ("left", "right")
                        for field, size in (("pose", 7), ("joint_state", 1))
                    }
                ]
                for i in obs
            ]

    eval_one_episode_batch(env, SimpleNamespace(call=call))
    for i in (3, 7):
        output, html = records[i]
        assert output["actions"][0]["left_ee_pose"] == [i] * 7
        assert f"{i}.000" in html
