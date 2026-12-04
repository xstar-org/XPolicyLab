"""CPU tests for history transport, episode isolation and grouped OpenWAM eval.

With TEST_OPENWAM_ROOT set to PR #41, also run real preprocessing/pose conversion
and WebSocket closed loops. Neural generation and selector decisions are fixtures;
these checks do not establish real-weight GPU compatibility or task success.
"""
from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import socket
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from XPolicyLab.policy.OpenWAM import deploy
from XPolicyLab.policy.OpenWAM.model import Model
from XPolicyLab.policy.OpenWAM.wall_history import Channel, MAX_MESSAGE_BYTES, SelectorProcess, WallHistory

FIXTURE = Path(__file__).with_name("openwam_wall_fixture.py")


def worker(mode="normal", **kwargs):
    return SelectorProcess([sys.executable, str(FIXTURE), "--mode", mode], **kwargs)


def observation(env, current, remember=True):
    rgb = np.full((4, 6, 3), [220, current % 200, 10], np.uint8)
    return dict(env_idx=env, frame_index=current, instruction="remember" if remember else "plain",
                head_rgb=rgb, multiview_rgb=rgb.copy())


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.worker = worker()
        self.addCleanup(self.worker.close)
        self.history = WallHistory(self.worker, "press_by_number")

    def test_rgb_cache_isolated_bounded_and_reset(self):
        for current in range(180):
            rows = [observation(7, current), observation(3, current, False)]
            self.history.observe_batch(rows)
            rows[0]["multiview_rgb"][:] = 0  # caller may reuse its observation buffer
            self.assertEqual(self.history.clip(7)[-1][0, 0, 0], 220)
            self.assertEqual(self.history.clip(3)[-1][0, 0, 1], current % 200)
        self.assertEqual(len(self.history.clip(7)), 9)
        self.assertEqual(len(self.history.clip(3)), 5)
        for env in (7, 3):
            self.assertLessEqual(len(self.history.episodes[env]["rgb"]), 81)
            self.assertEqual(self.history.clip(env)[0][0, 0, 1], 0)
        for frame, expected in zip(self.history.clip(7)[1:5], (1, 2, 3, 4)):
            self.assertEqual(frame[0, 0, 1], expected)
        self.history.reset()
        self.assertEqual(self.history.episodes, {})
        self.history.observe_batch([observation(7, 0, False)])
        self.assertEqual(len(self.history.clip(7)), 5)
        self.assertEqual(set(self.history.episodes), {7})

    def test_observation_validation_before_advancing_worker(self):
        for rows in ([observation(1, 1)], [observation(1, 0)] * 2,
                     [dict(observation(1, 0), frame_index=True)],
                     [dict(observation(1, 0), head_rgb=np.zeros((2, 2), np.uint8))]):
            with self.subTest(rows=repr(rows)[:70]), self.assertRaises(ValueError):
                self.history.observe_batch(rows)
        self.history.observe_batch([observation(1, 0)])
        for row in (observation(1, 0), observation(1, 2), observation(1, 1, False)):
            with self.assertRaises(ValueError):
                self.history.observe_batch([row])
        self.history.observe_batch([observation(1, 1)])

    def test_worker_exception_closes_owned_process(self):
        with self.assertRaisesRegex(RuntimeError, "Unknown WALL operation"):
            self.worker.request({"op": "invalid"})
        self.assertIsNotNone(self.worker.process.poll())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.worker.request({"op": "reset"})

    def test_invalid_history_reply_is_rejected(self):
        for ids in ([0, 0, 0, 0, 1], [0] * 6, [0] * 33, [False] * 5):
            selector = SimpleNamespace(request=lambda _, ids=ids: [dict(env_idx=1, frame_index=0, frame_ids=ids)])
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                WallHistory(selector, "task").observe_batch([observation(1, 0)])


class ProcessTests(unittest.TestCase):
    def test_startup_crash_and_timeout(self):
        for mode, error in (("crash", EOFError), ("startup_timeout", TimeoutError)):
            with self.subTest(mode=mode), self.assertRaises(error):
                worker(mode, startup_timeout=0.5)

    def test_request_timeout_reaps_child(self):
        process = worker("request_timeout", timeout=0.1)
        self.addCleanup(process.close)
        with self.assertRaises(TimeoutError):
            process.request({"op": "reset"})
        self.assertIsNotNone(process.process.poll())

    def test_finite_positive_timeouts(self):
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                worker(timeout=timeout)

    def test_channel_rejects_oversized_header_and_eof(self):
        for payload, error in ((struct.pack("!I", MAX_MESSAGE_BYTES + 1), ValueError), (b"\x00", EOFError)):
            left, right = socket.socketpair()
            with left, right:
                right.sendall(payload)
                right.shutdown(socket.SHUT_WR)
                with self.assertRaises(error):
                    Channel(left).receive(1)

    def test_configuration_preserves_venv_python_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            python = root / "venv/bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to(sys.executable)
            (root / "wall_x").mkdir()
            (root / "checkpoint").mkdir()
            (root / "scripts/wall_history").mkdir(parents=True)
            (root / "scripts/wall_history/selector_adapter.py").touch()
            cfg = dict(wall_python=str(python), wall_source_root=str(root), wall_model_dir=str(root))
            with patch.object(SelectorProcess, "__init__", return_value=None) as init:
                SelectorProcess.from_config(cfg, root)
            self.assertEqual(init.call_args.args[0][0], str(python))
            self.assertEqual(init.call_args.kwargs["environment"]["PYTHONPATH"], f"{root}:{root}")
            for key in cfg:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    SelectorProcess.from_config(dict(cfg, **{key: None}), root)


class GroupingTests(unittest.TestCase):
    def model(self, lengths):
        model = Model.__new__(Model)
        model.allow_dummy_policy = False
        model.replan_steps = 2
        model._batch = {env: dict(prompt=str(env), history_clip_frames=[None] * size)
                        for env, size in enumerate(lengths)}
        model._order = list(model._batch)
        model._conditions = lambda payload: payload
        model._eef20_chunk_to_native = lambda chunk: chunk
        model._wam_policy = SimpleNamespace(_project_binary_dims=lambda actions: actions)
        self.groups = []

        def generate(conditions):
            self.groups.append([len(c["history_clip_frames"]) for c in conditions])
            return {"actions": np.stack([np.full((3, 20), int(c["prompt"])) for c in conditions])}

        model._engine = SimpleNamespace(generate_batch=generate)
        return model

    def test_all_lengths_and_scatter_preserve_requested_order(self):
        lengths = [5, 9, 13, 17, 21, 25, 29, 5, 13]
        model = self.model(lengths)
        order = [8, 2, 0, 7, 6, 1, 4, 3, 5]
        result = model.get_action_batch(order)
        self.assertEqual([int(chunk[0, 0]) for chunk in result], order)
        self.assertTrue(all(chunk.shape == (2, 20) for chunk in result))
        self.assertEqual(len(self.groups), 7)
        self.assertTrue(all(len(set(group)) == 1 for group in self.groups))
        self.groups.clear()
        model.get_action_batch([6, 0])  # one environment can finish without renumbering
        self.assertEqual(self.groups, [[29], [5]])

    def test_baseline_stays_one_batch(self):
        model = self.model([0, 0, 0])
        model.get_action_batch()
        self.assertEqual(self.groups, [[0, 0, 0]])

    def test_bad_horizon_shape_and_nonfinite_outputs_fail(self):
        for values in (np.empty((1, 0, 20)), np.ones((1, 2, 19)), np.full((1, 2, 20), np.nan)):
            model = self.model([5])
            model._engine.generate_batch = lambda _, values=values: {"actions": values}
            with self.assertRaises(RuntimeError):
                model.get_action_batch()
        model = self.model([5, 9])
        model._engine.generate_batch = lambda conditions: {"actions": np.ones((1, len(conditions[0]["history_clip_frames"]), 20))}
        with self.assertRaisesRegex(RuntimeError, "different action horizons"):
            model.get_action_batch()

    def test_conditions_forward_history(self):
        model = Model.__new__(Model)
        frames = [np.full((2, 2, 3), [220, 30, 10], np.uint8)] * 9

        def preprocess(payload):
            self.assertTrue(all(isinstance(frame, Image.Image) for frame in payload["history_clip_frames"]))
            return dict(payload, image=payload["history_clip_frames"][-1], state=np.ones(20), prompt="task")

        model._preprocessor = SimpleNamespace(preprocess=preprocess)
        result = model._conditions(dict(history_clip_frames=frames))
        self.assertEqual(len(result["history_clip_frames"]), 9)
        np.testing.assert_array_equal(np.asarray(result["history_clip_frames"][0]), frames[0])


class FrameLoopTests(unittest.TestCase):
    def test_every_control_frame_once_with_early_finishing_env(self):
        class Environment:
            def __init__(self):
                self.steps = {7: 0, 3: 0}

            def is_episode_end(self):
                return not self.get_running_env_idx_list()

            def get_running_env_idx_list(self):
                return [i for i, n in self.steps.items() if n < {7: 2, 3: 11}[i]]

            def get_obs_batch(self, ids):
                return [dict(env_idx=i) for i in ids]

            def take_action_batch(self, actions, ids):
                for i in ids:
                    self.steps[i] += 1

        for _ in range(2):
            seen = {7: [], 3: []}

            def call(func_name, obs=None):
                if func_name == "update_obs_batch":
                    for row in obs:
                        seen[row["env_idx"]].append(row["openwam_frame_index"])
                if func_name == "get_action_batch":
                    return [[{"test": 1}] * 4 for _ in obs]

            deploy.eval_one_episode_batch(Environment(), SimpleNamespace(call=call))
            self.assertEqual(seen, {7: [0, 1], 3: list(range(11))})


@unittest.skipUnless(os.environ.get("TEST_OPENWAM_ROOT") and os.environ.get("TEST_WALL_ROOT"),
                     "set TEST_OPENWAM_ROOT and TEST_WALL_ROOT for the training-side contract")
class NativeHistoryTests(unittest.TestCase):
    def test_worker_matches_training_adapter_with_native_memory_state(self):
        sys.path.insert(0, os.environ["TEST_OPENWAM_ROOT"])
        sys.path.insert(0, os.environ["TEST_WALL_ROOT"])
        from scripts.wall_history.selector_adapter import CausalWallHistory
        from scripts.wall_history.verify_selector import verify_source
        from openwam.utils.variable_history import select_history
        verify_source(Path(os.environ["TEST_WALL_ROOT"]))
        # wall_worker is also a direct executable in a separate environment.
        with patch.object(sys, "path", [str(ROOT / "policy/OpenWAM"), *sys.path]):
            from wall_worker import Episodes

        calls = []

        class Wrapper:
            memory_config = SimpleNamespace(ring_span=60)

            def prepare_memory(self, instruction, task_id, state):
                current = state.ring[-1].index
                calls.append((instruction, current))
                # Stub only learned decisions, retaining native Frame/MemoryState
                # and the exact production adapter's cadence/history assembly.
                if current == 48 and instruction == "remember":
                    state.memory = [f for f in state.ring if 10 <= f.index < 32]
                return None, None

        episodes = Episodes(Wrapper(), CausalWallHistory)
        cache = WallHistory(SimpleNamespace(request=episodes.handle), "task")
        for current in range(180):
            cache.observe_batch([observation(7, current), observation(3, current, False)])
            for env in (7, 3):
                state = episodes.states[env][1].state
                selection = select_history(current, [f.index for f in state.memory])
                self.assertEqual(cache.episodes[env]["frame_ids"], selection.frame_ids)
                self.assertEqual([int(rgb[0, 0, 1]) for rgb in cache.clip(env)], list(selection.frame_ids))
                self.assertLessEqual(len(cache.episodes[env]["rgb"]), 99)
        self.assertEqual(len(cache.clip(7)), 29)
        self.assertEqual(len(cache.clip(3)), 5)
        self.assertEqual([n for instruction, n in calls if instruction == "remember"], list(range(0, 180, 16)))
        cache.reset()
        self.assertEqual(episodes.states, {})


@unittest.skipUnless(os.environ.get("TEST_OPENWAM_ROOT"), "set TEST_OPENWAM_ROOT to OpenWAM PR #41 for real preprocessing")
class WebSocketIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_single_batch_plain_encoded_two_episodes(self):
        from client_server.ws.model_client import WsModelClient
        from client_server.ws.model_server import PolicyServer, PolicyServerConfig
        from XPolicyLab.utils.process_data import encode_image_bit

        for encoded in (False, True):
            for batched in (False, True):
                with self.subTest(encoded=encoded, batched=batched), redirect_stdout(io.StringIO()):
                    with patch("XPolicyLab.policy.OpenWAM.model.get_robot_action_dim_info",
                               return_value=dict(arm_dim=[6, 6], ee_dim=[1, 1])):
                        model = Model(dict(env_cfg_type="arx_x5", action_type="ee", allow_dummy_policy=True,
                                           openwam_root=os.environ["TEST_OPENWAM_ROOT"], replan_steps=7))
                    from openwam.deploy.obs_preprocess import ObsPreprocessor
                    model.allow_dummy_policy = False
                    model._preprocessor = ObsPreprocessor(
                        multiview=True, camera_layout=["head", "left", "right"], img_height=16, img_width=16)
                    selector = worker()
                    model._wall_history = WallHistory(selector, "press_by_number")
                    model._wam_policy = SimpleNamespace(_project_binary_dims=lambda actions: actions)
                    groups = []

                    def generate(conditions):
                        lengths = [len(c["history_clip_frames"]) for c in conditions]
                        self.assertEqual(len(set(lengths)), 1)
                        groups.append(lengths)
                        for cond in conditions:
                            for image in cond["history_clip_frames"]:
                                self.assertEqual(image.size, (16, 16))
                                # Top camera remains red; wrist views retain their distinct colors.
                                np.testing.assert_allclose(np.asarray(image)[0, 0], [220, 30, 10], atol=3)
                                np.testing.assert_allclose(np.asarray(image)[-1, 0], [40, 200, 20], atol=3)
                        return {"actions": np.stack([np.tile(c["proprio"], (7, 1)) for c in conditions])}

                    model._engine = SimpleNamespace(generate_batch=generate)
                    seen = []
                    original = model.update_obs_batch

                    def update(rows):
                        seen.extend((r["env_idx"], r["openwam_frame_index"]) for r in rows)
                        original(rows)

                    model.update_obs_batch = update
                    server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
                    await server.start()

                    def run_client():
                        client = WsModelClient(url=server.url, evaluation_id="wall-fixture", trial_id="episode",
                                               max_connect_attempts=1, request_timeout_s=10)

                        class Environment:
                            robot_action_dim_info = dict(arm_dim=[6, 6], ee_dim=[1, 1])
                            action_type = "ee"

                            def __init__(self):
                                self.steps = {7: 0, 3: 0} if batched else {7: 0}

                            def is_episode_end(self):
                                return not self.get_running_env_idx_list()

                            def get_running_env_idx_list(self):
                                return [i for i, n in self.steps.items() if n < {7: 23, 3: 52}[i]]

                            def get_obs(self, i=7):
                                vision = {}
                                for name, color in zip(("cam_head", "cam_left_wrist", "cam_right_wrist"),
                                                       ([220, 30, 10], [40, 200, 20], [20, 40, 200])):
                                    rgb = np.full((12, 16, 3), color, np.uint8)
                                    vision[name] = dict(color=encode_image_bit(rgb) if encoded else rgb)
                                pose = np.array([0.1, 0.2, 0.3, 1, 0, 0, 0])
                                return dict(env_idx=i, instruction="remember" if i == 7 else "plain", vision=vision,
                                            state=dict(left_ee_pose=pose, right_ee_pose=pose,
                                                       left_ee_joint_state=[0.], right_ee_joint_state=[1.]))

                            def get_obs_batch(self, ids):
                                return [self.get_obs(i) for i in ids]

                            def take_action(self, action):
                                self.take_action_batch([action], [7])

                            def take_action_batch(self, actions, ids):
                                for action, i in zip(actions, ids):
                                    np.testing.assert_allclose(action["left_ee_pose"], [0.1, 0.2, 0.3, 1, 0, 0, 0], atol=1e-6)
                                    self.steps[i] += 1

                        try:
                            for _ in range(2):
                                env = Environment()
                                if batched:
                                    deploy.eval_one_episode_batch(env, client)
                                else:
                                    deploy.eval_one_episode(env, client)
                        finally:
                            client.close()

                    try:
                        await asyncio.wait_for(asyncio.to_thread(run_client), timeout=60)
                    finally:
                        await server.stop()
                        model.close()
                    self.assertIsNotNone(selector.process.poll())
                    for env, count in ((7, 23), (3, 52)) if batched else ((7, 23),):
                        self.assertEqual([n for i, n in seen if i == env], list(range(count)) * 2)
                    self.assertIn([9], groups)


if __name__ == "__main__":
    unittest.main()
