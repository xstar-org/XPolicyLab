"""Episode-local RGB history with a WALL worker in its own Python environment.

The private socket pair carries decoded arrays, not encoded camera images. No
TCP listener or pickle is involved. Selection and 4n+1 assembly remain owned by
the same CausalWallHistory adapter used by the OpenWAM training recipe.
"""
from __future__ import annotations

from collections import OrderedDict
from numbers import Integral
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import threading
import time
import weakref

import msgpack
import msgpack_numpy
import numpy as np


MAX_MESSAGE_BYTES = 128 * 1024 * 1024


class Channel:
    def __init__(self, sock):
        self.sock = sock

    def send(self, value, timeout=None):
        data = msgpack.packb(value, default=msgpack_numpy.encode, use_bin_type=True)
        if len(data) > MAX_MESSAGE_BYTES:
            raise ValueError("WALL message exceeds 128 MiB")
        self.sock.settimeout(timeout)
        self.sock.sendall(struct.pack("!I", len(data)) + data)

    def receive(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout

        def read_exact(size):
            parts = bytearray()
            while len(parts) < size:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("WALL response timed out")
                self.sock.settimeout(remaining)
                part = self.sock.recv(size - len(parts))
                if not part:
                    raise EOFError("WALL worker disconnected")
                parts.extend(part)
            return bytes(parts)

        size = struct.unpack("!I", read_exact(4))[0]
        if not 0 < size <= MAX_MESSAGE_BYTES:
            raise ValueError("Invalid WALL message size")
        return msgpack.unpackb(read_exact(size), object_hook=msgpack_numpy.decode, raw=False)


def frame_index(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def rgb_array(value):
    value = np.asarray(value)
    if value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] != 3 or min(value.shape) < 1:
        raise ValueError("WALL observations must be decoded uint8 HWC RGB arrays")
    return np.ascontiguousarray(value).copy()


def _cleanup(process, sock):
    sock.close()
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


class SelectorProcess:
    """One serialized, owned worker; a failure never falls back to uniform frames."""

    def __init__(self, command, *, environment=None, startup_timeout=180, timeout=120):
        if any(not math.isfinite(t) or t <= 0 for t in (startup_timeout, timeout)):
            raise ValueError("WALL timeouts must be finite and positive")
        parent, child = socket.socketpair()
        try:
            self.process = subprocess.Popen(
                [*command, "--socket-fd", str(child.fileno())],
                pass_fds=(child.fileno(),), env=environment, close_fds=True,
            )
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self._cleanup = weakref.finalize(self, _cleanup, self.process, parent)
        self.channel = Channel(parent)
        self.timeout = timeout
        self.lock = threading.Lock()
        try:
            ready = self.channel.receive(startup_timeout)
            if ready != {"ready": True, "protocol": 1}:
                raise RuntimeError(f"WALL worker initialization failed: {ready}")
        except BaseException:
            self.close()
            raise

    @classmethod
    def from_config(cls, cfg, openwam_root):
        paths = {}
        for key in ("wall_python", "wall_source_root", "wall_model_dir"):
            value = cfg.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} is required when wall_history=true")
            # Resolving a venv's python symlink would silently select the base
            # interpreter and lose the WALL environment's site packages.
            paths[key] = Path(value).expanduser().absolute()
        if not paths["wall_python"].is_file() or not os.access(paths["wall_python"], os.X_OK):
            raise ValueError("wall_python must name an executable Python interpreter")
        if not (paths["wall_source_root"] / "wall_x").is_dir():
            raise ValueError("wall_source_root must contain the pinned wall_x package")
        if not (paths["wall_model_dir"] / "checkpoint").is_dir():
            raise ValueError("wall_model_dir must contain the released checkpoint/ directory")
        root = Path(openwam_root).resolve()
        if not (root / "scripts/wall_history/selector_adapter.py").is_file():
            raise ValueError("OpenWAM source needs the WALL adapter from xstar-org/OpenWAM PR #41")
        env = dict(os.environ)
        # Avoid importing OpenWAM's site packages into the separate WALL runtime.
        env.pop("PYTHONHOME", None)
        env["PYTHONPATH"] = os.pathsep.join([str(paths["wall_source_root"]), str(root)])
        env["TOKENIZERS_PARALLELISM"] = "false"
        return cls(
            [str(paths["wall_python"]), "-u", str(Path(__file__).with_name("wall_worker.py")),
             "--openwam-root", str(root), "--model-dir", str(paths["wall_model_dir"])],
            environment=env,
            startup_timeout=float(cfg.get("wall_startup_timeout_s", 180)),
            timeout=float(cfg.get("wall_request_timeout_s", 120)),
        )

    def request(self, payload):
        with self.lock:
            if not self._cleanup.alive:
                raise RuntimeError("WALL worker is closed; restart the policy after a worker failure")
            try:
                self.channel.send(payload, self.timeout)
                reply = self.channel.receive(self.timeout)
                if not isinstance(reply, dict) or reply.get("ok") is not True:
                    raise RuntimeError(f"WALL worker failed: {reply}")
                return reply.get("result")
            except BaseException:
                self.close()
                raise

    def close(self):
        self._cleanup()


class WallHistory:
    """Keep full multiview pixels in the OpenWAM process, one cache per env."""

    def __init__(self, selector, task_id):
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_name is required for WALL evaluation")
        self.selector = selector
        self.task_id = task_id
        self.episodes = {}

    def observe_batch(self, observations):
        messages = []
        staged = {}
        for row in observations:
            env = frame_index(row["env_idx"], "env_idx")
            current = frame_index(row["frame_index"], "openwam_frame_index")
            if env in staged:
                raise ValueError("Duplicate environment in one WALL observation batch")
            previous = self.episodes.get(env)
            expected = 0 if previous is None else previous["current"] + 1
            if current != expected:
                raise ValueError(f"env {env}: expected frame {expected}, got {current}; every control frame is required")
            instruction = row["instruction"]
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("WALL requires the episode instruction")
            if previous is not None and instruction != previous["instruction"]:
                raise ValueError("Instruction changed without an episode reset")
            rgb = rgb_array(row["multiview_rgb"])
            if previous is not None and rgb.shape != previous["shape"]:
                raise ValueError("Multiview image shape changed within an episode")
            staged[env] = (current, instruction, rgb)
            messages.append(dict(env_idx=env, frame_index=current, instruction=instruction,
                                 task_id=self.task_id, head_rgb=rgb_array(row["head_rgb"])))
        replies = self.selector.request({"op": "observe", "observations": messages})
        if not isinstance(replies, list) or len(replies) != len(messages):
            raise ValueError("WALL returned a different observation batch size")
        for request, reply in zip(messages, replies):
            env, current = request["env_idx"], request["frame_index"]
            ids = reply.get("frame_ids")
            if (reply.get("env_idx") != env or reply.get("frame_index") != current
                    or not isinstance(ids, list) or not 5 <= len(ids) <= 29 or (len(ids)-1) % 4
                    or any(type(i) is not int or not 0 <= i <= current for i in ids)
                    or ids != sorted(ids) or ids[0] != 0 or ids[-1] != current):
                raise ValueError("WALL returned invalid, reordered or noncausal history IDs")
            _, instruction, rgb = staged[env]
            previous = self.episodes.get(env)
            cache = OrderedDict() if previous is None else previous["rgb"]
            cache[current] = rgb
            if any(i not in cache for i in ids):
                raise ValueError("WALL selected a multiview frame that was not observed")
            keep = set(ids)
            for i in list(cache):
                if i < current - 75 and i not in keep:
                    del cache[i]
            self.episodes[env] = dict(current=current, instruction=instruction, rgb=cache,
                                      shape=rgb.shape, frame_ids=tuple(ids))

    def clip(self, env_idx):
        episode = self.episodes[env_idx]
        return [episode["rgb"][i] for i in episode["frame_ids"]]

    def reset(self):
        self.selector.request({"op": "reset"})
        self.episodes.clear()

    def close(self):
        self.selector.close()
