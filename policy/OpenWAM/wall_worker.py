"""Private WALL worker. Run with WALL's Python, never OpenWAM's torch runtime."""
from __future__ import annotations

import argparse
from pathlib import Path
import socket
import sys

# Direct script execution deliberately avoids importing the XPolicyLab package
# and its OpenWAM/torch dependencies in this separate runtime.
from wall_history import Channel, frame_index, rgb_array


class Episodes:
    def __init__(self, wrapper, history_factory):
        self.wrapper = wrapper
        self.history_factory = history_factory
        self.states = {}

    def handle(self, request):
        if request.get("op") == "reset":
            self.states.clear()
            return None
        if request.get("op") != "observe":
            raise ValueError("Unknown WALL operation")
        replies, seen = [], set()
        for row in request["observations"]:
            env = frame_index(row["env_idx"], "env_idx")
            current = frame_index(row["frame_index"], "frame_index")
            if env in seen:
                raise ValueError("Duplicate environment")
            seen.add(env)
            key = (row["instruction"], row["task_id"])
            if env not in self.states:
                if current != 0:
                    raise ValueError("A new episode must start at frame 0")
                self.states[env] = (key, self.history_factory(self.wrapper, *key, request_stride=16))
            prior_key, history = self.states[env]
            if prior_key != key:
                raise ValueError("Episode instruction/task changed without reset")
            history.observe(current, rgb_array(row["head_rgb"]))
            selection = history.history()
            replies.append(dict(env_idx=env, frame_index=current, frame_ids=list(selection.frame_ids)))
        return replies


def serve(sock, episodes):
    channel = Channel(sock)
    channel.send({"ready": True, "protocol": 1})
    while True:
        try:
            request = channel.receive()
        except EOFError:
            return
        try:
            result = episodes.handle(request)
        except Exception as exc:
            channel.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            return  # A partially processed batch must never be retried in-place.
        channel.send({"ok": True, "result": result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket-fd", required=True, type=int)
    parser.add_argument("--openwam-root", required=True)
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args()
    with socket.socket(fileno=args.socket_fd) as sock:
        try:
            sys.path.insert(0, str(Path(args.openwam_root).resolve()))
            from scripts.wall_history.selector_adapter import CausalWallHistory, load_selector

            # load_selector verifies the pinned upstream WALL source and native
            # memory parameters. The adapter owns selection cadence and padding.
            wrapper = load_selector(args.model_dir)
        except Exception as exc:
            Channel(sock).send({"ready": False, "error": f"{type(exc).__name__}: {exc}"})
            raise
        serve(sock, Episodes(wrapper, CausalWallHistory))


if __name__ == "__main__":
    main()
