"""CPU-only selector fixture; never imported by production policy code."""
from pathlib import Path
import argparse
import socket
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "policy/OpenWAM"))
from wall_worker import Episodes, serve


class HistoryFixture:
    def __init__(self, wrapper, instruction, task_id, *, request_stride):
        assert request_stride == 16
        self.current = -1
        self.remember = "remember" in instruction

    def observe(self, current, head):
        if current != self.current + 1:
            raise ValueError("nonconsecutive fixture frames")
        # Detect a channel swap over the entire transport path.
        if not int(head[0, 0, 0]) > int(head[0, 0, 2]):
            raise ValueError("fixture expected RGB, not BGR")
        self.current = current

    def history(self):
        current = self.current
        events = [1, 2, 3, 4] if self.remember and current >= 16 else []
        ids = sorted({0, *events, *(max(0, current - d) for d in (75, 50, 25, 0))})
        size = max(5, 1 + 4 * ((len(ids) + 2) // 4))
        return SimpleNamespace(frame_ids=ids + [current] * (size - len(ids)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket-fd", type=int, required=True)
    parser.add_argument("--mode", default="normal")
    args = parser.parse_args()
    with socket.socket(fileno=args.socket_fd) as sock:
        if args.mode == "startup_timeout":
            time.sleep(30)
            return
        if args.mode == "crash":
            return
        episodes = Episodes(None, HistoryFixture)
        if args.mode == "request_timeout":
            episodes.handle = lambda _: time.sleep(30)
        serve(sock, episodes)


if __name__ == "__main__":
    main()
