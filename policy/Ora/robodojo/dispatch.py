"""Six independent WS endpoints share one serialized, dynamically batched GPU engine."""

import asyncio
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from client_server.ws.model_server import PolicyServer, PolicyServerConfig

from XPolicyLab.policy.Ora.model import Model
from batchkv import infer


class Endpoint:
    def __init__(self, hub, index):
        self.hub, self.index = hub, index

    async def reset(self):
        await self.hub.request(self.index, None)

    async def infer_isolated_batch(self, obs):
        return await self.hub.request(self.index, obs)


class Hub:
    def __init__(self, model):
        self.queue = asyncio.Queue()
        self.executor = ThreadPoolExecutor(1)
        self.m = model
        self.calls = self.mixed = self.merged = self.maxwidth = 0
        self.m.profile = self.profile

    def profile(self, group, past):
        lanes = {k[0] for k, s, b in group}
        self.maxwidth = max(self.maxwidth, len(group))
        self.calls += 1
        self.mixed += int(len(lanes) > 1)
        if (
            self.calls <= 5
            or self.calls % 50 == 0
            or len(lanes) > 1
            and self.mixed <= 3
        ):
            print(
                "MICRO",
                self.calls,
                "workers",
                sorted(lanes),
                "size",
                len(group),
                "past",
                past,
                "mixed",
                self.mixed,
                "peakGB",
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
                flush=True,
            )

    async def request(self, k, obs):
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((k, obs, fut))
        return await fut

    @torch.inference_mode()
    def process(self, requests):
        m = self.m
        keys = []
        m.observations = {}
        for k, obs, _ in requests:
            rows = [] if obs is None else [(k, int(o["env_idx"])) for o in obs]
            assert len(rows) == len(set(rows))
            m.streams = {i: s for i, s in m.streams.items() if i[0] != k or i in rows}
            if rows:
                m.observations.update(zip(rows, obs))
            keys.append(rows)
        if not m.observations:
            return [None] * len(keys)
        self.merged += int(sum(bool(r) for r in keys) > 1)
        ids = list(m.observations)
        result = dict(zip(ids, infer(m, ids), strict=True))
        return [[result[i] for i in rows] if rows else None for rows in keys]

    async def serve(self):
        while True:
            first = await self.queue.get()
            if first[1] is not None:
                await asyncio.sleep(0.009)
            req = [first]
            while not self.queue.empty() and len(req) < 6:
                req.append(self.queue.get_nowait())
            try:
                assert len({k for k, _, _ in req}) == len(req)
                values = await asyncio.get_running_loop().run_in_executor(
                    self.executor, self.process, req
                )
            except Exception as e:
                traceback.print_exc()
                for k, _, f in req:
                    self.m.streams = {
                        i: s for i, s in self.m.streams.items() if i[0] != k
                    }
                    if not f.done():
                        f.set_exception(RuntimeError(str(e)))
                continue
            for (_, _, f), value in zip(req, values):
                if not f.done():
                    f.set_result(value)


async def main():
    ports = list(map(int, sys.argv[1:]))
    assert len(set(ports)) == 6
    m = Model(
        dict(
            checkpoint_path=str(Path(os.environ["ORA_WEIGHTS"]).resolve()),
            ckpt_name=os.environ["ORA_NAME"],
            env_cfg_type="arx_x5",
            action_type="ee",
            context_tokens=65536,
        )
    )
    hub = Hub(m)
    servers = [
        PolicyServer(Endpoint(hub, i), PolicyServerConfig(host="127.0.0.1", port=p))
        for i, p in enumerate(ports)
    ]
    await asyncio.gather(hub.serve(), *(s.serve_forever() for s in servers))


if __name__ == "__main__":
    asyncio.run(main())
