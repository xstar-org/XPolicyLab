"""Six simulation lanes share one policy GPU."""

import asyncio
import builtins
import concurrent.futures as cf
import json
import os
import queue
import shutil
import socket
import sys
import threading
import time
from pathlib import Path

from gpu_mapping import cuda_adapters, vulkan_adapters
from websockets.asyncio.client import connect

_log_lock = threading.Lock()


def log(*args, **kwargs):
    with _log_lock:
        builtins.print(*args, **kwargs)


base = Path(os.environ["BASE"])
run = Path(os.environ["RUN"])
home = Path.cwd()
xp = Path(__file__).resolve().parents[3]
memory = os.environ["ORA_SUITE"] == "memory"
seed = 1515 if memory else 1
tasks = json.loads(
    Path(__file__).with_name(os.environ["ORA_SUITE"] + ".json").read_text()
)
assert (len(tasks), sum(tasks.values())) == ((6, 600) if memory else (54, 2100))
variant = os.environ["ORA_NAME"]
deps = os.environ["ORA_DEPS"]


async def probe(port):
    async with connect(f"ws://127.0.0.1:{port}", open_timeout=3, close_timeout=2):
        pass


def workers():
    # Reuse the cluster's pinned graphics and Isaac Lab startup settings.
    src = base / "tools/tune.py"
    text = src.read_text()
    text = text.replace(
        "caches=BASE/'cache'/ROOT.name", "caches=Path(os.environ['F'])/'cache'"
    )
    if memory:
        assert text.count("ROBO=RUNTIME/'RoboDojo'") == 1
        text = text.replace(
            "ROBO=RUNTIME/'RoboDojo'",
            "ROBO=Path(os.environ['MEMROOT'])/'private/runtime/RoboDojo'",
        )
        assert "'--seed','1'" in text
        text = text.replace("'--seed','1'", "'--seed','1515'")
        worker_marker = "            args=[SIM_PYTHON"
        assert text.count(worker_marker) == 1
        text = text.replace(
            worker_marker,
            "            kit_extra = ' --enable isaacsim.asset.gen.conveyor' if task=='match_and_pick_from_conveyor' else ''"
            + chr(10)
            + worker_marker,
        ).replace("{SIM_KIT_FLAGS}", "{SIM_KIT_FLAGS}{kit_extra}")
    prefix = text[: text.index("mode,modelname,")]
    worker_src = text[text.index("def worker(") : text.index("def serve(")]
    assert worker_src.count("'--policy_name','OpenWAM'") == 1
    worker_src = worker_src.replace(
        "'--policy_name','OpenWAM'", "'--policy_name','Ora'"
    )
    ns = {"__file__": str(src), "modelname": variant}
    exec(compile(prefix + worker_src, str(src), "exec"), ns)

    return ns


def read_result(path, task):

    data = json.loads(path.read_text())
    rows = list(data["details"].values())
    ids = sorted(int(x["layout_id"]) for x in rows)
    wins = sum(int(x["success"]) for x in rows)
    count = len(rows)
    if not 0 < count <= tasks[task] or (memory and max(ids) >= 100):
        raise ValueError(f"Unexpected layout count or ID for {task}")
    if (
        data["eval_time"] != count
        or len(set(ids)) != count
        or len(ids) != count
        or min(ids) < 0
        or abs(data["success_rate"] - wins / count) > 1e-5
    ):
        raise ValueError(f"Invalid layouts or scoring at {path}: {ids}")
    return dict(
        layouts=ids, successes=wins, success_rate=wins / count, score=data["score"]
    )


def main():
    gpus = cuda_adapters()
    assert len(gpus) == 4 and len({g["uuid"] for g in gpus}) == 4
    vk = {v["pci"]: v for v in vulkan_adapters()}
    for gpu in gpus:
        gpu.update(vk[gpu["pci"]])
    (run / "gpu-map.json").write_text(json.dumps(gpus))
    ns = workers()
    jobs = queue.Queue()
    results = {}
    for i, task in enumerate(tasks):
        for j in range(tasks[task] if memory else 0):
            assert (
                ns["ROBO"] / f"Assets/Eval_Layout/RoboDojo/arx_x5/1515/{task}_{j}.json"
            ).is_file()
        jobs.put((i, task))
    lock = threading.Lock()

    socks = [socket.socket() for _ in range(6)]
    for sock in socks:
        sock.bind(("127.0.0.1", 0))
    ports = [x.getsockname()[1] for x in socks]
    for sock in socks:
        sock.close()
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpus[0]["uuid"],
        PYTHONPATH=f"{xp.parent}:{xp}:{home}:{deps}/compat:{deps}/deps",
    )
    cmd = [
        sys.executable,
        "-u",
        Path(__file__).with_name("dispatch.py"),
        *map(str, ports),
    ]
    p = ns["start"](cmd, env, run / "policy-0.log", home)

    def lane(k):
        ns = workers()
        port = ports[k]
        time.sleep(k * 1.8)
        while True:
            try:
                i, task = jobs.get_nowait()
            except queue.Empty:
                break
            ns["sim_common"]["EVAL_NUM"] = str(tasks[task])
            for attempt in range(3 if memory else 2):
                try:
                    log(f"starting {task} {k}", flush=True)
                    started = time.monotonic()
                    cursor = (run / "policy-0.log").stat().st_size
                    sim, w, rid, label, _ = ns["worker"](
                        run, i, 1 + k % 3, port, task, 5, "ora"
                    )
                    native = (
                        ns["ROBO"]
                        / f"eval_result/RoboDojo/{task}/Ora/arx_x5/{seed}_{label}/{rid}/_result.json"
                    )
                    try:
                        while sim.poll() is None and time.monotonic() - started < 86400:
                            try:
                                sim.wait(timeout=90)
                            except __import__("subprocess").TimeoutExpired:
                                progress = w / "progress.json"
                                steps = (
                                    progress.read_text()[:150]
                                    if progress.exists()
                                    else "warming up"
                                )
                                if native.exists():
                                    try:
                                        partial = read_result(native, task)
                                        log(
                                            "PARTIAL",
                                            task,
                                            len(partial["layouts"]),
                                            partial["successes"],
                                            flush=True,
                                        )
                                    except (ValueError, KeyError, AssertionError):
                                        pass
                                log(
                                    f"PROGRESS {task} {round(time.monotonic() - started)} {steps}",
                                    flush=True,
                                )
                        if sim.returncode != 0:
                            raise RuntimeError(f"worker failed {task}")
                    finally:
                        ns["stop"](sim)
                        if not any(w.glob("progress.json")) or sim.returncode:
                            log((w / "worker.log").read_text(errors="replace")[-3800:])
                    path = (
                        ns["ROBO"]
                        / f"eval_result/RoboDojo/{task}/Ora/arx_x5/{seed}_{label}/{rid}/_result.json"
                    )
                    if not path.is_file():
                        log((w / "worker.log").read_text(errors="replace")[-4200:])
                    rec = read_result(path, task)
                    logtext = (w / "worker.log").read_text(errors="replace")
                    assert len(rec["layouts"]) == tasks[task] or (
                        memory and "No more seeds to run" in logtext
                    )
                    if memory:
                        log(
                            "UNSCORED",
                            task,
                            sorted(set(range(100)) - set(rec["layouts"])),
                            flush=True,
                        )
                    shutil.copyfile(path, run / (task + ".json"))
                    with lock:
                        results[task] = dict(**rec, result=str(path))
                        log("LAYOUTS", task, json.dumps(rec["layouts"]), flush=True)
                        with (run / "policy-0.log").open("rb") as logfile:
                            logfile.seek(cursor)
                            logs = logfile.read()
                        cache = [
                            int(x)
                            for x in __import__("re").findall(rb"cached=(\d+)", logs)
                        ]
                        log(
                            "BATCHES "
                            + task
                            + " "
                            + str(
                                [
                                    l
                                    for l in logs.splitlines()
                                    if l.startswith(b"MICRO ")
                                ][-8:]
                            ),
                            flush=True,
                        )
                        log(
                            "PROFILE "
                            + task
                            + " "
                            + json.dumps(
                                dict(
                                    seconds=round(time.monotonic() - started, 2),
                                    peak_logged_cache=max(cache, default=0),
                                    rollovers=logs.count(b"context rollover"),
                                    progress=json.loads(
                                        (w / "progress.json").read_text()
                                    ),
                                )
                            )
                        )
                        tmp = run / "summary.tmp"
                        tmp.write_text(json.dumps(results, indent=2))
                        tmp.replace(run / "summary.json")
                        log(
                            "DONE",
                            task,
                            len(rec["layouts"]),
                            rec["successes"],
                            flush=True,
                        )
                    break
                except Exception as e:
                    log("WORKER_ERROR", task, attempt, repr(e), flush=True)
                    if task in results:
                        raise
                    i += 100

    try:
        deadline = time.monotonic() + 900
        while True:
            if p.poll() is not None or time.monotonic() > deadline:
                log((run / "policy-0.log").read_text()[-1200:])
                raise RuntimeError("policy startup")
            try:
                for port in ports:
                    asyncio.run(probe(port))
                break
            except (TimeoutError, OSError):
                time.sleep(2)
        with cf.ThreadPoolExecutor(6) as pool:
            list(pool.map(lane, range(6)))
    finally:
        ns["stop"](p)
    (run / "summary.json").write_text(json.dumps(results, indent=2))
    assert set(results) == set(tasks)
    total = sum(len(v["layouts"]) for v in results.values())
    wins = sum(r["successes"] for r in results.values())
    report = dict(
        variant=variant,
        seed=seed,
        successes=wins,
        episodes=total,
        planned=sum(tasks.values()),
        unscored=sum(tasks.values()) - total,
        counts={t: len(v["layouts"]) for t, v in results.items()},
        success_rate=wins / total,
        tasks={t: v["successes"] for t, v in results.items()},
        low_success=wins / total < 0.10,
    )
    (run / "report.json").write_text(json.dumps(report, indent=2))
    log("REPORT " + json.dumps(report))


if __name__ == "__main__":
    main()
