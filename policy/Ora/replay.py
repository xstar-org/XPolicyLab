"""Ora forward display and portable offline review. No GPU or web service required."""

import argparse
import base64
import json
import math
from html import escape
from pathlib import Path


def render_turn(t):
    """Build a script-free fragment from model outputs, never from supplied HTML."""

    def xyz(v):
        return "　".join(f"{x:.1f}" for x in v)

    gt = "L_gt" in t and "R_gt" in t
    parts = [f"<strong>Ora · Turn {int(t['step'])}</strong>"]
    for key, label in (
        ("cached", "缓存长度"),
        ("position", "位置索引"),
        ("lat_ms", "推理耗时 ms"),
    ):
        if key in t:
            parts.append(
                f"　<span data-tone='neutral'>{label} <b>{escape(str(t[key]))}</b></span>"
            )
    parts.append(f"<p>{escape(t['prompt'])}</p>")
    for key, label in (
        ("base_0_rgb", "主"),
        ("left_wrist_0_rgb", "左腕"),
        ("right_wrist_0_rgb", "右腕"),
    ):
        if key in t["images"]:
            parts.append(
                f"<span data-tone='blue'>{label} {int(t['images'][key])}</span>　"
            )
    state = " ".join(f"{int(x):03}" for x in t["state"])
    parts.append(f"<p><code data-tone='green'>State {state}</code></p>")
    last = "误差 L/R · mm" if gt else "夹爪 L/R"
    parts.append(
        f"<table><thead><tr><th>FSQ</th><th>左臂 Δxyz · mm</th><th>右臂 Δxyz · mm</th><th>{last}</th></tr></thead><tbody>"
    )
    for i, token in enumerate(t["local_tokens"]):
        extra = (
            [math.dist(t[k][i], t[k + "_gt"][i]) for k in ("L", "R")]
            if gt
            else t["g"][i]
        )
        suffix = " / ".join(f"{n:.2f}" for n in extra)
        parts.append(
            f"<tr><td data-tone='violet'>a{int(token)}</td><td>{xyz(t['L'][i])}</td><td>{xyz(t['R'][i])}</td><td>{suffix}</td></tr>"
        )
    return "".join(parts) + "</tbody></table>"


def records(data, stride):
    if "tracks" in data:
        track = next(t for t in data["tracks"] if t["schema"] == "model.forward@1")
        for r in track["records"]:
            yield r["frame"], r["output"]
        return
    # Offline reference captures store a separate transcript for the three views and state.
    segments = {}
    for seg in data["transcript"]["segs"]:
        turn = segments.setdefault(seg["step"], {"images": {}})
        if seg["kind"] == "image":
            turn["images"][seg["text"]] = seg["n"]
        elif seg["kind"] == "state":
            turn["state"] = list(
                map(int, seg["text"].split(":", 1)[1].strip("; ").split())
            )
    for t in data["turns_meta"]:
        yield t["step"] * stride, dict(t, prompt=data["prompt"], **segments[t["step"]])


def export(trace, videos, output, fps, stride=1):
    if not math.isfinite(fps) or fps <= 0 or stride < 1:
        raise ValueError("Invalid frame rate or stride")
    rows = []
    for frame, turn in records(json.loads(trace.read_text()), stride):
        if "local_tokens" not in turn:
            raise ValueError(
                "Action-only recording lacks decoder data. Record with Ora tracing enabled."
            )
        if type(frame) is not int or frame < 0 or (rows and frame < rows[-1]["frame"]):
            raise ValueError("Invalid frame order")
        rows.append(
            {
                "frame": frame,
                "html": render_turn(turn),
                "tokens": turn["local_tokens"],
                "step": turn["step"],
                "views": list(turn["images"].values()),
            }
        )
    if not rows or len(videos) not in (1, 3):
        raise ValueError("Expected a trace and either a mosaic or three camera videos")
    media = [base64.b64encode(v.read_bytes()).decode() for v in videos]
    payload = json.dumps(
        {"rows": rows, "media": media, "fps": fps}, allow_nan=False
    ).replace("<", r"\u003c")
    template = Path(__file__).with_name("replay.html").read_text()
    output.write_text(template.replace("__ORA_DATA__", payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument(
        "--stride", type=int, default=1, help="Legacy reference captures only"
    )
    export(**vars(parser.parse_args()))
