"""Step 4a: one contact-sheet JPEG per segment, for labelling by eye.

Usage:
    python3.11 data_tools/vn/sheets.py [--segments segments.jsonl] [--ids ID ...] [--limit N] [--workers 4]

Sheet layout: 4 columns x 3 rows = 12 tiles of 300 px width (~1200 px wide). 6 tiles are evenly spaced over the
segment except its last 3 s; 6 tiles are densely sampled over the last 3 s (0.5 s apart). This ffmpeg build has no drawtext, so tiles carry no
burned-in time: read them row-major and get the times with `times(dur)` (or `sheets.py --print-times`). Output: sheets/<id>_<seg>.jpg. Sheets live on the
external drive only and are never committed.
"""

import os
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("CRASHMINE_ROOT", "data")) / "vn-web"


def times(dur: float) -> list[float]:
    tail_start = max(0.0, dur - 3.0)
    tail = [round(min(dur - 0.05, tail_start + 0.5 * k + 0.25), 2) for k in range(6)]
    head_span = max(tail_start, 0.1)
    head = [round(head_span * (k + 0.5) / 6, 2) for k in range(6)]
    return head + tail


def make(seg: dict) -> str:
    out = ROOT / "sheets" / f"{seg['id']}_{seg['seg']}.jpg"
    if out.exists():
        return out.name
    src = ROOT / "raw" / f"{seg['id']}.mp4"
    ts = times(seg["dur"])
    ins, labs = [], []
    for k, t in enumerate(ts):
        ins += ["-ss", f"{seg['start'] + t:.2f}", "-i", str(src)]
        labs.append(f"[{k}:v]scale=300:170:force_original_aspect_ratio=decrease,pad=300:170:(ow-iw)/2:(oh-ih)/2[v{k}]")
    stack = (
        "".join(f"[v{k}]" for k in range(len(ts)))
        + f"xstack=inputs={len(ts)}:layout="
        + "|".join(f"{(k % 4) * 300}_{(k // 4) * 170}" for k in range(len(ts)))
    )
    fc = ";".join(labs) + ";" + stack + "[o]"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", fc, "-map", "[o]", "-frames:v", "1", "-q:v", "4", str(out)],
        check=False,
    )  # fmt: skip
    return out.name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", default=str(ROOT / "segments.jsonl"))
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--print-times", action="store_true", help="print tile times per segment, no ffmpeg")
    a = ap.parse_args()
    (ROOT / "sheets").mkdir(exist_ok=True)
    segs = [json.loads(line) for line in Path(a.segments).read_text().splitlines()]
    if a.ids:
        segs = [s for s in segs if s["id"] in a.ids]
    if a.limit:
        segs = segs[: a.limit]
    if a.print_times:
        for s in segs:
            print(s["id"], s["seg"], times(s["dur"]))
        return
    with ThreadPoolExecutor(a.workers) as ex:
        for name in ex.map(make, segs):
            print(name, flush=True)


if __name__ == "__main__":
    main()
