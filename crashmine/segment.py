"""Step 3: split downloaded compilations into incidents with ffmpeg scene-change detection.

Usage:
    python3.11 data_tools/vn/segment.py [--threshold 0.12] [--min-len 3.0] [--ids ID ...] [--out segments.jsonl]

Cuts are the timestamps where ffmpeg's scene score exceeds the threshold. Consecutive cuts closer than
--min-len are merged into the following segment; segments shorter than --min-len are dropped. Long segments
(> --max-len, default 60 s, e.g. an uncut single dashcam clip) are kept whole but flagged. Re-running only processes videos that are not yet in the output file (delete it to start over). Output is timestamps
only (no new media files): one JSON row per segment {id, seg, start, end, dur}.
"""

import os
import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("CRASHMINE_ROOT", "data")) / "vn-web"


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=False,
    ).stdout  # fmt: skip
    return float(out.strip() or 0)


def cuts(path: Path, threshold: float) -> list[float]:
    r = subprocess.run(
        ["ffmpeg", "-nostats", "-i", str(path), "-an", "-vf", f"fps=5,scale=320:-2,select='gt(scene,{threshold})',showinfo",
         "-f", "null", "-"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    return [float(m) for m in re.findall(r"pts_time:([0-9.]+)", r.stderr)]


def segments(total: float, cut_times: list[float], min_len: float, max_len: float) -> list[dict]:
    bounds = [0.0]
    for c in cut_times:
        if c - bounds[-1] >= min_len:
            bounds.append(c)
    bounds.append(total)
    if len(bounds) > 2 and bounds[-1] - bounds[-2] < min_len:
        bounds.pop(-2)
    segs = []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        if e - s >= min_len:
            segs.append({"start": round(s, 2), "end": round(e, 2), "dur": round(e - s, 2), "long": e - s > max_len})
    return segs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.12)
    ap.add_argument("--min-len", type=float, default=3.0)
    ap.add_argument("--max-len", type=float, default=60.0)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--out", default=str(ROOT / "segments.jsonl"))
    a = ap.parse_args()
    files = sorted(p for p in (ROOT / "raw").glob("*.mp4") if "." not in p.stem)  # skip yt-dlp .fNNN temp files
    if a.ids:
        files = [f for f in files if f.stem in a.ids]
    n = 0
    done = set()
    if Path(a.out).exists():  # incremental: keep segments of videos already done (cuts are deterministic)
        done = {json.loads(line)["id"] for line in Path(a.out).read_text().splitlines()}
    files = [p for p in files if p.stem not in done]
    with open(a.out, "a") as f:
        for p in files:
            tot = duration(p)
            segs = segments(tot, cuts(p, a.threshold), a.min_len, a.max_len)
            for i, s in enumerate(segs):
                f.write(json.dumps({"id": p.stem, "seg": i, **s}) + "\n")
            n += len(segs)
            print(f"{p.stem}: {tot:6.0f}s -> {len(segs)} segments", flush=True)
    print(n, "segments ->", a.out)


if __name__ == "__main__":
    main()
