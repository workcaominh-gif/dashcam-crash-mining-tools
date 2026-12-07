"""Step 4 helper: choose which segments to label, spread over all videos.

Usage:
    python3.11 data_tools/vn/select_segments.py --per-video 9 [--ids ID ...] [--out selection.jsonl]

For each video takes up to --per-video segments at evenly spaced positions through its segment list (deterministic),
so every video is represented and long compilations are sampled from beginning to end. Videos with fewer segments are
taken whole. Segments already labelled (labels_pass1.jsonl) are always kept in the selection. Writes the selection as
segments.jsonl-style rows to --out (default: selection.jsonl on the drive), and prints counts.
"""

import os
import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("CRASHMINE_ROOT", "data")) / "vn-web"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-video", type=int, default=9)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--ids-file", help="file with ids (use this for ids that start with a dash)")
    ap.add_argument("--out", default=str(ROOT / "selection.jsonl"))
    a = ap.parse_args()
    if a.ids_file:
        a.ids = Path(a.ids_file).read_text().split()
    by = defaultdict(list)
    for line in (ROOT / "segments.jsonl").read_text().splitlines():
        d = json.loads(line)
        by[d["id"]].append(d)
    labelled = set()
    lf = ROOT / "labels_pass1.jsonl"
    if lf.exists():
        labelled = {(d["id"], d["seg"]) for d in map(json.loads, lf.read_text().splitlines())}
    chosen = []
    for vid, segs in by.items():
        if a.ids and vid not in a.ids:
            continue
        n = len(segs)
        k = min(a.per_video, n)
        idx = {round((i + 0.5) * n / k - 0.5) for i in range(k)}
        idx |= {s["seg"] for s in segs if (vid, s["seg"]) in labelled}
        chosen += [segs[i] for i in sorted(idx)]
    Path(a.out).write_text("".join(json.dumps(d) + "\n" for d in chosen))
    print(len(chosen), "segments selected from", len({d["id"] for d in chosen}), "videos ->", a.out)


if __name__ == "__main__":
    main()
