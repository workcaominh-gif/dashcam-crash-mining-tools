"""Step 4b helper: append hand labels typed as compact lines to labels_pass1.jsonl.

Usage:  python3.11 data_tools/vn/addlabels.py < lines.txt   (or heredoc). Safe for concurrent callers (flock).

One line per segment, fields separated by ';' (empty note allowed):
    id seg ; view ; event ; impact_s ; hit ; tod ; overlays ; conf ; note
view   E ego dashcam | T third-party dashcam (another car's camera) | C CCTV or phone | N not driving / graphics
event  coll (ego collision) | near (ego near-miss) | other (crash between others) | none
impact seconds from segment start, or '-' for null.   hit: car motorbike truck bus pedestrian bicycle other -
tod    day night dusk rain (comma separated allowed).  overlays: '-' or comma list from caption logo pip slowmo border
       watermark intro text.   conf 0-1.
"""

import os
import fcntl
import json
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CRASHMINE_ROOT", "data")) / "vn-web"
SEG = {(d["id"], d["seg"]): d for d in map(json.loads, (ROOT / "segments.jsonl").read_text().splitlines())}
VIEW = {"E": "ego", "T": "third_party_dashcam", "C": "cctv_or_phone", "N": "not_driving"}
EVENT = {"coll": "ego_collision", "near": "ego_near_miss", "other": "other_crash", "none": "none"}


def main() -> None:
    out = ROOT / "labels_pass1.jsonl"
    lock = open(ROOT / "work" / "labels.lock", "w")  # several labellers may call this at once
    fcntl.flock(lock, fcntl.LOCK_EX)
    seen = {}
    if out.exists():
        for line in out.read_text().splitlines():
            d = json.loads(line)
            seen[(d["id"], d["seg"])] = d
    for line in sys.stdin.read().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = [x.strip() for x in line.split(";")]
        vid, seg = p[0].split()
        key = (vid, int(seg))
        s = SEG[key]
        dash = lambda x: None if x in ("-", "") else x  # noqa: E731
        seen[key] = {
            "id": vid, "seg": int(seg), "start": s["start"], "end": s["end"],
            "view": VIEW[p[1]], "event": EVENT[p[2]],
            "impact_s": None if p[3] in ("-", "") else float(p[3]),
            "hit": dash(p[4]), "time_of_day": [t for t in p[5].split(",") if t],
            "overlays": [o for o in p[6].split(",") if o and o != "-"],
            "confidence": float(p[7]), "note": p[8] if len(p) > 8 else "",
        }  # fmt: skip
    out.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in seen.values()))
    print(len(seen), "labels in", out)
    fcntl.flock(lock, fcntl.LOCK_UN)


if __name__ == "__main__":
    main()
