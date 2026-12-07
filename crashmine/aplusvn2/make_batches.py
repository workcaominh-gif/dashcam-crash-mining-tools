"""Per-segment 8-frame strips + JSONL task list + voter batches (Phase B input), same layout as the 30/11 hazard-label / culprit-vote batches.

  python3 make_batches.py strips [--groups kids_ped,test_reserved,train_eligible] [--limit N] [--workers 4]   -> label/strips/<id>.jpg (resumable)
  python3 make_batches.py batches [--size 25]   -> label/batches/<group>_NNN.json (only segments whose strip exists) + label/tasks.jsonl
  python3 make_batches.py validate               -> checks label/answers/<id>.json
Strip = 2 rows x 4 frames, 8 frames evenly over the segment (centre of 8 equal slices), each frame stamped with the SOURCE-VIDEO time
(T=123.4 s, what the voter must answer in) and the segment-relative time (+3.1 s); a banner carries the clip id and the video id. Cell width 440 px.
"""
import os
import argparse, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np

T7 = Path(os.environ.get("CRASHMINE_ROOT", "data")); W = T7 / "aplusvn2/label"
CELL_W, N = 440, 8
SRC = {"kids_ped": T7 / "vn-kids-ped/raw", "train_eligible": T7 / "vn-crash-new/raw", "test_reserved": T7 / "vn-crash-new/raw"}


def strip(r):
    out = W / "strips" / f"{r['id']}.jpg"
    if out.exists(): return 0
    d = r["dur"]; times = [r["start"] + (i + 0.5) * d / N for i in range(N)]
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{r['start']:.2f}", "-i", str(SRC[r["group"]] / f"{r['video']}.mp4"), "-t", f"{d:.2f}", "-an",
                        "-vf", f"fps={N}/{d:.3f}:start_time=0,scale={CELL_W}:-2", "-frames:v", str(N), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
    if not p.stdout: return 1
    h = len(p.stdout) // (N * CELL_W * 3)
    if h == 0: return 1
    frames = np.frombuffer(p.stdout[: N * h * CELL_W * 3], np.uint8).reshape(-1, h, CELL_W, 3).copy()
    if len(frames) < N: frames = np.concatenate([frames, np.repeat(frames[-1:], N - len(frames), 0)])
    for i, f in enumerate(frames):
        cv2.rectangle(f, (0, 0), (232, 24), (0, 0, 0), -1)
        cv2.putText(f, f"T={times[i]:.1f}s  (+{times[i] - r['start']:.1f})", (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    img = np.vstack([np.hstack(frames[:4]), np.hstack(frames[4:8])])
    ban = np.zeros((26, img.shape[1], 3), np.uint8)
    cv2.putText(ban, f"clip {r['id']}   video {r['video']}   {r['start']:.1f}-{r['end']:.1f} s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), np.vstack([ban, img]), [cv2.IMWRITE_JPEG_QUALITY, 82]); return 0


def load():
    return [json.loads(l) for l in open(W / "segments.jsonl")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--groups", default="kids_ped,test_reserved,train_eligible")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--size", type=int, default=25); a = ap.parse_args()
    groups = a.groups.split(","); rows = [r for r in load() if r["group"] in groups]
    (W / "strips").mkdir(exist_ok=True)
    if a.cmd == "strips":
        todo = [r for r in rows if not (W / "strips" / f"{r['id']}.jpg").exists()]
        todo = todo[: a.limit] if a.limit else todo; bad = 0
        with ThreadPoolExecutor(a.workers) as ex:
            for i, e in enumerate(ex.map(strip, todo)):
                bad += e
                if i % 100 == 0: print(i, "/", len(todo), "failed", bad, flush=True)
        print("done", len(todo), "failed", bad)
    elif a.cmd == "batches":
        (W / "batches").mkdir(exist_ok=True); (W / "answers").mkdir(exist_ok=True); allrows = []
        for g in groups:
            have = [r for r in rows if r["group"] == g and (W / "strips" / f"{r['id']}.jpg").exists()]
            for i in range(0, len(have), a.size):
                b = [dict(clip=r["id"], image=str(W / "strips" / f"{r['id']}.jpg"), answer_file=str(W / "answers" / f"{r['id']}.json"), group=g, video=r["video"],
                          start=r["start"], end=r["end"], title=r["title"]) for r in have[i:i + a.size]]
                (W / "batches" / f"{g}_{i // a.size:03d}.json").write_text(json.dumps(b, indent=1, ensure_ascii=False))
            print(g, len(have), "strips ->", (len(have) + a.size - 1) // a.size, "batches"); allrows += [dict(r, image=str(W / "strips" / f"{r['id']}.jpg")) for r in have]
        bad = {k.split("__", 1)[1] for k in json.load(open(W.parent / "dedupe_actions.json"))["exclude_from_training"]}  # overlap a locked set: label, never train
        for r in allrows: r["dup_of_locked_set"] = r["video"] in bad
        (W / "tasks.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in allrows))
    elif a.cmd == "validate":
        seg = {r["id"]: r for r in load()}; miss = bad = ok = 0
        for r in rows:
            f = W / "answers" / f"{r['id']}.json"
            if not (W / "strips" / f"{r['id']}.jpg").exists(): continue
            if not f.exists(): miss += 1; continue
            try:
                j = json.loads(f.read_text()); assert j["clip"] == r["id"] and isinstance(j["events"], list)
                for e in j["events"]:
                    assert e["class"] in ("crash", "near_miss", "normal") and e["source"] in SOURCES and e["type"] in TYPES
                    assert r["start"] - 0.5 <= e["onset_t"] <= e["event_t"] <= r["end"] + 0.5 and e["ego_involved"] in (True, False) and e["foreign"] in (True, False)
                ok += 1
            except Exception as ex: bad += 1; print("BAD", f.name, repr(ex)[:100])
        print("ok", ok, "missing", miss, "malformed", bad)

SOURCES = {"person", "child", "bicycle", "motorbike", "car", "bus", "truck", "container_truck", "garbage_truck", "other"}
TYPES = {"crossing", "oncoming", "cut_in", "merging", "braking_ahead", "rear_end", "side_swipe", "turning", "door_opening", "other"}

if __name__ == "__main__": main()
