"""dHash index of keyframes (one 64-bit hash per decoded keyframe, ~1 per 2-5 s) for every source video.

Usage: python3 phash_index.py [--workers 6]   -> $CRASHMINE_ROOT/aplusvn2/hashes/<source>__<id>.npz (t: float32 s, h: uint64)
Keyframe-only decoding (-skip_frame nokey) is ~50x faster than full decode. Resume: existing npz are skipped.
"""
import argparse, os, re, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

T7 = Path(os.environ.get("CRASHMINE_ROOT", "data"))
SOURCES = {
    "vn-web": T7 / "vn-web/raw", "vn-new": T7 / "vn-new-2026-11-24/raw",
    "vn-crash-new": T7 / "vn-crash-new/raw", "vn-kids-ped": T7 / "vn-kids-ped/raw",
    "holdout-drives": T7 / "holdout-drives", "holdout-crash": T7 / "holdout-crash",
    "holdout-drives-phone": T7 / "holdout-drives/phone", "holdout-crash-phone": T7 / "holdout-crash/phone",
}
OUT = T7 / "aplusvn2/hashes"


def dhash(buf: bytes) -> np.ndarray:
    a = np.frombuffer(buf, np.uint8).reshape(-1, 8, 9).astype(np.int16)
    bits = (a[:, :, 1:] > a[:, :, :-1]).reshape(len(a), 64).astype(np.uint64)
    return (bits << np.arange(64, dtype=np.uint64)).sum(1, dtype=np.uint64)


def one(job):
    src, path = job
    key = OUT / f"{src}__{path.stem.replace(' ', '_')}.npz"
    if key.exists():
        return key.name, -1
    with tempfile.TemporaryFile() as err:
        p = subprocess.run(["ffmpeg", "-nostdin", "-skip_frame", "nokey", "-i", str(path), "-an", "-sn",
                            "-vf", "scale=9:8:flags=area,format=gray,showinfo", "-fps_mode", "passthrough",
                            "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=err)
        err.seek(0)
        ts = [float(x) for x in re.findall(rb"pts_time:([0-9.]+)", err.read())]
    n = len(p.stdout) // 72
    h = dhash(p.stdout[: n * 72])
    t = np.array(ts[:n], np.float32)
    np.savez(key, t=t, h=h[: len(t)])
    return key.name, len(t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--only", default=""); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, p) for s, d in SOURCES.items() if d.exists() and (not a.only or s in a.only.split(",")) for p in sorted(d.glob("*.mp4"))]
    print(len(jobs), "videos", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (k, n) in enumerate(ex.map(one, jobs)):
            if i % 20 == 0: print(i, k, n, flush=True)
    print("done")
