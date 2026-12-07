#!/usr/bin/env python3
"""Vietnamese dashcam videos -> the "long clip" cache read by Stage 1 of eval/fcw/fcw_jepa_self.py (LongClips).

Target format (eval/fcw/decode_long.py + LongClips): one pickle per continuous clip,
    {id}.pkl = dict(id, split, fps=8, jpg=[bytes, ...])   # 224x224 BGR frames, area-resized (squashed), JPEG q85, 8 fps
plus a split json mapping the pickle stem -> "train"/"val" (LongClips keeps files whose stem is in the split json with value == part).
A sample is a random window of 40 consecutive frames (16 context + 24 future) inside ONE pickle, so every pickle must be
continuous (no scene cut) and >= 44 frames. Here one pickle = one shot, or a <= 30 s chunk of a long shot: stem "vn_{video_id}_{k:03d}".

Per video (one streaming ffmpeg pass, 8 fps 224x224):
  1. scene cuts on the 8 fps frames (small-gray MAD / colour-histogram distance); 2 frames after and 1 before each cut are trimmed;
  2. shots < 5.5 s dropped; long shots cut into chunks of <= 30 s;
  3. replay guard: a chunk whose 1 fps dHashes mostly match frames of the previous 60 s (other shots) is dropped;
  4. slow-motion guard (heuristic: repeated-frame + jump stutter; smooth interpolated slow motion is NOT detected);
  5. overlay flag: large static high-edge area (text/logo/watermark) and letterbox flag; recorded only, nothing is cropped;
  6. written as .pkl (exact Nexar format) and/or small H.264 .mp4 (224 px, 8 fps), plus index.jsonl.
Leakage guard: VN val/test source videos, holdouts and reserve==TEST queue entries are never decoded (excluded.json).
Never writes into source dirs. Resumable (per-video marker in OUT/done/).

  python3 make_long224.py                 # all default source dirs
  python3 make_long224.py --dirs DIR ...  # other dirs
  python3 make_long224.py --to-pkl OUT    # on the GPU box: rebuild OUT/pkl from OUT/mp4
"""
import argparse, glob, json, os, pickle, re, subprocess, time
from collections import deque
from multiprocessing import Pool
import numpy as np, cv2

T7 = os.environ.get("CRASHMINE_ROOT", "data")
DEFAULT_DIRS = [f"{T7}/vn-web/raw", f"{T7}/vn-new-2026-11-24/raw", f"{T7}/vn-crash-new/raw"]
OUT = f"{T7}/vn_long224"
FPS, S = 8, 224
MIN_SHOT = 44            # >= 5.5 s
CHUNK = 240              # 30 s
TRIM_AFTER, TRIM_BEFORE = 2, 1
REPLAY_WIN = 60 * FPS


def excluded_ids():
    """{id: reason}; ids are video ids or drive file stems."""
    ex = {}
    man = [json.loads(l) for l in open(f"{T7}/vn-finetune/manifest.jsonl")]
    split = json.load(open(f"{T7}/vn-finetune/split.json"))
    for m in man:
        sp = split.get(m["clip"], m["split"])
        if sp in ("val", "test"):
            src = m["source_video"]
            if m["source_kind"] == "drive":
                src = m["cut"].split("|")[0].rsplit(".", 1)[0]
            ex.setdefault(src, f"vn-finetune {sp} clips ({m['source_kind']})")
    for d in ("holdout-crash", "holdout-drives"):
        for f in glob.glob(f"{T7}/{d}/**/*.mp4", recursive=True):
            ex.setdefault(os.path.basename(f)[:-4], d + (" (phone file, by name)" if "/phone" in f else ""))
    for v in json.load(open(f"{T7}/vn_crash_queue.json"))["videos"]:
        if v.get("reserve") == "TEST":
            ex.setdefault(v["id"], "vn_crash_queue.json reserve=TEST (channel held out)")
    return ex


def stable_videos(dirs, wait):
    """{id}.mp4 with a sibling .info.json, no yt-dlp .fNNN piece, size unchanged for `wait` seconds."""
    cand = {}
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/*.mp4")):
            stem = os.path.basename(f)[:-4]
            if re.search(r"\.f\d+$", stem) or not os.path.exists(f"{d}/{stem}.info.json"):
                continue
            cand[f] = os.path.getsize(f)
    if wait > 0 and any(time.time() - os.path.getmtime(f) < wait for f in cand):
        print(f"some files changed within {wait}s; waiting {wait}s to check size stability", flush=True)
        time.sleep(wait)
    return [f for f, s in cand.items() if os.path.getsize(f) == s and time.time() - os.path.getmtime(f) >= wait]


def dhash(g):
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    return int.from_bytes(np.packbits((s[:, 1:] > s[:, :-1]).flatten()).tobytes(), "big")


def hist(f):
    h = np.concatenate([cv2.calcHist([f], [c], None, [16], [0, 256]).ravel() for c in range(3)])
    return h / h.sum()


def overlay_stats(gm):
    """gm: list of 112x112 gray. -> (static high-edge fraction, letterbox fraction)."""
    a = np.stack(gm[::2]).astype(np.float32)
    m, sd = a.mean(0), a.std(0)
    gx, gy = cv2.Sobel(m, cv2.CV_32F, 1, 0), cv2.Sobel(m, cv2.CV_32F, 0, 1)
    edge = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 1)
    static = (sd < max(2.5, 0.25 * float(np.median(sd)))) & (edge > 60)
    static = cv2.dilate(static.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    rows = float(np.mean((m.mean(1) < 12) & (sd.mean(1) < 4)))
    cols = float(np.mean((m.mean(0) < 12) & (sd.mean(0) < 4)))
    return float(static.mean()), max(rows, cols)


def slowmo_stats(gs):
    """Stutter pattern: many repeated frames next to clear jumps (frame-duplicated slow motion)."""
    a = np.stack(gs).astype(np.float32)
    d = np.abs(np.diff(a, axis=0)).mean((1, 2))
    rep = d < 0.35
    jump = d[~rep]
    ratio = float(rep.mean()) if len(d) else 0.0
    jmed = float(np.median(jump)) if len(jump) else 0.0
    return ratio, bool(ratio > 0.4 and jmed > 3.0)


def write_shot(out, stem, frames, want_pkl, want_mp4):
    sz = {}
    if want_pkl:
        jpg = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes() for f in frames]
        p = f"{out}/pkl/{stem}.pkl"
        pickle.dump(dict(id=stem, split="train", fps=FPS, jpg=jpg), open(p + ".tmp", "wb"))
        os.rename(p + ".tmp", p); sz["pkl"] = os.path.getsize(p)
    if want_mp4:
        p = f"{out}/mp4/{stem}.mp4"
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{S}x{S}", "-r", str(FPS), "-i", "-",
               "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-g", "16", "-movflags", "+faststart",
               "-f", "mp4", p + ".tmp"]
        subprocess.run(cmd, input=np.stack(frames).tobytes(), check=True)
        os.rename(p + ".tmp", p); sz["mp4"] = os.path.getsize(p)
    return sz


class Shot:
    def __init__(self, idx, start):
        self.idx, self.start, self.consumed = idx, start, 0
        self.frames, self.gs, self.gm, self.hashes = [], [], [], []   # hashes: (abs frame idx, dhash) at 1 fps


def process(args):
    path, out, want_pkl, want_mp4, cut_mad, cut_hist = args
    vid = os.path.basename(path)[:-4]
    done = f"{out}/done/{vid}.json"
    if os.path.exists(done):
        return vid, "skip", json.load(open(done))
    t0 = time.time()
    cmd = ["ffmpeg", "-loglevel", "error", "-threads", "2", "-i", path, "-vf", f"fps={FPS},scale={S}:{S}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=S * S * 3 * 16)
    fb = S * S * 3
    st = dict(frames=0, cuts=0, chunks=0, dropped_short=0, dropped_replay=0, dropped_slowmo=0, kept_shots=0, kept_frames=0,
              overlay_shots=0, letterbox_shots=0, pkl_bytes=0, mp4_bytes=0)
    recs, recent, nshots = [], deque(), [0]

    def emit(shot, take):
        fr, gs, gm = shot.frames[:take], shot.gs[:take], shot.gm[:take]
        t_a, t_b = shot.start + shot.consumed, shot.start + shot.consumed + take
        mine = [h for (fi, h) in shot.hashes if t_a <= fi < t_b]
        pool = [h for (fi, si, h) in recent if si != shot.idx and t_a - REPLAY_WIN <= fi < t_a]
        match = sum(1 for h in mine if any(bin(h ^ q).count("1") <= 8 for q in pool)) if pool else 0
        rep = match / max(len(mine), 1)
        shot.frames, shot.gs, shot.gm = shot.frames[take:], shot.gs[take:], shot.gm[take:]
        shot.hashes = [(fi, h) for (fi, h) in shot.hashes if fi >= t_b]
        shot.consumed += take
        st["chunks"] += 1
        if rep >= 0.5:
            st["dropped_replay"] += 1; return
        ratio, slow = slowmo_stats(gs)
        if slow:
            st["dropped_slowmo"] += 1; return
        ov, lb = overlay_stats(gm)
        stem = f"vn_{vid}_{len(recs):03d}"
        sz = write_shot(out, stem, fr, want_pkl, want_mp4)
        st["kept_shots"] += 1; st["kept_frames"] += take
        st["pkl_bytes"] += sz.get("pkl", 0); st["mp4_bytes"] += sz.get("mp4", 0)
        st["overlay_shots"] += ov > 0.03; st["letterbox_shots"] += lb > 0.05
        recs.append(dict(id=stem, video=vid, start_s=round(t_a / FPS, 2), n_frames=take, dur_s=round(take / FPS, 2),
                         overlay_flag=bool(ov > 0.03), overlay_frac=round(ov, 4), letterbox_flag=bool(lb > 0.05),
                         replay_match=round(rep, 3), dup_frame_ratio=round(ratio, 3), pkl_bytes=sz.get("pkl"), mp4_bytes=sz.get("mp4")))

    def flush(shot, final):
        while len(shot.frames) >= CHUNK + MIN_SHOT:
            emit(shot, CHUNK)
        if final:
            if len(shot.frames) >= MIN_SHOT:
                emit(shot, len(shot.frames))
            elif shot.consumed == 0:
                st["dropped_short"] += 1
            shot.frames, shot.gs, shot.gm = [], [], []

    shot, k, skip, pg, ph = None, 0, 0, None, None
    while True:
        buf = pr.stdout.read(fb)
        if len(buf) < fb:
            break
        f = np.frombuffer(buf, np.uint8).reshape(S, S, 3).copy()
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        g32 = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        h = hist(f)
        cut = False
        if pg is not None:
            mad = float(np.abs(g32 - pg).mean())
            hd = float(0.5 * np.abs(h - ph).sum() / 3)
            cut = mad > cut_mad or (hd > cut_hist and mad > cut_mad * 0.5)
        pg, ph = g32, h
        if shot is None or cut:
            if shot is not None:
                st["cuts"] += 1
                tb = min(TRIM_BEFORE, len(shot.frames))
                if tb:
                    del shot.frames[-tb:], shot.gs[-tb:], shot.gm[-tb:]
                flush(shot, True)
            skip = TRIM_AFTER if cut else 0
            shot = Shot(nshots[0], k + skip); nshots[0] += 1
        if k % FPS == 0:
            hh = dhash(g)
            recent.append((k, shot.idx, hh))
            if skip == 0:
                shot.hashes.append((k, hh))
        if skip > 0:
            skip -= 1; k += 1; continue
        shot.frames.append(f); shot.gs.append(g32.astype(np.uint8))
        shot.gm.append(cv2.resize(g, (112, 112), interpolation=cv2.INTER_AREA))
        while recent and recent[0][0] < k - 3 * REPLAY_WIN:
            recent.popleft()
        k += 1
        if len(shot.frames) >= CHUNK + MIN_SHOT:
            flush(shot, False)
    if shot is not None:
        flush(shot, True)
    pr.stdout.close(); rc = pr.wait()
    if rc != 0 or k == 0:
        return vid, f"ffmpeg rc={rc} frames={k}", st
    st.update(frames=k, hours_in=round(k / FPS / 3600, 4), hours_out=round(st["kept_frames"] / FPS / 3600, 4),
              files=len(recs), secs=round(time.time() - t0, 1))
    with open(f"{out}/index.jsonl.d/{vid}.jsonl", "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    json.dump(st, open(done + ".tmp", "w")); os.rename(done + ".tmp", done)
    return vid, "ok", st


def finalize(out):
    recs = []
    for f in sorted(glob.glob(f"{out}/index.jsonl.d/*.jsonl")):
        recs += [json.loads(l) for l in open(f)]
    with open(f"{out}/index.jsonl", "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    json.dump({r["id"]: "train" for r in recs}, open(f"{out}/split_vn.json", "w"))
    sts = [json.load(open(f)) for f in glob.glob(f"{out}/done/*.json")]
    h_in = sum(s.get("hours_in", 0) for s in sts)
    h_out = sum(r["n_frames"] for r in recs) / FPS / 3600
    tot = dict(videos=len(sts), hours_in=round(h_in, 2), hours_out=round(h_out, 2), files=len(recs),
               windows_disjoint_5s=sum(r["n_frames"] // 40 for r in recs), windows_all_starts=sum(max(0, r["n_frames"] - 39) for r in recs),
               pkl_gb=round(sum(r.get("pkl_bytes") or 0 for r in recs) / 1e9, 3), mp4_gb=round(sum(r.get("mp4_bytes") or 0 for r in recs) / 1e9, 3),
               overlay_files=sum(r["overlay_flag"] for r in recs), letterbox_files=sum(r["letterbox_flag"] for r in recs),
               cuts=sum(s["cuts"] for s in sts), dropped_replay=sum(s["dropped_replay"] for s in sts),
               dropped_slowmo=sum(s["dropped_slowmo"] for s in sts), dropped_short=sum(s["dropped_short"] for s in sts))
    for fmt in ("pkl", "mp4"):
        if h_in: tot[f"{fmt}_mb_per_hour_in"] = round(tot[f"{fmt}_gb"] * 1e3 / h_in, 1)
        if h_out: tot[f"{fmt}_mb_per_hour_out"] = round(tot[f"{fmt}_gb"] * 1e3 / h_out, 1)
    json.dump(tot, open(f"{out}/summary.json", "w"), indent=1)
    return tot


def to_pkl(out):
    os.makedirs(f"{out}/pkl", exist_ok=True)
    for p in sorted(glob.glob(f"{out}/mp4/*.mp4")):
        stem = os.path.basename(p)[:-4]; dst = f"{out}/pkl/{stem}.pkl"
        if os.path.exists(dst):
            continue
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", p, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
        a = np.frombuffer(raw, np.uint8).reshape(-1, S, S, 3)
        jpg = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes() for f in a]
        pickle.dump(dict(id=stem, split="train", fps=FPS, jpg=jpg), open(dst + ".tmp", "wb")); os.rename(dst + ".tmp", dst)
    print("pkl written to", f"{out}/pkl (use split_vn.json as the LongClips split mapping)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*", default=DEFAULT_DIRS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--formats", default="pkl,mp4")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--stable-wait", type=int, default=120)
    ap.add_argument("--cut-mad", type=float, default=30.0)
    ap.add_argument("--cut-hist", type=float, default=0.35)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--to-pkl", default="")
    a = ap.parse_args()
    if a.to_pkl:
        return to_pkl(a.to_pkl)
    fm = a.formats.split(",")
    for d in ("pkl", "mp4", "done", "index.jsonl.d"):
        os.makedirs(f"{a.out}/{d}", exist_ok=True)
    ex = excluded_ids()
    vids = stable_videos(a.dirs, a.stable_wait)
    found = {os.path.basename(v)[:-4]: ex[os.path.basename(v)[:-4]] for v in vids if os.path.basename(v)[:-4] in ex}
    json.dump(dict(n_excluded=len(ex), excluded=ex, found_in_source_dirs=found), open(f"{a.out}/excluded.json", "w"), indent=1, ensure_ascii=False)
    vids = [v for v in vids if os.path.basename(v)[:-4] not in ex]
    if a.limit:
        vids = vids[: a.limit]
    print(f"{len(vids)} videos to do; {len(found)} excluded found in sources; {len(ex)} excluded ids total", flush=True)
    jobs = [(v, a.out, "pkl" in fm, "mp4" in fm, a.cut_mad, a.cut_hist) for v in vids]
    with Pool(a.workers) as pool:
        for i, (vid, s, r) in enumerate(pool.imap_unordered(process, jobs)):
            if s == "ok":
                print(f"[{i + 1}/{len(jobs)}] {vid} in {r['hours_in']}h out {r['hours_out']}h files {r['files']} cuts {r['cuts']} "
                      f"replay {r['dropped_replay']} slow {r['dropped_slowmo']} ({r['secs']}s)", flush=True)
            elif s != "skip":
                print("FAIL", vid, s, flush=True)
    print(json.dumps(finalize(a.out), indent=1))


if __name__ == "__main__":
    main()
