"""Vietnamese fine-tuning clips for a downstream collision-prediction student, cut in the layout `fcw_student.train_rows` reads.

Plain Python + ffmpeg/ffprobe (no torch, no numpy). Re-runnable: clips that already exist with the same cut are kept,
the manifest, the folds and the split are rebuilt from scratch on every run, clips no longer in the manifest are removed.

Sources
  labels   every `labels_pass*.jsonl` in --src (or the files given with --labels); a later file wins on (id, seg).
           One JSON per labelled scene-cut segment: id, seg, start, end (seconds in raw/<id>.mp4), view, event,
           impact_s (seconds FROM THE SEGMENT START), hit, time_of_day, overlays, confidence, note.
  drives   long Vietnamese drives without crashes (--drives folder, --drive-names): a 10 s clip every --drive-step
           seconds, at most --drive-max per drive.

Classes (only view == "ego" is used)
  crash      event ego_collision  -> train/positive/   clip = [impact - PRE, impact + POST] inside the segment
  near_miss  event ego_near_miss  -> train/near_miss/  same window around impact_s; no impact_s -> skipped.jsonl
  normal     event none           -> train/negative/   the segment in CLIP-second pieces, plus the drive samples

Why these numbers (fcw_student.py): the loader caches the T_TRAIN = 40 frames at 8 fps (5 s) that END at
`time_of_event`; a 16-frame window is "yes" when it ends within WINDOW = 1.5 s before the event and "no" when it ends
SAFE = 2.5 s or more before it. So a clip needs 5 s before the impact to give both kinds of window, and at least 2 s
(16 frames) to give any; PRE = 8 s leaves room for the +-1 s error of the hand-labelled impact time. Event clips with
less than MIN_PRE seconds before the impact are still cut but marked usable = 0 (decode_rgb would return None).

Columns that decide what is used: `usable` (1 = the loader can cache it), `flags` (short_pre_roll, low_confidence) and
`use` (1 = usable and not flagged; the folds are stratified on these, and metadata.csv lists only these).
Confidence floor CONF_FLOOR = 0.5: the label schema calls 0.5 or less a guess, pass 2 gave 0.45 or less to "contact
plausible but not seen", and in the pass-1 second look the labels at or below 0.5 were near a coin flip. Such clips
are neither clean positives nor clean hard negatives, so they are cut and kept in the manifest with the flag, but
left out of training and scoring unless vn_finetune.py is run with a lower --min-confidence.
`foreign` = 1 when the labeller's note says the footage is not from Vietnamese roads (foreign clips with Vietnamese
captions). They stay in the set and are used for training; vn_finetune.py reports the held-out scores on the
Vietnamese-only clips (and, apart, with the foreign ones).
Replays, slow motion, freeze frames and teasers (REPLAY, or the overlay `slowmo`) are not cut: see skipped.jsonl.

Output (--out)
  train/positive/*.mp4 + metadata.csv   (file_name, time_of_event, time_of_alert: the Nexar train columns)
  train/near_miss/*.mp4 + metadata.csv  (same columns)
  train/negative/*.mp4 + metadata.csv
  manifest.csv, manifest.jsonl          one row per clip (see FIELDS)
  split.json                            {clip id: train | val | test}, the `split` argument of fcw_student.train_rows
  folds.json                            {source video: fold}, grouped by source video, stratified greedily
  skipped.jsonl                         labelled ego events that could not be cut, with the reason
  summary.json                          counts per class, fold and split

  python3 crashmine/vn_dataset.py                       # cut what is missing, rebuild manifest and folds
  python3 crashmine/vn_dataset.py --dry-run             # counts only
  python3 crashmine/vn_dataset.py --sheets 12           # + contact sheets of 12 clips per class (--out/sheets)
  python3 crashmine/vn_dataset.py --zip                 # + <out>.zip (stored, not compressed) for Drive
"""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = os.environ.get("CRASHMINE_ROOT", "data")      # raw videos, labels, cut clips: never in git
SRC = f"{ROOT}/vn-web"
DRIVES = f"{ROOT}/drives"
OUT = f"{ROOT}/vn-finetune"
DRIVE_NAMES = tuple(os.environ.get("CRASHMINE_DRIVES", "").split(",")) if os.environ.get("CRASHMINE_DRIVES") else ()   # names of long crash-free drives in DRIVES
DRIVE_TIME_OF_DAY = {"hcm-night": ["night"]}  # Others: day (checked on the contact sheets).

PRE, POST = 8.0, 2.0  # Seconds of an event clip before / after the impact.
MIN_PRE = 2.0  # Less than this before the impact: no 16-frame window can end at the impact.
FULL_PRE = 5.0  # T_TRAIN / FPS of fcw_student: the cached 5 s; below it the clip is usable but short.
CLIP = 10.0  # Length of a normal clip (= PRE + POST).
MIN_NORMAL = 5.0  # A shorter leftover of a normal segment is dropped.
EDGE = 0.5  # Trimmed from both ends of a normal segment (scene-cut transitions).
HEIGHT = 480  # Clips are scaled down to this height at most (the raw videos are <= 480p; the model sees 224 px).
FOLDS = 5
CONF_FLOOR = 0.5  # Events labelled below this are cut but flagged low_confidence and left out by default (see below).
# A replay, slow-motion or freeze-frame copy of an incident is left out (skipped.jsonl): its motion is not real time,
# and the original is usually another segment of the same video. "then replay" = the original with a replay appended,
# whose labelled impact is the original's: kept.
REPLAY = re.compile(
    r"replay|slow[- ]?mo|slow motion|slowed|\b0\.\d+x|freeze[- ]?frame|teaser|repeat of|^repeat:|rewind", re.I
)
REPLAY_KEPT = re.compile(r"then (a )?(zoomed )?replay|followed by (a )?replay", re.I)
DRIVE_MAX = 120  # At most this many clips from one drive (the step grows for a long drive), so no fold is one drive.
# Event clips whose scene-cut segment starts AT the impact (the cut detector fired on the crash itself) need the end of
# the previous segment: give them in a JSON file {"<video id>:<segment>": {"start": s, "impact": s, "note": "..."}},
# times in seconds of the raw video, checked by eye, and pass it in VN_OVERRIDES. The public release ships none.
OVERRIDES = {}
if os.environ.get("VN_OVERRIDES"):
    OVERRIDES = {(k.rsplit(":", 1)[0], int(k.rsplit(":", 1)[1])): v for k, v in json.load(open(os.environ["VN_OVERRIDES"])).items()}
CLASSES = ("crash", "near_miss", "normal")
STRATA = ("crash_vn", "crash", "near_miss", "normal")  # Folds balance Vietnamese crashes first, then every crash.
FOREIGN = re.compile(r"foreign", re.I)  # The labellers' note for footage that is not from Vietnamese roads.
FOLDER = {"crash": "positive", "near_miss": "near_miss", "normal": "negative"}
EVENT_CLASS = {"ego_collision": "crash", "ego_near_miss": "near_miss", "none": "normal"}
FIELDS = (
    "clip",
    "file",
    "class",
    "source_video",
    "source_kind",
    "segment",
    "src_start",
    "src_end",
    "duration",
    "event_time",
    "pre_roll",
    "usable",
    "flags",
    "use",
    "foreign",
    "hit",
    "time_of_day",
    "overlays",
    "confidence",
    "fold",
    "split",
    "width",
    "height",
    "fps",
    "frames",
    "label_file",
    "note",
)


# ----------------------------------------------------------------------------- labels -> planned clips


def read_labels(paths):
    """Every label row of the given files; a later file replaces an earlier row with the same (id, seg)."""
    rows = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                r["label_file"] = Path(path).name
                rows[(r["id"], int(r["seg"]))] = r
    return [rows[k] for k in sorted(rows)]


def clip_id(video, seg, piece=None):
    """File-safe and never starting with "-" (some video ids do)."""
    base = f"vn_{video}_s{int(seg):04d}"
    return base if piece is None else f"{base}_n{piece}"


def event_window(start, end, impact_s, pre=PRE, post=POST):
    """(clip start, clip end, event time inside the clip) in source seconds, or None.
    `impact_s` is measured from the segment start; the clip never leaves the segment (it is one scene)."""
    if impact_s is None:
        return None
    impact = start + float(impact_s)
    if not start - 1e-6 <= impact <= end + 1e-6:
        return None
    a, b = max(start, impact - pre), min(end, impact + post)
    return round(a, 3), round(b, 3), round(impact - a, 3)


def normal_pieces(start, end, clip=CLIP, edge=EDGE, minimum=MIN_NORMAL):
    """Non-overlapping pieces of `clip` seconds inside [start + edge, end - edge]; a last piece >= `minimum` is kept."""
    a, b, out = start + edge, end - edge, []
    while b - a >= clip - 1e-6:
        out.append((round(a, 3), round(a + clip, 3)))
        a += clip
    if b - a >= minimum:
        out.append((round(a, 3), round(b, 3)))
    return out


def drop_overlapping_normals(clips):
    """A normal piece that overlaps an event clip of the same source video is dropped (an event clip may reach back
    into the previous segment through OVERRIDES)."""
    events = [c for c in clips if c["class"] != "normal"]
    return [
        c
        for c in clips
        if c["class"] != "normal"
        or not any(
            e["source_video"] == c["source_video"] and e["src_start"] < c["src_end"] and c["src_start"] < e["src_end"]
            for e in events
        )
    ]


def is_replay(label):
    note = label.get("note") or ""
    if "slowmo" in (label.get("overlays") or []):
        return True
    return bool(REPLAY.search(note)) and not REPLAY_KEPT.search(note)


def plan_labels(labels, min_confidence=0.0, overrides=None, floor=CONF_FLOOR):
    """Planned clips and skipped rows from the hand labels."""
    overrides = OVERRIDES if overrides is None else overrides
    clips, skipped = [], []
    for r in labels:
        if r.get("view") != "ego" or r.get("event") not in EVENT_CLASS:
            continue
        cls = EVENT_CLASS[r["event"]]
        common = dict(
            source_video=r["id"],
            source_kind="compilation",
            segment=int(r["seg"]),
            hit=r.get("hit") or "",
            time_of_day="|".join(r.get("time_of_day") or []),
            overlays="|".join(r.get("overlays") or []),
            confidence=r.get("confidence"),
            label_file=r["label_file"],
            note=r.get("note") or "",
            foreign=int(bool(FOREIGN.search(r.get("note") or ""))),
        )
        common["class"] = cls
        why = None
        if (r.get("confidence") or 0) < min_confidence:
            why = f"confidence below {min_confidence}"
        elif is_replay(r):
            why = "replay, slow motion, freeze frame or teaser"
        elif cls != "normal":
            o = overrides.get((r["id"], int(r["seg"])))
            if o:
                w = (o["start"], round(min(r["end"], o["impact"] + POST), 3), round(o["impact"] - o["start"], 3))
                common["note"] += f" [override: {o['note']}]"
            else:
                w = event_window(r["start"], r["end"], r.get("impact_s"))
            if w is None:
                why = "no impact_s" if r.get("impact_s") is None else "impact_s outside the segment"
            else:
                a, b, t = w
                flags = ["short_pre_roll"] if t < MIN_PRE else []
                flags += ["low_confidence"] if (r.get("confidence") or 0) < floor else []
                clips.append(
                    dict(
                        common,
                        clip=clip_id(r["id"], r["seg"]),
                        src_start=a,
                        src_end=b,
                        event_time=t,
                        pre_roll=t,
                        usable=int(t >= MIN_PRE),
                        flags="|".join(flags),
                        use=int(not flags),
                    )
                )
        else:
            pieces = normal_pieces(r["start"], r["end"])
            if not pieces:
                why = f"normal segment shorter than {MIN_NORMAL + 2 * EDGE} s"
            for k, (a, b) in enumerate(pieces):
                clips.append(
                    dict(
                        common,
                        clip=clip_id(r["id"], r["seg"], k),
                        src_start=a,
                        src_end=b,
                        event_time="",
                        pre_roll="",
                        usable=1,
                        flags="",
                        use=1,
                    )
                )
        if why:
            skipped.append(dict(id=r["id"], seg=r["seg"], event=r["event"], reason=why, confidence=r.get("confidence")))
    return drop_overlapping_normals(clips), skipped


def plan_drives(durations, step, clip=CLIP, margin=20.0, most=DRIVE_MAX):
    """One `clip`-second normal clip every `step` seconds of each long drive (a longer step when that would give
    more than `most` clips). durations: {name: seconds}."""
    clips = []
    for name in sorted(durations):
        usable = durations[name] - 2 * margin - clip
        if usable < 0:
            continue
        count = int(usable // step) + 1
        step_here = step
        if most and count > most:
            count, step_here = most, usable / (most - 1) if most > 1 else step
        for k in range(count):
            t = margin + k * step_here
            clips.append(
                {
                    "clip": f"vn_drive-{name}_t{int(t):05d}",
                    "class": "normal",
                    "source_video": f"drive-{name}",
                    "source_kind": "drive",
                    "segment": k,
                    "src_start": round(t, 1),
                    "src_end": round(round(t, 1) + clip, 3),
                    "event_time": "",
                    "pre_roll": "",
                    "usable": 1,
                    "flags": "",
                    "use": 1,
                    "foreign": 0,
                    "hit": "",
                    "time_of_day": "|".join(DRIVE_TIME_OF_DAY.get(name, ["day"])),
                    "overlays": "watermark",  # A small channel badge, bottom right, in all four drives.
                    "confidence": "",
                    "label_file": "",
                    "note": "long drive, no crash; not labelled segment by segment",
                }
            )
    return clips


# ----------------------------------------------------------------------------- folds


def assign_folds(clips, folds=FOLDS, seed=0):
    """{source video: fold}. Every clip of a source video is in one fold. Greedy stratification: videos with the
    rarest class first (crash, then near-miss, then normal), each to the fold that has the least of what it brings.
    Only clips with use = 1 are counted. Deterministic for a given set of clips and seed."""
    per = {}
    for c in clips:
        counts = per.setdefault(c["source_video"], dict.fromkeys(STRATA, 0))
        used = int(c.get("use", c["usable"]))
        counts[c["class"]] += used
        if c["class"] == "crash" and not c.get("foreign"):
            counts["crash_vn"] += used

    def tie(video):
        return hashlib.sha256(f"{seed}:{video}".encode()).hexdigest()

    order = sorted(per, key=lambda v: tuple(-per[v][k] for k in STRATA) + (tie(v),))
    totals = [dict.fromkeys(STRATA, 0) for _ in range(folds)]
    out = {}
    for video in order:
        brings = [k for k in STRATA if per[video][k]]
        best = min(
            range(folds),
            key=lambda f: tuple(totals[f][k] for k in brings) + (sum(totals[f].values()), f),
        )
        out[video] = best
        for k in STRATA:
            totals[best][k] += per[video][k]
    # Fold 0 (the test part of the fixed split) and fold 1 (val) are the folds with the most crashes.
    rank = sorted(range(folds), key=lambda f: tuple(-totals[f][k] for k in STRATA) + (f,))
    renumber = {old: new for new, old in enumerate(rank)}
    return {video: renumber[f] for video, f in out.items()}


def split_of(fold):
    """One fixed split from the folds: fold 0 = test, fold 1 = val, the rest = train."""
    return "test" if fold == 0 else "val" if fold == 1 else "train"


def summarise(clips):
    out = {"clips": len(clips), "by_class": {}, "by_fold": {}, "by_split": {}, "source_videos": {}}
    for c in clips:
        k = c["class"] if c["use"] else c["class"] + "_" + c["flags"].split("|")[0]
        out["by_class"][k] = out["by_class"].get(k, 0) + 1
        for key, value in (("by_fold", str(c["fold"])), ("by_split", c["split"])):
            d = out[key].setdefault(value, {})
            d[k] = d.get(k, 0) + 1
    for cls in CLASSES:
        out["source_videos"][cls] = len({c["source_video"] for c in clips if c["class"] == cls and c["use"]})
    out["by_fold"] = dict(sorted(out["by_fold"].items()))
    used = [c for c in clips if c["use"]]
    out["foreign_in_use"] = {k: sum(c["class"] == k and c["foreign"] for c in used) for k in CLASSES}
    out["vietnamese_crashes_by_fold"] = {
        f: sum(c["class"] == "crash" and not c["foreign"] and str(c["fold"]) == f for c in used) for f in out["by_fold"]
    }
    out["normal_hours"] = round(sum(float(c["duration"]) for c in clips if c["class"] == "normal") / 3600, 3)
    return out


# ----------------------------------------------------------------------------- ffmpeg


def probe(path):
    """(width, height, fps, duration seconds, frames) of the first video stream."""
    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_read_packets:format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    j = json.loads(r.stdout)
    s = j["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return (
        int(s["width"]),
        int(s["height"]),
        round(float(num) / float(den), 3),
        float(j["format"]["duration"]),
        int(s.get("nb_read_packets") or 0),
    )


def cut_signature(c, source):
    """What decides the pixels of a clip: if it changes (a revised impact time, say), the clip is cut again."""
    return f"{Path(source).name}|{c['src_start']}|{c['src_end']}|h{HEIGHT}"


def cut(source, dst, start, end):
    """Re-encode [start, end] of `source` without audio, at most HEIGHT px high, constant frame rate. Frame-accurate
    (the seek is before -i and the stream is re-encoded). Written to a temporary name, then renamed."""
    tmp = dst.with_name(dst.stem + ".part.mp4")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(source),
        "-t",
        f"{end - start:.3f}",
        "-an",
        "-sn",
        "-vf",
        f"scale=-2:'min({HEIGHT},ih)'",
        "-fps_mode",
        "cfr",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "2",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size < 1000:
        tmp.unlink(missing_ok=True)
        return r.stderr.strip()[-300:] or "empty output"
    os.replace(tmp, dst)
    return None


def sheet(clip_path, dst, start, tiles=8, step=0.5):
    """Contact sheet: `tiles` frames every `step` seconds from `start` (seconds in the clip), left to right."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-i",
        str(clip_path),
        "-vf",
        f"fps={1 / step},scale=320:180,tile={tiles // 2}x2",
        "-frames:v",
        "1",
        str(dst),
    ]
    return subprocess.run(cmd, capture_output=True, text=True).returncode == 0


# ----------------------------------------------------------------------------- build


def build(args, log=print):
    src, out = Path(args.src), Path(args.out)
    label_files = [Path(p) for p in args.labels] if args.labels else sorted(src.glob("labels_pass*.jsonl"))
    if not label_files:
        sys.exit(f"no labels_pass*.jsonl in {src}")
    labels = read_labels(label_files)
    log(f"label files: {[p.name for p in label_files]} -> {len(labels)} labelled segments")
    clips, skipped = plan_labels(labels, args.min_confidence, floor=args.confidence_floor)

    sources, missing = {}, set()
    for c in clips:
        p = src / "raw" / f"{c['source_video']}.mp4"
        if p.exists():
            sources[c["source_video"]] = p
        else:
            missing.add(c["source_video"])
    for v in sorted(missing):
        skipped.append(dict(id=v, seg=None, event=None, reason="raw video missing", confidence=None))
    clips = [c for c in clips if c["source_video"] in sources]

    drive_len = {}
    for name in args.drive_names:
        p = Path(args.drives) / f"{name}.mp4"
        if p.exists():
            drive_len[name] = probe(p)[3]
            sources[f"drive-{name}"] = p
        else:
            log(f"drive not found, skipped: {p}")
    clips += plan_drives(drive_len, args.drive_step, most=args.drive_max)

    folds = assign_folds(clips, args.folds, args.seed)
    for c in clips:
        c["fold"] = folds[c["source_video"]]
        c["split"] = split_of(c["fold"])
        c["file"] = f"train/{FOLDER[c['class']]}/{c['clip']}.mp4"
        c["duration"] = round(c["src_end"] - c["src_start"], 3)
        c["cut"] = cut_signature(c, sources[c["source_video"]])
    assert len({c["clip"] for c in clips}) == len(clips), "clip ids are not unique"
    if args.dry_run:
        log(json.dumps(summarise(clips), indent=1))
        log(f"skipped: {len(skipped)}")
        return clips, skipped

    for folder in FOLDER.values():
        (out / "train" / folder).mkdir(parents=True, exist_ok=True)
    old = {}
    if (out / "manifest.jsonl").exists():
        for line in (out / "manifest.jsonl").read_text().splitlines():
            r = json.loads(line)
            old[r["clip"]] = r
    # Cuts finished by a run that was interrupted before it wrote the manifest (one line per finished clip).
    journal = out / "cuts.jsonl"
    done_cut = {k: v.get("cut") for k, v in old.items()}
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:  # A line cut short by the interruption.
                continue
            done_cut[r["clip"]] = r["cut"]
    todo = [c for c in clips if not (out / c["file"]).exists() or done_cut.get(c["clip"]) != c["cut"]]
    log(f"clips planned: {len(clips)}, to cut now: {len(todo)}, kept from earlier runs: {len(clips) - len(todo)}")

    def work(c):
        dst = out / c["file"]
        error = cut(sources[c["source_video"]], dst, c["src_start"], c["src_end"])
        return c, error

    failed = set()
    with ThreadPoolExecutor(max(1, args.workers)) as pool, open(journal, "a") as done:
        for n, (c, error) in enumerate(pool.map(work, todo), 1):
            if not error:
                done.write(json.dumps(dict(clip=c["clip"], cut=c["cut"])) + "\n")
                done.flush()
            if error:
                failed.add(c["clip"])
                skipped.append(
                    dict(
                        id=c["source_video"],
                        seg=c["segment"],
                        event=c["class"],
                        reason="ffmpeg: " + error,
                        confidence=c["confidence"],
                    )
                )
            if n % 50 == 0 or n == len(todo):
                log(f"cut {n}/{len(todo)}")
    clips = [c for c in clips if c["clip"] not in failed]

    def measure(c):
        o = old.get(c["clip"])
        if o and o.get("cut") == c["cut"] and o.get("frames") and c not in todo:
            return {k: o[k] for k in ("width", "height", "fps", "frames")}
        w, h, fps, _, frames = probe(out / c["file"])
        return dict(width=w, height=h, fps=fps, frames=frames)

    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        for c, m in zip(clips, pool.map(measure, clips)):
            c.update(m)

    keep = {c["file"] for c in clips}
    removed = 0
    for folder in FOLDER.values():
        for p in (out / "train" / folder).glob("*.mp4"):
            if f"train/{folder}/{p.name}" not in keep:
                p.unlink()
                removed += 1
    if removed:
        log(f"removed {removed} clips that are no longer in the manifest")

    write_outputs(out, clips, skipped, folds, label_files, args)
    journal.unlink(missing_ok=True)  # The manifest now records every cut.
    log(json.dumps(summarise(clips), indent=1))
    log(f"skipped: {len(skipped)} (see skipped.jsonl)")
    if args.sheets:
        make_sheets(out, clips, args.sheets, log)
    if args.zip:
        make_zip(out, clips, log)
    return clips, skipped


def write_outputs(out, clips, skipped, folds, label_files, args):
    clips.sort(key=lambda c: (CLASSES.index(c["class"]), c["clip"]))
    with open(out / "manifest.jsonl", "w") as f:
        for c in clips:
            f.write(json.dumps({k: c.get(k, "") for k in FIELDS + ("cut",)}, ensure_ascii=False) + "\n")
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(clips)
    for cls, folder in FOLDER.items():
        with open(out / "train" / folder / "metadata.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file_name", "time_of_event", "time_of_alert"])  # The columns fcw_student.train_rows reads.
            for c in clips:
                if c["class"] == cls and c["use"]:
                    w.writerow([f"{c['clip']}.mp4", c["event_time"], ""])
    (out / "split.json").write_text(json.dumps({c["clip"]: c["split"] for c in clips}, indent=0))
    (out / "folds.json").write_text(json.dumps(dict(sorted(folds.items())), indent=0))
    with open(out / "skipped.jsonl", "w") as f:
        for s in skipped:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    summary = summarise(clips)
    summary.update(
        label_files=[p.name for p in label_files],
        skipped=len(skipped),
        settings=dict(
            pre_s=PRE,
            post_s=POST,
            min_pre_s=MIN_PRE,
            clip_s=CLIP,
            max_height=HEIGHT,
            folds=args.folds,
            seed=args.seed,
            drive_step_s=args.drive_step,
            drive_max=args.drive_max,
            drives=list(args.drive_names),
            min_confidence=args.min_confidence,
            confidence_floor=args.confidence_floor,
        ),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


def make_sheets(out, clips, per_class, log=print):
    """Contact sheets for a look by eye: events from 3 s before the impact to 0.5 s after it (8 tiles, 0.5 s apart:
    the 7th tile is the labelled impact), normal clips from their start (8 tiles, 1 s apart)."""
    folder = out / "sheets"
    folder.mkdir(exist_ok=True)
    done = 0
    for cls in CLASSES:
        chosen = [c for c in clips if c["class"] == cls and c["use"]]
        chosen.sort(key=lambda c: hashlib.sha256(c["clip"].encode()).hexdigest())
        for c in chosen if cls == "crash" else chosen[:per_class]:
            dst = folder / f"{cls}_{c['clip']}.jpg"
            if dst.exists():
                continue
            if cls == "normal":
                done += sheet(out / c["file"], dst, 0.0, step=1.0)
            else:
                done += sheet(out / c["file"], dst, float(c["event_time"]) - 3.0)
    log(f"contact sheets written: {done} -> {folder}")


def make_zip(out, clips, log=print):
    """<out>.zip next to the folder: clips stored without compression (they are already H.264), plus the tables."""
    dst = out.with_suffix(".zip")
    tmp = dst.with_suffix(".zip.part")
    names = ["manifest.csv", "manifest.jsonl", "split.json", "folds.json", "skipped.jsonl", "summary.json"]
    names += [f"train/{folder}/metadata.csv" for folder in FOLDER.values()] + [c["file"] for c in clips]
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for name in names:
            z.write(out / name, f"{out.name}/{name}")
    os.replace(tmp, dst)
    log(f"zip: {dst} ({dst.stat().st_size / 2**20:.1f} MiB, {len(names)} files)")
    return dst


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--src", default=SRC, help="folder with raw/<id>.mp4 and labels_pass*.jsonl")
    p.add_argument("--labels", nargs="*", help="label files (default: every labels_pass*.jsonl in --src)")
    p.add_argument("--drives", default=DRIVES, help="folder with the long normal drives")
    p.add_argument("--drive-names", nargs="*", default=list(DRIVE_NAMES))
    p.add_argument("--confidence-floor", type=float, default=CONF_FLOOR, help="events below it are flagged, not used")
    p.add_argument("--drive-step", type=float, default=10.0, help="one normal clip every N seconds of a drive")
    p.add_argument("--drive-max", type=int, default=DRIVE_MAX, help="at most N clips from one drive")
    p.add_argument("--out", default=OUT)
    p.add_argument("--folds", type=int, default=FOLDS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-confidence", type=float, default=0.0, help="drop labels below this (default: keep all)")
    p.add_argument("--workers", type=int, default=2, help="ffmpeg processes at a time (at most 4)")
    p.add_argument("--sheets", type=int, default=0, help="contact sheets: every crash + N clips of the other classes")
    p.add_argument("--zip", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    args.workers = min(4, args.workers)
    build(args)


if __name__ == "__main__":
    main()
