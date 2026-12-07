"""crashmine/vn_dataset.py: the planning and fold logic (plain Python; no ffmpeg, no video files)."""

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"crashmine"
sys.path.insert(0, str(ROOT))

import vn_dataset as D  # noqa: E402, N812


def _label(video, seg, start, end, event="none", impact=None, view="ego", confidence=0.5):
    return dict(
        id=video, seg=seg, start=start, end=end, view=view, event=event, impact_s=impact, hit=None,
        time_of_day=["day"], overlays=["logo"], confidence=confidence, note="", label_file="labels_pass1.jsonl",
    )  # fmt: skip


def test_no_heavy_imports():
    tree = ast.parse((ROOT / "vn_dataset.py").read_text())
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not names & {"torch", "numpy", "cv2", "pandas"}


def test_impact_is_measured_from_the_segment_start():
    # Segment 100..130 s, impact 12.5 s into it: the clip is the 8 s before 112.5 and the 2 s after.
    assert D.event_window(100.0, 130.0, 12.5) == (104.5, 114.5, 8.0)
    # The clip never leaves the segment: impact 3 s in, segment ends 1 s after it.
    assert D.event_window(100.0, 104.0, 3.0) == (100.0, 104.0, 3.0)
    assert D.event_window(100.0, 104.0, None) is None
    assert D.event_window(100.0, 104.0, 9.0) is None  # outside the segment (an absolute time by mistake, say)


def test_event_clips_and_skips():
    labels = [
        _label("a", 1, 10.0, 40.0, "ego_collision", 20.0),
        _label("a", 2, 40.0, 50.0, "ego_near_miss", 1.0),  # under 2 s before the impact: cut but not usable
        _label("a", 3, 50.0, 60.0, "ego_near_miss", None),  # no impact time: skipped
        _label("a", 4, 60.0, 90.0, "other_crash"),  # not a class
        _label("b", 0, 0.0, 30.0, "ego_collision", 5.0, view="cctv_or_phone"),  # not first person
    ]
    clips, skipped = D.plan_labels(labels, overrides={})
    by = {c["clip"]: c for c in clips}
    assert set(by) == {"vn_a_s0001", "vn_a_s0002"}
    crash = by["vn_a_s0001"]
    assert (crash["class"], crash["src_start"], crash["src_end"], crash["event_time"], crash["usable"]) == (
        "crash", 22.0, 32.0, 8.0, 1,
    )  # fmt: skip
    assert by["vn_a_s0002"]["usable"] == 0 and by["vn_a_s0002"]["class"] == "near_miss"
    assert [s["reason"] for s in skipped] == ["no impact_s"]


def test_override_reaches_back_and_drops_the_overlapping_normal():
    labels = [
        _label("v", 5, 0.0, 30.0, "none"),
        _label("v", 6, 30.0, 34.0, "ego_collision", 0.2),
    ]
    clips, _ = D.plan_labels(labels, overrides={("v", 6): dict(start=22.0, impact=29.8, note="checked")})
    crash = next(c for c in clips if c["class"] == "crash")
    assert (crash["src_start"], crash["event_time"], crash["usable"]) == (22.0, 7.8, 1)
    normals = [c for c in clips if c["class"] == "normal"]
    assert normals and all(c["src_end"] <= 22.0 for c in normals)


def test_normal_pieces():
    assert D.normal_pieces(0.0, 31.0) == [(0.5, 10.5), (10.5, 20.5), (20.5, 30.5)]
    assert D.normal_pieces(0.0, 17.0) == [(0.5, 10.5), (10.5, 16.5)]  # a 6 s leftover is kept
    assert D.normal_pieces(0.0, 14.0) == [(0.5, 10.5)]  # a 3 s leftover is not
    assert D.normal_pieces(0.0, 5.5) == []


def test_later_label_file_wins(tmp_path):
    a, b = tmp_path / "labels_pass1.jsonl", tmp_path / "labels_pass2.jsonl"
    a.write_text(json.dumps(_label("x", 1, 0, 9, "none")) + "\n" + json.dumps(_label("x", 2, 9, 20, "none")) + "\n")
    b.write_text(json.dumps(_label("x", 1, 0, 9, "ego_near_miss", 4.0)) + "\n")
    rows = D.read_labels([a, b])
    assert [(r["seg"], r["event"], r["label_file"]) for r in rows] == [
        (1, "ego_near_miss", "labels_pass2.jsonl"),
        (2, "none", "labels_pass1.jsonl"),
    ]


def test_drives_are_capped():
    clips = D.plan_drives({"long": 3600.0, "short": 300.0}, step=30.0, most=60)
    long = [c for c in clips if c["source_video"] == "drive-long"]
    short = [c for c in clips if c["source_video"] == "drive-short"]
    assert len(long) == 60 and len(short) == 9
    assert all(20.0 <= c["src_start"] and c["src_end"] <= 3580.0 + 1e-6 for c in long)
    assert all(c["class"] == "normal" and c["usable"] == 1 for c in clips)


def _fake_clips():
    clips = []
    for v in range(11):  # 11 videos with one crash each, like pass 1
        clips.append({"source_video": f"c{v}", "class": "crash", "usable": 1})
    for v in range(30):
        clips += [{"source_video": f"n{v}", "class": "near_miss", "usable": 1}] * 2
    for v in range(40):
        clips += [{"source_video": f"c{v % 11}" if v < 11 else f"m{v}", "class": "normal", "usable": 1}] * 4
    return clips


def test_folds_are_grouped_and_stratified():
    clips = _fake_clips()
    folds = D.assign_folds(clips, 5, seed=0)
    assert set(folds.values()) == {0, 1, 2, 3, 4}
    per = {f: dict.fromkeys(D.CLASSES, 0) for f in range(5)}
    for c in clips:
        per[folds[c["source_video"]]][c["class"]] += 1  # one fold per source video by construction of `folds`
    crashes = [per[f]["crash"] for f in range(5)]
    assert sorted(crashes) == [2, 2, 2, 2, 3] and crashes[0] == 3  # fold 0 (test) has the most crashes
    assert max(per[f]["near_miss"] for f in per) - min(per[f]["near_miss"] for f in per) <= 2
    assert max(per[f]["normal"] for f in per) - min(per[f]["normal"] for f in per) <= 8
    assert D.assign_folds(clips, 5, seed=0) == folds  # deterministic
    assert [D.split_of(f) for f in range(5)] == ["test", "val", "train", "train", "train"]


def test_unusable_clips_do_not_count_for_stratification():
    clips = [{"source_video": f"u{v}", "class": "crash", "usable": 0} for v in range(5)]
    clips += [{"source_video": f"g{v}", "class": "crash", "usable": 1} for v in range(5)]
    folds = D.assign_folds(clips, 5)
    assert sorted(folds[f"g{v}"] for v in range(5)) == [0, 1, 2, 3, 4]


def test_clip_ids_are_file_safe():
    assert D.clip_id("-vNii8vXQeU", 3) == "vn_-vNii8vXQeU_s0003"
    assert D.clip_id("abc", 12, 1) == "vn_abc_s0012_n1"


def test_replays_are_skipped_and_low_confidence_is_flagged():
    labels = [
        _label("r", 1, 0.0, 30.0, "ego_collision", 20.0),
        _label("r", 2, 30.0, 60.0, "ego_collision", 20.0),
        _label("r", 3, 60.0, 90.0, "ego_near_miss", 20.0, confidence=0.45),
        _label("r", 4, 90.0, 120.0, "ego_near_miss", 1.0, confidence=0.3),
        _label("r", 5, 120.0, 150.0, "ego_collision", 20.0),
        _label("r", 6, 150.0, 180.0, "none"),
        _label("r", 7, 180.0, 210.0, "ego_collision", 20.0),
    ]
    labels[1]["note"] = "0.5x replay of the same crash"
    labels[4]["note"] = "rider hits the bonnet; then replay of approach"
    labels[5]["note"] = "zoomed replay of the queue"
    labels[6]["overlays"] = ["logo", "slowmo"]
    clips, skipped = D.plan_labels(labels, overrides={})
    by = {c["segment"]: c for c in clips if c["class"] != "normal"}
    assert sorted(by) == [1, 3, 4, 5]
    assert (by[1]["flags"], by[1]["use"]) == ("", 1) and (by[5]["flags"], by[5]["use"]) == ("", 1)
    assert (by[3]["flags"], by[3]["usable"], by[3]["use"]) == ("low_confidence", 1, 0)
    assert (by[4]["flags"], by[4]["usable"], by[4]["use"]) == ("short_pre_roll|low_confidence", 0, 0)
    assert not [c for c in clips if c["class"] == "normal"]
    assert sorted(s["seg"] for s in skipped if s["reason"].startswith("replay")) == [2, 6, 7]
    # The folds count only the clips in use.
    folds = D.assign_folds(clips, 2)
    assert set(folds) == {"r"}


def test_foreign_flag_and_vietnamese_crashes_are_spread_first():
    labels = [_label("f", 1, 0.0, 30.0, "ego_collision", 20.0), _label("f", 2, 30.0, 60.0, "ego_collision", 20.0)]
    labels[0]["note"] = "sedan hits our bumper [foreign footage, not VN roads]"
    clips, _ = D.plan_labels(labels, overrides={})
    assert [c["foreign"] for c in clips] == [1, 0]
    # 5 videos with a Vietnamese crash and 5 with a foreign one: every fold gets one of each.
    clips = [{"source_video": f"v{i}", "class": "crash", "usable": 1, "foreign": 0} for i in range(5)]
    clips += [{"source_video": f"x{i}", "class": "crash", "usable": 1, "foreign": 1} for i in range(5)]
    folds = D.assign_folds(clips, 5)
    assert sorted(folds[f"v{i}"] for i in range(5)) == [0, 1, 2, 3, 4]
    assert sorted(folds[f"x{i}"] for i in range(5)) == [0, 1, 2, 3, 4]
