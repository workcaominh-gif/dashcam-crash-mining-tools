# Vietnamese long clips for Stage 1 (`vn_long224`)

`make_long224.py` turns Vietnamese dashcam videos into the cache that `LongClips` in `eval/fcw/fcw_jepa_self.py` reads (same as `decode_long.py` makes for Nexar).

## Format
- One pickle per continuous clip: `{id}.pkl = dict(id, split="train", fps=8, jpg=[bytes...])`, 224x224 BGR area-resized (squashed like Nexar), JPEG q85, 8 fps.
- `LongClips` takes `split.json[stem] == part`, so use `split_vn.json` (stem -> "train") merged with the Nexar split. A sample is 40 consecutive frames (16 context + 24 future = 5 s) inside one pickle, so a window never crosses a pickle. Pickles are single shots (no scene cut) of 5.5 s to ~35 s (long shots are cut into <= 30 s chunks). Ids: `vn_<youtube_id>_<k>`.
- Compact form: the same clips as 224 px H.264 mp4 (8 fps, crf 20) in `mp4/`. On the box run `python3 make_long224.py --to-pkl <dir>` to rebuild `pkl/` from `mp4/` (re-encodes JPEG q85 from the mp4 frames, which adds a small H.264 loss).
- Output dir: `$CRASHMINE_ROOT/vn_long224/` with `pkl/`, `mp4/`, `index.jsonl` (per clip: source video, start_s, frames, overlay/letterbox flags, replay and duplicate-frame scores), `split_vn.json`, `excluded.json`, `summary.json`, `done/` (resume markers).

## Result (run 2026-11-27/28, 125 videos)
| item | value |
|---|---|
| hours of video in | 18.29 h |
| hours of usable continuous shots out | 15.22 h (83 %) |
| clip files | 2789 |
| disjoint 5 s windows (40 frames) | 9,911 |
| all start positions (stride 1 frame) | 329,492 |
| scene cuts found | 9,548 |
| dropped: shots < 5.5 s | 7,225 |
| dropped: replay (near duplicate of previous 60 s) | 252 chunks |
| dropped: slow motion suspected | 57 chunks |
| clips flagged overlay (static text/logo, >3 % of the frame) | 2,223 (flag only, nothing cropped) |
| clips flagged letterbox bars | 426 |

Size per hour of **input** video / per hour of **kept** video: pkl 288 / 346 MB, mp4 80 / 96 MB. Totals: pkl 5.27 GB, mp4 1.47 GB (upload the mp4 form).

Sources: `vn-web/raw`, `vn-new-2026-11-24/raw`, `vn-crash-new/raw` (only files with `.info.json` and an unchanged size for 2 minutes at run time; the download job was still adding files, so later files are picked up by a rerun).

## Method and limits
- Cuts: computed on the 8 fps 224 px frames (mean abs diff of 32x32 gray > 30, or colour histogram distance with half that diff). Two frames after and one before each cut are removed. It finds more cuts than ffmpeg `scene>0.3` (30 vs 13 on one 6 min test video), so it over-splits rather than leaks; slow dissolves are not detected explicitly.
- Replay: dHash of 1 fps frames; a chunk is dropped if >= 50 % of its hashes are within 8 bits of a frame in the previous 60 s from a different shot.
- Slow motion: only the frame-duplication stutter pattern (>40 % repeated frames and jumps in between). Smooth interpolated slow motion is not detected.
- Overlay flag: static pixels (low temporal std) with strong edges > 3 % of the frame. Dashboard or hood edges can trigger it too.
- Folds: `folds.json` was not used for exclusion; only the `split.json` val and test clips count. Held-out files without an id are excluded by file name only, so a copy of the same video under another id would not be caught.

## Leakage guard
Videos that belong to the validation or test split of the fine-tuning set, held-out drives and held-out channels are excluded by id (98 ids in the original run, 56 present in the source folders; the list is not published because it names source videos).

## Rerun on new downloads
```
python3 crashmine/make_long224.py          # skips done videos, waits 120 s for size stability
python3 crashmine/make_long224.py --dirs <other raw dir> --workers 5            # other sources
```
Needs numpy, opencv and ffmpeg. About 13x real time per worker, 5 workers (18 h of video took roughly 25 min). Source files are only read. After a rerun, `index.jsonl`, `split_vn.json`, `summary.json` are rebuilt from all done videos.
