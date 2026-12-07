# Aggregate statistics

All numbers are copied from the original project notes (paths below are paths in the private source repo); the raw
label files and the pass-2 summary were on an external drive that is not mounted, so they were not recomputed here.

## Pass 1 (first 64 videos, 318 labelled segments)

Source: `docs/datasets/vietnam_clips.md`.

| Stage | Count |
|---|---|
| Candidate videos found by search and channel listings | 2,160 ids (643 unique from 900 search results, plus channel listings) |
| Shortlisted / downloaded | 69 videos (7.2 h) / 64 videos (6.5 h) |
| Scene-cut segments of at least 3 s | 1,515 (6.5 h) |
| Labelled by eye | 318 segments (1.53 h) |

| View and event of the 318 | Segments |
|---|---|
| ego, ego collision | 12 |
| ego, ego near-miss | 78 |
| ego, other crash | 11 |
| ego, none | 75 |
| third-party dashcam | 9 |
| CCTV or phone | 87 |
| not driving | 46 |

Label accuracy: 30 segments drawn at random were re-read blind: view agreed on 30 of 30, event on 25 of 30 (83%). Single labeller per segment; no inter-labeller agreement was recorded for pass 1 or pass 2.

## Pass 2 and the fine-tuning set

Source: `docs/datasets/vietnam_clips.md` (fine-tuning section) and `docs/recap/main-session.md` (the 95 / 1,013 figures; not checked against the pass-2 summary file on the unmounted drive).

- Labels after pass 2: 3,385 labelled segments from 142 videos, of which 95 ego collisions and 1,013 ego near-misses.
- Clips cut by `vn_dataset.py`: 2,061 in total.
- Clips in use (`use = 1`): crash 51 (10 foreign) from 28 videos, near-miss 370 (20 foreign) from 66 videos, normal 1,127 from 88 videos.
- The labels reconcile with the clips in use: crashes 95 = 21 replays skipped + 10 low confidence + 13 short pre-roll + 51 in use; near-misses 1,013 = 150 replays skipped + 404 low confidence + 86 short pre-roll + 3 without impact time + 370 in use.

Fixed split, by source video (5 folds, greedy stratification; fold 0 test, fold 1 validation, folds 2 to 4 train), crash / near-miss / normal clips:

| Split | Crash | Near-miss | Normal |
|---|---|---|---|
| train | 24 | 222 | 677 |
| val | 18 | 74 | 225 |
| test | 9 | 74 | 225 |

Rules that dropped or flagged clips: replays and slow motion are not cut; fewer than 2 s before the impact is cut but `usable = 0`; confidence below 0.5 is cut and flagged (`use = 0`); footage that is clearly foreign is flagged `foreign = 1`.

## Long-clip cache for self-supervised work (`make_long224.py`, run 27 to 28 Nov 2026)

Source: `data_tools/vn/LONG224.md` (copied to `docs/long224_notes.md`).

125 videos, 18.29 h in, 15.22 h of usable continuous shots out (83%), 2,789 clip files, 9,911 disjoint 5 s windows, 9,548 scene cuts found; dropped: shots shorter than 5.5 s (7,225), replays (252 chunks), suspected slow motion (57 chunks); overlay flagged on 2,223 clips and letterbox on 426.

## Second-generation pool checks (`crashmine/aplusvn2/`)

Source: `docs/research/aplusvn2_phaseA_data_2026-12-05.md`. Near-duplicate videos are found by perceptual hashes of key frames. 13 videos share footage with a held-out video; within the new pool, 218 pairs of videos from one source collection and 36 from another re-use each other's footage (compilations repeat incidents), so segment-level dedupe is needed before training. 7,152 labelling tasks were prepared, 42 flagged as duplicates of the locked sets.
