# dashcam-crash-mining-tools

Tools for building a Vietnamese crash and near-miss clip set from public dashcam compilations: scene-cut detection, contact sheets for labelling, a label schema, clip cutting around the impact, a train/val/test split by source video, and near-duplicate detection. **No footage, no video identifiers, no links and no source lists are published**; this repo has the code, the label schema and aggregate statistics only. In the original run, 142 videos were labelled (3,385 segments; 95 ego collisions and 1,013 ego near-misses), and 2,061 clips were cut, of which 421 crash or near-miss clips were clean enough to train on.

## Demo

There is no footage to show. The schema example in `docs/label_schema.md` and the counts in `docs/dataset_stats.md` are the demo. A contact sheet is a 12-tile image of one segment that a labeller reads left to right; those sheets contain third-party footage and are not published.

## Results

What the pipeline produced (original run; numbers copied from the project notes, not recomputed).[^1]

| Quantity | Value |
|---|---|
| Videos downloaded in pass 1 / labelled in pass 2 | 64 / 142 |
| Labelled segments after pass 2 | 3,385 |
| Ego collision / ego near-miss labels after pass 2 | 95 / 1,013 |
| Clips cut | 2,061 |
| Clips in use after filters: crash / near-miss / normal | 51 / 370 / 1,127 |
| Split by source video, crash / near-miss / normal | train 24 / 222 / 677, val 18 / 74 / 225, test 9 / 74 / 225 |
| Label accuracy, 30-segment blind re-check (pass 1) | view 30 of 30, event 25 of 30 |

There is no baseline: this is data tooling, and no model result is claimed here.

## What worked and what failed

Worked:
- Splitting by source video kept every video in one fold, which matters because compilations repeat clips.
- Counting stages made the funnel auditable: the 95 crash and 1,013 near-miss labels reconcile exactly with the 51 and 370 clips in use once replays, low-confidence labels, short pre-roll and missing impact times are subtracted (see `docs/dataset_stats.md`).
- Contact sheets of 8 to 12 tiles were enough for an agent or a person to label view and event for most segments.

Failed or weak:
- Few real ego collisions: 51 clips in use, 41 of them Vietnamese, 8 or 9 per fold, so a crash metric moves in steps of about 11 points. 21 of the 51 are at confidence 0.5 to 0.55.
- Labels are by one labeller per segment (agents on contact sheets, plus a person for the 30-segment check). Near-miss labels were about 75 to 85% right in the pass-1 re-check; impact times are good to about 1 to 2 s.
- Scene cuts are not clip boundaries: some segments hold two clips or half a clip.
- Replays are caught only through labellers' notes or the slow-motion overlay; an unnoted replay stays in the set.
- Almost every event clip carries a channel logo, captions or drawn arrows, so a model can learn the editing style. 684 of the normal clips come from the same compilations to counter this; it is not a cure.
- Near-duplicates across channels were checked crudely; a re-cropped or re-timed copy would be missed.
- The two-voter agreement protocol of the second labelling generation is documented, but its agreement rates are not in this repo (not measured here).

## How it works

```mermaid
flowchart LR
  V[source videos] --> S[segment.py: scene cuts, min 3 s]
  S --> P[select_segments.py: spread over videos]
  P --> C[sheets.py: 12-tile contact sheet]
  C --> L[labels: addlabels.py or voter batches]
  L --> D[vn_dataset.py: cut clips around impact, flag, folds by source video]
  V --> H[aplusvn2: perceptual hashes, near-duplicate videos]
  H --> D
```

Event clips run from 8 s before the impact to 2 s after it and never leave the scene-cut segment. Normal clips are 10 s pieces of segments labelled `none` plus samples of long crash-free drives. A confidence floor of 0.5 decides what is trained on. Details are in the docstring of `crashmine/vn_dataset.py` and in `docs/`.

## How to run

```bash
pip install -r requirements.txt            # ffmpeg and ffprobe must be on PATH
scripts/run_tests.sh                       # 12 tests: windows, folds, flags (no video needed)
export CRASHMINE_ROOT=/path/to/workdir     # raw videos in vn-web/raw, labels in vn-web/labels_pass*.jsonl
python3 crashmine/segment.py               # scene cuts -> segments.jsonl
python3 crashmine/select_segments.py --per-video 9
python3 crashmine/sheets.py --segments selection.jsonl
python3 crashmine/addlabels.py < lines.txt # type hand labels (format in its docstring)
python3 crashmine/vn_dataset.py --dry-run  # counts only; without --dry-run it cuts clips and writes manifest, folds, split
```

Source videos are not provided and no downloader is included. `CRASHMINE_DRIVES` names the long crash-free drives and `VN_OVERRIDES` points to an optional JSON file of hand-corrected impact windows. I changed the paths to environment variables for this release and ran only the unit tests, not the video pipeline (unverified outside the tests).

## Checkpoints

None. See `release/CHECKPOINTS.md`.

## Data and licences

No data is released. Source videos belong to their channels; see `NOTICE.md`. Our code is MIT. The folder layout of the clip set imitates the train split of the Nexar collision dataset (Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction); no Nexar data is included.

## Limitations

- Tools for a data pipeline that depends on videos you must source yourself; the dataset cannot be redistributed.
- The labelling and the second-generation voting were done by agents; apart from a 30-segment check, no human verification.
- Headline label counts (95 and 1,013) are taken from the project recap; the underlying label files were not available to recompute them.
- Numbers describe one collection of compilations and may not transfer.

## Citation

No paper is built on directly. The perceptual-hash dedupe follows the common dHash idea (Krawetz, "Looks Like It", 2011); the Nexar dataset above is cited for its layout.

[^1]: `docs/datasets/vietnam_clips.md` (pass 1 and the fine-tuning set section); `docs/recap/main-session.md` line "Pass 2 (14/11)" for the 95 and 1,013 figures; counts also copied into `docs/dataset_stats.md`.
