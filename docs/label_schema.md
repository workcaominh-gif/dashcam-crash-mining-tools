# Label schema

Two label generations exist. Both describe one scene-cut segment of a source video.

## Pass 1 and pass 2 (hand labels, `labels_pass*.jsonl`)

Typed as compact lines with `crashmine/addlabels.py` and stored as one JSON per segment. A later file wins on the same (video, segment).

| Field | Values |
|---|---|
| `id`, `seg`, `start`, `end` | source video, segment index, the segment's time range in the video (seconds) |
| `view` | `ego` (camera on the vehicle the clip is about), `third_party_dashcam` (car camera, crash between others), `cctv_or_phone` (CCTV, phone, studio, news photos), `not_driving` (intro, outro, logo, subscribe cards) |
| `event` | `ego_collision`, `ego_near_miss`, `other_crash` (visible crash between others), `none` |
| `impact_s` | seconds from the segment start of contact (collision) or of the closest point or evasive action (near-miss); null if unknown |
| `hit` | car, motorbike, truck, bus, pedestrian, bicycle, other, null |
| `time_of_day` | list of day, night, dusk, rain |
| `overlays` | logo, watermark, caption, text (drawn arrows and circles), pip, border, intro, slowmo |
| `confidence` | 0 to 1, the labeller's own estimate; 0.5 or less means a guess |
| `note` | a few words |

Priority when several apply: collision, then near-miss, then other crash, then none.

## Event voting labels (second generation, `crashmine/aplusvn2/VOTER_INSTRUCTIONS.md`)

Each segment is shown as one 8-frame strip (2 rows of 4, each frame stamped with source time and time since segment start). A voter writes one JSON per segment:

```json
{"clip": "<clip>", "segment_class": "crash|near_miss|normal", "events": [
  {"class": "near_miss", "onset_t": 41.2, "event_t": 43.0, "source": "child", "type": "crossing",
   "ego_involved": true, "foreign": false, "confidence": 0.7, "why": "child runs out from behind a parked car"}
]}
```

`source`: person, child, bicycle, motorbike, car, bus, truck, container_truck, garbage_truck, other. `type`: crossing, oncoming, cut_in, merging, braking_ahead, rear_end. Protocol: every batch of 25 segments goes to two independent voters; they agree when class and source match and the event times differ by at most 1.0 s. The agreement rates of that second generation are not in this repo (not measured here).

## Clip manifest of the fine-tuning set (`crashmine/vn_dataset.py`)

One row per cut clip: clip, file, class (`crash`, `near_miss`, `normal`), source video, segment, source times, event time inside the clip, seconds before the impact, `usable`, `flags` (`short_pre_roll`, `low_confidence`), `use`, `foreign`, hit, time of day, overlays, label confidence, fold, split, size, frame rate, frames, label file, note.
