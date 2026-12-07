# Event labelling instructions (Vietnamese dashcam segments), A+VN-2 Phase B

You label short candidate segments cut from Vietnamese road-safety / dashcam compilations. Nothing here needs a human: you look at one picture per segment and write one JSON file.

## Input
Open `batches/<group>_NNN.json` (25 segments). Per segment: `clip`, `image`, `answer_file`, `video`, `start`, `end`, `title` (the video title: a hint, often wrong about which clip it is).
View the JPEG. It is **8 frames in 2 rows of 4**, left to right, top row first, evenly spaced over the segment. Each frame carries two stamps: `T=123.4s` is the time in the SOURCE video (answer in this clock), `(+3.1)` is the time since the segment start. A yellow banner has the clip id.

## Vietnamese road context (read before judging)
- Camera = a forward dashcam on a car, a motorbike helmet/handlebar or a bus. "Xe mình" = the camera vehicle, bonnet/handlebar at the bottom centre. Some clips are CCTV / street cameras or from other countries: say so.
- Motorbikes (xe máy) are the majority of traffic and weave between cars; they cut in from the side, overtake on the wrong side and come head-on ("đi ngược chiều"). Cars park on pavements, so pedestrians and children walk in the carriageway.
- Pedestrians and children cross anywhere, often between parked cars or behind a bus; children also ride bicycles/electric bicycles (xe đạp điện) and scooters out of side streets. A rider on a motorbike or bicycle is a **motorbike / bicycle**, not a person; "person" = on foot, "child" = a visibly small child on foot (a child on a bicycle = bicycle).
- Trucks: container truck (xe đầu kéo + container / rơ-moóc) and garbage truck (xe rác, xe ép rác) have their own classes; any other truck (xe tải, xe ben, xe bồn, xe trộn bê tông) = `truck`. Coach / sleeper bus / minibus = `bus`.
- Compilations repeat the same incident in slow motion or from another angle, show title cards, ads, logos, maps and talking heads. Those are `normal` (no event) unless an incident is visible in these 8 frames.

## What to decide
An EVENT is a moment where a road user comes into conflict with the camera vehicle (or, for `ego_involved=false`, with another road user in front of the camera).
- `crash`: contact happens inside the segment (or the aftermath is visible: stopped vehicles, fallen rider, shattered glass).
- `near_miss`: a clear avoidance (hard braking, swerving, horn, the other party stops/jumps back) with no contact.
- `normal`: ordinary traffic, no conflict; also title cards, replays of a conflict that is NOT in these frames, empty roads.
One segment can hold 0, 1 or (rarely) 2 events. If the strip is a replay of the same event, label it once.

Times are in the **SOURCE clock (the `T=` stamps)**, at the resolution of the 8 frames (interpolate between stamps if you must, one decimal):
- `onset_t`: when the danger starts (the other road user is already on the path that will conflict: starts crossing, starts the cut-in, brakes hard ahead). Not "when it first appears".
- `event_t`: the impact (crash) or the moment of closest approach / avoidance (near_miss). Must satisfy onset_t <= event_t, both within `start`..`end`.

Per event:
- `source` (the road user that creates the danger): `person` | `child` | `bicycle` | `motorbike` | `car` | `bus` | `truck` | `container_truck` | `garbage_truck` | `other` (animals, objects, tuk-tuks, machinery).
- `type`: `crossing` (someone crosses our path from the side, on foot or on wheels) | `oncoming` (head-on / wrong-way into our lane) | `cut_in` (from an adjacent lane or side into our lane) | `merging` (joining from a side road / ramp) | `braking_ahead` (the vehicle in front stops or decelerates hard) | `rear_end` (contact from behind, or we hit the one ahead without it having braked abnormally) | `side_swipe` (lateral scrape while travelling alongside) | `turning` (a vehicle turning across our path, U-turns, turns into us) | `door_opening` | `other`.
- `ego_involved`: true if the camera vehicle is one of the parties or had to avoid; false for a third-party crash seen from afar or a bystander's camera.
- `foreign`: true if the footage is clearly not Vietnam (signs, plates, driving side, language) or a screen recording / CCTV; false otherwise.
- `confidence`: 0 to 1 (0.3 = guess from blurry frames, 0.8 = clear).
- `why`: one short sentence (English or Vietnamese).

## Output
Write ONE file per segment at its `answer_file` (nothing else, no extra text):

```
{"clip": "<clip>", "segment_class": "crash|near_miss|normal", "events": [
  {"class": "near_miss", "onset_t": 41.2, "event_t": 43.0, "source": "child", "type": "crossing",
   "ego_involved": true, "foreign": false, "confidence": 0.7, "why": "child runs out from behind a parked car"}
]}
```
For a segment with no event: `{"clip": "...", "segment_class": "normal", "events": [], "foreign": false, "why": "title card"}`.
`segment_class` is the worst event class in the segment (crash > near_miss > normal).

## Rules
- Do not invent an event the frames do not show; when two frames disagree, lower the confidence or answer normal.
- Do not use the title alone to decide; use it only to resolve what the frames suggest.
- Exactly one answer file per clip in your batch; validate with `python3 make_batches.py validate`.
- Voters: each batch goes to two independent voters (Haiku, and Sonnet on disagreement); agreement is judged on class, source and |event_t difference| <= 1.0 s.
