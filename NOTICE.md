# Third-party work and data

| Item | Licence | Use here |
|---|---|---|
| ffmpeg / ffprobe | LGPL/GPL depending on build | scene-cut detection, clip cutting, contact sheets; called as an external program |
| NumPy, OpenCV | BSD / Apache-2.0 | perceptual hashes, shot cuts in `make_long224.py` |
| Public dashcam compilation videos (Vietnamese road traffic) | rights belong to the channels | **not included, not linked, not listed**. Only code, the label schema and aggregate counts are published. Anyone using these tools must source videos they are allowed to use. |
| Nexar Collision Prediction dataset | Nexar Open Data License; "Moura, Daniel C., and Zvitia, Orly. 'Nexar Collison Dataset.' Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction" | only the folder layout of its train split (`positive/`, `near_miss`-style folders with `metadata.csv`) is imitated; no Nexar data in this repo |

The download and search scripts used to find source videos (they call a video downloader against a video site) are
left out of this release on purpose.
