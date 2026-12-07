"""Record the real crashmine tools on synthetic videos and render the session to media/demo.mp4 + media/demo.gif.

Two generated 42 s videos (three different test patterns of 14 s each, so ffmpeg finds two scene cuts per video) stand in for
downloaded compilations; the labels are typed by this script and marked synthetic. Everything printed is the real output of the
repo's commands. No dashcam footage.
usage (from the repo root, ffmpeg on PATH, requirements installed):  python3 scripts/make_terminal_demo.py
"""
import os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from terminal_render import render

LABELS = """synthetic_a 0 ; E ; coll ; 10.0 ; car ; day ; - ; 0.9 ; synthetic: collision
synthetic_a 1 ; E ; near ; 9.0 ; motorbike ; day ; - ; 0.8 ; synthetic: near miss
synthetic_a 2 ; E ; none ; - ; - ; day ; - ; 0.9 ; synthetic: ordinary driving
synthetic_b 0 ; E ; none ; - ; - ; day ; - ; 0.9 ; synthetic: ordinary driving
synthetic_b 1 ; E ; coll ; 10.5 ; truck ; day ; - ; 0.9 ; synthetic: collision
synthetic_b 2 ; T ; other ; - ; car ; day ; - ; 0.7 ; synthetic: third-party dashcam, not used
"""


def mkvideo(path, order):
    srcs = {"t": "testsrc2", "m": "mandelbrot", "r": "rgbtestsrc"}
    inp = []
    for k in order: inp += ["-f", "lavfi", "-i", f"{srcs[k]}=size=320x240:rate=25"]
    fc = "".join(f"[{i}:v]trim=0:14,setpts=PTS-STARTPTS[v{i}];" for i in range(3)) + "[v0][v1][v2]concat=n=3:v=1:a=0"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inp, "-filter_complex", fc, "-pix_fmt", "yuv420p", str(path)], check=True)


def main():
    w = Path(tempfile.mkdtemp(prefix="crashmine_demo_"))
    (w / "vn-web/raw").mkdir(parents=True); (w / "vn-web/work").mkdir()
    mkvideo(w / "vn-web/raw/synthetic_a.mp4", "tmr"); mkvideo(w / "vn-web/raw/synthetic_b.mp4", "rtm")
    (w / "labels.txt").write_text(LABELS)
    env = dict(os.environ, CRASHMINE_ROOT=str(w), PYTHONWARNINGS="ignore")
    session = [("export CRASHMINE_ROOT=$W   # synthetic_a.mp4, synthetic_b.mp4 in $W/vn-web/raw", "")]

    def step(cmd, shown=None):
        r = subprocess.run(cmd, shell=True, cwd=ROOT, env=env, capture_output=True, text=True)
        out = (r.stdout + r.stderr).replace(str(w), "$W")
        if r.returncode: sys.exit(f"failed: {cmd}\n{out}")
        session.append((shown or cmd, out))

    step("python3 crashmine/segment.py")
    step("python3 crashmine/select_segments.py --per-video 9")
    step("python3 crashmine/sheets.py --segments $CRASHMINE_ROOT/vn-web/selection.jsonl && ls $CRASHMINE_ROOT/vn-web/sheets")
    session.append(("cat labels.txt   # typed by hand in the real workflow; synthetic here", LABELS))
    step("python3 crashmine/addlabels.py < $CRASHMINE_ROOT/labels.txt")
    step("python3 crashmine/vn_dataset.py --dry-run | head -14")
    step("python3 crashmine/vn_dataset.py | tail -3")
    step("cd $CRASHMINE_ROOT/vn-finetune && find train split.json folds.json -type f | sort && cat train/positive/metadata.csv && cat split.json")
    session = [(c.replace("$CRASHMINE_ROOT", "$W"), o) for c, o in session]
    render(session, ROOT / "media/demo.mp4", ROOT / "media/demo.gif", title="dashcam-crash-mining-tools: real tools on synthetic videos", line_reveal=1)


if __name__ == "__main__":
    main()
