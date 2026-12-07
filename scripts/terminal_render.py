"""Render a recorded terminal session (commands + their captured output) to mp4 and gif with Pillow + ffmpeg.
No asciinema or agg needed. `session` is a list of (command_text, output_text)."""
import subprocess
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 960, 540, 12
MENLO = "/System/Library/Fonts/Menlo.ttc"
BG, FG, DIM, GREEN, BAR = (16, 18, 24), (222, 226, 232), (150, 158, 168), (110, 231, 200), (36, 40, 50)


def wrap(line, cols):
    out = []
    while len(line) > cols:
        out.append(line[:cols]); line = "  " + line[cols:]
    return out + [line]


def render(session, out_mp4, out_gif, title="terminal", font_size=14, line_reveal=1, hold_s=3.0):
    font = ImageFont.truetype(MENLO, font_size)
    cw = font.getlength("M"); lh = font_size + 5
    cols = int((W - 24) / cw); rows = int((H - 40) / lh)
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-vcodec", "libx264", "-crf", "28", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)], stdin=subprocess.PIPE)
    lines = []  # list of (text, colour); the prompt line is the last while typing

    def emit(n=1):
        im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
        d.rectangle((0, 0, W, 26), fill=BAR); d.text((12, 5), title, font=ImageFont.truetype(MENLO, 12), fill=DIM)
        for k, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))): d.ellipse((W - 70 + k * 20, 8, W - 60 + k * 20, 18), fill=c)
        for i, (t, c) in enumerate(lines[-rows:]): d.text((12, 34 + i * lh), t, font=font, fill=c)
        b = im.tobytes()
        for _ in range(n): p.stdin.write(b)

    for cmd, output in session:
        shown = ""
        full = wrap("$ " + cmd, cols)
        for k in range(0, len(cmd) + 1, 4):
            shown = "$ " + cmd[:k]
            lines[:] = [l for l in lines if l[2:3] != "~"] if False else lines
            tmp = wrap(shown, cols)
            base = len(lines)
            lines.extend((t, GREEN if t.startswith("$ ") else FG) for t in tmp)
            emit(); del lines[base:]
        lines.extend((t, GREEN if t.startswith("$ ") else FG) for t in full)
        emit(6)
        outl = [x for l in output.rstrip("\n").split("\n") for x in wrap(l, cols)]
        for i in range(0, len(outl), line_reveal):
            lines.extend((t, FG if not t.startswith("#") else DIM) for t in outl[i:i + line_reveal])
            emit(1)
        emit(int(1.2 * FPS))
    emit(int(hold_s * FPS))
    p.stdin.close(); p.wait()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_mp4), "-vf", "fps=8,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", str(out_gif)], check=True)
