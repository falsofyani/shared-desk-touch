"""Draw Figure 2: a real tap and a hover over the same key, with the sound recorded in each case.

Needs take1.mp4, take5.mp4 and their files in tracks/. Writes figure2.pdf, one IEEE column wide.
"""
import json
import subprocess

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import detect_taps as d
import mix_taps as audio

KEY = 6
# video, time (s), rotation that puts key 1 at the top left, title
SHOTS = [("take1.mp4", 44.861, cv2.ROTATE_90_CLOCKWISE, "(a) Tap"),
         ("take5.mp4", 41.530, cv2.ROTATE_90_COUNTERCLOCKWISE, "(b) Hover")]
SPAN = 0.5                      # seconds of sound shown on each side
RED, BLUE = "#d62728", "#1f5fa8"

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6})
layout = json.loads((d.HERE / "keypad_layout.json").read_text())
detector = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, layout["aruco_dictionary"])))


def grab(video, t):
    p = subprocess.run([audio.FFMPEG, "-v", "error", "-ss", f"{t:.3f}", "-i", video, "-frames:v", "1",
                        "-f", "image2pipe", "-c:v", "png", "-"], capture_output=True, check=True)
    return cv2.imdecode(np.frombuffer(p.stdout, np.uint8), cv2.IMREAD_COLOR)


fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.12), height_ratios=[1.17, 0.5])
fig.subplots_adjust(left=0.115, right=0.995, top=0.925, bottom=0.165, wspace=0.05, hspace=0.08)
peak = 0
for col, (video, t, turn, title) in enumerate(SHOTS):
    img = cv2.rotate(grab(video, t), turn)
    to_sheet = d.find_sheet(img, detector, layout)
    assert to_sheet is not None, f"{video}: a marker is hidden at {t} s"
    to_image = np.linalg.inv(to_sheet)
    on_image = lambda pts: cv2.perspectiveTransform(np.float64(pts).reshape(-1, 1, 2), to_image)[:, 0]

    ax = axes[0, col]
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), interpolation="none")
    x, y = layout["key_centre"][str(KEY)]
    r = layout["key_size"] / 2
    ax.add_patch(plt.Polygon(on_image([[x-r, y-r], [x+r, y-r], [x+r, y+r], [x-r, y+r]]), fill=False, ec=BLUE, lw=1))
    tip = d.position(np.loadtxt(f"tracks/{video[:-4]}.csv", delimiter=",", skiprows=1), t)
    assert d.key_at(tip, layout) == KEY
    ax.plot(*on_image([tip])[0], "o", ms=4, mfc="none", mec=RED, mew=1)
    ax.set_title(title, fontsize=8, pad=2)
    ax.axis("off")

    x = audio.high_pass(audio.load_audio(video))
    i, n = int(t * audio.SR), int(SPAN * audio.SR)
    piece = x[i - n:i + n]
    peak = max(peak, np.abs(piece).max())
    print(video, "tip", tip.round(1), "sound peak", np.abs(piece).max().round(4))
    ax = axes[1, col]
    ax.plot(np.arange(-n, n) / audio.SR, piece, color="black", lw=0.4, rasterized=True)
    ax.set(xlim=(-SPAN, SPAN), xticks=[-0.4, 0, 0.4], yticks=[], xlabel="Time (s)")
    ax.xaxis.labelpad = 1
    ax.tick_params(length=2, width=0.6, pad=1.5)
for ax in axes[1]:
    ax.set_ylim(-1.1 * peak, 1.1 * peak)      # same scale, so loudness can be compared
axes[1, 0].set_ylabel("Sound")
fig.savefig("figure2.pdf", dpi=600)
print("Wrote figure2.pdf")
