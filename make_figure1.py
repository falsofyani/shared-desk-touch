"""Draw Figure 1 (system architecture) as vector graphics, one IEEE column (3.5 in) wide.

Writes figure1.pdf (for LaTeX) and figure1.svg (for Word).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8,
    "pdf.fonttype": 42,        # embed real fonts
    "svg.fonttype": "path",    # looks the same in Word on any computer
})
W, H = 3.5, 3.55
SOUND, VISION, FUSE, PLAIN = "#dbe8f5", "#e2f0dc", "#fbe9c8", "#f2f2f2"

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, W), ylim=(0, H))
ax.axis("off")


def box(x0, x1, y, text, colour, h=0.36):
    """Box from x0 to x1 (inches), centred at height y."""
    ax.add_patch(FancyBboxPatch((x0, y - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor=colour, edgecolor="black", linewidth=0.7))
    ax.text((x0 + x1) / 2, y, text, ha="center", va="center", linespacing=1.05)


def arrow(x, y0, y1, label=None, side="right"):
    ax.annotate("", (x, y1), (x, y0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.13,head_length=0.26", lw=0.8, color="black",
                                shrinkA=0, shrinkB=0))
    if label:
        dx, ha = (0.05, "left") if side == "right" else (-0.05, "right")
        ax.text(x + dx, (y0 + y1) / 2, label, ha=ha, va="center")


h = 0.18                                       # half of a box height
Y = [3.31, 2.72, 2.13, 1.50, 0.84, 0.21]       # row centres
S0, S1 = 0.05, 1.17                            # sound lane
V0, VM0, VM1, V1 = 1.33, 2.35, 2.43, 3.45      # vision lane, split in two in row 2

# Sound lane
box(S0, S1, Y[0], "Microphone\n(48 kHz)", SOUND)
box(S0, S1, Y[1], "High-pass filter\n(200 Hz)", SOUND)
box(S0, S1, Y[2], "Energy onset\ndetection", SOUND)
arrow(0.61, Y[0] - h, Y[1] + h)
arrow(0.61, Y[1] - h, Y[2] + h)
arrow(0.24, Y[2] - h, Y[4] + h + 0.03, "$t_a$")
box(0.46, S1, Y[3], "Calibrated\noffset", PLAIN)
arrow(0.815, Y[3] - h, Y[4] + h + 0.03, "$d$")

# Vision lane
box(V0, V1, Y[0], "Camera\n(60 frames/s)", VISION)
box(V0, VM0, Y[1], "Marker detection,\nhomography", VISION)
box(VM1, V1, Y[1], "Hand tracking,\nindex fingertip", VISION)
box(V0, V1, Y[2], "Fingertip position on the sheet", VISION)
box(V0, 2.75, Y[3], "Fingertip stop\ndetection", VISION)
left, right = (V0 + VM0) / 2, (VM1 + V1) / 2
arrow(left, Y[0] - h, Y[1] + h)
arrow(right, Y[0] - h, Y[1] + h)
arrow(left, Y[1] - h, Y[2] + h, "$\\mathbf{H}$")
arrow(right, Y[1] - h, Y[2] + h, "$(u, v)$", "left")
stop = (V0 + 2.75) / 2
arrow(stop, Y[2] - h, Y[3] + h, "$X(t), Y(t)$")
arrow(stop, Y[3] - h, Y[4] + h + 0.03, "$t_v$")
arrow(3.10, Y[2] - h, Y[4] + h + 0.03, "$(X, Y)$", "left")

# Matching and output
box(S0, V1, Y[4], "Sound-to-motion matching\n"
    r"accept if $|t_a - t_v - d| \leq T$ and $(X, Y)$ is inside a key", FUSE, h=0.42)
box(S0, 1.67, Y[5], "Accepted: key ID,\nposition, time", PLAIN)
box(1.83, V1, Y[5], "Rejected: neighbour’s\ntap or hover", PLAIN)
arrow(0.86, Y[4] - 0.21, Y[5] + h, "yes")
arrow(2.64, Y[4] - 0.21, Y[5] + h, "no")

fig.savefig("figure1.pdf")
fig.savefig("figure1.svg")
print("Wrote figure1.pdf and figure1.svg")
