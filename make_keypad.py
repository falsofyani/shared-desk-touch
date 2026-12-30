"""Make keypad.pdf (page 1: keypad, page 2: prompt list), keypad_layout.json and prompts.csv.

All positions are in mm from the top-left corner of the A4 landscape sheet.
"""
import csv
import json
import random

import cv2
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

PAGE_W, PAGE_H = 297, 210
MARKER = 25          # marker side
MARGIN = 12          # sheet edge to marker
KEY = 20             # key side
PITCH = 40           # key centre to key centre
COLS, ROWS = 4, 3
TAKES, TAPS, HOLDS = 4, 30, 10   # per take: 30 taps and 10 holds
SEED = 1


def layout():
    right, bottom = PAGE_W - MARGIN - MARKER, PAGE_H - MARGIN - MARKER
    markers = {0: (MARGIN, MARGIN), 1: (right, MARGIN), 2: (right, bottom), 3: (MARGIN, bottom)}
    x0 = PAGE_W / 2 - PITCH * (COLS - 1) / 2
    y0 = PAGE_H / 2 - PITCH * (ROWS - 1) / 2
    keys = {r * COLS + c + 1: (x0 + c * PITCH, y0 + r * PITCH) for r in range(ROWS) for c in range(COLS)}
    return {
        "units": "mm, origin at top-left of A4 landscape sheet",
        "page": [PAGE_W, PAGE_H],
        "aruco_dictionary": "DICT_4X4_50",
        "marker_size": MARKER,
        "marker_top_left": markers,
        "key_size": KEY,
        "key_centre": keys,
    }


def make_prompts():
    """Balanced random order: each take uses all keys about equally, with no key twice in a row."""
    rng = random.Random(SEED)
    n_keys = COLS * ROWS
    rows = []
    for take in range(1, TAKES + 1):
        n = TAPS + HOLDS
        while True:
            keys = [k for _ in range(n // n_keys) for k in range(1, n_keys + 1)]
            keys += rng.sample(range(1, n_keys + 1), n - len(keys))
            rng.shuffle(keys)
            if all(a != b for a, b in zip(keys, keys[1:])):
                break
        actions = ["tap"] * TAPS + ["hold"] * HOLDS
        rng.shuffle(actions)
        rows += [(take, i, k, a) for i, (k, a) in enumerate(zip(keys, actions), 1)]
    return rows


def draw_keypad(c, lay):
    def rect(x, y, w, h, **kw):   # top-left mm -> PDF bottom-left points
        c.rect(x * mm, (PAGE_H - y - h) * mm, w * mm, h * mm, **kw)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for marker_id, (x, y) in lay["marker_top_left"].items():
        bits = cv2.aruco.generateImageMarker(dictionary, marker_id, 6)  # 1 pixel per cell
        c.setFillGray(0)
        rect(x, y, MARKER, MARKER, stroke=0, fill=1)
        cell = MARKER / 6
        c.setFillGray(1)
        for r in range(6):
            for col in range(6):
                if bits[r, col]:
                    rect(x + col * cell, y + r * cell, cell, cell, stroke=0, fill=1)

    c.setFillGray(0)
    c.setLineWidth(1.2)
    for key, (x, y) in lay["key_centre"].items():
        c.roundRect((x - KEY / 2) * mm, (PAGE_H - y - KEY / 2) * mm, KEY * mm, KEY * mm, 2 * mm)
        c.circle(x * mm, (PAGE_H - y) * mm, 0.8 * mm, stroke=0, fill=1)
        c.setFont("Helvetica-Bold", 12)
        c.drawString((x - KEY / 2 + 2) * mm, (PAGE_H - y + KEY / 2 - 6) * mm, str(key))

    # 100 mm line for checking that the printer did not rescale the page
    x, y = PAGE_W / 2 - 50, PAGE_H - 16
    c.setLineWidth(0.6)
    c.line(x * mm, (PAGE_H - y) * mm, (x + 100) * mm, (PAGE_H - y) * mm)
    for end in (x, x + 100):
        c.line(end * mm, (PAGE_H - y - 2) * mm, end * mm, (PAGE_H - y + 2) * mm)
    c.setFont("Helvetica", 8)
    c.drawCentredString(PAGE_W / 2 * mm, (PAGE_H - y - 5) * mm,
                        "This line must measure 100 mm. Print at 100% / Actual size.")


def draw_prompts(c, rows):
    c.setFillGray(0)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(15 * mm, 195 * mm, "Prompt list")
    c.setFont("Helvetica", 9)
    c.drawString(15 * mm, 189 * mm, "Number = tap that key.   HOLD = stop just above that key for "
                                    "about 1 second, without touching.   Read down each column.")
    for take in range(1, TAKES + 1):
        x = 15 + (take - 1) * 68
        c.setFont("Helvetica-Bold", 11)
        c.drawString(x * mm, 180 * mm, f"Take {take}")
        for t, i, key, action in rows:
            if t != take:
                continue
            col, row = divmod(i - 1, 20)
            px, py = x + col * 32, 173 - row * 7.8
            c.setFont("Helvetica", 7)
            c.setFillGray(0.45)
            c.drawRightString((px + 4) * mm, py * mm, f"{i}.")
            c.setFillGray(0)
            c.setFont("Helvetica-Bold", 12)
            c.drawString((px + 6) * mm, py * mm, f"{key}" if action == "tap" else f"HOLD {key}")


if __name__ == "__main__":
    lay, prompts = layout(), make_prompts()
    pdf = canvas.Canvas("keypad.pdf", pagesize=(PAGE_W * mm, PAGE_H * mm))
    pdf.setTitle("Shared-desk keypad")
    draw_keypad(pdf, lay)
    pdf.showPage()
    draw_prompts(pdf, prompts)
    pdf.save()
    with open("keypad_layout.json", "w") as f:
        json.dump(lay, f, indent=2)
    with open("prompts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["take", "number", "key", "action"])
        w.writerows(prompts)
    print("Wrote keypad.pdf, keypad_layout.json and prompts.csv")
