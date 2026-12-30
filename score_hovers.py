"""Hover test: how often does a neighbour's tap get accepted while your finger only hovers?

    python score_hovers.py

Uses take5.mp4 (hovers, no touching), neighbour.mp4 and calib.mp4. There are no real taps in
take5, so every accepted tap is false. Neighbour taps are mixed in at random times, repeated with
several seeds because one random mix gives a noisy answer. Writes results/hover.csv.
"""
import csv
import json
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import detect_taps as d
import mix_taps as m

RATES, SEEDS = (0.5, 1, 2, 4), 8
WINDOW, LOOSE, THRESHOLD, MIN_DROP = 0.040, 0.250, 30.0, 60.0   # same as detect_taps defaults
LAYOUT = json.loads((d.HERE / "keypad_layout.json").read_text())


def hovers(tr, reach=16.0, shortest=0.4):
    """(key, start, end) of each time the fingertip stays near one key. A raised finger looks
    slightly off the key from the camera, so 'near' is a little wider than the key itself."""
    keys = [int(k) for k in LAYOUT["key_centre"]]
    centres = np.array(list(LAYOUT["key_centre"].values()))
    out, cur = [], None
    for t, x, y in tr:
        key = None
        if np.isfinite(x):
            dist = np.hypot(*(centres - (x, y)).T)
            key = keys[int(dist.argmin())] if dist.min() <= reach else None
        if cur and key == cur[0]:
            cur[2] = t
        elif not (cur and key is None and t - cur[2] <= 0.1):
            if cur and cur[2] - cur[1] >= shortest:
                out.append(tuple(cur))
            cur = [key, t, t] if key else None
    if cur and cur[2] - cur[1] >= shortest:
        out.append(tuple(cur))
    return out


def one_mix(job):
    rate, seed, delay = job
    tr = np.loadtxt("tracks/take5.csv", delimiter=",", skiprows=1)
    user, neighbour = m.load_audio("take5.mp4"), m.load_audio("neighbour.mp4")
    clips = m.cut_clips(neighbour, m.find_taps(neighbour, 30.0, 0.25))
    mixed, events = m.mix(user, clips, rate, 1.0, np.random.default_rng([seed, int(rate * 1000)]))
    onsets, stops, spans = d.sound_onsets(mixed, THRESHOLD), d.finger_stops(tr, MIN_DROP), hovers(tr)
    rows = []
    for name, window in (("matched", WINDOW), ("loose", LOOSE)):
        times = np.array([t for t, _, _ in d.match(onsets, stops, delay, window, tr, LAYOUT)])
        fooled = sum(bool(((times >= a) & (times <= b)).any()) for _, a, b in spans)
        rows.append((name, rate, len(times), fooled, len(spans), len(events), len(user) / m.SR))
    return rows


def main():
    options = types.SimpleNamespace(sound_threshold=THRESHOLD, min_drop=MIN_DROP, window=WINDOW)
    delay = d.calibrate("calib.mp4", LAYOUT, options, d.hand_tracker)
    tr = d.track("take5.mp4", LAYOUT)
    spans, stops = hovers(tr), d.finger_stops(tr, MIN_DROP)
    print(f"{len(spans)} hovers, median {np.median([b - a for _, a, b in spans]):.1f} s")
    camera = np.array([t for t, _, _ in d.camera_only(stops, delay, tr, LAYOUT)])
    fooled = sum(bool(((camera >= a) & (camera <= b)).any()) for _, a, b in spans)
    print(f"camera only, any rate: {fooled}/{len(spans)} hovers taken as taps")

    with ProcessPoolExecutor(4) as pool:
        results = [r for rows in pool.map(one_mix, [(r, s, delay) for r in RATES for s in range(SEEDS)])
                   for r in rows]
    table = [["camera_only", "any", 1, len(spans), f"{fooled / len(spans):.3f}", "",
              f"{len(camera) / (tr[-1, 0] / 60):.1f}"]]
    for name in ("matched", "loose"):
        for rate in RATES:
            rows = [r for r in results if r[0] == name and r[1] == rate]
            each = [r[3] / r[4] for r in rows]
            table.append([name, f"{rate:g}", len(rows), len(spans), f"{np.mean(each):.3f}",
                          f"{np.std(each, ddof=1):.3f}",
                          f"{sum(r[2] for r in rows) / sum(r[6] / 60 for r in rows):.1f}"])
    Path("results").mkdir(exist_ok=True)
    with open("results/hover.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "neighbour_taps_per_s", "random_mixes", "hovers", "fooled_fraction",
                    "sd_between_mixes", "false_per_min"])
        w.writerows(table)
    for row in table:
        print("  ".join(f"{c!s:>11}" for c in row))
    print("Saved results/hover.csv")


if __name__ == "__main__":
    main()
