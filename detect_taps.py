"""Detect your own taps by matching tap sounds to fingertip stops, and score the result.

Run after mix_taps.py:
    python detect_taps.py --takes take1.mp4 take2.mp4 take3.mp4 take4.mp4 --calib calib.mp4

The video is the same at every neighbour rate, so each take is tracked once (saved in tracks/)
and then scored against every mixed/<take>_r<rate>.wav.

True taps: the sounds in your clean recording, in the order of the prompt list. The first run
writes them to truth/<take>.csv. Check that file; if you edit it, your version is used.

Results: results/summary.csv (all takes together) and results/events.csv (every decision).
"""
import argparse
import csv
import json
import queue
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import mix_taps as audio

HERE = Path(__file__).resolve().parent
MODEL = HERE / "hand_landmarker.task"
SR = audio.SR
INDEX_TIP = 8               # MediaPipe landmark number of the index fingertip
METHODS = ("matched", "loose", "camera_only", "sound_only")


# ---------- video ----------

def read_frames(path):
    """Yield (time_s, BGR frame). Uses real frame times, because phones vary the frame rate.

    ffmpeg puts video and sound on the same clock here as in mix_taps.load_audio.
    """
    base = [audio.FFMPEG, "-i", str(path), "-map", "0:v:0"]
    first = subprocess.run([*base, "-v", "error", "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"],
                           capture_output=True)
    if not first.stdout:
        sys.exit(f"Cannot read video from {path}: {first.stderr.decode(errors='replace').strip()}")
    h, w = cv2.imdecode(np.frombuffer(first.stdout, np.uint8), cv2.IMREAD_COLOR).shape[:2]

    p = subprocess.Popen([*base, "-nostats", "-vf", "showinfo", "-fps_mode", "passthrough", "-f", "rawvideo",
                          "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    times = queue.Queue()

    def read_times():                  # ffmpeg reports each frame's time on stderr
        for line in p.stderr:
            found = re.search(rb"\bn:\s*\d+\s.*?pts_time:\s*(-?[\d.]+)", line)
            if found:
                times.put(float(found[1]))
        times.put(None)

    threading.Thread(target=read_times, daemon=True).start()
    try:
        while len(buf := p.stdout.read(w * h * 3)) == w * h * 3:
            t = times.get()
            if t is None:
                sys.exit(f"{path}: more frames than frame times")
            yield t, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        if p.wait() or times.get() is not None:
            sys.exit(f"{path}: the video could not be read to the end")
    finally:
        p.kill()


def find_sheet(frame, detector, layout):
    """Homography from image pixels to sheet mm (report eq. 2), or None without all 4 markers."""
    corners, ids, _ = detector.detectMarkers(frame)
    if ids is None:
        return None
    m, image, sheet = layout["marker_size"], [], []
    for quad, marker in zip(corners, np.ravel(ids)):
        if str(marker) in layout["marker_top_left"]:
            x, y = layout["marker_top_left"][str(marker)]
            image += quad.reshape(4, 2).tolist()
            sheet += [[x, y], [x + m, y], [x + m, y + m], [x, y + m]]
    if len(image) != 16:
        return None
    return cv2.findHomography(np.float32(image), np.float32(sheet))[0]


def hand_tracker():
    if not MODEL.is_file():
        sys.exit(f"Missing hand model: {MODEL.name}. See step 6 of RECORDING_CHECKLIST.md.")
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    tracker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_hands=1))

    def locate(t, frame):
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        found = tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                         int(round(t * 1000)))
        if not found.hand_landmarks:
            return None
        tip = found.hand_landmarks[0][INDEX_TIP]
        return tip.x * frame.shape[1], tip.y * frame.shape[0]
    return locate, tracker.close


def track(path, layout, make_tracker=hand_tracker):
    """Fingertip position on the sheet for every frame: array of [time_s, x_mm, y_mm]."""
    saved = Path("tracks") / f"{Path(path).stem}.csv"
    if saved.is_file() and saved.stat().st_mtime > Path(path).stat().st_mtime:
        return np.loadtxt(saved, delimiter=",", skiprows=1, ndmin=2)
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, layout["aruco_dictionary"])))
    locate, close = make_tracker()
    sheet, seen_at, pixels, last_ms, started = [], [], [], -1, time.perf_counter()
    for t, frame in read_frames(path):
        # Follow small shifts of the phone or paper whenever all four markers are visible.
        if len(sheet) < 5 or len(pixels) % 6 == 0:
            h = find_sheet(frame, detector, layout)
            if h is not None:
                sheet.append(h)
                seen_at.append(len(pixels))
        ms = int(round(t * 1000))
        tip = locate(t, frame) if ms > last_ms else None   # the tracker needs increasing times
        last_ms = max(ms, last_ms)
        pixels.append((t, *(tip or (np.nan, np.nan))))
    close()
    if not sheet:
        sys.exit(f"{path}: never saw all four markers. Keep your hand away for the first 3 seconds.")
    pixels = np.array(pixels)
    # Each frame uses the median of the 5 sightings around the latest one before it.
    latest = np.maximum(np.searchsorted(seen_at, np.arange(len(pixels)), side="right") - 1, 0)
    smooth = [np.median(sheet[max(0, i - 2):i + 3], axis=0) for i in range(len(sheet))]
    xy = np.array([cv2.perspectiveTransform(p[None, None, 1:], smooth[i])[0, 0]
                   for p, i in zip(pixels, latest)])
    centre = np.array([[layout["page"]]], dtype=np.float64) / 2
    start = cv2.perspectiveTransform(centre, np.linalg.inv(smooth[0]))
    shift = max(np.linalg.norm(cv2.perspectiveTransform(start, h) - centre) for h in smooth)
    xy[np.isnan(pixels[:, 1])] = np.nan       # OpenCV turns missing points into (0, 0)
    out = np.column_stack([pixels[:, 0], xy])
    saved.parent.mkdir(exist_ok=True)
    np.savetxt(saved, out, delimiter=",", header="time_s,x_mm,y_mm", comments="", fmt="%.4f")
    seen = np.mean(np.isfinite(out[:, 1]))
    print(f"{path}: {len(out)} frames, hand seen in {seen:.0%}, "
          f"paper shifted up to {shift:.0f} mm, {len(out) / (time.perf_counter() - started):.0f} frames/s")
    return out


# ---------- the two events ----------

def sound_onsets(x, threshold, refractory=0.05):
    """Tap sound times. Unlike mix_taps.find_taps this separates taps that overlap,
    by also asking for a sharp rise over the previous 10-30 ms."""
    total = np.concatenate([[0.0], np.cumsum(audio.high_pass(x) ** 2)])
    starts = np.arange(0, len(x) - audio.WINDOW, audio.HOP)
    energy = np.maximum(total[starts + audio.WINDOW] - total[starts], 0)
    median = np.median(energy)
    mad = max(np.median(np.abs(energy - median)), 1e-12)
    before = np.full(len(energy), median)
    for lag in range(10, 31):
        before[lag:] = np.maximum(before[lag:], energy[:-lag])
    hits = np.flatnonzero((energy > median + threshold * mad) & (energy > 4 * before))
    onsets, last = [], -np.inf
    for i in hits:
        t = (starts[i] + audio.WINDOW) / SR
        if t - last > refractory:
            onsets.append(t)
            last = t
    return np.array(onsets)


def finger_stops(tr, min_drop):
    """Times of strong fingertip deceleration (report eq. 3).

    A stop is a local minimum of dv/dt where speed falls by at least min_drop (mm/s) within
    about 50 ms on each side. Gaps in tracking up to 0.1 s are filled; longer ones are not used.
    """
    good = np.isfinite(tr[:, 1])
    if good.sum() < 10:
        return np.array([])
    t = np.arange(tr[0, 0], tr[-1, 0], 1 / 120)
    known = tr[good]
    xy = np.column_stack([np.interp(t, known[:, 0], known[:, k]) for k in (1, 2)])
    right = np.clip(np.searchsorted(known[:, 0], t), 1, len(known) - 1)
    inside = (t >= known[0, 0]) & (t <= known[-1, 0]) & (known[right, 0] - known[right - 1, 0] <= 0.1)
    kernel = np.hanning(7)[1:-1]       # about 40 ms of smoothing
    kernel /= kernel.sum()
    xy = np.column_stack([np.convolve(np.pad(xy[:, k], 2, mode="edge"), kernel, "valid") for k in (0, 1)])
    v = np.hypot(*np.gradient(xy, t, axis=0).T)
    a = np.gradient(v, t)
    w, stops = 6, []                   # 6 samples = 50 ms
    for i in range(w, len(t) - w):
        if (inside[i - w:i + w + 1].all() and a[i] < 0 and a[i] == a[i - w:i + w + 1].min()
                and v[i - w:i + 1].max() - v[i:i + w + 1].min() >= min_drop):
            stops.append(t[i])
    return np.array(stops)


def position(tr, t):
    """Median fingertip position within 25 ms of time t."""
    near = tr[(np.abs(tr[:, 0] - t) <= 0.025) & np.isfinite(tr[:, 1])]
    return np.median(near[:, 1:], axis=0) if len(near) else None


def key_at(xy, layout):
    if xy is None:
        return None
    for key, centre in layout["key_centre"].items():
        if np.max(np.abs(xy - np.array(centre))) <= layout["key_size"] / 2:
            return int(key)
    return None


# ---------- decisions ----------

def nearest_offsets(onsets, stops, limit):
    if not len(stops):
        return np.array([])
    d = np.array([(o - stops)[np.argmin(np.abs(o - stops))] for o in onsets])
    return d[np.abs(d) <= limit]


def match(onsets, stops, delay, window, tr, layout):
    """Accept a sound if a stop lies within the window and the finger is on a key (report eq. 4).
    Each stop can be used once, by the sound closest to it."""
    pairs = sorted((abs(o - s - delay), i, j) for i, o in enumerate(onsets) for j, s in enumerate(stops)
                   if abs(o - s - delay) <= window)
    used_o, used_s, taps = set(), set(), []
    for _, i, j in pairs:
        if i in used_o or j in used_s:
            continue
        # Video runs `delay` behind or ahead of sound, so look up the finger on the video clock.
        xy = position(tr, onsets[i] - delay)
        key = key_at(xy, layout)
        if key is not None:
            used_o.add(i)
            used_s.add(j)
            taps.append((onsets[i], key, xy))
    return sorted(taps, key=lambda e: e[0])


def camera_only(stops, delay, tr, layout, refractory=0.3):
    """Baseline: every stop on a key is a tap."""
    taps = []
    for s in stops:
        xy = position(tr, s)
        key = key_at(xy, layout)
        if key is not None and (not taps or s + delay - taps[-1][0] > refractory):
            taps.append((s + delay, key, xy))
    return taps


# ---------- scoring ----------

def true_taps(take, clean, threshold, prompts):
    """(time, key) of each real tap, from the clean recording and the prompt order."""
    path = Path("truth") / f"{take}.csv"
    if not path.is_file():
        wanted = [int(p["key"]) for p in prompts if p["action"] == "tap"]
        onsets = sound_onsets(clean, threshold, refractory=0.3)
        path.parent.mkdir(exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "key"])
            for i in range(max(len(onsets), len(wanted))):
                w.writerow([f"{onsets[i]:.4f}" if i < len(onsets) else "",
                            wanted[i] if i < len(wanted) else ""])
        if len(onsets) != len(wanted):
            print(f"{take}: heard {len(onsets)} taps in the clean recording but the prompt list has "
                  f"{len(wanted)}.\n  Fix {path}: one line per real tap, with its time and key.")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if any(not r["time_s"].strip() or not r["key"].strip() for r in rows):
        return None
    return [(float(r["time_s"]), int(r["key"])) for r in rows]


def score(found, truth, layout, tolerance=0.1):
    """Pair detections with true taps, closest first. Returns counts, position errors and labels."""
    pairs = sorted((abs(f[0] - t[0]), i, j) for i, f in enumerate(found) for j, t in enumerate(truth)
                   if abs(f[0] - t[0]) <= tolerance)
    label, used, right, errors = {}, set(), 0, []
    for _, i, j in pairs:
        if i in label or j in used:
            continue
        used.add(j)
        ok = found[i][1] == truth[j][1]
        label[i] = "correct" if ok else "wrong key"
        right += ok
        if found[i][2] is not None:
            errors.append(float(np.hypot(*(found[i][2] - np.array(layout["key_centre"][str(truth[j][1])])))))
    labels = [label.get(i, "false tap") for i in range(len(found))]
    return {"hit": len(used), "right_key": right, "false": len(found) - len(used),
            "missed": len(truth) - len(used)}, errors, labels


def summarise(c, errors, minutes, has_key):
    ratio = lambda a, b: a / b if b else float("nan")
    precision, recall = ratio(c["hit"], c["hit"] + c["false"]), ratio(c["hit"], c["hit"] + c["missed"])
    return {
        "true_taps": c["hit"] + c["missed"], "hits": c["hit"], "false_taps": c["false"], "missed": c["missed"],
        "precision": f"{precision:.3f}", "recall": f"{recall:.3f}",
        "f1": f"{ratio(2 * c['hit'], 2 * c['hit'] + c['false'] + c['missed']):.3f}",
        "key_accuracy": f"{ratio(c['right_key'], c['hit']):.3f}" if has_key else "",
        "median_error_mm": f"{np.median(errors):.1f}" if errors else "",
        "false_per_min": f"{ratio(c['false'], minutes):.2f}",
    }


def calibrate(path, layout, a, make_tracker):
    """Fixed sound-minus-video delay, from taps with nobody else tapping."""
    onsets = sound_onsets(audio.load_audio(path), a.sound_threshold)
    stops = finger_stops(track(path, layout, make_tracker), a.min_drop)
    d = nearest_offsets(onsets, stops, 0.15)
    if len(d) < 10:
        sys.exit(f"{path}: heard {len(onsets)} taps and saw {len(stops)} finger stops, but only {len(d)} "
                 "happened together; 10 are needed.\n  Few taps heard: tap harder or lower --sound-threshold."
                 "\n  Few stops seen: lift your finger higher between taps or lower --min-drop.")
    delay = float(np.median(d))
    spread = float(np.percentile(np.abs(d - delay), 90))
    print(f"Calibration: {len(d)} taps, sound - video = {delay * 1000:.0f} ms, "
          f"90% within {spread * 1000:.0f} ms")
    if spread > a.window:
        print("  WARNING: the spread is wider than --window, so real taps will be missed.")
    return delay


def main(argv=None, make_tracker=hand_tracker):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--takes", nargs="+", required=True, help="your original takes, not the mixed ones")
    p.add_argument("--calib", required=True, help="calibration video")
    p.add_argument("--mixed", default="mixed", help="folder written by mix_taps.py")
    p.add_argument("--window", type=float, default=0.040, help="matching window T (s)")
    p.add_argument("--loose-window", type=float, default=0.250, help="window of the loose baseline (s)")
    p.add_argument("--sound-threshold", type=float, default=30.0)
    p.add_argument("--min-drop", type=float, default=60.0, help="speed lost in a finger stop (mm/s)")
    a = p.parse_args(argv)

    layout = json.loads((HERE / "keypad_layout.json").read_text())
    with open(HERE / "prompts.csv", newline="") as f:
        prompts = list(csv.DictReader(f))

    print("Tracking the fingertip (slow the first time)...")
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda v: track(v, layout, make_tracker), dict.fromkeys([a.calib, *a.takes])))
    delay = calibrate(a.calib, layout, a, make_tracker)
    totals, events, used = {}, [], 0
    for take in a.takes:
        stem = Path(take).stem
        number = re.search(r"(\d+)$", stem)
        if not number:
            sys.exit(f"{take}: the file name must end with its take number, such as take1.mp4")
        clean = audio.load_audio(take)
        truth = true_taps(stem, clean, a.sound_threshold, [r for r in prompts if r["take"] == number[1]])
        mixes = sorted(Path(a.mixed).glob(f"{stem}_r*.wav"), key=lambda m: float(m.stem.rsplit("_r", 1)[1]))
        if not mixes:
            sys.exit(f"No {a.mixed}/{stem}_r*.wav files. Run mix_taps.py first.")
        tr = track(take, layout, make_tracker)
        if truth is None:
            print(f"  Skipping {stem} until truth/{stem}.csv is complete.")
            continue
        used += 1
        stops = finger_stops(tr, a.min_drop)
        for wav in mixes:
            rate = float(wav.stem.rsplit("_r", 1)[1])
            x = audio.load_audio(wav)
            onsets = sound_onsets(x, a.sound_threshold)
            found = {
                "matched": match(onsets, stops, delay, a.window, tr, layout),
                "loose": match(onsets, stops, delay, a.loose_window, tr, layout),
                "camera_only": camera_only(stops, delay, tr, layout),
                "sound_only": [(o, None, None) for o in onsets],
            }
            for method in METHODS:
                counts, errors, labels = score(found[method], truth, layout)
                c, e, s = totals.setdefault((method, rate), (dict.fromkeys(counts, 0), [], [0.0]))
                for k in counts:
                    c[k] += counts[k]
                e += errors
                s[0] += len(x) / SR
                events += [[stem, f"{rate:g}", method, f"{t:.4f}", key or "", label]
                           for (t, key, _), label in zip(found[method], labels)]
    if not used:
        sys.exit("Nothing was scored. Complete the truth files, then run this again.")

    Path("results").mkdir(exist_ok=True)
    rows = [{"method": m, "neighbour_taps_per_s": f"{r:g}", "takes": used,
             **summarise(c, e, s[0] / 60, m != "sound_only")}
            for (m, r), (c, e, s) in sorted(totals.items(), key=lambda i: (METHODS.index(i[0][0]), i[0][1]))]
    with open("results/summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    with open("results/events.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["take", "neighbour_taps_per_s", "method", "time_s", "key", "result"])
        w.writerows(events)
    print(f"\n{'method':<13}{'rate':>5}{'precision':>11}{'recall':>8}{'F1':>7}{'key acc.':>10}{'false/min':>11}")
    for r in rows:
        print(f"{r['method']:<13}{r['neighbour_taps_per_s']:>5}{r['precision']:>11}{r['recall']:>8}"
              f"{r['f1']:>7}{r['key_accuracy']:>10}{r['false_per_min']:>11}")
    print("\nSaved results/summary.csv and results/events.csv")


if __name__ == "__main__":
    main()
