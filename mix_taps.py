"""Add recorded neighbour taps to your own takes at random, known times.

Example:
    python mix_taps.py --user take1.mp4 take2.mp4 --neighbour neighbour.mp4 --expect 60

For each take and rate this writes to mixed/:
    <take>_r<rate>.mp4   original video with the mixed sound (only with --video; large files)
    <take>_r<rate>.wav   the mixed sound
    <take>_r<rate>.csv   the time of every added neighbour tap
It also writes mixed/neighbour_clips.wav, so you can hear which taps were found.
"""
import argparse
import csv
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import numpy as np

SR = 48000
WINDOW, HOP = int(0.005 * SR), int(0.001 * SR)   # 5 ms window, 1 ms hop
PRE, POST = int(0.010 * SR), int(0.150 * SR)     # clip kept around each tap
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(args):
    p = subprocess.run([FFMPEG, "-v", "error", "-y", *args], capture_output=True)
    if p.returncode:
        sys.exit("ffmpeg failed: " + p.stderr.decode(errors="replace").strip())
    return p.stdout


def load_audio(path):
    """Mono float audio at 48 kHz. Pads a late audio start so times match the video."""
    if not Path(path).is_file():
        sys.exit(f"File not found: {path}")
    raw = run_ffmpeg(["-i", str(path), "-vn", "-af", "aresample=async=1:first_pts=0",
                      "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"])
    x = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
    if x.size < SR:
        sys.exit(f"{path} has less than 1 second of sound")
    return x


def has_video(path):
    p = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True)
    return b"Video:" in p.stderr


def save_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def high_pass(x, cutoff=200):
    n = 2 ** int(np.ceil(np.log2(len(x) + SR // 10)))   # power of two: some lengths are very slow
    spectrum = np.fft.rfft(x, n)
    f = np.fft.rfftfreq(n, 1 / SR)
    spectrum *= np.clip((f - cutoff / 2) / (cutoff / 2), 0, 1)
    return np.fft.irfft(spectrum, n)[:len(x)]


def find_taps(x, threshold, min_gap):
    """Sample index of each tap: short-time energy above median + threshold * MAD (report eq. 1)."""
    total = np.concatenate([[0.0], np.cumsum(high_pass(x) ** 2)])
    starts = np.arange(0, len(x) - WINDOW, HOP)
    energy = total[starts + WINDOW] - total[starts]
    median = np.median(energy)
    mad = np.median(np.abs(energy - median))
    above = energy > median + threshold * max(mad, 1e-12)
    taps, last = [], -np.inf
    for i in np.flatnonzero(above):
        t = starts[i] + WINDOW          # the newest sample is the one that crossed
        if t - last > min_gap * SR:
            taps.append(int(t))
        last = t                        # ringing keeps extending the same tap
    return taps


def cut_clips(x, taps):
    fade = np.ones(PRE + POST)
    n_in, n_out = PRE // 2, POST // 3
    fade[:n_in] = np.linspace(0, 1, n_in)
    fade[-n_out:] = np.linspace(1, 0, n_out)
    return [(t, x[t - PRE:t + POST] * fade) for t in taps if t >= PRE and t + POST <= len(x)]


def mix(user, clips, rate, gain, rng):
    """Taps arrive at random (Poisson process), independently of your own taps."""
    out = user.copy()
    span = len(user) - PRE - POST
    times = np.sort(rng.integers(PRE, PRE + span, rng.poisson(rate * span / SR)))
    events = []
    for t in times:
        c = int(rng.integers(len(clips)))
        out[t - PRE:t + POST] += gain * clips[c][1]
        events.append((t / SR, c + 1, clips[c][0] / SR))
    return out, events


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--user", nargs="+", required=True, help="your takes (video or audio)")
    p.add_argument("--neighbour", required=True, help="recording containing only neighbour taps")
    p.add_argument("--rates", nargs="+", type=float, default=[0, 0.5, 1, 2, 4], help="taps per second")
    p.add_argument("--gain", type=float, default=1.0, help="neighbour loudness; 1 = as recorded")
    p.add_argument("--threshold", type=float, default=30.0, help="raise if noises are counted as taps")
    p.add_argument("--min-gap", type=float, default=0.25, help="shortest time between neighbour taps (s)")
    p.add_argument("--expect", type=int, help="how many neighbour taps you made")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--video", action="store_true", help="also save videos with the mixed sound")
    p.add_argument("--out", default="mixed")
    a = p.parse_args()

    if len({Path(u).stem for u in a.user}) != len(a.user):
        sys.exit("Two takes have the same file name; rename one so results are not overwritten")
    if min(a.rates) < 0:
        sys.exit("Rates cannot be negative")

    out = Path(a.out)
    out.mkdir(exist_ok=True)

    neighbour = load_audio(a.neighbour)
    if np.max(np.abs(neighbour)) >= 0.99:
        print("WARNING: neighbour recording is distorted (too loud). Tap more softly and re-record.")
    clips = cut_clips(neighbour, find_taps(neighbour, a.threshold, a.min_gap))
    print(f"Found {len(clips)} neighbour taps")
    if not clips:
        sys.exit("No taps found. Try a lower --threshold.")
    if a.expect and len(clips) != a.expect:
        print(f"WARNING: expected {a.expect}. Listen to neighbour_clips.wav and adjust --threshold.")
    gap = np.zeros(SR // 2)
    save_wav(out / "neighbour_clips.wav", np.concatenate([s for _, c in clips for s in (c, gap)]))

    videos = []
    for n, path in enumerate(a.user):
        user = load_audio(path)
        if np.max(np.abs(user)) >= 0.99:
            print(f"WARNING: {path} is distorted (too loud).")
        video = a.video and has_video(path)
        for rate in a.rates:
            rng = np.random.default_rng([a.seed, n, int(round(rate * 1000))])
            mixed, events = mix(user, clips, rate, a.gain, rng)
            peak = np.max(np.abs(mixed))
            if peak > 1:
                mixed /= peak
                print(f"  note: whole mix turned down by {20 * np.log10(peak):.1f} dB to avoid distortion")
            stem = out / f"{Path(path).stem}_r{rate:g}"
            save_wav(f"{stem}.wav", mixed)
            with open(f"{stem}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["time_s", "clip", "time_in_neighbour_recording_s"])
                w.writerows((f"{t:.4f}", c, f"{s:.4f}") for t, c, s in events)
            if video:
                videos.append(["-i", str(path), "-i", f"{stem}.wav", "-map", "0:v:0", "-map", "1:a:0",
                               "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", f"{stem}.mp4"])
            print(f"  {Path(path).name}, {rate:g}/s: added {len(events)} taps")
    if videos:
        print(f"Saving {len(videos)} videos...")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(run_ffmpeg, videos))


if __name__ == "__main__":
    main()
