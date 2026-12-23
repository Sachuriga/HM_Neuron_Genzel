"""One clock for the 12 eye cameras and the ephys (step 4, TRACK_MODE = cameras).

Every camera runs on its own crystal. Frame i of one camera is therefore not frame i of
another: they start about 30 ms apart and are 55-87 ms apart after an hour. Step 2 averages
the twelve clocks, which is right for the stitched video but leaves every single camera up to
~50 ms off. Here each camera keeps its own frame times:

  camera clock --(line through the .meta file)--> PC clock --(LED against Trodes DIO)--> session seconds

Session seconds are 'Seconds From Creation' of step 2: Trodes samples since the first sample,
divided by the sampling rate, i.e. the clock of the spikes, the LFP and the NWB.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sync_fit

FPS = 30.0
KEYFRAME = 250                    # the eye videos have a complete picture every 250 frames


class SyncError(RuntimeError):
    """The cameras cannot be put on the ephys clock reliably. Tracking must not go on."""


# --------------------------------------------------------------- camera clock -> PC clock
@dataclass
class CameraClock:
    """Frame times of one camera on the PC clock (unix seconds)."""
    camera: int
    t: np.ndarray                 # start of each frame's life in the camera, on the PC clock
    jitter_ms: float              # 95 % of |callback time - line|
    lost: int                     # frames the camera skipped

    def frame_at(self, when):
        """Index of the frame nearest to each time in `when` (-1 = outside the video)."""
        when = np.asarray(when, float)
        i = np.clip(np.searchsorted(self.t, when), 1, len(self.t) - 1)
        i = np.where(when - self.t[i - 1] <= self.t[i] - when, i - 1, i)
        half = 0.75 / FPS
        return np.where(np.abs(self.t[i] - when) <= half, i, -1)


def read_camera_clock(meta_file, camera):
    """The .meta file gives, per frame, the camera's own time stamp and the PC time at which
    the frame arrived. The arrival jitters, the camera clock does not: a robust line through
    both puts the camera's time stamps on the PC clock."""
    m = np.genfromtxt(meta_file, delimiter=",", names=True, dtype=None, encoding="utf-8")
    g0 = m["callback_gpu_ts"][0]
    g = (m["callback_gpu_ts"] - g0) / 1e6
    f = (m["frame_gpu_ts"] - g0) / 1e6
    c = m["callback_clock_ts"].astype(float)
    ref = c[0]
    keep = np.ones(len(g), bool)
    for _ in range(3):
        b, a = np.polyfit(g[keep], c[keep] - ref, 1)
        r = (c - ref) - (a + b * g)
        keep = np.abs(r - np.median(r[keep])) < max(5 * np.median(np.abs(r[keep])), 2e-3)
    step = np.diff(m["frame_index"])
    return CameraClock(camera, a + b * f + ref, float(1e3 * np.percentile(np.abs(r), 95)),
                       int((step - 1).clip(min=0).sum()))


def read_all_clocks(ip_folder):
    metas = sorted(Path(ip_folder).glob("eye??_*.meta"))
    return {int(p.name[3:5]): read_camera_clock(p, int(p.name[3:5])) for p in metas}


# --------------------------------------------------------------- Trodes side
def read_dio(dat_file):
    """(seconds since the first sample of the recording, state) of one digital input."""
    raw = Path(dat_file).read_bytes()
    end = raw.index(b"<End settings>")
    head = dict(l.split(": ", 1) for l in raw[:end].decode("latin-1").splitlines() if ": " in l)
    start = raw.index(b"\n", end) + 1
    ev = np.frombuffer(raw[start:start + (len(raw) - start) // 5 * 5], dtype=np.dtype([("t", "<u4"), ("s", "u1")]))
    fs = float(head.get("Clockrate", head.get("Clock rate", 30000)))
    return (ev["t"].astype(np.int64) - int(head["First_timestamp"])) / fs, ev["s"].astype(int), head


def pulse_middles(t, s):
    """Middle of every ON period. Middles, not edges: a slow edge in the picture moves the
    start and the end of a pulse in opposite directions and cancels."""
    t, s = np.asarray(t, float), np.asarray(s, int)
    d = np.diff(np.r_[0, s, 0])
    on, off = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    ok = (on > 0) & (off < len(t))
    return (t[on[ok]] + t[off[ok]]) / 2


def led_from_trace(value, times, period):
    """ON-period middles of an LED from the brightness of its patch, with sub-frame precision:
    the crossing of the half level is interpolated between two frames."""
    v = np.asarray(value, float)
    lo, hi = np.percentile(v, (10, 90))
    if hi - lo < 4:
        return np.empty(0)
    x = (v - (lo + hi) / 2) / (hi - lo)
    up = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    down = np.flatnonzero((x[:-1] >= 0) & (x[1:] < 0))
    cross = lambda k: times[k] + (times[k + 1] - times[k]) * (-x[k]) / (x[k + 1] - x[k])
    a, b = cross(up), cross(down)
    j = np.searchsorted(b, a)
    ok = j < len(b)
    a, b = a[ok], b[j[ok]]
    good = np.abs((b - a) - period / 2) < 0.25 * period
    return (a[good] + b[good]) / 2


# --------------------------------------------------------------- LEDs in the pictures
PERIOD = {"blue": 0.4028, "red": 2.0036}      # s, as recorded on Din1 (blue) and Din2 (red)
DIN = {"blue": 1, "red": 2}


def _pictures(cap, start, n):
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for _ in range(n):
        ok, f = cap.read()
        if not ok:
            return
        yield f


def find_leds(cap, start, n=500):
    """{colour: (x, y)} of the blinking LEDs in the raw picture: the place whose brightness
    follows the LED's own frequency best. Empty for cameras that see no LED."""
    small = [cv2.resize(f, (f.shape[1] // 4, f.shape[0] // 4), interpolation=cv2.INTER_AREA) for f in _pictures(cap, start, n)]
    if len(small) < n // 2:
        return {}
    x = np.stack(small).astype(np.float32)
    x -= x.mean(0)
    t = np.arange(len(x)) / FPS
    sd = x.std(0) + 1.
    out = {}
    for colour, period in PERIOD.items():
        p = np.abs(np.tensordot(np.exp(-2j * np.pi * t / period), x, (0, 0))) / len(x)
        r = (p / sd * (p > 5)).max(2)
        r[:16] = 0
        y, xx = np.unravel_index(r.argmax(), r.shape)
        if r[y, xx] > .5:
            out[colour] = (int(xx) * 4 + 2, int(y) * 4 + 2)
    return out


def _only(w, colour):
    """The blinking of one LED where both shine on the same spot. A mean over one blue period
    (12 frames) removes the blue blinking and leaves the slow red one; the rest is the blue one.
    The middles of the pulses stay where they are."""
    n = 12
    k = np.r_[.5, np.ones(n - 1), .5] / n
    pad = np.pad(w, ((n // 2, n // 2), (0, 0)), mode="edge")
    slow = np.stack([np.convolve(pad[:, j], k, "valid") for j in range(w.shape[1])], 1)
    return slow if colour == "red" else w - slow


def led_pulses(video, clock, stretches=8, seconds=40):
    """Middles of the LED pulses on this camera's PC-clock times, from a few stretches of the
    video. {colour: (x, y, [times as seen, times with the other LED filtered out])}"""
    cap = cv2.VideoCapture(str(video))
    n = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(clock.t))
    m = int(seconds * FPS)
    if n < 3 * m:
        return {}
    leds = find_leds(cap, n // 2 // KEYFRAME * KEYFRAME)
    if not leds:
        return {}
    times = {c: ([], []) for c in leds}
    for a in np.linspace(int(60 * FPS), n - m - 2 * KEYFRAME, stretches).astype(int) // KEYFRAME * KEYFRAME:
        v = {c: [] for c in leds}
        for f in _pictures(cap, int(a), m):
            for c, (x, y) in leds.items():
                v[c].append(f[max(y - 5, 0):y + 6, max(x - 5, 0):x + 6].reshape(-1, 3).mean(0))
        for c in leds:
            w = np.array(v[c])
            if len(w) > 60:
                for k, u in enumerate((w, _only(w, c))):
                    times[c][k].append(led_from_trace(u[:, u.std(0).argmax()], clock.t[a:a + len(w)], PERIOD[c]))
    return {c: (*leds[c], [np.concatenate(t) for t in times[c]]) for c in leds if times[c][0]}


def save_npz(path, **arrays):
    """Complete or not at all: a run that is broken off must not leave half a file."""
    tmp = Path(str(path) + ".part.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


# --------------------------------------------------------------- all cameras on the ephys clock
class SessionClock:
    """Session seconds (ephys clock) of every frame of every camera.

    The cameras expose one picture column after the other (left to right in the raw picture),
    so a time also needs the column: `delay_per_px` seconds per pixel."""

    def __init__(self, cams, delay_per_px, qc=None):
        self.cams, self.delay_per_px, self.qc = cams, float(delay_per_px), qc or {}

    def column(self, camera, x):
        """Column in the raw picture for x in the rotated one (bottom row is upside down)."""
        return 599 - np.asarray(x, float) if camera >= 7 else np.asarray(x, float)

    def seconds(self, camera, frame, x=299.5):
        """Session time at which `camera` saw column x (rotated picture) in this frame."""
        return self.cams[camera][frame] + (self.column(camera, x) - 299.5) * self.delay_per_px

    def frame_at(self, camera, seconds):
        """Frame of this camera nearest to each session time; -1 where there is none."""
        t = self.cams[camera]
        s = np.asarray(seconds, float)
        i = np.clip(np.searchsorted(t, s), 1, len(t) - 1)
        i = np.where(s - t[i - 1] <= t[i] - s, i - 1, i)
        return np.where(np.abs(t[i] - s) < .75 / FPS, i, -1)

    def save(self, path):
        save_npz(path, delay_per_px=self.delay_per_px, qc=json.dumps(self.qc),
                            **{f"cam{q}": t for q, t in self.cams.items()})

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls({int(k[3:]): z[k] for k in z.files if k.startswith("cam")}, z["delay_per_px"], json.loads(str(z["qc"])))


def _dio_files(ip):
    out = {}
    for c, n in DIN.items():
        hits = sorted(ip.glob(f"*merged.DIO/*Din{n}.dat")) or sorted(ip.glob(f"*.DIO/*Din{n}.dat"))
        if hits:
            out[c] = hits[-1]
    return out


def fit_session(ip_folder, delay_per_px, camera_delay, threads=12, say=print, session_time=None):
    """Per-camera session clock of one recording, straight from the .meta files, the LEDs and
    the Trodes inputs.

    delay_per_px, camera_delay: from the calibration file (the same in every session).
    The blue LED gives the exact time. The red one only tells which blue blink it is: where both
    shine on one spot the red signal has to be smoothed, and then the slow brightness changes
    of the camera after each switch make it 10 to 15 ms late.
    session_time: the seconds of the session frames from step 2. Only used to say which blink it
    is: blue alone repeats every 0.4 s, and the clocks of the two computers can be further apart.
    Raises SyncError when the LEDs contradict each other or the clocks do not fit."""
    ip = Path(ip_folder)
    clocks = read_all_clocks(ip)
    videos = {int(p.name[3:5]): p for p in sorted(ip.glob("eye??_*.mp4"))}
    dio = _dio_files(ip)
    if not dio:
        raise SyncError(f"no DIO files (Din1/Din2) in {ip}: run step 1 first")
    pulses, head = {}, None
    for c, f in dio.items():
        t, s, head = read_dio(f)
        pulses[c] = pulse_middles(t, s)
    fs = float(head.get("Clockrate", 30000))
    # PC time of session second 0, as the Trodes computer wrote it into the header
    zero = int(head["System_time_at_creation"]) / 1000 + (int(head["First_timestamp"]) - int(head["Timestamp_at_creation"])) / fs
    # the two programs use different time zones: a whole number of hours, found once for all
    # cameras from the start and the end of the recordings
    first = np.median([c.t[0] for c in clocks.values()]) - zero
    last = np.median([c.t[-1] for c in clocks.values()]) - zero
    d0, d1 = min(p[0] for p in pulses.values() if len(p)), max(p[-1] for p in pulses.values() if len(p))
    hours = 3600. * round(((d0 - first) + (d1 - last)) / 2 / 3600)
    zero -= hours
    with ThreadPoolExecutor(threads) as ex:
        seen = dict(zip(videos, ex.map(lambda q: led_pulses(videos[q], clocks[q]), videos)))
    fits, weak = {}, []
    for q, leds in seen.items():
        for c, (x, y, both) in leds.items():
            best, why = None, "no blinks"
            for t in both:                       # as seen, or filtered: the one that fits the ephys better
                t = t - zero + (x - 299.5) * delay_per_px + camera_delay.get(q, 0.)
                d = pulses[c][(pulses[c] > t.min(initial=np.inf) - 60) & (pulses[c] < t.max(initial=-np.inf) + 60)]
                try:
                    f = sync_fit.fit_led_clock(t, d, PERIOD[c])
                except sync_fit.SyncFitError as e:
                    why = str(e) if best is None else why
                    continue
                if f.resid_med_abs > .008 or f.match_frac_video < .8 or f.hour_shift:
                    why = f"blinks {1000 * f.resid_med_abs:.0f} ms off, {f.match_frac_video:.0%} matched"
                elif best is None or f.resid_med_abs < best.resid_med_abs:
                    best = f
            if best is None:
                weak.append(f"camera {q} {c}: {why}")
            else:
                fits[q, c] = best
    if weak:
        say(f"[clock] LEDs not used ({len(weak)}): " + "; ".join(weak))
    if len({q for q, _ in fits}) < 2:
        raise SyncError("fewer than two cameras show an LED that follows Din1 or Din2")
    a, b = np.median([clocks[q].t[0] for q in clocks]) - zero, np.median([clocks[q].t[-1] for q in clocks]) - zero
    at = np.array([a, b])
    off = {k: f.predict(at) - at for k, f in fits.items()}          # s to add at the start and at the end
    red = [v for (q, c), v in off.items() if c == "red"]
    blue = [v for (q, c), v in off.items() if c == "blue"]
    turns = 0
    if red and blue:                                                # blue is known up to 0.4 s, red up to 2 s
        gap = np.median(red, 0) - np.median(blue, 0)
        turns = int(np.round(gap.mean() / PERIOD["blue"]))
        rest = gap - turns * PERIOD["blue"]
        if np.abs(rest).max() > .03:
            raise SyncError(f"red and blue LED disagree by {1000 * rest[0]:.0f} / {1000 * rest[1]:.0f} ms (start / end)")
        blue = [v + turns * PERIOD["blue"] for v in blue]
    elif blue and session_time is not None:                         # no red LED: nearest to step 2
        n = min(len(session_time), min(len(c.t) for c in clocks.values()))
        mean = np.mean([c.t[:n] - zero + camera_delay.get(q, 0.) for q, c in clocks.items()], 0)
        gap = float(np.median(np.asarray(session_time, float)[:n] - mean)) - float(np.median(blue))
        turns = int(np.round(gap / PERIOD["blue"]))
        if abs(gap - turns * PERIOD["blue"]) > .15:
            raise SyncError(f"no camera shows the red LED, and the time of step 2 lies {1000 * abs(gap - turns * PERIOD['blue']):.0f} ms "
                            "between two blinks of the blue one: it cannot be said which blink is which")
        blue = [v + turns * PERIOD["blue"] for v in blue]
        say(f"[clock] no usable red LED: the blinks were counted with the time of step 2 ({turns:+d} blinks)")
    elif blue:
        raise SyncError("no camera shows the red LED: it cannot be said which blink of the blue one is which")
    exact = "blue" if len(blue) >= 2 else "red"
    o = np.median(np.array(blue if exact == "blue" else red), 0)
    per_cam = {q: 1000 * float(np.mean(v - o + (turns * PERIOD["blue"] if c == "blue" else 0)))
               for (q, c), v in sorted(off.items()) if c == exact}
    slope = (o[1] - o[0]) / (b - a)
    cams = {q: (c.t - zero) + o[0] + slope * (c.t - zero - a) + camera_delay.get(q, 0.) for q, c in clocks.items()}
    n = min(map(len, cams.values()))
    first = np.array([cams[q][0] for q in sorted(cams)])
    last = np.array([cams[q][n - 1] for q in sorted(cams)])
    qc = dict(exact_time_from=exact, leds=[f"{q} {c}" for q, c in sorted(fits)], hours=hours / 3600, offset_ms=(1000 * o).round(2).tolist(),
              rate_ppm=round(1e6 * slope, 2), blue_whole_periods=turns,
              camera_error_ms={str(q): round(v, 2) for q, v in per_cam.items()},
              residual_ms={f"{q} {c}": round(1000 * f.resid_med_abs, 2) for (q, c), f in fits.items()},
              matched={f"{q} {c}": round(min(f.match_frac_video, 1.), 3) for (q, c), f in fits.items()},
              jitter_ms={str(q): round(c.jitter_ms, 2) for q, c in clocks.items()},
              lost_frames={str(q): c.lost for q, c in clocks.items()},
              spread_ms=dict(start=round(1000 * float(np.ptp(first)), 1), end=round(1000 * float(np.ptp(last)), 1)))
    bad = [f"camera {q}: {v:+.1f} ms" for q, v in per_cam.items() if abs(v) > 12]
    if bad:
        raise SyncError("the LED times of single cameras do not fit the others: " + ", ".join(bad))
    if abs(slope) > 2e-4:
        raise SyncError(f"camera and ephys clock run {1e6 * slope:.0f} ppm apart (limit 200)")
    return SessionClock(cams, delay_per_px, qc)
