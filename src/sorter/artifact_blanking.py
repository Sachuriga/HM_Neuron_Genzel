"""Blank (set to zero) the moments of large artifacts before spike sorting.

WHY
---
Some recordings (Jacky_tetrodes 2020) have bursts of 0.5-2 mV that last ~1-10 ms:
chewing, cable knocks, static. They reach many tetrodes at once, so the global
median and the shared-noise step (shared_noise.py) leave a lot of them, and the
sorter turns them into hundreds of "units" (for a 1 MS4 sort of Rat1 20201005:
1026 units, all labelled noise).

WHAT
----
Run on the PREPROCESSED recording (band-pass, reference, shared noise), with each
channel's noise SD estimated from its median absolute deviation:

  global artifact:   at least MIN_TETRODES tetrodes have a channel over
                     K_SD x noise SD within the same +-COINCIDENCE_MS.
                     A spike lives on ONE tetrode, so this is noise; ALL
                     channels are blanked.
  tetrode artifact:  a channel of a tetrode is over ABS_UV microvolts.
                     No hippocampal / cortical spike is that large; only THAT
                     tetrode is blanked.

Every period is widened by PAD_MS on both sides, so the ramps of the artifact go
too. Blanked samples are 0 (the baseline of filtered data), so the sorter detects
nothing there. The periods are saved (artifact_periods.npz) so the time that was
blanked can be excluded from firing-rate analysis.
"""
import json
from pathlib import Path

import numpy as np
from spikeinterface.core.core_tools import define_function_from_class
from spikeinterface.preprocessing.basepreprocessor import BasePreprocessor, BasePreprocessorSegment

__version__ = "1.0"   # spikeinterface checks it when a saved recording is loaded again

K_SD = 10.0             # threshold for the global test, in noise SDs
MIN_TETRODES = 4        # tetrodes that must cross it together
COINCIDENCE_MS = 0.5    # "together" = within this many ms
ABS_UV = 1000.0         # any channel over this (uV) -> blank its tetrode
PAD_MS = 3.0            # widen every period by this on both sides
CHUNK_S = 10.0          # detection reads the recording in chunks of this size


def noise_sd(recording, n_chunks=40, chunk_s=1.0, seed=0):
    """Noise SD per channel (MAD / 0.6745) from random 1 s chunks, in the
    recording's own units (raw counts)."""
    fs = recording.get_sampling_frequency()
    n = recording.get_num_samples()
    size = int(chunk_s * fs)
    starts = np.random.default_rng(seed).integers(0, max(n - size, 1), n_chunks)
    x = np.concatenate([recording.get_traces(start_frame=int(s), end_frame=int(s) + size)
                        for s in starts]).astype(np.float32)
    return np.median(np.abs(x - np.median(x, 0)), 0) / 0.6745


def _runs(mask):
    """[start, end) of every run of True in a 1-D boolean array."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _dilate(mask, w):
    """Widen every True of a 1-D mask by w samples on both sides."""
    if w <= 0 or not mask.any():
        return mask
    c = np.cumsum(np.r_[0, mask.astype(np.int32)])
    n = mask.size
    i = np.arange(n)
    return (c[np.minimum(i + w + 1, n)] - c[np.maximum(i - w, 0)]) > 0


def detect_chunk(x, groups, thr_counts, abs_counts, coinc, min_tetrodes):
    """Artifact masks of one chunk (samples x channels, in counts).

    Returns (global_mask[t], tetrode_mask[t, g]) before padding."""
    n_groups = int(groups.max()) + 1
    ax = np.abs(x)
    over = ax > thr_counts
    huge = ax > abs_counts
    tet_over = np.zeros((x.shape[0], n_groups), bool)
    tet_huge = np.zeros((x.shape[0], n_groups), bool)
    for g in range(n_groups):
        cols = groups == g
        tet_over[:, g] = _dilate(over[:, cols].any(1), coinc)
        tet_huge[:, g] = huge[:, cols].any(1)
    global_mask = tet_over.sum(1) >= min_tetrodes
    return global_mask, tet_huge


def find_artifact_periods(recording, k_sd=K_SD, min_tetrodes=MIN_TETRODES,
                          coincidence_ms=COINCIDENCE_MS, abs_uv=ABS_UV, pad_ms=PAD_MS,
                          chunk_s=CHUNK_S, progress=True):
    """Scan ``recording`` (one segment) and return the artifact periods.

    Returns dict(global_periods=(n,2) int64 [start,end) samples,
                 tetrode_periods={group index: (m,2)}, groups=channel->group index,
                 settings=...)."""
    fs = recording.get_sampling_frequency()
    n = recording.get_num_samples()
    _, groups = np.unique(np.asarray(recording.get_property("group")), return_inverse=True)
    n_groups = int(groups.max()) + 1
    gains = recording.get_channel_gains()
    gain = np.asarray(gains if gains is not None else np.ones(recording.get_num_channels()), float)
    sd = noise_sd(recording)
    thr = k_sd * sd
    abs_counts = abs_uv / gain
    coinc = int(round(coincidence_ms * fs / 1000))
    pad = int(round(pad_ms * fs / 1000))
    size = int(chunk_s * fs)
    edge = coinc + pad + 1                       # overlap, so nothing is cut at chunk borders

    g_starts, g_ends = [], []
    t_periods = {g: ([], []) for g in range(n_groups)}
    n_chunks = (n + size - 1) // size
    for i, a in enumerate(range(0, n, size)):
        b = min(a + size, n)
        lo, hi = max(a - edge, 0), min(b + edge, n)
        x = recording.get_traces(start_frame=lo, end_frame=hi)
        gm, tm = detect_chunk(x, groups, thr, abs_counts, coinc, min_tetrodes)
        gm = _dilate(gm, pad)[a - lo:b - lo]
        s, e = _runs(gm)
        g_starts.append(s + a); g_ends.append(e + a)
        for g in range(n_groups):
            m = _dilate(tm[:, g], pad)[a - lo:b - lo]
            s, e = _runs(m)
            t_periods[g][0].append(s + a); t_periods[g][1].append(e + a)
        if progress and (i % 60 == 0 or i == n_chunks - 1):
            print(f"[artifacts] scanning: {100 * (i + 1) / n_chunks:5.1f} %", flush=True)

    def merge(starts, ends):
        s = np.concatenate(starts) if starts else np.zeros(0, np.int64)
        e = np.concatenate(ends) if ends else np.zeros(0, np.int64)
        if s.size == 0:
            return np.zeros((0, 2), np.int64)
        order = np.argsort(s)
        s, e = s[order], e[order]
        out = [[s[0], e[0]]]
        for a, b in zip(s[1:], e[1:]):
            if a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return np.asarray(out, np.int64)

    settings = dict(k_sd=k_sd, min_tetrodes=min_tetrodes, coincidence_ms=coincidence_ms,
                    abs_uv=abs_uv, pad_ms=pad_ms)
    return dict(global_periods=merge(g_starts, g_ends),
                tetrode_periods={g: merge(*t_periods[g]) for g in range(n_groups)},
                groups=groups, n_samples=n, fs=fs, settings=settings, noise_sd=sd)


def summary(periods):
    """One log line: how much was blanked."""
    n, fs = periods["n_samples"], periods["fs"]
    gp = periods["global_periods"]
    g_frac = (gp[:, 1] - gp[:, 0]).sum() / n if len(gp) else 0.0
    per_tet = [((p[:, 1] - p[:, 0]).sum() / n if len(p) else 0.0)
               for p in periods["tetrode_periods"].values()]
    worst = int(np.argmax(per_tet)) if per_tet else 0
    return (f"Artifacts: {len(gp)} period(s) on all tetrodes = {100 * g_frac:.2f} % of the "
            f"recording ({g_frac * n / fs / 60:.1f} min) blanked; tetrode-only (> "
            f"{periods['settings']['abs_uv']:.0f} uV): mean {100 * np.mean(per_tet):.2f} %, "
            f"most on group {worst} ({100 * per_tet[worst]:.2f} %).")


def save_periods(periods, path):
    np.savez(path, global_periods=periods["global_periods"], groups=periods["groups"],
             noise_sd=periods["noise_sd"], fs=periods["fs"], n_samples=periods["n_samples"],
             settings=np.array(json.dumps(periods["settings"])),
             **{f"tetrode_{g}": p for g, p in periods["tetrode_periods"].items()})


def _channel_periods(periods):
    """Per channel: the (k,2) periods to blank (global + its tetrode's)."""
    out = []
    gp = periods["global_periods"]
    for g in periods["groups"]:
        tp = periods["tetrode_periods"][int(g)]
        both = np.concatenate([gp, tp]) if len(tp) else gp
        out.append(both[np.argsort(both[:, 0])] if len(both) else both)
    return out


class ArtifactBlankingRecording(BasePreprocessor):
    """SpikeInterface step: zero each channel inside its artifact periods.
    Lazy: ``periods`` comes from find_artifact_periods (one segment)."""

    def __init__(self, recording, periods_file):
        BasePreprocessor.__init__(self, recording)
        d = np.load(periods_file)
        periods = dict(global_periods=d["global_periods"], groups=d["groups"],
                       tetrode_periods={int(k[8:]): d[k] for k in d.files if k.startswith("tetrode_")})
        per_channel = _channel_periods(periods)
        for parent_segment in recording._recording_segments:
            self.add_recording_segment(ArtifactBlankingSegment(parent_segment, per_channel))
        self._kwargs = dict(recording=recording, periods_file=str(periods_file))


class ArtifactBlankingSegment(BasePreprocessorSegment):
    def __init__(self, parent_segment, per_channel):
        BasePreprocessorSegment.__init__(self, parent_segment)
        self.per_channel = per_channel

    def get_traces(self, start_frame, end_frame, channel_indices):
        parent = self.parent_recording_segment
        start_frame = 0 if start_frame is None else int(start_frame)
        end_frame = parent.get_num_samples() if end_frame is None else int(end_frame)
        traces = parent.get_traces(start_frame, end_frame, channel_indices)
        chans = np.arange(len(self.per_channel))[
            slice(None) if channel_indices is None else channel_indices]
        traces = np.array(traces, copy=True)
        for col, ch in enumerate(np.atleast_1d(chans)):
            p = self.per_channel[int(ch)]
            if not len(p):
                continue
            i0 = np.searchsorted(p[:, 1], start_frame, side="right")
            i1 = np.searchsorted(p[:, 0], end_frame, side="left")
            for a, b in p[i0:i1]:
                traces[max(a, start_frame) - start_frame:min(b, end_frame) - start_frame, col] = 0
        return traces


blank_artifacts = define_function_from_class(source_class=ArtifactBlankingRecording,
                                             name="blank_artifacts")


def blank_recording(recording, output_dir, **settings):
    """Find the artifacts of ``recording``, save them to output_dir/artifact_periods.npz
    (reused when already there) and return the blanked recording."""
    path = Path(output_dir) / "artifact_periods.npz"
    wanted = dict(k_sd=K_SD, min_tetrodes=MIN_TETRODES, coincidence_ms=COINCIDENCE_MS,
                  abs_uv=ABS_UV, pad_ms=PAD_MS)
    wanted.update(settings)
    if path.is_file():
        with np.load(path) as d:
            same = (json.loads(str(d["settings"])) == wanted
                    and int(d["n_samples"]) == recording.get_num_samples())
        if not same:
            print("Artifact periods were found with other settings; finding them again.")
            path.unlink()
    if not path.is_file():
        print(f"Finding large artifacts (> {wanted['k_sd']:g} SD on >= "
              f"{wanted['min_tetrodes']} tetrodes, or > {wanted['abs_uv']:g} uV)...")
        periods = find_artifact_periods(recording, **wanted)
        save_periods(periods, path)
        print(summary(periods))
    else:
        d = np.load(path)
        periods = dict(global_periods=d["global_periods"], groups=d["groups"],
                       n_samples=int(d["n_samples"]), fs=float(d["fs"]),
                       settings=json.loads(str(d["settings"])),
                       tetrode_periods={int(k[8:]): d[k] for k in d.files if k.startswith("tetrode_")})
        print(f"Using the artifact periods found earlier ({path.name}). " + summary(periods))
    return blank_artifacts(recording, path)
