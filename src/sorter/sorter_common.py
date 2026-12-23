"""
Shared post-sorting helpers for sorting.py (step 7) and step u.

Keep the post-sorting analysis (metrics, quality-check labels, Phy export, Phy
auto-curation) and the curated-metrics recompute in one place.

Contents:
- QUALITY_CHECK_THRESHOLDS   : the tetrode quality-check cutoffs.
- label_units_quality_check  : good/mua/noise labeling from the quality metrics.
- analyze_and_export         : analyzer -> metrics -> labels -> Phy -> Phy
                               auto-curation (phy_autocurate.py) -> cleanup.
"""

import shutil
from pathlib import Path, PureWindowsPath

import numpy as np
import spikeinterface.full as si


# Worker processes for "Fitting PCA" (principal_components). Always 1: with more,
# SpikeInterface 0.104 starts a NEW process pool for every single unit, 2-3 s each on
# Windows, for work of a few milliseconds. A recording with 450 clusters then waits
# 20 minutes in step 7 and again in step u. The numbers are identical with 1.
PCA_FIT_JOBS = 1

# ──────────────────────────────────────────────────────────────────────────────
# AUTOMATED QUALITY CHECK — classic tetrode trio (LENIENT thresholds)
# ──────────────────────────────────────────────────────────────────────────────
# Two stages label each unit good / mua / noise. The "noise" gate is applied
# first, then the "mua" gate, so the outcome is:
#   fails NOISE gate -> "noise"; else fails MUA gate -> "mua"; else "good".
#
# NOISE (not a real, well-sampled unit):
#   snr        > 2.5 : SNR = spike amplitude / background noise; low SNR -> noise.
#   num_spikes > 100 : too few spikes to be a trustworthy unit -> noise.
#
# MUA (real spikes but multi-unit / contaminated):
#   isolation_distance > 8     : Isolation Distance (Harris et al., 2001) —
#                                Mahalanobis separation of the cluster; higher is
#                                better (lenient 8; typical 15-20). NaN when the
#                                cluster holds >half the region's spikes -> mua.
#   ISI violations, passed when EITHER of (ISI_GATE):
#   isi_violations_ratio <= 0.2      : ISI refractory violations (Hill et al., 2011) —
#                                      violation firing rate normalised by the unit's
#                                      overall rate; 0 = clean gap, higher = contaminated.
#                                      It is a RATIO, not a %: common cutoffs ~0.5
#                                      (lenient) / 0.2 (moderate) / 0.1 (strict).
#                                      Implemented via SI's 'isi_violation' metric, which
#                                      OUTPUTS the 'isi_violations_ratio' column.
#   isi_violations_fraction <= 0.005 : isi_violations_count / (num_spikes - 1), the
#                                      fraction of ISIs < 1.5 ms (0.5%). The ratio
#                                      scales with 1 / firing_rate**2: in a 0.4 Hz CA1
#                                      pyramidal cell over 70 min each violation adds
#                                      0.5, so ratio <= 0.2 alone means NO violation.
#                                      The fraction does not depend on the firing rate,
#                                      so such a cell with 4 violations (0.0024) passes.
#                                      Not an SI metric: see add_isi_violations_fraction.
#
# isolation_distance is an OUTPUT column of the 'mahalanobis' metric on
# spikeinterface 0.104 (requestable directly on 0.103); it needs the
# principal_components extension.
# NOTE: these cutoffs are the per-rig knobs to tune. A gate is "greater"/"less"
# = the value it must satisfy to PASS; failing it flags the unit into that category.
QUALITY_CHECK_THRESHOLDS = {
    "noise": {
        "snr": {"greater": 2.5, "less": None},
        "num_spikes": {"greater": 100, "less": None},
    },
    "mua": {
        "isolation_distance": {"greater": 8, "less": None},
    },
}

# The MUA gate on ISI violations: {metric: the value it must not exceed}. A unit
# passes when EITHER metric is at or under its cutoff. bombcell_label_units can
# only AND its gates, so this one is applied after it (_apply_isi_gate).
ISI_GATE = {
    "isi_violations_ratio": 0.2,
    "isi_violations_fraction": 0.005,
}


def add_isi_violations_fraction(qm):
    """Return a copy of the quality-metrics DataFrame `qm` with an
    isi_violations_fraction column, isi_violations_count / (num_spikes - 1)
    (NaN below 2 spikes), right after isi_violations_count. phy_genzel shows the
    same number as a live column. `qm` comes back as is if it lacks either
    input column."""
    if "isi_violations_count" not in qm.columns or "num_spikes" not in qm.columns:
        return qm
    n_isis = qm["num_spikes"].astype(float) - 1
    fraction = qm["isi_violations_count"] / n_isis.where(n_isis > 0)
    out = qm.drop(columns="isi_violations_fraction", errors="ignore")
    out.insert(out.columns.get_loc("isi_violations_count") + 1,
               "isi_violations_fraction", fraction)
    return out


def _apply_isi_gate(labels_df, qm, cutoffs):
    """Relabel the 'good' units of `labels_df` that fail the ISI gate as 'mua'
    (a noise unit stays noise, as with the other MUA gates). A unit fails when
    no metric of `cutoffs` is at or under its cutoff. A NaN value cannot pass,
    but a unit with every value NaN is not failed: as in bombcell's MUA gate,
    NaN means the metric could not be computed."""
    import pandas as pd

    values = qm.reindex(labels_df.index)[list(cutoffs)]
    passes = values.le(pd.Series(cutoffs)).any(axis=1) | values.isna().all(axis=1)
    failed = (labels_df["quality_label"] == "good") & ~passes
    labels_df = labels_df.copy()
    labels_df.loc[failed, "quality_label"] = "mua"

    if "isi_violations_ratio" in cutoffs and len(cutoffs) > 1:
        over_ratio = values["isi_violations_ratio"] > cutoffs["isi_violations_ratio"]
        kept = (labels_df["quality_label"] == "good") & over_ratio
        print(f"[QC] ISI gate: {int(kept.sum())} unit(s) over isi_violations_ratio "
              f"{cutoffs['isi_violations_ratio']} kept as good by "
              f"{', '.join(m for m in cutoffs if m != 'isi_violations_ratio')}; "
              f"{int(failed.sum())} unit(s) -> mua.")
    return labels_df


def label_units_quality_check(analyzer):
    """Label units good / mua / noise via the classic tetrode quality metrics
    (see QUALITY_CHECK_THRESHOLDS and ISI_GATE). Uses spikeinterface's
    bombcell_label_units purely as the thresholding engine, then applies the
    ISI gate itself.

    Best-effort: returns a DataFrame (unit-id index, 'quality_label' column) or
    None if unavailable or anything fails. It NEVER raises into the sorting
    pipeline, and it only thresholds metrics that were actually computed (a
    missing metric column would otherwise KeyError inside the engine).

    Requires the quality_metrics extension (snr, num_spikes, isolation_distance,
    isi_violations_ratio, isi_violations_count) to be computed first.
    """
    try:
        from spikeinterface.curation import bombcell_label_units
    except Exception as e:
        print(f"[QC] Thresholding engine unavailable in this spikeinterface "
              f"version ({e}); skipping quality-check labeling.")
        return None

    # Collect the metric columns that actually exist, so we can drop thresholds
    # for anything that wasn't computed.
    available = set()
    qm = None
    try:
        ext = analyzer.get_extension("quality_metrics")
        if ext is not None:
            qm = add_isi_violations_fraction(ext.get_data())
            available.update(qm.columns)
    except Exception:
        pass

    thresholds = {}
    dropped = []
    for cat, rules in QUALITY_CHECK_THRESHOLDS.items():
        kept = {m: r for m, r in rules.items() if m in available}
        dropped += [f"{cat}/{m}" for m in rules if m not in available]
        if kept:
            thresholds[cat] = kept
    isi_cutoffs = {m: c for m, c in ISI_GATE.items() if m in available}
    dropped += [f"mua/{m}" for m in ISI_GATE if m not in available]
    if dropped:
        print(f"[QC] Metrics not computed, thresholds skipped: {dropped}")
    if not thresholds and not isi_cutoffs:
        print("[QC] No usable metrics available; skipping quality-check labeling.")
        return None

    try:
        labels_df = bombcell_label_units(
            sorting_analyzer=analyzer,
            thresholds=thresholds,
            label_non_somatic=False,  # isolation-trio only; no waveform/non-somatic step
        )
        # Re-label the engine's output column to our quality-check naming.
        labels_df = labels_df.rename(columns={"bombcell_label": "quality_label"})
        if isi_cutoffs:
            labels_df = _apply_isi_gate(labels_df, qm, isi_cutoffs)
        counts = labels_df["quality_label"].value_counts().to_dict()
        print(f"[QC] Unit labels ({sum(counts.values())} units): {counts}")
        return labels_df
    except Exception as e:
        print(f"[QC] Quality-check labeling failed ({e}); skipping.")
        return None


# Two spikes of the SAME unit at most this far apart are one spike counted twice
# (e.g. after merging, in Phy, two clusters that both caught that spike). Used
# by the sorting pipeline (run_auto_curation) and step u (curated metrics + NWB).
DUPLICATE_CENSORED_PERIOD_MS = 0.3


def run_auto_curation(sorting, recording, n_jobs=4):
    """Automatic cluster refinement via SpikeInterface curation, best-effort:
      1. remove_duplicated_spikes — drop double-counted spikes within a unit
      2. remove_redundant_units   — drop duplicate units (same spikes twice)
    Returns a curated Sorting. NEVER raises into the pipeline — on any failure it
    returns the best sorting obtained so far.

    (unitrefine is NOT applied here: unitrefine_label_units is a model-based
    LABELING method needing a pretrained classifier — the available ones are
    Neuropixels-trained, so it isn't suitable for tetrodes out of the box.)
    """
    try:
        from spikeinterface.curation import (
            remove_duplicated_spikes, remove_redundant_units)
    except Exception as e:
        print(f"[curate] SpikeInterface curation unavailable ({e}); skipping auto-curation.")
        return sorting

    job_kwargs = {"n_jobs": n_jobs, "progress_bar": True}
    n_start = sorting.get_num_units()

    # 0. Make the unit ids plain signed integers.
    #    SpikeInterface 0.105's run_sorter_by_property returns UNSIGNED ids
    #    (uint64), and remove_redundant_units refuses them ("unit_ids dtype which
    #    are not 'i' or 'U'"). Its failure is caught below, so the redundant
    #    units were silently kept. int64 holds the same numbers and works with
    #    every version.
    if sorting.unit_ids.dtype.kind == "u":
        sorting = sorting.rename_units(sorting.unit_ids.astype("int64"))

    # 1. Remove duplicated spikes (operates on the Sorting; cheap, no analyzer).
    try:
        sorting = remove_duplicated_spikes(
            sorting, censored_period_ms=DUPLICATE_CENSORED_PERIOD_MS, method="keep_first")
    except Exception as e:
        print(f"[curate] remove_duplicated_spikes failed ({e}); continuing.")

    # 2 needs a (temporary, in-memory) analyzer with templates/noise for the
    # template-based redundant-unit removal.
    try:
        a = si.create_sorting_analyzer(sorting, recording, format="memory", sparse=True)
        a.compute("random_spikes", method="uniform", max_spikes_per_unit=500, **job_kwargs)
        a.compute("templates", **job_kwargs)
        a.compute("noise_levels", **job_kwargs)

        # Template-based redundant-unit removal.
        sorting = remove_redundant_units(a, remove_strategy="minimum_shift")
    except Exception as e:
        print(f"[curate] remove_redundant failed ({e}); "
              f"using the de-duplicated sorting.")

    print(f"[curate] Auto-curation: {n_start} -> {sorting.get_num_units()} units.")
    return sorting


def analyze_and_export(sorting, recording, output_dir, n_jobs=4, file_stem="",
                       cleanup=True, auto_curate=True):
    """Everything AFTER spike sorting: (optionally) auto-curate the clusters,
    build the SortingAnalyzer, compute metrics + quality-check labels, export to
    Phy, recluster + cut + label the Phy export (phy_autocurate.py; set
    PHY_AUTOCURATE=0 to skip it) and (optionally) clean up intermediates.

    Set cleanup=False to keep the intermediate folders (e.g. when re-running
    only the post-sorting steps). Set auto_curate=False to skip the automatic
    dedup/redundant-removal step.
    """
    output_dir = Path(output_dir)

    # 6b. AUTOMATIC CLUSTER REFINEMENT — remove duplicated spikes / redundant
    #     units, so all downstream metrics + labels use the curated units.
    if auto_curate:
        sorting = run_auto_curation(sorting, recording, n_jobs=n_jobs)

    # 7. SORTING ANALYZER
    print("Initializing SortingAnalyzer (New API)...")
    analyzer_folder = output_dir / "sorting_analyzer"
    if analyzer_folder.exists():
        shutil.rmtree(analyzer_folder)

    analyzer = si.create_sorting_analyzer(
        sorting=sorting,
        recording=recording,
        format="binary_folder",
        folder=analyzer_folder,
        overwrite=True,
        sparse=True
    )

    # 8. COMPUTE METRICS
    print("Computing analyzer features...")
    job_kwargs = {'n_jobs': n_jobs, 'chunk_duration': '1s', 'progress_bar': True}

    analyzer.compute("random_spikes", method="uniform", max_spikes_per_unit=500, **job_kwargs)
    analyzer.compute("waveforms", ms_before=1.0, ms_after=2.0, **job_kwargs)
    analyzer.compute("templates", **job_kwargs)
    analyzer.compute("noise_levels", **job_kwargs)
    analyzer.compute("principal_components", n_components=3, mode='by_channel_local',
                     **{**job_kwargs, "n_jobs": PCA_FIT_JOBS})

    # Compute ONLY the metrics the quality check uses (resolved to this version's
    # request names) — no extras — so the Phy export shows just those columns.
    qm_names = _quality_check_request_names()
    # PCA-dependent (isolation) metrics vs the rest, so we can still compute the
    # non-PCA ones if the PCA-based isolation metric fails.
    pca_reqs = {'mahalanobis', 'isolation_distance', 'l_ratio', 'd_prime',
                'nn_advanced', 'nn_isolation', 'nn_noise_overlap',
                'nearest_neighbor', 'silhouette'}
    non_pca = [n for n in qm_names if n not in pca_reqs]
    for attempt in (qm_names, non_pca):
        if not attempt:
            continue
        try:
            analyzer.compute("quality_metrics", metric_names=attempt, **job_kwargs)
            break
        except Exception as e:
            print(f"[QC] quality_metrics {attempt} failed ({e}); trying without PCA metrics.")

    # Waveform (template) metrics — single-channel (tetrode-appropriate).
    try:
        analyzer.compute("template_metrics", include_multi_channel_metrics=False, **job_kwargs)
    except Exception as e:
        print(f"[QC] template_metrics failed ({e}).")

    # 8b. AUTOMATED QUALITY CHECK — good/mua/noise labels (best-effort)
    qc_labels = label_units_quality_check(analyzer)

    # 9. PHY EXPORT
    phy_output_folder = output_dir / "phy_export"
    if phy_output_folder.exists():
        shutil.rmtree(phy_output_folder)

    print(f"Exporting results to Phy: {phy_output_folder}")
    si.export_to_phy(
        sorting_analyzer=analyzer,
        output_folder=phy_output_folder,
        compute_pc_features=True,
        compute_amplitudes=True,
        remove_if_exists=True,
        # copy_binary=False: do NOT duplicate the recording into phy_export. The
        # preprocessed data is already ~27 GiB/hour (a multi-hour phase is >100 GiB),
        # so copying it here doubled the on-disk footprint and hit "No space left".
        # Phy's params.py dat_path instead points at the existing processed_binary,
        # which the cleanup step below deliberately keeps so the raw-trace view works.
        copy_binary=False,
        **job_kwargs
    )

    # 9b. Persist quality-check labels INTO the phy export so they survive the
    #     cleanup below. We OVERWRITE Phy's native 'group' (cluster_group.tsv)
    #     with good/mua/noise so units pre-sort into groups when Phy opens.
    if qc_labels is not None:
        try:
            import pandas as pd
            qc_labels.to_csv(phy_output_folder / "quality_check_labels.csv")
            # Phy reads cluster_group.tsv keyed by 0-based cluster_id, in the
            # same unit order export_to_phy used (analyzer.sorting.unit_ids).
            unit_ids = list(analyzer.sorting.unit_ids)
            labels_by_unit = qc_labels["quality_label"].to_dict()
            tsv = pd.DataFrame({
                "cluster_id": range(len(unit_ids)),
                "group": [labels_by_unit.get(u, "unsorted") for u in unit_ids],
            })
            tsv.to_csv(phy_output_folder / "cluster_group.tsv", sep="\t", index=False)
            print(f"[QC] Wrote quality_check_labels.csv and set Phy's group "
                  f"(cluster_group.tsv) to good/mua/noise in {phy_output_folder}.")
        except Exception as e:
            print(f"[QC] Could not write label files ({e}).")

    # 9c. PHY AUTO-CURATION — recluster + cut + label the exported units the way
    #     they are curated by hand (models trained on our Phy curations, see
    #     phy_autocurate.py). Best-effort: a failure leaves the plain export.
    run_phy_autocuration(phy_output_folder, n_jobs=n_jobs)

    # 10. CLEANUP INTERMEDIATE FILES
    if cleanup:
        print("\nCleaning up intermediate files...")
        # processed_binary is KEPT on purpose: with copy_binary=False above, Phy's
        # dat_path references it for the raw-trace view. Deleting it would leave Phy
        # pointing at a missing file. It is the preprocessed data, not a duplicate,
        # so this is the minimum kept to make Phy fully usable.
        keep = {"phy_export", "processed_binary"}
        for item in output_dir.iterdir():
            if item.name not in keep:
                try:
                    if item.is_dir():
                        shutil.rmtree(item)
                    else:
                        item.unlink()
                except Exception as e:
                    print(f"Could not delete {item.name}: {e}")
        print("Cleanup complete! Kept: phy_export and processed_binary "
              "(the latter backs Phy's raw-trace view).")

    print(f"Done processing {file_stem}!")
    print(f"To open Phy, run:\nphy template-gui {phy_output_folder}/params.py\n")


def run_phy_autocuration(phy_folder, n_jobs=4):
    """Run phy_autocurate.py on a fresh Phy export, unless PHY_AUTOCURATE is
    0/false/no/off in hm_tracker_paths.txt (the runner exports it). Never raises
    into the sorting pipeline: on any failure the export stays as it is."""
    import os
    if os.environ.get("PHY_AUTOCURATE", "1").strip().lower() in ("0", "false", "no", "off"):
        print("[autocurate] PHY_AUTOCURATE is off; the Phy export keeps the threshold labels.")
        return None
    try:
        import phy_autocurate
        # AUTO_CURATE_JOBS (a number) wins over the n_jobs of the post-sorting
        n_jobs = phy_autocurate.curate_jobs(n_jobs)
        return phy_autocurate.autocurate_phy_folder(
            phy_folder, n_jobs=n_jobs, params=phy_autocurate.env_params(), reason="step 7")
    except Exception as e:
        import traceback
        print(f"[autocurate] Phy auto-curation failed ({e}); the export keeps the "
              f"threshold labels. Re-running step 7 curates it (without sorting it again).")
        traceback.print_exc()
        return None


def recurate_sorted_exports(output_folder, skip=()):
    """Step 7 on the recordings it does not sort again (they have a phy_export):
    curate each export under output_folder again from the sorter's units. Its
    curation is replaced, with no backup (phy_autocurate.curate_sorted_exports;
    AUTO_CURATE_REDO=0 leaves curated exports alone). `skip`: the exports step 7
    has just made and curated. Never raises into the sorting pipeline."""
    try:
        import phy_autocurate
        return phy_autocurate.curate_sorted_exports(output_folder, skip=skip)
    except Exception as e:
        import traceback
        print(f"[autocurate] Could not curate the sorted Phy exports again ({e}).")
        traceback.print_exc()
        return None


# ──────────────────────────────────────────────────────────────────────────────
# RECOMPUTE METRICS ON A MANUALLY-CURATED PHY FOLDER  (first part of runner step 'u';
# it was step 'r' before r was merged into u)
# ──────────────────────────────────────────────────────────────────────────────
# After you curate in Phy (merge / split / label good-mua-noise), the merges and
# splits only live in the phy_export folder. This recomputes ALL quality metrics
# and waveform (template) metrics on that CURATED sorting and writes them back
# into the phy folder — WITHOUT re-exporting (so your manual curation is kept).
#
# Before computing, duplicated spikes are dropped from each unit (the same rule
# the sorting pipeline uses), and pairs of units that are the same neuron twice
# are REPORTED (redundant_units.csv + a 'redundant_with' column in Phy) — never
# removed, because which one to keep is your curation decision.

def attach_probe(recording, probe):
    """Attach `probe` and return the recording that carries it.

    SpikeInterface changed this call between versions:
      - up to 0.104, recording.set_probe(probe) returns a NEW recording;
      - from 0.105 on, it changes `recording` IN PLACE and returns None.
    Writing `rec = rec.set_probe(probe)` therefore turned `rec` into None on
    0.105 and crashed the next line. This helper works on both versions.
    """
    returned = recording.set_probe(probe)
    if returned is None:
        return recording      # 0.105+: the probe was attached in place
    return returned           # <= 0.104: a new recording was returned


def _read_phy_params(phy_folder):
    """Parse phy's params.py (simple `key = value` assignments) into a dict."""
    ns = {}
    exec((Path(phy_folder) / "params.py").read_text(), {}, ns)
    return {k: v for k, v in ns.items() if not k.startswith("__")}


def find_duplicated_phy_spikes(spike_samples, spike_clusters, sample_rate,
                               censored_period_ms=DUPLICATE_CENSORED_PERIOD_MS):
    """Mask over phy's spike arrays: True for every duplicated spike.

    Same rule as spikeinterface's remove_duplicated_spikes(method="keep_first"):
    inside one unit, a spike that comes at most `censored_period_ms` after the
    previous spike of that unit is a duplicate; the earlier spike is kept.

    Plain numpy (no spikeinterface), so step u can apply exactly the same rule
    to the spike times it writes into the NWB."""
    censored_samples = int(round(censored_period_ms * 1e-3 * sample_rate))

    # Order the spikes by unit, and by time inside each unit. Neighbours in this
    # order are then consecutive spikes of the same unit (or a unit boundary).
    order = np.lexsort((spike_samples, spike_clusters))
    samples_in_order = spike_samples[order]
    clusters_in_order = spike_clusters[order]

    same_unit = clusters_in_order[1:] == clusters_in_order[:-1]
    too_close = np.diff(samples_in_order) <= censored_samples

    is_duplicate = np.zeros(len(spike_samples), dtype=bool)
    # order[1:] = the LATER spike of each neighbour pair -> that one is dropped.
    is_duplicate[order[1:][same_unit & too_close]] = True
    return is_duplicate


def _load_curated_sorting_from_phy(phy_folder):
    """Build the curated Sorting DIRECTLY from phy's spike_times + spike_clusters,
    so EVERY phy cluster id (including manually-split ones) becomes a unit with
    the exact ids Phy shows. Duplicated spikes (find_duplicated_phy_spikes) are
    dropped, so spike counts can be a little lower than in Phy.

    si.read_phy can return a stale/remapped assignment that drops split clusters
    (observed: split ids 266+ missing, spike counts mismatched), so we read the
    raw arrays instead."""
    phy = Path(phy_folder)
    p = _read_phy_params(phy)
    fs = float(p["sample_rate"])
    # phy 'spike_times.npy' stores spike SAMPLE indices (not seconds).
    spike_samples = np.load(phy / "spike_times.npy").astype("int64").flatten()
    spike_clusters = np.load(phy / "spike_clusters.npy").astype("int64").flatten()

    # Drop duplicated spikes. The first spike of a unit is never a duplicate, so
    # every unit keeps at least one spike and the unit list is unchanged.
    is_duplicate = find_duplicated_phy_spikes(spike_samples, spike_clusters, fs)
    if is_duplicate.any():
        dup_units, dup_counts = np.unique(spike_clusters[is_duplicate], return_counts=True)
        print(f"[phy] Dropped {int(is_duplicate.sum())} duplicated spike(s) "
              f"(same unit, <= {DUPLICATE_CENSORED_PERIOD_MS} ms apart) in "
              f"{len(dup_units)} unit(s): "
              + ", ".join(f"{u}={n}" for u, n in zip(dup_units, dup_counts)))
    spike_samples = spike_samples[~is_duplicate]
    spike_clusters = spike_clusters[~is_duplicate]

    # Factory name changed across spikeinterface versions:
    #   0.104: NumpySorting.from_samples_and_labels(samples, labels, fs)
    #   older: NumpySorting.from_times_labels(frames, labels, fs)  (also samples)
    for meth in ("from_samples_and_labels", "from_times_labels"):
        factory = getattr(si.NumpySorting, meth, None)
        if factory is not None:
            return factory(spike_samples, spike_clusters, sampling_frequency=fs)
    raise RuntimeError("NumpySorting has no from_samples_and_labels/from_times_labels factory.")


def _resolve_phy_dat(phy, dat_path):
    """The recording file params.py's dat_path names, found even after the op
    folder was moved or copied to another machine. dat_path is absolute (the
    sorting PC's processed_binary, possibly a Windows path) or a bare
    'recording.dat'; when it no longer exists, look for the same file name in
    the phy folder and in the sibling processed_binary/."""
    if isinstance(dat_path, (list, tuple)):
        dat_path = dat_path[0]
    raw = str(dat_path)
    name = PureWindowsPath(raw).name if "\\" in raw else Path(raw).name
    direct = Path(raw)
    cands = [direct] if direct.is_absolute() else []
    cands += [phy / name, phy.parent / "processed_binary" / name]
    for c in cands:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"phy recording '{name}' not found (params.py dat_path = {raw!r}; also looked "
        f"in {phy} and {phy.parent / 'processed_binary'})")


def _load_recording_from_phy(phy_folder):
    """Rebuild the (preprocessed) recording from phy's recording.dat + params.py,
    attaching the probe geometry from channel_positions.npy."""
    phy = Path(phy_folder)
    p = _read_phy_params(phy)

    dat = _resolve_phy_dat(phy, p["dat_path"])

    rec = si.read_binary(
        file_paths=[str(dat)],
        sampling_frequency=float(p["sample_rate"]),
        dtype=p["dtype"],
        num_channels=int(p["n_channels_dat"]),
        file_offset=int(p.get("offset", 0)),
        # Nominal uV scaling so the analyzer runs in return_in_uV=True mode
        # (template_metrics requires it). All our labeling metrics (snr ratio,
        # Mahalanobis, ISI rate, counts) and waveform SHAPE metrics are
        # scale-invariant, so a unit gain is fine.
        gain_to_uV=1.0,
        offset_to_uV=0.0,
    )

    pos_file = phy / "channel_positions.npy"
    if pos_file.exists():
        import probeinterface as pi
        positions = np.load(pos_file)
        probe = pi.Probe(ndim=positions.shape[1])
        probe.set_contacts(positions=positions, shapes="circle", shape_params={"radius": 5})
        probe.set_device_channel_indices(np.arange(positions.shape[0]))
        rec = attach_probe(rec, probe)
    return rec


def _quality_metric_names():
    """Return (misc_names, pca_names) valid for the installed spikeinterface
    version, so 'recompute everything' auto-adapts (PCA request names differ:
    isolation_distance/l_ratio on 0.103, mahalanobis on 0.104)."""
    def _call(fn_name):
        fn = getattr(si, fn_name, None)
        if fn is None:
            try:
                import importlib
                fn = getattr(importlib.import_module("spikeinterface.qualitymetrics"),
                             fn_name, None)
            except Exception:
                fn = None
        try:
            return list(fn()) if fn is not None else []
        except Exception:
            return []

    misc = _call("get_quality_metric_list") or \
        ['num_spikes', 'firing_rate', 'presence_ratio', 'snr', 'isi_violation', 'rp_violation']
    pca = _call("get_quality_pca_metric_list")
    return misc, pca


# Map a desired quality-metric OUTPUT column -> the metric you must REQUEST to
# produce it. Request names differ across spikeinterface versions; the OUTPUT
# column names (the keys) are what the thresholds reference. Only entries whose
# request name is valid for the installed version are used.
_COLUMN_TO_REQUEST = {
    "rp_contamination": ("rp_contamination", "rp_violation"),
    "isi_violations_ratio": ("isi_violations_ratio", "isi_violation"),
    # Not an SI metric: add_isi_violations_fraction derives it from
    # isi_violation's isi_violations_count (and num_spikes, a noise gate).
    "isi_violations_fraction": ("isi_violation",),
    "isolation_distance": ("isolation_distance", "mahalanobis"),
    "l_ratio": ("l_ratio", "mahalanobis"),
    "nn_isolation": ("nn_isolation", "nn_advanced"),
    "nn_noise_overlap": ("nn_noise_overlap", "nn_advanced"),
}


def _request_names_for_columns(columns):
    """Version-adaptive metric REQUEST names needed to produce `columns`."""
    misc, pca = _quality_metric_names()
    valid = set(misc) | set(pca)
    out = []
    for col in columns:
        for candidate in _COLUMN_TO_REQUEST.get(col, (col,)):
            if candidate in valid and candidate not in out:
                out.append(candidate)
                break
    return out


def _quality_check_request_names():
    """The metric REQUEST names needed for every column in QUALITY_CHECK_THRESHOLDS
    and ISI_GATE."""
    cols = []
    for rules in QUALITY_CHECK_THRESHOLDS.values():
        cols += list(rules.keys())
    cols += list(ISI_GATE)
    return _request_names_for_columns(cols)


def _write_df_as_phy_tsv(df, phy_folder):
    """Write each metric column as a phy cluster_<metric>.tsv (cluster_id keyed by
    the curated unit ids), so the recomputed metrics show up as columns in Phy."""
    phy = Path(phy_folder)
    for col in df.columns:
        out = df[[col]].copy()
        out.index.name = "cluster_id"
        out.reset_index().to_csv(phy / f"cluster_{col}.tsv", sep="\t", index=False)


def _flag_redundant_units(analyzer, phy_folder):
    """Find pairs of curated units that are the same neuron twice and REPORT
    them; nothing is removed. Same detector as the sorting pipeline
    (run_auto_curation): after aligning the template peaks, more than 80% of
    one unit's spikes coincide (within 0.4 ms) with the other unit's spikes.

    Writes, rewritten on every run (so a pair you fixed in Phy disappears):
      redundant_units.csv         one row per pair, plus the unit the sorting
                                  pipeline's 'minimum_shift' rule would drop
      cluster_redundant_with.tsv  a 'redundant_with' column in Phy
    Returns the names of the files written. Needs the 'templates' extension."""
    from spikeinterface.curation import remove_redundant_units
    import pandas as pd

    phy = Path(phy_folder)
    kept_sorting, pairs = remove_redundant_units(
        analyzer, remove_strategy="minimum_shift", extra_outputs=True)
    would_drop = set(analyzer.unit_ids) - set(kept_sorting.unit_ids)
    counts = dict(analyzer.sorting.count_num_spikes_per_unit())

    rows = []
    partners = {}   # unit id -> ids of the units it is redundant with
    for unit_a, unit_b in pairs:
        unit_a, unit_b = int(unit_a), int(unit_b)
        rows.append({
            "unit_a": unit_a,
            "unit_b": unit_b,
            "n_spikes_a": int(counts.get(unit_a, 0)),
            "n_spikes_b": int(counts.get(unit_b, 0)),
            "suggested_drop": ";".join(str(u) for u in (unit_a, unit_b) if u in would_drop),
        })
        partners.setdefault(unit_a, []).append(unit_b)
        partners.setdefault(unit_b, []).append(unit_a)

    columns = ["unit_a", "unit_b", "n_spikes_a", "n_spikes_b", "suggested_drop"]
    pd.DataFrame(rows, columns=columns).to_csv(phy / "redundant_units.csv", index=False)

    # Phy column: e.g. unit 12 -> "40" or "40;57". Units without a partner are
    # left out, so their cell stays empty in Phy.
    phy_column = pd.DataFrame(
        [{"cluster_id": u, "redundant_with": ";".join(str(p) for p in sorted(ps))}
         for u, ps in sorted(partners.items())],
        columns=["cluster_id", "redundant_with"])
    phy_column.to_csv(phy / "cluster_redundant_with.tsv", sep="\t", index=False)

    if pairs:
        print(f"[recompute] {len(pairs)} redundant unit pair(s) (same neuron twice) — "
              "merge or delete in Phy: "
              + ", ".join(f"{r['unit_a']}&{r['unit_b']}" for r in rows))
    else:
        print("[recompute] No redundant unit pairs.")
    return ["redundant_units.csv", "cluster_redundant_with.tsv"]


def recompute_curated_metrics(phy_folder, n_jobs=4, refresh_auto_labels=True):
    """Recompute all quality + template (waveform) metrics on the curated phy
    sorting and write them back into the phy folder. Best-effort: a metric that
    fails is skipped (raises only when the sorting or recording cannot be loaded).

    Duplicated spikes are dropped before computing (see
    find_duplicated_phy_spikes); step u drops the same spikes from the NWB.

    Writes: curated_quality_metrics.csv, curated_template_metrics.csv, one
    cluster_<metric>.tsv per metric, and the redundant-unit report as
    redundant_units.csv + cluster_redundant_with.tsv. With refresh_auto_labels
    (the standalone recompute_metrics.py) it also rewrites the automated
    good/mua/noise label as quality_check_labels.csv + cluster_auto_group.tsv;
    step u passes False, so the labels stay as they are.
    Phy's own cluster_group.tsv (your manual labels) is never touched.

    Returns the names of the files written. Step u checks it: a metric CSV
    missing from it was NOT refreshed, so the copy on disk is from an older run.
    """
    phy = Path(phy_folder)
    if not (phy / "params.py").exists():
        print(f"[recompute] Not a phy folder (no params.py): {phy}; skipping.")
        return []

    print(f"[recompute] Loading curated sorting from {phy} ...")
    try:
        sorting = _load_curated_sorting_from_phy(phy)
        print("[recompute] Built sorting directly from spike_times/spike_clusters "
              "(all phy cluster ids, incl. splits).")
    except Exception as e:
        print(f"[recompute] Direct load failed ({e}); falling back to si.read_phy.")
        sorting = si.read_phy(phy, load_all_cluster_properties=True)
        sorting = si.remove_duplicated_spikes(
            sorting, censored_period_ms=DUPLICATE_CENSORED_PERIOD_MS, method="keep_first")
    recording = _load_recording_from_phy(phy)
    print(f"[recompute] {sorting.get_num_units()} curated unit(s), "
          f"{recording.get_num_channels()} channel(s).")
    # DEBUG: exactly which cluster ids read_phy returned + their spike counts,
    # so you can compare against what Phy shows (esp. manually-split units).
    try:
        _counts = dict(sorting.count_num_spikes_per_unit())
        print("[recompute][debug] loaded unit ids -> n_spikes: "
              + ", ".join(f"{u}={_counts.get(u, '?')}" for u in sorting.unit_ids))
    except Exception as e:
        print(f"[recompute][debug] could not list loaded units ({e}).")
    # DEBUG: compare against the raw spike_clusters.npy so we can see any Phy
    # cluster ids that read_phy did NOT load (those are the "not recomputed" ones).
    try:
        sc = np.load(phy / "spike_clusters.npy")
        phy_ids = sorted(int(x) for x in np.unique(sc))
        loaded = set(int(x) for x in sorting.unit_ids)
        not_loaded = [i for i in phy_ids if i not in loaded]
        print(f"[recompute][debug] spike_clusters.npy has {len(phy_ids)} cluster id(s); "
              f"read_phy loaded {len(loaded)}.")
        if not_loaded:
            print(f"[recompute][debug] Phy cluster ids NOT loaded by read_phy "
                  f"({len(not_loaded)}): {not_loaded}")
    except Exception as e:
        print(f"[recompute][debug] spike_clusters.npy check failed ({e}).")

    analyzer = si.create_sorting_analyzer(sorting, recording, format="memory", sparse=True)

    job_kwargs = {"n_jobs": n_jobs, "chunk_duration": "1s", "progress_bar": True}
    analyzer.compute("random_spikes", method="uniform", max_spikes_per_unit=500, **job_kwargs)
    analyzer.compute("waveforms", ms_before=1.0, ms_after=2.0, **job_kwargs)
    analyzer.compute("templates", **job_kwargs)
    analyzer.compute("noise_levels", **job_kwargs)
    # PCA is only needed for the isolation metrics (l_ratio / isolation_distance).
    try:
        analyzer.compute("principal_components", n_components=3,
                         mode="by_channel_local", **{**job_kwargs, "n_jobs": PCA_FIT_JOBS})
    except Exception as e:
        print(f"[recompute] principal_components failed ({e}); isolation metrics skipped.")

    # ONLY the metrics the quality check uses (resolved to this version's request
    # names): snr + num_spikes (noise), isolation_distance (via 'mahalanobis' on
    # 0.104) and isi_violation -> isi_violations_ratio + isi_violations_count
    # (the ISI gate; the fraction is derived from the count when written below).
    qc_names = _quality_check_request_names()
    # PCA-dependent isolation metrics vs the rest, so we can drop them if PCA failed.
    pca_reqs = {'mahalanobis', 'nn_advanced', 'nn_isolation', 'nn_noise_overlap',
                'isolation_distance', 'l_ratio', 'd_prime', 'nearest_neighbor', 'silhouette'}
    non_pca = [n for n in qc_names if n not in pca_reqs]
    for names in (qc_names, non_pca):
        if not names:
            continue
        try:
            analyzer.compute("quality_metrics", metric_names=names, **job_kwargs)
            print(f"[recompute] quality_metrics computed: {names}")
            break
        except Exception as e:
            print(f"[recompute] quality_metrics {names} failed ({e}); trying without PCA.")

    # Waveform (template) metrics — single-channel (tetrode-appropriate).
    try:
        analyzer.compute("template_metrics", include_multi_channel_metrics=False, **job_kwargs)
        print("[recompute] template_metrics computed.")
    except Exception as e:
        print(f"[recompute] template_metrics failed ({e}).")

    # Redundant units (same neuron twice) are only REPORTED — you decide in Phy.
    redundant_files = []
    try:
        redundant_files = _flag_redundant_units(analyzer, phy)
    except Exception as e:
        print(f"[recompute] Redundant-unit check failed ({e}).")

    # --- DEBUG: which curated units got metrics vs not (helps spot split units
    #     that read_phy or the metric computation dropped) ----------------------
    try:
        all_ids = list(analyzer.sorting.unit_ids)
        try:
            counts = dict(analyzer.sorting.count_num_spikes_per_unit())
        except Exception:
            counts = {}
        qm_ext = analyzer.get_extension("quality_metrics")
        qdf = qm_ext.get_data() if qm_ext is not None else None
        qm_ids = list(qdf.index) if qdf is not None else []
        missing = [u for u in all_ids if u not in set(qm_ids)]
        print(f"[recompute][debug] curated units ({len(all_ids)}): {all_ids}")
        print(f"[recompute][debug] units WITH quality_metrics ({len(qm_ids)})")
        if missing:
            print(f"[recompute][debug] MISSING quality_metrics for {len(missing)} unit(s): "
                  + ", ".join(f"{u}(n_spikes={counts.get(u, '?')})" for u in missing))
        else:
            print("[recompute][debug] every curated unit has quality_metrics.")
        if qdf is not None and "isi_violations_ratio" in qdf.columns:
            nan_isi = qdf.index[qdf["isi_violations_ratio"].isna()].tolist()
            if nan_isi:
                print(f"[recompute][debug] NaN isi_violations_ratio for {len(nan_isi)} unit(s): "
                      + ", ".join(f"{u}(n_spikes={counts.get(u, '?')})" for u in nan_isi))
    except Exception as e:
        print(f"[recompute][debug] unit/metric diagnostic failed ({e}).")
    # -------------------------------------------------------------------------

    # Persist results into the phy folder (no re-export -> curation preserved).
    wrote = list(redundant_files)
    for ext_name, csv_name in (("quality_metrics", "curated_quality_metrics.csv"),
                               ("template_metrics", "curated_template_metrics.csv")):
        try:
            ext = analyzer.get_extension(ext_name)
            if ext is None:
                continue
            df = ext.get_data()
            if ext_name == "quality_metrics":
                df = add_isi_violations_fraction(df)
            df.to_csv(phy / csv_name)
            _write_df_as_phy_tsv(df, phy)
            wrote.append(csv_name)
        except Exception as e:
            print(f"[recompute] Could not save {ext_name} ({e}).")

    # Save the curated per-unit waveform templates, keyed by the curated unit ids
    # (Phy's own templates.npy is stale after merges/splits: its rows are keyed by
    # the ORIGINAL cluster ids). Step u overwrites them right after with its own
    # tetrode-sparse templates; they are kept here for anyone running this alone.
    try:
        tpl_ext = analyzer.get_extension("templates")
        if tpl_ext is not None:
            templates = np.asarray(tpl_ext.get_data())  # (n_units, n_samples, n_channels)
            np.save(phy / "curated_templates.npy", templates)
            np.save(phy / "curated_template_unit_ids.npy",
                    np.asarray(analyzer.unit_ids))
            np.save(phy / "curated_template_channel_ids.npy",
                    np.asarray(analyzer.channel_ids))
            wrote.append("curated_templates.npy")
    except Exception as e:
        print(f"[recompute] Could not save curated templates ({e}).")

    # Refresh the AUTOMATED good/mua/noise label on the curated units — only when
    # asked. Step u does not ask: re-running u must not change any label.
    if not refresh_auto_labels:
        print("[recompute] Labels left as they are (quality_check_labels.csv, "
              "cluster_auto_group.tsv, cluster_group.tsv).")
        print(f"[recompute] Done. Wrote to {phy}: {wrote if wrote else 'nothing'}")
        return wrote

    # The automated label goes to its own files and NEVER into cluster_group.tsv:
    # that file is where Phy saves the labels you set by hand, and step u reads
    # it as the human truth. Overwriting it here used to replace your manual
    # labels with the automated ones without telling you.
    try:
        qc = label_units_quality_check(analyzer)
        if qc is not None:
            # 1) Full table, read by step u as `auto_quality_label`.
            qc.to_csv(phy / "quality_check_labels.csv")
            wrote.append("quality_check_labels.csv")

            # 2) The same labels as a Phy column, so you can compare
            #    "auto_group" with your own "group" side by side in Phy.
            auto_labels = qc.rename(columns={"quality_label": "auto_group"})
            auto_labels = auto_labels[["auto_group"]].copy()
            auto_labels.index.name = "cluster_id"
            auto_labels.reset_index().to_csv(phy / "cluster_auto_group.tsv",
                                             sep="\t", index=False)
            wrote.append("cluster_auto_group.tsv")
    except Exception as e:
        print(f"[recompute] Quality-check relabel failed ({e}).")

    print(f"[recompute] Done. Wrote to {phy}: {wrote if wrote else 'nothing'}")
    return wrote
