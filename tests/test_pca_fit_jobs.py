"""The PCA of step 7 / step u is fitted in the main process: same numbers, no process pool per unit."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

SORTER = Path(__file__).resolve().parent.parent / "src" / "sorter"
sys.path.insert(0, str(SORTER))


def test_every_pca_call_uses_pca_fit_jobs():
    code = (SORTER / "sorter_common.py").read_text(encoding="utf-8")
    calls = re.findall(r'compute\("principal_components".*?\)\n', code, flags=re.S)
    assert len(calls) == 2
    assert all('"n_jobs": PCA_FIT_JOBS' in c for c in calls)
    assert re.search(r"^PCA_FIT_JOBS = 1$", code, flags=re.M)


def test_same_numbers_with_one_and_two_processes():
    si = pytest.importorskip("spikeinterface.full")
    recording, sorting = si.generate_ground_truth_recording(
        durations=[20.0], num_channels=4, num_units=2, seed=1)
    analyzer = si.create_sorting_analyzer(sorting, recording, format="memory", sparse=True)
    analyzer.compute("random_spikes", seed=0)
    analyzer.compute(["waveforms", "templates"])
    projections = []
    for n_jobs in (2, 1):
        analyzer.compute("principal_components", n_components=3, mode="by_channel_local", n_jobs=n_jobs)
        projections.append(analyzer.get_extension("principal_components").data["pca_projection"].copy())
    assert np.array_equal(projections[0], projections[1])
