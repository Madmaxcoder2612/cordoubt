"""Tests for the real-data part. Tests that need the downloaded recordings are skipped
when data/mitdb/ is missing, so CI and fresh clones still pass."""

from __future__ import annotations

from pathlib import Path

import pytest

from cordoubt.evaluate_real import AF_FOLDS, AF_RECORDS, NOTICE, make_folds
from cordoubt.realdata import DATA_DIR, PACED, list_records, load_windows
from cordoubt.synth import FS, SECONDS

ROOT = Path(__file__).resolve().parent.parent
HAVE_DATA = (DATA_DIR / "100.hea").exists()


def test_folds_are_disjoint_and_cover_every_record():
    records = [f"{n}" for n in range(100, 135)] + sorted(AF_RECORDS)
    records = sorted(set(records))
    folds = make_folds(records)
    flat = [r for f in folds for r in f]
    assert sorted(flat) == records  # nothing lost
    assert len(flat) == len(set(flat))  # nothing twice
    # AF records are spread over different folds, so each fold tests some AF
    assert all(any(r in AF_RECORDS for r in f) for f in folds)


def test_af_folds_cover_exactly_the_af_records():
    assert {r for f in AF_FOLDS for r in f} == AF_RECORDS


def test_paced_records_are_never_listed():
    if not HAVE_DATA:
        pytest.skip("MIT-BIH data not downloaded")
    assert not set(list_records()) & PACED


def test_loaded_windows_have_expected_shape_and_labels():
    if not HAVE_DATA:
        pytest.skip("MIT-BIH data not downloaded")
    X, y = load_windows("100")
    assert X.ndim == 2 and X.shape[1] == FS * SECONDS
    assert len(X) == len(y) > 0
    assert set(y.tolist()) <= {0, 1}
    assert y.max() == 0  # record 100 is normal sinus rhythm
    Xa, ya = load_windows("203")
    assert ya.sum() > 50  # record 203 has long stretches of atrial fibrillation


# ---------- clinical numbers ----------


def _toy_outcomes():
    import numpy as np

    # 4 AF windows: flagged, flagged, can't tell, missed; 4 regular: cleared x2, can't tell, false alarm
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    naive = np.array([1, 1, 0, 0, 0, 0, 1, 1])
    answered = np.array([True, True, False, True, True, True, False, True])
    label = np.array([1, 1, -1, 0, 0, 0, -1, 1])
    rec = np.array(["201", "201", "203", "203", "100", "100", "101", "101"])
    return y, naive, answered, label, rec


def test_clinical_rates_three_outcomes_add_up_per_class():
    from cordoubt.evaluate_real import clinical_rates

    y, naive, answered, label, _ = _toy_outcomes()
    r = clinical_rates(y, naive, answered, label)
    assert r["af_flagged"] == 0.5 and r["af_cant_tell"] == 0.25 and r["af_missed"] == 0.25
    assert r["regular_cleared"] == 0.5 and r["regular_cant_tell"] == 0.25 and r["regular_false_alarm"] == 0.25
    assert r["naive_sensitivity"] == 0.5 and r["naive_specificity"] == 0.5
    assert abs(r["sensitivity_among_answered"] - 2 / 3) < 1e-12  # refusals are left out here
    assert abs(r["specificity_among_answered"] - 2 / 3) < 1e-12


def test_clinical_summary_bootstraps_records_with_a_fixed_seed():
    from cordoubt.evaluate_real import clinical_summary

    y, naive, answered, label, rec = _toy_outcomes()
    pooled = {("main", None, "none", 0.0): {"y": [y], "naive": [naive], "answered": [answered], "label": [label], "rec": [rec]}}
    rows = clinical_summary(pooled, n_boot=200)
    assert {r["measure"] for r in rows} >= {"af_flagged", "af_missed", "regular_false_alarm"}
    for r in rows:
        assert 0.0 <= r["ci95_low"] <= r["ci95_high"] <= 1.0
        assert r["n_af_records"] == 2 and r["n_other_records"] == 2  # records, not windows, are counted
    assert clinical_summary(pooled, n_boot=200) == rows  # fixed seed: same numbers every run


# ---------- credit and citation must not get lost ----------


def test_notice_text_names_database_and_licence_links():
    assert "MIT-BIH Arrhythmia Database" in NOTICE
    assert "physionet.org/content/mitdb/1.0.0/" in NOTICE
    assert "ODC Attribution License" in NOTICE
    assert "opendatacommons.org/licenses/by/1-0/" in NOTICE


def test_notice_file_has_all_three_citations_and_the_licence():
    text = (ROOT / "NOTICE").read_text(encoding="utf-8")
    for needle in (
        "https://doi.org/10.13026/C2F305",  # database citation
        "PMID: 11446209",  # original publication
        "https://doi.org/10.1038/s44360-026-00096-z",  # PhysioNet citation
        "Open Data Commons Attribution License v1.0",
        "https://opendatacommons.org/licenses/by/1-0/",
        "NOT included in this repository",
    ):
        assert needle in text, needle


def test_readme_carries_the_notice_next_to_real_data_results():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Contains information from the MIT-BIH Arrhythmia Database" in text
    assert "ODC Attribution License" in text


def test_no_recordings_are_tracked_in_the_repository():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/" in gi
    assert not list(ROOT.glob("*.dat")) and not list(ROOT.glob("*.hea")) and not list(ROOT.glob("*.atr"))
