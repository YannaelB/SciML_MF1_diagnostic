"""Scores rebuilt from the trial-level extended data (``recipes/archive_recompute_scores.py``).

The reconstruction needs the extracted archive ``network_observations_and_forecasts``, which
this repository does not bundle. Set the environment variable ``SCIML_MF1_EXTENDED_DATA`` to
its folder to run it; without it only the small helpers are tested.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "recipes"))

import archive_recompute_scores as ars  # noqa: E402

EXTENDED = os.environ.get("SCIML_MF1_EXTENDED_DATA")
needs_archive = pytest.mark.skipif(
    not EXTENDED, reason="set SCIML_MF1_EXTENDED_DATA to the extracted extended-data archive"
)


def test_recorded_flag_decides_validity_not_finiteness():
    pred = np.ones((3, 800, 3))
    valid = np.array([True, False, True])
    # a finite forecast flagged invalid is counted and is not scored
    assert ars.checked(pred, valid, "model") == 1
    assert np.isnan(ars.masked(np.array([0.1, 0.2, 0.3]), valid)[1])
    # a forecast flagged valid must be finite
    pred[2, 10, 0] = np.nan
    with pytest.raises(AssertionError):
        ars.checked(pred, valid, "model")


def test_ledger_refuses_values_missing_at_different_places():
    ledger = ars.Ledger().section("unit")
    ledger.add("loss", [1.0, np.nan, 3.0], [1.0, np.nan, 3.0 + 1e-13])
    row = ledger.rows["unit: loss"]
    assert row["values"] == 2 and not row["identical"] and row["max_abs"] < 1e-12
    with pytest.raises(AssertionError):
        ledger.add("loss", [1.0, 2.0, 3.0], [1.0, np.nan, 3.0])
    with pytest.raises(AssertionError):
        ledger.same("flags", [True, False], [True, True])


def test_array_names_have_no_reserved_character():
    assert (
        ars.array_name("bank-x1mlp-h16-1s-s142103:h4s+1") == "bank-x1mlp-h16-1s-s142103__h4splus1"
    )


@needs_archive
def test_every_loss_is_rebuilt_from_trials_and_forecasts():
    report = ars.recompute(Path(EXTENDED))
    assert report["valid_forecast_counts"]["found"] == {
        "sealed": 1468,
        "transfer": 7431,
        "joint": 653,
    }
    assert report["largest_absolute_difference"] < ars.TOLERANCE
    rows = report["differences"]
    for family in (
        "sealed comparison: loss",
        "sealed comparison: validity flags",
        "transfer study: loss",
        "transfer study, J: loss",
    ):
        assert rows[family]["values"] > 0 and rows[family]["max_abs"] == 0.0, family
    assert rows["sealed comparison: loss"]["values"] == 1468
    assert rows["transfer study: loss"]["values"] == 7431
    assert rows["transfer study, J: loss"]["values"] == 653
    # the training cohort: 288 references and both starts from the 4,608 runs
    cohort = report["training_cohort"]
    assert (cohort["runs"], cohort["futures"], cohort["trials_per_future"]) == (4608, 288, 16)
    assert set(cohort["largest_absolute_difference"]) == {"trial_mean", "start_20ms", "start_1s"}
    assert max(cohort["largest_absolute_difference"].values()) < ars.TOLERANCE
    for family, values in (
        ("reference rebuilt from the 4,608 trials", 288 * 800 * 3),
        ("start (last 20 ms) rebuilt from the 4,608 trials", 288 * 3),
        ("start (last 1 s) rebuilt from the 4,608 trials", 288 * 3),
        ("identity of the trials: trial seeds", 4608),
    ):
        row = rows[f"training cohort: {family}"]
        assert row["values"] == values and row["max_abs"] < ars.TOLERANCE, family
    assert not any("training cohort" in item["what"] for item in report["not_reconstructed"])
