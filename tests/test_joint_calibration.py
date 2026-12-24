"""The refit of the published J from its original measurements (``recipes/inputs_fit_joint.py``).

The fits read ``data/joint_calibration/`` only. The frozen J and the values recorded by the
original code are references: one test checks that no fit opens them.
"""

from __future__ import annotations

import numpy as np
import pytest

from sciml_mf1 import data
from sciml_mf1 import fit_joint_response as fjr
from sciml_mf1 import joint_response as jr


@pytest.fixture(scope="module")
def measurements():
    return fjr.load()


@pytest.fixture(scope="module")
def opened(measurements):
    """A quick refit, with the list of every JSON file opened while it ran."""
    paths: list[str] = []
    original = data.load_json

    def recording(p):
        paths.append(str(p).replace("\\", "/"))
        return original(p)

    data.load_json = recording
    try:
        result = fjr.refit(measurements, quick=True)
    finally:
        data.load_json = original
    return result, paths


@pytest.fixture(scope="module")
def frozen():
    return data.load_json(data.path(jr.CHECKPOINT))


def test_counts_of_the_original_calibration(measurements):
    cells, counts = measurements["cells"], measurements["record"]["settings"]["counts"]
    simulated = cells["status"] == "simulated"
    assert cells["id"].size == 1392 == counts["cells"]["designed_conditions"]
    assert int(simulated.sum()) == 1348
    assert measurements["realisations"]["spikes"].size == 27456
    assert int(cells["n"].sum()) == 27456
    assert np.all(cells["n"][~simulated] == 0)
    assert measurements["runs"]["run"].size == 40
    assert sorted(set(measurements["runs"]["graph"].tolist())) == [58, 59]
    assert measurements["renewal"]["ii_excess"].shape == (320, 196)


def test_condition_rates_follow_from_the_cell_spike_counts(measurements):
    cells = measurements["cells"]
    rates = fjr.cell_rates(cells, measurements["realisations"])
    done = cells["status"] == "simulated"
    assert np.array_equal(rates["n"], cells["n"])
    assert np.allclose(rates["rate"][done], cells["rate_hz"][done], rtol=0, atol=1e-12)
    assert np.allclose(rates["se"][done], cells["se_hz"][done], rtol=0, atol=1e-12)
    assert np.all(np.isnan(rates["rate"][~done]))


def test_no_fit_opens_a_published_value(opened):
    _, paths = opened
    assert not [p for p in paths if "checkpoints" in p or "lab_reference" in p], paths


def test_refit_returns_the_published_model(opened, frozen):
    result, _ = opened
    rows = fjr.compare(result, frozen)
    assert rows and not [r["quantity"] for r in rows if r["within"] is False]
    tf = result["record"]["candidate"]["tf"]
    assert (tf["RS"]["training"]["rows"], tf["FS"]["training"]["rows"]) == (179, 118)
    assert result["record"]["candidate"]["tf"]["RS"]["alpha"] == 1.0
    assert result["record"]["candidate"]["tf"]["FS"]["alpha"] == 1.0
    for ct in ("RS", "FS"):
        own = np.array(tf[ct]["coefficients_V"])
        ref = np.array(frozen["candidate"]["tf"][ct]["coefficients_V"])
        assert np.max(np.abs(own - ref)) * 1e3 < fjr.TOLERANCES["threshold_mV"]


def test_rates_of_the_refit_with_the_published_renewal_law(opened, frozen, measurements):
    result, _ = opened
    rates = fjr.rate_differences(
        result["record"], frozen, measurements["runs"], renewal_law="published"
    )
    assert rates["defined_in_both"] == rates["states"] == 40
    assert rates["flags_identical"]
    assert max(rates["max_abs_difference_hz"].values()) < fjr.TOLERANCES["rate_hz"]


def test_pinned_renewal_fit_and_recorded_cost(measurements, frozen):
    """The unique fit (dead time pinned) and the objective at the published law."""
    lab = data.load_json(data.path(f"{fjr.DATA_DIR}/lab_reference.json"))["renewal"]
    renewal, settings = measurements["renewal"], measurements["record"]["settings"]
    law = frozen["candidate"]["predictor"]
    cost = fjr.renewal_cost(renewal, law["h"], law["k"], law["dead_time_s"])
    assert abs(cost / lab["fit_refined"]["cost"] - 1.0) < 1e-9
    # every fourth curve keeps the test short; the full fit is the recipe's
    pinned = fjr.fit_renewal_law(renewal, settings, stride=4)["pinned"]
    at_published = fjr.renewal_cost(
        renewal, lab["fit_base"]["h"], lab["fit_base"]["k"], lab["fit_base"]["dead"], stride=4
    )
    assert pinned["cost"] <= at_published * (1.0 + 1e-9)
    assert abs(pinned["h"] / lab["fit_base"]["h"] - 1.0) < 0.05
