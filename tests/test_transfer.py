"""Physiological transfer (notebook 05): bundled data, explicit unavailable scores, forwards."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "recipes"))

import transfer_common as tc  # noqa: E402
from sciml_mf1 import circuit, data, joint_response, observation  # noqa: E402


@pytest.fixture(scope="module")
def bundle():
    return tc.load_table()


def test_design_and_identities(bundle):
    side, table = bundle
    names = tc.conditions(side)
    assert names == list(circuit.TRANSFER_CONDITIONS)
    assert len(side["cases"]) == 48 and table["loss/theta1"].shape == (14, 48)
    assert sorted({c["graph"] for c in side["cases"]}) == list(range(225, 237))
    for c in side["conditions"]:  # the circuit of each setting has the recorded values
        circ = circuit.condition(c["name"])
        assert math.isclose(circ.b_e / circuit.PA, c["b_E_pA"])
        assert math.isclose(circ.RS.tau_e * 1e3, c["tau_e_ms"])
        assert math.isclose(circ.FS.tau_i * 1e3, c["tau_i_ms"])
        assert math.isclose(circ.RS.Q_e, 1.5e-9) and math.isclose(circ.RS.Q_i, 5e-9)


def test_unavailable_scores_are_explicit(bundle):
    side, table = bundle
    for key in tc.ARMS:
        ok = table[f"valid/{key}"]
        for q in ("loss", "rmse", "late"):  # a value exists exactly where the forecast is valid
            arr = table[f"{q}/{key}"]
            finite = np.isfinite(arr) if arr.ndim == 2 else np.isfinite(arr).all(axis=2)
            assert np.array_equal(finite, ok), (key, q)
        if key.endswith("continued"):
            continue
        for ci, cond in enumerate(tc.conditions(side)):  # every missing score has a reason
            missing = {str(i) for i in np.flatnonzero(~ok[ci])}
            assert missing == set(side["unavailable"][cond][key]), (cond, key)
    text = (ROOT / "data/figure_cases/transfer_cases.json").read_text(encoding="utf-8")
    assert "Infinity" not in text and "NaN" not in text


def test_cg_coverage(bundle):
    _side, table = bundle
    assert int(table["valid/C_strict"].sum()) == 166
    assert int(table["valid/G_strict"].sum()) == 149
    assert table["valid/C_continued"].all() and table["valid/G_continued"].all()
    for arm in ("C", "G"):  # continued equals strict where the strict policy completed
        s = table[f"valid/{arm}_strict"]
        assert np.array_equal(table[f"loss/{arm}_strict"][s], table[f"loss/{arm}_continued"][s])


def test_summaries_match_stored(bundle):
    side, table = bundle
    names = tc.conditions(side)
    graph = np.array([c["graph"] for c in side["cases"]])
    for cond in ("nominal", "tauE6p0", "tauI6p0"):
        ci = names.index(cond)
        ref = side["reference"]["conditions"][cond]
        assert math.isclose(
            np.nanmean(table["loss/theta1"][ci]),
            ref["arms"]["theta1"]["loss_valid_mean"],
            rel_tol=0,
            abs_tol=1e-14,
        )
        both = table["valid/theta1"][ci] & table["valid/cell"][ci]
        d = tc.contrast_on_common(table["loss/theta1"][ci], table["loss/cell"][ci], both, graph)
        s = ref["contrasts"]["theta1 minus cell"]
        for q in ("mean", "low", "high"):
            assert abs(d[q] - s[q]) < 1e-13
    nominal = names.index("nominal")
    assert round(float(np.nanmean(table["loss/theta1"][nominal])), 4) == 0.0058
    assert round(float(np.nanmean(table["loss/cell"][nominal])), 4) == 0.0163
    assert round(float(np.nanmean(table["loss/offset"][nominal])), 4) == 0.0036


def test_change_sign_at_long_excitatory_decay(bundle):
    side, table = bundle
    names = tc.conditions(side)
    steady = np.array([c["kind"] == "steady" for c in side["cases"]])
    ci, c0 = names.index("tauE6p0"), names.index("nominal")
    d_snn = (table["snn_late"][ci] - table["snn_late"][c0])[steady]
    d_th = (table["late/theta1"][ci] - table["late/theta1"][c0])[steady]
    assert np.round(d_snn.mean(axis=0)[[0, 2]], 2).tolist() == [0.92, 4.56]
    assert np.round(d_th.mean(axis=0)[[0, 2]], 2).tolist() == [-0.32, -1.62]
    assert int((np.sign(d_snn[:, 0]) != np.sign(d_th[:, 0])).sum()) == 12
    assert int((np.sign(d_snn[:, 2]) != np.sign(d_th[:, 2])).sum()) == 12


def test_refit_records(bundle):
    side, _table = bundle
    expected = {"bE0": (0.0618, 0.0118, "zero"), "tauE6p0": (0.2076, 0.0080, "theta1")}
    for cond, (frozen, refit, start) in expected.items():
        rec = side["refits"][cond]["record"]
        assert round(rec["loss_mean"]["frozen"], 4) == frozen
        assert round(rec["loss_mean"]["refit"], 4) == refit
        fits = side["refits"][cond]["fits"]
        selected = min(fits, key=lambda s: fits[s]["objective_final"])
        assert selected == start == rec["selected_fit"]["start"]
        assert side["refits"][cond]["training_graphs"] == [237, 238, 239, 240]
        stored = json.loads(
            (ROOT / f"results/checkpoints/transfer/refit_{cond}_selected.json").read_text("utf-8")
        )
        assert stored["theta_V"] == rec["theta_V"]


def test_strict_forward_runs_away_at_fast_inhibition(bundle):
    """At tau_i = 4 ms the strict erfc forecasts stop at once, as in the retained run."""
    side, table = bundle
    ci = tc.conditions(side).index("tauI4p0")
    drv = tc.case_drives(side)[:3]
    circ = circuit.condition("tauI4p0")
    _cell, theta1 = tc.frozen_quadratic()
    rows = [("theta1", theta1, table["x0"][ci][i], drv[i], circ.b_e) for i in range(3)]
    _bins, vb = tc.strict_quadratic(circ, rows)["theta1"]
    assert np.array_equal(vb, table["valid_bins/theta1"][ci][:3])
    assert (vb < observation.N_BINS).all()


def test_joint_table_has_one_outcome_per_case_and_names_this_code(bundle):
    """J's 672 forecasts: complete or an explicit stop, made by the code of this checkout."""
    side, _table = bundle
    joint = data.load_npz(data.path("data/figure_cases/transfer_joint.npz"))
    rec = data.load_json(data.path("data/figure_cases/transfer_joint.json"))
    assert rec["conditions"] == tc.conditions(side) and len(rec["cases"]) == 48
    assert rec["cases"] == [f"{c['graph']}/{c['history']}" for c in side["cases"]]
    assert len({(cond, case) for cond in rec["conditions"] for case in rec["cases"]}) == 672
    valid = joint["valid"]
    assert valid.shape == (14, 48) and int(valid.sum()) == 653
    assert np.array_equal(valid, joint["valid_bins"] == 800)
    assert np.array_equal(np.isfinite(joint["loss"]), valid)  # stopped forecasts are not filled
    assert np.array_equal(np.isfinite(joint["late"]).all(axis=2), valid)
    stopped = {
        (cond, int(i)) for cond, cases in rec["unavailable"].items() for i in cases
    }  # every forecast that is not complete has a stop record, and no complete one has
    where = {(rec["conditions"][ci], int(i)) for ci, i in zip(*np.nonzero(~valid), strict=True)}
    assert stopped == where and len(stopped) == 19
    for cond, cases in rec["unavailable"].items():
        for i, stop in cases.items():
            ci = rec["conditions"].index(cond)
            assert stop["class"] == joint_response.STOP_DOMAIN and stop["left"]
            assert stop["valid_bins"] == int(joint["valid_bins"][ci, int(i)]) < 800
    # the table was computed with the frozen record and the two modules of this checkout
    src = Path(joint_response.__file__).resolve().parent
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    assert digest(data.path(joint_response.CHECKPOINT)) == rec["identity"]["frozen_record_sha256"]
    for name, recorded in rec["identity"]["code_sha256"].items():
        assert digest(src / name) == recorded, name
