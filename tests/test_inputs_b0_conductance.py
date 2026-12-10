"""Checks of notebook 03, sections 6 and 7: the bundled b0, conductance and drive-distance
extracts reproduce their headline numbers."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest

from sciml_mf1 import circuit, data
from sciml_mf1 import transfer_functions as tf

CIRC = circuit.b10()


def load(name):
    """
    Reads a bundled JSON record from `data/recurrent_inputs/`.
    """
    return data.load_json(data.path(f"data/recurrent_inputs/{name}"))


@pytest.fixture(scope="module")
def b0():
    """
    Shares the consistency matrix, controlled cell rows,
    measured parent states and late forecast biases.
    """
    return {
        "record": load("b0_consistency_record.json"),
        "cells": load("b0_common_cells.json")["rows"],
        "parents": load("b0_open_loop_parents.json"),
        "late": load("b0_forecast_late_bias.json")["cohorts"],
    }


@pytest.mark.parametrize(
    "key, record", [("th_nn", "th_nn_b10.json"), ("tvbsim_default", "tvbsim_pair_b10.json")]
)
def test_rate_only_providers_reproduce_the_b0_consistency_columns(b0, key, record):
    """
    Evaluates `th_nn` and TVBSim on the b0 cell conditions and measured parent states,
    reproducing the cell and open-loop columns.
    """
    response = tf.load_response(data.path(f"results/checkpoints/cells/{record}"), CIRC)
    states = b0["parents"]["states"]
    keys = sorted(states)
    x = np.array([[states[k][q] for q in ("nu_E", "nu_I", "W_pa")] for k in keys])
    f_e, f_i, _ = response.population_rates(x[:, 0] + 2.5, x[:, 1], x[:, 2])
    for ct, j, live in (("RS", 0, f_e - x[:, 0]), ("FS", 1, f_i - x[:, 1])):
        cols = b0["record"]["matrix"][key][ct]
        for law, col in (("independent", "independent_cells"), ("new", "network_cells")):
            rows = [r for r in b0["cells"] if r["cell_type"] == ct and r["law"] == law]
            assert len(rows) == 8
            f = [np.array([r[k] for r in rows]) for k in ("f_e", "f_i", "w_pa")]
            err = response.population_rates(*f)[j] - np.array([r["rate"] for r in rows])
            assert err.mean() == pytest.approx(cols[col]["bias_hz"], abs=1e-9)
            assert np.sqrt(np.mean(err**2)) == pytest.approx(cols[col]["rmse_hz"], abs=1e-9)
        assert live.mean() == pytest.approx(cols["open_loop"]["b0_parents"]["bias_hz"], abs=1e-9)
    if key == "th_nn":  # the numbers quoted in the assignment and the supplement
        m = b0["record"]["matrix"]["th_nn"]
        assert round(m["RS"]["network_cells"]["bias_hz"], 2) == 1.98
        assert round(m["FS"]["network_cells"]["bias_hz"], 2) == 3.45
        assert round(m["RS"]["open_loop"]["b0_parents"]["bias_hz"], 2) == -0.48
        assert round(m["FS"]["open_loop"]["b0_parents"]["bias_hz"], 2) == -0.10


def test_open_loop_and_forecast_columns_from_per_state_and_per_cohort_values(b0):
    rec, keys = b0["record"], sorted(b0["parents"]["states"])
    for key, prov in rec["providers"].items():
        rows = b0["parents"]["configs"][prov["factorial"]]["parents"]
        for ct, p in (("RS", "E"), ("FS", "I")):
            v = np.mean([rows[k]["residual_hz"][p] for k in keys])
            assert v == pytest.approx(
                rec["matrix"][key][ct]["open_loop"]["b0_parents"]["bias_hz"], abs=1e-12
            )
            label = prov["forecast_label"]
            if label is None:
                continue
            v = [
                c["late"][label]["bias_mean"][0 if ct == "RS" else 1]
                for c in b0["late"].values()
                if c["in_consistency_forecast_column"]
                and c["cohort"].startswith("b0/")
                and c["late"].get(label)
            ]
            assert np.mean(v) == pytest.approx(
                rec["matrix"][key][ct]["forecast"]["b0"]["bias_hz"], abs=1e-12
            )


def test_fixed_coefficient_ablation_contrasts(b0):
    keys = sorted(b0["parents"]["states"])

    def res(cfg):
        rows = b0["parents"]["configs"][cfg]["parents"]
        return np.array([[rows[k]["residual_hz"][p] for p in ("E", "I")] for k in keys])

    full = res("joint-G2-averaged-new-none")
    averaging = full - res("joint-G2-point-new-none")
    pairing = full - res("joint-G2-averaged-new-pairing_off")
    regularity = full - res("joint-G2-averaged-old-none")
    both = full - res("joint-G2-averaged-new-independent")
    assert round(float(averaging[:, 0].mean()), 2) == 3.76  # "about +3.7" in the report
    assert round(float(pairing[:, 0].mean()), 2) == -1.76
    assert round(float(regularity[:, 0].mean()), 2) == -1.68
    assert round(float((both - pairing - regularity)[:, 0].mean()), 2) == 0.30
    mass = [
        b0["parents"]["configs"]["joint-G2-averaged-new-none"]["parents"][k]["unsupported_mass"][
            "I"
        ]
        for k in keys
    ]
    assert round(max(mass), 3) == 0.134


def test_b0_forecast_failure_beside_b10_on_graphs_76_77(b0):
    late = b0["late"]

    def e(label, case):
        return late[f"ADR0025 g76/77|{case}"]["late"][label]["bias_mean"][0]

    for g in (76, 77):
        assert abs(e("C [strict]", f"b0/g{g}/constant")) > abs(e("th_nn MF1", f"b0/g{g}/constant"))
        assert abs(e("C [strict]", f"b10/g{g}/constant")) < abs(
            e("th_nn MF1", f"b10/g{g}/constant")
        )
    quoted = [
        round(e(lab, f"b0/g{g}/constant"), 2)
        for lab in ("C [strict]", "th_nn MF1")
        for g in (76, 77)
    ]
    assert quoted == [-0.78, -1.16, -0.28, -0.67]


def test_replay_ledger_steps_equal_the_recorded_group_means():
    led = load("b0_replay_ledger.json")
    per = led["ledger_per_member"]
    members = sorted({k.split("/")[0] for k in per})
    assert len(members) == 16
    for step, rec in led["ledger_groups"]["E"]["steps_hz"].items():
        v = np.array([per[m + "/E"]["steps_hz"][step] for m in members])
        assert v.mean() == pytest.approx(rec["mean"][0], abs=1e-12)


def test_matched_moments_57_comparisons_and_the_92_percent_reduction():
    mm = load("conductance_matched_moments.json")

    def matched(name):
        return {
            (p["anchor"], p["level"]): p["difference_hz"]
            for p in mm["contrasts"][name]["pairs"]
            if all(s == "matched" for s in p["statuses"])
        }

    def cluster_mean(pairs, keys):
        g = defaultdict(list)
        for k in keys:
            g[k[0]].append(pairs[k])
        return float(np.mean([np.mean(v) for v in g.values()])), len(g)

    d_m, d_n = matched("D-M"), matched("D-N")
    both = sorted(set(d_m) & set(d_n))
    (gap_m, anchors), (gap_n, _) = cluster_mean(d_m, both), cluster_mean(d_n, both)
    assert (len(both), anchors) == (57, 32)
    audit = mm["audit_common_subset"]
    assert gap_m == pytest.approx(audit["matching"]["D-M"]["mean"], abs=1e-12)
    assert gap_n == pytest.approx(audit["matching"]["D-N"]["mean"], abs=1e-12)
    assert (round(gap_m, 2), round(gap_n, 2)) == (-4.86, -0.39)
    reduction = 1 - abs(gap_n) / abs(gap_m)
    assert reduction == pytest.approx(audit["attenuation_on_complete_triples"], abs=1e-12)
    assert round(100 * reduction) == 92
    assert cluster_mean(d_m, sorted(d_m))[0] == pytest.approx(-5.342236328125, abs=1e-9)


def _quad4(x):
    pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    return np.column_stack(
        [np.ones(len(x)), *(x[:, k] for k in range(4)), *(x[:, k] ** 2 for k in range(4))]
        + [x[:, a] * x[:, b] for a, b in pairs]
    )


def _moments(rows):
    m = {k: np.array([r["moments"][k] for r in rows]) for k in rows[0]["moments"]}
    m["z3"] = np.column_stack([m["zV"], m["zS"], m["zT"]])
    return m


def _rate(thr, m):
    return tf.erfc_rate(thr, m["mu2_mV"] * 1e-3, m["sigma_mV"] * 1e-3, m["tau_V_ms"] * 1e-3)


def _x4(m, record):
    c, s = record["ell_center"]
    return np.column_stack([m["z3"], (m["ell"] - c) / s])


def test_renewal_rmse_of_the_conductance_and_drive_aware_fits():
    cond, drive = load("conductance_renewal_cells.json"), load("drive_renewal_cells.json")
    m, r = _moments(cond["rows"]), np.array([x["rate"] for x in cond["rows"]])
    assert len(r) == 96
    f3 = _rate(tf.quadratic_basis(m["z3"]) @ np.array(cond["forms"]["F3"]["coefficients_V"]), m)
    ga = cond["forms"]["Ga"]
    pga = _rate(_quad4(_x4(m, ga)) @ np.array(ga["coefficients_V"]), m)
    gate = cond["recorded_cell_gate"]["FS"]["Ga"]
    assert np.sqrt(np.mean((pga - r) ** 2)) == pytest.approx(gate["renewal_rmse_hz"], abs=1e-9)
    # F3 is recorded in its own (ADR0030) moment convention; on the bundled moments within 0.01 Hz
    assert np.sqrt(np.mean((f3 - r) ** 2)) == pytest.approx(gate["renewal_rmse_F3_hz"], abs=0.01)
    assert (round(gate["renewal_rmse_F3_hz"], 2), round(gate["renewal_rmse_hz"], 2)) == (7.47, 1.42)

    m, r = _moments(drive["rows"]), np.array([x["rate"] for x in drive["rows"]])
    assert len(r) == 32
    fs = CIRC.cell("FS")
    mu_crit = fs.VT + fs.Delta * (np.log(m["G0_nS"] * 1e-9 / fs.gL) - 1.0)
    d = (m["mu0_mV"] * 1e-3 - mu_crit) / (m["sigma_mV"] * 1e-3)
    assert np.max(np.abs(d - m["drive"])) < 1e-9
    out = {}
    for name in ("S4", "S4d"):
        rec = drive["forms"][name]
        x = _x4(m, rec)
        thr = _quad4(x) @ np.array(rec["coefficients_V"])
        if name == "S4d":
            terms = np.column_stack([d, d * d, *(d * x[:, k] for k in range(4))])
            thr = thr + 1e-3 * terms @ np.array(rec["drive_coefficients_mV"])
        out[name] = np.sqrt(np.mean((_rate(thr, m) - r) ** 2))
        recorded = drive["recorded_cell_gate"]["FS"][name]["renewal_rmse_hz"]
        assert out[name] == pytest.approx(recorded, abs=1e-9)
    assert (round(out["S4"], 3), round(out["S4d"], 3)) == (1.343, 0.689)


def test_gate_outcomes_no_network_pair_passed():
    for name in ("conductance_renewal_cells.json", "drive_renewal_cells.json"):
        rec = load(name)
        assert not any(g["passed"] for g in rec["development"]["gates"].values())
        assert all(g["a_b0_E_gain_hz"] < 0 for g in rec["development"]["gates"].values())
        assert rec["freeze"]["final_enabled"] is False
    assert load("drive_renewal_cells.json")["fs_gate_passed"] is True
