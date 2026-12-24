"""The fixed-coefficient ablation of the G2 joint response (``recipes/inputs_ablation.py``).

The computation reads ``data/recurrent_inputs/g2_ablation_record.json`` only. The retained
evaluations of the lab study (``b0_open_loop_parents.json``) are used here as a reference.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sciml_mf1 import data
from sciml_mf1 import input_statistics as ins
from sciml_mf1 import joint_response_g2 as g2

REFERENCE = "data/recurrent_inputs/b0_open_loop_parents.json"
#: Same arithmetic as the lab code and a reference stored in full double precision: only the
#: last bits of exp, erfc and the quadrature nodes can differ between platforms (about 1e-13
#: Hz). 1e-9 Hz is far above that and far below the 0.01 Hz rounding of the quoted values.
TOLERANCE_HZ = 1e-9
#: the three other G2 configurations of the lab study: the same switches at a single node
POINT = {
    "point, regularity off": g2.Configuration(
        "joint-G2-point-old-none", averaging=False, regularity=False
    ),
    "point, pairing off": g2.Configuration(
        "joint-G2-point-new-pairing_off", averaging=False, pairing=False
    ),
    "point, independent": g2.Configuration(
        "joint-G2-point-new-independent", averaging=False, independent=True
    ),
}


@pytest.fixture(scope="module")
def model():
    return g2.load_model()


@pytest.fixture(scope="module")
def result(model):
    return g2.ablation(model, {**g2.CONFIGURATIONS, **POINT})


@pytest.fixture(scope="module")
def retained():
    return data.load_json(data.path(REFERENCE))


def stored(retained, name, keys, field):
    rows = retained["configs"][name]["parents"]
    return np.array([[rows[k][field][p] for p in ("E", "I")] for k in keys])


def test_the_record_holds_inputs_only_and_the_same_states_as_the_reference(retained):
    record = g2.load_record()
    assert len(record["states"]) == 16 and record["input_u_hz"] == retained["input_u_hz"]
    for s in record["states"]:
        assert all(retained["states"][s["key"]][q] == s[q] for q in ("nu_E", "nu_I", "W_pa"))
    fields = {"key", "graph", "member", "nu_E", "nu_I", "W_pa"}  # observations, no model output
    assert all(set(s) == fields for s in record["states"])
    for label, cfg in g2.CONFIGURATIONS.items():  # the switches are the lab configurations
        spec = record["configurations"][label]
        assert spec["retained_name"] == cfg.retained
        assert cfg.averaging == (spec["averaging"] == "averaged")
        assert cfg.regularity == (spec["law"] == "new")
        assert cfg.pairing == (spec["knockout"] != "pairing_off")
        assert cfg.independent == (spec["knockout"] == "independent")


def test_the_80_evaluations_equal_the_retained_ones(result, retained):
    keys = result["keys"]
    n = 0
    for label, cfg in g2.CONFIGURATIONS.items():
        rates = stored(retained, cfg.retained, keys, "rates_hz")
        mass = stored(retained, cfg.retained, keys, "unsupported_mass")
        flags = [
            [retained["configs"][cfg.retained]["parents"][k]["flags"][p] for p in ("E", "I")]
            for k in keys
        ]
        assert np.abs(result[label]["rates"] - rates).max() <= TOLERANCE_HZ, label
        assert np.abs(result[label]["unsupported_mass"] - mass).max() <= TOLERANCE_HZ, label
        assert result[label]["flags"] == flags, label
        n += rates.shape[0]
    assert n == 80  # 16 states x 5 configurations, E and I each


def test_the_single_node_configurations_equal_the_retained_ones_too(result, retained):
    for label, cfg in POINT.items():
        rates = stored(retained, cfg.retained, result["keys"], "rates_hz")
        assert np.abs(result[label]["rates"] - rates).max() <= TOLERANCE_HZ, label


def test_contributions_at_the_quoted_rounding(result):
    mean = {k: v.mean(axis=0) for k, v in g2.contributions(result).items()}
    quoted = {  # E, I (Hz)
        "averaging over heterogeneous inputs": (3.76, 5.13),
        "E-I pairing": (-1.76, -2.46),
        "inhibitory regularity": (-1.68, -0.60),
    }
    for name, values in quoted.items():
        assert tuple(round(float(x), 2) for x in mean[name]) == values, name
    residual = {v: result[v]["residual"].mean(axis=0) for v in g2.CONFIGURATIONS}
    assert round(float(residual["full"][0]), 2) == -0.22
    assert round(float(residual["full"][1]), 2) == 1.05


def test_the_contributions_are_not_an_additive_decomposition(result):
    full = result["full"]["rates"]
    one_at_a_time = sum(full - result[v]["rates"] for v in ("pairing off", "regularity off"))
    control = full - result["independent"]["rates"]
    assert round(float(one_at_a_time[:, 0].mean()), 2) == -3.45
    assert round(float(control[:, 0].mean()), 2) == -3.15
    # the averaging contrast depends on the law it is combined with
    old = result["regularity off"]["rates"] - result["point, regularity off"]["rates"]
    independent = result["independent"]["rates"] - result["point, independent"]["rates"]
    assert round(float(old[:, 0].mean()), 2) == 3.51
    assert round(float(independent[:, 0].mean()), 2) == 3.29


def test_only_the_averaged_inhibitory_responses_are_flagged(result):
    for label, cfg in g2.CONFIGURATIONS.items():
        flags = result[label]["flags"]
        assert all(f[0] == [] for f in flags), label
        expected = ["calibration_support_exit"] if cfg.averaging else []
        assert all(f[1] == expected for f in flags), label
    assert result["full"]["unsupported_mass"][:, 0].max() < 2e-4


def test_limits_of_the_moments_and_of_the_node_grid(model):
    record = g2.load_record()
    s, (u_e, u_i) = record["states"][0], record["input_u_hz"]
    c = model.circuit
    for population, cell in (("E", c.RS), ("I", c.FS)):
        w_pa = s["W_pa"] if population == "E" else 0.0
        law, weights, _ = model.node_law(population, s["nu_E"], s["nu_I"], u_e, u_i, True)
        assert weights.size == 49 and abs(weights.sum() - 1.0) < 1e-14
        # the nodes are centred on the mean input of the population
        assert abs(weights @ law.lambda_e - c.k_e * (s["nu_E"] + u_e)) < 1e-9
        assert abs(weights @ law.lambda_i - c.k_i * (s["nu_I"] + u_i)) < 1e-9
        m = g2.moments(cell, law, w_pa * 1e-12)
        parts = m["variance"]
        assert np.all(parts["pair"] < 0) and np.all(parts["regular"] < 0)
        # without regular inhibition the moments are those of G
        poisson = g2.moments(cell, replace(law, rate=0.0, dead=0.0, shape=1.0), w_pa * 1e-12)
        g = ins.generalized_moments(cell, law, w_pa * 1e-12)
        assert np.array_equal(poisson["sigma"], g["sigma"])
        assert np.allclose(poisson["tau_v"], g["tau_v"], rtol=1e-12, atol=0.0)
        # the independent configuration evaluates the classical moments at every node
        full = model.evaluate(population, s["nu_E"], s["nu_I"], u_e, u_i, w_pa, "independent")
        _, sigma, tau_v, _ = ins.production_moments(cell, law.lambda_e, law.lambda_i, w_pa * 1e-12)
        assert np.allclose(full["nodes"]["sigma_mV"], sigma * 1e3, rtol=1e-12, atol=0.0)
        assert np.allclose(full["nodes"]["tau_V_ms"], tau_v * 1e3, rtol=1e-12, atol=0.0)
        # one node at the mean input: the centre node of the grid
        point = model.evaluate(population, s["nu_E"], s["nu_I"], u_e, u_i, w_pa, "averaging off")
        centre = model.evaluate(population, s["nu_E"], s["nu_I"], u_e, u_i, w_pa, "full")
        assert point["nodes"]["rates"].size == 1
        assert abs(point["rate"] - centre["nodes"]["rates"][24]) < 1e-9
