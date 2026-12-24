"""Checks of J, the joint generalized-moment response: record, pieces, policy, references."""

from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np
import pytest

from sciml_mf1 import circuit, data, drives
from sciml_mf1 import input_statistics as ist
from sciml_mf1 import joint_response as jr

CIRC = circuit.b10()
STATE = np.array([[4.7, 16.2, 23.5]])  # a network-like state (Hz, Hz, pA)
DRIVE = np.array([[2.5, 0.0]])


@pytest.fixture(scope="module")
def model():
    return jr.load_model()


@pytest.fixture(scope="module")
def lab_points():
    return data.load_json(data.path("data/recurrent_inputs/joint_response_lab_points.json"))


def test_frozen_record_is_the_candidate_of_figure_2():
    """The bundled candidate is intact and is the one recorded with the Figure 2 trace."""
    frozen = data.load_json(data.path(jr.CHECKPOINT))
    figure2 = data.load_json(data.path("data/recurrent_inputs/joint_response_g111.json"))
    cand = frozen["candidate"]
    body = {k: v for k, v in cand.items() if k != "content_sha256"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert hashlib.sha256(text.encode()).hexdigest() == cand["content_sha256"]
    assert cand["content_sha256"] == figure2["model"]["candidate_content_sha256"]
    assert cand["law"] == "L2" and cand["nodes_per_axis"] == 9 and cand["frequency_nodes"] == 128
    # one statistics map at every adaptation value: no b_E among its inputs
    for p in ("E", "I"):
        used = {f for o in frozen["maps"][p]["outputs"].values() for f in o["features"]}
        assert used == {"nu_E", "nu_I", "q_rec"}


def test_independent_input_gives_the_classical_moments():
    """Without pairs, slow modulation or regular inhibition the kernels are the classical ones."""
    lam_e, lam_i = np.array([[2000.0, 3000.0]]), np.array([[1500.0, 2500.0]])
    zero = np.zeros(1)
    no_pairs = np.zeros((1, 2))
    law = jr.NodeLaw(
        lam_e, lam_i, lam_e * 0.6, lam_i, no_pairs, 1.2e-3, zero, zero, zero, 7.8e-3, 1.0
    )
    w = np.array([[20e-12, 30e-12]])
    k = jr.kernels(CIRC.RS, law, 128)
    m = jr.moments_from_kernels(CIRC.RS, k, w)
    mu, sigma, tau_v, _ = ist.production_moments(CIRC.RS, lam_e, lam_i, w)
    assert np.allclose(m["sigma"], sigma, rtol=1e-13, atol=0)
    assert np.allclose(m["tau_v"], tau_v, rtol=1e-13, atol=0)
    assert np.allclose(m["mu0"], mu, rtol=1e-13, atol=0)
    # the corrected mean: the conductances covary with the voltage they drive
    d_e, d_i = CIRC.RS.E_e - m["mu0"], CIRC.RS.E_i - m["mu0"]
    assert np.allclose(m["mu"] - m["mu0"], -(d_e * k["A_ee"] + d_i * k["A_ii"]), rtol=1e-12)
    assert np.all(np.abs(m["mu"] - m["mu0"]) > 1e-4)  # a tenth of a millivolt or more


def test_regular_inhibition_removes_slow_power():
    """The renewal excess tends to lambda (CV^2 - 1) < 0 at low frequency and to 0 at high."""
    rate, dead, shape = 25.0, 7.8e-3, 1.0
    low = jr.renewal_unit_excess(np.array([1e-3]), rate, dead, shape)[0]
    assert low == pytest.approx((1.0 - rate * dead) ** 2 / shape - 1.0, abs=1e-6) and low < 0
    assert abs(jr.renewal_unit_excess(np.array([1e6]), rate, dead, shape)[0]) < 1e-3


def test_node_adaptation_is_proportional_to_the_node_rate_and_keeps_the_mean(model):
    ev = model.evaluate("E", STATE[:, 0], STATE[:, 1], DRIVE[:, 0], DRIVE[:, 1], STATE[:, 2])
    nodes = ev["nodes"]
    assert nodes["rates"].shape == (1, 81) and nodes["weights"].sum() == pytest.approx(1.0)
    assert float(nodes["w_pa"][0] @ nodes["weights"]) == pytest.approx(STATE[0, 2], rel=1e-8)
    ratio = nodes["w_pa"][0] / nodes["rates"][0]
    assert np.ptp(ratio) < 1e-6 * ratio.mean()  # W_i = kappa r_i at every node
    assert ev["rate"][0] == pytest.approx(float(nodes["rates"][0] @ nodes["weights"]))
    # inhibitory targets carry no adaptation
    inh = model.evaluate("I", STATE[:, 0], STATE[:, 1], DRIVE[:, 0], DRIVE[:, 1], 0.0)
    assert np.all(inh["nodes"]["w_pa"] == 0)


def test_a_changed_decay_reaches_the_moments_and_b_e_only_the_adaptation_equation():
    base = jr.response(jr.load_model(circuit.condition("nominal")), STATE, DRIVE)
    slow_e = jr.load_model(circuit.condition("tauE6p0"))
    high_b = jr.response(jr.load_model(circuit.condition("bE100")), STATE, DRIVE)
    nominal = jr.load_model().evaluate("E", 4.7, 16.2, 2.5, 0.0, 23.5)["nodes"]
    changed = slow_e.evaluate("E", 4.7, 16.2, 2.5, 0.0, 23.5)["nodes"]
    assert not np.allclose(nominal["sigma_mV"], changed["sigma_mV"], rtol=1e-3)
    assert not np.allclose(nominal["tau_V_ms"], changed["tau_V_ms"], rtol=1e-3)
    assert jr.response(slow_e, STATE, DRIVE)["rates"][0, 0] > 2 * base["rates"][0, 0]
    assert np.array_equal(high_b["rates"], base["rates"])  # same response at the same state
    assert high_b["rhs"][0, 2] - base["rhs"][0, 2] == pytest.approx(90.0 * STATE[0, 0])


def test_lab_values_at_the_observed_transfer_states(lab_points):
    """168 states (14 settings x 12 graphs): the lab implementation given each setting's cells."""
    side = data.load_json(data.path("data/figure_cases/transfer_cases.json"))
    table = data.load_npz(data.path("data/figure_cases/transfer_cases.npz"))
    steady = np.array([c["kind"] == "steady" for c in side["cases"]])
    worst = 0.0
    for ci, cond in enumerate(c["name"] for c in side["conditions"]):
        x = table["snn_late"][ci][steady]
        res = jr.response(jr.load_model(circuit.condition(cond)), x, np.tile(DRIVE, (len(x), 1)))
        ref = lab_points["transfer_late_states"][cond]
        worst = max(worst, np.abs(res["rates"][:, 0] - ref["F_E_hz"]).max())
        worst = max(worst, np.abs(res["rates"][:, 1] - ref["F_I_hz"]).max())
        assert res["valid"].all() and ref["stop"] == [None] * len(x)
        flags = [sorted(k for k in ist.SOFT_FLAGS if res["flags"][k][j]) for j in range(len(x))]
        assert flags == ref["support_flags"]
    assert worst < 1e-9


def test_declared_bounds_stop_exactly_as_the_lab_policy(lab_points):
    """States 1e-9 inside and outside declared bounds: the lab policy decides the same."""
    for point in lab_points["bounds"]:
        model = jr.load_model(circuit.condition(point["setting"]))
        x, u = np.array([point["state"]]), np.array([point["input"]])
        res = jr.response(model, x, u)
        assert bool(res["domain_exit"][0]) == (point["stop"] == jr.STOP_DOMAIN)
        assert res["rates"][0, 0] == pytest.approx(point["F_E_hz"], abs=1e-9)
    # the adaptation bound alone separates the two sides (the other states leave a cell box too)
    w_hi = jr.load_model().domain.map_state["W_pa"][1]
    at_w = [p["stop"] for p in lab_points["bounds"] if abs(p["state"][2] - w_hi) < 1e-6]
    assert at_w == [None, jr.STOP_DOMAIN] * 3


def test_forecast_reproduces_the_figure_2_reference_and_stops_at_the_declared_boundary(model):
    """First 50 ms of the Figure 2 trace (lab reference), and a start outside the domain."""
    d06 = data.load_json(data.path("data/figure_cases/d06_cases.json"))
    ref = data.load_npz(data.path("data/recurrent_inputs/joint_response_g111.npz"))
    drive = drives.forecast_drive({"name": "probe_evoked", **d06["histories"]["probe_evoked"]})
    high = ref["start_x1"].copy()
    high[0] = model.domain.map_state["nu_E_hz"][1] + 0.5  # above the declared nu_E
    run = jr.forecast(model, np.array([ref["start_x1"], high]), [drive, drive], horizon=0.05)
    assert int(run["valid_bins"][0]) == 10 and run["stop"][0] is None
    assert np.abs(run["bins"][0] - ref["bins"][:10]).max() < 1e-9
    # support flags are recorded and the forecast continues (the reference leaves at t = 0)
    assert run["first_exit"][0]["time_s"] == 0.0 and run["outside_s"]["moment_support_exit"][0] > 0
    # the other case stops at once, is not filled, and names the coordinate it left
    stop = run["stop"][1]
    assert int(run["valid_bins"][1]) == 0 and np.all(np.isnan(run["bins"][1]))
    assert stop["class"] == jr.STOP_DOMAIN and "state:nu_E_hz" in stop["left"]


def test_the_average_over_neurons_at_the_observed_transfer_states(model):
    """Worked example of DATASETS.md: J at the mean input, with its 9 x 9 average, the network."""
    side = data.load_json(data.path("data/figure_cases/transfer_cases.json"))
    cases = data.load_npz(data.path("data/figure_cases/transfer_cases.npz"))
    nominal = [c["name"] for c in side["conditions"]].index("nominal")
    probe = [i for i, c in enumerate(side["cases"]) if c["history"] == "probe_constant"]
    assert [side["cases"][i]["graph"] for i in probe] == list(range(225, 237))
    late = cases["snn_late"][nominal][probe]
    trials = cases["snn_late_trials"][nominal][probe]
    assert trials.shape == (12, 12, 3) and np.abs(trials.mean(axis=1) - late).max() < 1e-12
    assert model.nodes_per_axis == 9
    point = dataclasses.replace(model, nodes_per_axis=1)
    at_mean = point.evaluate("E", late[:, 0], late[:, 1], 2.5, 0.0, late[:, 2])
    averaged = model.evaluate("E", late[:, 0], late[:, 1], 2.5, 0.0, late[:, 2])
    assert np.mean(at_mean["rate"]) == pytest.approx(2.7823, abs=5e-5)
    assert np.mean(averaged["rate"]) == pytest.approx(4.3077, abs=5e-5)
    assert late[:, 0].mean() == pytest.approx(4.6903, abs=5e-5)
    # the average is evaluated partly outside the calibrated cells: flagged, never clipped
    assert not any(np.any(v) for v in at_mean["flags"].values())
    raised = {k for k, v in averaged["flags"].items() if np.all(v)}
    assert raised == {"calibration_support_exit", "moment_support_exit"}
    assert not any(np.any(v) for k, v in averaged["flags"].items() if k not in raised)


def test_an_undefined_response_is_flagged_not_repaired(model):
    """No excitatory input at all: the map has no recurrent fraction, the law is unrealizable."""
    res = jr.response(model, np.array([[0.0, 5.0, 0.0]]), np.array([[0.0, 0.0]]))
    assert not res["valid"][0] and np.isnan(res["rates"][0, 0])
    assert res["flags"]["unrealizable_law"][0] or res["flags"]["undefined"][0]
