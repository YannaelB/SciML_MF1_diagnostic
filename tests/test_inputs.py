"""Checks of the input-statistics pieces: count statistics, replay, C / G, their fits."""

from __future__ import annotations

import numpy as np
import pytest

from sciml_mf1 import circuit, data, drives, replay
from sciml_mf1 import fit_input_statistics as fit
from sciml_mf1 import input_statistics as ist

CIRC = circuit.b10()


def test_generalized_moments_reduce_to_the_classical_ones():
    """
    Recovers classical moments under the independent-input law.
    """
    lam_e, lam_i = np.array([2000.0, 3000.0]), np.array([1500.0, 2500.0])
    law = ist.Law.independent(lam_e, lam_i, lam_e * 0.6, lam_i)
    m = ist.generalized_moments(CIRC.RS, law, np.array([20e-12, 30e-12]))
    mu, sigma, tau_v, _ = ist.production_moments(CIRC.RS, lam_e, lam_i, np.array([20e-12, 30e-12]))
    assert np.array_equal(m["sigma"], sigma) and np.array_equal(m["tau_v"], tau_v)
    assert np.array_equal(m["mu"], mu)


def test_pairing_lowers_the_voltage_variance_and_the_kernel_matches_quadrature():
    """
    Checks the signed pairing contribution on a witness and compares
    the analytic kernel with quadrature.
    """
    law = ist.law_from_descriptors(
        np.array([4.8]), np.array([16.0]), np.array([2920.0]), np.array([1600.0]),
        rho=0.3, a_e=0.0, a_i=0.0, delay_ticks=7, tau_c_s=None,
    )  # fmt: skip
    m = ist.generalized_moments(CIRC.RS, law, 24e-12)
    assert m["var_pair"][0] < 0 and m["var_cox"][0] == 0
    tau, tau_m, delay = 5e-3, np.array([3.5e-3]), np.array([7e-4])
    closed = ist.pair_kernel(tau, tau, tau_m, delay)
    numeric = ist.pair_kernel(tau, tau * (1 + 1e-12), tau_m, delay)  # forces the quadrature
    assert closed == pytest.approx(numeric, rel=1e-6)


def test_unrealizable_laws_are_flagged_not_repaired():
    """
    Checks rejection of a pairing intensity beyond available arrivals.
    Unrealizable means that the law cannot be realized by any point process
    with the given marginal intensities and correlation structure.
    """
    law = ist.Law(
        np.array([100.0, 100.0]), np.array([50.0, 50.0]), np.array([80.0, 80.0]),
        np.array([50.0, 50.0]), np.array([10.0, 60.0]), np.zeros(2), np.zeros(2), np.zeros(2),
        np.zeros(2), np.zeros(2),
    )  # fmt: skip
    assert law.unrealizable().tolist() == [False, True]


def test_count_fano_estimators_agree_on_poisson_counts():
    """
    Checks synthetic Poisson counts against the expected Fano factor and equivalent estimators.
    Fano factor is the variance divided by the mean of a count process, and should be 1 for Poisson.
    """
    rng = np.random.default_rng(0)
    counts = rng.poisson(0.3, size=(40, 40000))
    d = replay.lag_covariance(counts, counts, 300)
    exact = replay.count_fano(d, counts.mean(axis=1), 250)
    direct = replay.direct_count_fano(counts, 250)
    assert abs(exact.mean() - 1.0) < 0.05 and abs(direct.mean() - 1.0) < 0.05
    excess = d[:, 300:].copy()
    excess[:, 0] -= counts.mean(axis=1)
    from_excess = replay.count_fano_from_excess(excess, counts.mean(axis=1) / 1e-4, 25.0)
    assert np.allclose(from_excess, exact, rtol=0, atol=1e-12)


def test_native_replay_reproduces_a_network_neuron_exactly():
    """
    Reproduces one archived FS target's spikes, voltage and excitatory conductance.
    """
    w = data.load_npz(data.path("data/recurrent_inputs/replay_witness_b10.npz"))
    k = "b10-g51-s54340-constant/I/0/"
    rec = {c: replay.events_to_counts(w[k + f"recurrent_{c}"], 2000)[None] for c in ("Ge", "Gi")}
    ext = {c: replay.events_to_counts(w[k + f"external_{c}"], 2000)[None] for c in ("Ge", "Gi")}
    start = {x: w[k + x][:1] for x in ("v", "w", "Ge", "Gi")}
    out = replay.replay(CIRC.FS, external=ext, recurrent=rec, start=start, record=("v", "Ge"))
    spikes = w[k + "spike_ticks"]
    assert np.array_equal(out["spike_ticks"][0], spikes[spikes < 2000])
    assert np.array_equal(out["state"]["v"][0], w[k + "v"])
    assert np.array_equal(out["state"]["Ge"][0], w[k + "Ge"])


def test_response_fit_reproduces_the_frozen_record():
    """
    Repeats the RS C fit and checks its coefficients and normalization.
    """
    rows = fit.load_rows()
    frozen = data.load_json(data.path(ist.CHECKPOINT))["tf"]["C/RS"]
    record = fit.fit_response("C", CIRC.RS, rows)
    assert record["lambda"] == frozen["lambda"]
    assert np.allclose(record["coefficients_V"], frozen["coefficients_V"], rtol=0, atol=1e-12)
    assert record["alpha"] == pytest.approx(frozen["alpha"], abs=1e-12)


def test_strict_stop_and_diagnostic_continuation_share_the_trajectory():
    """
    Checks the graph-111 support exit, bitwise equality of the valid prefix and continued output.
    """
    lim = data.load_npz(data.path("data/recurrent_inputs/limiting_case_g111.npz"))
    rec = data.load_json(data.path("data/recurrent_inputs/limiting_case_record.json"))
    drive = drives.forecast_drive({"name": "probe_evoked", **rec["probe_evoked"]["definition"]})
    model = ist.load_model("C")
    x0 = lim["probe_evoked/x0"][None]
    strict = ist.forecast(model, x0, [drive], policy="strict", horizon=0.6)
    diag = ist.forecast(model, x0, [drive], policy="diagnostic", horizon=0.6)
    assert strict["valid_bins"][0] == 100 == diag["strict_valid_bins"][0]
    assert strict["stop"][0]["class"] == "calibration_support_exit"
    assert diag["valid_bins"][0] == 120
    assert np.array_equal(strict["bins"][0, :100], diag["bins"][0, :100])
    assert np.max(np.abs(strict["bins"][0, :100] - lim["probe_evoked/C_strict"][:100])) < 1e-9
