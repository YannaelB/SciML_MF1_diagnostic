"""Fast checks of the cell side: moments, frozen responses, the AdEx cell and the cell fits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sciml_mf1 import adex, circuit, fit_cells, mf1
from sciml_mf1 import transfer_functions as tf

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "results" / "checkpoints" / "cells"
#: weighted RMSE (Hz) on the never-fitted cells stored by the original study (RS, FS)
STORED = {
    "quad_start_b10": (0.6852391860053066, 0.5890313045486872),
    "th_nn_b10": (0.06934533304240223, 0.1080749839347372),
    "rate_nn_raw_b10": (0.07914511234124083, 0.15217922494883657),
}


@pytest.fixture(scope="module")
def rows():
    """
    Load the bundled cell calibration rows once (used for fitting and testing the frozen
    responses).
    """
    return fit_cells.load_rows(ROOT / "data" / "cells" / "cell_rows.csv")


def test_moments_reduce_to_the_single_synapse_limit():
    """
    Check the analytic mean and correlation time for one excitatory synapse type and the
    undefined zero-input limit.
    """
    c = circuit.b10()
    mu, sigma, tau_v, tau_n = tf.membrane_moments(c.RS, 5.0, 0.0, 0.0, c.k_e, c.k_i)
    g = c.RS.gL + c.RS.Q_e * c.RS.tau_e * c.k_e * 5.0
    assert float(mu) == pytest.approx((c.RS.gL * c.RS.EL) / g)  # E_e = 0, W = 0
    assert float(tau_v) == pytest.approx(c.RS.tau_e + c.RS.C / g)  # tau_V = tau_s + tau_m
    assert float(tau_n) == pytest.approx(float(tau_v) * c.RS.gL / c.RS.C)
    assert float(sigma) > 0
    assert np.isnan(tf.membrane_moments(c.RS, 0.0, 0.0, 0.0, c.k_e, c.k_i)[2])  # undefined


def test_adaptation_lowers_the_voltage_mean_and_the_rate():
    """
    Check the effect of positive held adaptation at fixed input.
    """
    c = circuit.b10()
    quad = tf.load_response(CK / "quad_start_b10.json", c)
    mu0 = tf.membrane_moments(c.RS, 7.0, 16.0, 0.0, c.k_e, c.k_i)[0]
    mu1 = tf.membrane_moments(c.RS, 7.0, 16.0, 50e-12, c.k_e, c.k_i)[0]
    assert float(mu1) < float(mu0)  # the held adaptation current lowers the voltage mean
    # the held adaptation current lowers the rate
    assert quad.rate("RS", 7.0, 16.0, 50e-12)[0] < quad.rate("RS", 7.0, 16.0, 0.0)[0]


@pytest.mark.parametrize("name", sorted(STORED))
def test_frozen_responses_reproduce_the_stored_held_out_errors(name, rows):
    """
    Recalculates weighted RS/FS RMSE (Hz) for the 3 frozen cellular fits and compares to the
    stored values.
    """
    c = circuit.b10()
    response = tf.load_response(CK / f"{name}.json", c)
    for ct, stored, n in zip(("RS", "FS"), STORED[name], (100, 40), strict=True):
        e = fit_cells.rate_errors(response, rows, ct, ("final",))
        assert e["n"] == n and e["n_nonfinite"] == 0
        # the stored values are the original study's reported errors
        assert e["weighted_rmse_hz"] == pytest.approx(stored, abs=1e-10)


def test_load_response_dispatches_on_the_record_kind():
    """
    Loads each response type, evaluates a valid input and refuses an unknown type.
    Check that the loaded response is of the expected class and that it produces finite rates
    for a valid input (within the calibration box).
    """
    c = circuit.b10()
    kinds = {
        "quad_start_b10": tf.QuadraticErfc,
        "theta1": tf.QuadraticErfc,
        "th_nn_b10": tf.NeuralThreshold,
        "rate_nn_raw_b10": tf.NeuralRate,
        "tvbsim_pair_b10": tf.TVBSimPair,
    }
    f_e, f_i, w = np.array([7.1]), np.array([16.0]), np.array([23.0])
    for name, cls in kinds.items():
        response = tf.load_response(CK / f"{name}.json", c)
        assert type(response) is cls
        rate_e, rate_i, flagged = response.population_rates(f_e, f_i, w)
        # the input is within the calibration box
        assert np.isfinite(rate_e[0]) and np.isfinite(rate_i[0]) and not flagged[0]
    with pytest.raises(ValueError):
        tf.load_response({"kind": "something else"}, c)  # the record kind is unknown


def test_theta1_is_the_cellular_quadratic_plus_the_network_corrections():
    """
    Check all 20 coefficients changes, their bounds and the preserved alpha prefactor for the
    frozen theta1 fit relative to the frozen quadratic fit.
    """
    quad = json.loads((CK / "quad_start_b10.json").read_text("utf-8"))
    theta1 = json.loads((CK / "theta1.json").read_text("utf-8"))
    fit = json.loads((CK / "theta1_fit_erfc-main-zero.json").read_text("utf-8"))
    delta = np.asarray(fit["theta_V"])
    for k, ct in enumerate(("RS", "FS")):
        base = np.asarray(quad["fits"][ct]["coefficients_V"])
        # the 10 coefficients are changed by the fit
        assert np.array_equal(
            np.asarray(theta1["fits"][ct]["coefficients_V"]), base + delta[10 * k : 10 * k + 10]
        )
        # whether the alpha prefactor is preserved
        assert theta1["fits"][ct]["alpha"] == quad["fits"][ct]["alpha"]
        assert np.abs(delta).max() <= fit["bound_v"] + 1e-15  # the bound is respected


def test_a_neural_response_flags_evaluations_outside_its_calibration_box():
    """
    Checks the neural support flag and the separate TVBSim flag convention for a valid and an
    invalid input.
    """
    c = circuit.b10()
    th_nn = tf.load_response(CK / "th_nn_b10.json", c)
    _, _, flagged = th_nn.population_rates(
        np.array([7.0, 25.0]), np.array([16.0, 16.0]), np.array([20.0, 20.0])
    )
    assert flagged.tolist() == [False, True]  # 25 Hz per afferent is beyond the sampled 20.1 Hz
    tvb = tf.load_response(CK / "tvbsim_pair_b10.json", c)
    assert not tvb.population_rates(np.array([25.0]), np.array([16.0]), np.array([20.0]))[2][0]
    # we separate the TVBSim evaluation because we don't have the calibration box for it.
    assert tvb.population_rates(np.array([0.0]), np.array([0.0]), np.array([0.0]))[2][0]


def test_panel_forecast_matches_the_retained_trajectory():
    """
    Runs the Figure 1 graph-51 Gaussian witness for the cellular quadratic.
    """
    c = circuit.b10()
    side = json.loads((ROOT / "data/figure_cases/fig1_network_panel.json").read_text("utf-8"))
    with np.load(ROOT / "data/figure_cases/fig1_network_panel.npz") as z:
        x0 = z["start_x1"][:1]
    with np.load(ROOT / "data/figure_cases/fig1_frozen_forecasts.npz") as z:
        frozen = z["cell/g51/gaussian"]
    drive = mf1.drive_from_channels("gaussian", side["histories"]["gaussian"])
    quad = tf.load_response(CK / "quad_start_b10.json", c)
    info: dict = {}
    bins, valid = mf1.rollout(quad, x0, [drive], b_e=c.b_e, tau_w=c.tau_w, step=0.0005, info=info)
    # the first rollout is valid for 800 steps, then the last accepted step is the final one.
    assert valid[0] == 800 and np.isnan(info["last_accepted_s"][0])
    assert np.abs(bins[0] - frozen).max() < 1e-9  # the forecast matches the retained trajectory


def test_isolated_cells_are_reproducible_and_respond_to_drive():
    """
    Checks repeated simulations, delivered input, rate ordering, held adaptation and silence.
    """
    c = circuit.b10()
    kw = dict(k_e=c.k_e, k_i=c.k_i, n_cells=8, measure=1.0, discard=0.5, seed=3)
    a = adex.simulate_cells(c.RS, [3.0, 9.0], [8.0, 8.0], [0.0, 0.0], **kw)
    b = adex.simulate_cells(c.RS, [3.0, 9.0], [8.0, 8.0], [0.0, 0.0], **kw)
    # repeated simulations with the same seed are reproducible
    assert np.array_equal(a.cell_rates_hz, b.cell_rates_hz)
    assert a.rate_hz[1] > a.rate_hz[0]  # the higher input produces a higher rate
    # the delivered input is close to the expected number of events.
    assert a.events_per_s[0, 1] == pytest.approx(c.k_e * 9.0, rel=0.02)
    held = adex.simulate_cells(c.RS, [9.0], [8.0], [80.0], **kw)
    assert held.rate_hz[0] < a.rate_hz[1]  # a held adaptation current lowers the rate
    silent = adex.simulate_cells(c.FS, [0.0], [0.0], [0.0], **kw)
    assert silent.rate_hz[0] == 0.0  # a silent FS cell produces no spikes.


def test_strata_weights_and_named_streams():
    """
    Checks equal total weight across strata and deterministic independent named starts.
    """
    w = fit_cells.stratum_weights(["guard", "guard", "response", "local", "local", "local"])
    assert w.sum() == pytest.approx(1.0)  # the total weight is normalized to 1
    # each stratum gets equal total weight, so a row's weight is
    # inversely proportional to its stratum's size
    assert w.tolist() == pytest.approx([1 / 6, 1 / 6, 1 / 3, 1 / 9, 1 / 9, 1 / 9])
    a = fit_cells.named_stream(91001, "tfc-start:quad_start:RS:0").normal(size=3)
    b = fit_cells.named_stream(91001, "tfc-start:quad_start:RS:0").normal(size=3)
    c = fit_cells.named_stream(91001, "tfc-start:quad_start:FS:0").normal(size=3)
    # the same named stream produces the same random numbers, but a different name produces
    # different numbers.
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_quadratic_refit_recovers_the_frozen_coefficients(rows):
    """
    Repeats the FS refit and checks its coefficients, prefactor and support.
    """
    c = circuit.b10()
    frozen = json.loads((CK / "quad_start_b10.json").read_text("utf-8"))
    incumbent = json.loads((CK / "released_quadratic_start.json").read_text("utf-8"))
    record, response = fit_cells.fit_quadratic(
        rows, c, incumbent=incumbent, cell_types=("FS",), lambda_grid=[0.0]
    )
    new = np.asarray(record["record"]["fits"]["FS"]["coefficients_V"])
    # the refit recovers the frozen coefficients
    assert np.abs(new - np.asarray(frozen["fits"]["FS"]["coefficients_V"])).max() < 1e-9
    # the refit recovers the frozen prefactor
    assert record["record"]["fits"]["FS"]["alpha"] == pytest.approx(
        frozen["fits"]["FS"]["alpha"], abs=1e-9
    )
    # the refit recovers the frozen support.
    assert response.support["FS"].f_e == pytest.approx((0.25, 20.141))


def test_a_bounded_neural_fit_runs_and_improves_on_its_start(rows):
    """
    Runs a bounded FS neural fit. Training and development MSE must each fall below 10% of the
    start, and held-out error must be finite.
    """
    # A one-evaluation fit returns its seeded start, so the same call at max_nfev=1 scores the
    # start. The factor 10 is a loose bound (the 60-evaluation fit lowers both errors by about
    # 400x on this laptop); it is not a recorded criterion.
    c = circuit.b10()
    key = "H4/ridge0.001/start0"
    entries = {}
    for n in (1, 60):
        record, response = fit_cells.fit_neural(
            rows, c, arm="rate_nn_raw", cell_types=("FS",), hidden=[4], ridge=[1e-3], starts=1,
            max_nfev=n,
        )  # fmt: skip
        entries[n] = record["by_type"]["FS"]["grid"][key]
    start, end = entries[1], entries[60]
    # the fit completed successfully
    assert end["status"] == "fitted" and end["nfev"] <= 60
    # training MSE improved by at least 10x
    assert end["train_mse_hz2"] < 0.1 * start["train_mse_hz2"]
    # development MSE improved by at least 10x
    assert end["development_mse_hz2"] < 0.1 * start["development_mse_hz2"]
    assert type(response) is tf.NeuralRate  # the returned response is a neural rate class
    # the held-out error is finite.
    assert np.isfinite(fit_cells.rate_errors(response, rows, "FS", ("final",))["weighted_rmse_hz"])
