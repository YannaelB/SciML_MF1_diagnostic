"""Checks of the from-scratch teaching calibration (:mod:`sciml_mf1.calibration`).

Without the simulator: the plan and its seeds, the arrival generator against its own law,
the estimators against generated arrivals with known parameters, and steps 2 to 4 on
fabricated network observations (statistics, cells on one and on two workers, fits, saved
records reloaded). With Brian 2: the observation of a tiny network against direct counts,
on one and on two workers.
"""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from sciml_mf1 import calibration as cal
from sciml_mf1 import circuit as C
from sciml_mf1 import data, drives, input_statistics, joint_response, network, replay

DT = cal.DT
CIRCUIT = C.b10()
SMALL = dict(
    circuit=CIRCUIT, seed=3, workers=1, graphs=2,
    drive_histories=[(2.0, 0.0), (3.0, 0.0), (4.0, 0.2)], trials=1,
    conditions_per_cell_type=180, realizations_per_condition=4,
)  # fmt: skip
LAW = {
    "lambda_rec_e": 1920.0, "lambda_rec_i": 1620.0, "lambda_ext_e": 1000.0, "lambda_ext_i": 0.0,
    "c": 410.0, "delay_ms": 0.7, "a_e": 0.24, "tau_c_ms": 2.2, "ren_rate_hz": 25.0,
    "ren_dead_ms": 7.8, "ren_shape": 1.0,
}  # fmt: skip


def observed(row, n_cells, n_ticks, rng, w_pa=0.0):
    """The arrivals of ``n_cells`` generated neurons in the format of ``observe_run``."""
    a = cal.generate_arrivals(row, n_cells, n_ticks, rng)
    x, y = a["paired_e"] + a["unpaired_e"], a["paired_i"] + a["unpaired_i"]
    lag = cal.MAX_LAG_TICKS
    return {
        "index": np.arange(n_cells),
        "lam_rec_e": x.mean(axis=1) / DT,
        "lam_rec_i": y.mean(axis=1) / DT,
        "w_pa": np.full(n_cells, w_pa),
        "D_ee": replay.lag_covariance(x, x, lag)[:, lag:],
        "D_ii": replay.lag_covariance(y, y, lag)[:, lag:],
        "D_ei": replay.lag_covariance(x, y, lag),
    }


# ---------------------------------------------------------------------------------------- #
# The plan
# ---------------------------------------------------------------------------------------- #


def test_plan_counts_and_summary():
    plan = cal.plan(circuit=CIRCUIT, **cal.TEACHING_PRESET)
    assert len(plan.network_runs()) == 16
    assert plan.anchors() == {"assessment": 26, "validation": 26, "train": 76, "state": 16}
    text = plan.summary()
    assert "2 graphs x 8 drive histories x 1 trial(s) = 16 runs" in text
    assert "640 conditions per cell type (128 operating points x 5 input laws)" in text
    assert "76 to fit (16 network states, 16 neurons next to them, 44 spread)" in text


def test_plan_seeds_are_nested_and_ignore_the_workers():
    base = cal.plan(**SMALL)
    more = {"graphs": 3, "trials": 2, "workers": 5, "conditions_per_cell_type": 400}
    wider = cal.plan(**{**SMALL, **more})
    seeds = {r["name"]: (r["graph_seed"], r["trial_seed"]) for r in wider.network_runs()}
    assert all(seeds[r["name"]] == (r["graph_seed"], r["trial_seed"]) for r in base.network_runs())
    assert len({s[1] for s in seeds.values()}) == len(seeds)  # one input realization per run


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"graphs": 1}, "at least 2 graphs"),
        ({"conditions_per_cell_type": 102}, "multiple of 5"),
        ({"conditions_per_cell_type": 100}, "at least 180 for 6 network runs"),
        ({"drive_histories": [(2.0, 0.0), (2.0, 0.0), (3.0, 0.0)]}, "all different"),
        ({"circuit": replace(CIRCUIT, n_exc=4000, k_e=200)}, "K_E = 400"),
        ({"realizations_per_condition": 1}, "standard error"),
    ],
)
def test_plan_refuses_designs_it_cannot_run(change, message):
    with pytest.raises(cal.CalibrationError, match=message):
        cal.plan(**{**SMALL, **change})


# ---------------------------------------------------------------------------------------- #
# The generator and the estimators, against a known law
# ---------------------------------------------------------------------------------------- #


def test_generated_arrivals_keep_their_kinds_and_rates():
    rng = network.stream("stochastic", 1, "kinds")
    a = cal.generate_arrivals(LAW, 24, 20000, rng)
    rate = {k: v.mean() / DT for k, v in a.items()}
    assert rate["external_e"] == pytest.approx(1000.0, rel=0.02) and rate["external_i"] == 0.0
    assert rate["paired_e"] == pytest.approx(410.0, rel=0.03)
    assert rate["unpaired_e"] == pytest.approx(1920.0 - 410.0, rel=0.03)
    assert rate["unpaired_i"] == pytest.approx(1620.0 - 410.0, rel=0.03)
    # the I event of a pair comes 7 ticks after its E event
    assert np.array_equal(a["paired_i"][:, 7:], a["paired_e"][:, :-7])
    again = cal.generate_arrivals(LAW, 24, 20000, network.stream("stochastic", 1, "kinds"))
    assert all(np.array_equal(a[k], again[k]) for k in a)


def test_estimators_recover_a_generated_law():
    rng = network.stream("stochastic", 2, "known-answer")
    obs = observed(LAW, 64, 40000, rng, w_pa=30.0)
    s = cal.target_statistics(CIRCUIT.RS, obs, LAW["lambda_ext_e"], 0.0)
    centroid = s["centroid_ms"]  # one value for the run, from the neuron-averaged covariance
    assert centroid == pytest.approx(0.7, abs=0.1)
    # one neuron whose covariance sums to almost nothing must not move the run's centroid
    spoiled = {**obs, "D_ei": obs["D_ei"].copy()}
    spoiled["D_ei"][0] = 0.0
    spoiled["D_ei"][0, [cal.MAX_LAG_TICKS - 40, cal.MAX_LAG_TICKS + 40]] = -1e-3 + 1e-9, 1e-3
    again = cal.target_statistics(CIRCUIT.RS, spoiled, LAW["lambda_ext_e"], 0.0)["centroid_ms"]
    assert again == pytest.approx(centroid, abs=0.05)
    ticks = round(centroid * 1e-3 / DT)
    c = s["cross_sum"] / (DT * s["r_ei_delay"][:, ticks])
    assert c.mean() == pytest.approx(410.0, rel=0.1)
    excess_e, excess_i = obs["D_ee"].mean(axis=0), obs["D_ii"].mean(axis=0)
    excess_e[0] -= obs["lam_rec_e"].mean() * DT
    excess_i[0] -= obs["lam_rec_i"].mean() * DT
    slow = cal.fit_slow_modulation(excess_e, excess_i, 1920.0 - c.mean(), 1620.0 - c.mean())
    assert slow["a_e"] == pytest.approx(0.24, abs=0.04) and slow["a_i"] < 0.05
    assert slow["tau_c_s"] == pytest.approx(2.2e-3, rel=0.35)
    lags = np.arange(cal.RENEWAL_LAG_TICKS[0], cal.RENEWAL_LAG_TICKS[1] + 1)
    curve = excess_i[lags] / ((1620.0 - c.mean()) * DT**2)
    nu_i = 16.2  # streams: 1210 / 25 = 48.4 -> 48 streams of 25.2 Hz = 1.556 nu_I
    fit = cal.fit_renewal([curve], [nu_i], lags, dead=5e-3, dead_bounds=(5e-3, 10e-3))
    assert fit["dead_time_s"] == pytest.approx(7.8e-3, abs=0.4e-3)
    assert fit["h"] == pytest.approx(1.556, rel=0.12) and fit["k"] == pytest.approx(1.0, rel=0.2)
    assert not any(fit["at_bound"].values())


def test_pair_delay_needs_two_standard_errors():
    assert cal.pair_delay([0.6, 0.7, 0.65, 0.75])["delay_ticks"] == 7
    unresolved = cal.pair_delay([0.9, -0.8, 0.4, -0.3])
    assert unresolved["status"] == "unidentified" and unresolved["delay_ticks"] == 0
    # a run without a positive E-I covariance has no centroid and is left out
    assert cal.pair_delay([0.6, float("nan"), 0.7, 0.65, 0.75])["runs"] == 4
    assert cal.pair_delay([float("nan")])["status"] == "unidentified"


def test_renewal_streams_have_their_rate_and_regularity():
    rng = network.stream("stochastic", 4, "renewal")
    counts = cal.renewal_counts(rng, 32, 100000, 1200.0, 24.0, 8e-3, 1.0)
    assert counts.mean() / DT == pytest.approx(1200.0, rel=0.01)
    window = counts.reshape(32, 100, 1000).sum(axis=2)  # counts in 100 ms
    fano = float(np.mean(window.var(axis=1, ddof=1) / window.mean(axis=1)))
    assert fano == pytest.approx((1.0 - 24.0 * 8e-3) ** 2, abs=0.08)  # CV^2 of one stream
    density = cal.renewal_density(np.array([4e-3, 12e-3, 40e-3]), 24.0, 8e-3, 1.0)
    assert density[0] == 0.0 and density[2] == pytest.approx(24.0, rel=0.02)


def test_rate_dispersion_removes_the_counting_noise():
    rng = np.random.default_rng(3)
    for cv2 in (0.05, 0.4):
        rates = rng.gamma(1.0 / cv2, 5.0 * cv2, 8000)
        mean, estimate = cal.rate_dispersion(rng.poisson(rates[None, :], (4, 8000)), 1.0)
        assert mean == pytest.approx(5.0, rel=0.03) and estimate == pytest.approx(cv2, rel=0.12)


def test_probe_pair_rate_equals_the_closed_form_for_equal_decays():
    cell = CIRCUIT.RS
    lam_e, lam_i, w = np.array([2800.0, 3600.0]), np.array([1500.0, 2100.0]), np.array([0.0, 3e-11])
    g0 = cell.gL + cell.Q_e * cell.tau_e * lam_e + cell.Q_i * cell.tau_i * lam_i
    tau_m = cell.C / g0
    mu, sigma, _, _ = input_statistics.production_moments(cell, lam_e, lam_i, w)
    unit = (
        2.0 * (cell.E_e - mu) * (cell.E_i - mu) * (cell.Q_e * cell.tau_e / g0)
        * (cell.Q_i * cell.tau_i / g0) / (2.0 * (cell.tau_e + tau_m))
    )  # fmt: skip
    expected = (0.8 - 1.0) * sigma**2 / unit
    assert np.allclose(cal.probe_pair_rate(cell, lam_e, lam_i, w, 0.8), expected, rtol=1e-6)
    assert np.all(expected > 0)


def test_assessment_points_are_reserved_first():
    rng = np.random.default_rng(0)
    points = rng.random((200, 3)) * [1.0, 3.0, 160.0]  # f_e, f_i (Hz) and W (pA) of 200 neurons
    run_of = np.repeat(np.arange(8), 25)
    states = np.array([points[run_of == r].mean(axis=0) for r in range(8)])

    def choose(train):  # 16 of the training points are the 8 states and the neurons next to them
        counts = {"assessment": 10, "validation": 10, "train": train}
        return cal.choose_operating_points(points, run_of, states, counts, 5, "RS")

    few, more = choose(16 + 20), choose(16 + 60)
    assert np.array_equal(few["assessment"], more["assessment"])  # whatever is fitted later
    assert np.array_equal(few["validation"], more["validation"])
    assert np.array_equal(few["train"], more["train"][:28])
    used = np.concatenate(list(more.values()))
    assert np.unique(used).size == used.size == 88
    # every run gives the free neuron nearest to its mean input, in the declared scales
    free = ~np.isin(np.arange(200), np.concatenate([more["assessment"], more["validation"]]))
    z, centres = points / [0.25, 0.75, 40.0], states / [0.25, 0.75, 40.0]
    distance = np.sum((z - centres[run_of]) ** 2, axis=1)
    for r, chosen in enumerate(more["train"][:8]):
        assert run_of[chosen] == r
        assert distance[chosen] == distance[free & (run_of == r)].min()
    # each spread point is the free neuron farthest from the points chosen before it
    covered, gaps = [*centres, *z[more["train"][:8]]], []
    for chosen in more["train"][8:]:
        gaps.append(min(float(np.sum((z[chosen] - c) ** 2)) for c in covered))
        covered.append(z[chosen])
    assert all(a >= b for a, b in itertools.pairwise(gaps))
    with pytest.raises(cal.CalibrationError, match="only 200"):
        choose(16 + 180)


# ---------------------------------------------------------------------------------------- #
# Steps 2 to 4 on fabricated network observations
# ---------------------------------------------------------------------------------------- #


def fabricated_networks(plan):
    """Observations of runs whose neurons receive the generator's own law (no simulator)."""
    lo, hi = plan.window_ticks
    out = []
    for spec in plan.network_runs():
        rng = network.stream("stochastic", spec["trial_seed"], "fabricated")
        u_e = spec["u_E"]
        nu_e, nu_i = 3.0 + u_e, 8.0 + 3.0 * u_e
        targets = {}
        for p in cal.POPULATIONS:
            parts = []
            for _ in range(plan.targets_per_population):
                rec_e, rec_i = (
                    400 * nu_e * rng.uniform(0.85, 1.2),
                    100 * nu_i * rng.uniform(0.85, 1.2),
                )
                row = {
                    **LAW, "lambda_rec_e": rec_e, "lambda_rec_i": rec_i,
                    "lambda_ext_e": 400 * u_e, "lambda_ext_i": 100 * spec["u_I"],
                    "c": (0.45 - 0.05 * u_e) * min(rec_e, rec_i), "ren_rate_hz": 1.5 * nu_i,
                }  # fmt: skip
                w_pa = rng.uniform(0.0, 15.0) if p == "E" else 0.0
                parts.append(observed(row, 1, hi - lo, rng, w_pa))
            targets[p] = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
            targets[p]["index"] = np.arange(plan.targets_per_population)
        quarters = {}
        for p, n, cv2 in (("E", 2000, 0.1 * nu_e**1.2), ("I", 500, 0.3 * nu_e**0.4)):
            nu = nu_e if p == "E" else nu_i
            rates = rng.gamma(1.0 / cv2, nu * cv2, n)
            quarters[p] = rng.poisson(rates[None, :] * plan.window_s / 4.0, (4, n))
        state = {"nu_E": nu_e, "nu_I": nu_i, "W_pa": 5.0 * nu_e}
        out.append({**spec, "state": state, "targets": targets, "quarter_counts": quarters})
    return out


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    plan = cal.plan(
        **{**SMALL, "workers": 2}, targets_per_population=10, run_s=1.2, window_s=1.2,
        cell_settle_s=0.2, cell_window_s=1.0,
    )  # fmt: skip
    statistics = cal.estimate_input_statistics(plan, fabricated_networks(plan), progress=None)
    cells = cal.measure_controlled_cells(plan, statistics, progress=None)
    out = tmp_path_factory.mktemp("calibration")
    saved = cal.fit_models(plan, statistics, cells, out_dir=out, progress=None)
    return plan, statistics, cells, saved


def test_statistics_of_fabricated_runs(pipeline):
    _, statistics, _, _ = pipeline
    for p in cal.POPULATIONS:
        assert statistics["delay"][p]["status"] == "resolved_positive"
        d = statistics["delay"][p]  # 10 neurons x 1.2 s per run: a coarse estimate of 0.7 ms
        assert abs(d["mean_ms"] - 0.7) < 4 * d["se_ms"] + 0.1 and 5 <= d["delay_ticks"] <= 9
        assert statistics["slow_time"][p]["tau_c_s"] == pytest.approx(2.2e-3, rel=0.5)
        rho = np.array([pt["rho"] for pt in statistics["points"][p]])
        truth = np.array([0.45 - 0.05 * pt["u_E"] for pt in statistics["points"][p]])
        assert np.abs(rho - truth).max() < 0.08
        assert all(pt["kind"] == "stationary" for pt in statistics["points"][p])
    assert statistics["map_outputs"] == ["rho", "a_e"]
    assert statistics["map_report"]["w_feature"]["allowed"] is False  # W follows nu_E here
    assert statistics["renewal"]["h"] == pytest.approx(1.5, rel=0.25)
    assert statistics["dispersion"]["E"]["c"] == pytest.approx(1.2, abs=0.5)
    assert "Step 2" in cal.describe_statistics(statistics)


def test_cells_table_and_reserved_roles(pipeline):
    plan, statistics, cells, _ = pipeline
    assert cells["rate"].size == 360 and set(cells["law"]) == set(cal.LAWS)
    anchors = plan.anchors()
    runs = {r["name"]: r for r in statistics["runs"]}
    for cell_type in ("RS", "FS"):
        mine = cells["cell_type"] == cell_type
        counts = {r: int(np.sum(mine & (cells["role"] == r))) // len(cal.LAWS) for r in cal.ROLES}
        assert counts == {role: anchors[role] for role in cal.ROLES}
        # every network state is a training point, with an observed neuron of its run beside it
        one_law = mine & (cells["law"] == "independent")
        states = one_law & (cells["source"] == "network state")
        assert np.all(cells["role"][states] == "train")
        assert sorted(cells["run"][states]) == sorted(runs)
        for name, f_e in zip(cells["run"][states], cells["f_e"][states], strict=True):
            assert f_e == pytest.approx(runs[name]["state"]["nu_E"] + runs[name]["u_E"])
        near = one_law & (cells["source"] == "neuron") & (cells["role"] == "train")
        assert set(cells["run"][near]) == set(runs)
    done = cells["status"] == "measured"
    assert np.all(np.isfinite(cells["rate"][done])) and np.all(np.isnan(cells["rate"][~done]))
    assert np.all(cells["reason"][~done] != "")  # a skipped condition says why
    regular = cells["law"] == "network_regular"
    assert np.all(cells["ren_rate_hz"][regular] > 0) and np.all(cells["ren_rate_hz"][~regular] == 0)
    total = cells["lambda_rec_e"] + cells["lambda_ext_e"]
    assert np.allclose(total, 400 * cells["f_e"])
    # the design is a function of the plan and the statistics alone
    again = cal.design_conditions(plan, statistics)
    assert [r["condition"] for r in again] == list(cells["condition"])


def test_worker_count_does_not_change_the_cells(pipeline):
    plan, statistics, cells, _ = pipeline
    serial = cal.measure_controlled_cells(replace(plan, workers=1), statistics, progress=None)
    for key in ("condition", "status", "rate", "se", "spikes"):
        assert np.array_equal(serial[key], cells[key], equal_nan=key in ("rate", "se")), key


def test_saved_models_reload_and_predict(pipeline):
    plan, statistics, cells, saved = pipeline
    assert {p.name for p in saved["dir"].iterdir()} == {
        "model_G.json", "model_J.json", "input_statistics.json", "controlled_cells.npz",
    }  # fmt: skip
    g = input_statistics.load_model(
        "G", plan.circuit, checkpoint=saved["G"], map_regime=cal.MAP_REGIME
    )
    j = joint_response.load_model(plan.circuit, checkpoint=saved["J"])
    record = json.loads(saved["J"].read_text(encoding="utf-8"))
    assert record["candidate"]["predictor"]["h"] == statistics["renewal"]["h"]
    assert record["maps"]["E"]["delay_ticks"] == statistics["delay"]["E"]["delay_ticks"]
    assert j.alpha == {"RS": 1.0, "FS": 1.0} and g.maps["E"].tau_c_s == j.maps["E"].tau_c_s
    # a prefactor of G that stops at its bound is said to the reader and kept in the record
    g_record = json.loads(saved["G"].read_text(encoding="utf-8"))
    at_bound = [k for k, fit in g_record["tf"].items() if fit["training"]["alpha_at_bound"]]
    assert g_record["notes"] == saved["notes"] and len(saved["notes"]) == len(at_bound)
    predictions = cal.heldout_predictions(cells, g, j)
    for cell_type, t in predictions.items():
        assert t["G_measured"].size == plan.anchors()["assessment"], cell_type
        assert np.all(np.isfinite(t["G_predicted"])) and np.all(np.isfinite(t["J_predicted"]))
    table = cal.heldout_table(cells, g, j)
    assert "RS, all 7 held-out points" in table and "FS, all 7 held-out points" in table
    # the saved models answer at a network state of the training runs
    run = statistics["runs"][0]
    state = (run["state"]["nu_E"], run["state"]["nu_I"], run["u_E"], run["u_I"])
    assert np.isfinite(g.evaluate("E", *state, run["state"]["W_pa"])["rate"]).all()
    assert np.isfinite(j.evaluate("I", *state)["rate"]).all()
    reloaded = data.load_npz(saved["dir"] / "controlled_cells.npz")
    assert np.array_equal(reloaded["rate"], cells["rate"], equal_nan=True)


def test_fits_never_read_the_assessment_points(pipeline):
    plan, statistics, cells, saved = pipeline
    changed = {k: v.copy() for k, v in cells.items()}
    changed["rate"][cells["role"] == "assessment"] = 999.0
    refit = cal.fit_models(plan, statistics, changed, out_dir=saved["dir"] / "refit", progress=None)
    assert (
        json.loads(refit["G"].read_text("utf-8"))["tf"]
        == json.loads(saved["G"].read_text("utf-8"))["tf"]
    )
    assert refit["fits"]["J"] == saved["fits"]["J"]


def test_silent_cells_are_explained():
    with pytest.raises(cal.CalibrationError, match="silent at most operating points"):
        cal._enough_firing(np.zeros(30, dtype=bool), "RS", "G")


# ---------------------------------------------------------------------------------------- #
# The notebook cell and the simulator
# ---------------------------------------------------------------------------------------- #


def test_notebook_cell_is_light_when_switched_off():
    root = data.root()
    nb = json.loads((root / "notebooks/01_transfer_function_basics.ipynb").read_text("utf-8"))
    source = "".join(nb["cells"][-1]["source"])
    assert nb["cells"][-1]["cell_type"] == "code" and nb["cells"][-2]["cell_type"] == "markdown"
    assert "RUN_CALIBRATION = False" in source
    before = sorted(p.name for p in (root / "results" / "runs").glob("calibration-*"))
    script = (
        "import multiprocessing\n"
        "import sys\n"
        f"sys.path.insert(0, {str(root / 'src')!r})\n"
        "from sciml_mf1 import circuit, data\n"  # what the notebook's first cells provide
        f"exec(compile({source!r}, 'cell', 'exec'))\n"
        "preset = calibration.plan(circuit=circuit.b10(), **calibration.TEACHING_PRESET)\n"
        "assert plan == preset, 'the notebook cell and TEACHING_PRESET differ'\n"
        "assert 'brian2' not in sys.modules and 'concurrent.futures.process' not in sys.modules\n"
        "assert not multiprocessing.active_children()\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "Planned calibration of G and J" in done.stdout
    assert sorted(p.name for p in (root / "results" / "runs").glob("calibration-*")) == before


def test_tiny_network_is_observed_exactly_on_one_and_two_workers():
    pytest.importorskip("brian2")
    tiny = replace(CIRCUIT, n_exc=240, n_inh=60, p=0.2, k_e=48, k_i=12)
    plan = cal.Plan(
        circuit=tiny, seed=5, workers=2, graphs=1, drive_histories=((20.0, 1.0), (30.0, 0.0)),
        trials=1, conditions_per_cell_type=100, realizations_per_condition=2,
        targets_per_population=6, run_s=0.5, window_s=0.4,
    )  # fmt: skip
    # 48 afferents instead of 400: the external rate per source is raised accordingly
    parallel = cal.simulate_training_networks(plan, progress=None)
    serial = cal.simulate_training_networks(replace(plan, workers=1), progress=None)
    for a, b in zip(parallel, serial, strict=True):
        assert a["name"] == b["name"] and a["state"] == b["state"]
        for p in cal.POPULATIONS:
            assert np.array_equal(a["quarter_counts"][p], b["quarter_counts"][p])
            assert all(
                np.array_equal(a["targets"][p][k], b["targets"][p][k]) for k in a["targets"][p]
            )
    # against a direct simulation of the first run
    spec = plan.network_runs()[0]
    targets = cal.sample_targets(tiny, spec["graph_seed"], 6)
    run = network.simulate(
        tiny, drives.constant_drive(spec["u_E"], spec["u_I"]), graph_seed=spec["graph_seed"],
        trial_seed=spec["trial_seed"], initializer_seed=spec["initializer_seed"], t_end=0.5,
        record_units={"E": targets["E"]}, record_unit_variables=("w",),
    )  # fmt: skip
    lo, hi = plan.window_ticks
    first = parallel[0]
    for p in cal.POPULATIONS:
        counts = network.recurrent_target_counts(run, p, targets[p])
        assert np.allclose(
            first["targets"][p]["lam_rec_e"], counts["Ge"][:, lo:hi].mean(axis=1) / DT
        )
        ticks, _ = run.population_spikes(p)
        assert first["quarter_counts"][p].sum() == np.count_nonzero((ticks >= lo) & (ticks < hi))
    assert np.allclose(
        first["targets"]["E"]["w_pa"], run.unit_traces["w_E"][:, lo:hi].mean(axis=1) / 1e-12
    )
    assert first["state"]["nu_E"] == pytest.approx(
        first["quarter_counts"]["E"].sum() / (240 * 0.4), rel=1e-12
    )
    # a design whose network does not fire is refused with its reason
    quiet = replace(plan, workers=1, drive_histories=((0.2, 0.0),))
    with pytest.raises(cal.CalibrationError, match="silent in the measured window of g0-h0-k0"):
        cal.simulate_training_networks(quiet, progress=None)
