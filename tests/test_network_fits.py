"""Checks of the network-fitted models, their scorer and their fitters (bundled data only)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sciml_mf1 import circuit, data, learned, mf1  # noqa: E402
from sciml_mf1 import fit_network as fit  # noqa: E402
from sciml_mf1 import observation as obs  # noqa: E402
from sciml_mf1 import transfer_functions as tf  # noqa: E402
from sciml_mf1.drives import forecast_drive  # noqa: E402

CK = "results/checkpoints/network"
X1_SHA = "9cfa077f0551c6b1d50885d9075604d6daa22504bebd5165567e6232605408a7"


@pytest.fixture(scope="module")
def info():
    return data.load_json(data.path("data/figure_cases/d06_cases.json"))


@pytest.fixture(scope="module")
def per_case():
    return data.load_npz(data.path("data/figure_cases/d06_per_case.npz"))


@pytest.fixture(scope="module")
def g111():
    return data.load_npz(data.path("data/figure_cases/fig2_graph111.npz"))


def _drives(info, g111):
    cases = [(c["graph"], c["history"]) for c in info["cases"]]
    return [
        forecast_drive({"name": cases[i][1], **info["histories"][cases[i][1]]})
        for i in g111["history_index"]
    ]


def test_checkpoints_verify_and_candidate_is_the_frozen_one():
    x1 = learned.load_checkpoint(data.path(f"{CK}/x1mlp-s142103-h4s+1.json"))
    assert x1.record["content_sha256"] == X1_SHA
    assert x1.field.n_params == 357
    for seed in (141001, 141002, 141003):
        m = learned.load_checkpoint(data.path(f"{CK}/mlptf-s{seed}.json"))
        assert m.field.n_params == 146 and m.field.b == 10.0
    tampered = dict(x1.record)
    tampered["theta"] = [*tampered["theta"][:-1], 0.0]
    with pytest.raises(ValueError):
        learned.load_checkpoint(tampered)


def test_learned_forecasts_reproduce_the_retained_ones(info, g111):
    names = info["array_names"]
    u = learned.drive_steps(_drives(info, g111))
    for key in (*info["keys"]["primary"]["mlptf"], info["keys"]["primary"]["candidate"][0]):
        file = f"{key}.json" if key.startswith("mlptf") else "x1mlp-s142103-h4s+1.json"
        run = learned.forecast(learned.load_checkpoint(data.path(f"{CK}/{file}")), g111["x0_1s"], u)
        assert run["valid"].all()
        assert np.abs(run["bins"] - g111[f"pred/{names[key]}"]).max() < 1e-9


def test_theta1_forecast_and_offset_reproduce_the_retained_ones(info, g111):
    circ = circuit.b10()
    record = data.load_json(data.path(f"{CK}/theta1.json"))
    theta1 = tf.load_response(record, circ)
    drives = _drives(info, g111)[:1]
    bins, valid = mf1.rollout(theta1, g111["x0_1s"][:1], drives, b_e=circ.b_e, tau_w=circ.tau_w)
    assert valid[0] == 800
    assert np.abs(bins[0] - g111[f"pred/{info['array_names']['mf1erfc']}"][0]).max() < 1e-9
    stored = info["origin_offsets"]["111"]["offset"]
    shifted = g111[f"pred/{info['array_names']['adjusted']}"][0] - bins[0]
    assert np.abs(shifted - np.asarray(stored)).max() < 1e-9


def _families(info, per_case):
    names = info["array_names"]
    valid = {k: np.asarray(v, dtype=bool) for k, v in info["valid"].items()}
    loss = {k: per_case[f"loss/{names[k]}"] for k in valid}
    keys = {**info["keys"]["primary"], **info["keys"]["context"]}
    return {f: obs.family_loss(loss, valid, ks) for f, ks in keys.items()}, valid


def test_rows_match_the_sealed_scores(info, per_case):
    fam, _valid = _families(info, per_case)
    graphs = per_case["graph"]
    expected = {"mf1erfc": 0.004122, "mlptf": 0.003878, "candidate": 0.002672, "adjusted": 0.002763}
    for name, value in expected.items():
        row = obs.mean_over_graphs(fam[name][0], graphs)
        assert round(row, 6) == value
        assert abs(row - info["reference"]["rows"][name]) < 1e-12
    assert round(obs.mean_over_graphs(per_case["sampling"], graphs), 6) == 0.002512
    assert not fam["cell"][1].all() and info["reference"]["rows"]["cell"] is None
    counts = {f: int(v.sum()) for f, (_l, v) in fam.items()}
    assert (counts["th_nn"], counts["C"], counts["G"], counts["tvbsim"]) == (143, 87, 87, 144)


def test_contrasts_intervals_and_the_withheld_comparison(info, per_case):
    fam, _valid = _families(info, per_case)
    cases = [(c["graph"], c["history"]) for c in info["cases"]]
    for tier in ("primary", "secondary"):
        for a, b in info["contrasts"][tier]:
            c = obs.planned_contrast(fam[a][0], fam[b][0], fam[a][1], fam[b][1], cases, (a, b))
            ref = info["reference"]["contrasts"][f"{a} minus {b}"]
            assert c["verdict_withheld"] == ref["verdict_withheld"]
            if c["verdict_withheld"]:
                assert (a, b) == ("mf1erfc", "cell") and c["n_failing"] == 1
                assert c["failing_cases"][0]["graph"] == 146
                assert c["failing_cases"][0]["history"].endswith("step")
                assert c["failing_cases"][0]["invalid"] == ["cell"]
                assert c["descriptive"]["n_graphs"] == 23
            else:
                for k in ("mean", "low", "high"):
                    assert abs(c[k] - ref[k]) < 1e-12
                assert c["readings"] == ref["readings"]


def test_margin_readings():
    r = obs.readings(-0.000314, -0.000174, 0.0005)
    assert r["direction"].startswith("candidate lower") and r["equivalence"] == "established"
    assert obs.readings(-0.000314, -0.000174, 0.00025)["equivalence"] == "unresolved"
    assert obs.readings(-0.0018, -0.0006, 0.0005)["past_margin"].startswith("gain")
    assert obs.readings(-0.0001, 0.0002, 0.0005)["direction"] == "unresolved"


def test_no_nonstandard_json_literals_in_the_bundled_records():
    import json

    def refuse(literal):
        raise AssertionError(f"non-standard JSON literal {literal}")

    for name in ("d06_cases.json", "d06_exposed_assessment.json"):
        text = data.path(f"data/figure_cases/{name}").read_text(encoding="utf-8")
        json.loads(text, parse_constant=refuse)
    blocks = data.load_json(data.path("data/figure_cases/d06_cases.json"))["reference"]["blocks"]
    assert blocks["families"]["cell"]["loss"] is None
    assert blocks["families"]["cell"]["available"] is False


def _small_problem(model, info, g111, bins=60):
    panel = fit.teacher_panel(model, g111["x0_1s"][:3], _drives(info, g111)[:3])
    return fit.compile_problem(panel["x0"], panel["drive"], panel["bins"], bins)


@pytest.mark.parametrize(
    ("file", "bins"), [("mlptf-s141001.json", 60), ("x1mlp-s142103-h4s+1.json", 200)]
)
def test_objective_gradient_and_teacher_recovery(file, bins, info, g111):
    # An implementation check on a known answer, not the historical known-flow gate.
    # Horizon: on 0.3 s (60 bins) of three trajectories the X1 field's Gauss-Newton matrix is
    # near-singular (333 of its 357 eigenvalues below 1e-10 of the largest), so the trust-region
    # steps along those directions follow round-off and the ten-evaluation path depends on the
    # BLAS thread count (cost ratio 6e-5 with the default threads, 0.09 with one thread). On
    # 1 s (200 bins) the path agrees to five digits with 1, 2, 4 and the default OpenBLAS
    # threads (ratio 5.48e-4). MF1-MLP-TF keeps 0.3 s, where its path is thread-independent.
    teacher = learned.load_checkpoint(data.path(f"{CK}/{file}"))
    problem = _small_problem(teacher, info, g111, bins=bins)
    objective = fit.RolloutObjective(teacher.field, problem)
    assert objective.cost(teacher.theta)["cost"] < 1e-20
    rng = np.random.default_rng(1)
    theta0 = teacher.theta * (1 + 0.02 * rng.normal(size=teacher.theta.size))
    c, g, a = objective.normal(theta0)
    v = rng.normal(size=theta0.size)
    v /= np.linalg.norm(v)
    eps = 1e-6
    fd = (objective.cost(theta0 + eps * v)["cost"] - objective.cost(theta0 - eps * v)["cost"]) / (
        2 * eps
    )
    assert abs(fd - g @ v) < 1e-5 * max(abs(fd), 1e-12)
    assert np.allclose(a, a.T)
    out = fit.fit_lm(objective, theta0, max_iter=10)
    assert out["cost"] < 1e-2 * c["cost"]


def test_lm_guard_stops_cleanly_when_every_trial_step_fails():
    class Broken:
        def normal(self, theta):
            return {"cost": 1.0, "data": 1.0, "ridge": 0.0, "nonfinite": 0}, np.ones(3), np.eye(3)

        def cost(self, theta):
            return {"cost": float("nan"), "data": float("nan"), "ridge": 0.0, "nonfinite": 1}

    out = fit.fit_lm(Broken(), np.zeros(3), max_iter=2000)
    assert out["iterations"] == 0 and out["status"] in (0, -1)
    assert np.array_equal(out["theta"], np.zeros(3))


def test_seed_streams_and_declared_plan():
    a = fit.ml_stream(142103, fit.INIT_STREAM).normal(size=3)
    b = fit.ml_stream(142103, fit.INIT_STREAM).normal(size=3)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, fit.ml_stream(142104, fit.INIT_STREAM).normal(size=3))
    plan = fit.lm_plan()
    assert [s["label"] for s in plan] == ["h0.3s", "h0.5s", "h1s", "h2s", "h4s", "h4s+1", "h4s+2"]
    assert [s["budget"] for s in plan] == [60, 60, 80, 100, 200, 150, 150]
    records = data.load_json(data.path(f"{CK}/fit_records.json"))
    for key, family in (("mlptf-s141001", "response"), ("bank-x1mlp-h16-1s-s142103:h4s+1", "mlp")):
        spec = records[key]["spec"]
        mine = fit.default_spec(family, spec["ml_seed"])
        for k in ("hidden", "ridge", "objective", "field_recipe", "scale", "start_rule", "plan"):
            assert mine[k] == spec[k]


def test_bank_rule_reproduces_the_recorded_choice():
    bank = data.load_json(data.path("data/figure_cases/d06_exposed_assessment.json"))["bank"]
    evaluated = {}
    for name, r in bank["fits"].items():
        for end in r["ends_evaluated"]:
            evaluated[f"{name}:{end}"] = {
                "screen_passed": end in r["ends_passing_screen"],
                "selection_loss": bank["selection_loss_by_end"].get(f"{name}:{end}"),
            }
    choice = fit.choose_bank(
        evaluated, sorted(bank["fits"]), bank["reference_mlptf_selection_loss"], bank["margin"]
    )
    assert (choice["candidate"], choice["candidate_end"]) == (
        "bank-x1mlp-h16-1s-s142103",
        "h4s+1",
    )
    assert choice["successes"] == 4 and choice["starts"] == 8
    assert [round(v, 2) for v in choice["success_interval_90"]] == [0.19, 0.81]


def test_theta1_objective_is_the_loss_and_penalizes_a_stop(info, g111):
    circ = circuit.b10()
    record = data.load_json(data.path(f"{CK}/theta1.json"))
    cell = tf.QuadraticErfc.from_record(record["base"], circ)
    delta = np.concatenate([record["correction_V"]["RS"], record["correction_V"]["FS"]])
    cases = [(c["graph"], c["history"]) for c in info["cases"]]
    i = int(g111["history_index"][0])
    definition = [{"name": cases[i][1], **info["histories"][cases[i][1]]}]
    target = g111["trials"][:1].mean(axis=1)[:, :100]
    objective = fit.Theta1Objective(
        cell, g111["x0_1s"][:1], target, definition, [111], horizon=0.5, fit_window=(0.2, 0.5)
    )
    bins, valid = objective.rollouts(delta[None, :])
    assert valid[0, 0] == 100
    err = ((bins[0, 0, 40:100] - target[0, 40:100]) / np.asarray(obs.SCALES)) ** 2
    assert abs(objective.loss(delta) - err.sum(axis=1).mean()) < 1e-12
    # a correction far outside the calibrated range stops the forecast: failure residuals
    assert objective.loss(np.full(20, 0.05)) > 1.0
