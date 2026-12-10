"""Checks of the learner-validation evidence of notebook 06 (bundled data, any BLAS setting)."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sciml_mf1 import data, learned  # noqa: E402
from sciml_mf1 import fit_network as fit  # noqa: E402
from sciml_mf1 import observation as obs  # noqa: E402
from sciml_mf1.drives import forecast_drive  # noqa: E402

CK = "results/checkpoints/network"


def load(name):
    p = data.path(f"data/learners/{name}")
    return data.load_npz(p) if name.endswith(".npz") else data.load_json(p)


def test_known_flow_counts():
    kf = load("known_flow.json")
    arr = kf["historical_gate"]["arrakis"]["arms"]
    assert len(arr) == 5 and all(v["seeds_passed"] == 0 for v in arr.values())
    reh = kf["historical_gate"]["rehearsal"]["verdicts"]
    assert all(v["passed_seeds"] == 0 for v in reh.values())
    fm = kf["task_matched"]["forecast_matched_pilot"]["fits"]
    assert sorted(f["fresh_passed"] for f in fm.values()) == [68, 131, 132, 132, 133, 133]
    assert not any(f["recovers"] for f in fm.values())
    bt = kf["task_matched"]["bank_recipe_teachers"]["teachers"]
    recovered = {t: sum(f["recovered"] for f in v["fits"].values()) for t, v in bt.items()}
    assert recovered == {"erfc": 3, "slow": 0, "slow_mlptf": 0, "tf_mlptf": 0}
    assert all(
        f["audit"]["inside"] == 72 and f["warm"]["inside"] == 48
        for f in bt["erfc"]["fits"].values()
    )
    mode = 0
    for f in bt["slow"]["fits"].values():
        r = np.array(
            [p["learner_projection"] / p["teacher_projection"] for p in f["slow_mode"]["pairs"]]
        )
        mode += int(np.sum((r >= 1 / 1.33) & (r <= 1.33)) >= 0.8 * r.size)
    assert mode == 2
    th = kf["task_matched"]["theta1_teacher_full_data"]
    assert th["nested_recovers"]["seeds_recovering"] == 3
    assert th["response_recovers"]["seeds_recovering"] == 2


def test_learning_curve_contrasts_reproduce_the_records():
    lc = load("learning_curves.json")
    si = lc["state_information_study"]
    graphs = sorted(set(lc["development"]["graph"]))

    def g(name):
        return np.array([si["models"][name]["per_graph"][str(k)] for k in graphs])

    for axis, fam, tier in (
        ("graphs", "mlptf", "g6"),
        ("graphs", "mlptf", "g12"),
        ("histories", "mlptf", "h8"),
        ("trials", "mlptf", "t8"),
    ):
        d = np.mean(
            [
                g(f"main-{fam}-h16-1s-s{s}") - g(f"{tier}-{fam}-h16-1s-s{s}")
                for s in (141001, 141002, 141003)
            ],
            axis=0,
        )
        t = obs.t_interval(d)
        rec = si["curve_contrasts_recorded"][f"{axis}: {fam}: full minus {tier}"]["planned"]
        assert abs(t["mean"] - rec["mean"]) < 1e-15
        assert (
            abs(t["low"] - rec["interval"][0]) < 1e-15
            and abs(t["high"] - rec["interval"][1]) < 1e-15
        )
    # the repeat contrast of MF1-MLP-TF: small in both records, resolved only in the 1 s record
    d = np.mean(
        [
            g(f"main-mlptf-h16-1s-s{s}") - g(f"t8-mlptf-h16-1s-s{s}")
            for s in (141001, 141002, 141003)
        ],
        axis=0,
    )
    assert obs.t_interval(d)["high"] < 0
    pf = lc["direct_snn_study"]["per_future"]
    dev = np.array(lc["development"]["graph"])
    d = []
    for s in (141001, 141002, 141003):
        a, b = (
            np.array(pf[f"curve-mlptf-h16-main_t8-r6-s{s}"]["common"]),
            np.array(pf[f"main-mlptf-h16-r6-s{s}"]["common"]),
        )
        d.append([b[dev == k].mean() - a[dev == k].mean() for k in graphs])
    t = obs.t_interval(np.mean(d, axis=0))
    rec = lc["direct_snn_study"]["recorded_learning_curves"]["response"]["tiers"]["main_t8"][
        "minus_full_fit"
    ]
    assert abs(t["mean"] + rec["mean"]) < 1e-15 and t["low"] < 0 < t["high"]


def test_two_layers_are_worse_with_lm_at_the_pilot_budget():
    ar = load("architecture.json")
    g = np.array(ar["graph"])
    for fam in ("x1mlp", "mlptf"):
        a = np.array(ar["fits"][f"pilot-{fam}-h32x32-r6-s141001"]["dev_per_future"])
        b = np.array(ar["fits"][f"pilot-{fam}-h16-r6-s141001"]["dev_per_future"])
        t = obs.t_interval([(a - b)[g == k].mean() for k in sorted(set(g.tolist()))])
        assert t["low"] > 0
    assert ar["fits"]["grad-x1mlp-h32x32-r6-s141001"]["status"].startswith("not started")
    assert ar["fits"]["gradpilot-x1mlp-h32x32-r6-s141001"]["status"].startswith("unfinished")


def test_changed_start_bank_rule():
    ev = load("start_bank.json")["changed_start"]["evaluated"]
    ref = float(np.mean([ev[f"mlptf-s{s}"]["selection_loss"] for s in (141001, 141002, 141003)]))
    fits = sorted({k.split(":")[0] for k in ev if k.startswith("slow-")})
    choice = fit.choose_bank(
        {k: v for k, v in ev.items() if k.startswith("slow-")}, fits, ref, 0.0005
    )
    assert choice["successes"] == 6 and choice["starts"] == 8
    assert (choice["candidate"], choice["candidate_end"]) == ("slow-x1mlp-h16-1s-s142111", "h4s")
    assert [round(v, 2) for v in choice["success_interval_90"]] == [0.40, 0.95]


def test_recursive_tree_scores():
    tz, tj = load("trees.npz"), load("trees.json")
    for key, value in (("trees_d3_n400", 0.00429), ("step_mlp", 0.00568)):
        loss = obs.common_loss(tz[key], tz["target"]).mean()
        assert abs(loss - tj["recursive"][key]["regimes"]["loss"]["common"]) < 1e-15
        assert round(loss, 5) == value
    assert round(float(tz["loss_mf1erfc"].mean()), 5) == 0.00358
    one = {k: round(v["mean"]["common"], 5) for k, v in tj["one_step"].items()}
    assert (one["persistence"], one["trees_d3_n400"], one["step_mlp"]) == (
        0.00381,
        0.00232,
        0.00190,
    )


def _paired(series, graph, history, probe, a, b, offset=0):
    out = []
    for g in sorted(set(graph.tolist())):
        i = np.flatnonzero((graph == g) & (history == probe))[0]
        j = np.flatnonzero((graph == g) & (history == "probe_constant"))[0]
        out.append(
            series[i, a - offset : b - offset, 0].mean()
            - series[j, a - offset : b - offset, 0].mean()
        )
    return np.array(out)


def test_first_bin_of_the_excitatory_share_probe():
    ft, fz = load("fast_transients.json"), load("fast_transients.npz")
    graph, history = np.array(ft["probes"]["graph"]), np.array(ft["probes"]["history"])
    w0 = ft["probes"]["snn_window_bins"][0]
    rec = ft["probes"]["recorded_first_bin"]["tfr_exc"]
    snn = _paired(fz["snn_mean"], graph, history, "tfr_exc", 500, 501, w0)
    assert abs(snn.mean() - rec["snn_change_E_mean"]) < 1e-12 and round(snn.mean(), 3) == -0.011
    keep = np.isin(history, ("tfr_exc", "probe_constant"))
    x1 = learned.load_checkpoint(data.path(f"{CK}/x1mlp-s142103-h4s+1.json"))
    run = learned.forecast(x1, fz["x0_1s"][keep], fz["drive"][keep][:, :5100])
    model = _paired(run["bins"], graph[keep], history[keep], "tfr_exc", 500, 501)
    assert abs(model.mean() - rec["model_change_E_mean"]["candidate"]) < 1e-9
    assert round(model.mean(), 3) == -0.161


def test_priming_residual_beyond_the_forwarded_start():
    pairs = load("fast_transients.json")["priming"]["N10000"]["pairs"]
    res = [g["residual_after_mf1_x1_part"]["first_bin"][0] for g in pairs["cov_eprime"]["graphs"]]
    t = obs.t_interval(res)
    s = pairs["cov_eprime"]["summary"]["residual_first_bin"]
    assert abs(t["mean"] - s["mean"][0]) < 1e-12 and abs(t["low"] - s["low"][0]) < 1e-12
    assert round(t["mean"], 2) == -0.37


def test_fit_code_on_a_known_answer_is_portable():
    """Objective, exact gradient and LM on a known answer, without an absolute end threshold."""
    info = data.load_json(data.path("data/figure_cases/d06_cases.json"))
    g111 = data.load_npz(data.path("data/figure_cases/fig2_graph111.npz"))
    cases = [(c["graph"], c["history"]) for c in info["cases"]]
    drives = [
        forecast_drive({"name": cases[i][1], **info["histories"][cases[i][1]]})
        for i in itertools.islice(g111["history_index"], 3)
    ]
    teacher = learned.load_checkpoint(data.path(f"{CK}/mlptf-s141001.json"))
    panel = fit.teacher_panel(teacher, g111["x0_1s"][:3], drives)
    problem = fit.compile_problem(panel["x0"], panel["drive"], panel["bins"], 60)
    objective = fit.RolloutObjective(teacher.field, problem)
    assert objective.cost(teacher.theta)["cost"] < 1e-20
    rng = np.random.default_rng(1)
    theta0 = teacher.theta * (1 + 0.02 * rng.normal(size=teacher.theta.size))
    c, g, _a = objective.normal(theta0)
    v = rng.normal(size=theta0.size)
    v /= np.linalg.norm(v)
    eps = 1e-6
    fd = (objective.cost(theta0 + eps * v)["cost"] - objective.cost(theta0 - eps * v)["cost"]) / (
        2 * eps
    )
    assert abs(fd - g @ v) < 1e-5 * abs(fd)
    out = fit.fit_lm(objective, theta0, max_iter=6)
    assert out["cost"] < c["cost"]


@pytest.mark.parametrize(
    "name", ["known_flow.json", "learning_curves.json", "fast_transients.json"]
)
def test_bundled_json_is_standard(name):
    import json

    def refuse(literal):
        raise AssertionError(f"non-standard JSON literal {literal}")

    json.loads(
        data.path(f"data/learners/{name}").read_text(encoding="utf-8"), parse_constant=refuse
    )
