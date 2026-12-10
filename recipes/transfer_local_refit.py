"""Recipe: refit the 20 erfc threshold coefficients locally at a changed physiological setting.

    python recipes/transfer_local_refit.py --quick                     (a few minutes)
    python recipes/transfer_local_refit.py --full --condition bE0      (hours per start, see below)
    python recipes/transfer_local_refit.py --full --condition tauE6p0 --start theta1

The retained control of the transfer study (declared before any refit simulation; records in
``results/checkpoints/transfer/``): at ``b_E = 0 pA`` and at ``tau_e = 6 ms`` the frozen b10
fit theta_1 was valid on every case and inaccurate, so the same 20 corrections were refitted
there with the theta_1 recipe.

* model: the cellular quadratic threshold on the *condition's* cells (changed tau in the
  voltage moments, the condition's b_E in the W equation); 20 corrections bounded to +-2 mV;
  rate prefactors frozen;
* training data: four separate graphs (237-240) x four histories, means of 12 trials on
  5 ms bins, simulated at that setting; each graph's futures start from its past-only start
  (rates over [5, 6) s, W at the 6 s edge);
* forecast: strict MF1, RK4 at 0.125 ms, T = 5 ms; a stopped forecast is charged a residual of
  10 for each missing bin and channel;
* loss: scaled squared error over [0.2, 4) s with the three frozen channel scales, graphs
  weighted equally;
* optimizer: SciPy bounded ``trf`` with forward-difference Jacobians, at most 100 evaluations,
  from two declared starts (the zero correction and theta_1); the fit with the lower final
  *training* objective is kept. Recorded cost: 0.4 to 1.6 hours per start on one cluster node
  (574 to 2,136 coefficient sets forecast on the 16 cases). On the laptop used to build this
  companion a 4 s strict forecast took about 1.3 s while other jobs ran, which puts one start
  at roughly 3 to 12 hours; ``--quick`` prints the rate measured on your machine.
* assessment: the 48 cases of graphs 225-236, never used for fitting.

The fit runs through :mod:`sciml_mf1.fit_network` (``Theta1Objective``, ``refine_theta1``),
the same implementation as the b10 fit of theta_1. ``--quick`` first checks that this
objective reproduces the stored training objective of the retained fit, then runs the same
optimizer for three evaluations on one training graph. ``--full`` repeats the retained recipe.
Results go to a fresh ``results/runs/transfer_local_refit-<time>/``; nothing bundled changes.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import transfer_common as tc
from sciml_mf1 import fit_network
from transfer_common import circuit, data, obs, tf

BOUND_V = 0.002
MAX_EVALUATIONS = 100


def objective_for(side: dict, cond: str, graphs: list[int] | None = None):
    """The training objective of one condition (optionally on a subset of its graphs)."""
    tr = tc.refit_training(side, cond)
    keep = np.ones(len(tr["graphs"]), bool) if graphs is None else np.isin(tr["graphs"], graphs)
    cell_record, _theta1 = tc.frozen_quadratic()
    base = tf.load_response(cell_record, circuit.condition(cond))
    objective = fit_network.Theta1Objective(
        base,
        tr["x0"][keep],
        tr["targets"][keep],
        [d for d, k in zip(tr["definitions"], keep, strict=True) if k],
        tr["graphs"][keep],
        bound_v=BOUND_V,
    )
    return objective, tr


def assess(side: dict, table: dict, cond: str, thetas: dict[str, np.ndarray]) -> dict:
    """Loss of several coefficient sets on the 48 assessment cases of ``cond``."""
    tr = tc.refit_training(side, cond)
    circ = circuit.condition(cond)
    drv = tc.case_drives(side)
    rows = [
        (name, th, tr["assessment_x0"][i], drv[i], circ.b_e)
        for name, th in thetas.items()
        for i in range(len(drv))
    ]
    run = tc.strict_quadratic(circ, rows)
    graph = np.array([c["graph"] for c in side["cases"]])
    out = {}
    for name, (bins, valid_bins) in run.items():
        ok = valid_bins == obs.N_BINS
        loss = np.full(len(ok), np.nan)
        loss[ok] = obs.common_loss(bins[ok], tr["assessment_snn_mean"][ok])
        out[name] = {"valid": ok, "loss": loss}
    if "frozen" in out and "refit" in out:
        both = out["frozen"]["valid"] & out["refit"]["valid"]
        out["refit minus frozen"] = tc.contrast_on_common(
            out["refit"]["loss"], out["frozen"]["loss"], both, graph
        )
    return out


def quick(side: dict, table: dict) -> dict:
    cond = "tauE6p0"
    meta = side["refits"][cond]
    _cell, theta1 = tc.frozen_quadratic()
    print(f"[1/3] the stored training objective of the retained fit at {cond}")
    objective, _tr = objective_for(side, cond)
    clock = time.perf_counter()
    stored = meta["fits"]["theta1"]
    got = objective.loss(np.array(stored["theta_V"]))
    print(
        f"      recomputed {got:.12f} | stored {stored['objective_final']:.12f}"
        f" | difference {got - stored['objective_final']:.1e}"
        f"  ({time.perf_counter() - clock:.0f} s)"
    )
    assert abs(got - stored["objective_final"]) < 1e-10

    print("[2/3] three optimizer evaluations on one training graph (237), start theta_1")
    small, _tr = objective_for(side, cond, graphs=[237])
    clock = time.perf_counter()
    f0 = small.loss(theta1)
    theta, report = fit_network.refine_theta1(small, theta1, max_iterations=3)
    f1 = small.loss(theta)
    wall = time.perf_counter() - clock
    sets = report["batched_rollouts"]  # coefficient sets forecast (Jacobian columns included)
    per_forecast = wall / max(1, sets * small.n_cases)
    print(
        f"      objective {f0:.5f} -> {f1:.5f} in {wall:.0f} s ({sets} coefficient sets forecast"
        f" on {small.n_cases} cases); largest correction {np.abs(theta).max() * 1e3:.2f} mV"
    )
    assert f1 < f0

    print("[3/3] the 48 assessment cases: frozen theta_1, the retained refit, this short refit")
    res = assess(
        side,
        table,
        cond,
        {"frozen": theta1, "refit": np.array(meta["record"]["theta_V"]), "quick": theta},
    )
    for name in ("frozen", "refit", "quick"):
        print(
            f"      {name:7s} valid {int(res[name]['valid'].sum()):2d}/48, mean loss"
            f" {np.nanmean(res[name]['loss']):.4f}"
        )
    d = res["refit minus frozen"]
    print(
        f"      retained refit minus frozen: {d['mean']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]"
        f" (stored {meta['record']['loss_refit_minus_frozen']['mean']:+.4f})"
    )
    assert abs(np.nanmean(res["refit"]["loss"]) - meta["record"]["loss_mean"]["refit"]) < 1e-10
    n_zero, n_th = meta["fits"]["zero"]["evaluations"], meta["fits"]["theta1"]["evaluations"]
    print(
        f"\nFull recipe: 16 training cases, at most {MAX_EVALUATIONS} optimizer steps per start."
        f"\nThe retained fits forecast {n_zero} and {n_th} coefficient sets on the 16 cases"
        f" ({meta['fits']['zero']['wall_s'] / 3600:.1f} h and"
        f" {meta['fits']['theta1']['wall_s'] / 3600:.1f} h on one cluster node)."
        f"\nAt this machine's rate ({per_forecast:.2f} s per 4 s forecast) that is about"
        f" {n_zero * 16 * per_forecast / 3600:.1f} h and {n_th * 16 * per_forecast / 3600:.1f} h."
    )
    return {
        "mode": "quick",
        "condition": cond,
        "stored_objective_check": {"recomputed": got, "stored": stored["objective_final"]},
        "one_graph_fit": {
            "objective_start": f0,
            "objective_final": f1,
            "theta_V": theta.tolist(),
            "report": report,
        },
        "assessment_mean_loss": {
            k: float(np.nanmean(res[k]["loss"])) for k in ("frozen", "refit", "quick")
        },
    }


def full(side: dict, table: dict, cond: str, starts: list[str]) -> dict:
    meta = side["refits"][cond]
    _cell, theta1 = tc.frozen_quadratic()
    start_values = {"zero": np.zeros(20), "theta1": theta1}
    objective, _tr = objective_for(side, cond)
    fits = {}
    for start in starts:
        clock = time.perf_counter()
        f0 = objective.loss(start_values[start])
        print(
            f"start {start}: training objective {f0:.6f};"
            f" refining (up to {MAX_EVALUATIONS} evaluations) ...",
            flush=True,
        )
        theta, report = fit_network.refine_theta1(
            objective, start_values[start], max_iterations=MAX_EVALUATIONS
        )
        stored = meta["fits"][start]
        fits[start] = {
            "theta0_V": start_values[start].tolist(),
            "theta_V": theta.tolist(),
            "objective_start": f0,
            "objective_final": objective.loss(theta),
            "at_bound": int(np.sum(np.abs(theta) >= BOUND_V - 1e-12)),
            "report": report,
            "wall_s": time.perf_counter() - clock,
            "retained": {
                "objective_final": stored["objective_final"],
                "max_abs_coefficient_difference_mV": float(
                    np.abs(theta - np.array(stored["theta_V"])).max() * 1e3
                ),
            },
        }
        print(
            f"   -> {fits[start]['objective_final']:.6f}"
            f" (retained {stored['objective_final']:.6f}) in {fits[start]['wall_s'] / 60:.0f} min;"
            " largest coefficient difference from the retained fit"
            f" {fits[start]['retained']['max_abs_coefficient_difference_mV']:.2e} mV"
        )
    selected = min(fits, key=lambda s: fits[s]["objective_final"])
    res = assess(
        side, table, cond, {"frozen": theta1, "refit": np.array(fits[selected]["theta_V"])}
    )
    d = res["refit minus frozen"]
    rec = meta["record"]
    print(f"selected start: {selected} (retained: {rec['selected_fit']['start']})")
    print(
        f"assessment: frozen {np.nanmean(res['frozen']['loss']):.4f}"
        f" -> refit {np.nanmean(res['refit']['loss']):.4f}"
        f" (retained {rec['loss_mean']['frozen']:.4f} -> {rec['loss_mean']['refit']:.4f});"
        f" refit - frozen {d['mean']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]"
    )
    return {
        "mode": "full",
        "condition": cond,
        "fits": fits,
        "selected": selected,
        "selection_rule": "lowest training objective among the declared starts",
        "assessment": {
            "frozen_mean_loss": float(np.nanmean(res["frozen"]["loss"])),
            "refit_mean_loss": float(np.nanmean(res["refit"]["loss"])),
            "refit_minus_frozen": d,
            "valid": {k: int(res[k]["valid"].sum()) for k in ("frozen", "refit")},
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="bounded check, a few minutes")
    mode.add_argument("--full", action="store_true", help="repeat the retained refit")
    parser.add_argument("--condition", choices=("bE0", "tauE6p0"), default="bE0")
    parser.add_argument("--start", choices=("zero", "theta1", "both"), default="both")
    args = parser.parse_args()
    side, table = tc.load_table()
    if args.quick:
        result = quick(side, table)
    else:
        starts = ["zero", "theta1"] if args.start == "both" else [args.start]
        print(
            f"Full local refit at {args.condition}, starts {starts}: expect several hours per"
            " start on a laptop (one process)."
        )
        result = full(side, table, args.condition, starts)
    out = data.new_run_dir("transfer_local_refit")
    data.write_json(out / "fit.json", result)
    print("written:", (out / "fit.json").relative_to(data.root()).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
