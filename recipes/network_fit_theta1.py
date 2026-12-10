"""Recipe: refit the 20 erfc threshold coefficients to network trajectories (theta_1).

    python recipes/network_fit_theta1.py --quick        (a few minutes, bundled data)
    python recipes/network_fit_theta1.py --full --yes   (hours; the bundled training cohort)

The recorded recipe (bundle ``b10_arrakis_i06a_v1``, fit ``erfc-main-zero``; settings in
``results/checkpoints/network/fit_records.json`` under ``theta1``):

* parameters: a correction to the ten quadratic threshold coefficients of each cell type of
  the cellular quadratic, bounded to +-2 mV per coefficient; rate prefactors frozen;
* data: 24 training graphs x 12 histories (288 futures), means over 16 trials on 5 ms bins;
  every future starts from its graph's past-only start (trailing 20 ms count rates and the W
  edge at 6 s: the rule in force when this fit was made);
* forecast: strict MF1, RK4 at 0.125 ms, T = 5 ms; a stopped forecast is charged a failure
  residual of 10 on its missing bins;
* loss: scaled squared error over [0.2, 4) s with the three frozen channel scales, every
  graph equal, every future of a graph equal;
* optimizer: SciPy bounded ``trf`` with forward-difference Jacobians, at most 100
  evaluations, from the zero correction and from one perturbed start (0.2 mV Gaussian per
  coefficient, ML seed 141301, stream ``b10arr-erfc-start:main``); the lower final training
  objective is kept. Recorded cost of the selected start: 781 batched rollouts, 2.5 h on one
  cluster core (the perturbed start: 1.3 h).

``--quick`` exercises the same code on a known answer: the targets are theta_1's own forecasts
of four bundled histories over 1 s, the start is theta_1 plus a 0.05 mV perturbation, and the
fit must bring the objective back to (numerically) zero. ``--full`` repeats the recorded
recipe on the training cohort (trial means and starts in
``data/network_fits/training_panel.npz``, histories in ``data/cohorts/training.json``) and
writes to a fresh ``results/runs`` directory; nothing bundled is overwritten.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sciml_mf1 import circuit, data, mf1, observation  # noqa: E402
from sciml_mf1 import fit_network as fit  # noqa: E402
from sciml_mf1 import transfer_functions as tf  # noqa: E402
from sciml_mf1.drives import forecast_drive  # noqa: E402


def models():
    circ = circuit.b10()
    record = data.load_json(data.path("results/checkpoints/network/theta1.json"))
    theta1 = tf.QuadraticErfc.from_record(record, circ)
    cell = tf.QuadraticErfc.from_record(record["base"], circ)
    delta = np.concatenate([record["correction_V"]["RS"], record["correction_V"]["FS"]])
    return circ, cell, theta1, delta


def quick() -> dict:
    _circ, cell, _theta1, delta = models()
    cases = data.load_json(data.path("data/figure_cases/d06_cases.json"))
    per_case = data.load_npz(data.path("data/figure_cases/d06_per_case.npz"))
    pick = [i for i, c in enumerate(cases["cases"]) if c["graph"] in (111, 112)][:4]
    defs = [
        {"name": cases["cases"][i]["history"], **cases["histories"][cases["cases"][i]["history"]]}
        for i in pick
    ]
    x0 = per_case["x0_1s"][pick]
    graphs = [cases["cases"][i]["graph"] for i in pick]
    horizon = 1.0
    # the known answer: theta_1's own forecasts are the targets
    obj = fit.Theta1Objective(
        cell, x0, np.zeros((len(pick), round(horizon / 0.005), 3)), defs, graphs, horizon=horizon,
        fit_window=(0.2, horizon),
    )  # fmt: skip
    target, valid = obj.rollouts(delta[None, :])
    assert (valid[:, 0] == round(horizon / 0.005)).all()
    obj.targets = target[:, 0]
    obj.cache.clear()
    rng = np.random.default_rng(20261128)  # a test perturbation, not a recipe seed
    start = np.clip(delta + rng.normal(0.0, 0.05e-3, size=20), -obj.bound_v, obj.bound_v)
    f0 = obj.loss(start)
    clock = time.perf_counter()
    theta, report = fit.refine_theta1(obj, start, max_iterations=5)
    f1 = obj.loss(theta)
    bins, _ = obj.rollouts(theta[None, :])
    out = {
        "mode": "quick (known answer: theta_1 as teacher, 4 histories, 1 s)",
        "objective_start": f0,
        "objective_final": f1,
        "max_abs_forecast_error": np.abs(bins[:, 0] - obj.targets).max(axis=(0, 1)).tolist(),
        "units": list(observation.UNITS),
        "evaluations": report["nfev"],
        "wall_s": time.perf_counter() - clock,
        "report": report,
    }
    print(f"objective {f0:.3e} -> {f1:.3e} in {report['nfev']} evaluations "
          f"({out['wall_s']:.0f} s); largest forecast error "
          f"{out['max_abs_forecast_error']}")  # fmt: skip
    return out


def full(max_iterations: int, perturbed: int) -> dict:
    panel = data.load_npz(data.path("data/network_fits/training_panel.npz"))
    cohort = data.load_json(data.path("data/cohorts/training.json"))
    _circ, cell, _theta1, delta = models()
    defs = [{"name": h, **cohort["histories"][h]} for _g, h in cohort["futures"]]
    graphs = [int(g) for g, _h in cohort["futures"]]
    # theta_1 was fitted from the 20 ms past-only start (the rule in force at the time)
    obj = fit.Theta1Objective(cell, panel["start_20ms"], panel["trial_mean"], defs, graphs)
    print(f"{obj.n_cases} training futures; objective at the cellular quadratic and at the "
          "frozen theta_1 (recorded: 12.834 and 0.003786):")  # fmt: skip
    print("  ", obj.loss(np.zeros(20)), obj.loss(delta))
    result = fit.fit_theta1(obj, perturbed=perturbed, max_iterations=max_iterations, log=print)
    theta = np.asarray(result["theta_V"])
    result["max_abs_difference_from_frozen_theta1_V"] = float(np.abs(theta - delta).max())
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="bounded known-answer run (default)")
    ap.add_argument("--full", action="store_true", help="the recorded recipe (hours)")
    ap.add_argument("--yes", action="store_true", help="confirm a long run")
    ap.add_argument("--max-iterations", type=int, default=100)
    ap.add_argument("--perturbed", type=int, default=1, help="number of perturbed starts")
    args = ap.parse_args()
    if args.full:
        print("Full refit: 288 futures, strict RK4 at 0.125 ms. Recorded cost about 2.5 h on "
              "one cluster core for the zero start plus 1.3 h for the perturbed start; expect "
              "several hours on a laptop.")  # fmt: skip
        if not args.yes:
            print("Add --yes to run it.")
            return 0
        result = full(args.max_iterations, args.perturbed)
    else:
        result = quick()
    out = data.new_run_dir("network_fit_theta1")
    data.write_json(out / "result.json", result)
    print("written:", out.relative_to(data.root()).as_posix() + "/result.json")
    _ = (mf1, forecast_drive)  # imported for readers following the calls
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
