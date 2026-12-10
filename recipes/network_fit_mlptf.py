"""Recipe: train a learned field on network trajectories (MF1-MLP-TF or X1-MLP).

    python recipes/network_fit_mlptf.py --quick               (about 1-2 minutes, bundled data)
    python recipes/network_fit_mlptf.py --full --yes          (hours; bundled cohorts)
    python recipes/network_fit_mlptf.py --full --yes --seed 141002 --workers 4

``recipes/network_fit_x1mlp.py`` runs this same file for the X1-MLP family.

The recorded recipe (specs and stage ends in ``results/checkpoints/network/fit_records.json``):

* model: one hidden layer of 16 tanh units per head (:mod:`sciml_mf1.learned`); MF1-MLP-TF
  has two softplus response heads inside the MF1 equations (146 parameters), X1-MLP three
  heads plus a trained affine term (357 parameters, output times 5 ms / 5 ms / 0.5 s);
* data: 24 training graphs x 12 histories (288 futures), means over 16 trials on 5 ms bins,
  every future rolled out from its past-only start (rates over the last second of the
  preparation, W at the 6 s edge) with the known drive; inputs standardized with the mean
  and standard deviation of the training bins only;
* loss: scaled squared error of the 4 s forecast bins over [0.2 s, horizon) with the three
  frozen channel scales, plus a ridge of 1e-6 on the weights;
* integration: RK4 at 0.5 ms with exact forward sensitivities;
* optimizer: trust-region Levenberg-Marquardt; prefix curriculum 0.3 / 0.5 / 1 / 2 / 4 s with
  at most 60 / 60 / 80 / 100 / 200 evaluations, then up to two extensions of 150 at 4 s
  (the second only if the first gained 2 % on development);
* initialization: the declared random start of the ML seed (MF1-MLP-TF seeds 141001-141003;
  X1-MLP bank seeds 142101-142108);
* selection: the admissible 4 s stage end with the lowest development loss (admissible: every
  training and development rollout valid under the physical guard). For the X1-MLP one
  candidate was then chosen among the eight starts on separate selection graphs
  (``sciml_mf1.fit_network.choose_bank``; the record is shown in notebook 04).

Recorded cost: MF1-MLP-TF about 9 CPU-h per seed (7 workers, 1.7 h); X1-MLP about 18 CPU-h per
start (8 workers, 2.3 h), 8 starts for the bank.

``--quick`` exercises the same ``run_fit`` on a known answer: the targets are the forecasts
of the frozen checkpoint on bundled histories, the start is that checkpoint with every
parameter perturbed by 2 %, and a two-stage plan (0.3 s, then 4 s) must bring the development
loss back to nearly zero. ``--full`` runs the recorded recipe on the training and development
cohorts (trial means and starts in ``data/network_fits/``, histories in ``data/cohorts/``; the
drive of each future is rebuilt from its history definition). Both write to a fresh
``results/runs`` directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sciml_mf1 import data, learned, observation  # noqa: E402
from sciml_mf1 import fit_network as fit  # noqa: E402
from sciml_mf1.drives import forecast_drive  # noqa: E402

FROZEN = {
    "response": "results/checkpoints/network/mlptf-s141001.json",
    "mlp": "results/checkpoints/network/x1mlp-s142103-h4s+1.json",
}
DEFAULT_SEED = {"response": 141001, "mlp": 142103}
COST = {
    "response": "about 9 CPU-h (recorded: 7 workers, 1.7 h wall)",
    "mlp": "about 18 CPU-h per start (recorded: 8 workers, 2.3 h wall)",
}


def quick(family: str) -> dict:
    teacher = learned.load_checkpoint(data.path(FROZEN[family]))
    cases = data.load_json(data.path("data/figure_cases/d06_cases.json"))
    per_case = data.load_npz(data.path("data/figure_cases/d06_per_case.npz"))

    def panel(graphs: tuple[int, ...]) -> dict:
        pick = [i for i, c in enumerate(cases["cases"]) if c["graph"] in graphs]
        drives = [
            forecast_drive({"name": cases["cases"][i]["history"],
                            **cases["histories"][cases["cases"][i]["history"]]})
            for i in pick
        ]  # fmt: skip
        return fit.teacher_panel(teacher, per_case["x0_1s"][pick], drives)

    train, dev = panel((111, 112)), panel((113,))
    rng = np.random.default_rng(20261128)  # a test perturbation, not a recipe seed
    start = teacher.theta * (1.0 + 0.02 * rng.normal(size=teacher.theta.size))
    spec = fit.default_spec(family, DEFAULT_SEED[family], name=f"quick-{family}")
    spec["plan"] = fit.lm_plan((300, 4000), {300: 8, 4000: 8}, extend=0)
    spec["init_theta"] = start.tolist()
    record = fit.run_fit(spec, train, dev, normalizer=teacher.field.normalizer, log=print)
    model = learned.load_checkpoint(record["checkpoint"])
    back = learned.forecast(model, dev["x0"], dev["drive"])
    record["known_answer"] = {
        "dev_loss_at_perturbed_start": record["stages"][0]["dev"]["common"],
        "dev_loss_selected": record["dev"]["common"],
        "max_abs_forecast_error": np.abs(back["bins"] - dev["bins"]).max(axis=(0, 1)).tolist(),
        "units": list(observation.UNITS),
    }
    print("known answer:", record["known_answer"])
    return record


def full(family: str, seed: int, workers: int) -> dict:
    def panel(name: str) -> dict:
        """Trial means, 1 s past-only starts and the held drive (0.5 ms) of every future."""
        z = data.load_npz(data.path(f"data/network_fits/{name}_panel.npz"))
        cohort = data.load_json(data.path(f"data/cohorts/{name}.json"))
        holds = np.arange(8000) * 0.0005  # the 4 s future on the 0.5 ms hold clock
        drive = np.stack(
            [
                forecast_drive({"name": h, **cohort["histories"][h]}).evaluate(holds)
                for _g, h in cohort["futures"]
            ]
        )
        return {"x0": z["start_1s"], "drive": drive, "bins": z["trial_mean"]}

    spec = fit.default_spec(family, seed)
    out = data.new_run_dir(f"network_fit_{spec['name']}")
    record = fit.run_fit(
        spec, panel("training"), panel("development"), folder=out / "stages", workers=workers,
        log=print,
    )  # fmt: skip
    data.write_json(out / "record.json", record)
    print("written:", out.relative_to(data.root()).as_posix())
    return record


def main(family: str = "response") -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="bounded known-answer run (default)")
    ap.add_argument("--full", action="store_true", help="the recorded recipe (hours)")
    ap.add_argument("--yes", action="store_true", help="confirm a long run")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED[family], help="ML seed")
    ap.add_argument("--workers", type=int, default=4, help="worker processes of a full run")
    args = ap.parse_args()
    if args.full:
        print(f"Full {fit.FAMILIES[family]} fit, ML seed {args.seed}: {COST[family]}.")
        if not args.yes:
            print("Add --yes to run it.")
            return 0
        full(family, args.seed, args.workers)
        return 0
    record = quick(family)
    out = data.new_run_dir(f"network_fit_quick_{family}")
    data.write_json(out / "record.json", record)
    print("written:", out.relative_to(data.root()).as_posix() + "/record.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main("response"))
