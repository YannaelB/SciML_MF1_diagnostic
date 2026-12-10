"""Calibrate G and J from scratch on a small budget: new networks, new cells, new fits.

    python recipes/inputs_calibrate_from_scratch.py           # print the planned workload
    python recipes/inputs_calibrate_from_scratch.py --full    # run the teaching preset
    python recipes/inputs_calibrate_from_scratch.py --full --workers 2 --seed 7
    python recipes/inputs_calibrate_from_scratch.py --full --condition bE30 --graphs 3

This is the command-line form of the last cell of notebook 01. Nothing is read from the
published fits: the four steps of :mod:`sciml_mf1.calibration` simulate the spiking network,
estimate the statistics of what its neurons receive, measure isolated cells under those
statistics and fit the two transfer functions.

Options (defaults: :data:`sciml_mf1.calibration.TEACHING_PRESET`): ``--seed``, ``--workers``,
``--graphs``, ``--trials``, ``--conditions`` (controlled-cell conditions per cell type),
``--cells`` (isolated cells per condition) and ``--condition`` (one of the transfer settings
of :data:`sciml_mf1.circuit.TRANSFER_CONDITIONS`, for example ``bE30`` or ``tauE6p0``). The
drive histories are those of the preset; edit the notebook cell or call
:func:`sciml_mf1.calibration.plan` to change them.

Needs the simulator (``pip install -e ".[snn]"``). The preset takes about 8 minutes with
four workers on an 8-core laptop with free memory (a network run needs about 0.4 GB per
worker); the results do not depend on the number of workers.

Output: a fresh ``results/runs/calibration-<time>/`` with ``model_G.json`` and
``model_J.json`` (loadable models), ``input_statistics.json`` and ``controlled_cells.npz``.
Nothing bundled is overwritten.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sciml_mf1 import calibration, circuit, data, input_statistics, joint_response


def main(argv: list[str]) -> int:
    preset = calibration.TEACHING_PRESET
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="run (default: print the plan)")
    parser.add_argument("--condition", default="nominal", choices=circuit.TRANSFER_CONDITIONS)
    parser.add_argument("--seed", type=int, default=preset["seed"])
    parser.add_argument("--workers", type=int, default=preset["workers"])
    parser.add_argument("--graphs", type=int, default=preset["graphs"])
    parser.add_argument("--trials", type=int, default=preset["trials"])
    parser.add_argument("--conditions", type=int, default=preset["conditions_per_cell_type"])
    parser.add_argument("--cells", type=int, default=preset["realizations_per_condition"])
    args = parser.parse_args(argv)
    plan = calibration.plan(
        circuit=circuit.condition(args.condition),
        seed=args.seed,
        workers=args.workers,
        graphs=args.graphs,
        drive_histories=preset["drive_histories"],
        trials=args.trials,
        conditions_per_cell_type=args.conditions,
        realizations_per_condition=args.cells,
    )
    print(plan.summary())
    if not args.full:
        print("Nothing was simulated or written. Add --full to run this plan.")
        return 0
    clock = time.perf_counter()
    # 1. Spiking networks: what do neurons receive from the recurrent circuit?
    networks = calibration.simulate_training_networks(plan)
    # 2. The statistics of those arrivals, and how they change with the network state
    statistics = calibration.estimate_input_statistics(plan, networks)
    # 3. Isolated cells driven by generated arrivals with the same statistics: firing rates
    cells = calibration.measure_controlled_cells(plan, statistics)
    # 4. The two transfer functions fitted to those rates, saved as loadable models
    saved = calibration.fit_models(plan, statistics, cells)
    g = input_statistics.load_model(
        "G", plan.circuit, checkpoint=saved["G"], map_regime=calibration.MAP_REGIME
    )
    j = joint_response.load_model(plan.circuit, checkpoint=saved["J"])
    print(calibration.heldout_table(cells, g, j))
    for name in ("G", "J"):
        print(f"saved model {name}: {saved[name].relative_to(data.root()).as_posix()}")
    print(f"total time: {(time.perf_counter() - clock) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
