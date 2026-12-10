"""Simulate one member of the spiking reference network and observe it on 5 ms bins.

    python recipes/network_simulate_member.py --quick
    python recipes/network_simulate_member.py --full
    python recipes/network_simulate_member.py --graph 111 --trial-seed 6101102 \
        --initializer-seed 751111 --history probe_evoked [--condition tauE6p0]
    python recipes/network_simulate_member.py --graph 225 --trial-seed 6412501 \
        --initializer-seed 751225 --definition my_history.json --condition tauE6p0

``--quick`` (about 20 s) simulates the first 0.5 s of the reference member (sealed D06 cohort,
graph 111, trial seed 6101101, constant probe) and compares its 100 bins with the retained
arrays. ``--full`` (1 to 2 minutes, about 0.4 GB, one core) simulates the whole 10 s member
and compares every retained array and digest. Both must be exactly equal: the simulation is a
deterministic function of the circuit, the drive and the three seeds.

Any other member is named by its seeds and its history: ``probe_constant`` or ``probe_evoked``
(the two shared probes), or ``--definition`` with a JSON history definition (the format of
``sciml_mf1.drives``). ``--condition`` selects one of the 14 physiological settings
(``sciml_mf1.circuit``). To regenerate runs of the study's cohorts by name, use
``recipes/network_simulate_cohort.py``: ``data/cohorts/*.json`` hold their histories and
seeds (DATASETS.md).

Outputs go to a fresh ``results/runs/network_member-<time>/`` directory: ``<name>.npz``
(``bins``, ``counts_E``, ``counts_I``, ``w_edges_pA``, external arrivals per bin) and
``<name>.json`` (identities, digests, checks, timing). Nothing bundled is overwritten.

Needs Brian 2 (in ``requirements-lock.txt``, or ``pip install -e ".[snn]"`` from the
repository root); Brian 2 runs on its NumPy target, so no compiler is needed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sciml_mf1 import circuit, data, drives, network  # noqa: E402

REFERENCE = "data/recurrent_inputs/generator_reference.json"
REFERENCE_ARRAYS = "data/recurrent_inputs/generator_member_reference.npz"
REFERENCE_RECORD = "data/recurrent_inputs/generator_member_reference.json"


def compare(arrays: dict[str, np.ndarray], reference: dict[str, np.ndarray], n_bins: int):
    """Exact comparison of the first ``n_bins`` bins of every retained array."""
    return {
        key: bool(np.array_equal(arrays[key][:n_bins], ref[:n_bins]))
        for key, ref in reference.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="first 0.5 s of the reference member")
    mode.add_argument("--full", action="store_true", help="the whole reference member (minutes)")
    parser.add_argument("--graph", type=int)
    parser.add_argument("--trial-seed", type=int)
    parser.add_argument("--initializer-seed", type=int)
    parser.add_argument("--history", default="probe_constant")
    parser.add_argument("--definition", type=Path, help="JSON history definition")
    parser.add_argument("--condition", default="nominal", choices=list(circuit.TRANSFER_CONDITIONS))
    parser.add_argument("--t-end", type=float, default=10.0, help="simulated seconds")
    args = parser.parse_args()

    reference = data.load_json(data.path(REFERENCE))
    is_reference = args.quick or args.full
    if is_reference:
        m = reference["member"]
        graph_seed, trial_seed = m["graph_seed"], m["trial_seed"]
        initializer_seed, history, condition = m["initializer_seed"], m["history"], "nominal"
        t_end = 0.5 if args.quick else 10.0
    else:
        if None in (args.graph, args.trial_seed, args.initializer_seed):
            parser.error("give --quick, --full, or --graph, --trial-seed and --initializer-seed")
        graph_seed, trial_seed = args.graph, args.trial_seed
        initializer_seed, history, condition = args.initializer_seed, args.history, args.condition
        t_end = args.t_end
    if args.definition is not None and not is_reference:
        definition = json.loads(args.definition.read_text(encoding="utf-8"))
        history = str(definition["name"])
    else:
        definition = reference["history_definitions"][history]
    circ = circuit.condition(condition)
    drive = drives.simulation_drive(definition)
    name = f"{condition}-g{graph_seed}-s{trial_seed}-{history}"
    print(
        f"member {name}: {t_end:g} s, graph seed {graph_seed}, trial seed {trial_seed}, "
        f"initializer seed {initializer_seed}"
    )
    clock = time.perf_counter()
    run = network.simulate(
        circ,
        drive,
        graph_seed=graph_seed,
        trial_seed=trial_seed,
        initializer_seed=initializer_seed,
        t_end=t_end,
        progress=True,
    )
    wall = time.perf_counter() - clock
    arrays = network.member_arrays(run)
    record = {
        "name": name,
        "condition": condition,
        "graph_seed": graph_seed,
        "trial_seed": trial_seed,
        "initializer_seed": initializer_seed,
        "history": definition,
        "t_end_s": t_end,
        "spikes": {p: int(run.population_spikes(p)[0].size) for p in network.POPULATIONS},
        "external_counts_sha256": run.external_digests,
        "initial_state_sha256": run.start.digest(),
        "adaptation_identity": network.adaptation_identity(run),
        "units": {
            "bins": "nu_E Hz, nu_I Hz, W pA (5 ms bins)",
            "w_edges_pA": "pA",
            "counts_E, counts_I": "spikes per 5 ms bin",
        },
        "timing_s": {**run.timing_s, "wall": wall},
    }
    ok = True
    if is_reference:
        retained = data.load_npz(data.path(REFERENCE_ARRAYS))
        retained_record = data.load_json(data.path(REFERENCE_RECORD))
        n_bins = round(t_end / network.BIN_S)
        table = compare(arrays, retained, n_bins)
        checks = {"arrays_equal_retained": table}
        checks["initial_state_digest_equal"] = (
            run.start.digest() == retained_record["initial_state_value_digest"]
        )
        if args.full:
            checks["external_counts_digests_equal"] = (
                run.external_digests == retained_record["external_counts_sha256"]
            )
            checks["spike_counts_equal"] = record["spikes"] == retained_record["spikes"]
        record["checks"] = checks
        flat = [*table.values(), *(v for k, v in checks.items() if k != "arrays_equal_retained")]
        ok = all(flat)
        print(
            f"compared with the retained member over {n_bins} bins: "
            f"{sum(table.values())} of {len(table)} arrays exactly equal"
        )
        for key, value in checks.items():
            if key != "arrays_equal_retained":
                print(f"  {key}: {value}")
    out = data.new_run_dir("network_member")
    np.savez_compressed(out / f"{name}.npz", **arrays)
    data.write_json(out / f"{name}.json", record)
    late = arrays["bins"][-round(min(1.0, t_end) / network.BIN_S) :].mean(axis=0)
    print(f"last-second means: nu_E {late[0]:.3f} Hz, nu_I {late[1]:.3f} Hz, W {late[2]:.2f} pA")
    print(f"simulated in {run.timing_s['run']:.0f} s (wall {wall:.0f} s)")
    print("written:", out.relative_to(data.root()).as_posix())
    if not ok:
        print("MISMATCH with the retained member: see the record's checks")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
