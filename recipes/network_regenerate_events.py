"""Regenerate the events delivered to sampled neurons of a replay parent, and replay them.

    python recipes/network_regenerate_events.py --quick
    python recipes/network_regenerate_events.py --full [--parent b10-g52-s54341-constant]

The replay experiments of the paper feed the *recorded* arrivals of sampled neurons to
isolated cells. The lab runs kept the measurements and compact witnesses of those arrivals,
not the full per-tick histories (about 100 MB per run). This recipe is their executable
generator: it re-simulates a replay parent from its circuit, drive and seeds, reconstructs
every recurrent and external event that reached its 64 RS and 64 FS sampled neurons, and
checks the result three ways:

1. against the identities recorded by the lab run (spike counts, start, external-count
   digests, per-target spike rates and mean arrival rates of the late window [9, 10) s);
2. for the parent ``b10-g51-s54340-constant``, against the retained 2,000-tick witnesses
   (arrivals, v / w / Ge / Gi, spike ticks) bit for bit;
3. by **native replay**: each sampled neuron, as an isolated cell started from its installed
   state and fed its reconstructed events, must emit exactly the spikes it emitted in the
   network.

``--quick`` (under a minute) covers the first 0.5 s of ``b10-g51-s54340-constant`` and checks
2 and 3. ``--full`` (2 to 4 minutes, under 1 GB, one core) covers the whole 10 s of any of the
sixteen b10 parents (graphs 51 / 52, trial seeds 54340 to 54343, cases ``constant`` and
``gaussian``), runs all three checks and writes the event extract
``results/runs/network_events-<time>/<parent>.npz`` with its sidecar JSON (format:
``recipes/network_events_format.md``). ``recipes/inputs_replay.py --full`` replays it.

Needs Brian 2 (in ``requirements-lock.txt``, or ``pip install -e ".[snn]"`` from the
repository root).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sciml_mf1 import circuit, data, network  # noqa: E402

REFERENCE = "data/recurrent_inputs/generator_reference.json"
WITNESS = "data/recurrent_inputs/generator_replay_parent_reference.npz"
WITNESS_PARENT = "b10-g51-s54340-constant"
STATE = ("v", "w", "Ge", "Gi")


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _ragged(ticks: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.array([t.size for t in ticks], dtype=np.int64)
    return np.concatenate(ticks).astype(np.int64), np.concatenate([[0], np.cumsum(lengths)])


def witness_checks(run, arrivals, network_ticks, witness) -> dict[str, bool]:
    """Bitwise comparison with the retained 2,000-tick witnesses (two targets per population)."""
    out = {}
    n = min(2000, run.n_steps)
    for q in network.POPULATIONS:
        for j in range(2):
            key = f"witness/{q}/{j}"
            retained = witness[f"{key}/spike_ticks"]
            ok = np.array_equal(network_ticks[q][j], retained[retained < run.n_steps])
            for kind in ("recurrent", "external"):
                for c in ("Ge", "Gi"):
                    row = arrivals[kind][q][c][j, :n]
                    nz = np.flatnonzero(row)
                    pairs = np.column_stack([nz, row[nz]]).astype(np.int64)
                    ok &= np.array_equal(pairs, witness[f"{key}/{kind}_{c}"])
            for v in STATE:
                ok &= np.array_equal(run.unit_traces[f"{v}_{q}"][j, :n], witness[f"{key}/{v}"][:n])
            out[f"{q}{j}"] = bool(ok)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="first 0.5 s of the witness parent")
    mode.add_argument("--full", action="store_true", help="the whole 10 s parent (minutes)")
    parser.add_argument("--parent", default=WITNESS_PARENT)
    args = parser.parse_args()

    reference = data.load_json(data.path(REFERENCE))["replay_parents"]
    name = WITNESS_PARENT if args.quick else args.parent
    if name not in reference["members"]:
        parser.error(f"unknown parent {name!r}; choose one of {sorted(reference['members'])}")
    identity = reference["members"][name]
    t_end = 0.5 if args.quick else 10.0
    circ = circuit.b10()
    targets = network.replay_targets_of(circ, identity["graph_seed"])
    checks: dict[str, object] = {
        "targets_equal_recorded": all(
            _sha(targets[q]) == reference["targets_sha256"][f"g{identity['graph_seed']}"][q]
            for q in network.POPULATIONS
        )
    }
    print(f"parent {name}: {t_end:g} s; 64 E and 64 I sampled neurons")
    clock = time.perf_counter()
    run = network.simulate(
        circ,
        network.replay_parent_drive(identity["case"]),
        graph_seed=identity["graph_seed"],
        trial_seed=identity["trial_seed"],
        initializer_seed=identity["initializer_seed"],
        t_end=t_end,
        record_units={q: targets[q][:2] for q in network.POPULATIONS},
        progress=True,
    )
    timing = {"simulate": time.perf_counter() - clock}
    clock = time.perf_counter()
    arrivals = network.target_arrivals(run, targets)
    timing["reconstruct_arrivals"] = time.perf_counter() - clock
    network_ticks = {}
    for q in network.POPULATIONS:
        ticks, units = run.population_spikes(q)
        network_ticks[q] = [np.sort(ticks[units == j]) for j in targets[q]]
    checks["initial_state_equal_recorded"] = run.start.digest() == identity["initial_state_sha256"]
    checks["external_counts_regenerated_equal_simulated"] = bool(arrivals["external_digests_equal"])
    if name == WITNESS_PARENT:
        witness = data.load_npz(data.path(WITNESS))
        checks["witnesses_equal_retained"] = witness_checks(run, arrivals, network_ticks, witness)
    if args.full:
        lo, hi = reference["late_window_ticks"]
        arrays = network.member_arrays(run)
        spikes = {q: int(run.population_spikes(q)[0].size) for q in network.POPULATIONS}
        checks["spike_counts_equal_recorded"] = spikes == identity["spikes"]
        checks["external_counts_equal_recorded"] = (
            run.external_digests == identity["external_counts_sha256"]
        )
        checks["bins_equal_recorded"] = _sha(arrays["bins"]) == identity["bins_sha256"]
        checks["late_native_rates_equal_recorded"] = {
            q: _sha(network.window_rates(network_ticks[q], lo, hi))
            == identity["late_native_rates_sha256"][q]
            for q in network.POPULATIONS
        }
        mean_arrivals = {}
        for q in network.POPULATIONS:
            rec, ext = arrivals["recurrent"][q], arrivals["external"][q]
            seconds = (hi - lo) * network.DT
            mean_arrivals[q] = {
                "lambda_e_hz": float(
                    (rec["Ge"][:, lo:hi].sum() + ext["Ge"][:, lo:hi].sum()) / seconds / 64
                ),
                "lambda_i_hz": float(
                    (rec["Gi"][:, lo:hi].sum() + ext["Gi"][:, lo:hi].sum()) / seconds / 64
                ),
            }
        checks["late_mean_arrivals_hz"] = {
            q: {"regenerated": mean_arrivals[q],
                "recorded": {k: identity["late_mean_arrivals_hz"][q][k] for k in mean_arrivals[q]}}
            for q in network.POPULATIONS
        }  # fmt: skip
        checks["late_mean_arrivals_equal_recorded"] = all(
            abs(mean_arrivals[q][k] - identity["late_mean_arrivals_hz"][q][k]) < 1e-9
            for q in network.POPULATIONS
            for k in mean_arrivals[q]
        )
    # native replay of every sampled neuron
    clock = time.perf_counter()
    replay = {}
    for q in network.POPULATIONS:
        got = network.replay_targets(
            circ.cell(network.CELL_TYPE[q]),
            recurrent=arrivals["recurrent"][q],
            external=arrivals["external"][q],
            start=run.start.of_targets(q, targets[q]),
            n_steps=run.n_steps,
        )
        same = [
            np.array_equal(a, b) for a, b in zip(got["spike_ticks"], network_ticks[q], strict=True)
        ]
        replay[q] = {
            "targets": len(same),
            "identical_spike_trains": int(sum(same)),
            "spikes": int(sum(t.size for t in network_ticks[q])),
        }
        print(f"native replay {q}: {sum(same)} of {len(same)} spike trains identical "
              f"({replay[q]['spikes']} spikes)")  # fmt: skip
    timing["native_replay"] = time.perf_counter() - clock
    checks["native_replay"] = replay
    checks["native_replay_exact"] = all(
        r["identical_spike_trains"] == r["targets"] for r in replay.values()
    )

    def passed(value: object) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, dict):
            return all(passed(v) for v in value.values() if isinstance(v, bool | dict))
        return True

    ok = all(passed(v) for k, v in checks.items() if k not in ("native_replay",))
    out = data.new_run_dir("network_events")
    record = {
        "parent": name,
        "t_end_s": t_end,
        **{k: identity[k] for k in ("graph_seed", "trial_seed", "initializer_seed", "case")},
        "external_counts_sha256": run.external_digests,
        "initial_state_sha256": run.start.digest(),
        "checks": checks,
        "all_checks_passed": bool(ok),
        "timing_s": timing,
        "units": {
            "recurrent/<P>/<G>, external/<P>/<G>": "events per 0.1 ms tick, (targets, ticks), "
            "int16; Ge excitatory, Gi inhibitory",
            "targets/<P>": "local neuron index",
            "spikes/<P>/flat, offsets": "spike ticks of each target in the network (ragged)",
            "initial/<P>/<v|w|Ge|Gi>": "installed start, SI (V, A, S, S)",
            "w_population_A": "all-E mean adaptation at the start of every step (A)",
        },
    }
    if args.full:
        arrays_out: dict[str, np.ndarray] = {"w_population_A": run.w_mean["E"]}
        for q in network.POPULATIONS:
            arrays_out[f"targets/{q}"] = targets[q]
            for kind in ("recurrent", "external"):
                for c in ("Ge", "Gi"):
                    arrays_out[f"{kind}/{q}/{c}"] = arrivals[kind][q][c]
            flat, offsets = _ragged(network_ticks[q])
            arrays_out[f"spikes/{q}/flat"], arrays_out[f"spikes/{q}/offsets"] = flat, offsets
            for v, values in run.start.of_targets(q, targets[q]).items():
                arrays_out[f"initial/{q}/{v}"] = values
        np.savez_compressed(out / f"{name}.npz", **arrays_out)
    data.write_json(out / f"{name}.json", record)
    for key, value in checks.items():
        if key not in ("native_replay", "late_mean_arrivals_hz"):
            print(f"  {key}: {value}")
    print("timing (s):", {k: round(v, 1) for k, v in timing.items()})
    print("written:", out.relative_to(data.root()).as_posix())
    print("ALL CHECKS PASSED" if ok else "A CHECK FAILED: see the record")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
