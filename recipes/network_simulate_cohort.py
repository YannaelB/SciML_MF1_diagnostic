"""Regenerate runs of a simulated cohort from its identity file ``data/cohorts/<cohort>.json``.

    python recipes/network_simulate_cohort.py                    # list the cohorts
    python recipes/network_simulate_cohort.py sealed_test --graph 111 \
        --history probe_constant --trial 1                      # one run, about 2 min
    python recipes/network_simulate_cohort.py transfer_assessment --condition tauE6p0 \
        --graph 225 --history g225_gaussian --trial 1           # one run, about 2 min
    python recipes/network_simulate_cohort.py development --graph 107 \
        --history g107_gaussian --workers 4                     # one future: 16 runs
    python recipes/network_simulate_cohort.py development --graph 107 --workers 8 --yes
                                                    # 128 runs: over 16 runs needs --yes

A cohort file lists the physiological conditions, the graphs, the history definitions, the
trials and every seed of the runs (DATASETS.md describes each cohort). This recipe selects
runs with ``--condition``, ``--graph``, ``--history`` and ``--trial`` (each optional and
repeatable) and simulates each one for 10 s with :func:`sciml_mf1.network.simulate`: the 6 s
preparation, then the 4 s history. A run costs about 75-100 s and 0.4 GB on one core;
``--workers`` runs several at once, and a selection of more than 16 runs needs ``--yes``.

Outputs, in a fresh ``results/runs/cohort_<cohort>-<time>/``:

* ``runs/<condition>-g<graph>-<history>-k<trial>.npz``: the whole run on 5 ms bins (``bins``:
  nu_E Hz, nu_I Hz, W pA; spike counts; W at the bin edges; external arrivals per bin) and a
  ``.json`` beside it (identities, spike counts, digests, timing);
* ``futures.npz``: every future whose trials were all simulated, in the format of
  ``data/network_fits/*_panel.npz``: the 4 s futures of its trials (``trials``), their mean
  (``trial_mean``) and the two past-only starts (``start_1s``, ``start_20ms``);
* ``summary.json``: the selection, the timing and the comparison with the data this
  repository holds for these runs, where it holds any:

  ======================== ===========================================================
  figure1_panel            every trial (``data/figure_cases/fig1_network_panel.npz``)
  sealed_test, graph 111   every trial (``data/figure_cases/fig2_graph111.npz``)
  training, development    trial mean and starts of a complete future (``data/network_fits``)
  transfer_assessment      the late [3, 4) s mean of every trial (``transfer_cases.npz``)
  transfer_refit_training  trial mean and start of a complete future (``transfer_refit_panels.npz``)
  exposed_assessment       nothing bundled at the trajectory level
  ======================== ===========================================================

On the laptop that built this repository, regenerated runs equal the stored ones bit for bit;
stored trial means and starts were averaged in another order of floating-point operations and
can differ in the last digits (up to about 1e-13). On another NumPy version or processor a
spiking network can amplify a last-digit difference into different spikes, and regenerated
futures then differ from the stored ones at the level of trial-to-trial noise.

Needs Brian 2 (in ``requirements-lock.txt``, or ``pip install -e ".[snn]"`` from the
repository root), on its NumPy target (no compiler).
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sciml_mf1 import circuit, data, drives, network  # noqa: E402
from sciml_mf1 import observation as obs  # noqa: E402

COHORTS = "data/cohorts"
ORIGIN = obs.ORIGIN_BIN  # the 6 s edge on the 5 ms grid
FUTURE = slice(ORIGIN, ORIGIN + 800)  # the 4 s future


def cohorts() -> dict[str, dict]:
    return {p.stem: data.load_json(p) for p in sorted(data.path(COHORTS).glob("*.json"))}


def list_cohorts() -> None:
    print("Cohorts (data/cohorts/*.json; see DATASETS.md):\n")
    for name, c in cohorts().items():
        n = c["counts"]
        print(f"  {name:24s} {c['title']}")
        print(
            f"  {'':24s} {n['conditions']} condition(s) x {n['futures']} futures x "
            f"{c['trials_per_future']} trials: {c['regeneration']['cost'].split(';')[0]}"
        )
    print("\nAbout 75-100 s and 0.4 GB per run on one core. Example:")
    print("  " + cohorts()["development"]["regeneration"]["command"])


def select(c: dict, args: argparse.Namespace) -> list[dict]:
    """The runs of the cohort that match every given filter, in cohort order."""
    runs = []
    for cond in c["conditions"]:
        if args.condition and cond not in args.condition:
            continue
        for g, h in c["futures"]:
            if (args.graph and g not in args.graph) or (args.history and h not in args.history):
                continue
            for k in range(1, c["trials_per_future"] + 1):
                if args.trial and k not in args.trial:
                    continue
                runs.append(
                    {
                        "condition": cond,
                        "graph": g,
                        "history": h,
                        "trial": k,
                        "trial_seed": c["seeds"]["trial_seeds"][str(g)][k - 1],
                        "initializer_seed": c["seeds"]["initializer_seed"][str(g)],
                        "definition": {"name": h, **c["histories"][h]},
                    }
                )
    return runs


def run_name(r: dict) -> str:
    return f"{r['condition']}-g{r['graph']}-{r['history']}-k{r['trial']}"


def simulate_one(job: tuple[dict, str]) -> dict:
    """Simulate one run, write it, and return what the summary needs."""
    r, folder = job
    clock = time.perf_counter()
    run = network.simulate(
        circuit.condition(r["condition"]),
        drives.simulation_drive(r["definition"]),
        graph_seed=r["graph"],
        trial_seed=r["trial_seed"],
        initializer_seed=r["initializer_seed"],
        t_end=10.0,
    )
    arrays = network.member_arrays(run)
    name = run_name(r)
    np.savez_compressed(Path(folder) / f"{name}.npz", **arrays)
    record = {
        **{k: v for k, v in r.items() if k != "definition"},
        "history_definition": r["definition"],
        "spikes": {p: int(run.population_spikes(p)[0].size) for p in network.POPULATIONS},
        "external_counts_sha256": run.external_digests,
        "initial_state_sha256": run.start.digest(),
        "timing_s": {**run.timing_s, "wall": time.perf_counter() - clock},
    }
    data.write_json(Path(folder) / f"{name}.json", record)
    keep = ("bins", "counts_E", "counts_I", "w_edges_pA")
    return {"name": name, **{k: arrays[k] for k in keep}, "wall_s": record["timing_s"]["wall"]}


def assemble(c: dict, runs: list[dict], done: dict[str, dict]) -> dict[str, np.ndarray]:
    """Futures whose trials were all simulated, in the format of the training panels."""
    out: dict[str, list] = {
        k: []
        for k in ("condition", "graph", "history", "trials", "trial_mean", "start_1s", "start_20ms")
    }
    keys = sorted(
        {(r["condition"], r["graph"], r["history"]) for r in runs},
        key=lambda t: ([*c["conditions"]].index(t[0]), c["futures"].index([t[1], t[2]])),
    )
    n = c["trials_per_future"]
    for cond, g, h in keys:
        names = [f"{cond}-g{g}-{h}-k{k}" for k in range(1, n + 1)]
        if not all(m in done for m in names):
            continue
        member = [done[m] for m in names]
        cnt_e = np.stack([m["counts_E"] for m in member])
        cnt_i = np.stack([m["counts_I"] for m in member])
        w = np.stack([m["w_edges_pA"] for m in member])
        trials = np.stack([m["bins"][FUTURE] for m in member])
        for key, value in (
            ("condition", cond),
            ("graph", g),
            ("history", h),
            ("trials", trials),
            ("trial_mean", trials.mean(axis=0)),
            ("start_1s", obs.past_only_start(cnt_e, cnt_i, w, window_bins=200)),
            ("start_20ms", obs.past_only_start(cnt_e, cnt_i, w, window_bins=4)),
        ):
            out[key].append(value)
    return {k: np.array(v) for k, v in out.items()} if out["graph"] else {}


def difference(a: np.ndarray, b: np.ndarray) -> dict:
    return {
        "exactly_equal": bool(np.array_equal(a, b)),
        "max_abs_difference": float(np.abs(a - b).max()),
    }


def compare(name: str, c: dict, done: dict[str, dict], futures: dict) -> dict:
    """Compare regenerated runs with the data this repository holds for them."""
    out: dict = {}
    rows = {(g, h): i for i, (g, h) in enumerate(c["futures"])}
    if name == "figure1_panel":
        ref = data.load_npz(data.path("data/figure_cases/fig1_network_panel.npz"))
        gs, hs = ref["graphs"].tolist(), ref["cases"].tolist()
        for m, run in done.items():
            _cond, g, rest = m.split("-", 2)
            h, k = rest.rsplit("-k", 1)
            ref_run = ref["trials"][gs.index(int(g[1:])), hs.index(h), int(k) - 1]
            out[m] = difference(run["bins"][FUTURE], ref_run)
    elif name == "sealed_test":
        ref = data.load_npz(data.path("data/figure_cases/fig2_graph111.npz"))
        index = ref["history_index"].tolist()
        for m, run in done.items():
            _cond, g, rest = m.split("-", 2)
            h, k = rest.rsplit("-k", 1)
            row = rows[(int(g[1:]), h)]
            if row in index:
                out[m] = difference(
                    run["bins"][FUTURE], ref["trials"][index.index(row), int(k) - 1]
                )
    elif name in ("training", "development") and futures:
        ref = data.load_npz(data.path(f"data/network_fits/{name}_panel.npz"))
        for i, (g, h) in enumerate(zip(futures["graph"], futures["history"], strict=True)):
            row = rows[(int(g), str(h))]
            out[f"g{g}-{h}"] = {
                key: difference(futures[key][i], ref[key][row])
                for key in ("trial_mean", "start_1s", "start_20ms")
            }
    elif name == "transfer_assessment":
        ref = data.load_npz(data.path("data/figure_cases/transfer_cases.npz"))
        conds = list(c["conditions"])
        late = slice(ORIGIN + 600, ORIGIN + 800)  # [3, 4) s of the future
        for m, run in done.items():
            cond, g, rest = m.split("-", 2)
            h, k = rest.rsplit("-k", 1)
            want = ref["snn_late_trials"][conds.index(cond), rows[(int(g[1:]), h)], int(k) - 1]
            out[m] = difference(run["bins"][late].mean(axis=0), want)
    elif name == "transfer_refit_training" and futures:
        ref = data.load_npz(data.path("data/figure_cases/transfer_refit_panels.npz"))
        for i, (cond, g, h) in enumerate(
            zip(futures["condition"], futures["graph"], futures["history"], strict=True)
        ):
            row = rows[(int(g), str(h))]
            out[f"{cond}-g{g}-{h}"] = {
                "trial_mean": difference(
                    futures["trial_mean"][i], ref[f"{cond}/training_snn_mean"][row]
                ),
                "start_1s": difference(futures["start_1s"][i], ref[f"{cond}/training_x0"][row]),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cohort", nargs="?", help="a file name of data/cohorts (without .json)")
    ap.add_argument("--condition", action="append", help="physiological condition")
    ap.add_argument("--graph", type=int, action="append")
    ap.add_argument("--history", action="append")
    ap.add_argument("--trial", type=int, action="append", help="trial number k (1-based)")
    ap.add_argument("--workers", type=int, default=1, help="runs simulated at once")
    ap.add_argument("--yes", action="store_true", help="confirm a selection of more than 16 runs")
    args = ap.parse_args()
    if args.cohort is None:
        list_cohorts()
        return 0
    c = cohorts()[args.cohort]
    runs = select(c, args)
    if not runs:
        print("no run matches this selection")
        return 1
    hours = len(runs) * 90 / 3600 / max(args.workers, 1)
    print(
        f"{args.cohort}: {len(runs)} runs selected; about {hours:.1f} h with "
        f"{args.workers} worker(s) (about 90 s and 0.4 GB per run and core)"
    )
    if len(runs) > 16 and not args.yes:
        print("Add --yes to run a selection of more than 16 runs.")
        return 0
    out = data.new_run_dir(f"cohort_{args.cohort}")
    (out / "runs").mkdir()
    clock = time.perf_counter()
    jobs = [(r, str(out / "runs")) for r in runs]
    done: dict[str, dict] = {}
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(simulate_one, jobs):
                done[res["name"]] = res
                print(f"  {res['name']}: {res['wall_s']:.0f} s ({len(done)} of {len(runs)})")
    else:
        for job in jobs:
            res = simulate_one(job)
            done[res["name"]] = res
            print(f"  {res['name']}: {res['wall_s']:.0f} s ({len(done)} of {len(runs)})")
    futures = assemble(c, runs, done)
    if futures:
        np.savez_compressed(out / "futures.npz", **futures)
    checks = compare(args.cohort, c, done, futures)
    summary = {
        "cohort": args.cohort,
        "runs": [run_name(r) for r in runs],
        "complete_futures": len(futures.get("graph", [])),
        "wall_s": time.perf_counter() - clock,
        "comparison_with_bundled_data": checks or "nothing bundled for these runs",
    }
    data.write_json(out / "summary.json", summary)
    if checks:
        flat = [v for v in checks.values() if "exactly_equal" in v] + [
            w for v in checks.values() if "exactly_equal" not in v for w in v.values()
        ]
        exact = sum(d["exactly_equal"] for d in flat)
        close = sum(d["max_abs_difference"] <= 1e-12 for d in flat)
        print(
            f"compared with the bundled data: {len(flat)} arrays, {exact} exactly equal, "
            f"{close} within 1e-12 (stored trial means and starts were averaged in another "
            "order of floating-point operations, so they can differ in the last digits)"
        )
    print("written:", out.relative_to(data.root()).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
