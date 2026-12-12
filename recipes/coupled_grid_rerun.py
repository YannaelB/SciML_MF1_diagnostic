"""Recipe: rerun coupled-grid cases of notebook 07 and compare them with the retained runs.

    python recipes/coupled_grid_rerun.py --model tvbsim --k-link 16
    python recipes/coupled_grid_rerun.py --model C --k-link 32 --source prescribed
    python recipes/coupled_grid_rerun.py --model tvbsim --k-link 12       (not bundled: simulated)
    python recipes/coupled_grid_rerun.py --check --workers 4              (18 cases, 8 min)
    python recipes/coupled_grid_rerun.py --all --workers 4                (132 cases, 1 h)

One case is one frozen model on the 3 x 3 grid at one link strength: the 6 s coupled
preparation, then the pulse run and the matched no-pulse run from the same prepared state
(``sciml_mf1.coupled_grid.run_pair``). ``--source prescribed`` makes every link leaving the
stimulated corner carry the waveform of the isolated cellular quadratic, which is regenerated
first (about 1.5 min).

Each case writes ``<model>-<source>-k<K>.npz`` (the excitatory rate of both branches at the
three sites, 5 ms bins, and the broadcast waveform of a prescribed source) and one entry of
``report.json``: validity, the time spent outside each calibration or training range, the
readouts and, where the case is bundled (``data/coupled_grid/``), the largest difference from
the retained run in Hz and whether each resolved peak falls in the same 5 ms bin. Results go to
a fresh ``results/runs/coupled_grid-<time>/``; nothing in ``data/`` is written.

``--check`` reruns one case per evaluation path: the uncoupled cellular quadratic (which is
also the prescribed source), every model family at K_link 16 with free sources (J under grid
continuation included), four prescribed-source cases and one strength that is not bundled.
``--all`` reruns the 132 bundled cases.

Wall time per case on one laptop core: about 7 s (learned models), 30 s (TVBSim pair), 2 min
(quadratic and neural transfer functions, C, G) and 5 to 6 min (J); a prescribed source adds
1.5 min once per process.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one core per case: the workers do not compete

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sciml_mf1 import coupled_grid as cg  # noqa: E402
from sciml_mf1 import data  # noqa: E402

#: one case per evaluation path: (model, K_link, source mode)
CHECK_CASES = (
    ("cell", 0, "free"),
    ("cell", 16, "free"),
    ("theta1", 16, "free"),
    ("th_nn", 16, "free"),
    ("rate_nn_raw", 16, "free"),
    ("tvbsim", 16, "free"),
    ("C", 16, "free"),
    ("G", 16, "free"),
    ("J", 16, "free"),
    ("mlptf-s141001", 16, "free"),
    ("mlptf-s141002", 16, "free"),
    ("mlptf-s141003", 16, "free"),
    ("x1mlp", 16, "free"),
    ("cell", 16, "prescribed"),
    ("tvbsim", 16, "prescribed"),
    ("C", 32, "prescribed"),
    ("x1mlp", 16, "prescribed"),
    ("tvbsim", 12, "free"),
)
#: most expensive first, so that a pool finishes as early as it can
COST = {"J": 60, "G": 25, "C": 8, "th_nn": 4, "rate_nn_raw": 4, "cell": 3, "theta1": 3}


def case_name(key: str, k_link: float, source: str) -> str:
    return f"{key}-{source}-k{k_link:02g}"


def run_case(key: str, k_link: float, source: str) -> tuple[dict, dict]:
    """Run one case; return its report entry and its arrays."""
    pair = cg.run_pair(key, k_link, source=source)
    bundle = cg.load_bundle()
    entry: dict = {
        "model": key,
        "k_link": k_link,
        "source": source,
        "step_s": pair.step_s,
        "valid": pair.valid,
        "segments": {
            name: {k: seg.record[k] for k in ("status", "stop", "guard", "valid", "valid_bins")}
            for name, seg in pair.segments.items()
        },
        "time_outside_s": pair.time_outside_s(),
        "wall_s": round(pair.wall_s, 1),
        "bundled": bundle.has(key, k_link, source),
    }
    arrays: dict = {}
    if pair.pulse is None or pair.control is None:
        return entry, arrays
    arrays = {"pulse": pair.rates("pulse"), "control": pair.rates("control")}
    if pair.broadcast is not None:
        arrays |= {f"broadcast_{b}": v for b, v in pair.broadcast.items()}
    got = cg.readouts(pair.evoked(), pair.valid_until_s, broadcast=pair.broadcast_evoked())
    entry["readout"] = got
    entry["u_e_range_hz"] = {
        name: {site: seg.record["u_e_range_hz"][node] for site, node in pair.sites.items()}
        for name, seg in pair.segments.items()
    }
    if entry["bundled"]:
        k = int(k_link)
        case = bundle.case(key, k, source)
        lab = case["lab_readout"]
        entry["max_abs_difference_hz"] = cg.compare(pair, bundle)
        entry["peak_bins"] = {
            site: {
                "resolved": [got["sites"][site]["resolved"], lab["sites"][site]["resolved"]],
                "t_peak_s": [got["sites"][site]["t_peak_s"], lab["sites"][site]["t_peak_s"]],
                "same_bin": got["sites"][site]["t_peak_s"] == lab["sites"][site]["t_peak_s"],
            }
            for site in cg.SITES
        }
        entry["readout_difference_hz"] = {
            site: {
                q: got["sites"][site][q] - lab["sites"][site][q] for q in ("peak_hz", "primary_hz")
            }
            for site in cg.SITES
        }
        entry["time_outside_retained_s"] = {
            name: {flag: c["any_node"] for flag, c in flags.items()}
            for name, flags in case["time_outside_s"].items()
        }
    return entry, arrays


def describe(entry: dict) -> str:
    head = f"{case_name(entry['model'], entry['k_link'], entry['source']):30s}"
    if "readout" not in entry:
        return f"{head} stopped in the preparation: {entry['segments']['prep']['stop']}"
    line = f"{head} valid {entry['valid']!s:5s} {entry['wall_s']:7.1f} s"
    if entry["bundled"]:
        d = entry["max_abs_difference_hz"]
        same = all(p["same_bin"] for p in entry["peak_bins"].values())
        line += f"  max |rerun - retained| {max(d.values()):.2e} Hz  peak bins equal: {same}"
    else:
        s = entry["readout"]["sites"]
        line += "  not bundled; peaks (Hz) " + ", ".join(
            f"{site} {s[site]['peak_hz']:.4g}" for site in cg.SITES
        )
    return line


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=list(cg.MODELS))
    parser.add_argument("--k-link", type=float, default=16.0)
    parser.add_argument("--source", choices=("free", "prescribed"), default="free")
    parser.add_argument("--check", action="store_true", help="one case per evaluation path")
    parser.add_argument("--all", action="store_true", help="the 132 bundled cases")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if sum((args.check, args.all, bool(args.model))) != 1:
        parser.error("give one of --model, --check and --all")
    if not 1 <= args.workers <= 4:
        parser.error("--workers must be between 1 and 4")
    if args.all:
        bundle = cg.load_bundle()
        cases = [
            (run, k, source)
            for source in ("free", "prescribed")
            for run in bundle.runs
            for k in bundle.strengths(source)
        ]
    else:
        cases = list(CHECK_CASES) if args.check else [(args.model, args.k_link, args.source)]
    cases.sort(key=lambda c: -COST.get(c[0], 1))
    out = data.new_run_dir("coupled_grid")
    print(f"{len(cases)} case(s) -> {out.relative_to(data.root()).as_posix()}", flush=True)
    clock = time.perf_counter()
    report: dict = {"cases": {}}

    def keep(entry: dict, arrays: dict) -> None:
        name = case_name(entry["model"], entry["k_link"], entry["source"])
        if arrays:
            np.savez_compressed(out / f"{name}.npz", **arrays)
        report["cases"][name] = entry
        data.write_json(out / "report.json", report)
        print(describe(entry), flush=True)

    if args.workers == 1:
        for case in cases:
            keep(*run_case(*case))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(run_case, *case) for case in cases]):
                keep(*future.result())
    report["wall_s"] = round(time.perf_counter() - clock, 1)
    compared = [e for e in report["cases"].values() if e.get("max_abs_difference_hz")]
    if compared:
        report["largest_difference_hz"] = max(
            max(e["max_abs_difference_hz"].values()) for e in compared
        )
        report["peak_bins_equal"] = all(
            p["same_bin"] for e in compared for p in e["peak_bins"].values()
        )
        print(
            f"{len(compared)} bundled case(s): largest difference "
            f"{report['largest_difference_hz']:.2e} Hz, peak bins equal: "
            f"{report['peak_bins_equal']}"
        )
    data.write_json(out / "report.json", report)
    print(f"done in {report['wall_s']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
