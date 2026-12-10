"""Recipe: forecast the transfer cohort with J, the joint generalized-moment response.

    python recipes/transfer_joint_forecasts.py --quick                (4 forecasts, a few minutes)
    python recipes/transfer_joint_forecasts.py --conditions tauE6p0 --graphs 225 226
    python recipes/transfer_joint_forecasts.py --full --workers 6     (672 forecasts, about 8 CPU-h)
    python recipes/transfer_joint_forecasts.py --shard 17 --out DIR   (one of the 168 shards)

J (``sciml_mf1.joint_response``) is built from its frozen record and the *changed* circuit of
each setting: the setting's ``b_E`` in the adaptation equation, its ``tau_e`` and ``tau_i``
(with the fixed synaptic peaks) in every voltage-moment kernel. Its thresholds, statistics map,
renewal and dispersion laws and declared domain are the frozen ones at every setting. Each case
starts from the bundled past-only start, receives the known input and runs 4 s under J's
declared-domain continuation (RK4 0.5 ms, 800 bins of 5 ms).

**Shards.** One shard is one setting and one graph: its four histories advance together. A
shard writes ``<out>/shards/<setting>_g<graph>.npz`` (bin averages, valid bins, time outside
each support) and then ``.json`` (one outcome per case; a stopped case carries its stop class,
time and, for a declared-domain exit, the coordinates that were left). The JSON is written last
and names the SHA-256 of the arrays: a shard without a verifying JSON did not finish (a
computing failure, to be rerun), whereas a *model stop* is an outcome inside a finished shard.
A finished shard is skipped on the next call, so an interrupted run resumes where it stopped.
``--shard N`` (0 to 167) runs exactly one shard, for a job array.

Where the retained table is bundled (``data/figure_cases/transfer_joint.npz``) every recomputed
case is compared with it: valid bins, and the late [3, 4) s mean of complete cases. The
retained forecasts were computed on a cluster; agreement is expected at round-off, and at most
at the tolerance of J's adaptation solver (see ``TOLERANCE``). Without ``--out`` the results go
to a fresh ``results/runs/transfer_joint_forecasts-<time>/``.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one core per shard: workers and array tasks do not compete

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import transfer_common as tc  # noqa: E402
from sciml_mf1 import input_statistics, joint_response  # noqa: E402
from transfer_common import circuit, data, obs  # noqa: E402

#: Hz, Hz, pA. Node adaptations are solved to 1e-9 Hz; reruns on another machine agree to this.
TOLERANCE = 1e-6
RETAINED = "data/figure_cases/transfer_joint.npz"
FLAGS = input_statistics.SOFT_FLAGS


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity() -> dict:
    """What fixes a J forecast: the frozen record and the two modules that integrate it."""
    src = Path(joint_response.__file__).resolve().parent
    frozen = data.path(joint_response.CHECKPOINT)
    return {
        "model": "J (joint response), declared-domain continuation",
        "frozen_record": joint_response.CHECKPOINT,
        "frozen_record_sha256": sha256(frozen),
        "candidate_content_sha256": data.load_json(frozen)["candidate"]["content_sha256"],
        "code_sha256": {
            name: sha256(src / name) for name in ("joint_response.py", "input_statistics.py")
        },
        "step_s": input_statistics.STEP_S,
        "bin_s": obs.BIN_S,
        "horizon_s": 4.0,
    }


def shards(side: dict) -> list[tuple[str, int]]:
    """The 168 (setting, graph) shards in a fixed order: settings as stored, graphs ascending."""
    graphs = sorted({c["graph"] for c in side["cases"]})
    return [(cond, g) for cond in tc.conditions(side) for g in graphs]


def shard_paths(out: Path, cond: str, graph: int) -> tuple[Path, Path]:
    stem = out / "shards" / f"{cond}_g{graph}"
    return stem.with_suffix(".npz"), stem.with_suffix(".json")


def finished(out: Path, cond: str, graph: int) -> dict | None:
    """The record of a finished shard (its arrays verify), else None."""
    arrays, record = shard_paths(out, cond, graph)
    if not (arrays.is_file() and record.is_file()):
        return None
    try:
        rec = json.loads(record.read_text(encoding="utf-8"))
    except ValueError:
        return None
    ok = rec.get("outcome") == "finished" and rec.get("arrays_sha256") == sha256(arrays)
    return rec if ok else None


def run_shard(out: str, cond: str, graph: int) -> dict:
    """Forecast the four histories of one graph at one setting and write the shard."""
    out_dir = Path(out)
    done = finished(out_dir, cond, graph)
    if done is not None:
        return {**done, "skipped": True}
    side, table = tc.load_table()
    ci = tc.conditions(side).index(cond)
    index = [i for i, c in enumerate(side["cases"]) if c["graph"] == graph]
    drives = tc.case_drives(side)
    clock = time.perf_counter()
    model = joint_response.load_model(circuit.condition(cond))
    run = joint_response.forecast(model, table["x0"][ci][index], [drives[i] for i in index])
    cases = []
    for k, i in enumerate(index):
        cases.append(
            {
                "case": f"{cond}/{graph}/{side['cases'][i]['history']}",
                "case_index": i,
                "graph": graph,
                "history": side["cases"][i]["history"],
                "status": run["status"][k],
                "valid_bins": int(run["valid_bins"][k]),
                "stop": run["stop"][k],
                "first_support_exit": run["first_exit"][k],
                "time_outside_s": {f: float(run["outside_s"][f][k]) for f in FLAGS},
            }
        )
    arrays_path, record_path = shard_paths(out_dir, cond, graph)
    arrays_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = arrays_path.with_name(arrays_path.name + ".tmp.npz")
    np.savez_compressed(
        tmp,
        bins=run["bins"],
        valid_bins=np.asarray(run["valid_bins"], dtype=np.int32),
        x0=table["x0"][ci][index],
        case_index=np.asarray(index, dtype=np.int32),
        outside_s=np.column_stack([run["outside_s"][f] for f in FLAGS]),
    )
    os.replace(tmp, arrays_path)
    record = {
        "kind": "sciml_mf1.transfer-joint-shard/1",
        "condition": cond,
        "graph": graph,
        "cases": cases,
        "identity": identity(),
        "arrays_sha256": sha256(arrays_path),
        "wall_s": time.perf_counter() - clock,
        "host": platform.node(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
        "parent_package_imported": "mesoreduce" in sys.modules,
        "made": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "outcome": "finished",
    }
    tmp = record_path.with_name(record_path.name + ".tmp")
    tmp.write_bytes((json.dumps(record, indent=1) + "\n").encode("utf-8"))
    os.replace(tmp, record_path)
    return record


def compare(out: Path, records: list[dict]) -> dict | None:
    """Recomputed cases against the retained table: valid bins and late means."""
    try:
        retained = data.load_npz(data.path(RETAINED))
    except FileNotFoundError:
        return None
    side, _table = tc.load_table()
    conds = tc.conditions(side)
    same_bins, worst, n = True, 0.0, 0
    for rec in records:
        ci = conds.index(rec["condition"])
        with np.load(shard_paths(out, rec["condition"], rec["graph"])[0]) as z:
            bins, valid_bins, index = z["bins"], z["valid_bins"], z["case_index"]
        same_bins &= bool(np.array_equal(valid_bins, retained["valid_bins"][ci][index]))
        complete = valid_bins == obs.N_BINS
        if complete.any():
            late = bins[complete][:, obs.LATE_BINS].mean(axis=1)
            worst = max(worst, float(np.abs(late - retained["late"][ci][index][complete]).max()))
        n += len(index)
    return {
        "cases": n,
        "valid_bins_identical": same_bins,
        "max_abs_late_mean_difference": worst,
        "tolerance": TOLERANCE,
        "passed": bool(same_bins and worst < TOLERANCE),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="nominal, graph 225 (4 forecasts)")
    mode.add_argument("--full", action="store_true", help="all 14 settings x 12 graphs")
    mode.add_argument("--shard", type=int, help="run one shard, 0 to 167")
    parser.add_argument("--conditions", nargs="*", help="subset of the 14 settings")
    parser.add_argument("--graphs", nargs="*", type=int, help="subset of graphs 225 to 236")
    parser.add_argument("--workers", type=int, default=1, help="shards run at the same time")
    parser.add_argument("--out", help="output directory (kept between calls to resume)")
    args = parser.parse_args()

    side, _table = tc.load_table()
    every = shards(side)
    if args.shard is not None:
        todo = [every[args.shard]]
    elif args.full:
        todo = every
    elif args.quick or not (args.conditions or args.graphs):
        todo = [("nominal", 225)]
    else:
        conds = args.conditions or tc.conditions(side)
        graphs = args.graphs or sorted({g for _c, g in every})
        todo = [(c, g) for c, g in every if c in conds and g in graphs]
    out = Path(args.out) if args.out else data.new_run_dir("transfer_joint_forecasts")
    where = args.out or out.relative_to(data.root()).as_posix()
    print(f"{len(todo)} shard(s), {4 * len(todo)} forecasts -> {where}")

    clock = time.perf_counter()
    records, failed = [], []
    if args.workers > 1 and len(todo) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(run_shard, str(out), c, g): (c, g) for c, g in todo}
            for job in as_completed(jobs):
                try:
                    records.append(job.result())
                except Exception as exc:  # a computing failure: reported, the shard stays undone
                    failed.append((*jobs[job], repr(exc)[:300]))
    else:
        for c, g in todo:
            try:
                records.append(run_shard(str(out), c, g))
            except Exception as exc:
                failed.append((c, g, repr(exc)[:300]))
    for rec in sorted(records, key=lambda r: (r["condition"], r["graph"])):
        stops = [
            f"{c['history']}: {c['stop']['class']} at {c['stop']['time_s']:.4f} s"
            for c in rec["cases"]
            if c["stop"]
        ]
        note = "skipped (already finished)" if rec.get("skipped") else f"{rec['wall_s']:.0f} s"
        print(
            f"  {rec['condition']:8s} g{rec['graph']}: {note}; "
            + ("all four complete" if not stops else "; ".join(stops))
        )
    for c, g, why in failed:
        print(f"  FAILED (not a model stop; rerun) {c} g{g}: {why}")
    report = {
        "shards_requested": len(todo),
        "shards_finished": len(records),
        "shards_failed": [list(f) for f in failed],
        "cases": sum(len(r["cases"]) for r in records),
        "stopped_cases": sum(1 for r in records for c in r["cases"] if c["stop"]),
        "identity": identity(),
        "retained_comparison": compare(out, records),
        "wall_s": time.perf_counter() - clock,
        "parent_package_imported": "mesoreduce" in sys.modules,
    }
    if args.shard is None:  # array tasks share one directory: their record is the shard file
        data.write_json(out / "report.json", report)
    cmp = report["retained_comparison"]
    if cmp:
        print(
            f"against the retained table: valid bins identical {cmp['valid_bins_identical']};"
            f" largest late-mean difference {cmp['max_abs_late_mean_difference']:.1e}"
            f" (tolerance {TOLERANCE:g}); passed {cmp['passed']}"
        )
    print(
        f"{report['cases']} cases in {report['wall_s']:.0f} s;"
        f" {report['stopped_cases']} model stops; {len(failed)} failed shards"
    )
    assert "mesoreduce" not in sys.modules
    return 0 if not failed and (cmp is None or cmp["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
