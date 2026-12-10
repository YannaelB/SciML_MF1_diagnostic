"""Reproduce the J trace of Figure 2 with this package and check it against the bundled reference.

    python recipes/inputs_joint_forecast.py --quick     # the first 0.6 s (120 bins), under a minute
    python recipes/inputs_joint_forecast.py --full      # the whole 4 s forecast, 1.5 to 3 minutes

J is the joint generalized-moment response of notebook 03, section 5 (``sciml_mf1.joint_response``
and its frozen record ``results/checkpoints/joint_response/frozen.json``). The case is that of
Figure 2: graph 111 of the sealed comparison (b_E = 10 pA), the evoked probe, the 1 s past-only
start, RK4 at 0.5 ms and 800 bins of 5 ms, under J's declared-domain continuation.

The reference ``data/recurrent_inputs/joint_response_g111.npz`` was made earlier with the lab
implementation (its record ``.json`` says how) and is not rewritten here, so this is a check
between two independent implementations. Compared: every bin of nu_E, nu_I and W, the number
of valid bins, the stop, and the time spent outside each calibration support.

Expected agreement: round-off. Both codes evaluate the same formulas in double precision; the
order of some sums differs (frequency integrals), which changes the last bits of a rate, and the
closed loop carries such differences along the 8,000 steps. The observed differences are about
1e-14 Hz or pA. The tolerance below (1e-9) is that of the notebooks' other rerun checks.

Output: a fresh ``results/runs/inputs_joint_forecast-<time>/`` (the trace and a JSON report).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sciml_mf1 import data, drives, joint_response
from sciml_mf1 import input_statistics as ist

TOLERANCE = 1e-9  # Hz, Hz, pA
QUICK_S = 0.6  # includes the onset of the excitatory step at 0.5 s


def main(argv: list[str]) -> int:
    horizon = 4.0 if "--full" in argv else QUICK_S
    d06 = data.load_json(data.path("data/figure_cases/d06_cases.json"))
    ref = data.load_npz(data.path("data/recurrent_inputs/joint_response_g111.npz"))
    rec = data.load_json(data.path("data/recurrent_inputs/joint_response_g111.json"))
    definition = {"name": "probe_evoked", **d06["histories"]["probe_evoked"]}
    assert rec["case"]["definition"] == definition and rec["case"]["graph"] == 111
    frozen = data.load_json(data.path(joint_response.CHECKPOINT))
    same_candidate = (
        frozen["candidate"]["content_sha256"] == rec["model"]["candidate_content_sha256"]
    )

    model = joint_response.load_model()
    clock = time.perf_counter()
    run = joint_response.forecast(
        model, ref["start_x1"][None, :], [drives.forecast_drive(definition)], horizon=horizon
    )
    wall = time.perf_counter() - clock
    bins, n = run["bins"][0], round(horizon / ist.BIN_S)
    diff = np.abs(bins - ref["bins"][:n]).max(axis=0)
    report = {
        "what": "J on graph 111, evoked probe: this package against the bundled lab reference",
        "horizon_s": horizon,
        "bins_compared": n,
        "max_abs_difference": dict(zip(("nu_E_hz", "nu_I_hz", "W_pa"), diff.tolist(), strict=True)),
        "valid_bins": int(run["valid_bins"][0]),
        "stop": run["stop"][0],
        "first_support_exit": run["first_exit"][0],
        "time_outside_s": {f: float(run["outside_s"][f][0]) for f in ist.SOFT_FLAGS},
        "reference_time_outside_s": rec["run"]["time_outside_s"],
        "same_candidate_as_the_reference": same_candidate,
        "tolerance": TOLERANCE,
        "wall_s": wall,
        "parent_package_imported": "mesoreduce" in sys.modules,
    }
    passed = same_candidate and bool(diff.max() < TOLERANCE) and run["valid_bins"][0] == n
    if horizon == 4.0:  # the whole forecast: the reference record's support times apply
        passed &= run["stop"][0] is None and all(
            abs(report["time_outside_s"][f] - rec["run"]["time_outside_s"][f]) < 1e-9
            for f in ist.SOFT_FLAGS
        )
    report["passed"] = bool(passed)
    out = data.new_run_dir("inputs_joint_forecast")
    np.savez_compressed(out / "joint_response_g111_rerun.npz", bins=bins, start_x1=ref["start_x1"])
    data.write_json(out / "report.json", report)
    print(f"J forecast of {horizon:g} s in {wall:.0f} s: {report['valid_bins']} valid bins of {n}")
    print(
        "largest difference from the bundled reference:"
        f" nu_E {diff[0]:.1e} Hz, nu_I {diff[1]:.1e} Hz, W {diff[2]:.1e} pA"
    )
    print("time outside each support (s):", report["time_outside_s"])
    where = (out / "report.json").relative_to(data.root()).as_posix()
    print("passed:", report["passed"], "| report:", where)
    assert "mesoreduce" not in sys.modules
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
