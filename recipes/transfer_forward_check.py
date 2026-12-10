"""Recipe: rerun the frozen models on the transfer conditions against the retained forecasts.

    python recipes/transfer_forward_check.py --quick            (about one minute)
    python recipes/transfer_forward_check.py --full             (about 15 minutes, all 14 settings)
    python recipes/transfer_forward_check.py --full --cg        (adds C / G: about 45 minutes)
    python recipes/transfer_forward_check.py --full --conditions tauE6p0 tauI4p0

Every model is built from its frozen record and the *changed* circuit, started from the bundled
past-only start of each case and given the known input:

* cellular quadratic and theta_1: strict MF1, RK4 0.125 ms (the condition's cells in the voltage
  moments, its b_E in the W equation);
* th_nn (strict, 0.125 ms) and the TVBSim pair (0.5 ms): the same, with their own responses;
* MF1-MLP-TF (three seeds; the condition's b_E in the exact W row) and X1-MLP (no parameter
  input): guarded RK4 0.5 ms;
* C and G (``--cg``): strict policy and diagnostic continuation, RK4 0.5 ms, the b10
  statistics map with the condition's cells.

The comparison uses the bundled per-case table (valid bins and the late [3, 4) s mean of every
case). The retained forecasts were computed on another machine, so agreement is expected at
the level of floating-point round-off (about 1e-13 Hz or pA), not bit for bit.
A JSON report goes to a fresh ``results/runs/transfer_forward_check-<time>/``.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import transfer_common as tc
from transfer_common import CHECKPOINTS, circuit, data, mf1, obs, tf

TOLERANCE = 1e-9  # Hz, Hz, pA


def compare(table, side, cond, key, bins, complete, valid_bins) -> dict:
    ci = tc.conditions(side).index(cond)
    ref_ok = table[f"valid/{key}"][ci]
    both = ref_ok & complete
    late = bins[:, obs.LATE_BINS].mean(axis=1)
    out = {
        "condition": cond,
        "model": key,
        "complete": int(complete.sum()),
        "retained_complete": int(ref_ok.sum()),
        "validity_identical": bool(np.array_equal(complete, ref_ok)),
        "max_abs_late_mean_difference": (
            float(np.abs(late[both] - table[f"late/{key}"][ci][both]).max()) if both.any() else None
        ),
    }
    if valid_bins is not None:
        out["valid_bins_identical"] = bool(
            np.array_equal(valid_bins, table[f"valid_bins/{key}"][ci])
        )
    worst = max(
        (v for k, v in out.items() if k.startswith("max_abs") and v is not None), default=0.0
    )
    out["passed"] = bool(
        out["validity_identical"] and out.get("valid_bins_identical", True) and worst < TOLERANCE
    )
    flag = "ok  " if out["passed"] else "FAIL"
    print(
        f"  {flag} {cond:8s} {key:14s} complete {out['complete']:2d} (retained"
        f" {out['retained_complete']:2d}); largest difference {worst:.1e}",
        flush=True,
    )
    return out


def run(conds: list[str], with_cg: bool, which: set[str]) -> list[dict]:
    side, table = tc.load_table()
    names = tc.conditions(side)
    drv = tc.case_drives(side)
    n = len(drv)
    _cell, theta1 = tc.frozen_quadratic()
    results = []
    for cond in conds:
        ci, circ = names.index(cond), circuit.condition(cond)
        x0 = table["x0"][ci]
        if "quadratic" in which:
            rows = [
                (name, th, x0[i], drv[i], circ.b_e)
                for name, th in (("cell", np.zeros(20)), ("theta1", theta1))
                for i in range(n)
            ]
            for key, (bins, vb) in tc.strict_quadratic(circ, rows).items():
                results.append(compare(table, side, cond, key, bins, vb == obs.N_BINS, vb))
        for key, file, step in (
            ("th_nn", "th_nn_b10.json", mf1.STRICT_STEP_S),
            ("tvbsim", "tvbsim_pair_b10.json", 0.0005),
        ):
            if key not in which:
                continue
            response = tf.load_response(data.path(f"{CHECKPOINTS}/cells/{file}"), circ)
            bins, vb = mf1.rollout(response, x0, drv, b_e=circ.b_e, tau_w=circ.tau_w, step=step)
            results.append(compare(table, side, cond, key, bins, vb == obs.N_BINS, vb))
        if "learned" in which:
            from sciml_mf1 import learned

            for key, file in (
                ("mlptf_s141001", "mlptf-s141001.json"),
                ("mlptf_s141002", "mlptf-s141002.json"),
                ("mlptf_s141003", "mlptf-s141003.json"),
                ("x1mlp", "x1mlp-s142103-h4s+1.json"),
            ):
                model = learned.load_checkpoint(data.path(f"{CHECKPOINTS}/network/{file}"))
                out = learned.forecast(model, x0, drv, circ)
                results.append(
                    compare(
                        table,
                        side,
                        cond,
                        key,
                        np.asarray(out["bins"]),
                        np.asarray(out["valid"], bool),
                        None,
                    )
                )
        if with_cg:
            from sciml_mf1 import input_statistics

            for arm in ("C", "G"):
                model = input_statistics.load_model(arm, circ)
                for policy, key in (
                    ("strict", f"{arm}_strict"),
                    ("diagnostic", f"{arm}_continued"),
                ):
                    out = input_statistics.forecast(model, x0, drv, policy=policy)
                    vb = np.asarray(out["valid_bins"])
                    results.append(
                        compare(table, side, cond, key, out["bins"], vb == obs.N_BINS, vb)
                    )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--cg", action="store_true", help="also rerun C and G (slow)")
    parser.add_argument("--conditions", nargs="*", help="subset of the 14 settings")
    args = parser.parse_args()
    side, _table = tc.load_table()
    clock = time.perf_counter()
    if args.quick:
        # fast inhibition (the strict erfc models run away at once), b_E = 100 pA for the learned
        # models, tau_e = 6 ms for the TVBSim pair
        results = run(["tauI4p0"], False, {"quadratic"})
        results += run(["bE100"], False, {"learned"})
        results += run(["tauE6p0"], False, {"tvbsim"})
    else:
        conds = args.conditions or tc.conditions(side)
        print(f"{len(conds)} settings")
        results = run(conds, args.cg, {"quadratic", "th_nn", "tvbsim", "learned"})
    passed = all(r["passed"] for r in results)
    print(
        f"{len(results)} comparisons in {time.perf_counter() - clock:.0f} s; all within"
        f" {TOLERANCE:g} with identical validity: {passed}"
    )
    out = data.new_run_dir("transfer_forward_check")
    data.write_json(
        out / "forward_check.json",
        {"tolerance": TOLERANCE, "passed": passed, "comparisons": results},
    )
    print("written:", (out / "forward_check.json").relative_to(data.root()).as_posix())
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
