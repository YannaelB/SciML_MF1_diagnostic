"""Recipe: re-score the physiological-transfer study and compare with the stored scores.

    python recipes/transfer_rescore.py --quick     (two settings; seconds)
    python recipes/transfer_rescore.py --full      (all 14 settings; seconds)

The input is the bundled per-case table ``data/figure_cases/transfer_cases.npz``: for every
setting, case and forecast set, the loss (squared error over [0.2, 4) s on 5 ms bins, each
channel divided by its frozen scale 4.69 Hz, 16.16 Hz, 23.47 pA, summed over nu_E, nu_I and W
and averaged over bins, against the mean of the 12 trials), the channel RMSE, the late means
and the validity (complete, finite, not stopped), with the SNN late means of every trial. The
trial-level trajectories are not bundled (8,064 runs); ``data/cohorts/transfer_assessment.json``
identifies every run and ``recipes/network_simulate_cohort.py`` regenerates any of them.

Summaries, each compared with the study's stored full-precision value:

* coverage and mean loss of every forecast set over its own valid cases;
* theta_1 minus the cellular quadratic on the cases both completed (graph means, two-sided
  90 % Student t interval over the 12 graphs);
* continued C and G minus theta_1 on the cases where C, G, theta_1, the cellular quadratic and
  th_nn are all complete; strict against continued C / G on the strict-complete cases;
* the late [3, 4) s change from nominal under the constant probe: network, theta_1's error and
  the number of graphs with the right sign.

The report (``results/runs/transfer_rescore-<time>/rescore.json``) encodes an unavailable
score as ``null`` with its validity count and reason, never as a filler number.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import transfer_common as tc
from transfer_common import data, obs

TOLERANCE = 1e-10


def none_if_nan(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def rescore(conds: list[str]) -> dict:
    side, table = tc.load_table()
    names = tc.conditions(side)
    graph = np.array([c["graph"] for c in side["cases"]])
    steady = np.array([c["kind"] == "steady" for c in side["cases"]])
    worst = {"summary_vs_stored": 0.0}
    values: dict[str, dict[str, np.ndarray]] = {}
    for cond in dict.fromkeys(["nominal", *conds]):
        ci = names.index(cond)
        values[cond] = {k: v[ci] for k, v in table.items()}

    report: dict = {"source": "bundled per-case table", "conditions": {}}
    for cond in conds:
        v, ref = values[cond], side["reference"]["conditions"][cond]
        entry: dict = {"models": {}}
        for key in tc.ARMS:
            ok = v[f"valid/{key}"]
            mean = float(np.nanmean(v[f"loss/{key}"])) if ok.any() else None
            reasons = side["unavailable"][cond].get(key, {})
            entry["models"][key] = {
                "valid": int(ok.sum()),
                "of": len(ok),
                "loss_mean_over_valid": mean,
                "rmse_mean_over_valid_Hz_Hz_pA": (
                    np.nanmean(v[f"rmse/{key}"], axis=0).tolist() if ok.any() else None
                ),
                "status": "scored"
                if ok.all()
                else ("partly scored" if ok.any() else "no valid forecast"),
                "unavailable_cases": {
                    str(i): reasons.get(str(i), {}).get("reason") for i in np.flatnonzero(~ok)
                },
            }
            if key in ref["arms"] and mean is not None:
                worst["summary_vs_stored"] = max(
                    worst["summary_vs_stored"], abs(mean - ref["arms"][key]["loss_valid_mean"])
                )
                assert ref["arms"][key]["valid"] == int(ok.sum())
        both = v["valid/theta1"] & v["valid/cell"]
        if both.any():
            d = tc.contrast_on_common(v["loss/theta1"], v["loss/cell"], both, graph)
            s = ref["contrasts"]["theta1 minus cell"]
            worst["summary_vs_stored"] = max(
                worst["summary_vs_stored"], *(abs(d[q] - s[q]) for q in ("mean", "low", "high"))
            )
            entry["theta1_minus_cell"] = d
        else:
            entry["theta1_minus_cell"] = {"cases": 0, "mean": None, "reason": "no common case"}
        five = np.logical_and.reduce(
            [v[f"valid/{k}"] for k in ("C_continued", "G_continued", "theta1", "cell", "th_nn")]
        )
        stored = ref["cg"]["common"]["C_G_theta1_cell_th_nn"]
        assert stored["n_cases"] == int(five.sum())
        entry["cg_common_cases"] = int(five.sum())
        for arm, pk in (("C", "C_diag"), ("G", "G_diag")):
            if five.any():
                d = tc.contrast_on_common(v[f"loss/{arm}_continued"], v["loss/theta1"], five, graph)
                s = stored["minus_mf1erfc"][pk]
                worst["summary_vs_stored"] = max(
                    worst["summary_vs_stored"], *(abs(d[q] - s[q]) for q in ("mean", "low", "high"))
                )
                entry[f"{arm}_continued_minus_theta1"] = d
            else:
                entry[f"{arm}_continued_minus_theta1"] = {
                    "cases": 0,
                    "mean": None,
                    "reason": "no common case",
                }
            strict = v[f"valid/{arm}_strict"]
            entry[f"{arm}_strict_equals_continued_on_overlap"] = {
                "strict_complete": int(strict.sum()),
                "per_case_scores_identical": bool(
                    np.array_equal(
                        v[f"loss/{arm}_strict"][strict], v[f"loss/{arm}_continued"][strict]
                    )
                ),
            }
        if cond != "nominal":
            nom = values["nominal"]
            change = {}
            for j, ch in enumerate("EIW"):
                d_snn = (v["snn_late"] - nom["snn_late"])[steady][:, j]
                paired = (v["snn_late_trials"] - nom["snn_late_trials"])[steady][:, :, j]
                se = paired.std(axis=1, ddof=1) / np.sqrt(paired.shape[1])
                item = {
                    "network": obs.t_interval(d_snn),
                    "network_within_graph_se_rms": float(np.sqrt(np.mean(se**2))),
                }
                st = side["reference"]["change_from_nominal"][cond][f"late_{ch}"]
                worst["summary_vs_stored"] = max(
                    worst["summary_vs_stored"], abs(item["network"]["mean"] - st["d_snn"]["mean"])
                )
                ok = (v["valid/theta1"] & nom["valid/theta1"])[steady]
                if ok.all():
                    d_model = (v["late/theta1"] - nom["late/theta1"])[steady][:, j]
                    resolved = np.abs(d_snn) > 2 * se
                    item["theta1"] = {
                        "predicted": float(d_model.mean()),
                        "error": obs.t_interval(d_model - d_snn),
                        "same_sign": f"{int((d_model * d_snn > 0)[resolved].sum())}"
                        f"/{int(resolved.sum())}",
                    }
                    assert item["theta1"]["same_sign"] == st["arms"]["theta1"]["direction_agrees"]
                    worst["summary_vs_stored"] = max(
                        worst["summary_vs_stored"],
                        abs(
                            item["theta1"]["error"]["mean"] - st["arms"]["theta1"]["error"]["mean"]
                        ),
                    )
                else:
                    item["theta1"] = {"predicted": None, "reason": "no theta_1 forecast"}
                change[ch] = item
            entry["late_change_from_nominal"] = change
        report["conditions"][cond] = entry
    report["largest_differences"] = {k: none_if_nan(v) for k, v in worst.items()}
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()
    side, _table = tc.load_table()
    conds = ["nominal", "tauE6p0"] if args.quick else tc.conditions(side)
    clock = time.perf_counter()
    report = rescore(conds)
    print(
        f"source: {report['source']}; {len(conds)} settings in {time.perf_counter() - clock:.1f} s"
    )
    for cond, e in report["conditions"].items():
        m = e["models"]
        line = f"  {cond:8s} theta_1 {m['theta1']['valid']:2d}/48"
        line += " loss " + (
            "   --  "
            if m["theta1"]["loss_mean_over_valid"] is None
            else f"{m['theta1']['loss_mean_over_valid']:.4f}"
        )
        line += f" | C strict {m['C_strict']['valid']:2d}, continued {m['C_continued']['valid']:2d}"
        line += f" | G strict {m['G_strict']['valid']:2d}, continued {m['G_continued']['valid']:2d}"
        d = e["theta1_minus_cell"]
        line += " | theta_1 - cell " + (
            "no common case"
            if d["mean"] is None
            else f"{d['mean']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]"
        )
        print(line)
    if not args.quick:
        for arm in ("C", "G"):
            strict = sum(
                e["models"][f"{arm}_strict"]["valid"] for e in report["conditions"].values()
            )
            cont = sum(
                e["models"][f"{arm}_continued"]["valid"] for e in report["conditions"].values()
            )
            print(f"  {arm}: strict complete {strict} of 672; continued complete {cont} of 672")
    print("largest differences:", report["largest_differences"])
    assert all(v is not None and v < TOLERANCE for v in report["largest_differences"].values())
    out = data.new_run_dir("transfer_rescore")
    data.write_json(out / "rescore.json", report)
    print("written:", (out / "rescore.json").relative_to(data.root()).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
