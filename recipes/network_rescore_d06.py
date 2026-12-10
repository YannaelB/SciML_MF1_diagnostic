"""Recipe: re-score the sealed 24-graph comparison of the network-fitted models.

    python recipes/network_rescore_d06.py            (seconds; bundled per-case results)

From the bundled per-future losses, validity masks and per-trial losses
(``data/figure_cases/d06_per_case.npz``), recompute the model rows, the three primary and
three secondary graph-paired contrasts with their 90 % Student t intervals and margin
readings, the contextual rows and the trial-level standard errors, and compare every number
with the stored full-precision scores of the sealed result. Unavailable scores are written as
``null`` with ``"available": false`` and the reason. Results go to a fresh ``results/runs``
directory.

The trial-level trajectories behind the per-future losses are not bundled (2,304 runs of
10 s); ``data/cohorts/sealed_test.json`` identifies every run, and
``recipes/network_simulate_cohort.py sealed_test`` regenerates any of them (DATASETS.md).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sciml_mf1 import data  # noqa: E402
from sciml_mf1 import observation as obs  # noqa: E402

CK = "results/checkpoints/network"


def score(loss: dict, valid: dict, trial_loss: dict, sampling: np.ndarray, info: dict) -> dict:
    """Rows, planned contrasts and contextual rows from per-future quantities."""
    cases = [(c["graph"], c["history"]) for c in info["cases"]]
    graphs = np.array([g for g, _h in cases])
    keys = {**info["keys"]["primary"], **info["keys"]["context"]}
    fam_loss, fam_valid, fam_trial = {}, {}, {}
    for fam, ks in keys.items():
        fam_loss[fam], fam_valid[fam] = obs.family_loss(loss, valid, ks)
        fam_trial[fam] = np.mean([trial_loss[k] for k in ks], axis=0)
    rows = {}
    for fam in keys:
        complete = bool(fam_valid[fam].all())
        rows[fam] = {
            "loss": obs.mean_over_graphs(fam_loss[fam], graphs) if complete else None,
            "available": complete,
            "valid_futures": int(fam_valid[fam].sum()),
            "futures": len(cases),
            "reason": None if complete else "at least one future has no valid forecast",
        }
    rows["sampling"] = {"loss": obs.mean_over_graphs(sampling, graphs), "available": True}
    contrasts = {}
    for tier in ("primary", "secondary"):
        for a, b in info["contrasts"][tier]:
            c = obs.planned_contrast(
                fam_loss[a], fam_loss[b], fam_valid[a], fam_valid[b], cases, (a, b)
            )
            c["tier"] = tier
            if not c["verdict_withheld"]:
                se = obs.within_graph_se(fam_trial[a], fam_trial[b], graphs)
                c["within_graph_trial_se_mean"] = se["mean"]
            contrasts[f"{a} minus {b}"] = c
    context = {}
    for fam in info["keys"]["context"]:
        ok = fam_valid[fam] & fam_valid["mf1erfc"]
        full = [g for g in sorted(set(graphs.tolist())) if ok[graphs == g].all()]
        sel = np.isin(graphs, full)
        entry = {
            "valid_futures": int(ok.sum()),
            "futures": len(cases),
            "complete_graphs": len(full),
        }
        if len(full) >= 2:
            sub = [c for c, s in zip(cases, sel, strict=True) if s]
            entry["loss_on_complete_graphs"] = obs.mean_over_graphs(fam_loss[fam][sel], graphs[sel])
            c = obs.planned_contrast(
                fam_loss[fam][sel], fam_loss["mf1erfc"][sel], ok[sel], ok[sel], sub
            )
            entry["minus_mf1erfc_on_complete_graphs"] = {
                k: c[k] for k in ("mean", "low", "high", "n_graphs")
            }
        context[fam] = entry
    return {"rows": rows, "contrasts": contrasts, "context": context}


def compare(result: dict, reference: dict) -> float:
    """Largest absolute difference from the stored scores (rows, contrasts, context)."""
    worst = 0.0
    for fam, ref in reference["rows"].items():
        mine = result["rows"][fam]["loss"]
        if (ref is None) != (mine is None):
            raise AssertionError(f"availability of row {fam} differs from the stored result")
        if ref is not None:
            worst = max(worst, abs(mine - ref))
    for name, ref in reference["contrasts"].items():
        mine = result["contrasts"][name]
        if bool(ref["verdict_withheld"]) != bool(mine["verdict_withheld"]):
            raise AssertionError(f"verdict status of {name} differs from the stored result")
        if not ref["verdict_withheld"]:
            for k in ("mean", "low", "high"):
                worst = max(worst, abs(mine[k] - ref[k]))
            worst = max(
                worst,
                abs(mine["within_graph_trial_se_mean"] - ref["within_graph_trial_se_mean"]),
            )
            if mine["readings"] != ref["readings"]:
                raise AssertionError(f"margin readings of {name} differ from the stored result")
    for fam, ref in reference["context"].items():
        mine = result["context"][fam]
        if mine["valid_futures"] != ref["coverage"]["valid_cases"]:
            raise AssertionError(f"coverage of {fam} differs from the stored result")
        if ref.get("loss_on_complete_graphs") is not None:
            worst = max(
                worst, abs(mine["loss_on_complete_graphs"] - ref["loss_on_complete_graphs"])
            )
            for k in ("mean", "low", "high"):
                worst = max(
                    worst,
                    abs(
                        mine["minus_mf1erfc_on_complete_graphs"][k]
                        - ref["minus_mf1erfc_on_complete_graphs"][k]
                    ),
                )
    return worst


def show(result: dict) -> None:
    for fam, r in result["rows"].items():
        value = f"{r['loss']:.6f}" if r["loss"] is not None else "unavailable"
        note = (
            "" if r.get("available", True) else f"  ({r['valid_futures']} of {r['futures']} valid)"
        )
        print(f"  {fam:10s} {value}{note}")
    for name, c in result["contrasts"].items():
        if c["verdict_withheld"]:
            f = c["failing_cases"][0]
            print(f"  {name:26s} withheld: graph {f['graph']} {f['history']} ({f['invalid']})")
        else:
            print(f"  {name:26s} {c['mean']:+.6f} [{c['low']:+.6f}, {c['high']:+.6f}]")


def main() -> int:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    info = data.load_json(data.path("data/figure_cases/d06_cases.json"))
    z = data.load_npz(data.path("data/figure_cases/d06_per_case.npz"))
    names = info["array_names"]
    valid = {k: np.asarray(v, dtype=bool) for k, v in info["valid"].items()}
    loss = {k: z[f"loss/{names[k]}"] for k in valid}
    tl = {k: z[f"trial_loss/{names[k]}"] for k in valid}
    result = {"mode": "bundled per-case results", **score(loss, valid, tl, z["sampling"], info)}
    show(result)
    worst = compare(result, info["reference"])
    result["max_abs_difference_from_stored_scores"] = worst
    print(f"largest difference from the stored full-precision scores: {worst:.2e}")
    out = data.new_run_dir("network_rescore_d06")
    data.write_json(out / "rescore.json", result)
    print("written:", out.relative_to(data.root()).as_posix() + "/rescore.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
