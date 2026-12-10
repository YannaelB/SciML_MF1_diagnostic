"""Shared loaders of the physiological-transfer recipes (``recipes/transfer_*.py``).

The transfer study: 14 conditions (nominal, five b_E, four tau_e, four tau_i) x 48 cases
(graphs 225-236 x 4 histories), 12 trials per case; the two local refits use graphs 237-240.
Everything here reads bundled files; nothing is written.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sciml_mf1 import circuit, data, drives, mf1  # noqa: E402
from sciml_mf1 import observation as obs  # noqa: E402
from sciml_mf1 import transfer_functions as tf  # noqa: E402

CHECKPOINTS = "results/checkpoints"
#: per-case forecast sets of the bundled table (companion keys)
ARMS = (
    "cell",
    "theta1",
    "offset",
    "mlptf_s141001",
    "mlptf_s141002",
    "mlptf_s141003",
    "x1mlp",
    "th_nn",
    "C_strict",
    "G_strict",
    "tvbsim",
    "C_continued",
    "G_continued",
)


def load_table() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The sidecar (conditions, cases, histories, references) and the per-case arrays."""
    side = data.load_json(data.path("data/figure_cases/transfer_cases.json"))
    table = data.load_npz(data.path("data/figure_cases/transfer_cases.npz"))
    return side, table


def conditions(side: dict[str, Any]) -> list[str]:
    return [c["name"] for c in side["conditions"]]


def case_drives(side: dict[str, Any]) -> list[drives.Drive]:
    """The known input of the 48 assessment cases, in forecast time."""
    return [
        drives.forecast_drive({"name": c["history"], **side["histories"][c["history"]]})
        for c in side["cases"]
    ]


def frozen_quadratic() -> tuple[dict[str, Any], np.ndarray]:
    """The cellular quadratic record and theta_1's 20 corrections (V; RS then FS)."""
    record = data.load_json(data.path(f"{CHECKPOINTS}/network/theta1.json"))
    theta1 = np.concatenate([record["correction_V"]["RS"], record["correction_V"]["FS"]])
    return record["base"], theta1


def strict_quadratic(circ: circuit.Circuit, rows: list[tuple]) -> dict[Any, tuple]:
    """One strict MF1 rollout of several (label, corrections_V, x0, Drive, b_E in A) rows."""
    cell_record, _theta1 = frozen_quadratic()
    base = tf.load_response(cell_record, circ)
    th = np.array([r[1] for r in rows])
    stacked = tf.QuadraticErfc(
        circ,
        {"RS": base.coefficients["RS"] + th[:, :10], "FS": base.coefficients["FS"] + th[:, 10:]},
        base.alpha,
        base.support,
    )
    bins, valid_bins = mf1.rollout(
        stacked,
        np.array([r[2] for r in rows]),
        [r[3] for r in rows],
        b_e=np.array([r[4] for r in rows]),
        tau_w=circ.tau_w,
    )
    out = {}
    for label in dict.fromkeys(r[0] for r in rows):
        i = [j for j, r in enumerate(rows) if r[0] == label]
        out[label] = (bins[i], valid_bins[i])
    return out


def contrast_on_common(a: np.ndarray, b: np.ndarray, both: np.ndarray, graphs: np.ndarray) -> dict:
    """Paired difference a - b per graph over the cases both completed; t interval over graphs."""
    diffs = [
        float(np.mean(a[m] - b[m]))
        for g in sorted(set(graphs.tolist()))
        if (m := both & (graphs == g)).any()
    ]
    return {"cases": int(both.sum()), **obs.t_interval(diffs)}


def refit_training(side: dict[str, Any], cond: str) -> dict[str, Any]:
    """Training cohort of one local refit: starts, trial-mean targets, definitions, graphs."""
    meta = side["refits"][cond]
    panels = data.load_npz(data.path("data/figure_cases/transfer_refit_panels.npz"))
    cases = meta["training_cases"]
    return {
        "meta": meta,
        "graphs": np.array([c["graph"] for c in cases]),
        "definitions": [
            {"name": c["history"], **meta["training_histories"][c["history"]]} for c in cases
        ],
        "x0": panels[f"{cond}/training_x0"],
        "targets": panels[f"{cond}/training_snn_mean"],
        "assessment_snn_mean": panels[f"{cond}/assessment_snn_mean"],
        "assessment_x0": panels[f"{cond}/assessment_x0"],
        "refit_loss_reference": panels[f"{cond}/refit_loss_reference"],
    }
