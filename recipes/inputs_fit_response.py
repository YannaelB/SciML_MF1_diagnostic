"""Refit the C / G transfer functions (and the two controls) on the controlled cells.

    python recipes/inputs_fit_response.py --quick     # C and G, RS and FS (seconds)
    python recipes/inputs_fit_response.py --full      # + independent and pooled arms, the
                                                      #   calibration supports and all scores

Data: ``data/recurrent_inputs/controlled_cells.npz`` (bundled): isolated cells with held
adaptation under generated input laws, 64 to 256 cells x 10 s per condition (the column
``n_cells``; ``DATASETS.md`` gives the composition of the table). The simulation of those
cells was the expensive part of the study; the fit itself takes about 0.1 s per arm and cell
type, so ``--quick`` and ``--full`` run the same code on the same rows and differ only in how
many arms they fit.

Recorded settings (lab protocol ``correlated_input_refinement``, section ``fits``): rate mean
squared error; ten quadratic threshold coefficients, a free prefactor ``alpha`` in
[0.25, 4] and, for C, the three input-law terms; ridge on the non-affine coefficients chosen
from {0, 1e-4, 1e-2} by the validation rate error; start from the least-squares fit of the
inverted thresholds; trust-region least squares with an analytic Jacobian, at most 4,000
evaluations; training rows = roles ``train`` and ``extension``, stress rows weight 0; the
``independent`` arm sees ``rho = 0`` rows only.

Output: a fresh ``results/runs/inputs_fit_response-<time>/`` with the fitted records, the
scores by role and stratum and the comparison with the frozen records. Nothing bundled is
overwritten.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sciml_mf1 import circuit, data
from sciml_mf1 import fit_input_statistics as fit
from sciml_mf1 import input_statistics as ist


def main(argv: list[str]) -> int:
    full = "--full" in argv
    arms = ("independent", "pooled", "C", "G") if full else ("C", "G")
    rows = fit.load_rows()
    frozen = data.load_json(data.path(ist.CHECKPOINT))
    circ = circuit.b10()
    out = data.new_run_dir("inputs_fit_response")
    result: dict = {"tf": {}, "scores": {}, "supports": {}, "against_frozen": {}}
    clock = time.perf_counter()
    for cell_type in ("RS", "FS"):
        cell = circ.cell(cell_type)
        population = "E" if cell_type == "RS" else "I"
        for arm in arms:
            key = f"{arm}/{cell_type}"
            record = fit.fit_response(arm, cell, rows)
            tf = ist.ArmTF.from_record(record)
            result["tf"][key] = record
            train, val = fit.split(rows, population, arm)
            scores = {}
            for role in ("train", "extension", "validation", "confirmation"):
                sel = (rows["population"] == population) & (rows["role"] == role)
                for stratum in ("network", "independent", "stress"):
                    sub = fit.take(rows, sel & (rows["stratum_v2"] == stratum))
                    scores[f"{role}/{stratum}"] = fit.row_scores(tf, cell, sub)
            result["scores"][key] = scores
            if full:
                result["supports"][key] = fit.support_record(tf, cell, train, val)
            ref = frozen["tf"][key]
            d = np.abs(np.array(record["coefficients_V"]) - np.array(ref["coefficients_V"]))
            result["against_frozen"][key] = {
                "max_abs_coefficient_difference_mV": float(d.max() * 1e3),
                "alpha_difference": float(record["alpha"] - ref["alpha"]),
                "same_ridge": bool(record["lambda"] == ref["lambda"]),
            }
            if full:
                sup = result["supports"][key]
                result["against_frozen"][key]["same_support_radius"] = bool(
                    sup["radius"] == frozen["supports"][key]["radius"]
                )
            conf = scores["confirmation/network"]
            print(
                f"{key:15s} ridge {record['lambda']:g}  alpha {record['alpha']:.4f}  "
                f"train RMSE {record['training']['rmse_hz']:.3f} Hz  "
                f"confirmation (network rows) {conf.get('rmse_hz', float('nan')):.3f} Hz  "
                f"max |coefficient - frozen| {d.max() * 1e3:.1e} mV"
            )
    result["wall_s"] = time.perf_counter() - clock
    data.write_json(out / "response_fits.json", result)
    print(f"written: {out.relative_to(data.root()).as_posix()}/response_fits.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
