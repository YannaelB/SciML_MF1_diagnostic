"""Recipe: fit ``th_nn``, the neural effective threshold, to the isolated-cell rows.

    python recipes/cells_fit_th_nn.py --quick    # hidden width 16 only: 8 fits, about 1 min
    python recipes/cells_fit_th_nn.py --full     # the recorded grid: 16 fits, about 5 min

Procedure (``sciml_mf1.fit_cells.fit_neural``; settings in ``data/cells/fit_settings.json``):

* data and loss: the same ``train`` rows, strata weights and rate MSE as the cellular
  quadratic; ``development`` rows choose (hidden width, ridge, start);
* model: ``V_thr = g(V, S, T)`` mV with ``g = c + v^T tanh(A x + a)`` inside the same erfc
  expression; the prefactor ``alpha`` is frozen at the cellular quadratic's value per type;
* grid: hidden 16 and 32; ridge 1e-6 and 1e-3 on the weights ``A`` and ``v``; two random
  starts (ML seed 91001, stream ``tfc-mlp:th_nn:<type>:<hidden>:<ridge>:<start>``); the
  output bias starts at the weighted mean inverted threshold;
* optimizer: SciPy ``least_squares`` (trf, analytic Jacobian, tolerances 1e-10, at most 2000
  evaluations; a fit stopped by that budget is labelled budget-limited and kept).

The frozen record selected hidden 16 for both cell types, so the quick grid contains the
frozen choices. Results go to a fresh ``results/runs/cells_fit_th_nn-<time>/``.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# The original fits ran with one linear-algebra thread. A threaded BLAS changes the last bits
# of matrix products, and a long optimization then follows another path (same selection and
# held-out error, different weights). Set before NumPy is imported.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sciml_mf1 import circuit, data, fit_cells  # noqa: E402

ARM = "th_nn"
QUICK = {"hidden": [16]}


def main(argv: list[str]) -> int:
    full = "--full" in argv
    circ = circuit.b10()
    rows = fit_cells.load_rows()
    quad = data.load_json(data.path("results/checkpoints/cells/quad_start_b10.json"))
    frozen = data.load_json(data.path(f"results/checkpoints/cells/{ARM}_b10.json"))
    alpha = {ct: quad["fits"][ct]["alpha"] for ct in ("RS", "FS")}
    print(f"{ARM}:", "recorded grid" if full else f"quick grid {QUICK}")
    clock = time.perf_counter()
    record, response = fit_cells.fit_neural(
        rows, circ, arm=ARM, frozen_alpha=alpha, log=print, **({} if full else QUICK)
    )
    wall = time.perf_counter() - clock
    out = data.new_run_dir(f"cells_fit_{ARM}")
    data.write_json(out / "fit_record.json", record)
    for ct in ("RS", "FS"):
        new = np.asarray(record["record"]["fits"][ct]["theta"])
        ref = np.asarray(frozen["fits"][ct]["theta"])
        same = "different architecture"
        if new.shape == ref.shape:
            same = f"max |theta - frozen| {np.abs(new - ref).max():.1e}"
        err = fit_cells.rate_errors(response, rows, ct, ("final",))
        print(
            f"{ct}: selected {record['by_type'][ct]['selected']} (frozen: "
            f"{frozen['lineage']['selected'][ct]}); {same}; held-out weighted RMSE "
            f"{err['weighted_rmse_hz']:.4f} Hz on {err['n']} never-fitted conditions"
        )
    print(f"{wall:.0f} s; written to {out.relative_to(data.root()).as_posix()}/fit_record.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
