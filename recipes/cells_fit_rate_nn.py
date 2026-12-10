"""Recipe: fit ``rate_nn_raw``, the direct neural rate function, to the isolated-cell rows.

    python recipes/cells_fit_rate_nn.py --quick   # hidden 32, ridge 1e-6: 4 fits, about 1 min
    python recipes/cells_fit_rate_nn.py --full    # the recorded grid: 16 fits, a few minutes

Procedure (``sciml_mf1.fit_cells.fit_neural``; settings in ``data/cells/fit_settings.json``):

* data and loss: the same ``train`` rows, strata weights and rate MSE as the cellular
  quadratic; ``development`` rows choose (hidden width, ridge, start);
* model: ``F = softplus(g(z))`` Hz with ``g = c + v^T tanh(A z + a)`` and ``z`` the raw inputs
  ``(f_e, f_i, W)`` (FS: ``(f_e, f_i)``) standardized by the training means and SDs (Hz, Hz,
  pA): no voltage moments, no erfc, no prefactor;
* grid: hidden 16 and 32; ridge 1e-6 and 1e-3; two random starts (ML seed 91001, stream
  ``tfc-mlp:rate_nn_raw:<type>:<hidden>:<ridge>:<start>``); the output bias starts at
  ``softplus^-1`` of the weighted mean training rate;
* optimizer: SciPy ``least_squares`` (trf, analytic Jacobian, tolerances 1e-10, at most 2000
  evaluations).

The frozen record selected hidden 32 and ridge 1e-6 for both cell types, so the quick grid
contains the frozen choices. Results go to a fresh ``results/runs/cells_fit_rate_nn_raw-<time>/``.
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

ARM = "rate_nn_raw"
QUICK = {"hidden": [32], "ridge": [1e-6]}


def main(argv: list[str]) -> int:
    full = "--full" in argv
    circ = circuit.b10()
    rows = fit_cells.load_rows()
    frozen = data.load_json(data.path(f"results/checkpoints/cells/{ARM}_b10.json"))
    print(f"{ARM}:", "recorded grid" if full else f"quick grid {QUICK}")
    clock = time.perf_counter()
    record, response = fit_cells.fit_neural(
        rows, circ, arm=ARM, log=print, **({} if full else QUICK)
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
