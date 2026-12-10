"""Recipe: fit the cellular quadratic (``quad_start``) to the isolated-cell rows.

    python recipes/cells_fit_quadratic.py --quick     # one ridge value, about 1 s
    python recipes/cells_fit_quadratic.py --full      # the recorded ridge grid, a few seconds

Procedure (``sciml_mf1.fit_cells.fit_quadratic``; settings in ``data/cells/fit_settings.json``,
copied from the frozen protocol of the original study):

* data: ``train`` rows of ``data/cells/cell_rows.csv`` (1,130 RS and 292 FS conditions);
  ``development`` rows choose the ridge value; ``final`` rows are only scored;
* model: ``F = alpha erfc((P . basis(V, S, T) - mu_V) / (sqrt(2) sigma_V)) / (2 tau_V)``, ten
  coefficients ``P`` and a free prefactor ``alpha`` in [0.25, 4] per cell type;
* loss: stratum-weighted rate MSE (Hz^2) + ``lambda`` x the sum of squared second-order
  coefficients (in mV); ``lambda`` in {0, 1e-6, 1e-4, 1e-2};
* starts: inverse-threshold ridge fit, the earlier released quadratic, a 5 % perturbation
  (ML seed 91001, stream ``tfc-start:quad_start:<cell type>:<lambda>``); the lowest training
  objective wins; SciPy ``least_squares`` (trf, analytic Jacobian, tolerances 1e-12).

The result is written to a fresh ``results/runs/cells_fit_quadratic-<time>/`` and compared
with the frozen record ``results/checkpoints/cells/quad_start_b10.json`` (never modified).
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


def main(argv: list[str]) -> int:
    full = "--full" in argv
    circ = circuit.b10()
    rows = fit_cells.load_rows()
    incumbent = data.load_json(data.path("results/checkpoints/cells/released_quadratic_start.json"))
    frozen = data.load_json(data.path("results/checkpoints/cells/quad_start_b10.json"))
    print("cellular quadratic:", "recorded ridge grid" if full else "quick (lambda 0 only)")
    clock = time.perf_counter()
    record, response = fit_cells.fit_quadratic(
        rows, circ, incumbent=incumbent, lambda_grid=None if full else [0.0], log=print
    )
    wall = time.perf_counter() - clock
    out = data.new_run_dir("cells_fit_quadratic")
    data.write_json(out / "fit_record.json", record)
    for ct in ("RS", "FS"):
        new = np.asarray(record["record"]["fits"][ct]["coefficients_V"])
        ref = np.asarray(frozen["fits"][ct]["coefficients_V"])
        err = fit_cells.rate_errors(response, rows, ct, ("final",))
        print(
            f"{ct}: lambda {record['by_type'][ct]['chosen_lambda']:g}, start "
            f"{record['record']['fits'][ct]['selected_start']}, alpha "
            f"{record['record']['fits'][ct]['alpha']:.6f}; max |P - frozen| "
            f"{np.abs(new - ref).max():.1e} V; held-out weighted RMSE "
            f"{err['weighted_rmse_hz']:.4f} Hz on {err['n']} never-fitted conditions"
        )
    print(f"{wall:.1f} s; written to {out.relative_to(data.root()).as_posix()}/fit_record.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
