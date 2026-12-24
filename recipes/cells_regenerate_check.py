"""Measure again a few conditions of the two published isolated-cell tables.

    python recipes/cells_regenerate_check.py --quick            # 4 conditions per group
    python recipes/cells_regenerate_check.py --full             # 24 conditions per group
    python recipes/cells_regenerate_check.py --quick --seed 7   # other random arrivals

The transfer functions of the paper were fitted to firing rates of isolated cells held at a
fixed adaptation. Two tables of such measurements are bundled:

* ``data/cells/cell_rows.csv``: 2,297 conditions under *independent Poisson* input (the data
  of the cellular quadratic, ``th_nn`` and ``rate_nn_raw``);
* ``data/recurrent_inputs/controlled_cells.npz``: 2,297 conditions of the C and G calibration.
  916 of them are rows of the first table, reused; the other 1,381 were measured under
  *generated network-like input*: E-I pairs with a delay and a slowly modulated excitation.

Both tables were measured with the lab's Brian 2 probes, whose random arrivals are not
regenerated here. This recipe repeats the *measurement protocol* on a few conditions of each
table with the NumPy cell of this repository and new random arrivals: cells start at rest,
adaptation held at the condition's ``W``, 0.1 ms steps, 2 s discarded, spikes counted over
10 s, 64 cells per condition. Independent input is drawn by
:func:`sciml_mf1.adex.simulate_cells`; the paired and modulated arrivals by
:func:`sciml_mf1.calibration.generate_arrivals`, which follows the law of the original
generator, and every event of a tick is added at once, as in the original probes.

The check is statistical, not bitwise. For each condition it prints the stored and the new
rate with their standard errors over cells and ``z = (new - stored) / sqrt(SE_new^2 +
SE_stored^2)``. The conditions are chosen from the stored tables alone: within a group (table
and cell type), the rows that fire at 0.5 Hz or more are sorted by stored rate and taken at
equal spacing. A group is called consistent when at least 95 % of its ``|z|`` are below 3 and
the mean ``z`` is within ``3 / sqrt(n)`` of zero.

``--quick`` takes about 20 s and ``--full`` about 1 minute on a laptop (one process, below
1 GB of memory).
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sciml_mf1 import adex, calibration, circuit, data, fit_cells, replay
from sciml_mf1 import fit_input_statistics as fis
from sciml_mf1.circuit import PA

DT = 1e-4  # s, the step of the original probes
DISCARD_S, MEASURE_S = 2.0, 10.0  # the original protocol
N_CELLS = 64  # one batch of the original protocol
CELL_BLOCK = 32  # cells whose arrivals are generated together (memory)
MIN_RATE_HZ = 0.5
Z_LIMIT, MIN_FRACTION = 3.0, 0.95


def spaced(order: np.ndarray, n: int) -> np.ndarray:
    """``n`` entries of ``order`` at equal spacing, first and last included."""
    if order.size <= n:
        return order
    return order[np.unique(np.round(np.linspace(0, order.size - 1, n)).astype(int))]


def choose_independent(cell_type: str, n: int) -> list[dict[str, Any]]:
    """Conditions of the independent-input table, spread over the stored rates."""
    rows = [
        r
        for r in fit_cells.load_rows()
        if r["cell_type"] == cell_type and r["status"] == "ok" and r["rate_hz"] >= MIN_RATE_HZ
    ]
    order = np.argsort([r["rate_hz"] for r in rows], kind="stable")
    return [
        {
            "id": rows[i]["condition_id"],
            "f_e": rows[i]["f_e_hz"],
            "f_i": rows[i]["f_i_hz"],
            "w_pa": rows[i]["w_pA"] if cell_type == "RS" else 0.0,
            "stored_rate_hz": rows[i]["rate_hz"],
            "stored_se_hz": rows[i]["se_hz"],
            "stored_n_cells": rows[i]["n_cells"],
        }
        for i in spaced(order, n)
    ]


def choose_controlled(cell_type: str, n: int, circ: circuit.Circuit) -> list[dict[str, Any]]:
    """Conditions measured under a paired or modulated law, spread over the stored rates."""
    t = fis.load_rows()
    keep = (
        (t["cell_type"] == cell_type)
        & (t["origin"] != "adr0017")  # those rows are the independent-input table again
        & ((t["c"] > 0) | (t["a_e"] > 0))
        & (t["rate"] >= MIN_RATE_HZ)
        & (t["se"] > 0)
    )
    index = np.flatnonzero(keep)
    index = spaced(index[np.argsort(t["rate"][index], kind="stable")], n)
    out = []
    for i in index:
        out.append(
            {
                "id": str(t["id"][i]),
                "f_e": float(t["f_e"][i]),
                "f_i": float(t["f_i"][i]),
                "w_pa": float(t["w_pa"][i]),
                "lambda_rec_e": float(t["lambda_rec_e"][i]),
                "lambda_rec_i": float(t["lambda_rec_i"][i]),
                # the arrivals that are not recurrent come from outside (Hz)
                "lambda_ext_e": max(circ.k_e * float(t["f_e"][i]) - float(t["lambda_rec_e"][i]), 0),
                "lambda_ext_i": max(circ.k_i * float(t["f_i"][i]) - float(t["lambda_rec_i"][i]), 0),
                "c": float(t["c"][i]),
                "delay_ms": float(t["delay_ms"][i]),
                "a_e": float(t["a_e"][i]),
                "tau_c_ms": float(t["tau_c_ms"][i]),
                "ren_rate_hz": 0.0,  # unpaired inhibition is Poisson in the C and G calibration
                "ren_dead_ms": 0.0,
                "ren_shape": 1.0,
                "stored_rate_hz": float(t["rate"][i]),
                "stored_se_hz": float(t["se"][i]),
                "stored_n_cells": int(t["n_cells"][i]),
            }
        )
    return out


def measure_independent(cell: Any, rows: list[dict], circ: circuit.Circuit, rng: Any) -> tuple:
    run = adex.simulate_cells(
        cell,
        [r["f_e"] for r in rows],
        [r["f_i"] for r in rows],
        [r["w_pa"] for r in rows],
        k_e=circ.k_e,
        k_i=circ.k_i,
        n_cells=N_CELLS,
        measure=MEASURE_S,
        discard=DISCARD_S,
        dt=DT,
        seed=rng,
    )
    return run.rate_hz, run.se_hz


def measure_controlled(cell: Any, rows: list[dict], rng: Any) -> tuple:
    settle, n_ticks = round(DISCARD_S / DT), round((DISCARD_S + MEASURE_S) / DT)
    shape = (len(rows) * N_CELLS, n_ticks)
    # Fortran order: the cell loop reads one tick (a column) at a time
    counts = {name: np.zeros(shape, dtype=np.uint8, order="F") for name in ("Ge", "Gi")}
    for j, row in enumerate(rows):
        for first in range(0, N_CELLS, CELL_BLOCK):
            a = calibration.generate_arrivals(row, CELL_BLOCK, n_ticks, rng)
            block = slice(j * N_CELLS + first, j * N_CELLS + first + CELL_BLOCK)
            for name, parts in (
                ("Ge", ("paired_e", "unpaired_e", "external_e")),
                ("Gi", ("paired_i", "unpaired_i", "external_i")),
            ):
                total = sum(a[part] for part in parts)
                if total.max(initial=0) > 255:
                    raise OverflowError("More than 255 events on one tick.")
                counts[name][block] = total
    out = replay.replay(
        cell,
        external=counts,
        start={"v": np.full(shape[0], cell.v_init), "Ge": 0.0, "Gi": 0.0},
        held_w=np.repeat([r["w_pa"] * PA for r in rows], N_CELLS),
    )
    spikes = np.array([np.count_nonzero(t >= settle) for t in out["spike_ticks"]])
    rates = spikes.reshape(len(rows), N_CELLS) / MEASURE_S
    return rates.mean(axis=1), rates.std(axis=1, ddof=1) / math.sqrt(N_CELLS)


def summary(rows: list[dict]) -> dict[str, Any]:
    z = np.array([r["z"] for r in rows])
    inside = float(np.mean(np.abs(z) < Z_LIMIT))
    bound = Z_LIMIT / math.sqrt(z.size)
    return {
        "conditions": int(z.size),
        "fraction_abs_z_below_3": inside,
        "mean_z": float(z.mean()),
        "mean_z_bound": bound,
        "largest_abs_z": float(np.abs(z).max()),
        "mean_new_minus_stored_hz": float(
            np.mean([r["new_rate_hz"] - r["stored_rate_hz"] for r in rows])
        ),
        "consistent": bool(inside >= MIN_FRACTION and abs(z.mean()) <= bound),
    }


def main(argv: list[str]) -> int:
    clock = time.perf_counter()
    per_group = 24 if "--full" in argv else 4
    seed = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 1
    circ = circuit.b10()  # held-adaptation cells do not read b
    result: dict[str, Any] = {
        "protocol": {
            "dt_s": DT,
            "discard_s": DISCARD_S,
            "measure_s": MEASURE_S,
            "cells_per_condition": N_CELLS,
            "seed": seed,
            "rule": f"consistent: >= {MIN_FRACTION:.0%} of |z| < {Z_LIMIT:g} and "
            f"|mean z| <= {Z_LIMIT:g} / sqrt(n)",
        },
        "groups": {},
    }
    groups = [
        (table, cell_type)
        for table in ("independent", "controlled")
        for cell_type in ("RS", "FS")
    ]  # fmt: skip
    for g, (table, cell_type) in enumerate(groups):
        cell = circ.cell(cell_type)
        rng = np.random.default_rng([seed, g])
        if table == "independent":
            rows = choose_independent(cell_type, per_group)
            rate, se = measure_independent(cell, rows, circ, rng)
        else:
            rows = choose_controlled(cell_type, per_group, circ)
            rate, se = measure_controlled(cell, rows, rng)
        print(f"\n{table} input, {cell_type} cells ({len(rows)} conditions)")
        print("  stored Hz (SE, cells)      new Hz (SE)        z    condition")
        for row, r, s in zip(rows, rate, se, strict=True):
            row["new_rate_hz"], row["new_se_hz"] = float(r), float(s)
            row["z"] = float((r - row["stored_rate_hz"]) / math.hypot(s, row["stored_se_hz"]))
            print(
                f"  {row['stored_rate_hz']:8.3f} ({row['stored_se_hz']:.3f}, "
                f"{row['stored_n_cells']:3d})   {r:8.3f} ({s:.3f})  {row['z']:+6.2f}    {row['id']}"
            )
        s = summary(rows)
        print(
            f"  |z| < 3: {s['fraction_abs_z_below_3']:.0%}; mean z {s['mean_z']:+.2f} "
            f"(bound {s['mean_z_bound']:.2f}); mean difference "
            f"{s['mean_new_minus_stored_hz']:+.3f} Hz; consistent: {s['consistent']}"
        )
        result["groups"][f"{table}/{cell_type}"] = {"summary": s, "conditions": rows}
    result["consistent"] = all(g["summary"]["consistent"] for g in result["groups"].values())
    result["wall_s"] = time.perf_counter() - clock
    out = data.new_run_dir("cells_regenerate_check")
    data.write_json(out / "check.json", result)
    print(f"\nall groups consistent: {result['consistent']}  ({result['wall_s']:.0f} s)")
    print(f"written: {out.relative_to(data.root()).as_posix()}/check.json")
    return 0 if result["consistent"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
