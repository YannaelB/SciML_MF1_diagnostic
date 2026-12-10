"""Refit the b10 statistics map (state -> paired fraction and modulation depth).

    python recipes/inputs_fit_map.py --quick     # the frozen structure, coefficients only
    python recipes/inputs_fit_map.py --full      # also the graph-held-out structure selection

Data: ``data/recurrent_inputs/statistics_map_points_b10.npz`` (bundled): one point per
stationary training network (graphs 58 / 59, 8 backgrounds, 2 seeds) and per 50 ms window of
the evoked training cohorts, with the measured paired fraction ``rho`` and depth ``a_e`` of
the recurrent arrivals at 128 E and 128 I targets. No firing-rate error enters this fit and
no development or final graph contributed a point.

Recorded settings (lab protocol ``correlated_input_refinement``, section
``statistics_map``): each output is ``upper * sigmoid(beta . phi(z))`` with ``upper`` 1
(``rho``) and 0.95 (``a_e``); weighted least squares (weights = trial-seconds) with a ridge
1e-4 on the non-intercept coefficients; one structure per output for both target
populations, chosen along constant -> linear(nu_E, nu_I) -> + q_rec -> (+ W) -> quadratic by
the graph-held-out error (a step needs more than two standard errors of the paired unit
differences); the pair delay and ``tau_c`` are frozen training values.

Both modes take about a second. Output: a fresh ``results/runs/inputs_fit_map-<time>/``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sciml_mf1 import data
from sciml_mf1 import fit_input_statistics as fit
from sciml_mf1 import input_statistics as ist


def main(argv: list[str]) -> int:
    full = "--full" in argv
    points = fit.load_points()
    frozen = data.load_json(data.path(ist.CHECKPOINT))["maps"]
    ref = {p: frozen[f"b10/{p}"] for p in ("E", "I")}
    delay = {p: ref[p]["delay_ticks"] for p in ref}
    tau_c = {p: ref[p]["tau_c_s"] for p in ref}
    out = data.new_run_dir("inputs_fit_map")
    clock = time.perf_counter()
    if full:
        maps, report = fit.fit_map(points, delay_ticks=delay, tau_c_s=tau_c)
    else:  # the frozen structure: refit the coefficients only
        pooled = [p for pts in points.values() for p in pts]
        mean, scale = fit.standardize(pooled, fit.MAP_FEATURES)
        maps, report = {}, {"structure": "frozen (run --full for the selection)"}
        for pop, pts in points.items():
            outs = {}
            for name, o in ref[pop]["outputs"].items():
                beta = fit.fit_output(
                    fit.standardized(pts, o["features"], mean, scale),
                    np.array([p[name] for p in pts]),
                    np.array([p["weight"] for p in pts]),
                    order=o["order"],
                    upper=float(o["upper"]),
                    ridge=fit.MAP_RIDGE,
                )
                outs[name] = {**o, "beta": beta.tolist()}
            maps[pop] = {**ref[pop], "outputs": outs}
    for pop in ("E", "I"):
        for name in ("rho", "a_e"):
            a, b = maps[pop]["outputs"][name], ref[pop]["outputs"][name]
            same = a["order"] == b["order"] and list(a["features"]) == list(b["features"])
            d = float(np.max(np.abs(np.array(a["beta"]) - np.array(b["beta"])))) if same else None
            print(
                f"{pop} targets, {name}: {a['order']} of {list(a['features'])}; "
                f"same structure as frozen: {same}; max |beta - frozen|: {d}"
            )
    data.write_json(
        out / "statistics_map.json",
        {"maps": maps, "report": report, "wall_s": time.perf_counter() - clock},
    )
    print(f"written: {out.relative_to(data.root()).as_posix()}/statistics_map.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
