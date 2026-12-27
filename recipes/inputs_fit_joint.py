"""Refit the published J from the measurements of its original calibration.

    python recipes/inputs_fit_joint.py --quick    # every stage, bounded (about 10 s)
    python recipes/inputs_fit_joint.py --full     # the complete procedure (about 30 s)

This is the calibration of the J that the paper uses (Figures 2 and 4), on the measurements
of the original study. It is not the teaching calibration of notebook 01, which runs the same
estimators on new, small simulations and is not expected to return the published numbers.

Data: ``data/joint_calibration/`` (bundled; ``record.json`` there describes every array and
the declared settings):

* ``training_runs.npz``: 40 stationary training networks (graphs 58 / 59, adaptation
  increments 0, 10, 30, 60 and 100 pA), recurrent-arrival summaries of 128 sampled neurons
  per population and the spike counts of every neuron;
* ``renewal_curves.npz``: 320 lag curves of recurrent inhibition (160 networks of the
  earlier stationary study, two target populations);
* ``controlled_cells.npz`` and ``cell_realisations.npz``: 1,392 designed conditions of
  isolated RS and FS cells at held adaptation, 1,348 simulated, with the spike count of each
  of the 27,456 simulated cells.

What is fitted (``sciml_mf1.fit_joint_response`` holds the procedure, one function per item):

1. the E-I pair delay, the paired fraction and the depth and correlation time of the slow
   modulation of every training network; the statistics map from the network state to the
   paired fraction and the depth; the dispersion law of the presynaptic rates;
2. the renewal law of the unpaired recurrent inhibition (rate factor, gamma shape, dead time);
3. the cell response of RS and FS: the erfc template with a ten-coefficient quadratic
   threshold and the prefactor fixed at 1, least squares on the measured rates (179 RS and
   118 FS conditions), the ridge chosen on validation conditions. ``--full`` also makes the
   two control fits (F1: independent conditions; F2: + pair probes) and repeats the original
   selection. F3 (+ the network law) has the lowest validation error for both cell types and
   is the fit of the published J; its gain over F1 is resolved for FS and not for RS, as in
   the original record.

No published fitted value is used as a target or as a start. The frozen J
(``results/checkpoints/joint_response/frozen.json``) and the values recorded by the original
code (``data/joint_calibration/lab_reference.json``) are opened only after the fits, to set
them side by side. Four decisions taken upstream on material that is not bundled are read as
declared settings and listed as inherited in the output (``fit_joint_response.INHERITED``).
The network and cell simulations are not repeated: the arrays are their retained summaries
(``recipes/cells_regenerate_check.py`` re-simulates sample conditions of the other cell
tables with the public generator).

The refit reproduces the published parameters to numerical precision, except for the
inhibitory renewal law, whose objective admits several nearly equivalent local minima.
See DATASETS.md for the quantitative comparison.


``--quick`` fits the renewal law on every fourth curve and skips the control fits and the
selection; its renewal numbers are therefore reported without a verdict. Everything else is
the full procedure.

Output: a fresh ``results/runs/inputs_fit_joint-<time>/`` with ``refit.json`` (a record that
``JointResponse.from_record`` reads), ``comparison.json`` (every refitted quantity beside the
frozen one, with its tolerance and the reason for it) and ``report.json`` (counts, decisions
and rates). Nothing bundled is overwritten. Exit status 1 if a count or a compared quantity
is outside its tolerance.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sciml_mf1 import data
from sciml_mf1 import fit_joint_response as fjr
from sciml_mf1 import joint_response as jr

#: Counts stated for the original calibration (manuscript, cost table and Methods).
EXPECTED_COUNTS = {
    "simulated conditions": 1348,
    "cell realisations": 27456,
    "fitted RS conditions": 179,
    "fitted FS conditions": 118,
    "network runs of the statistics map": 40,
}


def counts(ms: dict, result: dict) -> dict[str, int]:
    """The counts of the calibration, taken from the arrays and from the fits themselves."""
    cells, tf = ms["cells"], result["record"]["candidate"]["tf"]
    return {
        "simulated conditions": int(np.sum(cells["status"] == "simulated")),
        "cell realisations": int(ms["realisations"]["spikes"].size),
        "fitted RS conditions": int(tf["RS"]["training"]["rows"]),
        "fitted FS conditions": int(tf["FS"]["training"]["rows"]),
        "network runs of the statistics map": int(ms["runs"]["run"].size),
    }


def plain(obj):
    """NumPy scalars and arrays as plain Python values (for the JSON reports)."""
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj.item() if isinstance(obj, np.generic) else obj


def short(value) -> str:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:.6g}"
    return f"[{len(value)} values]" if isinstance(value, (list, tuple)) else "{...}"


def main(argv: list[str]) -> int:
    if ("--quick" in argv) == ("--full" in argv):
        print(__doc__)
        return 2
    quick = "--quick" in argv
    clock = time.perf_counter()
    ms = fjr.load()
    print("refitting J from data/joint_calibration", "(quick)" if quick else "(full)")
    result = fjr.refit(ms, quick=quick, progress=lambda line: print("  stage", line))

    record, cand = result["record"], result["record"]["candidate"]
    print("\nInput statistics of the 40 training networks")
    for p in fjr.POPULATIONS:
        m = record["maps"][p]
        print(
            f"  {p} targets: pair delay {m['delay_ticks'] * 0.1:.1f} ms, correlation time of "
            f"the slow modulation {m['tau_c_s'] * 1e3:.2f} ms, dispersion law "
            f"CV^2 = {cand['cv_law'][p]['a']:.4f} nu_E^{cand['cv_law'][p]['c']:.4f}"
        )
    law = cand["predictor"]
    print(
        f"  renewal law ({result['renewal']['curves']} curves): rate factor h {law['h']:.4f}, "
        f"shape k {law['k']:.4f}, dead time {law['dead_time_s'] * 1e3:.3f} ms"
    )
    print("\nCell responses (erfc template, quadratic threshold, prefactor 1)")
    for ct in ("RS", "FS"):
        r, tf = result["responses"][ct], cand["tf"][ct]
        line = (
            f"  {ct}: fit {r['selected']}, mean {r['mean']}, ridge {tf['lambda']:g}, "
            f"{tf['training']['rows']} fitted and {tf['training']['validation_rows']} validation "
            f"conditions, training RMSE {tf['training']['rmse_hz']:.3f} Hz"
        )
        if not quick:
            rmse = r["validation_law_rows_rmse_hz"]
            line += (
                "; validation RMSE on the network-law conditions "
                + ", ".join(f"{k} {v:.3f}" for k, v in rmse.items())
                + f" Hz; cell gate {'passed' if r['cell_gate']['passed'] else 'not passed'}"
            )
        print(line)

    # Only now is the frozen model opened.
    frozen = data.load_json(data.path(jr.CHECKPOINT))
    lab = data.load_json(data.path(f"{fjr.DATA_DIR}/lab_reference.json"))
    rows = fjr.compare(result, frozen, renewal=ms["renewal"], lab=lab)
    rates = {
        law: fjr.rate_differences(record, frozen, ms["runs"], renewal_law=law)
        for law in ("published", "refit")
    }
    found = counts(ms, result)

    print("\nCounts (from the arrays and the fits)")
    bad_counts = 0
    for name, expected in EXPECTED_COUNTS.items():
        ok = found[name] == expected
        bad_counts += not ok
        print(f"  {name:38s} {found[name]:6d}   stated {expected:6d}   {'ok' if ok else 'DIFFERS'}")

    print("\nRefit beside the frozen J")
    print(f"  {'quantity':46s} {'difference':>11s} {'tolerance':>10s}  verdict")
    outside = 0
    for row in rows:
        if row["kind"] == "decision":
            verdict = "equal" if row["within"] else "DIFFERS"
            shown = f"{short(row['refit']):>11s} {'=':>10s}"
        else:
            verdict = {True: "within", False: "OUTSIDE", None: "not judged"}[row["within"]]
            if row["kind"] == "local minimum":
                verdict = "another local minimum, see below"
            tolerance = "" if row["tolerance"] is None else f"{row['tolerance']:.0e}"
            shown = f"{row['difference']:11.2e} {tolerance:>10s}"
        outside += row["within"] is False
        print(f"  {row['quantity'][:46]:46s} {shown}  {verdict} {row['unit']}")
    print(f"\nOpen-loop rates of J at the {rates['refit']['states']} training-network states")
    rate_ok = True
    for law, tolerance, label in (
        ("published", fjr.TOLERANCES["rate_hz"], "refit with the published renewal law"),
        ("refit", fjr.TOLERANCES["renewal_rate_hz"], "refit with its own renewal law"),
    ):
        r = rates[law]
        d, mean = r["max_abs_difference_hz"], r["mean_abs_difference_hz"]
        ok = r["defined_in_both"] == r["states"] and r["flags_identical"]
        judged = law == "published" or not quick
        if judged:
            ok = ok and max(d["E"], d["I"]) <= tolerance
        rate_ok = rate_ok and ok
        print(
            f"  {label:38s} largest |difference from frozen| {d['E']:.1e} Hz (E), "
            f"{d['I']:.1e} Hz (I); mean {mean['E']:.1e}, {mean['I']:.1e} Hz; "
            + (f"tolerance {tolerance:g} Hz: " if judged else "not judged (quick): ")
            + ("within" if ok else "OUTSIDE")
        )
    if not quick:
        fitted, pinned = result["renewal"]["fitted"], result["renewal"]["pinned"]
        ref = frozen["candidate"]["predictor"]
        published_cost = fjr.renewal_cost(ms["renewal"], ref["h"], ref["k"], ref["dead_time_s"])
        print(
            "\nRenewal law. Dead time pinned at 5 ms: one minimum, "
            f"h {pinned['h']:.4f}, k {pinned['k']:.4f}, cost {pinned['cost']:.2f}. Dead time "
            f"fitted: this run stops at {fitted['dead_time_s'] * 1e3:.3f} ms "
            f"(h {fitted['h']:.4f}, k {fitted['k']:.4f}, cost {fitted['cost']:.3f}); the "
            f"published law is {ref['dead_time_s'] * 1e3:.3f} ms (h {ref['h']:.4f}, "
            f"k {ref['k']:.4f}, cost {published_cost:.3f} on the same curves). Both are local "
            "minima of the same objective (one per 6.25 microseconds of dead time); the fit "
            "does not tell them apart."
        )

    print("\nInherited, not refitted here")
    for name, text in fjr.INHERITED.items():
        print(f"  - {name}: {text}")

    out = data.new_run_dir("inputs_fit_joint")
    data.write_json(out / "refit.json", fjr.with_domain(record, frozen))
    data.write_json(
        out / "comparison.json",
        plain({"quantities": rows, "tolerance_reasons": fjr.TOLERANCE_REASONS, "rates": rates}),
    )
    data.write_json(
        out / "report.json",
        plain(
            {
                "mode": "quick" if quick else "full",
                "counts": found,
                "stated_counts": EXPECTED_COUNTS,
                "stage_seconds": result["seconds"],
                "wall_s": time.perf_counter() - clock,
                "delay": result["delay"],
                "slow": result["slow"],
                "map_report": result["map_report"],
                "renewal": result["renewal"],
                "responses": {
                    ct: {k: v for k, v in r.items() if k not in ("fit", "fits")}
                    for ct, r in result["responses"].items()
                },
                "inherited": fjr.INHERITED,
            }
        ),
    )
    print(f"\nwritten: {out.relative_to(data.root()).as_posix()}/")
    verdict = bad_counts == 0 and outside == 0 and rate_ok
    print(
        f"{'AGREES' if verdict else 'DOES NOT AGREE'} with the frozen J: {outside} compared "
        f"quantities outside tolerance, {bad_counts} counts different, rates "
        f"{'within' if rate_ok else 'OUTSIDE'} tolerance "
        f"({time.perf_counter() - clock:.0f} s)"
    )
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
