"""Recompute the fixed-coefficient ablation of the G2 joint response at zero adaptation.

    python recipes/inputs_ablation.py            # the two tables and the comparison (1 s)
    python recipes/inputs_ablation.py --states   # also the residuals of each of the 16 states

The paper's paragraph "Opposing effects can hide a cell-response error" rests on this
experiment. G2 is an earlier joint-response candidate of the lab studies; it is **not** J, the
joint response of Figures 2 and 4 (``sciml_mf1.joint_response``). The experiment evaluates G2
in the open loop at the late states of 16 simulated networks without adaptation (b_E = 0 pA,
graphs 73 and 74, eight trials each, constant drive of 2.5 Hz per external excitatory source)
in five configurations that share every fitted number:

* ``full``: the G2 response (pairs, slow excitatory modulation, regular inhibition, average
  over the spread of inputs between neurons);
* ``averaging off``: one node at the mean input, same input law;
* ``pairing off``: the E-I pair part is left out of the voltage variance and correlation time;
* ``regularity off``: the unpaired inhibitory arrivals are Poisson, not regular;
* ``independent``: independent Poisson arrivals with the same mean rates, still averaged.

The residual of a configuration is its response minus the observed rate. The contribution of a
mechanism is ``full`` minus the configuration without it. These are individual ablations at
fixed coefficients: the response is nonlinear, so the contributions need not add up and they
are not a unique decomposition of the response.

What is read: ``data/recurrent_inputs/g2_ablation_record.json`` and
``g2_ablation_support.npz`` (the G2 coefficients, the law parameters, the statistics maps, the
support rule and the 16 observed states; no model output). The 80 retained evaluations of the
lab study (``data/recurrent_inputs/b0_open_loop_parents.json``) are opened only after the
computation, to compare. The model is ``src/sciml_mf1/joint_response_g2.py``.

Output: a fresh ``results/runs/inputs_ablation-<time>/ablation.json``. The exit status is 0
when the 160 values agree with the retained ones within ``TOLERANCE_HZ`` and the three
excitatory contributions equal the quoted ones at their rounding.
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sciml_mf1 import data
from sciml_mf1 import joint_response_g2 as g2

REFERENCE = "data/recurrent_inputs/b0_open_loop_parents.json"
#: The recomputation follows the arithmetic of the lab code and the reference stores full
#: double precision. Differences can only come from the last bits of exp, erfc and the
#: quadrature nodes on another platform (about 1e-13 Hz); 1e-9 Hz is far above that and seven
#: orders of magnitude below the 0.01 Hz rounding of the quoted values.
TOLERANCE_HZ = 1e-9
#: excitatory contributions as quoted (Hz, rounded to 0.01)
QUOTED_E = {
    "averaging over heterogeneous inputs": 3.76,
    "E-I pairing": -1.76,
    "inhibitory regularity": -1.68,
}
CHANGES = {
    "full": "nothing",
    "averaging off": "one node at the mean input",
    "pairing off": "no E-I pair part in the moments",
    "regularity off": "Poisson unpaired inhibition",
    "independent": "independent Poisson, same means",
}


def reference(keys: list[str]) -> dict:
    """The retained evaluations of the five configurations (verification reference only)."""
    ref = data.load_json(data.path(REFERENCE))
    out = {"states": ref["states"], "input_u_hz": ref["input_u_hz"]}
    for label, cfg in g2.CONFIGURATIONS.items():
        rows = ref["configs"][cfg.retained]["parents"]
        out[label] = {
            "rates": np.array([[rows[k]["rates_hz"][p] for p in ("E", "I")] for k in keys]),
            "unsupported_mass": np.array(
                [[rows[k]["unsupported_mass"][p] for p in ("E", "I")] for k in keys]
            ),
            "flags": [[rows[k]["flags"][p] for p in ("E", "I")] for k in keys],
        }
    return out


def pair(values: np.ndarray) -> str:
    """Mean and standard deviation over the states, E then I."""
    mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
    return f"{mean[0]:+6.2f} ({sd[0]:.2f})   {mean[1]:+6.2f} ({sd[1]:.2f})"


def main(argv: list[str]) -> int:
    clock = time.perf_counter()
    record = g2.load_record()
    result = g2.ablation()
    contributions = g2.contributions(result)
    wall = time.perf_counter() - clock
    keys, observed = result["keys"], result["observed"]
    labels = list(g2.CONFIGURATIONS)
    graphs = sorted({s["graph"] for s in record["states"]})

    print("G2 fixed-coefficient ablation, open loop at observed network states (b_E = 0 pA)")
    print(
        f"{len(keys)} states (graphs {graphs[0]} and {graphs[1]}), drive {record['input_u_hz'][0]}"
        " Hz per external excitatory source"
    )
    print(
        f"observed rates, mean of the states: nu_E {observed[:, 0].mean():.3f} Hz, nu_I "
        f"{observed[:, 1].mean():.3f} Hz"
    )
    print("\nresidual = response minus observed rate (Hz): mean (sd) over the states")
    print(
        f"{'configuration':16s}{'what it changes':33s}{'E':^14s}  {'I':^14s}    "
        "flagged E / I   unsupported mass E / I"
    )
    names: Counter[str] = Counter()
    for label in labels:
        r = result[label]
        flagged = [sum(bool(f[j]) for f in r["flags"]) for j in (0, 1)]
        names.update(
            f"{p}: {name}" for f in r["flags"] for p, fl in zip("EI", f, strict=True) for name in fl
        )
        mass = r["unsupported_mass"].max(axis=0)
        print(
            f"{label:16s}{CHANGES[label]:33s}{pair(r['residual'])}"
            f"    {flagged[0]:5d} / {flagged[1]:<5d}   {mass[0]:.4f} / {mass[1]:.4f}"
        )
    print(
        "flagged: states with a support flag; unsupported mass: the largest quadrature weight "
        "outside the\ncalibrated cell conditions. A flag marks an extrapolation, the value is "
        "kept and nothing is clipped."
    )
    raised = "; ".join(f"{k} ({v} evaluations)" for k, v in sorted(names.items())) or "none"
    print(f"flags raised in the {2 * len(labels) * len(keys)} evaluations: {raised}")

    print("\ncontribution of a mechanism = full minus the configuration without it (Hz)")
    print(f"{'mechanism':49s}{'E':^14s}  {'I':^14s}   quoted for E")
    matched = True
    for name, values in contributions.items():
        ok = round(float(values[:, 0].mean()), 2) == QUOTED_E[name]
        matched &= ok
        print(f"{name:49s}{pair(values)}   {QUOTED_E[name]:+.2f}  {'equal' if ok else 'DIFFERENT'}")
    control = result["full"]["rates"] - result["independent"]["rates"]
    law = contributions["E-I pairing"] + contributions["inhibitory regularity"]
    print(f"{'sum of the three':49s}{pair(sum(contributions.values()))}")
    print(f"{'full minus the independent control':49s}{pair(control)}")
    print(
        "\nThese are individual ablations at fixed coefficients. Each one changes a single "
        "ingredient of the\nsame response, and the response is nonlinear: the contributions "
        "need not add up and they are not a\nunique decomposition. Here pairing and regularity "
        f"taken one at a time give {law[:, 0].mean():+.2f} Hz on E, while\nthe independent "
        "control, which removes both and the slow excitatory modulation, gives "
        f"{control[:, 0].mean():+.2f} Hz."
    )

    if "--states" in argv:
        print("\nresidual of each state, E / I (Hz)")
        print(f"{'state':28s}" + "".join(f"{label:>17s}" for label in labels))
        for i, key in enumerate(keys):
            cells = "".join(
                f"{result[v]['residual'][i, 0]:+9.2f} /{result[v]['residual'][i, 1]:+6.2f}"
                for v in labels
            )
            print(f"{key.split('/')[-1]:28s}{cells}")

    # the retained evaluations are read here, after the computation, and only compared
    ref = reference(keys)
    same_states = ref["input_u_hz"] == record["input_u_hz"] and all(
        ref["states"][s["key"]][q] == s[q]
        for s in record["states"]
        for q in ("nu_E", "nu_I", "W_pa")
    )
    diff = np.array([np.abs(result[v]["rates"] - ref[v]["rates"]).max(axis=0) for v in labels])
    mass_diff = max(
        float(np.abs(result[v]["unsupported_mass"] - ref[v]["unsupported_mass"]).max())
        for v in labels
    )
    same_flags = all(result[v]["flags"] == ref[v]["flags"] for v in labels)
    n = len(labels) * len(keys)
    agree = bool(diff.max() <= TOLERANCE_HZ and mass_diff <= TOLERANCE_HZ and same_flags)
    print(f"\ncomparison with the retained evaluations of the lab study ({REFERENCE})")
    print(f"  states and drive identical to the retained ones: {'yes' if same_states else 'NO'}")
    print(f"  {n} E evaluations: largest |difference| {diff[:, 0].max():.1e} Hz")
    print(f"  {n} I evaluations: largest |difference| {diff[:, 1].max():.1e} Hz")
    print(
        f"  {2 * n} unsupported masses: largest |difference| {mass_diff:.1e}; flags identical: "
        f"{'yes' if same_flags else 'NO'}"
    )
    print(
        f"  reproduced within {TOLERANCE_HZ:.0e} Hz: {'yes' if agree else 'NO'}; quoted "
        f"contributions recovered: {'yes' if matched else 'NO'}"
    )

    out = data.new_run_dir("inputs_ablation")
    data.write_json(
        out / "ablation.json",
        {
            "states": keys,
            "columns": ["E", "I"],
            "observed_hz": observed.tolist(),
            "configurations": {
                label: {
                    "retained_name": g2.CONFIGURATIONS[label].retained,
                    "rates_hz": result[label]["rates"].tolist(),
                    "residual_hz": result[label]["residual"].tolist(),
                    "unsupported_mass": result[label]["unsupported_mass"].tolist(),
                    "flags": result[label]["flags"],
                }
                for label in labels
            },
            "contributions_hz": {k: v.tolist() for k, v in contributions.items()},
            "comparison": {
                "reference": REFERENCE,
                "max_abs_difference_hz": {
                    "E": float(diff[:, 0].max()),
                    "I": float(diff[:, 1].max()),
                },
                "max_abs_difference_unsupported_mass": mass_diff,
                "flags_identical": same_flags,
                "tolerance_hz": TOLERANCE_HZ,
            },
            "note": "individual fixed-coefficient ablations; not a unique additive decomposition",
            "wall_s": wall,
        },
    )
    written = f"{out.relative_to(data.root()).as_posix()}/ablation.json"
    print(f"\nevaluation time {wall:.1f} s; written: {written}")
    return 0 if agree and matched and same_states else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
