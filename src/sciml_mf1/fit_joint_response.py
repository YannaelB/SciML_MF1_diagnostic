r"""Refit of the published J from the measurements of its original calibration.

J (:mod:`sciml_mf1.joint_response`) was calibrated in three stages, each on its own
measurements, all bundled in ``data/joint_calibration/`` (``record.json`` there describes
every array and the declared settings):

1. **Input statistics of the recurrent network.** Forty stationary training networks (graphs
   58 / 59, adaptation increments 0, 10, 30, 60 and 100 pA) give, for 128 sampled neurons per
   population, voltage-weighted summaries of the recurrent arrival counts, and the spike
   count of every neuron. From them: the E-I pair delay (:func:`fit_delay`), the fraction of
   paired arrivals of each run (:func:`run_pairing`), the correlation time of the slow
   modulation (:func:`fit_slow_time`) and its depth per run (:func:`run_depth`), the map from
   the network state to those two descriptors (:func:`fit_statistics_map`) and the dispersion
   of the presynaptic rates (:func:`fit_dispersion`).
2. **The renewal law of unpaired inhibition**, inherited by J from an earlier study: one
   pooled fit of 320 lag curves of recurrent inhibition (:func:`fit_renewal_law`).
3. **The cell response.** 1,348 simulated conditions of isolated RS and FS cells at held
   adaptation (27,456 cell realisations) driven by generated arrivals under declared laws.
   The erfc response with a quadratic threshold and prefactor 1 is fitted to the measured
   rates of the independent, paired-probe and network-law conditions on the generalized
   moments of each condition's own law (:func:`fit_cell_response`).
*curve*= rescaled excess autocovariance. The Poisson baseline is substracted (for independent
Poisson counts, the covariance is zero between different bins, and equal to variance=mean
count lam_rec_i * DT at zero lag. The curves are then normalized by the estimated rate
of unpaired recurrent inhibitory arrivals, expressing the excess)

:func:`refit` runs the three stages and assembles a record that
:meth:`sciml_mf1.joint_response.JointResponse.from_record` reads; :func:`compare` sets it
beside the frozen model. The frozen model is never read by a fit: no published fitted value
is a target or a start. The starts are those of the original procedure (the least-squares
threshold of the firing conditions, the logit of the data, the declared renewal start).

**What is refitted and what is inherited.** Every number the original calibration estimated
from these measurements is estimated again. Four *decisions* were taken upstream on material
that is not bundled; they are read from ``record.json`` as declared settings and reported as
inherited (:data:`INHERITED`): the structure of the statistics map, the constancy of the
timing in the adaptation value, the choice of the renewal law over the Poisson remainder, and
the adoption of a fitted dead time. The simulations themselves (networks and cells) are not
repeated here; the bundled arrays are their retained summaries.

**One fitted quantity is not unique.** With the dead time of the renewal law fitted, the
objective is only piecewise smooth: the binned model samples a density that jumps at the dead
time at 16 points per 0.1 ms tick, so every 6.25 microseconds of dead time hold a local
minimum of their own, in a flat valley between about 7.6 and 8.0 ms. The optimizer stops in
one of them and which one depends on rounding. The published law (7.81 ms) and the law this
module returns from the same start (7.92 ms) are two such minima, 0.1 % apart in cost;
:func:`compare` therefore judges the renewal law by its cost and by the rates of J, not by
its three numbers (:data:`TOLERANCE_REASONS`). With the dead time pinned the fit is unique
and is compared digit by digit.

This is a different thing from the teaching calibration (:mod:`sciml_mf1.calibration`,
notebook 01), which runs the same procedure on new, small simulations and is not expected to
return the published numbers. The estimators are shared: this module imports them.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from sciml_mf1 import calibration as cal
from sciml_mf1 import data
from sciml_mf1 import fit_input_statistics as fis
from sciml_mf1 import input_statistics as ins
from sciml_mf1 import joint_response as jr
from sciml_mf1.circuit import PA, Cell, Circuit, b10
from sciml_mf1.transfer_functions import normalized

DATA_DIR = "data/joint_calibration"
FILES = {
    "cells": "controlled_cells.npz",
    "realisations": "cell_realisations.npz",
    "runs": "training_runs.npz",
    "renewal": "renewal_curves.npz",
}
POPULATIONS = ("E", "I")
CELL_TYPE = {"E": "RS", "I": "FS"}
DT = cal.DT
MAX_LAG = cal.MAX_LAG_TICKS
#: Row groups of the nested fits: independent, + zero-delay pair probes, + the law of J.
NESTED = {"F1": ("A1",), "F2": ("A1", "B"), "F3": ("A1", "B", "D")}
LAW_FAMILY = "D"  # controlled-cell family of the selected law (pairs, slow modulation, renewal)
QUICK_RENEWAL_STRIDE = 4  # a quick run fits the renewal law on every fourth curve

#: Decisions taken upstream of the bundled measurements (read as settings, not refitted).
INHERITED = {
    "map structure": "each output is quadratic in (nu_E, nu_I, q_rec): selected in the earlier "
    "study of the stationary map on its 160 training networks by graph- and "
    "adaptation-held-out error; taken over unchanged by J's 40-network map",
    "timing families": "pair delay and correlation time constant in the adaptation value: "
    "selected in the same earlier study against a linear law",
    "input law": "paired / slowly modulated law with renewal inhibition, preferred to the same "
    "law with Poisson inhibition on input statistics of the 40 networks (voltage variance, "
    "correlation time, count Fano factors; joint squared relative error 0.0089 against "
    "0.0471). Those per-run spectral statistics are not bundled",
    "renewal dead time": "fitted rather than pinned at the 5 ms refractory period: adopted in "
    "the earlier renewal study by a leave-one-adaptation-out test on per-neuron "
    "voltage-variance ratios (mean squared-error difference -5.7e-4, SE 7.7e-5, 320 curves). "
    "Both families are refitted here; the test is not repeated",
    "renewal normalization": "each inhibitory lag curve is divided by the unpaired rate "
    "lambda_R, computed with the paired fraction of the earlier stationary map (bundled as "
    "lambda_r_hz)",
    "declared domain": "the boxes of the declared-domain policy are a declaration of the "
    "original study (design ranges padded by 10 %), copied from the frozen record",
    "numerical settings": "9 Gauss-Hermite nodes per axis and 128 frequency nodes of the "
    "model, 512 frequency nodes of the fit features, the normalization of (V, S, T)",
}

Progress = Callable[[str], None]


def _quiet(_: str) -> None:
    return None


# ---------------------------------------------------------------------------------------- #
# Measurements
# ---------------------------------------------------------------------------------------- #


def load(folder: str | Path | None = None) -> dict[str, Any]:
    """The bundled measurements: ``cells``, ``realisations``, ``runs``, ``renewal``, ``record``.

    ``record["settings"]`` holds the declared settings of the original calibration and
    ``record["files"]`` the meaning, unit and order of every array.
    """
    base = Path(folder) if folder is not None else data.path(DATA_DIR)
    out: dict[str, Any] = {k: data.load_npz(base / name) for k, name in FILES.items()}
    out["record"] = data.load_json(base / "record.json")
    return out


def check_settings(settings: Mapping[str, Any]) -> None:
    """Refuse declared settings that differ from the conventions of the shared estimators."""
    fit, smap, renewal = settings["threshold_fit"], settings["statistics_map"], settings["renewal"]
    lags = tuple(round(v * 1e-3 / DT) for v in renewal["lags_ms"])
    same = (
        tuple(fit["lambda_grid"]) == tuple(fis.LAMBDA_GRID)
        and int(fit["max_nfev"]) == fis.MAX_NFEV
        and int(smap["slow_fit"]["fit_ticks"]) == cal.SLOW_FIT_TICKS
        and float(smap["slow_fit"]["a_max"]) == cal.SLOW_DEPTH_MAX
        and (smap["slow_fit"]["tau_min_s"], smap["slow_fit"]["tau_max_s"]) == cal.SLOW_TAU_BOUNDS_S
        and round(smap["max_lag_ms"] * 1e-3 / DT) == cal.MAX_LAG_TICKS
        and round(smap["kernel_ms"] * 1e-3 / DT) == cal.KERNEL_TICKS
        and round(smap["fast_lag_ms"] * 1e-3 / DT) == cal.CENTROID_TICKS
        and lags == tuple(cal.RENEWAL_LAG_TICKS)
        and all(tuple(renewal["bounds"][k]) == tuple(cal.RENEWAL_BOUNDS[k]) for k in "hk")
        and dict(renewal["start"]) == dict(cal.RENEWAL_START)
        and int(settings["distribution"]["nodes_per_axis"]) == cal.QUADRATURE_NODES
        and int(settings["distribution"]["frequency_nodes"]) == cal.FREQUENCY_NODES
    )
    if not same:
        raise ValueError("the declared settings are not those of the shared estimators")


def cell_rates(
    cells: Mapping[str, np.ndarray], realisations: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Rate (Hz), standard error (Hz) and number of realisations of every condition.

    Computed from the spike count of each simulated cell: the rate of a cell is its count
    over the measurement window; a condition has the mean over its cells and the standard
    error ``SD / sqrt(n)`` (``n - 1`` in the variance). Conditions that were not simulated
    have ``n = 0`` and NaN.
    """
    n_rows = cells["id"].size
    condition = realisations["condition"]
    if np.any(np.diff(condition) < 0):
        raise ValueError("the realisations are not sorted by condition")
    edges = np.searchsorted(condition, np.arange(n_rows + 1))
    rate, se = np.full(n_rows, np.nan), np.full(n_rows, np.nan)
    for j in range(n_rows):
        lo, hi = edges[j], edges[j + 1]
        if hi > lo:
            r = realisations["spikes"][lo:hi] / cells["duration_s"][j]
            rate[j] = r.mean()
            se[j] = r.std(ddof=1) / math.sqrt(r.size) if r.size > 1 else math.nan
    return {"rate": rate, "se": se, "n": np.diff(edges)}


def condition_mask(
    cells: Mapping[str, np.ndarray], cell_type: str, keys: Sequence[str], role: str | None = None
) -> np.ndarray:
    """Simulated conditions of one cell type whose family (``"B"``) or level (``"A1"``) is named.

    Replay conditions (family ``E``) never enter; ``role`` restricts to ``"fit"``,
    ``"validation"`` or ``"holdout"``.
    """
    label = np.array([f"{f}{v:g}" for f, v in zip(cells["family"], cells["level"], strict=True)])
    keep = (
        (cells["cell_type"] == cell_type)
        & (cells["status"] == "simulated")
        & (cells["family"] != "E")
        & (np.isin(label, keys) | np.isin(cells["family"], keys))
    )
    return keep & (cells["role"] == role) if role is not None else keep


def row_moments(
    cell: Cell, cells: Mapping[str, np.ndarray], rows: np.ndarray, nodes: int
) -> dict[str, np.ndarray]:
    """Generalized moments of controlled-cell conditions, each under its own law.

    ``rows`` are indices of ``cells``. Returns ``mu0`` (uncorrected mean, V), ``mu2``
    (corrected mean, V), ``sigma`` (V), ``tau_v`` (s) and ``tau_n``, one value per row, from
    the kernels of the model itself (:func:`sciml_mf1.joint_response.kernels`) with ``nodes``
    frequency nodes. A condition's own event sizes are used (the scaled family changes them).
    """
    rows = np.asarray(rows, dtype=int)
    out = {k: np.full(rows.size, np.nan) for k in ("mu0", "mu2", "sigma", "tau_v", "tau_n")}
    group = np.column_stack(
        [cells[k][rows] for k in ("delay_s", "ren_dead_s", "ren_shape", "q_e_S", "q_i_S")]
    )
    for key in np.unique(group, axis=0):
        at = np.flatnonzero(np.all(group == key, axis=1))
        sel = rows[at]
        law = jr.NodeLaw(
            lambda_e=cells["lambda_e_hz"][sel][:, None],
            lambda_i=cells["lambda_i_hz"][sel][:, None],
            rec_e=cells["lambda_rec_e_hz"][sel][:, None],
            rec_i=cells["lambda_rec_i_hz"][sel][:, None],
            c=cells["pair_rate_hz"][sel][:, None],
            delay=float(key[0]),
            a_e=cells["a_e"][sel],
            tau_c=cells["tau_c_s"][sel],
            ren_rate=cells["ren_rate_hz"][sel],
            ren_dead=float(key[1]),
            ren_shape=float(key[2]),
        )
        own = replace(cell, Q_e=float(key[3]), Q_i=float(key[4]))
        k = jr.kernels(own, law, nodes)
        m = jr.moments_from_kernels(own, k, (cells["w_pa"][sel] * PA)[:, None])
        for name, source in (("mu0", "mu0"), ("mu2", "mu"), ("sigma", "sigma"), ("tau_v", "tau_v")):
            out[name][at] = m[source][:, 0]
        out["tau_n"][at] = m["tau_n"][:, 0]
    return out


# ---------------------------------------------------------------------------------------- #
# Stage 3: the cell response
# ---------------------------------------------------------------------------------------- #


def _features(m: Mapping[str, np.ndarray], mean: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Threshold design matrix and the moments with ``mu`` set to the chosen mean."""
    used = {"mu": m[mean], "sigma": m["sigma"], "tau_v": m["tau_v"], "tau_n": m["tau_n"]}
    return ins.threshold_basis(*normalized(used["mu"], used["sigma"], used["tau_n"])), used


def paired(values: Sequence[float]) -> dict[str, Any]:
    """Mean, standard error and resolution (``|mean| > 2 SE``) of paired differences."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        mean = float(v.mean()) if v.size else None
        return {"n": int(v.size), "mean": mean, "se": None, "resolved": False}
    se = float(v.std(ddof=1) / math.sqrt(v.size))
    return {"n": int(v.size), "mean": float(v.mean()), "se": se, "resolved": abs(v.mean()) > 2 * se}


def fit_thresholds(
    cell: Cell,
    cells: Mapping[str, np.ndarray],
    rate: np.ndarray,
    train: np.ndarray,
    validation: np.ndarray,
    *,
    mean: str,
    circuit: Circuit,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    """One erfc fit with a quadratic threshold and prefactor 1 on measured cell rates.

    ``train`` and ``validation`` are row indices of ``cells``; ``rate`` holds the measured
    rate of every condition (Hz); ``mean`` is ``"mu0"`` or ``"mu2"``. The procedure is the
    original one: the start is the unweighted least-squares threshold of the firing training
    conditions (thresholds implied by their rates); for each ridge of the declared grid the
    ten coefficients minimize the mean squared rate error of all training conditions (silent
    ones included) plus the ridge on the six quadratic coefficients in mV; the ridge with the
    lowest mean squared error on the validation conditions is kept.
    """
    fit = settings["threshold_fit"]
    nodes = int(fit["feature_frequency_nodes"])
    x_mat, m = _features(row_moments(cell, cells, train, nodes), mean)
    _, mv = _features(row_moments(cell, cells, validation, nodes), mean)
    y, yv = rate[train], rate[validation]
    ok = np.isfinite(m["sigma"]) & np.isfinite(m["tau_v"]) & np.isfinite(y)
    v_eff, eligible = fis.threshold_targets(m["mu"], m["sigma"], m["tau_v"], y)
    firing = eligible & ok
    start = fis.fit_threshold_only(
        x_mat[firing], v_eff[firing], np.full(firing.sum(), 1.0 / firing.sum())
    )
    kept = {k: v[ok] for k, v in m.items()}
    screen = []
    for lam in fit["lambda_grid"]:
        coefficients, report = cal._fit_thresholds(
            x_mat[ok], kept, y[ok], lam=float(lam), start_v=start
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            predicted = jr.erfc_rate(coefficients, 1.0, mv)
            fitted = jr.erfc_rate(coefficients, 1.0, kept)
        defined = np.isfinite(predicted)
        screen.append(
            {
                "lambda": float(lam),
                "coefficients_V": coefficients.tolist(),
                "validation_mse_hz2": float(np.mean((predicted[defined] - yv[defined]) ** 2))
                if defined.any()
                else math.inf,
                "training_mse_hz2": float(np.mean((fitted - y[ok]) ** 2)),
                **report,
            }
        )
    best = min(screen, key=lambda s: s["validation_mse_hz2"])
    families = sorted(
        {f"{f}{v:g}" for f, v in zip(cells["family"][train], cells["level"][train], strict=True)}
    )
    f_e = cells["lambda_e_hz"][train] * cells["q_e_S"][train] / cell.Q_e / circuit.k_e
    f_i = cells["lambda_i_hz"][train] * cells["q_i_S"][train] / cell.Q_i / circuit.k_i
    finite = np.isfinite(m["sigma"]) & np.isfinite(m["tau_v"])

    def box(v: np.ndarray, scale: float = 1.0) -> list[float]:
        return [float(v.min()) * scale, float(v.max()) * scale]

    return {
        "cell_type": cell.name,
        "family": "erfc / quadratic threshold in (V, S, T) / prefactor fixed at 1",
        "moments": f"generalized moments of each condition's own law ({mean})",
        "mean": mean,
        "coefficient_names": ["1", "V", "S", "T", "V^2", "S^2", "T^2", "V*S", "V*T", "S*T"],
        "coefficients_V": best["coefficients_V"],
        "alpha": 1.0,
        "lambda": best["lambda"],
        "ridge_screen": [{k: v for k, v in s.items() if k != "coefficients_V"} for s in screen],
        "start": {"rows": int(firing.sum()), "coefficients_V": start.tolist()},
        "training": {
            "rows": int(ok.sum()),
            "validation_rows": int(validation.size),
            "rmse_hz": math.sqrt(best["training_mse_hz2"]),
            "validation_rmse_hz": math.sqrt(best["validation_mse_hz2"]),
            "zero_spike_rows": int(np.count_nonzero(y[ok] == 0)),
            "families": families,
        },
        "support": {
            "f_e_hz": box(f_e),
            "f_i_hz": box(f_i),
            "w_pa": box(cells["w_pa"][train]),
            "mu_mV": box(m["mu"][finite], 1e3),
            "sigma_mV": box(m["sigma"][finite], 1e3),
            "tau_V_ms": box(m["tau_v"][finite], 1e3),
            "rule": "min / max over the fit rows: conductance-equivalent per-afferent rates "
            "(lambda Q / Q_native / K), held W and the generalized moments",
        },
    }


def predict(
    fit: Mapping[str, Any],
    cell: Cell,
    cells: Mapping[str, np.ndarray],
    rows: np.ndarray,
    nodes: int,
    shift_v: float = 0.0,
) -> np.ndarray:
    """Rates (Hz) of a fitted record at conditions; ``shift_v`` moves the mean voltage (V)."""
    m = row_moments(cell, cells, rows, nodes)
    used = {"mu": m[fit["mean"]] + shift_v, "sigma": m["sigma"], "tau_v": m["tau_v"]}
    used["tau_n"] = m["tau_n"]
    with np.errstate(divide="ignore", invalid="ignore"):
        return jr.erfc_rate(fit["coefficients_V"], 1.0, used)


def _by_anchor(cells: Mapping[str, np.ndarray], mask: np.ndarray) -> dict[str, dict[str, int]]:
    """Row index of each (anchor, family + level) among the masked conditions."""
    out: dict[str, dict[str, int]] = {}
    for j in np.flatnonzero(mask):
        key = f"{cells['family'][j]}{cells['level'][j]:g}"
        out.setdefault(str(cells["anchor"][j]), {})[key] = int(j)
    return out


def collapse_test(
    cells: Mapping[str, np.ndarray],
    rate: np.ndarray,
    cell_type: str,
    levels: Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Do scaled events and paired events give the same rate at equal (mu, sigma, tau)?

    Family A at level ``m`` (events ``m`` times more frequent and ``m`` times smaller) and
    family B at ``r2 = 1 / m`` (zero-delay pairs) have the same three moments at one anchor.
    Per level the rate difference A - B is averaged over the anchors that have both; a
    resolved difference at any level means the three moments do not determine the rate, and
    the scaled family is then kept out of the fits (the original rule).
    """
    anchors = _by_anchor(cells, condition_mask(cells, cell_type, ("A", "B", "C", "D")))
    out: dict[str, Any] = {"levels": {}}
    for m, r2 in levels:
        diff = [
            rate[a[f"A{m:g}"]] - rate[a[f"B{r2:g}"]]
            for a in anchors.values()
            if f"A{m:g}" in a and f"B{r2:g}" in a
        ]
        out["levels"][f"m{m:g}"] = paired(diff)
    out["failed"] = any(v["resolved"] for v in out["levels"].values())
    return out


def mean_correction(
    cell: Cell,
    cells: Mapping[str, np.ndarray],
    first: Mapping[str, Any],
    nodes: int,
    threshold_hz: float,
) -> dict[str, Any]:
    """Is the second-order correction of the mean resolved on the cells and material?

    At every training anchor the mean voltage of a passive conductance membrane minus that of
    its linearization was measured under the network law (family D) and under independent
    arrivals (A1). The correction is used when (a) the difference of those two shifts is
    resolved over the anchors and (b) the 90th percentile of the rate change it implies,
    ``|dF/dmu| x`` the formula's shift difference with ``first`` (the F3 fit on the
    uncorrected mean), exceeds ``threshold_hz``.
    """
    anchors = _by_anchor(cells, condition_mask(cells, cell.name, ("A1", LAW_FAMILY), "fit"))
    measured, effect = [], []
    step = 1e-4
    for a in anchors.values():
        law, ind = a.get(f"{LAW_FAMILY}1"), a.get("A1")
        if law is None or ind is None:
            continue
        shifts = cells["passive_mean_V"] - cells["linear_mean_V"]
        if not (np.isfinite(shifts[law]) and np.isfinite(shifts[ind])):
            continue
        m = row_moments(cell, cells, np.array([law, ind]), nodes)
        formula = (m["mu2"][0] - m["mu0"][0]) - (m["mu2"][1] - m["mu0"][1])
        up = predict(first, cell, cells, np.array([law]), nodes, step)[0]
        down = predict(first, cell, cells, np.array([law]), nodes, -step)[0]
        measured.append((shifts[law] - shifts[ind]) * 1e3)
        effect.append(abs((up - down) / (2 * step) * formula))
    test = paired(measured)
    p90 = float(np.quantile(effect, 0.9)) if effect else None
    material = p90 is not None and p90 > threshold_hz
    return {
        "shift_difference_measured_mV": test,
        "rate_effect_p90_hz": p90,
        "resolved": bool(test["resolved"]),
        "material": bool(material),
        "use_mu2": bool(test["resolved"] and material),
    }


def fit_cell_response(
    cell: Cell,
    cells: Mapping[str, np.ndarray],
    rate: np.ndarray,
    *,
    circuit: Circuit,
    settings: Mapping[str, Any],
    nested: bool = True,
) -> dict[str, Any]:
    """The cell response of one cell type, with the decisions of the original procedure.

    In order: the collapse test (:func:`collapse_test`) decides whether the scaled family may
    enter; the F3 fit on the uncorrected mean feeds :func:`mean_correction`; the nested fits
    F1 (independent conditions), F2 (+ pair probes) and F3 (+ the network law) are made with
    the chosen mean; F3 is used if it passes the cell gate (a resolved gain over F1 on the
    validation anchors' network-law conditions), otherwise the fit with the lowest error on
    those conditions. With ``nested=False`` only F3 is fitted and the selection is not made.
    Returns ``fit`` (the selected record), ``selected`` and the decisions.
    """
    fit_settings = settings["threshold_fit"]
    nodes = int(fit_settings["feature_frequency_nodes"])
    collapse = collapse_test(cells, rate, cell.name, fit_settings["collapse_levels"])
    if not collapse["failed"]:
        raise ValueError(
            "the scaled and paired families agree: the published fits (pair probes only) "
            "are not the fits the original rule gives on these measurements"
        )

    def rows(keys: Sequence[str], role: str) -> np.ndarray:
        return np.flatnonzero(condition_mask(cells, cell.name, keys, role))

    def one(name: str, mean: str) -> dict[str, Any]:
        keys = NESTED[name]
        return fit_thresholds(
            cell,
            cells,
            rate,
            rows(keys, "fit"),
            rows(keys, "validation"),
            mean=mean,
            circuit=circuit,
            settings=settings,
        )

    first = one("F3", "mu0")
    decision = mean_correction(
        cell, cells, first, nodes, float(fit_settings["mean_correction_rate_effect_hz"])
    )
    mean = "mu2" if decision["use_mu2"] else "mu0"
    fits = {name: one(name, mean) for name in (NESTED if nested else ("F3",))}
    out: dict[str, Any] = {
        "collapse": collapse,
        "mean_correction": decision,
        "mean": mean,
        "fits": fits,
        "selected": "F3" if not nested else None,
    }
    if nested:
        law_rows = rows((LAW_FAMILY,), "validation")
        ind_rows = rows(("A1",), "validation")
        errors = {
            name: (predict(f, cell, cells, law_rows, nodes) - rate[law_rows]) ** 2
            for name, f in fits.items()
        }
        gain = paired(errors["F1"] - errors["F3"])
        m = row_moments(cell, cells, rows(("A1",), "fit"), nodes)
        at = rows(("A1",), "fit")
        mu, sigma, tau_v, _ = ins.production_moments(
            cell, cells["lambda_e_hz"][at], cells["lambda_i_hz"][at], cells["w_pa"][at] * PA
        )
        limit = {
            "max_abs_mu_V": float(np.max(np.abs(m["mu0"] - mu))),
            "max_rel_sigma": float(np.max(np.abs(m["sigma"] / sigma - 1.0))),
            "max_rel_tau": float(np.max(np.abs(m["tau_v"] / tau_v - 1.0))),
        }
        limit["passed"] = (
            limit["max_rel_sigma"] < 1e-12
            and limit["max_rel_tau"] < 1e-12
            and limit["max_abs_mu_V"] < 1e-15
        )
        rmse = {name: math.sqrt(float(np.mean(e[np.isfinite(e)]))) for name, e in errors.items()}
        gate = bool(
            limit["passed"]
            and all(s["success"] for s in fits["F3"]["ridge_screen"])
            and law_rows.size >= 2
            and gain["resolved"]
            and gain["mean"] > 0
        )
        e3 = (predict(fits["F3"], cell, cells, ind_rows, nodes) - rate[ind_rows]) ** 2
        e1 = (predict(fits["F1"], cell, cells, ind_rows, nodes) - rate[ind_rows]) ** 2
        out.update(
            independent_limit=limit,
            validation_law_rows_rmse_hz=rmse,
            cell_gate={
                "squared_error_gain_F1_minus_F3_hz2": gain,
                "independent_regression_F3_minus_F1_hz2": paired(e3 - e1),
                "passed": gate,
            },
            selected="F3" if gate else min(rmse, key=rmse.get),
        )
    out["fit"] = fits[out["selected"]]
    return out


# ---------------------------------------------------------------------------------------- #
# Stage 1: input statistics of the training networks
# ---------------------------------------------------------------------------------------- #


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    ok = np.isfinite(values)
    return float(weights[ok] @ values[ok] / weights[ok].sum())


def fit_delay(runs: Mapping[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    """The represented E-I pair delay of each target population (0.1 ms ticks).

    The centroid of a run is the panel-weighted mean of the centre of mass of the E-I count
    covariance of its sampled neurons; :func:`sciml_mf1.calibration.pair_delay` keeps the mean
    over the runs when it is positive and more than two standard errors from zero.
    """
    out = {}
    for k, p in enumerate(POPULATIONS):
        centroids = [
            _weighted_mean(runs["target_centroid_ms"][j, k], runs["target_weight"][j, k])
            for j in range(runs["run"].size)
        ]
        out[p] = {**cal.pair_delay(centroids), "run_centroid_ms": centroids}
    return out


def run_pairing(
    circuit: Circuit, runs: Mapping[str, np.ndarray], delay_ticks: Mapping[str, int]
) -> dict[str, dict[str, np.ndarray]]:
    """Paired fraction of the recurrent arrivals of every run at the represented delay.

    Per sampled neuron the E-I covariance, weighted by the voltage kernels of that neuron,
    is converted into the rate of pairs with the represented delay that carries the same
    voltage covariance; ``rho`` is that rate over ``min(lambda_rec,E, lambda_rec,I)``. Returns
    per population the panel-weighted ``rho``, pair rate and recurrent rates (Hz) of each run.
    """
    out = {}
    for k, p in enumerate(POPULATIONS):
        cell = circuit.cell(CELL_TYPE[p])
        cols = {name: [] for name in ("rho", "pair_rate_hz", "lam_rec_e_hz", "lam_rec_i_hz")}
        for j in range(runs["run"].size):
            w = runs["target_weight"][j, k]
            lam_e, lam_i = runs["target_lam_rec_e_hz"][j, k], runs["target_lam_rec_i_hz"][j, k]
            kern = cal.voltage_kernels(cell, runs["target_g0_S"][j, k])
            r_ei = cal.kernel_correlation(kern["k_e"], kern["k_i"], MAX_LAG)
            pair = runs["target_cross_kernel_sum"][j, k] / (
                DT * r_ei[:, MAX_LAG + int(delay_ticks[p])]
            )
            cols["rho"].append(_weighted_mean(pair / np.minimum(lam_e, lam_i), w))
            cols["pair_rate_hz"].append(_weighted_mean(pair, w))
            cols["lam_rec_e_hz"].append(_weighted_mean(lam_e, w))
            cols["lam_rec_i_hz"].append(_weighted_mean(lam_i, w))
        out[p] = {name: np.array(v) for name, v in cols.items()}
    return out


def fit_slow_time(
    runs: Mapping[str, np.ndarray], pairing: Mapping[str, Mapping[str, np.ndarray]]
) -> dict[str, dict[str, Any]]:
    """Correlation time of the slow modulation of each target population (s).

    Each run's excess lag covariance of the recurrent E and I counts (0.1 to 25 ms) is fitted
    by :func:`sciml_mf1.calibration.fit_slow_modulation`; the represented time is the
    geometric mean over the runs.
    """
    out = {}
    for k, p in enumerate(POPULATIONS):
        fits = [
            cal.fit_slow_modulation(
                runs["curve_ee_excess"][j, k],
                runs["curve_ii_excess"][j, k],
                pairing[p]["lam_rec_e_hz"][j] - pairing[p]["pair_rate_hz"][j],
                pairing[p]["lam_rec_i_hz"][j] - pairing[p]["pair_rate_hz"][j],
            )
            for j in range(runs["run"].size)
        ]
        logs = np.log([f["tau_c_s"] for f in fits])
        out[p] = {
            "tau_c_s": float(math.exp(logs.mean())),
            "log_se": float(logs.std(ddof=1) / math.sqrt(logs.size)),
            "run_tau_c_s": [float(f["tau_c_s"]) for f in fits],
        }
    return out


def run_depth(
    circuit: Circuit,
    runs: Mapping[str, np.ndarray],
    pairing: Mapping[str, Mapping[str, np.ndarray]],
    tau_c: Mapping[str, float],
) -> dict[str, np.ndarray]:
    """Depth ``a_e`` of the slow modulation of every run at the represented correlation time.

    The voltage variance that the recurrent E arrivals carry beyond Poisson, summed over the
    panel, equals ``a_e^2`` times the variance a modulation of depth 1 and correlation time
    ``tau_c`` would give at the same neurons; 0 where no excess is measured.
    """
    lags = np.arange(-MAX_LAG, MAX_LAG + 1)
    out = {}
    for k, p in enumerate(POPULATIONS):
        cell = circuit.cell(CELL_TYPE[p])
        decay = np.exp(-np.abs(lags) * DT / float(tau_c[p]))
        depth = []
        for j in range(runs["run"].size):
            w = runs["target_weight"][j, k]
            lam_e, lam_i = runs["target_lam_rec_e_hz"][j, k], runs["target_lam_rec_i_hz"][j, k]
            kern = cal.voltage_kernels(cell, runs["target_g0_S"][j, k])
            r_ee = cal.kernel_correlation(kern["k_e"], kern["k_e"], MAX_LAG)
            unit = runs["target_d_e_V"][j, k] ** 2 * (r_ee @ decay)
            unpaired = lam_e - pairing[p]["rho"][j] * np.minimum(lam_e, lam_i)
            excess = runs["target_v_ee_V2"][j, k] - runs["target_v_ee_poisson_V2"][j, k]
            num = float(np.sum(w * excess))
            den = float(np.sum(w * unit * (unpaired * DT) ** 2))
            depth.append(math.sqrt(num / den) if den > 0 and num > 0 else 0.0)
        out[p] = np.array(depth)
    return out


def map_points(
    runs: Mapping[str, np.ndarray],
    pairing: Mapping[str, Mapping[str, np.ndarray]],
    depth: Mapping[str, np.ndarray],
) -> dict[str, list[dict[str, Any]]]:
    """One training point of the statistics map per run and target population (weight 1)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for p in POPULATIONS:
        out[p] = [
            {
                "population": p,
                "unit": str(runs["run"][j]),
                "graph": int(runs["graph"][j]),
                "b_pA": float(runs["b_pa"][j]),
                "weight": 1.0,
                "nu_E": float(runs["nu_e_hz"][j]),
                "nu_I": float(runs["nu_i_hz"][j]),
                "W_pa": float(runs["w_pa"][j]),
                "q_rec": float(runs["nu_e_hz"][j] / (runs["nu_e_hz"][j] + runs["u_e_hz"][j])),
                "rho": float(pairing[p]["rho"][j]),
                "a_e": float(depth[p][j]),
            }
            for j in range(runs["run"].size)
        ]
    return out


def _map_prediction(points, features, order, upper, mean, scale, beta) -> np.ndarray:
    z = fis.standardized(points, features, mean, scale)
    return upper * ins.sigmoid(ins.map_basis(z, order) @ beta)


def choose_ridge(
    points: Sequence[Mapping[str, Any]],
    output: str,
    features: Sequence[str],
    order: str,
    upper: float,
    grid: Sequence[float],
) -> tuple[float, dict[str, float]]:
    """Ridge with the lowest graph-held-out squared error (standardization inside each fold)."""
    errors: dict[str, float] = {}
    for ridge in grid:
        total = 0.0
        for graph in sorted({p["graph"] for p in points}):
            train = [p for p in points if p["graph"] != graph]
            test = [p for p in points if p["graph"] == graph]
            mean, scale = fis.standardize(train, features)
            beta = fis.fit_output(
                fis.standardized(train, features, mean, scale),
                np.array([p[output] for p in train]),
                np.array([p["weight"] for p in train]),
                order=order,
                upper=upper,
                ridge=float(ridge),
            )
            predicted = _map_prediction(test, features, order, upper, mean, scale, beta)
            total += float(
                sum(
                    p["weight"] * (yh - p[output]) ** 2
                    for p, yh in zip(test, predicted, strict=True)
                )
            )
        errors[f"{ridge:g}"] = total
    best = min(grid, key=lambda r: (errors[f"{r:g}"], r))
    return float(best), errors


def fit_statistics_map(
    points: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    delay: Mapping[str, Mapping[str, Any]],
    tau_c: Mapping[str, float],
    settings: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """The statistics map of J: network state -> paired fraction ``rho`` and depth ``a_e``.

    Per target population and output: ``upper * sigmoid(beta . phi(z))`` with the declared
    structure (:data:`INHERITED`), weighted least squares with a ridge on the non-intercept
    coefficients, the ridge chosen in the declared grid by the graph-held-out error
    (:func:`choose_ridge`). The features are standardized with the mean and standard deviation
    of the population's own points. Returns the records read by
    :meth:`sciml_mf1.input_statistics.StatisticsMap.from_record` and a report.
    """
    smap = settings["statistics_map"]
    structure, uppers, grid = smap["structure"], smap["uppers"], smap["ridge_grid"]
    used = sorted(
        {f for s in structure.values() for f in s["features"]} | {"nu_E", "nu_I"},
        key=fis.MAP_FEATURES.index,
    )
    records, report = {}, {}
    for p, pts in points.items():
        mean, scale = fis.standardize(pts, used)
        outputs, report[p] = {}, {}
        for name, s in structure.items():
            identified = sum(q["weight"] for q in pts if q[name] > 1e-6)
            if identified < 0.5 * sum(q["weight"] for q in pts):
                raise ValueError(f"{name} is not identified on half of the {p} points")
            features, order, upper = tuple(s["features"]), s["order"], float(uppers[name])
            ridge, errors = choose_ridge(pts, name, features, order, upper, grid)
            beta = fis.fit_output(
                fis.standardized(pts, features, mean, scale),
                np.array([q[name] for q in pts]),
                np.array([q["weight"] for q in pts]),
                order=order,
                upper=upper,
                ridge=ridge,
            )
            predicted = _map_prediction(pts, features, order, upper, mean, scale, beta)
            outputs[name] = {
                "features": list(features),
                "order": order,
                "beta": beta.tolist(),
                "upper": upper,
                "link": "upper * sigmoid",
            }
            report[p][name] = {
                "ridge": ridge,
                "graph_held_out_error": errors,
                "rms_residual": float(
                    np.sqrt(np.mean((predicted - np.array([q[name] for q in pts])) ** 2))
                ),
            }
        records[p] = {
            "circuit": "shared",
            "population": p,
            "standardization": {"mean": dict(mean), "scale": dict(scale)},
            "outputs": outputs,
            "support_box": {
                f: [float(min(q[f] for q in pts)), float(max(q[f] for q in pts))] for f in used
            },
            "delay_ticks": int(delay[p]["delay_ticks"]),
            "delay_status": delay[p]["status"],
            "tau_c_s": float(tau_c[p]),
            "tick_s": ins.TICK_S,
        }
    return records, report


def fit_dispersion(runs: Mapping[str, np.ndarray], quarter_s: float) -> dict[str, Any]:
    r"""Dispersion law of the presynaptic rates, ``CV_s^2 = a_s \nu_E^{c_s}``.

    Per run and source population the squared coefficient of variation of the neurons' true
    rates is measured from the spike counts of four quarters, free of counting noise
    (:func:`sciml_mf1.calibration.rate_dispersion`); the law is the least-squares line of
    ``log CV^2`` on ``log nu_E`` over the runs. ``leave_one_b_out`` gives the relative error
    of each adaptation value predicted from the others.
    """
    measured = {
        p: [cal.rate_dispersion(runs[f"quarter_spikes_{p}"][j], quarter_s) for j in range(n_runs)]
        for p in POPULATIONS
        for n_runs in (runs["run"].size,)
    }
    nu_e = np.array([m[0] for m in measured["E"]])
    out: dict[str, Any] = {"kind": "power_nu_E"}
    for p in POPULATIONS:
        cv2 = np.array([m[1] for m in measured[p]])
        keep = cv2 > 0
        x, y, b = np.log(nu_e[keep]), np.log(cv2[keep]), runs["b_pa"][keep]

        def line(sel: np.ndarray, x: np.ndarray = x, y: np.ndarray = y) -> tuple[float, float]:
            c, log_a = np.polyfit(x[sel], y[sel], 1)
            return float(np.exp(log_a)), float(c)

        a, c = line(np.ones(x.size, dtype=bool))
        held = []
        for value in sorted(set(b)):
            a_, c_ = line(b != value)
            ratio = a_ * np.exp(x[b == value]) ** c_ / np.exp(y[b == value])
            held.append(
                {"b": float(value), "rms_relative_error": float(np.sqrt(np.mean((ratio - 1) ** 2)))}
            )
        out[p] = {
            "a": a,
            "c": c,
            "members": int(keep.sum()),
            "rms_relative_error": float(
                np.sqrt(np.mean((a * np.exp(x) ** c / np.exp(y) - 1.0) ** 2))
            ),
            "leave_one_b_out": held,
            "run_cv2": cv2.tolist(),
        }
    out["support_nu_E_hz"] = [float(nu_e.min()), float(nu_e.max())]
    out["run_nu_E_hz"] = nu_e.tolist()
    return out


# ---------------------------------------------------------------------------------------- #
# Stage 2: the renewal law of unpaired inhibition
# ---------------------------------------------------------------------------------------- #


def fit_renewal_law(
    renewal: Mapping[str, np.ndarray], settings: Mapping[str, Any], stride: int = 1
) -> dict[str, Any]:
    """Renewal law of the unpaired recurrent inhibition from its lag curves.

    Each curve, divided by ``lambda_R dt^2``, is the density of a later inhibitory arrival
    minus its mean. A stream has rate ``h nu_I``, a dead time and gamma intervals of shape
    ``k``. Two pooled least-squares fits (:func:`sciml_mf1.calibration.fit_renewal`), every
    curve with the same weight: ``pinned`` holds the dead time at the refractory period;
    ``fitted`` fits it in the declared bounds and is the law of J (:data:`INHERITED`).
    ``stride`` > 1 keeps every ``stride``-th curve (a bounded run, not the published fit).
    """
    r = settings["renewal"]
    keep = np.arange(0, renewal["run"].size, int(stride))
    curves = renewal["ii_excess"][keep] / (renewal["lambda_r_hz"][keep, None] * DT**2)
    nu_i, lags = renewal["nu_i_hz"][keep], renewal["lag_ticks"]
    pinned = float(r["dead_time_pinned_s"])
    return {
        "curves": int(keep.size),
        "pinned": cal.fit_renewal(curves, nu_i, lags, dead=pinned),
        "fitted": cal.fit_renewal(
            curves, nu_i, lags, dead=pinned, dead_bounds=tuple(r["bounds"]["dead"])
        ),
    }


def renewal_cost(
    renewal: Mapping[str, np.ndarray], h: float, k: float, dead: float, stride: int = 1
) -> float:
    """The objective of :func:`fit_renewal_law` at one law (half the sum of squares)."""
    keep = np.arange(0, renewal["run"].size, int(stride))
    curves = renewal["ii_excess"][keep] / (renewal["lambda_r_hz"][keep, None] * DT**2)
    lags = renewal["lag_ticks"]
    res = cal.renewal_residuals(curves, renewal["nu_i_hz"][keep], lags, h, k, dead)
    return 0.5 * float(np.sum(res**2)) / lags.size


# ---------------------------------------------------------------------------------------- #
# The whole refit, its record and the comparison with the frozen model
# ---------------------------------------------------------------------------------------- #


def refit(
    measurements: Mapping[str, Any] | None = None,
    *,
    quick: bool = False,
    progress: Progress = _quiet,
) -> dict[str, Any]:
    """Refit J from the bundled measurements; returns the record and the reports.

    ``record`` has the layout of the frozen checkpoint, without its declared domain (see
    :func:`with_domain`). ``quick`` bounds the run: the renewal law is fitted on every
    :data:`QUICK_RENEWAL_STRIDE`-th curve and the control fits F1 / F2 with the fit selection
    are skipped; everything else is the full procedure. ``seconds`` gives the wall time of
    each stage.
    """
    ms = measurements if measurements is not None else load()
    settings = ms["record"]["settings"]
    check_settings(settings)
    circuit = b10()
    runs, clock, seconds = ms["runs"], time.perf_counter(), {}

    def lap(name: str) -> None:
        nonlocal clock
        seconds[name] = time.perf_counter() - clock
        clock = time.perf_counter()
        progress(f"{name}: {seconds[name]:.1f} s")

    delay = fit_delay(runs)
    ticks = {p: delay[p]["delay_ticks"] for p in POPULATIONS}
    pairing = run_pairing(circuit, runs, ticks)
    lap("pair delay and paired fraction")
    slow = fit_slow_time(runs, pairing)
    tau_c = {p: slow[p]["tau_c_s"] for p in POPULATIONS}
    depth = run_depth(circuit, runs, pairing, tau_c)
    lap("slow modulation")
    points = map_points(runs, pairing, depth)
    maps, map_report = fit_statistics_map(points, delay=delay, tau_c=tau_c, settings=settings)
    lap("statistics map")
    cv_law = fit_dispersion(runs, float(settings["dispersion"]["quarter_s"]))
    lap("dispersion law")
    renewal = fit_renewal_law(ms["renewal"], settings, QUICK_RENEWAL_STRIDE if quick else 1)
    lap("renewal law")
    measured = cell_rates(ms["cells"], ms["realisations"])
    responses = {
        ct: fit_cell_response(
            circuit.cell(ct),
            ms["cells"],
            measured["rate"],
            circuit=circuit,
            settings=settings,
            nested=not quick,
        )
        for ct in ("RS", "FS")
    }
    lap("cell responses")
    law = renewal["fitted"]
    record = {
        "kind": "sciml_mf1.joint-response/1",
        "label": "J refitted from data/joint_calibration",
        "candidate": {
            "tf": {ct: responses[ct]["fit"] for ct in responses},
            "mean": {ct: responses[ct]["mean"] for ct in responses},
            "law": "L2",
            "predictor": {"h": law["h"], "k": law["k"], "dead_time_s": law["dead_time_s"]},
            "cv_law": {
                k: ({q: v[q] for q in v if not q.startswith("run_")} if k in POPULATIONS else v)
                for k, v in cv_law.items()
                if not k.startswith("run_")
            },
            "nodes_per_axis": int(settings["distribution"]["nodes_per_axis"]),
            "frequency_nodes": int(settings["distribution"]["frequency_nodes"]),
            "selected_fits": {ct: responses[ct]["selected"] for ct in responses},
        },
        "maps": maps,
    }
    return {
        "record": record,
        "quick": bool(quick),
        "delay": delay,
        "pairing": pairing,
        "slow": slow,
        "depth": depth,
        "points": points,
        "map_report": map_report,
        "dispersion": cv_law,
        "renewal": renewal,
        "responses": responses,
        "cell_rates": measured,
        "seconds": seconds,
    }


def with_domain(record: Mapping[str, Any], frozen: Mapping[str, Any]) -> dict[str, Any]:
    """``record`` with the declared operating domain of the frozen model (a declaration)."""
    return {**record, "domain": frozen["domain"]}


def representative_states(runs: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The measured states of the 40 training networks: ``x (40, 3)`` and ``u (40, 2)``."""
    x = np.column_stack([runs["nu_e_hz"], runs["nu_i_hz"], runs["w_pa"]])
    return x, np.column_stack([runs["u_e_hz"], runs["u_i_hz"]])


def rate_differences(
    record: Mapping[str, Any],
    frozen: Mapping[str, Any],
    runs: Mapping[str, np.ndarray],
    *,
    renewal_law: str = "refit",
) -> dict[str, Any]:
    """Open-loop rates of the refitted and the frozen J at the 40 training-network states.

    The adaptation value of a network does not enter the response (J reads the population
    adaptation ``W``), so one circuit serves every state. ``renewal_law="published"`` gives
    the refitted record the renewal law of the frozen model: the difference that remains is
    that of every other refitted quantity.
    """
    circuit = b10()
    x, u = representative_states(runs)
    mine = with_domain(record, frozen)
    if renewal_law == "published":
        candidate = {**mine["candidate"], "predictor": frozen["candidate"]["predictor"]}
        mine = {**mine, "candidate": candidate}
    elif renewal_law != "refit":
        raise ValueError("renewal_law is 'refit' or 'published'")
    own = jr.response(jr.JointResponse.from_record(mine, circuit), x, u)
    ref = jr.response(jr.JointResponse.from_record(frozen, circuit), x, u)
    both = np.all(np.isfinite(own["rates"]), axis=1) & np.all(np.isfinite(ref["rates"]), axis=1)
    diff = np.abs(own["rates"] - ref["rates"])[both]
    return {
        "states": int(x.shape[0]),
        "defined_in_both": int(both.sum()),
        "renewal_law": renewal_law,
        "max_abs_difference_hz": {
            "E": float(diff[:, 0].max()) if both.any() else None,
            "I": float(diff[:, 1].max()) if both.any() else None,
        },
        "mean_abs_difference_hz": {
            "E": float(diff[:, 0].mean()) if both.any() else None,
            "I": float(diff[:, 1].mean()) if both.any() else None,
        },
        "frozen_rates_hz": ref["rates"].tolist(),
        "refit_rates_hz": own["rates"].tolist(),
        "flags_identical": bool(
            all(np.array_equal(own["flags"][k], ref["flags"][k]) for k in ref["flags"])
        ),
    }


#: Agreement expected between the refit and the frozen model, and why.
TOLERANCES = {
    "threshold_mV": 1e-6,
    "map_beta": 1e-6,
    "centroid_ms": 1e-9,
    "tau_c_relative": 1e-6,
    "dispersion_relative": 1e-9,
    "renewal_pinned_relative": 1e-6,
    "renewal_objective_relative": 1e-9,
    "renewal_cost_relative": 1e-2,
    "rate_hz": 1e-3,
    "renewal_rate_hz": 0.3,
}
TOLERANCE_REASONS = {
    "threshold_mV": "same conditions, counts, objective and start; what remains is the order "
    "of floating-point operations in the moments and the optimizer's 1e-12 stopping rule. "
    "1e-6 mV is four orders of magnitude below the sampling standard error of the "
    "coefficients (0.01 to 1 mV)",
    "map_beta": "same 40 points and ridge; least squares stopped at 1e-14, the per-run "
    "descriptors recomputed from the per-neuron summaries",
    "centroid_ms": "a weighted mean of bundled per-neuron values",
    "tau_c_relative": "per-run least squares stopped at 1e-12, on one side of a symmetric "
    "lag curve instead of both",
    "dispersion_relative": "a straight-line fit to statistics of integer spike counts",
    "renewal_pinned_relative": "with the dead time held at the refractory period the "
    "objective is smooth in (h, k) and has one minimum; the optimizer stops at its default "
    "1e-8 relative change",
    "renewal_objective_relative": "same curves, normalization and model: the objective at the "
    "published law must equal the cost the original fit recorded, up to the order of the sums",
    "renewal_cost_relative": "with the dead time fitted the objective has one local minimum "
    "per 6.25 microseconds of dead time (the binned model samples a density that jumps at the "
    "dead time at 16 points per tick); the optimizer stops in one of them and which one "
    "depends on rounding. Along the valley (dead time 7.6 to 8.0 ms) the cost changes by "
    "0.5 %, against 34 % for the dead time pinned at 5 ms: a law whose cost is within 1 % of "
    "the published law's is the same law as far as this fit can tell",
    "rate_hz": "the response is smooth in every fitted number; 1e-3 Hz is two orders of "
    "magnitude below the standard error of one measured cell rate (0.1 to 0.3 Hz) and "
    "below the trial noise of a network rate. Applies with the published renewal law",
    "renewal_rate_hz": "rates of J with the refitted against the published renewal law: "
    "0.3 Hz is the largest standard error of one measured cell rate, the resolution of the "
    "calibration measurements themselves",
}


def compare(
    result: Mapping[str, Any],
    frozen: Mapping[str, Any],
    *,
    renewal: Mapping[str, np.ndarray] | None = None,
    lab: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Refitted against frozen values: one entry per quantity, with its tolerance.

    ``kind`` is ``refit`` (compared with a tolerance; ``within`` says whether it holds),
    ``decision`` (a discrete outcome that must be equal) or ``local minimum`` (the three
    numbers of the renewal law with a fitted dead time, which the fit does not determine
    uniquely: shown, not judged). With ``renewal`` (the bundled curves) the cost of the
    refitted law is set beside the cost of the published law; with ``lab`` (the values the
    original code recorded, ``lab_reference.json``) the unique pinned fit and the recorded
    cost are compared too. After a quick run the renewal law comes from a subset of the
    curves and none of this is judged.
    """
    record, cand = result["record"], frozen["candidate"]
    rows: list[dict[str, Any]] = []

    def add(name, own, ref, tolerance, difference, kind="refit", unit="") -> None:
        within = None if tolerance is None else bool(difference <= tolerance)
        rows.append(
            {
                "quantity": name,
                "refit": own,
                "frozen": ref,
                "difference": difference,
                "tolerance": tolerance,
                "unit": unit,
                "kind": kind,
                "within": within,
            }
        )

    def equal(name, own, ref) -> None:
        add(name, own, ref, 0.0, 0.0 if own == ref else math.inf, kind="decision")

    for ct in ("RS", "FS"):
        own, ref = record["candidate"]["tf"][ct], cand["tf"][ct]
        d = np.abs(np.array(own["coefficients_V"]) - np.array(ref["coefficients_V"])) * 1e3
        add(
            f"{ct} threshold coefficients (max of 10)",
            own["coefficients_V"],
            ref["coefficients_V"],
            TOLERANCES["threshold_mV"],
            float(d.max()),
            unit="mV",
        )
        equal(f"{ct} selected ridge", own["lambda"], ref["lambda"])
        equal(
            f"{ct} selected fit",
            record["candidate"]["selected_fits"][ct],
            cand["selected_fits"][ct],
        )
        equal(f"{ct} mean", record["candidate"]["mean"][ct], cand["mean"][ct])
        equal(f"{ct} fitted conditions", own["training"]["rows"], ref["training"]["rows"])
        equal(
            f"{ct} validation conditions",
            own["training"]["validation_rows"],
            ref["training"]["validation_rows"],
        )
        add(
            f"{ct} training RMSE",
            own["training"]["rmse_hz"],
            ref["training"]["rmse_hz"],
            TOLERANCES["rate_hz"],
            abs(own["training"]["rmse_hz"] - ref["training"]["rmse_hz"]),
            unit="Hz",
        )
        for key in ("f_e_hz", "f_i_hz", "w_pa", "mu_mV", "sigma_mV", "tau_V_ms"):
            d = float(np.max(np.abs(np.array(own["support"][key]) - np.array(ref["support"][key]))))
            add(f"{ct} calibration box {key}", own["support"][key], ref["support"][key], 1e-9, d)
    for p in POPULATIONS:
        own, ref = record["maps"][p], frozen["maps"][p]
        equal(f"{p} pair delay (ticks of 0.1 ms)", own["delay_ticks"], ref["delay_ticks"])
        rel = abs(own["tau_c_s"] / ref["tau_c_s"] - 1.0)
        add(
            f"{p} correlation time tau_c",
            own["tau_c_s"],
            ref["tau_c_s"],
            TOLERANCES["tau_c_relative"],
            rel,
            unit="relative",
        )
        for name in ref["outputs"]:
            a, b = own["outputs"][name], ref["outputs"][name]
            same = a["order"] == b["order"] and list(a["features"]) == list(b["features"])
            d = (
                float(np.max(np.abs(np.array(a["beta"]) - np.array(b["beta"]))))
                if same
                else math.inf
            )
            add(
                f"{p} map {name} coefficients (max of {len(b['beta'])})",
                a["beta"],
                b["beta"],
                TOLERANCES["map_beta"],
                d,
            )
        for group in ("mean", "scale"):
            d = max(
                abs(own["standardization"][group][f] - ref["standardization"][group][f])
                for f in ref["standardization"][group]
            )
            add(
                f"{p} map standardization {group}",
                own["standardization"][group],
                ref["standardization"][group],
                1e-9,
                float(d),
            )
        d = max(
            float(np.max(np.abs(np.array(own["support_box"][f]) - np.array(ref["support_box"][f]))))
            for f in ref["support_box"]
        )
        add(f"{p} map training box", own["support_box"], ref["support_box"], 1e-9, d)
    for p in POPULATIONS:
        own, ref = record["candidate"]["cv_law"][p], cand["cv_law"][p]
        for key in ("a", "c"):
            add(
                f"dispersion law {key}_{p}",
                own[key],
                ref[key],
                TOLERANCES["dispersion_relative"],
                abs(own[key] / ref[key] - 1.0),
                unit="relative",
            )
        equal(f"dispersion law runs ({p})", own["members"], ref["members"])
    own, ref = record["candidate"]["cv_law"], cand["cv_law"]
    d = float(np.max(np.abs(np.array(own["support_nu_E_hz"]) - np.array(ref["support_nu_E_hz"]))))
    add(
        "dispersion law range of nu_E",
        own["support_nu_E_hz"],
        ref["support_nu_E_hz"],
        1e-9,
        d,
        unit="Hz",
    )
    own, ref = record["candidate"]["predictor"], cand["predictor"]
    kind = "refit" if result["quick"] else "local minimum"
    for key, label in (("h", "h"), ("k", "k"), ("dead_time_s", "dead time")):
        add(
            f"renewal law {label} (dead time fitted)",
            own[key],
            ref[key],
            None,
            abs(own[key] / ref[key] - 1.0),
            kind=kind,
            unit="relative",
        )
    if result["quick"]:
        return rows
    fitted, pinned = result["renewal"]["fitted"], result["renewal"]["pinned"]
    if renewal is not None:
        published = renewal_cost(renewal, ref["h"], ref["k"], ref["dead_time_s"])
        add(
            "renewal law cost, refit against published",
            fitted["cost"],
            published,
            TOLERANCES["renewal_cost_relative"],
            abs(fitted["cost"] / published - 1.0),
            unit="relative",
        )
        if lab is not None:
            recorded = lab["renewal"]["fit_refined"]["cost"]
            add(
                "renewal objective at the published law",
                published,
                recorded,
                TOLERANCES["renewal_objective_relative"],
                abs(published / recorded - 1.0),
                unit="relative",
            )
    if lab is not None:
        base = lab["renewal"]["fit_base"]
        for key in ("h", "k"):
            add(
                f"renewal law {key} (dead time pinned)",
                pinned[key],
                base[key],
                TOLERANCES["renewal_pinned_relative"],
                abs(pinned[key] / base[key] - 1.0),
                unit="relative",
            )
    return rows
