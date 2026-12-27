r"""Fitting recipes of the input-statistics models: the C / G responses and the statistics map.

Two fits, on two different kinds of data, and neither uses a population firing rate of the
network as a target.

**The response (controlled cells).** Isolated cells with held adaptation are driven by a
*generated* input law (independent, paired, or paired and slowly modulated) and their mean
rate is measured. Each arm fits the erfc transfer function to those rates: ten quadratic
threshold coefficients, a free prefactor ``alpha`` and, for C, three input-law terms. The
loss is the mean squared rate error plus a ridge on the non-affine threshold coefficients;
the ridge is the only tuned value, chosen on validation cells from a declared grid
(:func:`fit_response`). The start is the least-squares fit of the thresholds obtained by
inverting the erfc on each row.

**The statistics map (training networks).** For every stationary training network and every
50 ms window of the evoked training cohorts, the paired fraction ``rho`` and the depth
``a_e`` were measured from the recurrent arrivals at sampled targets. Each is fitted as
``upper * sigmoid(beta . phi(z))`` of the standardized state by weighted least squares with a
small ridge; the structure (constant, linear, plus the recurrent fraction, quadratic) is
chosen by leaving one training graph out (:func:`fit_map`).

The settings below are those recorded by the calibration study (protocol
``correlated_input_refinement``, sections ``fits`` and ``statistics_map``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erfc, erfcinv

from sciml_mf1 import data
from sciml_mf1.circuit import PA, Cell
from sciml_mf1.input_statistics import SQRT2, TICK_S, ArmTF, Law, map_basis, sigmoid

MV = 1e-3
TRAIN_ROLES = ("train", "extension")
VALIDATION_ROLES = ("validation",)
STRATA_WEIGHTS = {"network": 1.0, "independent": 1.0, "stress": 0.0}
LAMBDA_GRID = (0.0, 1.0e-4, 1.0e-2)  # ridge candidates of the response fit
MAX_NFEV = 4000
ALPHA_BOUNDS = (0.25, 4.0)
MAP_RIDGE = 1.0e-4
MAP_UPPERS = {"rho": 1.0, "a_e": 0.95}
MAP_FEATURES = ("nu_E", "nu_I", "q_rec", "W_pa")
#: support coordinates are divided by these response scales (about 1 Hz of rate per unit)
RESPONSE_SCALES = {
    "RS": {
        "f_e": 0.25,
        "f_i": 0.75,
        "w_pa": 40.0,
        "kappa": 0.07,
        "delay_ms": 2.0,
        "a_e": 0.1,
        "log2_tau_c": 1.0,
    },
    "FS": {"f_e": 0.075, "f_i": 0.2, "kappa": 0.07, "delay_ms": 2.0, "a_e": 0.1, "log2_tau_c": 1.0},
}
SUPPORT_RADIUS_GRID = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
CELLS_FILE = "data/recurrent_inputs/controlled_cells.npz"
POINTS_FILE = "data/recurrent_inputs/statistics_map_points_b10.npz"


# ---------------------------------------------------------------------------------------- #
# Controlled-cell rows
# ---------------------------------------------------------------------------------------- #


def load_rows(path: Any = None) -> dict[str, np.ndarray]:
    """The controlled-cell table as columns (one entry per condition)."""
    return data.load_npz(path or data.path(CELLS_FILE))


def take(rows: Mapping[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """Rows selected by a boolean mask or an index array."""
    return {k: v[mask] for k, v in rows.items()}


def row_weights(rows: Mapping[str, np.ndarray]) -> np.ndarray:
    """Loss weight of each row: 1 for the network and independent strata, 0 for stress rows."""
    return np.array([STRATA_WEIGHTS[s] for s in rows["stratum_v2"]])


def laws_of(rows: Mapping[str, np.ndarray], k_e: int = 400, k_i: int = 100) -> Law:
    """The generated input law of each row."""
    lam_e = k_e * rows["f_e"]
    lam_i = k_i * rows["f_i"]
    rec_e = np.where(np.isnan(rows["lambda_rec_e"]), lam_e, rows["lambda_rec_e"])
    rec_i = np.where(np.isnan(rows["lambda_rec_i"]), lam_i, rows["lambda_rec_i"])
    delay = rows["delay_ms"] * 1e-3
    modulated = (rows["a_e"] > 0) | (rows["a_i"] > 0)
    return Law(
        lam_e,
        lam_i,
        rec_e,
        rec_i,
        rows["c"],
        delay,
        rows["a_e"],
        rows["a_i"],
        rows["tau_c_ms"] * 1e-3,
        np.where(modulated, delay, 0.0),
    )


def split(rows: Mapping[str, np.ndarray], population: str, arm: str) -> tuple[dict, dict]:
    """Training and validation rows of one population for one arm (stress rows excluded)."""
    keep = (rows["population"] == population) & (row_weights(rows) > 0)
    if arm == "independent":
        keep &= rows["rho"] == 0.0
    train = keep & np.isin(rows["role"], TRAIN_ROLES)
    val = keep & np.isin(rows["role"], VALIDATION_ROLES)
    return take(rows, train), take(rows, val)


# ---------------------------------------------------------------------------------------- #
# The response fit
# ---------------------------------------------------------------------------------------- #


def threshold_targets(mu: np.ndarray, sigma: np.ndarray, tau: np.ndarray, rate: np.ndarray):
    """Thresholds implied by measured rates: ``V_eff = mu + sqrt(2) sigma erfcinv(2 tau r)``.
    It inverts the erfc to ask which effective threshold would produce the measured
        rate at those voltage moments. Invalid rates (zero or above the ceiling ``1 / tau``)
        are marked as ineligible and have no finite threshold.
        It works for 1 condition at a time.

    Defined only where ``0 < 2 tau r < 2`` (a silent cell or one above the erfc ceiling has no
    finite threshold). Returns ``(v_eff, eligible)``.
    """
    defined = np.isfinite(mu) & np.isfinite(sigma) & np.isfinite(tau) & np.isfinite(rate)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = 2.0 * tau * rate
    eligible = defined & (x > 0) & (x < 2)
    v_eff = np.full(rate.size, np.nan)
    v_eff[eligible] = mu[eligible] + SQRT2 * sigma[eligible] * erfcinv(x[eligible])
    return v_eff, eligible


def fit_threshold_only(design: np.ndarray, v_eff: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted least squares of the thresholds (the start of the rate fit); result in V.
    No ridge, only the least-squares fit of the thresholds obtained by inverting the erfc on each
    row. It works across conditions, and fits one polynomial to the
    inferred thresholds (threshold_targets).
    """
    sw = np.sqrt(np.asarray(weights, dtype=float))
    solution, *_ = np.linalg.lstsq(sw[:, None] * design, sw * (v_eff / MV), rcond=None)
    return solution * MV


def fit_rate_surface(
    design: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    tau: np.ndarray,
    rate: np.ndarray,
    weights: np.ndarray,
    *,
    lam: float,
    nonlinear: np.ndarray,
    start_v: np.ndarray,
    max_nfev: int = MAX_NFEV,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Fit the threshold coefficients (V) and ``alpha`` to rates.

    Residuals ``sqrt(w_i) (F_i - r_i)`` (Hz) plus ``sqrt(lam) P_q / mV`` over the penalized
    coefficients ``q``; SciPy ``least_squares`` (trust-region reflective, analytic Jacobian,
    coefficients in mV, ``alpha`` within :data:`ALPHA_BOUNDS`).
    """
    x_mat = np.asarray(design, dtype=float)
    sw = np.sqrt(np.asarray(weights, dtype=float))
    p = x_mat.shape[1]
    nl = np.asarray(nonlinear, dtype=int)
    x0 = np.concatenate([np.asarray(start_v, dtype=float) / MV, [1.0]])

    def residuals(x: np.ndarray) -> np.ndarray:
        z = (x_mat @ (x[:p] * MV) - mu) / (SQRT2 * sigma)
        out = [sw * (x[p] * erfc(z) / (2.0 * tau) - rate)]
        if lam > 0 and nl.size:
            out.append(math.sqrt(lam) * x[nl])
        return np.concatenate(out)

    def jacobian(x: np.ndarray) -> np.ndarray:
        z = (x_mat @ (x[:p] * MV) - mu) / (SQRT2 * sigma)
        dz = -2.0 / math.sqrt(math.pi) * np.exp(-(z**2)) * x[p] / (2.0 * tau) / (SQRT2 * sigma)
        jac = np.hstack(
            [sw[:, None] * dz[:, None] * x_mat * MV, (sw * erfc(z) / (2.0 * tau))[:, None]]
        )
        if lam > 0 and nl.size:
            reg = np.zeros((nl.size, jac.shape[1]))
            reg[np.arange(nl.size), nl] = math.sqrt(lam)
            jac = np.vstack([jac, reg])
        return jac

    lower = np.full(x0.size, -np.inf)
    upper = np.full(x0.size, np.inf)
    lower[-1], upper[-1] = ALPHA_BOUNDS
    result = least_squares(
        residuals,
        x0,
        jac=jacobian,
        bounds=(lower, upper),
        method="trf",
        x_scale="jac",
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
        max_nfev=max_nfev,
    )
    coefficients, alpha = result.x[:p] * MV, float(result.x[p])
    z = (x_mat @ coefficients - mu) / (SQRT2 * sigma)
    model = alpha * erfc(z) / (2.0 * tau)
    report = {
        "nfev": int(result.nfev),
        "status": int(result.status),
        "success": bool(result.success),
        "weighted_rate_mse_hz2": float(np.sum(weights * (model - rate) ** 2)),
    }
    return coefficients, alpha, report


def fit_response(
    arm: str,
    cell: Cell,
    rows: Mapping[str, np.ndarray],
    *,
    lam_grid: Sequence[float] = LAMBDA_GRID,
    cox: bool = True,
    max_nfev: int = MAX_NFEV,
) -> dict[str, Any]:
    """Fit one arm for one cell type; the ridge is chosen on the validation rows.

    ``rows`` is the controlled-cell table (:func:`load_rows`) or a subset of it. Returns a
    record that :meth:`sciml_mf1.input_statistics.ArmTF.from_record` reads
    (``coefficients_V``, ``alpha``, ...), with the ridge screen and training scores.
    """
    population = "E" if cell.name == "RS" else "I"
    train, val = split(rows, population, arm)
    probe = ArmTF(arm, cell.name, np.zeros(1), 1.0, bool(cox and arm in ("C", "G+residual")))
    x_mat, m = probe.design(cell, laws_of(train), train["w_pa"] * PA)
    nonlinear = np.arange(4, x_mat.shape[1])  # every coefficient beyond 1, V, S, T
    rate = train["rate"]
    ok = np.isfinite(m["sigma"]) & np.isfinite(m["tau_v"]) & np.isfinite(rate)
    weights = ok / np.sum(ok)
    v_eff, eligible = threshold_targets(m["mu"], m["sigma"], m["tau_v"], rate)
    inv = eligible & ok
    start = fit_threshold_only(x_mat[inv], v_eff[inv], np.full(inv.sum(), 1.0 / inv.sum()))
    xv, mv = probe.design(cell, laws_of(val), val["w_pa"] * PA)
    candidates = []
    for lam in lam_grid:
        coef, alpha, rep = fit_rate_surface(
            x_mat[ok],
            m["mu"][ok],
            m["sigma"][ok],
            m["tau_v"][ok],
            rate[ok],
            weights[ok],
            lam=float(lam),
            nonlinear=nonlinear,
            start_v=start,
            max_nfev=max_nfev,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            pred = (
                alpha * erfc((xv @ coef - mv["mu"]) / (SQRT2 * mv["sigma"])) / (2.0 * mv["tau_v"])
            )
        okv = np.isfinite(pred)
        val_mse = float(np.mean((pred[okv] - val["rate"][okv]) ** 2)) if okv.any() else math.inf
        candidates.append(
            {
                "lambda": float(lam),
                "coefficients_V": coef.tolist(),
                "alpha": alpha,
                "validation_mse_hz2": val_mse,
                **rep,
            }
        )
    best = min(candidates, key=lambda c: c["validation_mse_hz2"])
    coef = np.asarray(best["coefficients_V"])
    with np.errstate(divide="ignore", invalid="ignore"):
        pred_t = (
            best["alpha"]
            * erfc((x_mat @ coef - m["mu"]) / (SQRT2 * m["sigma"]))
            / (2.0 * m["tau_v"])
        )
    res = (pred_t - rate)[ok]
    names = ["1", "V", "S", "T", "V^2", "S^2", "T^2", "V*S", "V*T", "S*T"]
    names += ["kappa", "kappa*V", "excess_e"][: x_mat.shape[1] - 10]
    return {
        "arm": arm,
        "cell_type": cell.name,
        "moments": "generalized" if probe.generalized else "production",
        "cox_descriptor": probe.cox_descriptor,
        "coefficient_names": names,
        "coefficients_V": best["coefficients_V"],
        "alpha": best["alpha"],
        "lambda": best["lambda"],
        "ridge_screen": [
            {
                k: c[k]
                for k in (
                    "lambda",
                    "validation_mse_hz2",
                    "weighted_rate_mse_hz2",
                    "nfev",
                    "alpha",
                    "success",
                )
            }
            for c in candidates
        ],
        "training": {
            "rows": int(ok.sum()),
            "validation_rows": int(val["rate"].size),
            "threshold_start_rows": int(inv.sum()),
            "rmse_hz": float(np.sqrt(np.mean(res**2))),
            "median_abs_residual_over_se": _median_ratio(res, train["se"][ok]),
        },
    }


def _median_ratio(residual: np.ndarray, se: np.ndarray) -> float:
    """Median of ``|residual| / SE`` (a silent condition with SE 0 counts as infinite)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.median(np.abs(residual) / se))


def row_scores(tf: ArmTF, cell: Cell, rows: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """RMSE, bias and median ``|residual| / SE`` of a fitted arm on held rows (Hz)."""
    if rows["rate"].size == 0:
        return {"rows": 0}
    pred, _m = tf.rate(cell, laws_of(rows), rows["w_pa"] * PA)
    ok = np.isfinite(pred)
    res = pred[ok] - rows["rate"][ok]
    return {
        "rows": int(rows["rate"].size),
        "defined": int(ok.sum()),
        "rmse_hz": float(np.sqrt(np.mean(res**2))) if ok.any() else None,
        "bias_hz": float(np.mean(res)) if ok.any() else None,
        "median_abs_residual_over_se": _median_ratio(res, rows["se"][ok]) if ok.any() else None,
    }


def support_record(
    tf: ArmTF,
    cell: Cell,
    train: Mapping[str, np.ndarray],
    val: Mapping[str, np.ndarray],
    *,
    radius_grid: Sequence[float] = SUPPORT_RADIUS_GRID,
    min_neighbours: int = 2,
) -> dict[str, Any]:
    """Calibration support of a fitted arm: training points, bounds, moment box and radius.

    The radius is the largest value of the grid at which the validation rows whose nearest
    training condition lies within it (at least 5 rows) keep a rate RMSE no larger than 1.5
    times the training RMSE; the smallest grid value if none qualifies. The record is read by
    :meth:`sciml_mf1.input_statistics.CalibrationSupport.from_record`.
    """
    ct = cell.name
    coords = (("f_e", "f_i", "w_pa") if ct == "RS" else ("f_e", "f_i")) + (
        "kappa",
        "delay_ms",
        "a_e",
        "log2_tau_c",
    )
    scales = np.array([RESPONSE_SCALES[ct][c] for c in coords])

    def raw(rows: Mapping[str, np.ndarray]) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            values = {
                "f_e": rows["f_e"],
                "f_i": rows["f_i"],
                "w_pa": rows["w_pa"],
                "kappa": rows["kappa"],
                "delay_ms": np.where(rows["kappa"] > 0, rows["delay_ms"], np.nan),
                "a_e": rows["a_e"],
                "log2_tau_c": np.where(
                    (rows["a_e"] > 0) & (rows["tau_c_ms"] > 0), np.log2(rows["tau_c_ms"]), np.nan
                ),
            }
        return np.column_stack([values[c] for c in coords])

    pts = raw(train)
    bounds = [
        [float(np.nanmin(pts[:, j])), float(np.nanmax(pts[:, j]))]
        if np.isfinite(pts[:, j]).any()
        else [None, None]
        for j in range(len(coords))
    ]
    pred_t, m = tf.rate(cell, laws_of(train), train["w_pa"] * PA)
    box = {
        "mu_mV": [float(np.nanmin(m["mu"])) * 1e3, float(np.nanmax(m["mu"])) * 1e3],
        "sigma_mV": [float(np.nanmin(m["sigma"])) * 1e3, float(np.nanmax(m["sigma"])) * 1e3],
        "tau_V_ms": [float(np.nanmin(m["tau_v"])) * 1e3, float(np.nanmax(m["tau_v"])) * 1e3],
    }
    ok = np.isfinite(pred_t)
    train_rmse = float(np.sqrt(np.mean((pred_t[ok] - train["rate"][ok]) ** 2)))
    near = []
    for v in raw(val):
        diff = (pts - v[None]) / scales[None]
        near.append(
            float(np.min(np.sqrt(np.sum(np.where(np.isfinite(diff), diff, 0.0) ** 2, axis=1))))
        )
    near = np.asarray(near)
    pred_v, _ = tf.rate(cell, laws_of(val), val["w_pa"] * PA)
    chosen, curve = float(radius_grid[0]), []
    for r in radius_grid:
        sel = (near <= r) & np.isfinite(pred_v)
        rmse = (
            float(np.sqrt(np.mean((pred_v[sel] - val["rate"][sel]) ** 2)))
            if sel.sum() >= 5
            else None
        )
        curve.append({"radius": float(r), "rows": int(sel.sum()), "rmse_hz": rmse})
        if rmse is not None and rmse <= 1.5 * train_rmse:
            chosen = float(r)
    return {
        "cell_type": ct,
        "arm": tf.arm,
        "coordinates": list(coords),
        "scales": scales.tolist(),
        "points": [[None if not math.isfinite(v) else float(v) for v in row] for row in pts],
        "bounds": bounds,
        "radius": chosen,
        "min_neighbours": int(min_neighbours),
        "moment_box": box,
        "calibration": {"train_rmse_hz": train_rmse, "radius_curve": curve},
    }


# ---------------------------------------------------------------------------------------- #
# The statistics map
# ---------------------------------------------------------------------------------------- #


def load_points(path: Any = None) -> dict[str, list[dict[str, Any]]]:
    """Training points of the b10 map as ``{population: [point, ...]}``."""
    cols = data.load_npz(path or data.path(POINTS_FILE))
    out: dict[str, list[dict[str, Any]]] = {"E": [], "I": []}
    for j in range(cols["population"].size):
        point = {k: (str(v[j]) if v.dtype.kind in "US" else float(v[j])) for k, v in cols.items()}
        point["graph"] = int(point["graph"])
        out[point["population"]].append(point)
    return out


def standardize(points: Sequence[Mapping[str, Any]], features: Sequence[str]):
    w = np.array([float(p["weight"]) for p in points])
    mean, scale = {}, {}
    for f in features:
        v = np.array([float(p[f]) for p in points])
        m = float(np.sum(w * v) / np.sum(w))
        s = float(np.sqrt(np.sum(w * (v - m) ** 2) / np.sum(w)))
        mean[f], scale[f] = m, (s if s > 0 else 1.0)
    return mean, scale


def standardized(
    points: Sequence[Mapping[str, Any]], features: Sequence[str], mean, scale
) -> np.ndarray:
    if not features:
        return np.zeros((len(points), 0))
    return np.column_stack([[(p[f] - mean[f]) / scale[f] for p in points] for f in features])


def fit_output(
    z: np.ndarray, y: np.ndarray, w: np.ndarray, *, order: str, upper: float, ridge: float
) -> np.ndarray:
    """Weighted least squares of ``upper * sigmoid(phi(z) . beta)`` with a ridge on the slopes."""
    y = np.asarray(y, dtype=float)
    x_mat = map_basis(z, order)
    w = np.asarray(w, dtype=float) / np.sum(w)
    yc = np.clip(y / upper, 1e-4, 1 - 1e-4)  # start: the logit of the data
    sw = np.sqrt(w)
    x0, *_ = np.linalg.lstsq(x_mat * sw[:, None], sw * np.log(yc / (1 - yc)), rcond=None)
    sr = math.sqrt(float(ridge))

    def resid(b: np.ndarray) -> np.ndarray:
        return np.concatenate([sw * (upper * sigmoid(x_mat @ b) - y), sr * b[1:]])

    return least_squares(resid, x0, method="trf", xtol=1e-14, ftol=1e-14, max_nfev=20000).x


def grouped_heldout(
    points: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    output: str,
    features: Sequence[str],
    order: str,
    upper: float,
    ridge: float,
    mean,
    scale,
) -> dict[str, float]:
    """Graph-held-out weighted squared error per unit (E and I points of a unit summed)."""
    per_unit: dict[str, float] = {}
    for pts in points.values():
        for g in sorted({p["graph"] for p in pts}):
            tr = [p for p in pts if p["graph"] != g]
            te = [p for p in pts if p["graph"] == g]
            beta = fit_output(
                standardized(tr, features, mean, scale),
                np.array([p[output] for p in tr]),
                np.array([p["weight"] for p in tr]),
                order=order,
                upper=upper,
                ridge=ridge,
            )
            pred = upper * sigmoid(map_basis(standardized(te, features, mean, scale), order) @ beta)
            for p, yhat in zip(te, pred, strict=True):
                e2 = float(p["weight"]) * float(yhat - p[output]) ** 2
                per_unit[p["unit"]] = per_unit.get(p["unit"], 0.0) + e2
    return per_unit


def nested_structure(
    points: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    output: str,
    upper: float,
    ridge: float,
    allow_w: bool,
    mean,
    scale,
) -> dict[str, Any]:
    """Choose constant / linear / + q_rec / (+ W) / quadratic by graph-held-out error.

    A richer candidate replaces the current one only if its held-out weighted squared error,
    paired over units, is lower by more than two standard errors of the unit differences.
    """
    base = ("nu_E", "nu_I")
    path: list[tuple[str, tuple[str, ...]]] = [
        ("constant", ()),
        ("linear", base),
        ("linear", (*base, "q_rec")),
    ]
    if allow_w:
        path.append(("linear", (*base, "q_rec", "W_pa")))
    cache: dict[tuple, dict[str, float]] = {}
    steps: list[dict[str, Any]] = []

    def errors(order: str, feats: tuple) -> dict[str, float]:
        if (order, feats) not in cache:
            cache[(order, feats)] = grouped_heldout(
                points,
                output=output,
                features=feats,
                order=order,
                upper=upper,
                ridge=ridge,
                mean=mean,
                scale=scale,
            )
        return cache[(order, feats)]

    def better(richer: tuple, simpler: tuple) -> bool:
        a, b = errors(*richer), errors(*simpler)
        units = sorted(set(a) & set(b))
        d = np.array([a[u] - b[u] for u in units])
        se = float(d.std(ddof=1) / math.sqrt(d.size)) if d.size > 1 else math.nan
        win = bool(d.size > 1 and d.mean() < 0 and -d.mean() > 2 * se)
        steps.append(
            {
                "richer": [richer[0], list(richer[1])],
                "simpler": [simpler[0], list(simpler[1])],
                "units": int(d.size),
                "mean_difference": float(d.mean()),
                "se": se,
                "accepted": win,
            }
        )
        return win

    current = path[0]
    for cand in path[1:]:
        if better(cand, current):
            current = cand
    if current[0] == "linear" and better(("quadratic", current[1]), current):
        current = ("quadratic", current[1])
    return {"order": current[0], "features": list(current[1]), "steps": steps}


def weighted_r2(y: np.ndarray, x: np.ndarray, w: np.ndarray) -> float:
    """Weighted R^2 of ``y`` on the columns of ``x`` (with an intercept)."""
    sw = np.sqrt(w / w.sum())
    a = np.column_stack([np.ones(len(y)), x]) * sw[:, None]
    beta, *_ = np.linalg.lstsq(a, y * sw, rcond=None)
    res = y * sw - a @ beta
    ybar = float(np.sum(w * y) / np.sum(w))
    tot = np.sum((w / w.sum()) * (y - ybar) ** 2)
    return float(1.0 - np.sum(res**2) / tot) if tot > 0 else 1.0


def fit_map(
    points: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    delay_ticks: Mapping[str, int],
    tau_c_s: Mapping[str, float],
    outputs: Sequence[str] = ("rho", "a_e"),
    uppers: Mapping[str, float] = MAP_UPPERS,
    ridge: float = MAP_RIDGE,
    circuit: str = "b10",
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Fit the statistics maps of one regime (E and I targets) from training points.

    One structure per output is chosen for both target populations together
    (:func:`nested_structure`); the coefficients are then fitted per population. ``W`` is a
    candidate feature only if the evoked points separate it from the rates (weighted
    ``R^2`` of ``W`` on ``nu_E, nu_I, q_rec`` below 0.9); a design without evoked points is
    judged on all its points. Returns the records read by
    :meth:`sciml_mf1.input_statistics.StatisticsMap.from_record` and a selection report.
    """
    evoked = [p for pts in points.values() for p in pts if p["kind"] == "evoked"]
    evoked = evoked or [p for pts in points.values() for p in pts]  # a stationary-only design
    r2 = weighted_r2(
        np.array([p["W_pa"] for p in evoked]),
        np.array([[p["nu_E"], p["nu_I"], p["q_rec"]] for p in evoked]),
        np.array([p["weight"] for p in evoked]),
    )
    allow_w = r2 < 0.9
    feats_all = ("nu_E", "nu_I", "q_rec") + (("W_pa",) if allow_w else ())
    pooled = [p for pts in points.values() for p in pts]
    mean, scale = standardize(pooled, feats_all)
    report: dict[str, Any] = {"w_feature": {"weighted_r2": r2, "allowed": allow_w}, "outputs": {}}
    chosen = {}
    for out in outputs:
        chosen[out] = nested_structure(
            points,
            output=out,
            upper=float(uppers[out]),
            ridge=ridge,
            allow_w=allow_w,
            mean=mean,
            scale=scale,
        )
        report["outputs"][out] = chosen[out]
    records = {}
    for pop, pts in points.items():
        outs = {}
        for out in outputs:
            feats = tuple(chosen[out]["features"])
            beta = fit_output(
                standardized(pts, feats, mean, scale),
                np.array([p[out] for p in pts]),
                np.array([p["weight"] for p in pts]),
                order=chosen[out]["order"],
                upper=float(uppers[out]),
                ridge=ridge,
            )
            outs[out] = {
                "features": list(feats),
                "order": chosen[out]["order"],
                "beta": beta.tolist(),
                "upper": float(uppers[out]),
                "link": "upper * sigmoid",
            }
        used = sorted(
            {f for o in outs.values() for f in o["features"]} | {"nu_E", "nu_I"},
            key=MAP_FEATURES.index,
        )
        records[pop] = {
            "circuit": circuit,
            "population": pop,
            "standardization": {"mean": dict(mean), "scale": dict(scale)},
            "outputs": outs,
            "support_box": {
                f: [float(min(p[f] for p in pts)), float(max(p[f] for p in pts))] for f in used
            },
            "delay_ticks": int(delay_ticks[pop]),
            "tau_c_s": float(tau_c_s[pop]),
            "tick_s": TICK_S,
        }
    return records, report
