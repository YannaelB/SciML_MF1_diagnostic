r"""Fitting a transfer function to isolated-cell firing rates.

The data are rows of ``data/cells/cell_rows.csv``: one row per condition
``(f_e, f_i, W)`` with the mean firing rate of independent AdEx cells held at adaptation
``W`` and driven by independent Poisson E and I inputs (:mod:`sciml_mf1.adex`). Three
functions are fitted to the *same* training rows with the *same* loss:

* the **cellular quadratic**: ten threshold coefficients and a rate prefactor ``alpha`` per
  cell type (:func:`fit_quadratic`);
* **th_nn**: a small network as threshold, ``alpha`` frozen at the quadratic's value;
* **rate_nn_raw**: a small network as the whole rate function (:func:`fit_neural`).

Loss (all three): the weighted mean squared rate error ``sum_i w_i (F_i - r_i)^2`` in Hz^2,
where the weights give each stratum of the design (``local``, ``response``, ``guard``) the
same total weight and are equal within a stratum, plus a ridge penalty. ``train`` rows are
fitted; ``development`` rows choose the regularization, architecture and start; ``final``
rows are never fitted and score the frozen functions.

Every setting (grids, starts, optimizer tolerances, evaluation budgets, seeds and stream
names) is read from ``data/cells/fit_settings.json``, a copy of the frozen protocol of the
original study, so the recipes here repeat that procedure. The optimizer is SciPy's
trust-region reflective least squares with analytic Jacobians.
"""

from __future__ import annotations

import csv
import hashlib
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import erfc

from sciml_mf1 import data
from sciml_mf1 import transfer_functions as tf
from sciml_mf1.circuit import PA, Circuit

MV = 1e-3
SQRT2 = math.sqrt(2.0)
STRATA = ("local", "response", "guard")
ALPHA_BOUNDS = (0.25, 4.0)
#: exponents of (V, S, T) of the ten quadratic monomials, in coefficient order
EXPONENTS = (
    (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0),
    (1, 0, 1), (0, 1, 1),
)  # fmt: skip
NONLINEAR = np.arange(4, 10)  # the penalized (second-order) coefficients
_FLOATS = ("f_e_hz", "f_i_hz", "w_pA", "rate_hz", "sd_hz", "se_hz")


# ---------------------------------------------------------------------------------------- #
# Rows, weights and errors
# ---------------------------------------------------------------------------------------- #


def load_rows(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Read the cell rows (``data/cells/cell_rows.csv``) as a list of dictionaries."""
    path = Path(path) if path else data.path("data/cells/cell_rows.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in _FLOATS:
            r[k] = float(r[k]) if r[k] != "" else float("nan")
        r["n_cells"] = int(r["n_cells"])
    return rows


def table(rows: Sequence[Mapping[str, Any]], cell_type: str, roles: Sequence[str]) -> dict:
    """Arrays of one cell type over the rows of the given roles (``w`` in A)."""
    sel = [
        r
        for r in rows
        if r["cell_type"] == cell_type and r["role"] in roles and r["status"] != "nonfinite"
    ]
    return {
        "ids": [r["condition_id"] for r in sel],
        "f_e": np.array([r["f_e_hz"] for r in sel], dtype=float),
        "f_i": np.array([r["f_i_hz"] for r in sel], dtype=float),
        "w": np.array([r["w_pA"] * PA if cell_type == "RS" else 0.0 for r in sel]),
        "rate": np.array([r["rate_hz"] for r in sel], dtype=float),
        "se": np.array([r["se_hz"] for r in sel], dtype=float),
        "stratum": np.array([r["stratum"] for r in sel]),
    }


def stratum_weights(strata: Sequence[str]) -> np.ndarray:
    """Equal total weight per stratum, equal weight within one; the weights sum to 1."""
    labels = np.asarray(strata)
    names = sorted(set(labels.tolist()))
    w = np.zeros(labels.size)
    for name in names:
        mask = labels == name
        w[mask] = 1.0 / (len(names) * mask.sum())
    return w


def rate_errors(
    response: Any, rows: Sequence[Mapping[str, Any]], cell_type: str, roles: Sequence[str]
) -> dict[str, Any]:
    """Stratum-weighted rate error of a response on the rows of some roles.

    ``weighted_rmse_hz = sqrt(sum_i w_i (F_i - r_i)^2)`` with :func:`stratum_weights`;
    ``median_abs_residual_over_se`` standardizes each residual by the row's sampling SE
    (rows without a spike have SE 0 and are left out of that median); ``n_supported`` counts
    the rows inside the response's calibration box.
    """
    t = table(rows, cell_type, roles)
    rate, flags, _ = response.evaluate(cell_type, t["f_e"], t["f_i"], t["w"])
    res = rate - t["rate"]
    finite = np.isfinite(res)
    w = stratum_weights(t["stratum"][finite])
    z = np.full(res.shape, np.nan)
    ok = np.isfinite(t["se"]) & (t["se"] > 0) & finite
    z[ok] = res[ok] / t["se"][ok]
    mse = float(np.sum(w * res[finite] ** 2))
    supported = ~np.any(np.stack(list(flags.values())), axis=0)
    out: dict[str, Any] = {
        "n": int(res.size),
        "n_nonfinite": int((~finite).sum()),
        # a response with an undefined prediction on some row has no comparable MSE
        "weighted_mse_hz2": mse if finite.all() else None,
        "weighted_rmse_hz": math.sqrt(mse) if finite.any() else None,
        "median_abs_residual_over_se": float(np.nanmedian(np.abs(z))),
        "n_without_se": int(np.sum(~np.isfinite(z))),
        "n_supported": int(supported.sum()),
    }
    for stratum in STRATA:
        mask = finite & (t["stratum"] == stratum)
        r = res[mask]
        out[stratum] = {
            "n": int(mask.sum()),
            "rmse_hz": float(np.sqrt(np.mean(r**2))) if r.size else None,
            "signed_hz": float(np.mean(r)) if r.size else None,
        }
    return out


def moments_of(circuit: Circuit, cell_type: str, t: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Voltage moments, normalized coordinates and design matrix of one table."""
    cell = circuit.cell(cell_type)
    mu, sigma, tau_v, tau_n = (
        np.ravel(v)
        for v in tf.membrane_moments(cell, t["f_e"], t["f_i"], t["w"], circuit.k_e, circuit.k_i)
    )
    x = np.column_stack(tf.normalized(mu, sigma, tau_n))
    design = np.column_stack([np.prod(x ** np.asarray(e, dtype=float), axis=1) for e in EXPONENTS])
    defined = np.all(np.isfinite(x), axis=1) & np.isfinite(t["rate"])
    return {"mu": mu, "sigma": sigma, "tau": tau_v, "x": x, "design": design, "defined": defined}


def support_box(circuit: Circuit, cell_type: str, t: Mapping[str, Any]) -> dict[str, Any]:
    """Bounding box of the fitted conditions (inputs, held W, normalized moments)."""
    cell = circuit.cell(cell_type)
    mu, sigma, _tau_v, tau_n = tf.membrane_moments(
        cell, t["f_e"], t["f_i"], t["w"], circuit.k_e, circuit.k_i
    )
    (m0, dm), (s0, ds), (t0, dt) = (tf.NORMALIZATION[k] for k in ("mu_V", "sigma_V", "tau_N"))
    values = {"V": (mu - m0) / dm, "S": (sigma - s0) / ds, "T": (tau_n - t0) / dt}
    ok = np.all([np.isfinite(v) for v in values.values()], axis=0)
    return {
        "source_rate_hz": {
            "external_exc": [float(t["f_e"][ok].min()), float(t["f_e"][ok].max())],
            "external_inh": [float(t["f_i"][ok].min()), float(t["f_i"][ok].max())],
        },
        "adaptation_A": [float(t["w"][ok].min()), float(t["w"][ok].max())],
        "normalized_moments": {
            k: [float(v[ok].min()), float(v[ok].max())] for k, v in values.items()
        },
        "note": "bounding box of the fitted training conditions: a necessary guard, never a "
        "sufficient one",
    }


def named_stream(seed: int, name: str) -> np.random.Generator:
    """The named machine-learning random stream of the original study.

    A stream depends only on the ML seed and its name (never on call order): the spawn key is
    the ML category index followed by two 32-bit words of the SHA-256 of the name.
    """
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    words = (int.from_bytes(digest[0:4], "little"), int.from_bytes(digest[4:8], "little"))
    return np.random.default_rng(np.random.SeedSequence(entropy=int(seed), spawn_key=(2, *words)))


def settings() -> dict[str, Any]:
    """The recorded fit settings (``data/cells/fit_settings.json``)."""
    return data.load_json(data.path("data/cells/fit_settings.json"))


# ---------------------------------------------------------------------------------------- #
# The cellular quadratic
# ---------------------------------------------------------------------------------------- #


def threshold_targets(mu, sigma, tau, rate, alpha: float) -> dict[str, np.ndarray]:
    """Invert the erfc for the threshold each measured rate implies.
    It inverts the erfc to ask which effective threshold would produce the measured
    rate at those voltage moments. Invalid rates (zero or above the ceiling ``alpha / tau``)
    are marked as ineligible and have no finite threshold.
    It works for 1 condition at a time.

    ``V_eff = mu_V + sqrt(2) sigma_V erfcinv(2 tau_V r / alpha)``, defined where
    ``0 < 2 tau_V r / alpha < 2`` (a silent cell or one above the ceiling ``alpha / tau_V``
    has no finite implied threshold).
    """
    from scipy.special import erfcinv

    mu, sigma, tau, rate = (np.asarray(v, dtype=float) for v in (mu, sigma, tau, rate))
    defined = np.isfinite(mu) & np.isfinite(sigma) & np.isfinite(tau) & np.isfinite(rate)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = 2.0 * tau * rate / float(alpha)
    eligible = defined & (x > 0) & (x < 2)
    v_eff = np.full(rate.size, np.nan)
    v_eff[eligible] = mu[eligible] + SQRT2 * sigma[eligible] * erfcinv(x[eligible])
    return {"v_eff": v_eff, "eligible": eligible}


def fit_threshold_only(design, v_eff, weights, *, lam: float) -> np.ndarray:
    """Weighted ridge least squares of the threshold itself (coefficients in V).
    It works across conditions, and fits one polynomial to the inferred thresholds
    (threshold_targets) of all the training rows by weighted least squares.

    Loss ``sum_i w_i ((X_i P - V_eff_i) / mV)^2 + lam sum_q (P_q / mV)^2`` over the
    second-order coefficients ``q``. It only provides a start for the rate fit.
    """
    x_mat = np.asarray(design, dtype=float)
    y = np.asarray(v_eff, dtype=float) / MV
    sw = np.sqrt(np.asarray(weights, dtype=float))
    rows, rhs = [sw[:, None] * x_mat], [sw * y]
    if lam > 0:
        reg = np.zeros((NONLINEAR.size, x_mat.shape[1]))
        reg[np.arange(NONLINEAR.size), NONLINEAR] = math.sqrt(lam)
        rows.append(reg)
        rhs.append(np.zeros(NONLINEAR.size))
    solution, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
    return solution * MV


def _condition(matrix: np.ndarray) -> float | None:
    s = np.linalg.svd(matrix, compute_uv=False)
    return float(s[0] / s[-1]) if s[-1] > 0 else None


def fit_rate_quadratic(
    design, mu, sigma, tau, rate, weights, *, alpha_free: bool, alpha_value: float,
    alpha_start: float, lam: float, start_v, max_nfev: int = 4000,
) -> tuple[np.ndarray, float, dict[str, Any]]:  # fmt: skip
    """Weighted rate-MSE fit of the quadratic threshold from an explicit ``(P, alpha)`` start.

    Residuals ``sqrt(w_i) (F_i - r_i) / 1 Hz`` plus ``sqrt(lam) P_q / 1 mV`` over the
    second-order coefficients; variables are the coefficients in mV and, when free,
    ``alpha`` within :data:`ALPHA_BOUNDS`. Returns ``(P in V, alpha, report)``.
    """
    from scipy.optimize import least_squares

    x_mat = np.asarray(design, dtype=float)
    mu, sigma, tau, obs = (np.asarray(v, dtype=float) for v in (mu, sigma, tau, rate))
    sw = np.sqrt(np.asarray(weights, dtype=float))
    p = x_mat.shape[1]
    x0 = np.concatenate(
        [np.asarray(start_v, dtype=float) / MV, [float(alpha_start)] if alpha_free else []]
    )

    def unpack(x: np.ndarray) -> tuple[np.ndarray, float]:
        return x[:p] * MV, (float(x[p]) if alpha_free else float(alpha_value))

    def residuals(x: np.ndarray) -> np.ndarray:
        c, a = unpack(x)
        z = (x_mat @ c - mu) / (SQRT2 * sigma)
        out = [sw * (a * erfc(z) / (2.0 * tau) - obs)]
        if lam > 0:
            out.append(math.sqrt(lam) * x[NONLINEAR])
        return np.concatenate(out)

    def jacobian(x: np.ndarray) -> np.ndarray:
        c, a = unpack(x)
        z = (x_mat @ c - mu) / (SQRT2 * sigma)
        dz = -2.0 / math.sqrt(math.pi) * np.exp(-(z**2)) * a / (2.0 * tau) / (SQRT2 * sigma)
        jac = sw[:, None] * dz[:, None] * x_mat * MV
        if alpha_free:
            jac = np.hstack([jac, (sw * erfc(z) / (2.0 * tau))[:, None]])
        if lam > 0:
            reg = np.zeros((NONLINEAR.size, jac.shape[1]))
            reg[np.arange(NONLINEAR.size), NONLINEAR] = math.sqrt(lam)
            jac = np.vstack([jac, reg])
        return jac

    lower = np.full(x0.size, -np.inf)
    upper = np.full(x0.size, np.inf)
    if alpha_free:
        lower[-1], upper[-1] = ALPHA_BOUNDS
        x0[-1] = float(np.clip(x0[-1], lower[-1] + 1e-6, upper[-1] - 1e-6))
    result = least_squares(
        residuals, x0, jac=jacobian, bounds=(lower, upper), method="trf", x_scale="jac",
        xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=max_nfev,
    )  # fmt: skip
    coefficients, alpha = unpack(result.x)
    full = jacobian(result.x)
    condition = _condition(full)
    limit = 1.0 / (max(full.shape) * float(np.finfo(float).eps))
    model = alpha * erfc((x_mat @ coefficients - mu) / (SQRT2 * sigma)) / (2.0 * tau)
    at_bound = bool(alpha_free and min(abs(alpha - b) for b in ALPHA_BOUNDS) < 1e-6)
    fitted = bool(result.success and np.all(np.isfinite(result.x)))
    report = {
        "training_objective": float(2.0 * result.cost),
        "weighted_rate_mse_hz2": float(np.sum(np.asarray(weights) * (model - obs) ** 2)),
        "alpha": alpha,
        "alpha_at_bound": at_bound,
        "nfev": int(result.nfev),
        "message": str(result.message),
        "full_rank": bool(condition is not None and math.isfinite(condition) and condition < limit),
        "status": "fitted" if fitted else "unable_to_fit",
    }
    # identifiable = a finite fit, alpha away from its bounds and a full-rank Jacobian
    report["identifiable"] = fitted and not at_bound and report["full_rank"]
    return coefficients, alpha, report


def quadratic_record(
    circuit: Circuit, chosen: Mapping[str, Mapping[str, Any]], train: Mapping[str, Mapping],
    label: str,
) -> dict[str, Any]:  # fmt: skip
    """A loadable record of fitted quadratic thresholds (``tf.load_response`` reads it)."""
    return {
        "kind": "sciml_mf1.quadratic-erfc/1.0.0",
        "label": label,
        "fits": {
            ct: {
                "surface": {"family": "quadratic", "basis_names": list(tf.BASIS_NAMES)},
                "coefficients_V": np.asarray(c["coefficients_V"]).tolist(),
                "alpha": float(c["alpha"]),
                "lambda": float(c["lambda"]),
                "selected_start": c["selected_start"],
            }
            for ct, c in chosen.items()
        },
        "support": {ct: support_box(circuit, ct, train[ct]) for ct in chosen},
    }


def fit_quadratic(
    rows: Sequence[Mapping[str, Any]],
    circuit: Circuit,
    *,
    incumbent: Mapping[str, Any] | None,
    cell_types: Sequence[str] = ("RS", "FS"),
    lambda_grid: Sequence[float] | None = None,
    alpha: str = "free",
    frozen_alpha: Mapping[str, float] | None = None,
    label: str = "quadratic refit",
    log: Any = None,
) -> tuple[dict[str, Any], Any]:
    """Fit the cellular quadratic as the original study did (``quad_start``).

    Per cell type and ridge value ``lambda`` of the grid, three starts are refined on the
    ``train`` rows: (1) the threshold-only ridge fit of the inverted thresholds, (2) the
    coefficients and prefactor of an earlier released quadratic (``incumbent``, a stored
    record; skipped when ``None``) and (3) the first start perturbed by 5 % Gaussian noise
    from the named ML stream. The start of lowest final training objective is that
    lambda's fit; the lambda of lowest ``development`` rate MSE (ties: the smaller) is kept.

    ``alpha`` is ``"free"`` (fitted within [0.25, 4]), ``"one"`` or ``"frozen"`` (then
    ``frozen_alpha`` gives the value per cell type). Returns the fit record (every start
    and lambda) and the fitted response.
    """
    s = settings()
    grid = [float(v) for v in (s["objectives"]["lambda_grid"] if lambda_grid is None
                                else lambda_grid)]  # fmt: skip
    arm = "quad_start"
    record: dict[str, Any] = {"by_type": {}}
    chosen: dict[str, Any] = {}
    train: dict[str, Any] = {}
    for ct in cell_types:
        t = table(rows, ct, ("train",))
        train[ct] = t
        m = moments_of(circuit, ct, t)
        ok = m["defined"]
        weights = stratum_weights(t["stratum"][ok])
        if alpha == "free":
            alpha_free, alpha_value = True, 1.0
        else:
            alpha_free = False
            alpha_value = 1.0 if alpha == "one" else float(frozen_alpha[ct])
        screen = {}
        for lam in grid:
            targets = threshold_targets(m["mu"], m["sigma"], m["tau"], t["rate"], 1.0)
            inv_ok = targets["eligible"] & ok
            inverse = fit_threshold_only(
                m["design"][inv_ok], targets["v_eff"][inv_ok],
                stratum_weights(t["stratum"][inv_ok]), lam=lam,
            )  # fmt: skip
            stream = str(s["multistart"]["stream"]).format(
                arm=arm, cell_type=ct, **{"lambda": f"{lam:g}"}
            )
            rng = named_stream(int(s["seeds"]["ml"]), stream)
            perturbed = inverse + rng.normal(0.0, 1.0, inverse.size) * 0.05 * np.maximum(
                np.abs(inverse), MV
            )
            starts: dict[str, tuple[np.ndarray, float]] = {"inverse_threshold": (inverse, 1.0)}
            if incumbent is not None:
                fit = incumbent["fits"][ct]
                starts["incumbent"] = (
                    np.asarray(fit["coefficients_V"], float),
                    float(fit["alpha"]) if alpha_free else alpha_value,
                )
            starts["perturbed"] = (perturbed, 1.0)
            fits = {}
            for name, (start_v, alpha_start) in starts.items():
                coef, a, report = fit_rate_quadratic(
                    m["design"][ok], m["mu"][ok], m["sigma"][ok], m["tau"][ok], t["rate"][ok],
                    weights, alpha_free=alpha_free, alpha_value=alpha_value,
                    alpha_start=alpha_start, lam=lam, start_v=start_v,
                )  # fmt: skip
                fits[name] = {"coefficients_V": coef, "alpha": a, "report": report}
            fitted = {k: v for k, v in fits.items() if v["report"]["status"] == "fitted"}
            best = min(fitted, key=lambda k: fitted[k]["report"]["training_objective"],
                       default=None)  # fmt: skip
            entry: dict[str, Any] = {
                "lambda": lam,
                "starts": {
                    k: {"training_objective": v["report"]["training_objective"],
                        "alpha": v["alpha"], "nfev": v["report"]["nfev"],
                        "coefficients_V": np.asarray(v["coefficients_V"]).tolist()}
                    for k, v in fits.items()
                },
                "selected_start": best,
                "development_mse_hz2": None,
            }  # fmt: skip
            if best is not None and fits[best]["report"]["identifiable"]:
                single = tf.load_response(
                    quadratic_record(
                        circuit,
                        {ct: {**fits[best], "lambda": lam, "selected_start": best}},
                        {ct: t}, "screen",
                    ),
                    circuit,
                )  # fmt: skip
                entry["development_mse_hz2"] = rate_errors(single, rows, ct, ("development",))[
                    "weighted_mse_hz2"
                ]
                entry["coefficients_V"] = np.asarray(fits[best]["coefficients_V"]).tolist()
                entry["alpha"] = float(fits[best]["alpha"])
            screen[f"{lam:g}"] = entry
            if log:
                log(f"  {ct} lambda {lam:g}: start {best}, development MSE "
                    f"{entry['development_mse_hz2']}")  # fmt: skip
        usable = [e for e in screen.values() if e["development_mse_hz2"] is not None]
        best_entry = min(usable, key=lambda e: (e["development_mse_hz2"], e["lambda"]),
                         default=None)  # fmt: skip
        record["by_type"][ct] = {
            "lambda_screen": screen,
            "chosen_lambda": None if best_entry is None else best_entry["lambda"],
        }
        if best_entry is not None:
            chosen[ct] = {
                "coefficients_V": np.asarray(best_entry["coefficients_V"]),
                "alpha": best_entry["alpha"],
                "lambda": best_entry["lambda"],
                "selected_start": best_entry["selected_start"],
            }
    if len(chosen) != len(cell_types):
        return record, None
    rec = quadratic_record(circuit, chosen, train, label)
    record["record"] = rec
    return record, tf.load_response(rec, circuit)


# ---------------------------------------------------------------------------------------- #
# The two neural alternatives
# ---------------------------------------------------------------------------------------- #


def initial_theta(rng: np.random.Generator, hidden: int, d_in: int, c0: float) -> np.ndarray:
    """Random start: ``A ~ N(0, 1/sqrt(d))``, ``a ~ U(-1, 1)``, small ``v``, output bias ``c0``."""
    a_mat = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(hidden, d_in))
    bias = rng.uniform(-1.0, 1.0, size=hidden)
    v = rng.normal(0.0, 1.0 / math.sqrt(hidden), size=hidden) * 0.1
    return np.concatenate([np.ravel(a_mat), np.ravel(bias), np.ravel(v), [float(c0)]])


def fit_mlp(
    z, rate, weights, *, head: str, hidden: int, ridge: float, theta0,
    moments: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    alpha: float | None = None, max_nfev: int = 2000,
) -> tuple[np.ndarray, dict[str, Any]]:  # fmt: skip
    """Fit ``g(z) = c + v^T tanh(A z + a)`` by weighted rate MSE with a ridge on ``A`` and ``v``.

    ``head="threshold"``: ``F = alpha erfc((g mV - mu_V) / (sqrt(2) sigma_V)) / (2 tau_V)``
    (needs ``moments = (mu_V, sigma_V, tau_V)`` and the frozen ``alpha``).
    ``head="rate"``: ``F = softplus(g)`` Hz. Residuals ``sqrt(w_i) (F_i - r_i)`` plus
    ``sqrt(ridge) theta_q`` over the weights (never the biases). A fit stopped by the
    evaluation budget ``max_nfev`` is reported as ``budget_limited``.
    """
    from scipy.optimize import least_squares

    z = np.asarray(z, dtype=float)
    obs = np.asarray(rate, dtype=float)
    sw = np.sqrt(np.asarray(weights, dtype=float))
    d_in = z.shape[1]
    mask = np.zeros(hidden * d_in + 2 * hidden + 1, dtype=bool)
    mask[: hidden * d_in] = True
    mask[hidden * d_in + hidden : hidden * d_in + 2 * hidden] = True
    if head == "threshold":
        mu, sigma, tau = (np.asarray(v, dtype=float) for v in moments)

    def rate_and_jac(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward model to compute the predicted rates and differentiates
        the predicted rates after softplus/erfc.
        """
        # Get the output g and  the Jacobian w.r.t the parameters theta
        g, dtheta = tf.mlp(theta, hidden, z, jacobian=True)
        if head == "rate":
            f = tf.softplus(g)
            df = 0.5 * (1.0 + np.tanh(0.5 * g))
        else:
            zz = (g * MV - mu) / (SQRT2 * sigma)
            f = alpha * tf._erfc_scalar(zz) / (2.0 * tau)
            df = (
                alpha / (2.0 * tau) * (-2.0 / math.sqrt(math.pi)) * np.exp(-(zz**2))
                * (MV / (SQRT2 * sigma))
            )  # fmt: skip
        return f, df[:, None] * dtheta # chain rule for the Jacobian of the residuals

    def residuals(theta: np.ndarray) -> np.ndarray:
        """ Weighted error vector for least squares.
        First computes the weighted rate errors and then ride penalization on the weights
        (not on the biases).        
        """
        f, _ = rate_and_jac(theta)
        parts = [sw * (f - obs)]
        if ridge > 0:
            parts.append(math.sqrt(ridge) * theta[mask])
        return np.concatenate(parts)

    def jacobian(theta: np.ndarray) -> np.ndarray:
        """Applies the residual weights and adds the ride rows to build the Jacobian
        of the residuals, w.r.t parameters theta, passed to Scipy.
        """
        _, jac = rate_and_jac(theta)
        jac = sw[:, None] * jac
        # add the ridge penalty to the Jacobian so that Trust Region Reflective
        # can optimize both data fit and L2 regularzation together
        if ridge > 0:
            reg = np.zeros((int(mask.sum()), theta.size))
            reg[np.arange(int(mask.sum())), np.flatnonzero(mask)] = math.sqrt(ridge)
            jac = np.vstack([jac, reg])
        return jac

    result = least_squares(
        residuals, np.asarray(theta0, dtype=float), jac=jacobian, method="trf", x_scale="jac",
        xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=int(max_nfev),
    )  # fmt: skip
    theta = np.asarray(result.x, dtype=float)
    f, _ = rate_and_jac(theta)
    report = {
        "nfev": int(result.nfev),
        "message": str(result.message),
        "budget_limited": int(result.status) == 0,
        "loss": float(2.0 * result.cost),
        "train_mse_hz2": float(np.sum(np.asarray(weights) * (f - obs) ** 2)),
        "status": "fitted" if np.all(np.isfinite(theta)) and np.all(np.isfinite(f))
        else "unable_to_fit",
    }  # fmt: skip
    return theta, report


def raw_normalization(t: Mapping[str, Any], cell_type: str) -> dict[str, Any]:
    """Training means and SDs of the raw inputs: (f_e, f_i, W pA) for RS, (f_e, f_i) for FS."""
    cols = [t["f_e"], t["f_i"], t["w"] / PA][: 3 if cell_type == "RS" else 2]
    return {
        "means": [float(np.mean(c)) for c in cols],
        "sds": [float(np.std(c, ddof=1)) for c in cols],
        "units": ["Hz", "Hz", "pA"][: len(cols)],
        "inputs": ["f_e_hz", "f_i_hz", "w_pa"][: len(cols)],
    }


def fit_neural(
    rows: Sequence[Mapping[str, Any]],
    circuit: Circuit,
    *,
    arm: str,
    frozen_alpha: Mapping[str, float] | None = None,
    cell_types: Sequence[str] = ("RS", "FS"),
    hidden: Sequence[int] | None = None,
    ridge: Sequence[float] | None = None,
    starts: int | None = None,
    max_nfev: int | None = None,
    log: Any = None,
) -> tuple[dict[str, Any], Any]:
    """Fit the isolated-cell  neural threshold and neural rate models (``th_nn`` 
    (``arm="th_nn"``) or ``rate_nn_raw`` (``arm="rate_nn_raw"``)), separately per cell type.

    Per cell type the grid hidden width x ridge x random start is fitted on the ``train``
    rows; the entry of lowest ``development`` rate MSE is kept. The defaults are the recorded
    grid (hidden 16 and 32; ridge 1e-6 and 1e-3; two starts; 2000 evaluations); pass smaller
    values for a quick example: the code path is the same.

    * ``th_nn``: inputs are the normalized moments ``(V, S, T)``; the output bias starts at
      the weighted mean of the inverted thresholds (mV); ``frozen_alpha`` is the prefactor
      of the cellular quadratic, frozen.
    * ``rate_nn_raw``: inputs are the raw ``(f_e, f_i, W)`` standardized by the training
      means and SDs; the output bias starts at ``softplus^-1`` of the weighted mean rate.
    """
    s = settings()
    m_set = s["mlp"]
    head = {"th_nn": "threshold", "rate_nn_raw": "rate"}[arm]
    hidden = [int(h) for h in (m_set["hidden"] if hidden is None else hidden)]
    ridge = [float(r) for r in (m_set["ridge"] if ridge is None else ridge)]
    starts = int(m_set["starts"] if starts is None else starts)
    max_nfev = int(m_set["max_nfev"] if max_nfev is None else max_nfev)
    record: dict[str, Any] = {"arm": arm, "by_type": {}}
    chosen: dict[str, Any] = {}
    support = {}
    for ct in cell_types:
        t = table(rows, ct, ("train",))
        m = moments_of(circuit, ct, t)
        ok = m["defined"]
        weights = stratum_weights(t["stratum"][ok])
        support[ct] = support_box(circuit, ct, t)
        norm = None
        if head == "rate":
            norm = raw_normalization(t, ct)
            cols = [t["f_e"], t["f_i"], t["w"] / PA][: len(norm["means"])]
            z = np.column_stack(
                [(c - mu) / sd for c, mu, sd in zip(cols, norm["means"], norm["sds"], strict=True)]
            )
            c0 = float(np.log(np.expm1(max(float(np.sum(weights * t["rate"][ok])), 1e-6))))
        else:
            z = m["x"]
            targets = threshold_targets(
                m["mu"], m["sigma"], m["tau"], t["rate"], float(frozen_alpha[ct])
            )
            inv = targets["eligible"] & ok
            c0 = float(np.sum(stratum_weights(t["stratum"][inv]) * targets["v_eff"][inv]) / MV)
        fits = {}
        for h in hidden:
            for lam in ridge:
                for start in range(starts):
                    name = f"H{h}/ridge{lam:g}/start{start}"
                    stream = str(m_set["stream"]).format(
                        arm=arm, cell_type=ct, hidden=h, ridge=f"{lam:g}", start=start
                    )
                    rng = named_stream(int(s["seeds"]["ml"]), stream)
                    theta0 = initial_theta(rng, h, z.shape[1], c0)
                    clock = time.perf_counter()
                    theta, report = fit_mlp(
                        z[ok], t["rate"][ok], weights, head=head, hidden=h, ridge=lam,
                        theta0=theta0,
                        moments=(m["mu"][ok], m["sigma"][ok], m["tau"][ok])
                        if head == "threshold" else None,
                        alpha=float(frozen_alpha[ct]) if head == "threshold" else None,
                        max_nfev=max_nfev,
                    )  # fmt: skip
                    report["wall_s"] = time.perf_counter() - clock
                    fit: dict[str, Any] = {
                        "features": "moments" if head == "threshold" else "raw",
                        "head": head, "hidden": h, "theta": theta.tolist(),
                        "ridge": lam, "stream": stream, "c0": c0,
                    }  # fmt: skip
                    if head == "rate":
                        fit["normalization"] = norm
                    else:
                        fit["alpha"] = float(frozen_alpha[ct])
                    entry = {"report": report, "fit": fit, "development_mse_hz2": None}
                    if report["status"] == "fitted":
                        single = tf.load_response(_neural_record({ct: fit}, {ct: support[ct]}),
                                                  circuit)  # fmt: skip
                        entry["development_mse_hz2"] = rate_errors(
                            single, rows, ct, ("development",)
                        )["weighted_mse_hz2"]
                    fits[name] = entry
                    if log:
                        log(
                            f"  {arm} {ct} {name}: nfev {report['nfev']}, train MSE "
                            f"{report['train_mse_hz2']:.6g}, development MSE "
                            f"{entry['development_mse_hz2']}, {report['wall_s']:.1f} s"
                        )
        usable = {k: v for k, v in fits.items() if v["development_mse_hz2"] is not None}
        best = min(usable, key=lambda k: usable[k]["development_mse_hz2"], default=None)
        record["by_type"][ct] = {
            "c0": c0,
            "grid": {
                k: {**v["report"], "development_mse_hz2": v["development_mse_hz2"]}
                for k, v in fits.items()
            },
            "selected": best,
        }
        if best is not None:
            chosen[ct] = fits[best]["fit"]
    if len(chosen) != len(cell_types):
        return record, None
    rec = _neural_record(chosen, support, label=f"{arm} refit")
    record["record"] = rec
    return record, tf.load_response(rec, circuit)


def _neural_record(fits: Mapping[str, Any], support: Mapping[str, Any], label: str = "screen"):
    """A loadable record of fitted networks (``tf.load_response`` reads it)."""
    return {"kind": tf.NEURAL_KIND, "label": label, "fits": dict(fits), "support": dict(support)}
