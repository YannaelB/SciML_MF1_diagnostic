r"""Transfer functions: from the input a neuron receives to its firing rate.

The semi-analytic transfer function (TF) of Zerlaut et al. (2018), with the adaptation current
in the voltage mean as in di Volo et al. (2019), has three steps.

1. **Voltage moments.** A neuron receives ``K_e`` excitatory and ``K_i`` inhibitory afferents
   firing at ``f_e`` and ``f_i`` (Hz each), as independent Poisson trains of conductance
   steps ``Q`` decaying with ``tau``. With total arrival rates ``lambda_s = K_s f_s``:

   .. math::

      \mu_{G_s} = Q_s \tau_s \lambda_s,\quad G = g_L + \mu_{G_e} + \mu_{G_i},\quad
      \tau_m = C / G,\quad
      \mu_V = \frac{\mu_{G_e} E_e + \mu_{G_i} E_i + g_L E_L - W}{G},

      U_s = \frac{Q_s (E_s - \mu_V)}{G},\quad
      \sigma_V^2 = \sum_s \frac{\lambda_s (U_s \tau_s)^2}{2(\tau_s + \tau_m)},\quad
      \tau_V = \frac{\sum_s \lambda_s (U_s \tau_s)^2}{\sum_s \lambda_s (U_s \tau_s)^2 /
      (\tau_s + \tau_m)} .

2. **Effective threshold.** A function of the centred and scaled moments
   ``V = (mu_V + 60 mV) / 10 mV``, ``S = (sigma_V - 4 mV) / 6 mV``,
   ``T = tau_V g_L / C - 0.5``. The classical form is the quadratic polynomial with ten
   coefficients per cell type, in the order ``1, V, S, T, V^2, S^2, T^2, VS, VT, ST``.

3. **Rate.** ``F = alpha * erfc((V_thr - mu_V) / (sqrt(2) sigma_V)) / (2 tau_V)`` in Hz.

A *response* object bundles a circuit with one such function for RS and FS cells and exposes
``population_rates(f_e, f_i, w_pA) -> (F_E, F_I, flagged)``; this is the only thing the
first-order mean field (:mod:`sciml_mf1.mf1`) asks of it. ``flagged`` marks evaluations that
are undefined or outside the box of conditions the function was calibrated on. Nothing is
clipped: a strict forecast stops at the first flagged evaluation.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import erfc

from sciml_mf1.circuit import PA, Cell, Circuit

SQRT2 = math.sqrt(2.0)
SQRTPI = math.sqrt(math.pi)
#: centre and scale of (mu_V [V], sigma_V [V], tau_N [-]) in the threshold coordinates
NORMALIZATION = {"mu_V": (-60e-3, 10e-3), "sigma_V": (4e-3, 6e-3), "tau_N": (0.5, 1.0)}
BASIS_NAMES = ("1", "V", "S", "T", "V^2", "S^2", "T^2", "V*S", "V*T", "S*T")


# ---------------------------------------------------------------------------------------- #
# Voltage moments and the erfc rate
# ---------------------------------------------------------------------------------------- #


def membrane_moments(cell: Cell, f_e: Any, f_i: Any, w: Any, k_e: int, k_i: int):
    """Return ``(mu_V, sigma_V, tau_V, tau_N)`` for per-afferent rates (Hz) and ``w`` (A).

    ``mu_V`` and ``sigma_V`` are in V, ``tau_V`` in s and ``tau_N = tau_V gL / C`` is
    dimensionless. An all-zero input has no defined ``tau_V`` (NaN).
    """
    f_e, f_i, w = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (f_e, f_i, w)))
    lam_e, lam_i = k_e * f_e, k_i * f_i
    with np.errstate(divide="ignore", invalid="ignore"):
        g_e = cell.Q_e * cell.tau_e * lam_e
        g_i = cell.Q_i * cell.tau_i * lam_i
        g = cell.gL + g_e + g_i
        tau_m = cell.C / g
        mu = (g_e * cell.E_e + g_i * cell.E_i + cell.gL * cell.EL - w) / g
        a_e = lam_e * (cell.Q_e * (cell.E_e - mu) / g * cell.tau_e) ** 2
        a_i = lam_i * (cell.Q_i * (cell.E_i - mu) / g * cell.tau_i) ** 2
        sigma = (a_e / (2.0 * (cell.tau_e + tau_m)) + a_i / (2.0 * (cell.tau_i + tau_m))) ** 0.5
        tau_v = (a_e + a_i) / (a_e / (cell.tau_e + tau_m) + a_i / (cell.tau_i + tau_m))
    return mu, sigma, tau_v, tau_v * (cell.gL / cell.C)


def normalized(mu: Any, sigma: Any, tau_n: Any):
    """The threshold coordinates ``(V, S, T)`` of the moments."""
    (m0, dm), (s0, ds), (t0, dt) = (NORMALIZATION[k] for k in ("mu_V", "sigma_V", "tau_N"))
    return (mu - m0) * (1.0 / dm), (sigma - s0) * (1.0 / ds), (tau_n - t0) * (1.0 / dt)


def quadratic_basis(x: np.ndarray) -> np.ndarray:
    """The ten monomials ``1, V, S, T, V^2, S^2, T^2, VS, VT, ST`` of ``x = (V, S, T)``."""
    v, s, t = x[:, 0], x[:, 1], x[:, 2]
    return np.column_stack([np.ones_like(v), v, s, t, v * v, s * s, t * t, v * s, v * t, s * t])


def erfc_rate(threshold: Any, mu: Any, sigma: Any, tau_v: Any, alpha: Any = 1.0):
    """``alpha * erfc((V_thr - mu_V) / (sqrt(2) sigma_V)) / (2 tau_V)`` in Hz."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return alpha * erfc((threshold - mu) / (SQRT2 * sigma)) / (2.0 * tau_v)


# ---------------------------------------------------------------------------------------- #
# Support: the box of conditions a function was calibrated on
# ---------------------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SupportBox:
    """Bounding box of the calibration conditions of one cell type."""

    f_e: tuple[float, float]  # per-afferent excitatory rate (Hz)
    f_i: tuple[float, float]  # per-afferent inhibitory rate (Hz)
    w: tuple[float, float]  # held adaptation (A)
    V: tuple[float, float]
    S: tuple[float, float]
    T: tuple[float, float]

    @classmethod
    def from_record(cls, support: Mapping[str, Any]) -> SupportBox:
        m = support["normalized_moments"]
        return cls(
            f_e=tuple(float(v) for v in support["source_rate_hz"]["external_exc"]),
            f_i=tuple(float(v) for v in support["source_rate_hz"]["external_inh"]),
            w=tuple(float(v) for v in support["adaptation_A"]),
            V=tuple(float(v) for v in m["V"]),
            S=tuple(float(v) for v in m["S"]),
            T=tuple(float(v) for v in m["T"]),
        )

    def flags(self, f_e: np.ndarray, f_i: np.ndarray, w: np.ndarray, x: np.ndarray):
        """Return the named support flags of an evaluation (each a boolean array)."""
        invalid = ~(np.isfinite(f_e) & np.isfinite(f_i) & np.isfinite(w)) | (f_e < 0) | (f_i < 0)
        zero = (f_e == 0) & (f_i == 0) & ~invalid
        outside = np.zeros(f_e.size, dtype=bool)
        with np.errstate(invalid="ignore"):
            for j, (lo, hi) in enumerate((self.V, self.S, self.T)):
                outside |= (x[:, j] < lo) | (x[:, j] > hi)
        return {
            "invalid_input": invalid,
            "zero_input": zero,
            "source_rate_outside_sampled_box": (f_e < self.f_e[0])
            | (f_e > self.f_e[1])
            | (f_i < self.f_i[0])
            | (f_i > self.f_i[1]),
            "adaptation_outside_sampled_range": ((w < self.w[0]) | (w > self.w[1])) & ~invalid,
            "moments_outside_sampled_box": outside & ~(invalid | zero),
        }


# ---------------------------------------------------------------------------------------- #
# The quadratic-threshold erfc response
# ---------------------------------------------------------------------------------------- #


@dataclass
class QuadraticErfc:
    """erfc TF with a quadratic effective threshold for RS and FS cells.

    ``coefficients[cell_type]`` holds the ten threshold coefficients in V (or an ``(m, 10)``
    array to evaluate ``m`` coefficient sets at once), ``alpha`` the fixed rate prefactors
    and ``support`` the calibration boxes. The cellular quadratic of the paper and its
    network refit theta_1 are both instances; they differ only in ``coefficients``.
    """

    circuit: Circuit
    coefficients: dict[str, np.ndarray]
    alpha: dict[str, float]
    support: dict[str, SupportBox]
    label: str = "quadratic erfc"

    @classmethod
    def from_record(cls, record: Mapping[str, Any], circuit: Circuit) -> QuadraticErfc:
        """Build from a stored provider record (the cells come from ``circuit``)."""
        fits = record["fits"]
        return cls(
            circuit=circuit,
            coefficients={ct: np.asarray(fits[ct]["coefficients_V"], float) for ct in fits},
            alpha={ct: float(fits[ct]["alpha"]) for ct in fits},
            support={ct: SupportBox.from_record(record["support"][ct]) for ct in fits},
            label=str(record.get("label", "quadratic erfc")),
        )

    @classmethod
    def load(cls, path: str | Path, circuit: Circuit) -> QuadraticErfc:
        return cls.from_record(json.loads(Path(path).read_text(encoding="utf-8")), circuit)

    def shifted(self, deltas: Mapping[str, np.ndarray], label: str | None = None) -> QuadraticErfc:
        """Return a copy with ``deltas[cell_type]`` (V) added to the coefficients."""
        return QuadraticErfc(
            self.circuit,
            {ct: self.coefficients[ct] + np.asarray(deltas[ct], float) for ct in ("RS", "FS")},
            dict(self.alpha),
            dict(self.support),
            label or self.label,
        )

    def on(self, circuit: Circuit) -> QuadraticErfc:
        """Return the same fitted function read with another circuit's cells."""
        return QuadraticErfc(
            circuit, dict(self.coefficients), dict(self.alpha), dict(self.support), self.label
        )

    def threshold(self, cell_type: str, x: np.ndarray, coefficients: np.ndarray | None = None):
        """Effective threshold (V) at normalized moments ``x = (V, S, T)``, shape ``(m, 3)``."""
        basis = quadratic_basis(x)
        coefs = self.coefficients[cell_type] if coefficients is None else coefficients
        coefs = np.asarray(coefs, dtype=float)
        if coefs.ndim == 1:
            coefs = np.broadcast_to(coefs, (basis.shape[0], coefs.size))
        return np.einsum("mp,mp->m", basis, coefs)

    def evaluate(
        self,
        cell_type: str,
        f_e: Any,
        f_i: Any,
        w: Any,
        *,
        coefficients: np.ndarray | None = None,
        sensitivity: bool = False,
    ):
        """Rate (Hz), support flags and, optionally, ``dF/dP`` (Hz per V, ``(m, 10)``).

        ``f_e`` and ``f_i`` are per-afferent rates (Hz) and ``w`` the adaptation current (A).
        """
        cell = self.circuit.cell(cell_type)
        f_e, f_i, w = np.broadcast_arrays(
            *(np.asarray(v, dtype=float).ravel() for v in (f_e, f_i, w))
        )
        mu, sigma, tau_v, tau_n = (
            np.ravel(v)
            for v in membrane_moments(cell, f_e, f_i, w, self.circuit.k_e, self.circuit.k_i)
        )
        x = np.column_stack(normalized(mu, sigma, tau_n))
        basis = quadratic_basis(x)
        coefs = self.coefficients[cell_type] if coefficients is None else coefficients
        coefs = np.asarray(coefs, dtype=float)
        if coefs.ndim == 1:
            coefs = np.broadcast_to(coefs, (basis.shape[0], coefs.size))
        thr = np.einsum("mp,mp->m", basis, coefs)
        alpha = self.alpha[cell_type]
        d_rate = None
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            z = (thr - mu) / (SQRT2 * sigma)
            rate = alpha * erfc(z) / (2.0 * tau_v)
            if sensitivity:
                d_rate = (
                    alpha / (2.0 * tau_v) * (-2.0 / SQRTPI) * np.exp(-(z**2)) / (SQRT2 * sigma)
                )[:, None] * basis
        flags = self.support[cell_type].flags(f_e, f_i, w, x)
        return rate, flags, d_rate

    def rate(self, cell_type: str, f_e: Any, f_i: Any, w: Any) -> np.ndarray:
        """Rate only (Hz); no support information."""
        return self.evaluate(cell_type, f_e, f_i, w)[0]

    def population_rates(self, f_e: np.ndarray, f_i: np.ndarray, w_pA: np.ndarray):
        """``(F_E, F_I, flagged)`` for the mean field: RS reads ``W``, FS has none."""
        rate_e, flags_e, _ = self.evaluate("RS", f_e, f_i, np.asarray(w_pA, float) * PA)
        rate_i, flags_i, _ = self.evaluate("FS", f_e, f_i, np.zeros_like(f_e))
        flagged = np.any(np.stack(list(flags_e.values()) + list(flags_i.values())), axis=0)
        return rate_e, rate_i, flagged


class TVBSimPair(QuadraticErfc):
    """The pinned default coefficient pair of the laboratory code TVBSim, read with b10 cells.
    The coefficients of the FS cells comes from (Sacha et al., 2025) and the RS from an
    unpublished fit made by Hugo Martin (Destexhe's team).

    Same erfc form and moments, no rate prefactor (``alpha = 1``). The data its coefficients
    were fitted on were not located, so its calibration box is unknown: nothing certifies an
    evaluation, and a forecast stops only where the formula is undefined or the state leaves
    the physical domain. It is an external comparator, not a calibration of this study.
    """

    @classmethod
    def from_record(cls, record: Mapping[str, Any], circuit: Circuit) -> TVBSimPair:
        """Build from the pinned record (it carries no calibration box)."""
        fits = record["fits"]
        everywhere = SupportBox(*(((-np.inf, np.inf),) * 6))
        return cls(
            circuit=circuit,
            coefficients={ct: np.asarray(fits[ct]["coefficients_V"], float) for ct in fits},
            alpha={ct: float(fits[ct]["alpha"]) for ct in fits},
            support={ct: everywhere for ct in fits},
            label=str(record.get("label", "TVBSim pair")),
        )

    def population_rates(self, f_e: np.ndarray, f_i: np.ndarray, w_pA: np.ndarray):
        """``(F_E, F_I, flagged)``; ``flagged`` marks undefined evaluations only."""
        rate_e, flags_e, _ = self.evaluate("RS", f_e, f_i, np.asarray(w_pA, float) * PA)
        rate_i, flags_i, _ = self.evaluate("FS", f_e, f_i, np.zeros_like(f_e))
        undefined = (
            flags_e["invalid_input"]
            | flags_e["zero_input"]
            | flags_i["invalid_input"]
            | flags_i["zero_input"]
            | ~np.isfinite(rate_e)
            | ~np.isfinite(rate_i)
        )
        return rate_e, rate_i, undefined


# ---------------------------------------------------------------------------------------- #
# Neural alternatives fitted to the same isolated-cell rates
# ---------------------------------------------------------------------------------------- #


def mlp_unpack(theta: np.ndarray, hidden: int, d_in: int):
    """Split a packed parameter vector into ``(A (H, d), a (H), v (H), c)``."""
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (hidden * d_in + 2 * hidden + 1,):
        raise ValueError(f"theta has {theta.size} entries; hidden {hidden} x inputs {d_in}.")
    a_mat = theta[: hidden * d_in].reshape(hidden, d_in)
    bias = theta[hidden * d_in : hidden * d_in + hidden]
    v = theta[hidden * d_in + hidden : hidden * d_in + 2 * hidden]
    return a_mat, bias, v, float(theta[-1])


def mlp(theta: np.ndarray, hidden: int, z: np.ndarray, *, jacobian: bool = False):
    """One-hidden-layer network ``g(z) = c + v^T tanh(A z + a)`` on rows ``z`` ``(n, d)``.

    With ``jacobian`` also return ``dg/dtheta`` ``(n, p)`` in the packed order (A, a, v, c).
    """
    z = np.asarray(z, dtype=float)
    z = z.reshape(-1, z.shape[-1])
    a_mat, bias, v, c = mlp_unpack(theta, hidden, z.shape[1])
    t = np.tanh(z @ a_mat.T + bias)
    g = t @ v + c
    if not jacobian:
        return g
    vs = v[None, :] * (1.0 - t * t)
    d_a = (vs[:, :, None] * z[:, None, :]).reshape(z.shape[0], hidden * z.shape[1])
    return g, np.hstack([d_a, vs, t, np.ones((z.shape[0], 1))])


def softplus(g: np.ndarray) -> np.ndarray:
    """Stable ``log(1 + exp(g))``."""
    g = np.asarray(g, dtype=float)
    return np.maximum(g, 0.0) + np.log1p(np.exp(-np.abs(g)))


_erfc_scalar = np.vectorize(math.erfc, otypes=[float])


def _support_flags(response: Any, cell_type: str, f_e, f_i, w) -> dict[str, np.ndarray]:
    """Support flags of a neural response (its calibration box has the same layout)."""
    cell = response.circuit.cell(cell_type)
    mu, sigma, _tau_v, tau_n = (
        np.ravel(v)
        for v in membrane_moments(cell, f_e, f_i, w, response.circuit.k_e, response.circuit.k_i)
    )
    x = np.column_stack(normalized(mu, sigma, tau_n))
    return response.support[cell_type].flags(f_e, f_i, w, x)


@dataclass
class NeuralThreshold:
    """``th_nn``: the erfc TF with a small neural network as effective threshold.

    ``V_thr = g(V, S, T)`` in mV, where ``g`` is a one-hidden-layer tanh network of the same
    three normalized moments the quadratic uses; the rate is the same erfc expression with
    the prefactor ``alpha`` frozen at the value of the cellular quadratic. Only the threshold
    function is more flexible; the inputs, the moments and the erfc are unchanged.
    """

    circuit: Circuit
    theta: dict[str, np.ndarray]
    hidden: dict[str, int]
    alpha: dict[str, float]
    support: dict[str, SupportBox]
    label: str = "th_nn"

    @classmethod
    def from_record(cls, record: Mapping[str, Any], circuit: Circuit) -> NeuralThreshold:
        fits = record["fits"]
        return cls(
            circuit=circuit,
            theta={ct: np.asarray(fits[ct]["theta"], float) for ct in fits},
            hidden={ct: int(fits[ct]["hidden"]) for ct in fits},
            alpha={ct: float(fits[ct]["alpha"]) for ct in fits},
            support={ct: SupportBox.from_record(record["support"][ct]) for ct in fits},
            label=str(record.get("label", "th_nn")),
        )

    def on(self, circuit: Circuit) -> NeuralThreshold:
        """Return the same fitted function read with the cells of another circuit."""
        return NeuralThreshold(
            circuit, dict(self.theta), dict(self.hidden), dict(self.alpha), dict(self.support),
            self.label,
        )  # fmt: skip

    def features(self, cell_type: str, f_e: Any, f_i: Any, w: Any):
        """Network inputs ``(V, S, T)`` and the moments ``(mu_V, sigma_V, tau_V)``."""
        cell = self.circuit.cell(cell_type)
        mu, sigma, tau_v, tau_n = membrane_moments(
            cell, f_e, f_i, w, self.circuit.k_e, self.circuit.k_i
        )
        v, s, t = normalized(mu, sigma, tau_n)
        z = np.column_stack([np.ravel(v), np.ravel(s), np.ravel(t)])
        return z, (np.ravel(mu), np.ravel(sigma), np.ravel(tau_v))

    def threshold(self, cell_type: str, f_e: Any, f_i: Any, w: Any = 0.0) -> np.ndarray:
        """Effective threshold (V)."""
        z, _ = self.features(cell_type, f_e, f_i, w)
        return mlp(self.theta[cell_type], self.hidden[cell_type], z) * 1e-3

    def evaluate(self, cell_type: str, f_e: Any, f_i: Any, w: Any):
        """Rate (Hz; NaN where the input is undefined) and the support flags."""
        f_e, f_i, w = np.broadcast_arrays(
            *(np.asarray(v, dtype=float).ravel() for v in (f_e, f_i, w))
        )
        flags = _support_flags(self, cell_type, f_e, f_i, w)
        defined = ~(flags["zero_input"] | flags["invalid_input"])
        rate = np.full(f_e.size, np.nan)
        if np.any(defined):
            with np.errstate(divide="ignore", invalid="ignore"):
                z, (mu, sigma, tau_v) = self.features(
                    cell_type, f_e[defined], f_i[defined], w[defined]
                )
                g = mlp(self.theta[cell_type], self.hidden[cell_type], z)
                zz = (g * 1e-3 - mu) / (SQRT2 * sigma)
                rate[defined] = self.alpha[cell_type] * _erfc_scalar(zz) / (2.0 * tau_v)
        return rate, flags, None

    def rate(self, cell_type: str, f_e: Any, f_i: Any, w: Any) -> np.ndarray:
        """Rate only (Hz)."""
        return self.evaluate(cell_type, f_e, f_i, w)[0]

    def population_rates(self, f_e: np.ndarray, f_i: np.ndarray, w_pA: np.ndarray):
        """``(F_E, F_I, flagged)`` for the mean field."""
        rate_e, flags_e, _ = self.evaluate("RS", f_e, f_i, np.asarray(w_pA, float) * PA)
        rate_i, flags_i, _ = self.evaluate("FS", f_e, f_i, np.zeros_like(f_e))
        flagged = np.any(np.stack(list(flags_e.values()) + list(flags_i.values())), axis=0)
        return rate_e, rate_i, flagged


@dataclass
class NeuralRate:
    """``rate_nn_raw``: a direct neural firing-rate function, with no moments and no erfc.

    ``F = softplus(g(z))`` Hz with ``z`` the standardized raw inputs: per-afferent rates
    ``f_e``, ``f_i`` (Hz) and, for RS cells, the adaptation ``W`` (pA). Means and standard
    deviations of the training rows standardize the inputs. Nothing of the semi-analytic
    theory enters: the function is determined by the cell data alone.
    """

    circuit: Circuit
    theta: dict[str, np.ndarray]
    hidden: dict[str, int]
    means: dict[str, np.ndarray]
    sds: dict[str, np.ndarray]
    support: dict[str, SupportBox]
    label: str = "rate_nn_raw"

    @classmethod
    def from_record(cls, record: Mapping[str, Any], circuit: Circuit) -> NeuralRate:
        fits = record["fits"]
        return cls(
            circuit=circuit,
            theta={ct: np.asarray(fits[ct]["theta"], float) for ct in fits},
            hidden={ct: int(fits[ct]["hidden"]) for ct in fits},
            means={ct: np.asarray(fits[ct]["normalization"]["means"], float) for ct in fits},
            sds={ct: np.asarray(fits[ct]["normalization"]["sds"], float) for ct in fits},
            support={ct: SupportBox.from_record(record["support"][ct]) for ct in fits},
            label=str(record.get("label", "rate_nn_raw")),
        )

    def on(self, circuit: Circuit) -> NeuralRate:
        """Return the same fitted function attached to another circuit.

        The function itself reads no cell parameter, so a changed synaptic decay does not
        change its output; only the support flags (computed from moments) use the cells.
        """
        return NeuralRate(
            circuit, dict(self.theta), dict(self.hidden), dict(self.means), dict(self.sds),
            dict(self.support), self.label,
        )  # fmt: skip

    def features(self, cell_type: str, f_e: Any, f_i: Any, w: Any) -> np.ndarray:
        """Standardized inputs ``z``: (f_e, f_i, W in pA) for RS, (f_e, f_i) for FS."""
        m, s = self.means[cell_type], self.sds[cell_type]
        cols = [f_e, f_i, w / PA][: m.size]
        return np.column_stack([(c - mj) / sj for c, mj, sj in zip(cols, m, s, strict=True)])

    def evaluate(self, cell_type: str, f_e: Any, f_i: Any, w: Any):
        """Rate (Hz; NaN where the input is undefined) and the support flags."""
        f_e, f_i, w = np.broadcast_arrays(
            *(np.asarray(v, dtype=float).ravel() for v in (f_e, f_i, w))
        )
        flags = _support_flags(self, cell_type, f_e, f_i, w)
        defined = ~(flags["zero_input"] | flags["invalid_input"])
        rate = np.full(f_e.size, np.nan)
        if np.any(defined):
            z = self.features(cell_type, f_e[defined], f_i[defined], w[defined])
            rate[defined] = softplus(mlp(self.theta[cell_type], self.hidden[cell_type], z))
        return rate, flags, None

    def rate(self, cell_type: str, f_e: Any, f_i: Any, w: Any) -> np.ndarray:
        """Rate only (Hz)."""
        return self.evaluate(cell_type, f_e, f_i, w)[0]

    def population_rates(self, f_e: np.ndarray, f_i: np.ndarray, w_pA: np.ndarray):
        """``(F_E, F_I, flagged)`` for the mean field."""
        rate_e, flags_e, _ = self.evaluate("RS", f_e, f_i, np.asarray(w_pA, float) * PA)
        rate_i, flags_i, _ = self.evaluate("FS", f_e, f_i, np.zeros_like(f_e))
        flagged = np.any(np.stack(list(flags_e.values()) + list(flags_i.values())), axis=0)
        return rate_e, rate_i, flagged


# ---------------------------------------------------------------------------------------- #
# Loading a stored response
# ---------------------------------------------------------------------------------------- #

#: record kinds this package reads
QUADRATIC_KINDS = ("mesoreduce.smooth-threshold-transfer/1.0.0", "sciml_mf1.quadratic-erfc/1.0.0")
NEURAL_KIND = "mesoreduce.neural-transfer/1.0.0"
TVBSIM_KIND = "mesoreduce.tvbsim-default-transfer/1.0.0"


def load_response(record_or_path: Mapping[str, Any] | str | Path, circuit: Circuit):
    """Build the response of a stored record for ``circuit`` (dispatch on ``record["kind"]``).

    The record holds the fitted function (coefficients or weights, prefactor, calibration
    box); the cells come from ``circuit``, so the same frozen function can be read at another
    physiological setting (the transfer study does exactly this).
    """
    if isinstance(record_or_path, Mapping):
        record = record_or_path
    else:
        record = json.loads(Path(record_or_path).read_text(encoding="utf-8"))
    kind = record.get("kind")
    if kind in QUADRATIC_KINDS:
        for fit in record["fits"].values():
            family = fit.get("surface", {}).get("family", "quadratic")
            if family != "quadratic":
                raise ValueError(f"Only quadratic thresholds are implemented, not {family!r}.")
        return QuadraticErfc.from_record(record, circuit)
    if kind == TVBSIM_KIND:
        return TVBSimPair.from_record(record, circuit)
    if kind == NEURAL_KIND:
        heads = {fit["head"] for fit in record["fits"].values()}
        features = {fit["features"] for fit in record["fits"].values()}
        if heads == {"threshold"} and features == {"moments"}:
            return NeuralThreshold.from_record(record, circuit)
        if heads == {"rate"} and features == {"raw"}:
            return NeuralRate.from_record(record, circuit)
        raise ValueError(f"Unsupported neural response: features {features}, head {heads}.")
    raise ValueError(f"Unknown response record kind {kind!r}.")
