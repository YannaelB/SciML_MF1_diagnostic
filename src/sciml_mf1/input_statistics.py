r"""Input statistics inside the transfer function: the C and G responses and their map.

The classical transfer function assumes that a neuron receives *independent Poisson* trains.
In the recurrent network the arrivals at one neuron are not independent: excitatory and
inhibitory events come partly in pairs (an inhibitory event shortly after an excitatory one)
and the excitatory arrivals are burstier than Poisson. C and G keep the erfc transfer function
and the first-order equations and add a description of that input law.

**The input law.** One target receives ``lambda_e`` and ``lambda_i`` events per second, of
which ``lambda_rec`` are recurrent and the rest external (independent Poisson). Among the
recurrent events a Poisson stream of *pairs* of rate ``c`` emits an E event and, ``delta``
later, an I event. The remaining recurrent arrivals are Poisson with a rate modulated by a
slow random telegraph signal of depth ``a_e`` and correlation time ``tau_c`` (a Cox process).
``c = 0`` and ``a_e = 0`` is the independent Poisson law (:class:`Law`).

**G, generalized voltage moments.** The mean voltage ``mu_V`` is unchanged. The variance and
the correlation time are computed for the law above, in the same linearization as the
classical moments (``U_s = Q_s (E_s - mu_V) / G``, ``tau_m = C / G``):

.. math::

   \sigma_V^2 = \underbrace{\sum_s \frac{\lambda_s (U_s\tau_s)^2}{2(\tau_s+\tau_m)}}_{
   \text{independent Poisson}}
   + \underbrace{2\, U_e\tau_e\, U_i\tau_i\; c\; P(\delta)}_{\text{E-I pairs}}
   + \underbrace{(U_e\tau_e)^2 (\lambda_{rec,e}-c)^2 a_e^2\, K_{ee}}_{\text{slow excess}} ,
   \qquad \tau_V = \frac{S_V(0)}{2\sigma_V^2},

with ``S_V(0) = sum_s lambda_s (U_s tau_s)^2 + 2 U_e tau_e U_i tau_i c
+ (U_e tau_e)^2 (lambda_rec,e - c)^2 a_e^2 2 tau_c``. Because ``U_e > 0 > U_i``, pairing
*lowers* the voltage variance: paired excitation and inhibition partly cancel.
(:func:`generalized_moments`.) G then uses the usual quadratic threshold of these moments.

**C, an input-law correction of the threshold.** C keeps the classical moments and adds three
terms to the effective threshold,

.. math::

   V_{thr}^{C} = \sum_k P_k\, m_k(V,S,T) + \gamma_1 \kappa + \gamma_2 \kappa V
   + \gamma_3\, \epsilon_e, \qquad
   \kappa = \frac{c}{\sqrt{\lambda_e\lambda_i}}, \quad
   \epsilon_e = \frac{(\lambda_{rec,e}-c)^2 a_e^2\, 2\tau_c}{\lambda_e},

``kappa`` being the long-window E-I count correlation of the pairs and ``epsilon_e`` the
zero-frequency excess of the E arrivals. The correction vanishes for independent input.

**The statistics map.** During a forecast no network statistic is read. The law is predicted
from the model's own state through a frozen map fitted on *training* networks
(:class:`StatisticsMap`): the paired fraction ``rho`` and the depth ``a_e`` are
``upper * sigmoid(beta . phi(z))`` of the standardized ``nu_E``, ``nu_I`` and the recurrent
fraction of E arrivals ``q_rec = nu_E / (nu_E + u_E)``; ``c = rho min(K_e nu_E, K_i nu_I)``.

**Support and policies.** Three *support* flags say that a model is used outside what it was
fitted on: the state is outside the map's training box, the law is far from every calibration
cell condition, or the moments are outside the calibration box. Two *hard* flags say that
no value exists: an unrealizable law or an undefined rate. A **strict** forecast stops at the
first flag of either kind. A **diagnostic** forecast continues through support flags (a
labelled extrapolation) and still stops on hard flags, negative rates and non-finite values.
Nothing is clipped or repaired.

Sources: the paired and Cox families, the generalized moments and the map are those of the
correlated-input calibration study (decision records ADR0022 and ADR0023 of the lab
repository); the classical moments follow Zerlaut et al. (2018) and di Volo et al. (2019).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import erfc

from sciml_mf1 import data
from sciml_mf1.circuit import PA, Cell, Circuit, b10
from sciml_mf1.drives import Drive
from sciml_mf1.transfer_functions import normalized

SQRT2 = math.sqrt(2.0)
TICK_S = 1e-4  # the network's 0.1 ms tick (the pair delay is stored in ticks)
BIN_S = 0.005
T_S = 0.005  # MF1 relaxation time (s)
STEP_S = 0.0005  # RK4 step of the C / G forecasts (the 0.5 ms hold of the drive)
QUADRATURE_NODES = 512
SOFT_FLAGS = ("statistics_map_support_exit", "calibration_support_exit", "moment_support_exit")
HARD_FLAGS = ("undefined", "unrealizable_law")
STATE_FLAGS = ("inadmissible_state", "inadmissible_input")
#: order in which a stop is classified when several reasons hold at once
STOP_ORDER = (*HARD_FLAGS, *STATE_FLAGS, "declared_domain_exit", *SOFT_FLAGS)
CHECKPOINT = "results/checkpoints/input_statistics/frozen.json"
_BASIS_EXPONENTS = (
    (0, 0, 0),
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (2, 0, 0),
    (0, 2, 0),
    (0, 0, 2),
    (1, 1, 0),
    (1, 0, 1),
    (0, 1, 1),
)


# ---------------------------------------------------------------------------------------- #
# The input law
# ---------------------------------------------------------------------------------------- #


@dataclass
class Law:
    """Arrival law of one target (arrays broadcast together; rates in Hz, times in s).

    ``lambda_e`` / ``lambda_i`` are total arrivals, ``lambda_rec_*`` their recurrent parts,
    ``c`` the rate of E-I pairs with the I event ``delay`` later, ``a_e`` / ``a_i`` the depths
    of the slow modulation of the unpaired recurrent arrivals and ``tau_c`` its correlation
    time (``delay_z_i``: lag of the modulation of the I arrivals).
    """

    lambda_e: np.ndarray
    lambda_i: np.ndarray
    lambda_rec_e: np.ndarray
    lambda_rec_i: np.ndarray
    c: np.ndarray
    delay: np.ndarray
    a_e: np.ndarray
    a_i: np.ndarray
    tau_c: np.ndarray
    delay_z_i: np.ndarray

    FIELDS = (
        "lambda_e",
        "lambda_i",
        "lambda_rec_e",
        "lambda_rec_i",
        "c",
        "delay",
        "a_e",
        "a_i",
        "tau_c",
        "delay_z_i",
    )

    def __post_init__(self) -> None:
        arrays = np.broadcast_arrays(
            *(np.atleast_1d(np.asarray(getattr(self, k), dtype=float)) for k in self.FIELDS)
        )
        for k, v in zip(self.FIELDS, arrays, strict=True):
            setattr(self, k, v)

    @classmethod
    def independent(cls, lambda_e: Any, lambda_i: Any, rec_e: Any = None, rec_i: Any = None):
        """Independent Poisson law (no pairs, no modulation)."""
        z = np.zeros_like(np.atleast_1d(np.asarray(lambda_e, dtype=float)))
        return cls(
            lambda_e,
            lambda_i,
            lambda_e if rec_e is None else rec_e,
            lambda_i if rec_i is None else rec_i,
            z,
            z,
            z,
            z,
            z,
            z,
        )

    @classmethod
    def from_rows(cls, rows: Sequence[Mapping[str, Any]], k_e: int = 400, k_i: int = 100) -> Law:
        """Laws of controlled-cell rows (``f_e``, ``f_i``, ``c``, ``delay_ms``, ...)."""
        lam_e = np.array([k_e * float(r["f_e"]) for r in rows])
        lam_i = np.array([k_i * float(r["f_i"]) for r in rows])

        def col(name: str, default: np.ndarray | None = None) -> np.ndarray:
            out = np.array([math.nan if r.get(name) is None else float(r[name]) for r in rows])
            return out if default is None else np.where(np.isnan(out), default, out)

        a_e, a_i = col("a_e"), col("a_i")
        delay = col("delay_ms") * 1e-3
        return cls(
            lam_e,
            lam_i,
            col("lambda_rec_e", lam_e),
            col("lambda_rec_i", lam_i),
            col("c"),
            delay,
            a_e,
            a_i,
            col("tau_c_ms") * 1e-3,
            np.where((a_e > 0) | (a_i > 0), delay, 0.0),
        )

    @property
    def size(self) -> int:
        return self.lambda_e.size

    def unrealizable(self) -> np.ndarray:
        """True where the parameters are not a valid point process (never repaired)."""
        finite = np.ones(self.size, dtype=bool)
        for k in self.FIELDS:
            finite &= np.isfinite(getattr(self, k))
        with np.errstate(invalid="ignore"):
            bad = (self.lambda_e < 0) | (self.lambda_i < 0)
            bad |= ~((self.lambda_rec_e >= 0) & (self.lambda_rec_e <= self.lambda_e))
            bad |= ~((self.lambda_rec_i >= 0) & (self.lambda_rec_i <= self.lambda_i))
            bad |= ~((self.c >= 0) & (self.c <= np.minimum(self.lambda_rec_e, self.lambda_rec_i)))
            bad |= (self.delay < 0) | (self.delay_z_i < 0)
            bad |= ~((self.a_e >= 0) & (self.a_e < 1) & (self.a_i >= 0) & (self.a_i < 1))
            bad |= ((self.a_e > 0) | (self.a_i > 0)) & ~(self.tau_c > 0)
        return bad | ~finite

    def kappa(self) -> np.ndarray:
        """E-I count correlation of the pairs, ``c / sqrt(lambda_e lambda_i)`` (0 without pairs)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            value = self.c / np.sqrt(self.lambda_e * self.lambda_i)
            value = np.where((self.lambda_e > 0) & (self.lambda_i > 0), value, np.nan)
        return np.where(self.c > 0, value, 0.0)

    def excess_e(self) -> np.ndarray:
        """Zero-frequency excess of the E arrivals due to the slow modulation."""
        with np.errstate(divide="ignore", invalid="ignore"):
            value = (self.lambda_rec_e - self.c) ** 2 * self.a_e**2 * (2.0 * self.tau_c)
            value = value / self.lambda_e
        return np.where(self.a_e > 0, value, 0.0)

    def rho(self) -> np.ndarray:
        """Paired fraction ``c / min(lambda_rec,e, lambda_rec,i)``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            value = self.c / np.minimum(self.lambda_rec_e, self.lambda_rec_i)
        return np.where(self.c > 0, value, 0.0)


# ---------------------------------------------------------------------------------------- #
# Voltage moments
# ---------------------------------------------------------------------------------------- #


def production_moments(cell: Cell, lambda_e: Any, lambda_i: Any, w: Any):
    """Classical ``(mu_V, sigma_V, tau_V, tau_N)`` for total arrivals (Hz) and ``w`` (A)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        g_e = cell.Q_e * cell.tau_e * lambda_e
        g_i = cell.Q_i * cell.tau_i * lambda_i
        g = cell.gL + g_e + g_i
        tau_m = cell.C / g
        mu = (g_e * cell.E_e + g_i * cell.E_i + cell.gL * cell.EL - w) / g
        a_e = lambda_e * (cell.Q_e * (cell.E_e - mu) / g * cell.tau_e) ** 2
        a_i = lambda_i * (cell.Q_i * (cell.E_i - mu) / g * cell.tau_i) ** 2
        sigma = (a_e / (2.0 * (cell.tau_e + tau_m)) + a_i / (2.0 * (cell.tau_i + tau_m))) ** 0.5
        tau_v = (a_e + a_i) / (a_e / (cell.tau_e + tau_m) + a_i / (cell.tau_i + tau_m))
    return mu, sigma, tau_v, tau_v * (cell.gL / cell.C)


_GL_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _gauss_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    if n not in _GL_CACHE:
        x, w = np.polynomial.legendre.leggauss(n)
        _GL_CACHE[n] = (0.25 * math.pi * (x + 1.0), 0.25 * math.pi * w)  # theta in [0, pi/2]
    return _GL_CACHE[n]


def _frequency_integral(fun: Any, scale: np.ndarray, nodes: int = QUADRATURE_NODES):
    """``(1 / pi) int_0^inf fun(omega) d omega`` per row, with ``omega = scale tan(theta)``."""
    theta, weights = _gauss_legendre(nodes)
    scale = np.asarray(scale, dtype=float)[:, None]
    omega = scale * np.tan(theta)[None, :]
    jac = scale / np.cos(theta)[None, :] ** 2
    return (np.asarray(fun(omega)) * (weights[None, :] * jac)).sum(axis=-1) / math.pi


def pair_kernel(tau_e: float, tau_i: float, tau_m: np.ndarray, delay: np.ndarray) -> np.ndarray:
    r"""``P(delta)``: the voltage variance carried by one E-I pair per unit pair rate.

    ``(1/2 pi) int Re[e^{i w delta} / ((1 + i w tau_e)(1 - i w tau_i))] / (1 + w^2 tau_m^2) dw``.
    For equal synaptic decays ``tau`` it has the closed form
    ``[tau e^{-delta/tau} - tau_m e^{-delta/tau_m}] / (2 (tau^2 - tau_m^2))``; otherwise it is
    integrated numerically.
    """
    tau_m = np.asarray(tau_m, dtype=float)
    delay = np.asarray(delay, dtype=float)
    if tau_e == tau_i:
        tau = tau_e
        x = np.abs(delay)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            general = (tau * np.exp(-x / tau) - tau_m * np.exp(-x / tau_m)) / (
                2.0 * (tau**2 - tau_m**2)
            )
            t = 0.5 * (tau + tau_m)
            coincident = (t + x) * np.exp(-x / t) / (4.0 * t**2)
        return np.where(np.abs(tau - tau_m) <= 1e-6 * tau, coincident, general)
    scale = 1.0 / np.minimum(min(tau_e, tau_i), tau_m)

    def cross(omega: np.ndarray) -> np.ndarray:
        h = np.exp(1j * omega * delay[:, None]) / (
            (1.0 + 1j * omega * tau_e) * (1.0 - 1j * omega * tau_i)
        )
        return np.real(h) / (1.0 + (omega * tau_m[:, None]) ** 2)

    return _frequency_integral(cross, scale)


def generalized_moments(cell: Cell, law: Law, w: Any) -> dict[str, np.ndarray]:
    """Voltage moments under a paired / modulated arrival law (``w`` in A).

    Returns ``mu``, ``sigma``, ``tau_v``, ``tau_n`` and the variance parts ``var_production``
    (independent Poisson), ``var_pair`` and ``var_cox``. For an independent law the two
    corrections are exactly zero and the result is the classical one. ``sigma`` and ``tau_v``
    are NaN where the total variance (or ``S_V(0)``) is not positive.
    """
    w = np.broadcast_to(np.asarray(w, dtype=float), law.lambda_e.shape)
    lam_e, lam_i = law.lambda_e, law.lambda_i
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        g_e = cell.Q_e * cell.tau_e * lam_e
        g_i = cell.Q_i * cell.tau_i * lam_i
        g0 = cell.gL + g_e + g_i
        mu = (g_e * cell.E_e + g_i * cell.E_i + cell.gL * cell.EL - w) / g0
        tau_m = cell.C / g0
        ue_t = cell.Q_e * (cell.E_e - mu) / g0 * cell.tau_e
        ui_t = cell.Q_i * (cell.E_i - mu) / g0 * cell.tau_i
        a_e = lam_e * ue_t**2
        a_i = lam_i * ui_t**2
        var_prod = a_e / (2.0 * (cell.tau_e + tau_m)) + a_i / (2.0 * (cell.tau_i + tau_m))
        s0_prod = a_e + a_i
        var_pair = np.zeros_like(var_prod)
        var_cox = np.zeros_like(var_prod)
        s0_pair = np.zeros_like(var_prod)
        s0_cox = np.zeros_like(var_prod)
        re, ri = law.lambda_rec_e - law.c, law.lambda_rec_i - law.c
        paired = law.c > 0
        if paired.any():
            k_pair = np.zeros_like(var_prod)
            k_pair[paired] = pair_kernel(cell.tau_e, cell.tau_i, tau_m[paired], law.delay[paired])
            var_pair = 2.0 * ue_t * ui_t * law.c * k_pair
            s0_pair = 2.0 * ue_t * ui_t * law.c
        cox = (law.tau_c > 0) & ((law.a_e > 0) | (law.a_i > 0))
        if cox.any():
            k_ee, k_ii, k_ei = _cox_kernels(cell, law, tau_m, cox)
            var_cox = (
                ue_t**2 * re**2 * law.a_e**2 * k_ee
                + ui_t**2 * ri**2 * law.a_i**2 * k_ii
                + 2.0 * ue_t * ui_t * re * ri * law.a_e * law.a_i * k_ei
            )
            two = 2.0 * law.tau_c
            s0_cox = np.where(
                cox,
                ue_t**2 * re**2 * law.a_e**2 * two
                + ui_t**2 * ri**2 * law.a_i**2 * two
                + 2.0 * ue_t * ui_t * re * ri * law.a_e * law.a_i * two,
                0.0,
            )
        var = var_prod + var_pair + var_cox
        s0 = s0_prod + s0_pair + s0_cox
        sigma = np.where(var > 0, np.sqrt(np.where(var > 0, var, 1.0)), np.nan)
        tau_v = np.where((var > 0) & (s0 > 0), s0 / (2.0 * var), np.nan)
    return {
        "mu": mu,
        "sigma": sigma,
        "tau_v": tau_v,
        "tau_n": tau_v * cell.gL / cell.C,
        "var_production": var_prod,
        "var_pair": var_pair,
        "var_cox": var_cox,
    }


def _cox_kernels(cell: Cell, law: Law, tau_m: np.ndarray, cox: np.ndarray):
    """Unit-amplitude integrals of the slow-modulation terms (ee, ii, ei), zero where unused."""
    n = law.size
    k_ee, k_ii, k_ei = np.zeros(n), np.zeros(n), np.zeros(n)
    tau_c = np.where(cox, law.tau_c, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_c = 1.0 / np.minimum(np.minimum(min(cell.tau_e, cell.tau_i), tau_m), tau_c)

    def lorentz(omega: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return 2.0 * tau_c[rows, None] / (1.0 + (omega * tau_c[rows, None]) ** 2)

    for sel, tau_s, out in (
        (cox & (law.a_e > 0), cell.tau_e, k_ee),
        (cox & (law.a_i > 0), cell.tau_i, k_ii),
    ):
        if sel.any():
            rows = np.flatnonzero(sel)
            out[rows] = _frequency_integral(
                lambda om, rows=rows, tau_s=tau_s: (
                    lorentz(om, rows)
                    / ((1 + (om * tau_s) ** 2) * (1 + (om * tau_m[rows, None]) ** 2))
                ),
                s_c[rows],
            )
    both = cox & (law.a_e > 0) & (law.a_i > 0)
    if both.any():
        rows = np.flatnonzero(both)

        def cross(om: np.ndarray) -> np.ndarray:
            h = np.exp(1j * om * law.delay_z_i[rows, None]) / (
                (1.0 + 1j * om * cell.tau_e) * (1.0 - 1j * om * cell.tau_i)
            )
            return np.real(h) * lorentz(om, rows) / (1.0 + (om * tau_m[rows, None]) ** 2)

        k_ei[rows] = _frequency_integral(cross, s_c[rows])
    return k_ee, k_ii, k_ei


def threshold_basis(v: np.ndarray, s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The ten monomials ``1, V, S, T, V^2, S^2, T^2, VS, VT, ST``, shape ``(n, 10)``."""
    x = np.column_stack([np.ravel(v), np.ravel(s), np.ravel(t)])
    return np.column_stack(
        [np.prod(x ** np.asarray(e, dtype=float), axis=1) for e in _BASIS_EXPONENTS]
    )


# ---------------------------------------------------------------------------------------- #
# The C and G transfer functions of one cell type
# ---------------------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ArmTF:
    """Fitted erfc transfer function of one arm and cell type (frozen record).

    ``arm`` is ``"C"`` (classical moments + input-law threshold terms), ``"G"`` (generalized
    moments), ``"pooled"`` or ``"independent"`` (classical moments, no input-law term; the
    two controls of the calibration study). ``coefficients`` are in V: the ten quadratic
    terms followed, for C, by ``gamma_1`` (kappa), ``gamma_2`` (kappa V) and ``gamma_3``
    (excess_e).
    """

    arm: str
    cell_type: str
    coefficients: np.ndarray
    alpha: float
    cox_descriptor: bool

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> ArmTF:
        return cls(
            str(record["arm"]),
            str(record["cell_type"]),
            np.asarray(record["coefficients_V"], dtype=float),
            float(record["alpha"]),
            bool(record["cox_descriptor"]),
        )

    @property
    def generalized(self) -> bool:
        return self.arm in ("G", "G+residual")

    @property
    def corrected(self) -> bool:
        return self.arm in ("C", "G+residual")

    def moments(self, cell: Cell, law: Law, w: Any) -> dict[str, np.ndarray]:
        """The moments this arm reads: generalized for G, classical otherwise."""
        if self.generalized:
            return generalized_moments(cell, law, w)
        mu, sigma, tau_v, tau_n = production_moments(cell, law.lambda_e, law.lambda_i, w)
        return {"mu": mu, "sigma": sigma, "tau_v": tau_v, "tau_n": tau_n}

    def design(self, cell: Cell, law: Law, w: Any) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Threshold design matrix (one column per coefficient) and the moments."""
        m = self.moments(cell, law, w)
        v, s, t = normalized(m["mu"], m["sigma"], m["tau_n"])
        x = threshold_basis(v, s, t)
        if self.corrected:
            kappa = law.kappa()
            extra = [kappa, kappa * np.ravel(v)]
            if self.cox_descriptor:
                extra.append(law.excess_e())
            x = np.hstack([x, np.column_stack(extra)])
        return x, m

    def rate(self, cell: Cell, law: Law, w: Any) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Rate (Hz; NaN where undefined) and the moments, for laws and held ``w`` (A)."""
        x, m = self.design(cell, law, w)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            z = (x @ self.coefficients - m["mu"]) / (SQRT2 * m["sigma"])
            rate = self.alpha * erfc(z) / (2.0 * m["tau_v"])
        return rate, m


# ---------------------------------------------------------------------------------------- #
# The statistics map: from the model's own state to the input law
# ---------------------------------------------------------------------------------------- #


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def map_features(nu_e: Any, nu_i: Any, u_e: Any, w_pa: Any) -> dict[str, np.ndarray]:
    """Features of a state: ``nu_E``, ``nu_I``, ``q_rec = nu_E / (nu_E + u_E)`` and ``W_pa``."""
    nu_e, nu_i, u_e, w_pa = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(v, dtype=float)) for v in (nu_e, nu_i, u_e, w_pa))
    )
    tot = nu_e + u_e
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(tot > 0, nu_e / tot, np.nan)
    return {"nu_E": nu_e, "nu_I": nu_i, "q_rec": q, "W_pa": w_pa}


def map_basis(cols: np.ndarray, order: str) -> np.ndarray:
    out = [np.ones(cols.shape[0])]
    if order in ("linear", "quadratic"):
        out += [cols[:, j] for j in range(cols.shape[1])]
    if order == "quadratic":
        for j in range(cols.shape[1]):
            for k in range(j, cols.shape[1]):
                out.append(cols[:, j] * cols[:, k])
    return np.column_stack(out)


@dataclass(frozen=True)
class StatisticsMap:
    """Frozen map of one target population: state -> (rho, a_e) and the pair delay.

    Each output is ``upper * sigmoid(beta . phi(z))`` with ``z`` the standardized features it
    uses and ``phi`` constant, linear or quadratic. ``support_box`` is the range of each used
    feature over the training points; outside it the map extrapolates and the
    ``statistics_map_support_exit`` flag is raised.
    """

    population: str
    mean: Mapping[str, float]
    scale: Mapping[str, float]
    outputs: Mapping[str, Mapping[str, Any]]  # name -> features, order, beta, upper
    support_box: Mapping[str, tuple[float, float]]
    delay_ticks: int
    tau_c_s: float | None

    @classmethod
    def from_record(cls, r: Mapping[str, Any]) -> StatisticsMap:
        return cls(
            population=str(r["population"]),
            mean=dict(r["standardization"]["mean"]),
            scale=dict(r["standardization"]["scale"]),
            outputs={
                k: {
                    "features": tuple(v["features"]),
                    "order": str(v["order"]),
                    "beta": np.asarray(v["beta"], dtype=float),
                    "upper": float(v["upper"]),
                }
                for k, v in r["outputs"].items()
            },
            support_box={k: (float(v[0]), float(v[1])) for k, v in r["support_box"].items()},
            delay_ticks=int(r["delay_ticks"]),
            tau_c_s=r.get("tau_c_s"),
        )

    def evaluate(self, features: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Map outputs (``rho``, ``a_e``, ...) at feature values."""
        n = next(iter(features.values())).size
        out = {}
        for name, o in self.outputs.items():
            cols = (
                np.column_stack(
                    [(features[f] - self.mean[f]) / self.scale[f] for f in o["features"]]
                )
                if o["features"]
                else np.zeros((n, 0))
            )
            out[name] = o["upper"] * sigmoid(map_basis(cols, o["order"]) @ o["beta"])
        return out

    def distance_outside(self, features: Mapping[str, np.ndarray]) -> np.ndarray:
        """Distance to the training box in standardized units (0 inside, inf if undefined)."""
        n = next(iter(features.values())).size
        d2 = np.zeros(n)
        undefined = np.zeros(n, dtype=bool)
        for k, (lo, hi) in self.support_box.items():
            v = features[k]
            undefined |= ~np.isfinite(v)
            with np.errstate(invalid="ignore"):
                excess = np.maximum(np.maximum(lo - v, 0.0), v - hi)
            d2 = d2 + (excess / self.scale[k]) ** 2
        return np.where(undefined, np.inf, np.sqrt(d2))

    def law(self, nu_e: Any, nu_i: Any, u_e: Any, u_i: Any, w_pa: Any, k_e: int, k_i: int):
        """The law at a state: pairs are split from the model's own recurrent arrivals.

        Returns the :class:`Law` and the distance outside the training box.
        """
        nu_e, nu_i, u_e, u_i, w_pa = np.broadcast_arrays(
            *(np.atleast_1d(np.asarray(v, dtype=float)) for v in (nu_e, nu_i, u_e, u_i, w_pa))
        )
        lam_e = k_e * (nu_e + u_e)
        lam_i = k_i * (nu_i + u_i)
        # the external rate is read back from the total, as the calibration records do
        features = map_features(nu_e, nu_i, lam_e / k_e - nu_e, w_pa)
        out = self.evaluate(features)
        return (
            law_from_descriptors(
                nu_e,
                nu_i,
                lam_e,
                lam_i,
                rho=out["rho"],
                a_e=out.get("a_e", 0.0),
                a_i=out.get("a_i", 0.0),
                delay_ticks=self.delay_ticks,
                tau_c_s=self.tau_c_s,
                k_e=k_e,
                k_i=k_i,
            ),
            self.distance_outside(features),
        )


def law_from_descriptors(
    nu_e: Any,
    nu_i: Any,
    lambda_e: Any,
    lambda_i: Any,
    *,
    rho: Any,
    a_e: Any,
    a_i: Any,
    delay_ticks: int,
    tau_c_s: float | None,
    k_e: int = 400,
    k_i: int = 100,
) -> Law:
    """Law of dimensionless descriptors at given recurrent rates: ``c = rho min(K nu)``."""
    nu_e = np.atleast_1d(np.asarray(nu_e, dtype=float))
    lam_rec_e, lam_rec_i = k_e * nu_e, k_i * np.atleast_1d(np.asarray(nu_i, dtype=float))
    a_e = np.broadcast_to(np.asarray(a_e, dtype=float), nu_e.shape)
    a_i = np.broadcast_to(np.asarray(a_i, dtype=float), nu_e.shape)
    cox = (a_e > 0) | (a_i > 0)
    return Law(
        lambda_e=lambda_e,
        lambda_i=lambda_i,
        lambda_rec_e=lam_rec_e,
        lambda_rec_i=lam_rec_i,
        c=np.asarray(rho, dtype=float) * np.minimum(lam_rec_e, lam_rec_i),
        delay=np.full(nu_e.shape, delay_ticks * TICK_S),
        a_e=a_e,
        a_i=a_i,
        tau_c=np.where(cox, float(tau_c_s or 0.0), 0.0),
        delay_z_i=np.where(cox, delay_ticks * TICK_S, 0.0),
    )


# ---------------------------------------------------------------------------------------- #
# Calibration support of one arm and cell type
# ---------------------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CalibrationSupport:
    """Where the controlled-cell calibration of one arm and cell type was sampled.

    A query is inside when (1) every applicable coordinate lies within the training bounds,
    (2) at least ``min_neighbours`` training conditions lie within ``radius`` in coordinates
    divided by declared response scales (about 1 Hz of cell response per unit), and (3) the
    arm's ``(mu_V, sigma_V, tau_V)`` lie in the training moment box. The pair delay is
    compared only between laws with pairs, ``tau_c`` only between modulated laws.
    """

    cell_type: str
    coordinates: tuple[str, ...]
    scales: np.ndarray
    points: np.ndarray  # (n_points, n_coordinates), NaN where a coordinate does not apply
    bounds: tuple[tuple[float | None, float | None], ...]
    radius: float
    min_neighbours: int
    moment_box: Mapping[str, tuple[float, float]]

    @classmethod
    def from_record(cls, r: Mapping[str, Any]) -> CalibrationSupport:
        pts = np.array([[math.nan if v is None else float(v) for v in row] for row in r["points"]])
        return cls(
            str(r["cell_type"]),
            tuple(r["coordinates"]),
            np.asarray(r["scales"], dtype=float),
            pts,
            tuple(tuple(None if x is None else float(x) for x in b) for b in r["bounds"]),
            float(r["radius"]),
            int(r["min_neighbours"]),
            {k: (float(v[0]), float(v[1])) for k, v in r["moment_box"].items()},
        )

    def query(self, law: Law, w_pa: Any, k_e: int = 400, k_i: int = 100) -> np.ndarray:
        """Coordinates ``(n, d)`` of laws and held ``W`` (NaN where not applicable)."""
        kappa = law.kappa()
        values = {
            "f_e": law.lambda_e / k_e,
            "f_i": law.lambda_i / k_i,
            "w_pa": np.broadcast_to(np.asarray(w_pa, dtype=float), kappa.shape),
            "kappa": kappa,
            "delay_ms": np.where(kappa > 0, law.delay * 1e3, np.nan),
            "a_e": law.a_e,
        }
        with np.errstate(divide="ignore", invalid="ignore"):
            values["log2_tau_c"] = np.where(
                (law.a_e > 0) & (law.tau_c * 1e3 > 0), np.log2(law.tau_c * 1e3), np.nan
            )
        return np.column_stack([values[c] for c in self.coordinates])

    def check(
        self, law: Law, w_pa: Any, moments: Mapping[str, np.ndarray], k_e: int = 400, k_i: int = 100
    ):
        """Return ``(calibration_exit, moment_exit, nearest)`` boolean / float arrays."""
        q = self.query(law, w_pa, k_e, k_i)
        out_of_bounds = np.zeros(q.shape[0], dtype=bool)
        with np.errstate(invalid="ignore"):
            for j, (lo, hi) in enumerate(self.bounds):
                if lo is None:
                    continue
                v = q[:, j]
                out_of_bounds |= np.isfinite(v) & ~((v >= lo) & (v <= hi))
        # masked scaled squared distances to every training condition, by expansion
        p = self.points / self.scales
        mp = np.isfinite(p)
        p0 = np.where(mp, p, 0.0)
        qs = q / self.scales
        mq = np.isfinite(qs)
        q0 = np.where(mq, qs, 0.0)
        d2 = (mq.astype(float) @ (p0**2).T) - 2.0 * (q0 @ p0.T) + ((q0**2) @ mp.T.astype(float))
        d = np.sqrt(np.maximum(d2, 0.0))
        within = np.count_nonzero(d <= self.radius, axis=1)
        moment_exit = np.zeros(q.shape[0], dtype=bool)
        phys = {
            "mu_mV": moments["mu"] * 1e3,
            "sigma_mV": moments["sigma"] * 1e3,
            "tau_V_ms": moments["tau_v"] * 1e3,
        }
        with np.errstate(invalid="ignore"):
            for k, (lo, hi) in self.moment_box.items():
                v = phys[k]
                moment_exit |= ~(np.isfinite(v) & (v >= lo) & (v <= hi))
        return out_of_bounds | (within < self.min_neighbours), moment_exit, d.min(axis=1)


# ---------------------------------------------------------------------------------------- #
# The model: an arm, a circuit, the frozen map and supports
# ---------------------------------------------------------------------------------------- #


@dataclass
class InputStatisticsModel:
    """C or G for one circuit: transfer functions, statistics maps and supports.

    ``circuit`` supplies the cells, ``b_E`` and ``tau_w``; the transfer functions, maps and
    supports are frozen records. In the physiological-transfer study the same records are
    read with a changed circuit (the b10 map with the condition's cells).
    """

    arm: str
    circuit: Circuit
    tf: dict[str, ArmTF]  # per cell type
    maps: dict[str, StatisticsMap | None]  # per population ("E", "I"); None: independent law
    supports: dict[str, CalibrationSupport]  # per cell type
    label: str = ""

    def law(self, population: str, nu_e: Any, nu_i: Any, u_e: Any, u_i: Any, w_pa: Any = 0.0):
        """Input law of one target population at a model state (and the map distance)."""
        k_e, k_i = self.circuit.k_e, self.circuit.k_i
        smap = self.maps.get(population)
        if smap is None or self.arm in ("independent", "pooled"):
            nu_e, nu_i, u_e, u_i = np.broadcast_arrays(
                *(np.atleast_1d(np.asarray(v, dtype=float)) for v in (nu_e, nu_i, u_e, u_i))
            )
            law = Law.independent(k_e * (nu_e + u_e), k_i * (nu_i + u_i), k_e * nu_e, k_i * nu_i)
            return law, np.zeros(law.size)
        return smap.law(nu_e, nu_i, u_e, u_i, w_pa, k_e, k_i)

    def evaluate(
        self, population: str, nu_e: Any, nu_i: Any, u_e: Any, u_i: Any, w_pa: Any = 0.0
    ) -> dict[str, Any]:
        """Rate (Hz), flags and diagnostics of one population at model states.

        ``nu_e``, ``nu_i`` are the model's own rates, ``u_e``, ``u_i`` the external source
        rates (Hz) and ``w_pa`` the adaptation (pA; used for E only). No flag raises here.
        """
        cell_type = "RS" if population == "E" else "FS"
        cell = self.circuit.cell(cell_type)
        law, map_distance = self.law(population, nu_e, nu_i, u_e, u_i, w_pa)
        n = law.size
        w_a = (
            np.broadcast_to(np.asarray(w_pa, dtype=float), (n,)) * PA
            if population == "E"
            else np.zeros(n)
        )
        flags = {k: np.zeros(n, dtype=bool) for k in (*SOFT_FLAGS, *HARD_FLAGS)}
        flags["unrealizable_law"] = law.unrealizable()
        rate, m = self.tf[cell_type].rate(cell, law, w_a)
        cal_exit, moment_exit, nearest = self.supports[cell_type].check(
            law, w_a / PA, m, self.circuit.k_e, self.circuit.k_i
        )
        ok = ~flags["unrealizable_law"]
        flags["statistics_map_support_exit"] = ok & (map_distance != 0.0)
        flags["calibration_support_exit"] = ok & cal_exit
        flags["moment_support_exit"] = ok & moment_exit
        rate = np.where(ok, rate, np.nan)
        flags["undefined"] = ok & ~np.isfinite(rate)
        return {
            "rate": rate,
            "flags": flags,
            "law": law,
            "moments": m,
            "rho": law.rho(),
            "kappa": law.kappa(),
            "map_distance": map_distance,
            "calibration_nearest": nearest,
        }

    def population_rates(
        self, f_e: Any, f_i: Any, w_pA: Any, *, u_e: Any = 0.0, u_i: Any = 0.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(F_E, F_I, flagged)`` at total per-afferent rates ``f = nu + u``.

        Unlike the classical response, C and G need to know which part of the input is
        recurrent: pass the external rates ``u_e``, ``u_i`` (the recurrent rates are
        ``f - u``). ``flagged`` is true for any support or hard flag.
        """
        nu_e = np.asarray(f_e, dtype=float) - u_e
        nu_i = np.asarray(f_i, dtype=float) - u_i
        e = self.evaluate("E", nu_e, nu_i, u_e, u_i, w_pA)
        i = self.evaluate("I", nu_e, nu_i, u_e, u_i, 0.0)
        flagged = np.zeros(e["rate"].size, dtype=bool)
        for part in (e, i):
            for v in part["flags"].values():
                flagged |= v
        return e["rate"], i["rate"], flagged


def load_model(
    arm: str,
    circuit: Circuit | None = None,
    checkpoint: str | Path | None = None,
    map_regime: str = "b10",
) -> InputStatisticsModel:
    """Load a frozen arm (``"C"``, ``"G"``, ``"pooled"`` or ``"independent"``).

    ``circuit`` defaults to nominal b10; pass ``circuit.condition(name)`` to read the same
    frozen records with the cells of a transfer condition. ``checkpoint`` defaults to the
    bundled frozen record of the calibration study.
    """
    record = data.load_json(checkpoint or data.path(CHECKPOINT))
    return model_from_record(record, arm, circuit or b10(), map_regime)


def model_from_record(
    record: Mapping[str, Any], arm: str, circuit: Circuit, map_regime: str = "b10"
) -> InputStatisticsModel:
    """Build a model from a frozen record (``tf``, ``maps``, ``supports``)."""
    return InputStatisticsModel(
        arm=arm,
        circuit=circuit,
        tf={ct: ArmTF.from_record(record["tf"][f"{arm}/{ct}"]) for ct in ("RS", "FS")},
        maps={
            p: StatisticsMap.from_record(record["maps"][f"{map_regime}/{p}"]) for p in ("E", "I")
        },
        supports={
            ct: CalibrationSupport.from_record(record["supports"][f"{arm}/{ct}"])
            for ct in ("RS", "FS")
        },
        label=f"{arm} ({map_regime} statistics map)",
    )


# ---------------------------------------------------------------------------------------- #
# Forecasts under a declared policy
# ---------------------------------------------------------------------------------------- #


def drift(model: InputStatisticsModel, x: np.ndarray, u: np.ndarray, closure_time: float = T_S):
    """Right-hand side of MF1 with the model's response, the rates and every flag.

    ``x`` is ``(n, 3)`` in (Hz, Hz, pA) and ``u`` ``(n, 2)`` in Hz. Returns ``(rhs, rates,
    flags)`` with ``flags[name]`` true if either population raises it.
    """
    c = model.circuit
    # recurrent and external per-afferent rates, in the arithmetic of the input mapping
    nu_e = (c.k_e * x[:, 0]) / c.k_e
    nu_i = (c.k_i * x[:, 1]) / c.k_i
    u_e = (c.k_e * u[:, 0]) / c.k_e
    u_i = (c.k_i * u[:, 1]) / c.k_i
    e = model.evaluate("E", nu_e, nu_i, u_e, u_i, x[:, 2])
    i = model.evaluate("I", nu_e, nu_i, u_e, u_i, 0.0)
    rhs = np.empty_like(x)
    rhs[:, 0] = (e["rate"] - x[:, 0]) / closure_time
    rhs[:, 1] = (i["rate"] - x[:, 1]) / closure_time
    rhs[:, 2] = -x[:, 2] / c.tau_w + (c.b_e / PA) * x[:, 0]
    flags = {k: e["flags"][k] | i["flags"][k] for k in e["flags"]}
    return rhs, np.column_stack([e["rate"], i["rate"]]), flags


def forecast(
    model: InputStatisticsModel,
    x0: np.ndarray,
    drives: Sequence[Drive],
    policy: str = "strict",
    *,
    horizon: float = 4.0,
    step: float = STEP_S,
    closure_time: float = T_S,
    events: bool = True,
) -> dict[str, Any]:
    """Forecast several cases with C or G under the ``"strict"`` or ``"diagnostic"`` policy.

    Fixed-step RK4 at ``step`` (the drive is held over each step), bin averages on the 5 ms
    grid. Every RK stage is checked: a non-finite or negative-rate state, a negative input, a
    hard flag or a non-finite derivative stops the case under both policies; a support flag
    stops it under the strict policy only. A stopped case keeps the bins completed before the
    stop (``valid_bins``) and NaN afterwards; it has no full-window score.

    A third policy, ``"declared_domain"``, serves models that declare an outer operating
    domain (``model.domain_exit(x, u)``; :mod:`sciml_mf1.joint_response`): it continues
    through support flags like the diagnostic policy and also stops, at any stage, where
    the state leaves that domain (stop class ``declared_domain_exit``).

    Returns
    -------
    dict
        ``bins`` ``(n, n_bins, 3)``, ``valid_bins`` ``(n,)``, ``status`` (``"completed"`` or
        ``"stopped"`` per case), ``stop`` (``None`` or ``{"time_s", "class"}``) and
        ``first_exit`` (``None`` or ``{"time_s", "class"}``): the first time the forecast is
        outside support, from the flags at accepted states and, for a strict run, its stop.
        ``outside_s`` is the time spent outside each kind of support. ``strict_valid_bins``
        and ``strict_stop`` say where the strict policy stops on the same trajectory: a
        diagnostic run therefore also gives the strict forecast, ``bins[:strict_valid_bins]``.
    """
    if policy not in ("strict", "diagnostic", "declared_domain"):
        raise ValueError("policy must be 'strict', 'diagnostic' or 'declared_domain'")
    x = np.array(x0, dtype=float).reshape(-1, 3)
    n = x.shape[0]
    n_bins = round(horizon / BIN_S)
    per_bin = round(BIN_S / step)
    h = BIN_S / per_bin
    n_steps = n_bins * per_bin
    u_mid = np.stack(
        [d.evaluate(np.arange(n_steps) * h + 0.5 * h) for d in drives]
    )  # (n, steps, 2)
    # input in force at each accepted state: the held value starting at that time
    u_at = np.stack([d.evaluate(np.arange(n_steps + 1) * h) for d in drives])
    stopping = (*SOFT_FLAGS, *HARD_FLAGS) if policy == "strict" else HARD_FLAGS
    alive = np.ones(n, dtype=bool)
    bins = np.full((n, n_bins, 3), np.nan)
    valid = np.zeros(n, dtype=int)
    stop: list[dict[str, Any] | None] = [None] * n
    first_exit: list[dict[str, Any] | None] = [None] * n
    strict_alive = np.ones(n, dtype=bool)
    strict_valid = np.zeros(n, dtype=int)
    strict_stop: list[dict[str, Any] | None] = [None] * n
    outside_since = {f: np.full(n, np.nan) for f in SOFT_FLAGS}
    outside_s = {f: np.zeros(n) for f in SOFT_FLAGS}

    def kill(
        mask: np.ndarray,
        time_s: float,
        reasons: Mapping[str, np.ndarray],
        default: str = "numerical_failure",
    ) -> None:
        for j in np.flatnonzero(mask & alive):
            cls = next((k for k in STOP_ORDER if k in reasons and reasons[k][j]), None)
            stop[j] = {"time_s": float(time_s), "class": cls or default}
            if first_exit[j] is None and cls in SOFT_FLAGS:
                first_exit[j] = dict(stop[j])
        alive[mask] = False

    def stage(state: np.ndarray, u: np.ndarray, time_s: float) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            bad_state = ~np.all(np.isfinite(state), axis=1) | (state[:, 0] < 0) | (state[:, 1] < 0)
            bad_input = ~np.all(np.isfinite(u), axis=1)
            neg_input = np.any(u < 0, axis=1)
        rhs, _rates, flags = drift(model, state, u, closure_time)
        reasons = {"inadmissible_state": bad_state | bad_input, "inadmissible_input": neg_input}
        raised = bad_state | bad_input | neg_input
        ok = ~raised
        for name in stopping:
            reasons[name] = flags[name] & ok
            raised |= reasons[name]
        if policy == "declared_domain":  # the declared outer boundary stops as well
            reasons["declared_domain_exit"] = model.domain_exit(state, u) & ok
            raised |= reasons["declared_domain_exit"]
        raised |= ~np.all(np.isfinite(rhs), axis=1)
        # where the strict policy would stop on this trajectory (any flag at any stage)
        soft = {name: flags[name] & ok for name in SOFT_FLAGS}
        would_stop = raised | soft[SOFT_FLAGS[0]] | soft[SOFT_FLAGS[1]] | soft[SOFT_FLAGS[2]]
        for j in np.flatnonzero(would_stop & strict_alive & alive):
            both = {**reasons, **soft}
            cls = next((k for k in STOP_ORDER if k in both and both[k][j]), "numerical_failure")
            strict_stop[j] = {"time_s": float(time_s), "class": cls}
        strict_alive[would_stop] = False
        stopping_now = np.flatnonzero(raised & alive)
        kill(raised, time_s, reasons)
        for j in stopping_now:  # a declared-domain stop names the coordinates that were left
            if stop[j]["class"] == "declared_domain_exit":
                stop[j].update(left=model.domain_left(state[j], u[j]), state=state[j].tolist())
        return rhs

    def accepted(state: np.ndarray, u: np.ndarray, time_s: float) -> None:
        """Support flags and MF1 conditions at an accepted state (never an RK stage)."""
        _rhs, rates, flags = drift(model, state, u, closure_time)
        for name in SOFT_FLAGS:
            on = flags[name] & alive
            since = outside_since[name]
            entering = on & np.isnan(since)
            for j in np.flatnonzero(entering):
                if first_exit[j] is None:
                    first_exit[j] = {"time_s": float(time_s), "class": name}
            since[entering] = time_s
            leaving = ~on & ~np.isnan(since) & alive
            outside_s[name][leaving] += time_s - since[leaving]
            since[leaving] = np.nan
        with np.errstate(invalid="ignore"):
            negative = np.any(state[:, :2] < 0, axis=1) | np.any(closure_time * rates < 0, axis=1)
        strict_alive[negative] = False
        kill(negative, time_s, {}, "condition_violated")

    if events:
        accepted(x, u_at[:, 0], 0.0)
    k = 0
    for b in range(n_bins):
        integral = np.zeros((n, 3))
        for _ in range(per_bin):
            t = k * h
            u = u_mid[:, k]
            k1 = stage(x, u, t)
            k2 = stage(x + h / 2 * k1, u, t + h / 2)
            k3 = stage(x + h / 2 * k2, u, t + h / 2)
            k4 = stage(x + h * k3, u, t + h)
            integral = integral + h * x + h * h * (k1 + k2 + k3) / 6.0
            x_new = x + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            x = np.where(alive[:, None], x_new, x)
            k += 1
            if events:
                accepted(x, u_at[:, k], k * h)
            else:
                with np.errstate(invalid="ignore"):
                    negative = np.any(x[:, :2] < 0, axis=1)
                strict_alive[negative] = False
                kill(negative, k * h, {}, "condition_violated")
        bins[alive, b] = integral[alive] / BIN_S
        valid[alive] = b + 1
        strict_valid[alive & strict_alive] = b + 1
        if not alive.any():
            break
    end = n_steps * h
    for name in SOFT_FLAGS:
        still = ~np.isnan(outside_since[name])
        last = np.where(alive, end, [s["time_s"] if s else end for s in stop])
        outside_s[name][still] += (last - outside_since[name])[still]
    return {
        "bins": bins,
        "valid_bins": valid,
        "status": ["completed" if v == n_bins else "stopped" for v in valid],
        "stop": stop,
        "first_exit": first_exit,
        "outside_s": outside_s,
        "strict_valid_bins": strict_valid,
        "strict_stop": strict_stop,
        "policy": policy,
        "step_s": h,
    }
