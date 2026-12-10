r"""J, the joint generalized-moment response: the input law, then an average over neurons.

C and G (:mod:`sciml_mf1.input_statistics`) describe how the recurrent arrivals of one neuron
are organized (E-I pairs, slow excitatory modulation) and evaluate the transfer function at the
*population-mean* input. J keeps the first-order equations and adds two things.

**1. Regular unpaired inhibition.** The recurrent inhibitory arrivals that are not part of a
pair (rate ``lambda_R = lambda_rec,i - c``) are not Poisson: they are more regular. They are
modelled as a superposition of renewal trains with gamma intervals of shape ``k`` after a dead
time ``Delta``, each of rate ``r = h nu_I`` (the *renewal predictor* ``h``, ``k``, ``Delta`` is
frozen). The excess of their spectrum over a Poisson train of the same rate is

.. math::

   \frac{X(\omega)}{\lambda_R} = \mathrm{Re}\,\frac{1 + P(\omega)}{1 - P(\omega)} - 1, \qquad
   P(\omega) = \frac{e^{-i\omega\Delta}}{(1 + i\omega / (k\beta))^{k}}, \quad
   \beta = \frac{r}{1 - r\Delta},

negative at low frequency: regular inhibition carries *less* slow power than Poisson inhibition.

**Generalized moments from arrival spectra.** With the usual linearization of the conductance
membrane (``G_0 = g_L + \sum_s Q_s\tau_s\lambda_s``, ``\tau_m = C/G_0``,
``\mu_0 = (\sum_s Q_s\tau_s\lambda_s E_s + g_L E_L - W)/G_0``, ``d_s = E_s - \mu_0``,
``g_s = Q_s\tau_s/G_0``), the voltage spectrum is a filtered sum of the arrival spectra
``S_ee``, ``S_ii`` and ``S_ei`` (Poisson shot noise, plus the slow excess of E, the renewal
excess of I and the delayed pairs). Its integrals give

.. math::

   \sigma_V^2 = d_e^2 A_{ee} + d_i^2 A_{ii} + 2 d_e d_i A_{ei}, \qquad
   \tau_V = \frac{d_e^2 B_{ee} + d_i^2 B_{ii} + 2 d_e d_i B_{ei}}{2\sigma_V^2},

and a *corrected mean voltage*: because the conductance and the voltage fluctuate together, the
mean is not ``\mu_0`` but

.. math::

   \mu_V = \mu_0 - \big[d_e (A_{ee} + P_e) + d_i (A_{ii} + P_i)\big].

The kernels ``A``, ``B``, ``P`` (:func:`kernels`) depend on the arrivals, the law and the cell's
``Q``, ``\tau_e``, ``\tau_i``, ``C``, ``g_L``; the adaptation ``W`` moves ``\mu_0`` only
(:func:`moments_from_kernels`). For independent Poisson input they are the classical moments.
The firing rate is the erfc expression of :mod:`sciml_mf1.transfer_functions` with a quadratic
threshold in these moments, **fitted on isolated cells** driven by such laws (prefactor 1).

**2. The average over neurons.** Neurons of one population do not receive the same input: the
number of afferents and their rates differ. The recurrent arrival intensities of a target are
taken as two independent Gaussian variables with means ``K_s \nu_s`` and variances

.. math::

   \mathrm{Var}(\lambda_{rec,s}) = K_s (1 - p)\, \nu_s^2\, (1 + CV_s^2), \qquad
   CV_s^2 = a_s\, \nu_E^{\,c_s},

(``K_s`` afferents drawn with probability ``p``; ``CV_s`` is the dispersion of the presynaptic
rates, a frozen power law of ``\nu_E``). The response is averaged over a 9 x 9 Gauss-Hermite
grid of ``(\lambda_{rec,e}, \lambda_{rec,i})``; the moments are recomputed **at every node**
and every node is kept.

**Node-specific adaptation.** A neuron that fires more adapts more. On an excitatory target each
node carries its own adaptation ``W_i = \kappa r_i``, proportional to its own rate
``r_i = F(\text{node}_i, W_i)``, with ``\kappa`` chosen so that the node average of ``W_i`` is
the population ``W`` of the state (:func:`allocate_adaptation`; one root). At a stationary state
this is the identity ``W_i = b_E \tau_w r_i``.

**What is frozen and what a circuit changes.** The thresholds, their calibration boxes, the
statistics map (paired fraction and slow depth from the model state, the same record at every
adaptation value), the renewal predictor, the dispersion law and the declared domain are frozen
records (:data:`CHECKPOINT`, copied unchanged from the lab study). A circuit enters through the
equations only: ``b_E`` and ``\tau_w`` in the adaptation equation, ``\tau_e``, ``\tau_i`` and
the quanta in every kernel above, ``K`` and ``p`` in the node variances.

**Policy.** J runs under its own *declared-domain continuation*
(:func:`forecast`): the three support flags of C and G (state outside the map's training box,
quadrature mass outside the calibrated cell inputs, or outside the calibrated moments) are
recorded and the forecast continues. It stops when the law is undefined or unrealizable, when
the state or the input is inadmissible, and when the state, a cell input or a classical
moment leaves the study's declared boxes (``declared_domain_exit``). Nothing is clipped.

Sources: the moment response, its spectra and the declared-domain policy of the lab study
``moment_response_calibration_v1`` (decision record ADR0030); the renewal law of ADR0026.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import erfc

from sciml_mf1 import data
from sciml_mf1 import input_statistics as ins
from sciml_mf1.circuit import PA, Cell, Circuit, b10
from sciml_mf1.drives import Drive
from sciml_mf1.transfer_functions import normalized

SQRT2 = math.sqrt(2.0)
OMEGA_SCALE = 300.0  # rad / s: 1 / tau_m, 1 / tau_s and 1 / tau_c lie between 100 and 500
CHECKPOINT = "results/checkpoints/joint_response/frozen.json"
STOP_DOMAIN = "declared_domain_exit"
POLICY = "declared_domain"
SOFT_FLAGS, HARD_FLAGS = ins.SOFT_FLAGS, ins.HARD_FLAGS
_GRIDS: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]] = {}
_HERMITE: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_FILTERS: dict[tuple[float, ...], dict[str, np.ndarray]] = {}


# ---------------------------------------------------------------------------------------- #
# Quadrature grids
# ---------------------------------------------------------------------------------------- #


def hermite_nodes(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite nodes of a standard normal variable and weights that sum to 1."""
    if int(n) not in _HERMITE:
        z, w = np.polynomial.hermite_e.hermegauss(int(n))
        _HERMITE[int(n)] = (z, w / w.sum())
    return _HERMITE[int(n)]


def frequency_grid(nodes: int, scale: float = OMEGA_SCALE) -> tuple[np.ndarray, np.ndarray]:
    r"""Frequencies ``omega`` (rad/s) and weights with ``\int f d\omega / 2\pi = \sum w f``.

    For an even ``f``: Gauss-Legendre nodes in ``theta`` with ``omega = scale tan(theta)``.
    """
    key = (int(nodes), float(scale))
    if key not in _GRIDS:
        x, w = np.polynomial.legendre.leggauss(int(nodes))
        theta = 0.25 * math.pi * (x + 1.0)
        _GRIDS[key] = (scale * np.tan(theta), 0.25 * w * scale / np.cos(theta) ** 2)
    return _GRIDS[key]


# ---------------------------------------------------------------------------------------- #
# The arrival law at the quadrature nodes, its spectra and the generalized moments
# ---------------------------------------------------------------------------------------- #


def renewal_unit_excess(omega: Any, rate: Any, dead: float, shape: float) -> np.ndarray:
    r"""``X(\omega)/\lambda_R``: spectrum of the renewal remainder minus Poisson, per unit rate.

    One renewal train has rate ``rate`` (Hz), dead time ``dead`` (s) and gamma intervals of
    shape ``shape``. ``1 - P`` is computed without cancellation at low frequency.
    """
    omega, rate = np.asarray(omega, float), np.asarray(rate, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = rate / (1.0 - rate * dead)
        x = omega / (shape * beta)
        log_modulus = -0.5 * shape * np.log1p(x * x)  # log |P|
        phase = omega * dead + shape * np.arctan(x)  # -arg P
        modulus = np.exp(log_modulus)
        re = -np.expm1(log_modulus) + 2.0 * modulus * np.sin(0.5 * phase) ** 2  # Re (1 - P)
        im = modulus * np.sin(phase)  # Im (1 - P)
        den = re * re + im * im
        return np.where(den > 0, 2.0 * re / den, np.nan) - 2.0


@dataclass
class NodeLaw:
    """Arrival law of one target population at the quadrature nodes of ``S`` states.

    ``lambda_e``, ``lambda_i`` (total arrivals), ``rec_e``, ``rec_i`` (their recurrent parts)
    and ``c`` (rate of E-I pairs) have shape ``(S, N)`` in Hz. ``a_e`` (depth of the slow
    modulation of the unpaired recurrent E arrivals), ``tau_c`` (its correlation time, s) and
    ``ren_rate`` (rate of one renewal train of the unpaired recurrent I arrivals, Hz) have
    one value per state, ``(S,)``. ``delay`` (s, the I event of a pair after its E event),
    ``ren_dead`` (s) and ``ren_shape`` are scalars.
    """

    lambda_e: np.ndarray
    lambda_i: np.ndarray
    rec_e: np.ndarray
    rec_i: np.ndarray
    c: np.ndarray
    delay: float
    a_e: np.ndarray
    tau_c: np.ndarray
    ren_rate: np.ndarray
    ren_dead: float
    ren_shape: float

    @property
    def remainder_i(self) -> np.ndarray:
        """Unpaired recurrent inhibitory arrivals ``lambda_R`` (Hz)."""
        return self.rec_i - self.c

    @property
    def regular(self) -> np.ndarray:
        """Nodes whose inhibitory remainder is not Poisson, ``(S, N)``."""
        poisson = (self.ren_dead == 0) and (self.ren_shape == 1)
        return (self.ren_rate[:, None] > 0) & (self.remainder_i > 0) & (not poisson)

    def unrealizable(self) -> np.ndarray:
        """States with a node that is not a valid point process (never repaired), ``(S,)``."""
        tol = 1e-9
        a_e, tau_c, rate = self.a_e[:, None], self.tau_c[:, None], self.ren_rate[:, None]
        with np.errstate(invalid="ignore"):
            bad = ~np.isfinite(self.lambda_e + self.lambda_i + self.rec_e + self.rec_i + self.c)
            bad |= ~np.isfinite(a_e + tau_c + rate)
            bad |= (self.lambda_e < 0) | (self.lambda_i < 0)
            bad |= (self.rec_e < -tol) | (self.rec_e > self.lambda_e * (1 + tol) + tol)
            bad |= (self.rec_i < -tol) | (self.rec_i > self.lambda_i * (1 + tol) + tol)
            limit = np.minimum(self.rec_e, self.rec_i)
            bad |= (self.c < 0) | (self.c > limit * (1 + tol) + tol)
            bad |= (a_e < 0) | (a_e >= 1) | ((a_e > 0) & ~(tau_c > 0))
            bad |= (rate < 0) | (self.regular & (rate * self.ren_dead >= 1.0))
        fixed_ok = self.delay >= 0 and self.ren_dead >= 0 and self.ren_shape > 0
        return bad.any(axis=1) | (not fixed_ok)


def synaptic_filters(tau_e: float, tau_i: float, delay: float, nodes: int) -> dict[str, Any]:
    r"""Frequency grid and the synaptic factors of the kernels (cached per decay and delay).

    ``exc`` and ``inh`` are ``weight / (1 + \omega^2\tau_s^2)``; ``pair_even`` and
    ``pair_odd`` are the real part, and ``\omega`` times the imaginary part, of
    ``e^{i\omega\,delay} / ((1 + i\omega\tau_e)(1 - i\omega\tau_i))`` times the weight.
    """
    key = (float(tau_e), float(tau_i), float(delay), float(nodes))
    if key not in _FILTERS:
        omega, weight = frequency_grid(nodes)
        synapses = 1.0 / ((1.0 + 1j * omega * tau_e) * (1.0 - 1j * omega * tau_i))
        pair = synapses * np.exp(1j * omega * delay)
        _FILTERS[key] = {
            "omega": omega,
            "weight": weight,
            "exc": weight / (1.0 + (omega * tau_e) ** 2),
            "inh": weight / (1.0 + (omega * tau_i) ** 2),
            "pair_even": pair.real * weight,
            "pair_odd": omega * pair.imag * weight,
        }
    return _FILTERS[key]


def kernels(cell: Cell, law: NodeLaw, nodes: int) -> dict[str, np.ndarray]:
    r"""The W-independent kernels of the generalized moments at every node, ``(S, N)`` each.

    ``A`` gives the variance, ``B`` the zero-frequency power and ``P`` the correction of the
    mean (module docstring). The Poisson shot parts are closed forms; the slow excess of E,
    the renewal excess of I and the delayed pairs are integrated over frequency on
    :func:`frequency_grid` with the membrane filter ``1 / (1 + \omega^2\tau_m^2)`` of each
    node. The synaptic decays ``tau_e``, ``tau_i`` and the quanta of ``cell`` enter here.
    """
    tau_e, tau_i = float(cell.tau_e), float(cell.tau_i)
    with np.errstate(divide="ignore", invalid="ignore"):
        g0 = cell.gL + cell.Q_e * tau_e * law.lambda_e + cell.Q_i * tau_i * law.lambda_i
        tau_m = cell.C / g0
        ge, gi = cell.Q_e * tau_e / g0, cell.Q_i * tau_i / g0
        mu_base = (
            cell.Q_e * tau_e * law.lambda_e * cell.E_e
            + cell.Q_i * tau_i * law.lambda_i * cell.E_i
            + cell.gL * cell.EL
        ) / g0
        k = {
            "G0": g0,
            "mu_base": mu_base,
            "A_ee": ge**2 * law.lambda_e / (2.0 * (tau_e + tau_m)),
            "A_ii": gi**2 * law.lambda_i / (2.0 * (tau_i + tau_m)),
            "B_ee": ge**2 * law.lambda_e,
            "B_ii": gi**2 * law.lambda_i,
        }
        f = synaptic_filters(tau_e, tau_i, law.delay, nodes)
        omega = f["omega"]
        membrane = 1.0 / (1.0 + (tau_m[..., None] * omega) ** 2)  # (S, N, frequencies)

        # slow modulation of the unpaired recurrent E arrivals (a Lorentzian of width 1 / tau_c)
        unpaired_e = law.rec_e - law.c
        slow = (law.a_e > 0) & (law.tau_c > 0)
        tc = np.where(slow, law.tau_c, 1.0)[:, None]
        lorentz = np.where(slow[:, None], 2.0 * tc / (1.0 + (omega * tc) ** 2), 0.0)
        shape_e = lorentz * f["exc"]  # (S, frequencies)
        excess_e = unpaired_e**2 * law.a_e[:, None] ** 2
        k["A_ee"] = k["A_ee"] + ge**2 * excess_e * _contract(membrane, shape_e)
        k["B_ee"] = k["B_ee"] + ge**2 * np.where(
            slow[:, None] & (unpaired_e != 0), excess_e * 2.0 * law.tau_c[:, None], 0.0
        )

        # regular (renewal) unpaired recurrent I arrivals
        regular = law.regular
        remainder = np.where(regular, law.remainder_i, 0.0)
        unit = renewal_unit_excess(omega, law.ren_rate[:, None], law.ren_dead, law.ren_shape)
        unit = np.where(regular.any(axis=1)[:, None], unit, 0.0)
        shape_i = unit * f["inh"]
        k["A_ii"] = k["A_ii"] + gi**2 * remainder * _contract(membrane, shape_i)
        cv2 = (1.0 - law.ren_rate[:, None] * law.ren_dead) ** 2 / law.ren_shape
        k["B_ii"] = k["B_ii"] + gi**2 * np.where(regular, law.remainder_i * (cv2 - 1.0), 0.0)

        # E-I pairs: the I event comes `delay` after the E event of the pair
        even = membrane @ f["pair_even"]
        odd = tau_m * (membrane @ f["pair_odd"])
        gg = ge * gi * law.c
        k["A_ei"], k["B_ei"] = gg * even, gg
        k["P_i"], k["P_e"] = gg * (even - odd), gg * (even + odd)
        k["mean_e"], k["mean_i"] = k["A_ee"] + k["P_e"], k["A_ii"] + k["P_i"]
    return k


def _contract(membrane: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """Frequency integral of each node's membrane filter against its state's spectral shape."""
    return np.matmul(membrane, shape[:, :, None])[..., 0]


def moments_from_kernels(cell: Cell, k: Mapping[str, np.ndarray], w: Any) -> dict[str, Any]:
    """Generalized moments at held adaptation ``w`` (A): ``mu`` is the corrected mean (V).

    ``sigma`` (V), ``tau_v`` (s) and ``tau_n = tau_v gL / C``; ``mu0`` is the uncorrected mean.
    A non-positive variance or zero-frequency power gives NaN, never a repaired value.
    """
    mu0 = k["mu_base"] - np.asarray(w, dtype=float) / k["G0"]
    d_e, d_i = cell.E_e - mu0, cell.E_i - mu0
    ee, ii, ei = d_e**2, d_i**2, 2.0 * d_e * d_i
    var = ee * k["A_ee"] + ii * k["A_ii"] + ei * k["A_ei"]
    s0 = ee * k["B_ee"] + ii * k["B_ii"] + ei * k["B_ei"]
    with np.errstate(divide="ignore", invalid="ignore"):
        positive = var > 0
        sigma = np.sqrt(np.where(positive, var, np.nan))
        tau_v = np.where(positive & (s0 > 0), s0 / (2.0 * var), np.nan)
    shift = -(d_e * k["mean_e"] + d_i * k["mean_i"])
    return {
        "mu0": mu0,
        "mu": mu0 + shift,
        "sigma": sigma,
        "tau_v": tau_v,
        "tau_n": tau_v * cell.gL / cell.C,
    }


def erfc_rate(coefficients: Sequence[float], alpha: float, m: Mapping[str, Any]) -> np.ndarray:
    """Rate (Hz) of the fitted response at generalized moments (quadratic threshold, erfc)."""
    c = coefficients
    v, s, t = normalized(m["mu"], m["sigma"], m["tau_n"])
    threshold = (
        c[0]
        + c[1] * v
        + c[2] * s
        + c[3] * t
        + c[4] * (v * v)
        + c[5] * (s * s)
        + c[6] * (t * t)
        + (c[7] * v) * s
        + (c[8] * v) * t
        + (c[9] * s) * t
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return alpha * erfc((threshold - m["mu"]) / (SQRT2 * m["sigma"])) / (2.0 * m["tau_v"])


# ---------------------------------------------------------------------------------------- #
# Node-specific adaptation
# ---------------------------------------------------------------------------------------- #


def allocate_adaptation(
    rate_of: Callable[[np.ndarray], np.ndarray],
    weights: np.ndarray,
    w_mean: np.ndarray,
    *,
    tol: float = 1e-9,
    max_iter: int = 60,
) -> dict[str, np.ndarray]:
    r"""Solve ``r_i = F_i(\kappa r_i)`` with ``\kappa \sum_i w_i r_i = W`` for ``S`` states.

    ``rate_of(W)`` returns the node rates (Hz) at node adaptations ``W`` (A), an array whose
    last two axes are ``(S, N)``; ``w_mean`` (A) is the population adaptation of each state.
    Each node rate decreases with its own adaptation, so the mean adaptation
    ``\kappa E[r(\kappa)]`` increases with ``\kappa`` and the root is unique. Outer loop: a
    bracketed Newton iteration on ``\kappa``; inner loop: a bracketed Newton iteration per
    node on ``[0, F_i(0)]`` with a one-sided difference of 1 mHz. A state is finished when
    its node residuals and its mean adaptation are within ``tol``; iterates are bracketed,
    values are never clipped.

    Returns ``w`` (node adaptations, ``(S, N)``) and ``converged`` (``(S,)``). A state whose
    rates are not finite at ``W = 0``, or that does not converge, is not converged: its
    response is undefined.
    """
    n_states = w_mean.size
    zero = np.zeros((n_states, weights.size))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r_free = rate_of(zero)
        usable = np.all(np.isfinite(r_free), axis=1)
        m_max = r_free @ weights
        solve = usable & (w_mean > 0.0) & (m_max > 0.0)
        if not solve.any():
            return {"w": zero, "converged": usable}
        step_hz = 1e-3

        def node_rates(kappa: np.ndarray, start: np.ndarray, rows: np.ndarray) -> tuple:
            lo, hi = zero.copy(), r_free.copy()
            r = np.where(rows[:, None], np.minimum(np.maximum(start, lo), hi), start)
            slope = np.full_like(r, -1.0)
            res = np.full(n_states, np.inf)
            on = rows.copy()
            for _ in range(40):
                if not on.any():
                    break
                both = rate_of(kappa[:, None] * np.stack([r, r + step_hz]))
                g, g_plus = both[0] - r, both[1] - (r + step_hz)
                new_slope = np.minimum((g_plus - g) / step_hz, -1e-12)
                new_res = np.max(np.abs(g), axis=1)
                slope = np.where(on[:, None], new_slope, slope)
                res = np.where(on, new_res, res)
                on &= ~(new_res < tol)  # a state within tolerance keeps its node rates
                move = on[:, None]
                lo, hi = np.where(move & (g > 0), r, lo), np.where(move & (g <= 0), r, hi)
                newton = r - g / new_slope
                inside = np.isfinite(newton) & (newton >= lo) & (newton <= hi)
                r = np.where(move, np.where(inside, newton, 0.5 * (lo + hi)), r)
            return r, slope, res

        r_mean = rate_of(np.broadcast_to(w_mean[:, None], zero.shape))
        finite = np.all(np.isfinite(r_mean), axis=1)
        m0 = np.where(finite, r_mean @ weights, 0.5 * m_max)
        kappa = w_mean / np.maximum(m0, 1e-9 * m_max)
        k_lo, k_hi = np.zeros(n_states), np.full(n_states, np.inf)
        r = np.minimum(np.where(finite[:, None], r_mean, 0.5 * r_free), r_free)
        res, gap = np.full(n_states, np.inf), np.full(n_states, np.inf)
        scale = np.maximum(w_mean, 1e-18)
        todo = solve.copy()
        for _ in range(max_iter):
            if not todo.any():
                break
            r, slope, new_res = node_rates(kappa, r, todo)
            res = np.where(todo, new_res, res)
            gap = np.where(todo, kappa * (r @ weights) - w_mean, gap)
            todo &= ~((np.abs(gap) < tol * scale) & (res < tol))
            high = gap > 0
            k_hi, k_lo = np.where(todo & high, kappa, k_hi), np.where(todo & ~high, kappa, k_lo)
            rise = -((r / slope) @ weights)  # d (kappa E[r]) / d kappa > 0
            newton = np.where(rise > 0, kappa - gap / rise, np.nan)
            inside = np.isfinite(newton) & (k_lo < newton) & (newton < k_hi)
            bisect = np.where(np.isfinite(k_hi), 0.5 * (k_lo + k_hi), kappa * 2.0)
            kappa = np.where(todo, np.where(inside, newton, bisect), kappa)
        solved = solve & (res < 1e-6) & (np.abs(gap) < 1e-6 * scale)
        w = np.where(solve[:, None], kappa[:, None] * r, 0.0)
    return {"w": w, "converged": (usable & ~solve) | solved}


# ---------------------------------------------------------------------------------------- #
# The declared operating domain
# ---------------------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DeclaredDomain:
    """The study's declared operating boxes (frozen numbers, an engineering choice).

    ``map_state`` bounds the model state: ``nu_E_hz``, ``nu_I_hz``, ``W_pa``, the external
    rate ``u_E_hz`` and ``q_rec = nu_E / (nu_E + u_E)``. ``cells[cell_type]`` bounds the
    per-afferent inputs ``f_e_hz``, ``f_i_hz``, the held ``w_pa`` (RS) and the *classical*
    moments ``mu_mV``, ``sigma_mV``, ``tau_V_ms`` of that cell at the population-mean input.
    Inside, support flags are recorded and a forecast continues; outside, it stops.
    """

    cells: Mapping[str, Mapping[str, tuple[float, float]]]
    map_state: Mapping[str, tuple[float, float]]

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> DeclaredDomain:
        def box(b: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
            return {k: (float(v[0]), float(v[1])) for k, v in b.items()}

        return cls({ct: box(b) for ct, b in record["cells"].items()}, box(record["map_state"]))

    def violations(self, circuit: Circuit, x: np.ndarray, u: np.ndarray) -> dict[str, Any]:
        """Per coordinate left: a boolean array over the states ``x (S, 3)``, inputs ``u (S, 2)``.

        Keys are ``state:<name>``, ``RS:<name>`` or ``FS:<name>``. A non-finite value is
        outside. Only coordinates left by at least one state are returned.
        """
        x, u = np.atleast_2d(np.asarray(x, float)), np.atleast_2d(np.asarray(u, float))
        out: dict[str, np.ndarray] = {}

        def check(name: str, value: np.ndarray, bounds: tuple[float, float]) -> None:
            with np.errstate(invalid="ignore"):
                left = ~np.isfinite(value) | (value < bounds[0]) | (value > bounds[1])
            if left.any():
                out[name] = left

        total = x[:, 0] + u[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            q_rec = x[:, 0] / total
        state = {"nu_E_hz": x[:, 0], "nu_I_hz": x[:, 1], "W_pa": x[:, 2], "u_E_hz": u[:, 0]}
        for name, value in state.items():
            if name in self.map_state:
                check(f"state:{name}", value, self.map_state[name])
        if "q_rec" in self.map_state:  # defined only where an excitatory input exists
            with np.errstate(invalid="ignore"):
                lo, hi = self.map_state["q_rec"]
                left = (total > 0) & (~np.isfinite(q_rec) | (q_rec < lo) | (q_rec > hi))
            if left.any():
                out["state:q_rec"] = left
        # cell coordinates in the arithmetic of the input mapping, classical moments
        f_e = (circuit.k_e * x[:, 0]) / circuit.k_e + (circuit.k_e * u[:, 0]) / circuit.k_e
        f_i = (circuit.k_i * x[:, 1]) / circuit.k_i + (circuit.k_i * u[:, 1]) / circuit.k_i
        for ct, w_pa in (("RS", (x[:, 2] * PA) / PA), ("FS", np.zeros(len(x)))):
            with np.errstate(divide="ignore", invalid="ignore"):
                mu, sigma, tau_v, _ = ins.production_moments(
                    circuit.cell(ct), circuit.k_e * f_e, circuit.k_i * f_i, w_pa * PA
                )
            values = {
                "f_e_hz": f_e,
                "f_i_hz": f_i,
                "w_pa": w_pa,
                "mu_mV": mu * 1e3,
                "sigma_mV": sigma * 1e3,
                "tau_V_ms": tau_v * 1e3,
            }
            for name, bounds in self.cells[ct].items():
                if name == "w_pa" and bounds == (0.0, 0.0):
                    continue  # FS cells: the held adaptation is identically zero
                check(f"{ct}:{name}", values[name], bounds)
        return out

    def exit(self, circuit: Circuit, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """True for every state outside a declared box, ``(S,)``."""
        left = np.zeros(np.atleast_2d(x).shape[0], dtype=bool)
        for mask in self.violations(circuit, x, u).values():
            left |= mask
        return left


# ---------------------------------------------------------------------------------------- #
# The model
# ---------------------------------------------------------------------------------------- #


@dataclass
class JointResponse:
    """J for one circuit: frozen records read with that circuit's cells and network sizes.

    ``coefficients[cell_type]`` are the ten threshold coefficients (V) of the fitted cell
    response, ``alpha`` its prefactors and ``supports`` its calibration boxes (per-afferent
    inputs in Hz, ``w_pa``, moments in mV and ms). ``maps`` give the paired fraction ``rho``
    and the slow depth ``a_e`` from the model state. ``predictor`` holds ``h``, ``k`` and
    ``dead_time_s`` of the renewal law, ``cv_law`` the dispersion ``CV_s^2 = a_s nu_E^{c_s}``
    of the presynaptic rates with its training range of ``nu_E``.
    """

    circuit: Circuit
    coefficients: dict[str, list[float]]
    alpha: dict[str, float]
    supports: dict[str, dict[str, tuple[float, float]]]
    maps: dict[str, ins.StatisticsMap]
    predictor: dict[str, float]
    cv_law: dict[str, Any]
    domain: DeclaredDomain
    nodes_per_axis: int = 9
    frequency_nodes: int = 128
    label: str = "J (joint response)"

    def __post_init__(self) -> None:
        self._last: dict[str, tuple[bytes, dict[str, Any]]] = {}  # last evaluation per target

    @classmethod
    def from_record(cls, record: Mapping[str, Any], circuit: Circuit) -> JointResponse:
        """Build from the frozen record (:data:`CHECKPOINT`) and a circuit."""
        cand = record["candidate"]
        if cand["law"] != "L2" or set(cand["mean"].values()) != {"mu2"}:
            raise ValueError("this implementation is the renewal law with the corrected mean")
        boxes = ("f_e_hz", "f_i_hz", "w_pa", "mu_mV", "sigma_mV", "tau_V_ms")
        return cls(
            circuit=circuit,
            coefficients={
                ct: [float(c) for c in cand["tf"][ct]["coefficients_V"]] for ct in ("RS", "FS")
            },
            alpha={ct: float(cand["tf"][ct]["alpha"]) for ct in ("RS", "FS")},
            supports={
                ct: {
                    k: (float(v[0]), float(v[1]))
                    for k, v in cand["tf"][ct]["support"].items()
                    if k in boxes
                }
                for ct in ("RS", "FS")
            },
            maps={p: ins.StatisticsMap.from_record(record["maps"][p]) for p in ("E", "I")},
            predictor={k: float(cand["predictor"][k]) for k in ("h", "k", "dead_time_s")},
            cv_law=dict(cand["cv_law"]),
            domain=DeclaredDomain.from_record(record["domain"]),
            nodes_per_axis=int(cand["nodes_per_axis"]),
            frequency_nodes=int(cand["frequency_nodes"]),
            label=str(record.get("label", "J (joint response)")),
        )

    # -- the pieces of one evaluation -----------------------------------------------------

    def dispersion(self, nu_e: np.ndarray) -> dict[str, np.ndarray]:
        """Squared coefficient of variation of the presynaptic rates of each source."""
        out = {}
        for s in ("E", "I"):
            a, c = float(self.cv_law[s]["a"]), float(self.cv_law[s]["c"])
            with np.errstate(divide="ignore", invalid="ignore"):
                out[s] = a * np.power(nu_e, c) if c != 0 else np.full(nu_e.shape, a)
        return out

    def node_grid(self, mean_e, mean_i, sd_e, sd_i) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Recurrent arrival intensities at the tensor nodes, ``(S, N)`` each, and weights."""
        z, w = hermite_nodes(self.nodes_per_axis)
        n = z.size
        rec_e = np.repeat(mean_e[:, None] + sd_e[:, None] * z, n, axis=1)
        rec_i = np.tile(mean_i[:, None] + sd_i[:, None] * z, (1, n))
        return rec_e, rec_i, np.outer(w, w).ravel()

    def node_law(self, population: str, nu_e, nu_i, u_e, u_i) -> tuple[NodeLaw, dict[str, Any]]:
        """The arrival law at the nodes of ``S`` states, and what the map said about them."""
        c = self.circuit
        smap = self.maps[population]
        rec_e, rec_i = c.k_e * nu_e, c.k_i * nu_i
        # the external rate is read back from the total, as the calibration records do
        features = ins.map_features(nu_e, nu_i, (c.k_e * (nu_e + u_e)) / c.k_e - nu_e, 0.0)
        descriptors = smap.evaluate(features)
        cv2 = self.dispersion(nu_e)
        with np.errstate(invalid="ignore"):
            cv_ok = (
                np.isfinite(cv2["E"]) & np.isfinite(cv2["I"]) & (cv2["E"] >= 0) & (cv2["I"] >= 0)
            )
            spread = 1.0 - c.p
            sd_e = np.sqrt(np.maximum(rec_e * nu_e * spread * (1.0 + cv2["E"]), 0.0))
            sd_i = np.sqrt(np.maximum(rec_i * nu_i * spread * (1.0 + cv2["I"]), 0.0))
            lo, hi = self.cv_law["support_nu_E_hz"]
            map_distance = smap.distance_outside(features)
            outside_map = ~((lo <= nu_e) & (nu_e <= hi)) | (map_distance != 0.0)
        node_e, node_i, weights = self.node_grid(rec_e, rec_i, sd_e, sd_i)
        a_e = np.asarray(descriptors.get("a_e", np.zeros_like(nu_e)), dtype=float)
        with np.errstate(invalid="ignore"):
            law = NodeLaw(
                lambda_e=node_e + (c.k_e * u_e)[:, None],
                lambda_i=node_i + (c.k_i * u_i)[:, None],
                rec_e=node_e,
                rec_i=node_i,
                c=descriptors["rho"][:, None] * np.minimum(node_e, node_i),
                delay=smap.delay_ticks * ins.TICK_S,
                a_e=a_e,
                tau_c=np.where(a_e > 0, float(smap.tau_c_s or 0.0), 0.0),
                ren_rate=self.predictor["h"] * nu_i,
                ren_dead=self.predictor["dead_time_s"],
                ren_shape=self.predictor["k"],
            )
        info = {
            "weights": weights,
            "rho": descriptors["rho"],
            "a_e": a_e,
            "cv2": cv2,
            "cv_ok": cv_ok,
            "outside_map": outside_map,
            "map_distance": map_distance,
        }
        return law, info

    def evaluate(
        self, population: str, nu_e: Any, nu_i: Any, u_e: Any, u_i: Any, w_pa: Any = 0.0
    ) -> dict[str, Any]:
        """Population-averaged rate (Hz), flags and node values at ``S`` model states.

        ``nu_e``, ``nu_i`` are the model's own rates, ``u_e``, ``u_i`` the external source rates
        (Hz) and ``w_pa`` the population adaptation (pA; excitatory targets only). No flag
        raises here: ``flags`` holds the three support flags and the two hard flags
        (``undefined``, ``unrealizable_law``) as boolean arrays, and the rate is NaN where a
        hard flag is set. ``nodes`` gives the node intensities, weights, rates, adaptations and
        moments behind the average.
        """
        cell_type = "RS" if population == "E" else "FS"
        cell = self.circuit.cell(cell_type)
        nu_e, nu_i, u_e, u_i, w_pa = (
            np.array(v, dtype=float)
            for v in np.broadcast_arrays(*(np.atleast_1d(v) for v in (nu_e, nu_i, u_e, u_i, w_pa)))
        )
        n_states = nu_e.size
        # a forecast asks for the same states twice in a row (an accepted state is the first
        # stage of the next step): the previous answer is returned, unchanged
        key = b"".join(v.tobytes() for v in (nu_e, nu_i, u_e, u_i, w_pa))
        if self._last.get(population, (b"", None))[0] == key:
            return self._last[population][1]
        flags = {name: np.zeros(n_states, dtype=bool) for name in (*SOFT_FLAGS, *HARD_FLAGS)}
        law, info = self.node_law(population, nu_e, nu_i, u_e, u_i)
        weights = info["weights"]
        # Hard failures, in the order they are met. A state that fails here has no rate and its
        # later checks are not made; a negative-intensity node is recorded, never dropped.
        with np.errstate(invalid="ignore"):
            negative = (law.rec_e < 0).any(axis=1) | (law.rec_i < 0).any(axis=1)
        undefined = ~info["cv_ok"] | negative
        unrealizable = ~undefined & law.unrealizable()
        failed = undefined | unrealizable
        flags["statistics_map_support_exit"] = info["outside_map"] & info["cv_ok"]

        k = kernels(cell, law, self.frequency_nodes)
        coefficients, alpha = self.coefficients[cell_type], self.alpha[cell_type]

        def rate_of(w_nodes: np.ndarray) -> np.ndarray:
            return erfc_rate(coefficients, alpha, moments_from_kernels(cell, k, w_nodes))

        w_mean = w_pa * PA if population == "E" else np.zeros(n_states)
        w_nodes = np.broadcast_to(w_mean[:, None], law.rec_e.shape)
        adapting = ~failed & (w_mean > 0)
        if population == "E" and adapting.any():
            solved = allocate_adaptation(rate_of, weights, np.where(adapting, w_mean, 0.0))
            w_nodes = np.where(adapting[:, None], solved["w"], w_nodes)
            undefined |= adapting & ~solved["converged"]
            failed |= undefined
        moments = moments_from_kernels(cell, k, w_nodes)
        rates = erfc_rate(coefficients, alpha, moments)
        finite = np.all(np.isfinite(rates), axis=1)
        mean_rate = np.where(finite[:, None], rates, 0.0) @ weights
        rate = np.where(~failed & finite, mean_rate, np.nan)
        undefined |= ~failed & ~finite

        # support: quadrature mass outside the calibrated cell inputs, or outside the moments
        box = self.supports[cell_type]
        coordinates = {
            "f_e_hz": law.lambda_e / self.circuit.k_e,
            "f_i_hz": law.lambda_i / self.circuit.k_i,
        }
        if cell_type == "RS":
            coordinates["w_pa"] = w_nodes / PA
        physical = {
            "mu_mV": moments["mu"] * 1e3,
            "sigma_mV": moments["sigma"] * 1e3,
            "tau_V_ms": moments["tau_v"] * 1e3,
        }
        with np.errstate(invalid="ignore"):
            out_c = np.zeros(law.rec_e.shape, dtype=bool)
            for name, value in coordinates.items():
                out_c |= (value < box[name][0]) | (value > box[name][1])
            out_m = np.zeros(law.rec_e.shape, dtype=bool)
            for name, value in physical.items():
                out_m |= ~np.isfinite(value) | (value < box[name][0]) | (value > box[name][1])
        mass_c, mass_m = out_c @ weights, out_m @ weights
        flags["calibration_support_exit"] = ~failed & (mass_c > 0)
        flags["moment_support_exit"] = ~failed & (mass_m > 0)
        flags["undefined"] = undefined
        flags["unrealizable_law"] = unrealizable
        out = {
            "rate": rate,
            "flags": flags,
            "rho": info["rho"],
            "a_e": info["a_e"],
            "cv2": info["cv2"],
            "map_distance": info["map_distance"],
            "unsupported_coordinate_mass": mass_c,
            "unsupported_moment_mass": mass_m,
            "nodes": {
                "lambda_rec_e": law.rec_e,
                "lambda_rec_i": law.rec_i,
                "weights": weights,
                "rates": rates,
                "w_pa": w_nodes / PA,
                **physical,
            },
        }
        self._last[population] = (key, out)
        return out

    def domain_exit(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """States outside the declared operating domain, ``(S,)`` (stops a forecast)."""
        return self.domain.exit(self.circuit, x, u)

    def domain_left(self, x: np.ndarray, u: np.ndarray) -> list[str]:
        """Names of the declared coordinates one state is outside of (for a stop record)."""
        return sorted(self.domain.violations(self.circuit, x, u))


def load_model(circuit: Circuit | None = None, checkpoint: str | Path | None = None):
    """Load the frozen J for a circuit (default: nominal b10 and the bundled record).

    Pass ``circuit.condition(name)`` to read the same frozen records with the cells and the
    adaptation of a transfer condition; no record is selected or changed by the circuit.
    """
    record = data.load_json(checkpoint or data.path(CHECKPOINT))
    return JointResponse.from_record(record, circuit or b10())


# ---------------------------------------------------------------------------------------- #
# Open loop and closed loop
# ---------------------------------------------------------------------------------------- #


def response(model: JointResponse, x: np.ndarray, u: np.ndarray) -> dict[str, Any]:
    """The response at given states (open loop): rates, MF1 right-hand side and validity.

    ``x`` is ``(S, 3)`` in (Hz, Hz, pA) and ``u`` ``(S, 2)`` in Hz. ``rates`` is ``(S, 2)``
    (``F_E``, ``F_I``), ``rhs`` the right-hand side of the mean field. ``valid`` is what the
    forecast policy would accept at that state: an admissible state and input, no hard flag
    and a state inside the declared domain; ``flags`` and ``domain`` say why not, and
    ``flags`` also carries the support flags (allowed, they mark an extrapolation).
    """
    x, u = np.atleast_2d(np.asarray(x, float)), np.atleast_2d(np.asarray(u, float))
    rhs, rates, flags = ins.drift(model, x, u)
    with np.errstate(invalid="ignore"):
        admissible = (
            np.all(np.isfinite(x), axis=1)
            & np.all(np.isfinite(u), axis=1)
            & np.all(x[:, :2] >= 0, axis=1)
            & np.all(u >= 0, axis=1)
        )
        finite = np.all(np.isfinite(rhs), axis=1) & np.all(rates >= 0, axis=1)
    violations = model.domain.violations(model.circuit, x, u)
    outside = model.domain_exit(x, u)
    hard = flags["undefined"] | flags["unrealizable_law"]
    return {
        "rates": rates,
        "rhs": rhs,
        "valid": admissible & finite & ~hard & ~outside,
        "flags": flags,
        "domain": violations,
        "domain_exit": outside,
    }


def forecast(
    model: JointResponse,
    x0: np.ndarray,
    drives: Sequence[Drive],
    *,
    horizon: float = 4.0,
    step: float = ins.STEP_S,
) -> dict[str, Any]:
    """Closed-loop forecasts of several cases under J's declared-domain continuation.

    The integrator, the bin averages and the bookkeeping of support exits are those of
    :func:`sciml_mf1.input_statistics.forecast` (fixed-step RK4 at 0.5 ms, every stage
    checked). A case stops on a hard flag, an inadmissible state or input, a negative rate
    or at the declared outer boundary (stop class ``declared_domain_exit``); a stopped case
    keeps its completed bins and has NaN afterwards. See that function for the returned keys.
    """
    return ins.forecast(model, x0, drives, policy=POLICY, horizon=horizon, step=step)
