r"""The first-order mean field (MF1) and its forecasts.

State ``X1 = (nu_E, nu_I, W)``: population rates in Hz and the mean RS adaptation in pA.

.. math::

   T \dot\nu_E = F_E(\nu_E + u_E,\ \nu_I + u_I,\ W) - \nu_E, \qquad
   T \dot\nu_I = F_I(\nu_E + u_E,\ \nu_I + u_I) - \nu_I, \qquad
   \dot W = -W / \tau_w + b_E\, \nu_E .

``F_E`` and ``F_I`` are the transfer functions of RS and FS cells (any *response* object of
:mod:`sciml_mf1.transfer_functions`), ``u = (u_E, u_I)`` the known external source rates and
``T = 5 ms``. The TF arguments are per-afferent rates: a neuron's recurrent and external
afferents of one kind are treated alike, so their rates add.

A forecast starts from a past-only observation ``x0``, receives the known drive and no later
network state, and returns the *bin averages* of the state on the 5 ms observation grid, the
quantity that is compared with the spiking network.

:func:`rollout` is the **strict** forecast: fixed-step RK4 that stops a trajectory at the
first evaluation the response flags (outside its calibration support, undefined) or at the
first inadmissible state (negative rate, non-finite value). Bins after a stop are NaN and the
number of valid bins is returned; nothing is clipped or repaired.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sciml_mf1.circuit import PA
from sciml_mf1.drives import Channel, Drive

BIN_S = 0.005  # observation bin (s)
T_S = 0.005  # MF1 rate relaxation time T (s)
STRICT_STEP_S = 0.000125  # RK4 step of the strict erfc forecasts (s)


def rollout(
    response: Any,
    x0: np.ndarray,
    drives: Sequence[Drive],
    *,
    b_e: float | np.ndarray,
    tau_w: float | np.ndarray,
    horizon: float = 4.0,
    step: float = STRICT_STEP_S,
    closure_time: float = T_S,
    info: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strict MF1 forecasts of several cases at once.

    Parameters
    ----------
    response
        Object with ``population_rates(f_e, f_i, w_pA) -> (F_E, F_I, flagged)``.
    x0
        Starts ``(n_cases, 3)`` in (Hz, Hz, pA).
    drives
        One :class:`~sciml_mf1.drives.Drive` per case, in forecast time.
    b_e, tau_w
        RS adaptation increment (A) and time constant (s); scalars or one value per case.
    info
        Optional dictionary filled with ``last_accepted_s``: for each case the time of the
        last accepted state before its stop (NaN for a complete forecast).

    Returns
    -------
    bins, valid_bins
        ``(n_cases, n_bins, 3)`` bin averages (NaN after a stop) and the number of valid bins
        of each case. A forecast is complete when ``valid_bins == n_bins``.

    Notes
    -----
    Each RK4 step uses the held drive at its midpoint. The bin average is integrated with the
    state (``Q' = x``), so it is the exact average of the RK4 polynomial over the bin.
    """
    x = np.array(x0, dtype=float)
    r = x.shape[0]
    n_bins = round(horizon / BIN_S)
    per_bin = round(BIN_S / step)
    h = BIN_S / per_bin
    stage_times = np.arange(n_bins * per_bin) * h + 0.5 * h
    # held value at each step midpoint: (n_steps, n_cases, 2)
    u_all = np.ascontiguousarray(
        np.stack([d.evaluate(stage_times) for d in drives]).transpose(1, 0, 2)
    )
    b_pa = np.broadcast_to(np.asarray(b_e, dtype=float) / PA, (r,))
    tau_w = np.broadcast_to(np.asarray(tau_w, dtype=float), (r,))
    alive = np.ones(r, dtype=bool)
    bins = np.full((r, n_bins, 3), np.nan)
    valid = np.zeros(r, dtype=int)
    last_accepted = np.full(r, np.nan)

    def rhs(state: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ok = np.all(np.isfinite(state), axis=1) & (state[:, 0] >= 0) & (state[:, 1] >= 0)
        f_e = state[:, 0] + u[:, 0]
        f_i = state[:, 1] + u[:, 1]
        rate_e, rate_i, flagged = response.population_rates(f_e, f_i, state[:, 2])
        for rate in (rate_e, rate_i):
            ok &= np.isfinite(rate) & (rate >= 0) & (closure_time * rate >= 0)
        ok &= ~flagged
        out = np.empty_like(state)
        out[:, 0] = (rate_e - state[:, 0]) / closure_time
        out[:, 1] = (rate_i - state[:, 1]) / closure_time
        out[:, 2] = -state[:, 2] / tau_w + b_pa * state[:, 0]
        return out, ok

    # RHS gives the instantaneous derivative of the state (slope of X_1).
    # The RK4 evaluates four slopes (k1..k4) at the start, two midpoints and
    # the end of the step, then combines them to advance the state by one step.

    k = 0
    for bin_index in range(n_bins):
        integral = np.zeros((r, 3))
        for _ in range(per_bin):
            u = u_all[k]
            k += 1
            k1, ok1 = rhs(x, u)
            k2, ok2 = rhs(x + h / 2 * k1, u)
            k3, ok3 = rhs(x + h / 2 * k2, u)
            k4, ok4 = rhs(x + h * k3, u)
            before = alive.copy()
            alive &= ok1 & ok2 & ok3 & ok4
            integral = integral + h * x + h * h * (k1 + k2 + k3) / 6.0
            x_new = x + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            x = np.where(alive[:, None], x_new, x)
            alive &= np.all(np.isfinite(x), axis=1) & (x[:, 0] >= 0) & (x[:, 1] >= 0)
            last_accepted[before & ~alive] = (k - 1) * h
        bins[alive, bin_index] = integral[alive] / BIN_S
        valid[alive] = bin_index + 1
        if not alive.any():
            break
    if info is not None:
        info["last_accepted_s"] = last_accepted
    return bins, valid


def drive_from_channels(name: str, channels: Sequence[Mapping[str, Any]]) -> Drive:
    """Build a drive from channel dictionaries written in forecast time.

    Each dictionary names a ``target`` pool (``external_exc`` or ``external_inh``), a
    ``waveform`` and its parameters, as in the input lists stored with the figure cases;
    descriptive keys (``quantity``, ``unit``) are ignored.
    """
    keys = {f.name for f in dataclasses.fields(Channel)}
    return Drive(
        str(name), tuple(Channel(**{k: v for k, v in ch.items() if k in keys}) for ch in channels)
    )


def origin_offset(
    response: Any,
    x0: np.ndarray,
    constant_probe: Drive,
    *,
    b_e: float,
    tau_w: float,
    late_bins: slice = slice(600, 800),
) -> dict[str, np.ndarray]:
    """The past-only operating-point offset of one graph.

    The model runs 4 s from the observed start ``x0`` under the preparation drive (the
    constant probe). ``late`` is its own mean over [3, 4) s; the offset is ``x0 - late``:
    how far the model's resting level sits from the level the network was observed at.
    Adding it to every forecast of that graph shifts the level and keeps the evoked shape.
    It uses the observed start, the known drive and the model, and no future network data.
    """
    bins, valid = rollout(response, np.atleast_2d(x0), [constant_probe], b_e=b_e, tau_w=tau_w)
    late = bins[0, late_bins].mean(axis=0)
    return {
        "late_at_rest": late,
        "offset": np.asarray(x0, float) - late,
        "complete": bool(valid[0] == bins.shape[1]),
    }
