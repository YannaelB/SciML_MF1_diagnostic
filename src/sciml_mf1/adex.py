r"""An isolated AdEx cell driven by independent Poisson inputs: the transfer-function experiment.

The adaptive exponential integrate-and-fire neuron (Brette and Gerstner, 2005) with
conductance-based synapses:

.. math::

   C \frac{dV}{dt} = g_L (E_L - V) + g_L \Delta_T\, e^{(V - V_T)/\Delta_T}
                     + g_e (E_e - V) + g_i (E_i - V) - w ,\qquad
   \tau_w \frac{dw}{dt} = a (V - E_L) - w ,

   \tau_e \frac{dg_e}{dt} = -g_e ,\qquad \tau_i \frac{dg_i}{dt} = -g_i .

A spike is emitted when ``V`` exceeds ``V_cut = V_T + 5 Delta_T``; then ``V`` is reset to
``V_r``, ``w`` jumps by ``b`` and ``V`` is held for the refractory period. Each excitatory
(inhibitory) input event adds ``Q_e`` (``Q_i``) to the conductance.

**The transfer-function experiment.** To measure the response ``F(f_e, f_i, W)`` of a cell
type, many unconnected cells receive independent Poisson input: per 0.1 ms tick,
``Poisson(K_e f_e dt)`` excitatory and ``Poisson(K_i f_i dt)`` inhibitory events, as from
``K`` independent afferents each firing at ``f`` Hz. The adaptation is **held** at a chosen
``W``: ``w`` is a constant current (no ``dw/dt``, no jump at a spike), so the rate is
measured at fixed adaptation. Spikes are counted over 10 s after 2 s are discarded.

**Numerics.** Forward Euler at 0.1 ms with events applied after the voltage update and the
threshold test, and resets last: the scheme and ordering of the reference simulations (Brian 2
with its ``heun`` method, which reduces to forward Euler for these noise-free equations).
:func:`simulate_cells` is a plain NumPy implementation of that scheme, vectorized over cells,
so the teaching notebook runs without a simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sciml_mf1.circuit import PA, Cell


@dataclass
class CellRun:
    """Result of :func:`simulate_cells`.

    ``rate_hz``, ``sd_hz`` and ``se_hz`` are per condition (mean, standard deviation and
    standard error of the cells' rates); ``cell_rates_hz`` is ``(n_conditions, n_cells)``;
    ``events_per_s`` the delivered excitatory and inhibitory event rates per cell, averaged
    per condition, to compare with ``K f``. ``trace`` holds the membrane of one cell.
    """

    rate_hz: np.ndarray
    sd_hz: np.ndarray
    se_hz: np.ndarray
    cell_rates_hz: np.ndarray
    events_per_s: np.ndarray
    trace: dict[str, np.ndarray] | None = None


def simulate_cells(
    cell: Cell,
    f_e: Any,
    f_i: Any,
    w_pA: Any = 0.0,
    *,
    k_e: int = 400,
    k_i: int = 100,
    n_cells: int = 64,
    measure: float = 10.0,
    discard: float = 2.0,
    dt: float = 1e-4,
    seed: int | np.random.Generator = 0,
    trace_s: float = 0.0,
    counts: tuple[np.ndarray, np.ndarray] | None = None,
) -> CellRun:
    """Measure the firing rate of isolated cells at held adaptation.

    Parameters
    ----------
    cell
        The cell type (:class:`~sciml_mf1.circuit.Cell`).
    f_e, f_i
        Per-afferent input rates (Hz), one value per condition (broadcast together).
    w_pA
        Held adaptation current (pA), one value per condition (0 for FS cells).
    k_e, k_i
        Number of excitatory and inhibitory afferents of a cell.
    n_cells
        Independent cells per condition. Simulates n_cells copies of the same neuron
        with identical parameters and initial conditions. Each copy receives its own
        independent Poisson input at the same prescribed rates. Their firing rates
        are averaged, and their spread gives the reported SD and standard error.
    measure, discard
        Counting window and discarded initial time (s).
    seed
        Seed (or generator) of the Poisson input.
    trace_s
        If positive, record ``V``, ``g_e`` and ``g_i`` of the first cell of the first
        condition during the first ``trace_s`` seconds of the counting window.
    counts
        Optional pre-drawn event counts ``(n_e, n_i)``, each ``(n_steps, n_total_cells)``,
        used instead of drawing them (for comparisons with another simulator).
    """
    f_e, f_i, w = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(v, float)) for v in (f_e, f_i, w_pA))
    )
    n_cond = f_e.size
    n = n_cond * n_cells
    owner = np.repeat(np.arange(n_cond), n_cells)
    lam_e = (k_e * f_e * dt)[owner]
    lam_i = (k_i * f_i * dt)[owner]
    w_held = (w * PA)[owner]
    n_steps = round((discard + measure) / dt)
    first = round(discard / dt)
    refractory_steps = round(cell.refractory / dt)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    v = np.full(n, cell.v_init)
    g_e = np.zeros(n)
    g_i = np.zeros(n)
    last_spike = np.full(n, -(10**9))
    spikes = np.zeros(n, dtype=np.int64)
    events = np.zeros((2, n), dtype=np.int64)
    n_trace = round(trace_s / dt)
    trace = None
    if n_trace:
        trace = {
            "t": np.arange(n_trace) * dt,
            "v": np.empty(n_trace),
            "g_e": np.empty(n_trace),
            "g_i": np.empty(n_trace),
            "spike_times": [],
        }

    chunk = 2000
    # The simulation is split into chunks to reduce memory usage when counts are pre-drawn.
    # Drawing all at once is slightly faster, but the allocated memory can be very large for
    # long simulations with many cells.
    for start in range(0, n_steps, chunk):
        stop = min(start + chunk, n_steps)
        if counts is None:
            ne = rng.poisson(lam_e, size=(stop - start, n))  # Poisson draw with
            ni = rng.poisson(lam_i, size=(stop - start, n))  # expected count per tick
        else:
            ne, ni = counts[0][start:stop], counts[1][start:stop]
        for j in range(stop - start):
            k = start + j
            if trace is not None and first <= k < first + n_trace:
                trace["v"][k - first], trace["g_e"][k - first] = v[0], g_e[0]
                trace["g_i"][k - first] = g_i[0]
            # 1. integrate one step (the voltage is frozen while refractory)
            free = (k - last_spike) >= refractory_steps
            dv = (
                cell.gL * (cell.EL - v)
                + cell.gL * cell.Delta * np.exp((v - cell.VT) / cell.Delta)
                + g_e * (cell.E_e - v)
                + g_i * (cell.E_i - v)
                - w_held
            ) / cell.C
            v = v + dt * dv * free
            g_e = g_e - dt * g_e / cell.tau_e
            g_i = g_i - dt * g_i / cell.tau_i
            # 2. threshold, 3. input events, 4. reset
            fired = (v > cell.Vcut) & free
            g_e = g_e + cell.Q_e * ne[j]
            g_i = g_i + cell.Q_i * ni[j]
            if fired.any():
                v[fired] = cell.Vr
                last_spike[fired] = k
                if k >= first:
                    spikes[fired] += 1
                    if trace is not None and fired[0] and k < first + n_trace:
                        trace["spike_times"].append((k - first) * dt)
            if k >= first:
                events[0] += ne[j]
                events[1] += ni[j]
    rates = (spikes / measure).reshape(n_cond, n_cells)
    if trace is not None:
        trace["spike_times"] = np.asarray(trace["spike_times"])
    sd = rates.std(axis=1, ddof=1) if n_cells > 1 else np.full(n_cond, np.nan)
    return CellRun(
        rate_hz=rates.mean(axis=1),
        sd_hz=sd,
        se_hz=sd / np.sqrt(n_cells),
        cell_rates_hz=rates,
        events_per_s=(events / measure).reshape(2, n_cond, n_cells).mean(axis=2),
        trace=trace,
    )


def empirical_moments(trace: dict[str, np.ndarray], refractory: float = 5e-3) -> dict[str, float]:
    """Mean, SD and correlation time of a recorded voltage trace (spikes excluded).

    Samples within the refractory period after each spike are dropped. The correlation
    time is the integral of the normalized autocovariance up to its first zero crossing.
    A rough empirical counterpart of ``(mu_V, sigma_V, tau_V)`` for the teaching notebook;
    the theory describes the subthreshold voltage of a cell that does not spike.
    """
    t, v = trace["t"], trace["v"]
    keep = np.ones(v.size, dtype=bool)
    for ts in trace["spike_times"]:
        keep &= ~((t >= ts - 1e-3) & (t <= ts + refractory + 1e-3))
    x = v[keep] - v[keep].mean()
    dt = float(t[1] - t[0])
    lags = min(2000, x.size // 4)
    y = v - v[keep].mean()
    acov = np.array([np.mean((y[: v.size - k] * y[k:])[keep[: v.size - k] & keep[k:]])
                     for k in range(lags)])  # fmt: skip
    rho = acov / acov[0]
    zero = int(np.argmax(rho <= 0)) if np.any(rho <= 0) else lags
    return {
        "mu_V": float(v[keep].mean()),
        "sigma_V": float(x.std()),
        "tau_V": float(np.sum(rho[:zero]) * dt),
        "fraction_kept": float(keep.mean()),
    }
