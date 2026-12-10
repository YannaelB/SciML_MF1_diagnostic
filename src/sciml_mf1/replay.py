r"""Recorded arrivals: their statistics, and their replay into isolated cells.

Two questions are asked of the events that the spiking network delivers to one of its own
neurons (a *target*).

**Are they independent Poisson trains?** Three statistics of the per-tick counts ``n[k]``
(0.1 ms ticks) of the recurrent arrivals of one target answer it. With the lag covariance
``D_xy[h] = Cov(n_x[k], n_y[k + h])``:

* the *count Fano factor* of windows of ``L`` ticks,
  ``F_L = Var(sum of L counts) / mean = [D(0) + 2 sum_{h=1}^{L-1} (1 - h/L) D(h)] / mean(n)``;
  a Poisson train has ``F_L = 1`` for every ``L``;
* the *E-I cross-covariance* ``D_ei[h]``, zero at every lag for independent trains; its sum
  over ``|h| <= H`` divided by the tick is the rate of excess E-I coincidences within ``H``;
* its *centroid*, the mean lag of that excess (positive: inhibition follows excitation).

(:func:`lag_covariance`, :func:`count_fano`, :func:`count_fano_from_excess`,
:func:`cross_lag_summary`.)

**Does the difference change the response?** *Replay*: an isolated cell receives, tick by
tick, exactly the events one network neuron received, or independent Poisson counts with the
same mean rates, while its adaptation current is held at one common value. The two cells
differ only in the input law. :func:`replay` is that isolated cell, with the same update as
the network: forward Euler at 0.1 ms,

.. math::

   C\,\dot v = g_L (E_L - v) + g_L \Delta_T e^{(v - V_T)/\Delta_T}
               + G_e (E_e - v) + G_i (E_i - v) - w, \qquad
   \dot G_s = -G_s / \tau_s ,

a spike when ``v > V_cut`` (then ``v = V_r`` and 5 ms of refractoriness), and every event
added to its conductance in the tick it arrives. With a neuron's own events and its state at
the first tick, the cell reproduces that neuron's spikes tick for tick ("native replay").
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sciml_mf1.circuit import Cell

TICK_S = 1e-4  # the network's integration step and input tick (s)
NEVER = -(10**9)  # "no earlier spike" in tick units


# ---------------------------------------------------------------------------------------- #
# Count statistics
# ---------------------------------------------------------------------------------------- #


def lag_covariance(x: np.ndarray, y: np.ndarray, max_lag: int) -> np.ndarray:
    """``Cov(x[k], y[k + h])`` for ``h = -max_lag..max_lag``, one row per target.

    ``x`` and ``y`` are ``(targets, ticks)`` count arrays of one stationary window. Each row
    is demeaned by its own window mean and every lag is divided by its number of available
    pairs ``L - |h|``. (Demeaning by the window mean biases an integrated covariance by
    about ``-2 H / T`` for a horizon ``H`` and a window ``T``.)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.shape[1]
    if max_lag >= n:
        raise ValueError("The largest lag must be shorter than the window.")
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    m = 1 << int(np.ceil(np.log2(2 * n)))
    cc = np.fft.irfft(np.conj(np.fft.rfft(xc, m, axis=1)) * np.fft.rfft(yc, m, axis=1), m, axis=1)
    pos = cc[:, : max_lag + 1]
    neg = cc[:, m - max_lag :] if max_lag > 0 else cc[:, :0]
    h = np.arange(-max_lag, max_lag + 1)
    return np.concatenate([neg, pos], axis=1) / (n - np.abs(h))[None, :]


def count_fano(covariance: np.ndarray, mean_count: Any, window_ticks: int) -> np.ndarray:
    """Fano factor of counts over ``window_ticks`` ticks from a two-sided autocovariance.

    ``covariance`` holds ``D(h)`` for ``h = -max..max`` along its last axis and ``mean_count``
    the mean count per tick. Lag ``h`` enters with the triangular weight ``1 - |h| / L``.
    """
    d = np.asarray(covariance, dtype=float)
    max_lag = (d.shape[-1] - 1) // 2
    big_l = int(window_ticks)
    if big_l < 1 or big_l - 1 > max_lag:
        raise ValueError(f"a window of {big_l} ticks needs lags up to {big_l - 1}")
    h = np.arange(-max_lag, max_lag + 1)
    w = np.where(np.abs(h) < big_l, 1.0 - np.abs(h) / big_l, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (d @ w) / np.asarray(mean_count, dtype=float)


def count_fano_from_excess(
    excess: np.ndarray, rate_hz: Any, window_ms: float, tick_s: float = TICK_S
) -> np.ndarray:
    """Count Fano factor from an *excess* autocovariance stored for lags ``h >= 0``.

    ``excess[..., h] = D(h) - shot`` (the Poisson value ``mean`` at lag 0 removed), so that
    ``F_L = 1 + [E(0) + 2 sum_{h=1}^{L-1} (1 - h/L) E(h)] / (rate * tick)``. With panel-mean
    curves and the panel-mean rate this is the panel-level Fano factor (a ratio of means).
    """
    e = np.asarray(excess, dtype=float)
    big_l = round(window_ms * 1e-3 / tick_s)
    if big_l > e.shape[-1]:
        raise ValueError("the stored lags are shorter than the window")
    h = np.arange(e.shape[-1])
    w = np.where(h < big_l, 1.0 - h / big_l, 0.0)
    w[1:] *= 2.0
    return 1.0 + (e @ w) / (np.asarray(rate_hz, dtype=float) * tick_s)


def direct_count_fano(counts: np.ndarray, window_ticks: int) -> np.ndarray:
    """Fano factor of each row from non-overlapping windows (variance / mean of the sums)."""
    c = np.asarray(counts, dtype=float)
    n = (c.shape[1] // window_ticks) * window_ticks
    sums = c[:, :n].reshape(c.shape[0], -1, window_ticks).sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return sums.var(axis=1, ddof=1) / sums.mean(axis=1)


def cross_lag_summary(
    cross: np.ndarray,
    lags_ticks: np.ndarray,
    *,
    horizon_ms: float = 25.0,
    centroid_ms: float = 5.0,
    tick_s: float = TICK_S,
) -> dict[str, np.ndarray]:
    """Summaries of an E-I cross-covariance ``Cov(n_e[k], n_i[k + h])`` (last axis: lags).

    ``pair_rate_hz``: the sum over ``|h| <= horizon`` divided by the tick, the rate of excess
    E-I coincidences within the horizon (0 for independent trains); ``centroid_ms``: the mean
    lag of the covariance within ``|h| <= centroid_ms`` (positive: I after E).
    """
    c = np.asarray(cross, dtype=float)
    h = np.asarray(lags_ticks, dtype=float)
    sel = np.abs(h) <= round(horizon_ms * 1e-3 / tick_s)
    fast = np.abs(h) <= round(centroid_ms * 1e-3 / tick_s)
    with np.errstate(divide="ignore", invalid="ignore"):
        centroid = (c[..., fast] @ h[fast]) / c[..., fast].sum(axis=-1) * tick_s * 1e3
    return {"pair_rate_hz": c[..., sel].sum(axis=-1) / tick_s, "centroid_ms": centroid}


# ---------------------------------------------------------------------------------------- #
# The isolated cell under prescribed events
# ---------------------------------------------------------------------------------------- #


def replay(
    cell: Cell,
    *,
    external: Mapping[str, np.ndarray],
    start: Mapping[str, np.ndarray],
    recurrent: Mapping[str, np.ndarray] | None = None,
    held_w: Any = None,
    n_steps: int | None = None,
    last_spike_tick: np.ndarray | None = None,
    record: Sequence[str] = (),
    return_state: bool = False,
    tick_s: float = TICK_S,
) -> dict[str, Any]:
    """Drive isolated cells with per-tick event counts; return their spikes.

    Parameters
    ----------
    cell
        The cell type (:class:`~sciml_mf1.circuit.Cell`).
    external, recurrent
        ``{"Ge": counts, "Gi": counts}`` with ``(cells, ticks)`` integer arrays. On each tick
        the ``recurrent`` events are added one by one (``G += Q`` per event) and then the
        ``external`` count at once (``G += Q n``), the order and arithmetic of the network.
        Independent Poisson counts are passed as ``external`` alone.
    start
        ``v``, ``Ge``, ``Gi`` of each cell at the first tick (SI), and ``w`` for a native
        (adapting) cell.
    held_w
        Adaptation current held for the whole replay (A; one value or one per cell). ``None``
        replays the native cell (``dw/dt = -w / tau_w`` with ``w += b`` at each spike).
    last_spike_tick
        Tick of each cell's last spike before the replay, relative to its first tick
        (negative), so that a cell still refractory at the start stays so.
    record
        Names among ``v``, ``w``, ``Ge``, ``Gi`` to sample at the start of every step.
    return_state
        Also return the state after the last step (to continue a replay later).

    Returns
    -------
    dict
        ``spike_ticks`` (one array per cell, relative to the first tick), ``state``
        (``{name: (cells, steps)}`` for ``record``) and, with ``return_state``, ``final``.

    Notes
    -----
    One step, in the network's order: (1) every cell's conductances decay and its voltage
    advances by forward Euler unless it is refractory; (2) a non-refractory cell above
    ``V_cut`` spikes; (3) the tick's events are added; (4) spiking cells are reset.
    """
    ext_e = np.asarray(external["Ge"])
    ext_i = np.asarray(external["Gi"])
    n = ext_e.shape[0]
    steps = ext_e.shape[1] if n_steps is None else int(n_steps)
    rec_e = None if recurrent is None else np.asarray(recurrent["Ge"])
    rec_i = None if recurrent is None else np.asarray(recurrent["Gi"])
    v = np.array(np.broadcast_to(np.asarray(start["v"], dtype=float), (n,)))
    g_e = np.array(np.broadcast_to(np.asarray(start["Ge"], dtype=float), (n,)))
    g_i = np.array(np.broadcast_to(np.asarray(start["Gi"], dtype=float), (n,)))
    native = held_w is None
    w = np.array(np.broadcast_to(np.asarray(start["w"] if native else held_w, dtype=float), (n,)))
    last = (
        np.full(n, NEVER, dtype=np.int64)
        if last_spike_tick is None
        else np.asarray(last_spike_tick, dtype=np.int64).copy()
    )
    refractory_ticks = int((cell.refractory + 1e-3 * tick_s) / tick_s)
    dt = tick_s
    c_m, g_l, e_l, delta, v_t = cell.C, cell.gL, cell.EL, cell.Delta, cell.VT
    e_e, e_i, tau_e, tau_i = cell.E_e, cell.E_i, cell.tau_e, cell.tau_i
    spikes_tick: list[np.ndarray] = []
    spikes_unit: list[np.ndarray] = []
    traces = {name: np.empty((n, steps)) for name in record}
    for k in range(steps):
        if record:
            for name, value in (("v", v), ("w", w), ("Ge", g_e), ("Gi", g_i)):
                if name in traces:
                    traces[name][:, k] = value
        active = (k - last) >= refractory_ticks
        # forward Euler, in the arithmetic of the network's generated update
        new_e = ((dt * (-g_e)) / tau_e) + g_e
        new_i = ((dt * (-g_i)) / tau_i) + g_i
        new_v = v + (
            (
                dt
                * (
                    (
                        (
                            (((delta * g_l) * np.exp(((-v_t) + v) / delta)) + (g_e * (e_e - v)))
                            + (g_i * (e_i - v))
                        )
                        + (g_l * (e_l - v))
                    )
                    - w
                )
            )
            / c_m
        )
        if native:
            w = ((dt * ((cell.a * ((-e_l) + v)) - w)) / cell.tau_w) + w
        g_e, g_i = new_e, new_i
        v = np.where(active, new_v, v)
        spiking = (v > cell.Vcut) & active
        if rec_e is not None:
            for counts, g, q in ((rec_e[:, k], g_e, cell.Q_e), (rec_i[:, k], g_i, cell.Q_i)):
                for r in range(int(counts.max(initial=0))):
                    g[counts > r] += q  # one addition per recurrent event
        g_e += cell.Q_e * ext_e[:, k]
        g_i += cell.Q_i * ext_i[:, k]
        if spiking.any():
            units = np.flatnonzero(spiking)
            last[units] = k
            v[units] = cell.Vr
            if native:
                w[units] += cell.b
            spikes_unit.append(units)
            spikes_tick.append(np.full(units.size, k, dtype=np.int64))
    ticks = np.concatenate(spikes_tick) if spikes_tick else np.zeros(0, dtype=np.int64)
    units = np.concatenate(spikes_unit) if spikes_unit else np.zeros(0, dtype=np.int64)
    out: dict[str, Any] = {
        "spike_ticks": [np.sort(ticks[units == j]) for j in range(n)],
        "state": traces,
    }
    if return_state:
        out["final"] = {
            "v": v,
            "w": w,
            "Ge": g_e,
            "Gi": g_i,
            "last_spike_tick": np.where(last > NEVER, last - steps, NEVER),
        }
    return out


def window_rates(
    spike_ticks: Sequence[np.ndarray], lo: int, hi: int, tick_s: float = TICK_S
) -> np.ndarray:
    """Firing rate (Hz) of each cell over the ticks ``[lo, hi)``."""
    counts = [np.count_nonzero((np.asarray(t) >= lo) & (np.asarray(t) < hi)) for t in spike_ticks]
    return np.array(counts) / ((hi - lo) * tick_s)


def poisson_counts(
    rate_e_hz: np.ndarray,
    rate_i_hz: np.ndarray,
    n_ticks: int,
    rng: np.random.Generator,
    tick_s: float = TICK_S,
) -> dict[str, np.ndarray]:
    """Independent Poisson counts at each cell's own mean E and I arrival rates.

    One row per cell, constant intensity over the ``n_ticks`` ticks; the excitatory array is
    drawn first, then the inhibitory one.
    """
    out = {}
    for name, rate in (("Ge", rate_e_hz), ("Gi", rate_i_hz)):
        intensity = np.repeat(np.asarray(rate, dtype=float)[:, None], n_ticks, axis=1)
        out[name] = rng.poisson(intensity * tick_s).astype(np.int16)
    return out


def events_to_counts(pairs: np.ndarray, n_ticks: int) -> np.ndarray:
    """Dense per-tick counts ``(n_ticks,)`` from ``(tick, count)`` rows."""
    out = np.zeros(n_ticks, dtype=np.int16)
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    out[pairs[:, 0]] = pairs[:, 1]
    return out


def paired_difference(a: np.ndarray, b: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Mean of ``a - b`` over paired units with its two-sided Student t interval."""
    from scipy import stats

    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = d.size
    mean = float(d.mean())
    if n < 2:
        return {"mean": mean, "low": float("nan"), "high": float("nan"), "n": int(n)}
    se = float(d.std(ddof=1) / np.sqrt(n))
    q = float(stats.t.ppf(0.5 + level / 2.0, n - 1))
    return {"mean": mean, "low": mean - q * se, "high": mean + q * se, "se": se, "n": int(n)}
