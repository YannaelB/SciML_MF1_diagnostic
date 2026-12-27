r"""What is observed from the spiking network, and how a forecast is scored against it.

**Observation.** Spikes are counted in non-overlapping 5 ms bins. The population rate of a
bin is ``counts / (N * bin)`` (Hz) and ``W`` is the bin average of the mean adaptation
current of the excitatory cells (pA). The reference of a future is the mean over the
independent trials of one graph and input.

**Past-only start.** Every forecast starts from the E and I rates averaged over the last
second of the 6 s preparation and the trial-mean ``W`` at the 6 s edge.

**Loss.** For each bin in [0.2, 4) s the forecast error of each channel is divided by a fixed
scale, squared, summed over E, I and W and averaged over bins. The scales (4.69 Hz, 16.16 Hz,
23.47 pA) are the mean level of each channel over the last second of the preparation,
averaged over the *training* graphs of the first b10 fitting study. They express an error as
a fraction of the resting operating point and make the three channels commensurable. They
were computed once from training data and then frozen: the same three constants score every
graph, history and condition.

**Sampling contribution.** A reference mean of ``n`` trials is itself noisy. Its variance in
the loss metric, ``sum_c mean_bins var_c / (n s_c^2)``, estimates how much loss a forecast
equal to the true network mean would still be charged on this finite sample.

**Inference.** The independent unit is the graph (one connectivity). Per graph, the loss
difference of two models is averaged over that graph's histories; the paired differences
carry a two-sided 90 % Student t interval over graphs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

BIN_S = 0.005
N_BINS = 800  # 4 s future
WINDOW_START_BIN = 40  # the score starts at 0.2 s
LATE_BINS = slice(600, 800)  # [3, 4) s
ORIGIN_BIN = 1200  # the 6 s edge on the 5 ms grid
#: frozen channel scales of the study (Hz, Hz, pA)
SCALES = (4.690372395833335, 16.15673958333333, 23.466453936987634)
CHANNELS = ("nu_E", "nu_I", "W")
UNITS = ("Hz", "Hz", "pA")


def rates_from_counts(counts: np.ndarray, n_neurons: int, bin_s: float = BIN_S) -> np.ndarray:
    """Population rate (Hz) of spike counts per bin."""
    return np.asarray(counts, dtype=float) / (n_neurons * bin_s)


def past_only_start(
    counts_e: np.ndarray,
    counts_i: np.ndarray,
    w_edges_pa: np.ndarray,
    *,
    sizes: tuple[int, int] = (8000, 2000),
    origin_bin: int = ORIGIN_BIN,
    window_bins: int = 200,  # the 1 s before the origin.
) -> np.ndarray:
    """Start ``(nu_E, nu_I, W)`` from trials ``(n_trials, n_bins)`` of one graph.

    Rates are averaged over the ``window_bins`` bins before the origin ([5,6)s, 1 s)
    and over trials; ``W`` is the trial mean of the adaptation at the origin edge.
    """
    lo = origin_bin - window_bins
    e = np.asarray(counts_e, float)[:, lo:origin_bin].mean(axis=1) / (sizes[0] * BIN_S)
    i = np.asarray(counts_i, float)[:, lo:origin_bin].mean(axis=1) / (sizes[1] * BIN_S)
    w = np.asarray(w_edges_pa, float)[:, origin_bin]
    return np.array([e.mean(), i.mean(), w.mean()])  # average over trials


def common_loss(pred: np.ndarray, target: np.ndarray, scale: Sequence[float] = SCALES):
    """Scaled loss of each future over [0.2, 4) s; arrays ``(n_futures, 800, 3)``."""
    s = np.asarray(scale, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        err = (((np.asarray(pred) - np.asarray(target)) / s) ** 2).sum(axis=2)
    return err[:, WINDOW_START_BIN:].mean(axis=1)


def channel_rmse(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """RMSE of each channel over [0.2, 4) s in physical units, ``(n_futures, 3)``."""
    with np.errstate(over="ignore", invalid="ignore"):
        err = (np.asarray(pred) - np.asarray(target)) ** 2
    return np.sqrt(err[:, WINDOW_START_BIN:].mean(axis=1))


def sampling_term(trials: np.ndarray, scale: Sequence[float] = SCALES) -> np.ndarray:
    """Sampling contribution of the trial-mean reference; ``trials`` is ``(n, k, 800, 3)``."""
    s = np.asarray(scale, dtype=float)
    k = trials.shape[1]
    v = trials.var(axis=1, ddof=1)[:, WINDOW_START_BIN:] / (k * s**2)
    return v.sum(axis=2).mean(axis=1)


def late_error(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Forecast minus reference, averaged over [3, 4) s, per future and channel."""
    return (np.asarray(pred)[:, LATE_BINS] - np.asarray(target)[:, LATE_BINS]).mean(axis=1)


def graph_means(values: Sequence[float], graphs: Sequence[int]) -> dict[int, float]:
    """Mean of per-future values within each graph."""
    v, g = np.asarray(values, dtype=float), np.asarray(graphs)
    return {int(k): float(v[g == k].mean()) for k in sorted(set(g.tolist()))}


def t_interval(diffs: Sequence[float], level: float = 0.90) -> dict[str, Any]:
    """Mean and two-sided Student t interval of per-graph values."""
    from scipy import stats

    d = np.asarray(diffs, dtype=float)
    n = d.size
    m = float(d.mean())
    if n < 2:
        return {"mean": m, "low": None, "high": None, "n_graphs": int(n)}
    se = float(d.std(ddof=1) / np.sqrt(n))
    q = float(stats.t.ppf(0.5 + level / 2.0, n - 1))
    return {"mean": m, "low": m - q * se, "high": m + q * se, "se": se, "n_graphs": int(n)}


def paired_contrast(
    a: Sequence[float],
    b: Sequence[float],
    graphs: Sequence[int],
    valid_a: Sequence[bool] | None = None,
    valid_b: Sequence[bool] | None = None,
    level: float = 0.90,
) -> dict[str, Any]:
    """Graph-level contrast ``a - b`` of per-future losses.

    The verdict is *withheld* when any forecast of either arm is missing or invalid; the
    interval then covers only the graphs whose futures are all complete and is descriptive.
    """
    a, b, g = np.asarray(a, float), np.asarray(b, float), np.asarray(graphs)
    va = np.ones(a.size, bool) if valid_a is None else np.asarray(valid_a, bool)
    vb = np.ones(b.size, bool) if valid_b is None else np.asarray(valid_b, bool)
    ok = va & vb & np.isfinite(a) & np.isfinite(b)
    keep = [k for k in sorted(set(g.tolist())) if ok[g == k].all()]
    diffs = [float(a[g == k].mean() - b[g == k].mean()) for k in keep]
    return {
        "withheld": not bool(ok.all()),
        "missing_or_invalid": int((~ok).sum()),
        "graphs": [int(k) for k in keep],
        "per_graph": diffs,
        **t_interval(diffs, level),
    }


def margin_reading(low: float, high: float, margin: float) -> str:
    """Read an interval ``[low, high]`` of ``a - b`` against a practical margin.

    * direction resolved when the interval excludes 0;
    * a gain (loss) past the margin when the interval lies wholly below ``-margin``
      (above ``+margin``);
    * practical equivalence when it lies inside ``(-margin, margin)``;
    * otherwise unresolved at this margin.
    """
    m = float(margin)
    if high < -m:
        return "gain past the margin"
    if low > m:
        return "loss past the margin"
    if low > -m and high < m:
        if high < 0 or low > 0:
            return "direction resolved; equivalent within the margin"
        return "equivalent within the margin"
    if high < 0 or low > 0:
        return "direction resolved; size unresolved at the margin"
    return "unresolved"


# ---------------------------------------------------------------------------------------- #
# The planned comparison of the sealed evaluation (models fitted to network trajectories)
# ---------------------------------------------------------------------------------------- #
#
# The rules below were fixed, with the cohort, the models and the margins, before the 24
# evaluation graphs were simulated. They are stated here once so that the notebook can apply
# them to bundled per-case losses or to the full trial arrays alike.

#: practical margin and its sensitivity value, in units of the scaled loss
MARGINS = (0.0005, 0.00025)
ONSET_S = 0.1  # onset window: the first 100 ms after a level change
PLATEAU_S = 0.3  # plateau window: the last 300 ms before the next change
BASELINE_S = 0.2  # a model's own baseline: the 200 ms before the change
MIN_STEP_HZ = 0.1  # a level change smaller than this is not an event


def readings(low: float, high: float, margin: float) -> dict[str, Any]:
    """Read the interval ``[low, high]`` of "candidate minus comparator" at one margin.

    Three separate statements, each from the exact endpoints:

    * ``direction``: resolved when the interval excludes 0;
    * ``past_margin``: a gain (loss) past the margin when the interval lies wholly below
      ``-margin`` (above ``+margin``);
    * ``equivalence``: established when the interval lies inside ``(-margin, margin)``,
      excluded when wholly outside, otherwise unresolved.
    """
    m = float(margin)
    if high < 0:
        direction = "candidate lower (resolved)"
    elif low > 0:
        direction = "candidate higher (resolved)"
    else:
        direction = "unresolved"
    if high < -m:
        past = "gain past the margin established"
    elif low > m:
        past = "loss past the margin established"
    else:
        past = "not established"
    if low > -m and high < m:
        equivalence = "established"
    elif high < -m or low > m:
        equivalence = "excluded"
    else:
        equivalence = "unresolved"
    return {"margin": m, "direction": direction, "past_margin": past, "equivalence": equivalence}


def mean_over_graphs(values: Sequence[float], graphs: Sequence[int]) -> float:
    """Mean over graphs of each graph's mean over its futures (graphs weighted equally)."""
    return float(np.mean(list(graph_means(values, graphs).values())))


def family_loss(
    losses: dict[str, np.ndarray], valid: dict[str, np.ndarray], keys: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Per-future loss and validity of a model family with several fitted members.

    The loss of a family (the three MF1-MLP-TF seeds) is the **mean of its members' losses**,
    not the loss of their mean forecast, and a future is valid only when every member is.
    """
    loss = np.mean([np.asarray(losses[k], dtype=float) for k in keys], axis=0)
    ok = np.all([np.asarray(valid[k], dtype=bool) for k in keys], axis=0)
    return loss, ok


def planned_contrast(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    valid_a: np.ndarray,
    valid_b: np.ndarray,
    cases: Sequence[tuple[int, str]],
    labels: tuple[str, str] = ("a", "b"),
    level: float = 0.90,
) -> dict[str, Any]:
    """Planned graph-paired contrast ``a - b`` with the completeness rule.

    A verdict needs a valid forecast of both arms on **every** future of the cohort. If one
    is missing the contrast is *withheld*: the failing futures are named and no interval is
    given as a verdict. ``descriptive`` then holds the same statistics on the graphs whose
    futures are all valid, labelled as not being the planned comparison.
    """
    loss_a, loss_b = np.asarray(loss_a, float), np.asarray(loss_b, float)
    valid_a, valid_b = np.asarray(valid_a, bool), np.asarray(valid_b, bool)
    graphs = np.array([c[0] for c in cases])
    ok = valid_a & valid_b & np.isfinite(loss_a) & np.isfinite(loss_b)
    keep = [k for k in sorted(set(graphs.tolist())) if ok[graphs == k].all()]
    diffs = [float(loss_a[graphs == k].mean() - loss_b[graphs == k].mean()) for k in keep]
    stats = {"graphs": [int(k) for k in keep], "per_graph": diffs, **t_interval(diffs, level)}
    if stats.get("low") is not None:
        stats["readings"] = {f"{m:g}": readings(stats["low"], stats["high"], m) for m in MARGINS}
    if ok.all():
        return {"verdict_withheld": False, **stats}
    failing = [
        {
            "graph": int(cases[i][0]),
            "history": cases[i][1],
            "invalid": [
                lab for lab, v in zip(labels, (valid_a[i], valid_b[i]), strict=True) if not v
            ]
            or ["non-finite loss"],
        }
        for i in np.flatnonzero(~ok)
    ]
    stats.pop("readings", None)
    return {
        "verdict_withheld": True,
        "failing_cases": failing,
        "n_failing": len(failing),
        "descriptive": {
            "note": "not the planned comparison: only the graphs whose futures are all valid",
            "n_futures": int(sum((graphs == k).sum() for k in keep)),
            **stats,
        },
    }


def trial_losses(pred: np.ndarray, trials: np.ndarray, scale: Sequence[float] = SCALES):
    """Loss of a fixed forecast against each single trial, ``(n_futures, n_trials)``.

    ``pred`` is ``(n, 800, 3)`` and ``trials`` ``(n, k, 800, 3)``.
    """
    return np.stack([common_loss(pred, trials[:, k], scale) for k in range(trials.shape[1])], 1)


def within_graph_se(
    trial_loss_a: np.ndarray, trial_loss_b: np.ndarray, graphs: Sequence[int]
) -> dict[str, Any]:
    """Trial-level standard error of each graph's contrast, the forecasts held fixed.

    Inputs are per-trial losses ``(n_futures, n_trials)`` of the two arms (family means over
    members). Per graph the per-trial differences are averaged over its futures; their
    standard deviation over trials divided by ``sqrt(n_trials)`` is that graph's SE. This
    describes the precision of the *reference*, conditional on the forecasts: it is reported
    beside the graph-level interval, which remains the inference.
    """
    g = np.asarray(graphs)
    diff = np.asarray(trial_loss_a, float) - np.asarray(trial_loss_b, float)
    n = diff.shape[1]
    per_graph = {
        int(k): float(diff[g == k].mean(axis=0).std(ddof=1) / np.sqrt(n))
        for k in sorted(set(g.tolist()))
    }
    return {"per_graph": per_graph, "mean": float(np.mean(list(per_graph.values())))}


def level_changes(history: dict[str, Any]) -> list[dict[str, Any]]:
    """Level changes of a history in forecast time: ``{"pop", "t_mid", "next"}`` (s).

    The declared events of a composed history (``params.events``) when present, otherwise the
    changes between level segments larger than :data:`MIN_STEP_HZ`. ``next`` is the time of
    the following change of the same population (or 4 s).
    """
    declared = (history.get("params") or {}).get("events")
    out: list[dict[str, Any]] = []
    if declared:
        for e in declared:
            t = float(e.get("t_mid_s", e.get("t_mid", 0.0)))
            if t > 0.0:
                out.append({"pop": e["pop"], "t_mid": t, "kind": e.get("kind", "abrupt")})
    else:
        for pop, segs in (history.get("levels") or {}).items():
            for (t0, lv), (_t1, prev) in zip(segs[1:], segs[:-1], strict=True):
                if abs(float(lv) - float(prev)) > MIN_STEP_HZ and float(t0) > 0.0:
                    out.append({"pop": pop, "t_mid": float(t0), "kind": "abrupt"})
    out.sort(key=lambda e: e["t_mid"])
    for e in out:
        later = [f["t_mid"] for f in out if f["pop"] == e["pop"] and f["t_mid"] > e["t_mid"]]
        e["next"] = min(later) if later else 4.0
    return out


def _window(t0: float, t1: float) -> slice:
    return slice(max(0, round(t0 / BIN_S)), min(N_BINS, round(t1 / BIN_S)))


def evoked_change_errors(
    pred: np.ndarray, trials: np.ndarray, events: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Error of the evoked change after each level change, each side from its own baseline.

    For every event the *change* is the mean over a window minus the mean over the 200 ms
    before the event, for the forecast and for the network alike; the error is forecast
    change minus network change (Hz, Hz, pA). Windows: ``onset`` (first 100 ms) and, when
    the level holds at least 0.4 s, ``plateau`` (last 300 ms before the next change). Using
    each side's own baseline removes a constant level offset from this reading.
    """
    rows = []
    for e in events:
        base = _window(e["t_mid"] - BASELINE_S, e["t_mid"])
        windows = {"onset": _window(e["t_mid"], e["t_mid"] + ONSET_S)}
        if e["next"] - e["t_mid"] >= 0.4:
            windows["plateau"] = _window(e["next"] - PLATEAU_S, e["next"])
        for kind, w in windows.items():
            if w.stop <= w.start or base.stop <= base.start:
                continue
            snn_change = (trials[:, w].mean(axis=1) - trials[:, base].mean(axis=1)).mean(axis=0)
            pred_change = pred[w].mean(axis=0) - pred[base].mean(axis=0)
            rows.append(
                {
                    "kind": kind,
                    "pop": e["pop"],
                    "t_mid": float(e["t_mid"]),
                    "snn_change": snn_change,
                    "signed_change_error": pred_change - snn_change,
                }
            )
    return rows


def block_starts(
    counts_e: np.ndarray,
    counts_i: np.ndarray,
    w_edge_pa: np.ndarray,
    trial_index: Sequence[int],
    *,
    sizes: tuple[int, int] = (8000, 2000),
) -> np.ndarray:
    """Past-only starts from a subset of trials, ``(n_graphs, 3)``.

    ``counts_e`` and ``counts_i`` are the spike counts of the last second of the preparation,
    ``(n_graphs, n_trials, 200)``; ``w_edge_pa`` is the adaptation at the 6 s edge,
    ``(n_graphs, n_trials)``. ``trial_index`` (0-based) selects the block. The rule is that
    of :func:`past_only_start`, restricted to the block: per trial the mean count rate of the
    window, then the mean over the block's trials.
    """
    k = np.asarray(trial_index, dtype=int)
    e = np.asarray(counts_e, float)[:, k].mean(axis=2) / (sizes[0] * BIN_S)
    i = np.asarray(counts_i, float)[:, k].mean(axis=2) / (sizes[1] * BIN_S)
    w = np.asarray(w_edge_pa, float)[:, k]
    return np.column_stack([e.mean(axis=1), i.mean(axis=1), w.mean(axis=1)])
