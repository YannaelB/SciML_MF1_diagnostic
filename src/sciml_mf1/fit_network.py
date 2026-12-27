r"""Fitting three models to the same spiking-network trajectories.

All three fits see the same data: for every training future, the past-only start ``x0``, the
known drive and the trial-mean trajectory on 5 ms bins. All three minimize the same quantity,
the scaled squared error of the *autonomous* 4 s forecast over [0.2, 4) s (the loss of
:mod:`sciml_mf1.observation`), so a model is trained on exactly the task it is scored on.

**theta_1 (MF1-erfc).** The 20 coefficients of the quadratic effective threshold (ten per cell
type) are refitted inside the unchanged MF1 equations. The parameters are a correction
``delta`` to the cellular quadratic, bounded to +-2 mV per coefficient, with the rate
prefactors frozen. Every forecast is the strict RK4 rollout of :func:`sciml_mf1.mf1.rollout`
(0.125 ms); a forecast that stops early is charged a fixed failure residual on its missing
bins, so leaving the calibration support is penalized, never hidden. The optimizer is SciPy's
bounded trust-region least squares with forward-difference Jacobians (:func:`fit_theta1`).

**MF1-MLP-TF and X1-MLP.** The fields of :mod:`sciml_mf1.learned` are trained by
Levenberg-Marquardt on the same objective plus a small ridge on the weights. The Jacobian is
exact: forward sensitivities are integrated with the state through the same RK4 recursion
(:class:`RolloutObjective`). Training follows a *prefix curriculum*: the forecast horizon
grows 0.3 -> 0.5 -> 1 -> 2 -> 4 s, then up to two extensions at 4 s (:func:`lm_plan`,
:func:`run_fit`). After every stage the model is rolled out for the full 4 s on the training
and development futures with the physical guard; a stage end is *admissible* only if every
one of those rollouts is valid, and the checkpoint is the admissible 4 s stage end with the
lowest development loss. For the X1-MLP eight independent random starts were trained and one
frozen candidate chosen on separate selection graphs (:func:`choose_bank`).

Nothing here uses an automatic-differentiation framework: the fields are small enough for
explicit derivatives in NumPy.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sciml_mf1 import learned, mf1
from sciml_mf1.drives import Drive, forecast_drive
from sciml_mf1.observation import SCALES, WINDOW_START_BIN

BIN_S = 0.005
MV = 1e-3
#: residual charged for every missing bin of a theta_1 forecast that stopped early
FAILURE_RESIDUAL = 10.0
#: residual charged for every bin of a non-finite learned rollout
NONFINITE_RESIDUAL = 1.0e3


# ---------------------------------------------------------------------------------------- #
# theta_1: the 20-coefficient refit of the erfc threshold
# ---------------------------------------------------------------------------------------- #


class _HeldDrive:
    """A drive whose samples are computed once (many rollouts share the same cases)."""

    def __init__(self, drive: Drive) -> None:
        self.drive, self._key, self._value = drive, None, None

    def evaluate(self, times: np.ndarray) -> np.ndarray:
        key = (times.size, float(times[0]), float(times[-1]))
        if key != self._key:
            self._key, self._value = key, self.drive.evaluate(times)
        return self._value


class Theta1Objective:
    """Residuals of the autonomous MF1 forecasts as a function of the 20 corrections.

    Parameters
    ----------
    base
        The cellular quadratic (:class:`~sciml_mf1.transfer_functions.QuadraticErfc`); its
        coefficients are corrected, its prefactors and support stay fixed.
    x0, targets, definitions, graphs
        Per training future: start ``(n, 3)``, trial-mean target ``(n, 800, 3)``, history
        definition and graph. All futures of a graph start from that graph's mean start.
    scales
        The three channel scales of the loss.

    Notes
    -----
    Each graph has weight ``1 / n_graphs`` and each of its futures an equal share, so the
    summed squared residual equals the graph-averaged loss of the forecasts. A forecast that
    stops (support exit, negative rate) contributes :data:`FAILURE_RESIDUAL` for each
    missing bin and channel.
    """

    def __init__(
        self,
        base: Any,
        x0: np.ndarray,
        targets: np.ndarray,
        definitions: Sequence[Mapping[str, Any]],
        graphs: Sequence[int],
        *,
        scales: Sequence[float] = SCALES,
        bound_v: float = 0.002,
        step: float = mf1.STRICT_STEP_S,
        horizon: float = 4.0,
        fit_window: tuple[float, float] = (0.2, 4.0),
        failure_residual: float = FAILURE_RESIDUAL,
    ) -> None:
        self.base = base
        self.targets = np.asarray(targets, dtype=float)
        self.scales = np.asarray(scales, dtype=float)
        self.bound_v, self.step, self.horizon = float(bound_v), float(step), float(horizon)
        self.failure = float(failure_residual)
        self.lo_bin, self.hi_bin = round(fit_window[0] / BIN_S), round(fit_window[1] / BIN_S)
        g = np.asarray(graphs)
        ids = sorted(set(g.tolist()))
        x0 = np.asarray(x0, dtype=float)
        self.x0 = np.empty_like(x0)
        self.weight = np.empty(len(g))
        for k in ids:  # one regime per graph: its own start, equal weight
            sel = g == k
            self.x0[sel] = x0[sel].mean(axis=0)
            self.weight[sel] = 1.0 / math.sqrt(len(ids)) / math.sqrt(int(sel.sum()))
        self.drives = [_HeldDrive(forecast_drive(d)) for d in definitions]
        self.n_cases = len(self.drives)
        self.cache: dict[bytes, np.ndarray] = {}
        self.evaluations = 0

    def rollouts(self, thetas_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Strict forecasts of ``m`` corrections on every case: bins ``(n, m, bins, 3)``."""
        thetas_v = np.atleast_2d(np.asarray(thetas_v, dtype=float))
        m = thetas_v.shape[0]
        deltas = {"RS": thetas_v[:, :10], "FS": thetas_v[:, 10:20]}
        response = self.base.shifted(
            {ct: np.tile(deltas[ct], (self.n_cases, 1)) for ct in ("RS", "FS")}
        )
        circ = self.base.circuit
        bins, valid = mf1.rollout(
            response,
            np.repeat(self.x0, m, axis=0),
            [d for d in self.drives for _ in range(m)],
            b_e=circ.b_e,
            tau_w=circ.tau_w,
            horizon=self.horizon,
            step=self.step,
        )
        self.evaluations += m
        n_bins = bins.shape[1]
        return bins.reshape(self.n_cases, m, n_bins, 3), valid.reshape(self.n_cases, m)

    def batch(self, thetas_v: np.ndarray) -> np.ndarray:
        """Residual rows ``(m, n_cases * n_window_bins * 3)`` of ``m`` corrections (V)."""
        bins, valid = self.rollouts(thetas_v)
        m = bins.shape[1]
        n = self.hi_bin - self.lo_bin
        parts = []
        for j in range(self.n_cases):
            out = np.full((m, n, 3), self.failure)
            for i in range(m):
                k = min(int(valid[j, i]), self.hi_bin)
                if k > self.lo_bin:
                    out[i, : k - self.lo_bin] = (
                        bins[j, i, self.lo_bin : k] - self.targets[j, self.lo_bin : k]
                    ) / self.scales
            parts.append(out.reshape(m, -1) * (self.weight[j] / math.sqrt(n)))
        rows = np.hstack(parts)
        return np.where(np.isfinite(rows), rows, self.failure)

    def residuals(self, z_mv: np.ndarray) -> np.ndarray:
        """Residuals at ``z`` (mV); cached, because the Jacobian pass already computed them."""
        key = np.asarray(z_mv, dtype=float).tobytes()
        if key not in self.cache:
            self.cache[key] = self.batch((np.asarray(z_mv, dtype=float) * MV)[None, :])[0]
        return self.cache[key]

    def jacobian(self, z_mv: np.ndarray) -> np.ndarray:
        """Forward differences (step ``1e-3 max(1, |z|)`` mV, inward at a bound), one batch."""
        z = np.asarray(z_mv, dtype=float)
        steps = 1e-3 * np.maximum(1.0, np.abs(z))
        steps = np.where(z + steps > self.bound_v / MV, -steps, steps)
        rows = self.batch(np.vstack([z, z + np.diag(steps)]) * MV)
        self.cache[z.tobytes()] = rows[0]
        return ((rows[1:] - rows[0][None, :]) / steps[:, None]).T

    def loss(self, theta_v: np.ndarray) -> float:
        """The training objective: the graph-averaged loss of the forecasts."""
        r = self.batch(np.asarray(theta_v, dtype=float)[None, :])[0]
        return float(r @ r)

    def complete(self, theta_v: np.ndarray) -> int:
        """Number of forecasts that reach the horizon without a stop."""
        _bins, valid = self.rollouts(np.asarray(theta_v, dtype=float)[None, :])
        return int((valid[:, 0] >= round(self.horizon / BIN_S)).sum())


def perturbed_starts(n: int, sd_mv: float, ml_seed: int, stream: str) -> np.ndarray:
    """Gaussian perturbations of the zero correction ``(n, 20)`` in V from an ML seed stream."""
    return ml_stream(ml_seed, stream).normal(0.0, sd_mv * 1e-3, size=(n, 20))


def refine_theta1(
    objective: Theta1Objective, theta0_v: np.ndarray, *, max_iterations: int = 100
) -> tuple[np.ndarray, dict[str, Any]]:
    """Bounded trust-region least squares from one start; returns the correction (V)."""
    from scipy.optimize import least_squares

    lo, hi = -objective.bound_v / MV, objective.bound_v / MV
    z0 = np.clip(np.asarray(theta0_v, dtype=float) / MV, lo + 1e-9, hi - 1e-9)
    clock = time.perf_counter()
    f0 = objective.residuals(z0)
    result = least_squares(
        objective.residuals,
        z0,
        jac=objective.jacobian,
        bounds=(lo, hi),
        method="trf",
        xtol=1e-10,
        ftol=1e-8,
        gtol=1e-8,
        max_nfev=int(max_iterations),
    )
    theta = result.x * MV
    return theta, {
        "cost_initial": float(0.5 * np.sum(f0**2)),
        "cost": float(result.cost),
        "status": int(result.status),
        "message": str(result.message),
        "nfev": int(result.nfev),
        "njev": int(result.njev) if result.njev is not None else None,
        "max_evaluations": int(max_iterations),
        "at_bound": [bool(abs(abs(v) - objective.bound_v) < 1e-9) for v in theta],
        "batched_rollouts": int(objective.evaluations),
        "wall_s": time.perf_counter() - clock,
    }


def fit_theta1(
    objective: Theta1Objective,
    *,
    perturbed: int = 1,
    sd_mv: float = 0.2,
    ml_seed: int = 141301,
    stream: str = "b10arr-erfc-start:main",
    max_iterations: int = 100,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """The retained recipe: the zero correction and perturbed starts, lowest objective kept.

    A perturbed start (0.2 mV Gaussian per coefficient) is drawn from the declared ML stream;
    a draw that completes fewer strict forecasts than the zero correction is replaced (at
    most 20 draws). Each start is refined with at most ``max_iterations`` evaluations; the
    fit with the lowest *training* objective is selected (development data never selects).
    """
    say = log or (lambda _m: None)
    n_zero = objective.complete(np.zeros(20))
    starts: dict[str, np.ndarray] = {"zero": np.zeros(20)}
    draws = []
    if perturbed:
        pool = perturbed_starts(20, sd_mv, ml_seed, stream)
        accepted = 0
        for j in range(pool.shape[0]):
            n_ok = objective.complete(pool[j])
            draws.append({"draw": j, "complete_forecasts": n_ok})
            if n_ok >= n_zero:
                starts[f"perturbed{accepted}"] = pool[j]
                accepted += 1
                if accepted == perturbed:
                    break
    fits = {}
    for name, theta0 in starts.items():
        f0 = objective.loss(theta0)
        theta, report = refine_theta1(objective, theta0, max_iterations=max_iterations)
        fits[name] = {
            "theta0_V": theta0.tolist(),
            "theta_V": theta.tolist(),
            "objective_start": f0,
            "objective_final": objective.loss(theta),
            "complete_forecasts": objective.complete(theta),
            "at_bound": int(np.sum(np.abs(theta) >= objective.bound_v - 1e-12)),
            "report": report,
        }
        say(f"theta_1 start {name}: objective {f0:.6g} -> {fits[name]['objective_final']:.6g}")
    selected = min(fits, key=lambda k: fits[k]["objective_final"])
    return {
        "selected": selected,
        "theta_V": fits[selected]["theta_V"],
        "fits": fits,
        "zero_start_complete_forecasts": n_zero,
        "draws": draws,
        "cases": objective.n_cases,
        "bound_v": objective.bound_v,
        "step_s": objective.step,
        "selection_rule": "lowest training objective among the starts",
    }


# ---------------------------------------------------------------------------------------- #
# Learned fields: the rollout objective with exact sensitivities
# ---------------------------------------------------------------------------------------- #


@dataclass
class Problem:
    """Compiled rollouts: starts, held drive per step, targets, bin weights and scales."""

    x0: np.ndarray  # (S, 3)
    inputs: np.ndarray  # (S, n_steps, 2) held drive of every RK4 step
    targets: np.ndarray  # (S, n_bins, 3)
    weights: np.ndarray  # (S, n_bins); all weights of a problem sum to one
    scale: np.ndarray  # (3,)
    step: float = learned.STEP_S
    steps_per_bin: int = 10

    @property
    def n_segments(self) -> int:
        return self.targets.shape[0]

    @property
    def n_bins(self) -> int:
        return self.targets.shape[1]


def common_weights(n_futures: int, horizon_bins: int) -> np.ndarray:
    """Bin weights of the common objective: equal bins over [0.2 s, horizon), equal futures."""
    inside = np.zeros((n_futures, horizon_bins), dtype=bool)
    inside[:, WINDOW_START_BIN:] = True
    if not inside.any():
        raise ValueError("the horizon ends before the scoring window opens at 0.2 s")
    return inside / inside.sum(axis=1, keepdims=True) / n_futures


def compile_problem(
    x0: np.ndarray,
    drive_steps: np.ndarray,
    bins: np.ndarray,
    horizon_bins: int,
    scale: Sequence[float] = SCALES,
) -> Problem:
    """Rollouts from the past-only starts over the first ``horizon_bins`` bins."""
    return Problem(
        x0=np.asarray(x0, dtype=float),
        inputs=np.asarray(drive_steps, dtype=float)[:, : horizon_bins * 10],
        targets=np.asarray(bins, dtype=float)[:, :horizon_bins],
        weights=common_weights(len(x0), horizon_bins),
        scale=np.asarray(scale, dtype=float),
    )


def _stream(field: Any, theta: np.ndarray, p: Problem, index: np.ndarray, matrix: bool) -> tuple:
    """Integrate segments ``index`` with forward sensitivities; accumulate ``J^T r``, ``J^T J``.

    State and sensitivity ``z = d x / d theta`` advance through the same RK4 step; the
    Jacobian of a bin average is formed when the bin ends, used and dropped, so memory is
    ``O(S x 3 x P)`` whatever the horizon. Returns the per-segment data cost, the gradient,
    the Gauss-Newton matrix and the finite flags.
    """
    x = np.array(p.x0[index], dtype=float)
    inputs, targets = p.inputs[index], p.targets[index]
    sw = np.sqrt(p.weights[index])
    s, n_steps = inputs.shape[0], inputs.shape[1]
    h, spb, n = float(p.step), int(p.steps_per_bin), int(field.n_params)
    width = h * spb
    q = np.zeros((s, 3))
    z = np.zeros((s, 3, n))
    z_sum, s_sum = np.zeros_like(z), np.zeros_like(z)
    d1, d2, d3, d4, tmp = (np.empty_like(z) for _ in range(5))
    cost = np.zeros(s)
    grad = np.zeros(n)
    mat = np.zeros((n, n)) if matrix else None
    finite = np.ones(s, dtype=bool)

    def stage(a: np.ndarray, blocks: list, base: np.ndarray, out: np.ndarray) -> None:
        np.matmul(a, base, out=out)  # (d drift / d x) z ...
        for row, cols, values in blocks:  # ... + d drift / d theta
            out[:, row, cols] += values

    with np.errstate(over="ignore", invalid="ignore"):
        for j in range(n_steps):
            u = inputs[:, j]
            k1, a1, b1 = field.drift_blocks(theta, x, u)
            k2, a2, b2 = field.drift_blocks(theta, x + 0.5 * h * k1, u)
            k3, a3, b3 = field.drift_blocks(theta, x + 0.5 * h * k2, u)
            k4, a4, b4 = field.drift_blocks(theta, x + h * k3, u)
            stage(a1, b1, z, d1)
            np.multiply(d1, 0.5 * h, out=tmp)
            tmp += z
            stage(a2, b2, tmp, d2)
            np.multiply(d2, 0.5 * h, out=tmp)
            tmp += z
            stage(a3, b3, tmp, d3)
            np.multiply(d3, h, out=tmp)
            tmp += z
            stage(a4, b4, tmp, d4)
            z_sum += z
            np.add(d1, d2, out=tmp)
            tmp += d3
            s_sum += tmp
            tmp += d2
            tmp += d3
            tmp += d4
            tmp *= h / 6.0
            z += tmp
            q += h * x + h * h * (k1 + k2 + k3) / 6.0
            x = x + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            if (j + 1) % spb:
                continue
            b = (j + 1) // spb - 1
            bins = q / width
            factor = sw[:, b, None] / p.scale[None, :]
            e = (bins - targets[:, b]) * factor
            finite &= np.isfinite(bins).all(axis=1)
            cost += 0.5 * (e * e).sum(axis=1)
            np.multiply(z_sum, h, out=tmp)
            tmp += (h * h / 6.0) * s_sum
            tmp *= (factor / width)[:, :, None]
            jac = tmp.reshape(3 * s, n)
            grad += jac.T @ e.reshape(-1)
            if mat is not None:
                mat += jac.T @ jac
            q[:] = 0.0
            z_sum[:] = 0.0
            s_sum[:] = 0.0
    return cost, grad, mat, finite


def _plain_rollout(field: Any, theta: np.ndarray, p: Problem, index: np.ndarray) -> tuple:
    """Forward pass only: bins and finite flags (the recursion of :func:`_stream`)."""
    x = np.array(p.x0[index], dtype=float)
    inputs = p.inputs[index]
    s, n_steps = inputs.shape[0], inputs.shape[1]
    h, spb = float(p.step), int(p.steps_per_bin)
    bins = np.empty((s, n_steps // spb, 3))
    q = np.zeros((s, 3))
    with np.errstate(over="ignore", invalid="ignore"):
        for j in range(n_steps):
            u = inputs[:, j]
            k1 = field.drift(theta, x, u)
            k2 = field.drift(theta, x + 0.5 * h * k1, u)
            k3 = field.drift(theta, x + 0.5 * h * k2, u)
            k4 = field.drift(theta, x + h * k3, u)
            q += h * x + h * h * (k1 + k2 + k3) / 6.0
            x = x + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            if (j + 1) % spb == 0:
                bins[:, (j + 1) // spb - 1] = q / (h * spb)
                q[:] = 0.0
    finite = np.all(np.isfinite(bins), axis=(1, 2)) & np.all(np.isfinite(x), axis=1)
    return bins, finite


def _evaluate_chunk(args: tuple) -> tuple:
    """Worker: one mode on one chunk of segments (top level, so it can run in a process)."""
    field, theta, p, index, mode = args
    failure = 0.5 * p.n_bins * 3 * NONFINITE_RESIDUAL**2
    if mode == "cost":
        bins, finite = _plain_rollout(field, theta, p, index)
        err = (bins - p.targets[index]) / p.scale[None, None, :]
        cost = 0.5 * (p.weights[index][:, :, None] * err * err).sum(axis=(1, 2))
        cost[~finite] = failure
        return float(cost.sum()), int((~finite).sum()), None, None
    cost, grad, mat, finite = _stream(field, theta, p, index, True)
    bad = int((~finite).sum())
    if bad:  # repeat without the non-finite segments; each is charged the failure cost
        keep = index[finite]
        if keep.size:
            cost, grad, mat, _ = _stream(field, theta, p, keep, True)
        else:
            n = int(field.n_params)
            cost, grad, mat = np.zeros(0), np.zeros(n), np.zeros((n, n))
    return float(cost.sum()) + bad * failure, bad, grad, mat


class RolloutObjective:
    """``0.5 sum_r r^2`` of weighted, scaled bin residuals plus a L2 ridge on the weights.
    => It evaluates a proposed set of weights. It rolls the model forward from the observed
    starts and compares its  binned forecasts with the SNN trial means. It handles parallel/
    chunked evaluation of the segments.

    ``cost(theta)`` returns the costs; ``normal(theta)`` also the gradient ``J^T r`` and the
    Gauss-Newton matrix ``J^T J`` (ridge included), from exact forward sensitivities. With
    ``workers > 1`` the futures are split over worker processes (the sums are the same up
    to rounding). The ridge term is ``0.5 ridge mean(theta[mask]^2)``.
    """

    # Store the field and problem, the ridge and mask, the nb of workers and chunk size.
    # It optionally creates a process pool for parallel evaluation (as we worked only
    # with CPUs)
    def __init__(
        self,
        field: Any,
        problem: Problem,
        *,
        ridge: float = 0.0,
        mask: np.ndarray | None = None,
        workers: int = 1,
        chunk: int = 48,
    ) -> None:
        self.field, self.problem = field, problem
        self.ridge, self.mask = float(ridge), mask
        self.workers = max(1, min(int(workers), problem.n_segments))
        size = max(1, min(int(chunk), -(-problem.n_segments // self.workers)))
        ids = np.arange(problem.n_segments)
        self.chunks = [ids[a : a + size] for a in range(0, problem.n_segments, size)]
        self.evaluations = {"cost": 0, "normal": 0}
        self._pool = None
        if self.workers > 1:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor

            self._pool = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"))

    def __enter__(self) -> RolloutObjective:
        """ Context manager hooks so the class can be used in a 'with' block
        ant automatically shut down workers."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """ Context manager hooks so the class can be used in a 'with' block
        ant automatically shut down workers."""
        self.close()

    def close(self) -> None:
        """Shut down the process pool if one exists."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def _ridge(self, theta: np.ndarray) -> tuple[float, float]:
        """Computes the mean-squared weight penalty and
        its per-parameter scaling factor."""
        if not self.ridge or self.mask is None:
            return 0.0, 0.0
        factor = self.ridge / int(self.mask.sum())
        return 0.5 * factor * float(theta[self.mask] @ theta[self.mask]), factor

    def _run(self, theta: np.ndarray, mode: str) -> list[tuple]:
        """Increments the evaluation counter, builds chunk jobs, and
        evaluations either serially or across the worker pool."""
        self.evaluations[mode] += 1
        jobs = [(self.field, theta, self.problem, c, mode) for c in self.chunks]
        if self._pool is None:
            return [_evaluate_chunk(j) for j in jobs]
        return list(self._pool.map(_evaluate_chunk, jobs))

    def cost(self, theta: np.ndarray) -> dict[str, float]:
        """ Computes the scaled square trajectory error plus the weighted penalty."""
        theta = np.asarray(theta, dtype=float)
        parts = self._run(theta, "cost")
        data, bad = sum(p[0] for p in parts), sum(p[1] for p in parts)
        c_r, _ = self._ridge(theta)
        return {"cost": data + c_r, "data": data, "ridge": c_r, "nonfinite": bad}

    def normal(self, theta: np.ndarray) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
        """Evaluates data cost, gradient J^T r and Gauss-Newton matrix J^T J (ride included)
        across chunks."""
        theta = np.asarray(theta, dtype=float)
        parts = self._run(theta, "normal")
        data, bad = sum(p[0] for p in parts), sum(p[1] for p in parts)
        g = np.sum([p[2] for p in parts], axis=0)
        a = np.sum([p[3] for p in parts], axis=0)
        c_r, factor = self._ridge(theta)
        if factor:
            g[self.mask] += factor * theta[self.mask]
            rows = np.flatnonzero(self.mask)
            a[rows, rows] += factor
        return {"cost": data + c_r, "data": data, "ridge": c_r, "nonfinite": bad}, g, a


# ---------------------------------------------------------------------------------------- #
# Trust-region Levenberg-Marquardt on the normal equations
# ---------------------------------------------------------------------------------------- #


def _trust_step(lam: np.ndarray, vg: np.ndarray, vectors: np.ndarray, radius: float, alpha0):
    """Minimize the Gauss-Newton model inside a ball (More, 1978; SciPy's trf logic).

    With ``J^T J = V diag(lam) V^T`` and ``vg = V^T J^T r`` the step is
    ``-V (vg / (lam + alpha))``: the Gauss-Newton step when it fits inside the radius,
    otherwise the ``alpha`` whose step length equals the radius.
    """
    eps = np.finfo(float).eps
    full_rank = bool(lam[0] > eps * lam.size * lam[-1])
    if full_rank:
        step = -vectors @ (vg / lam)
        if np.linalg.norm(step) <= radius:
            return step, 0.0

    def phi(alpha: float) -> tuple[float, float]:
        denom = lam + alpha
        length = float(np.linalg.norm(vg / denom))
        return length - radius, -float(np.sum(vg**2 / denom**3)) / length

    upper = float(np.linalg.norm(vg)) / radius
    lower = 0.0
    if full_rank:
        value, slope = phi(0.0)
        lower = -value / slope
    alpha = float(alpha0)
    if alpha <= 0.0 or not (lower <= alpha <= upper):
        alpha = max(0.001 * upper, math.sqrt(lower * upper))
    for _ in range(20):
        if alpha < lower or alpha > upper:
            alpha = max(0.001 * upper, math.sqrt(lower * upper))
        value, slope = phi(alpha)
        if value < 0:
            upper = alpha
        ratio = value / slope
        lower = max(lower, alpha - ratio)
        alpha -= (value + radius) * ratio / radius
        if abs(value) < 0.01 * radius:
            break
    return -vectors @ (vg / (lam + alpha)), alpha


def fit_lm(
    objective: Any,
    theta0: np.ndarray,
    *,
    max_iter: int,
    radius0: float | None = None,
    ftol: float = 1e-8,
    xtol: float = 1e-8,
    callback: Callable[[int, np.ndarray, dict], bool] | None = None,
) -> dict[str, Any]:
    """Trust-region Levenberg-Marquardt (SciPy ``trf`` logic without bounds).
    It uses local approximation of the cost function by the Gauss-Newton model to propose
    a step within a trust radius, then asks the objective.cost().
    It is called by run_fit() at each training horizon. The objective is a callable that
    returns the cost, gradient and Gauss-Newton matrix.

    Each iteration minimizes the Gauss-Newton model inside a ball of radius ``Delta``,
    accepts the step when the cost decreases, shrinks the radius to a quarter of the step
    when the gain ratio is below 0.25 and doubles it when the ratio is above 0.75 with the
    step on the boundary. ``max_iter`` bounds the number of cost evaluations (the start
    included). A trial step with a non-finite rollout is rejected and the radius shrunk.

    One guard is added to the recipe as it was run: if the trust radius collapses to zero
    or the model gradient vanishes (which can follow a run of non-finite trial steps), the
    subproblem is undefined (a division by zero in the original); the fit then stops with
    status ``-1`` and returns the last accepted parameters.
    """
    theta = np.asarray(theta0, dtype=float).copy()
    history: dict[str, list[float]] = {"cost": [], "cost_data": [], "time_s": []}
    clock = time.perf_counter()

    def note(c: Mapping[str, float]) -> None:
        history["cost"].append(c["cost"])
        history["cost_data"].append(c["data"])
        history["time_s"].append(time.perf_counter() - clock)

    c, g, a = objective.normal(theta)
    nfev = 1
    note(c)
    radius = float(radius0) if radius0 else float(np.linalg.norm(theta)) or 1.0
    alpha = 0.0
    status, message = 0, "the evaluation limit was reached"
    it = 0
    while nfev < int(max_iter):
        lam, vectors = np.linalg.eigh(a)
        lam = np.maximum(lam, 0.0)
        vg = vectors.T @ g
        reduction, stop = -1.0, None
        while reduction <= 0 and nfev < int(max_iter):
            if not (radius > 0.0 and np.isfinite(radius)) or not np.any(vg):
                stop = (-1, "the trust radius collapsed or the gradient vanished (guard)")
                break
            try:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    step, alpha = _trust_step(lam, vg, vectors, radius, alpha)
            except ZeroDivisionError:
                stop = (-1, "the trust-region subproblem became undefined (guard)")
                break
            predicted = -float(g @ step) - 0.5 * float(step @ (a @ step))
            trial = objective.cost(theta + step) # evaluates the new rollout
            nfev += 1
            # It accepts the step when the cost decreases, shrinks the radius to a quarter of the step
            # and rejects a non-finite rollout. It doubles the radius when the ratio is above 0.75
            # with the step on the boundary.
            length = float(np.linalg.norm(step))
            if not np.isfinite(trial["cost"]) or trial["nonfinite"]:
                radius = 0.25 * length
                continue
            reduction = c["cost"] - trial["cost"]
            if predicted > 0:
                ratio = reduction / predicted
            else:
                ratio = 1.0 if predicted == reduction == 0 else 0.0
            new_radius = radius
            if ratio < 0.25:
                new_radius = 0.25 * length
            elif ratio > 0.75 and length > 0.95 * radius:
                new_radius = 2.0 * radius
            if reduction < ftol * c["cost"] and ratio > 0.25:
                stop = (2, "the relative cost decrease is below ftol")
            elif length < xtol * (xtol + float(np.linalg.norm(theta))):
                stop = (1, "the relative step is below xtol")
            if stop is not None:
                break
            if new_radius > 0.0:
                alpha *= radius / new_radius
            radius = new_radius
        if reduction > 0:
            theta = theta + step
            it += 1
            c, g, a = objective.normal(theta)
            note(c)
            if callback is not None and callback(it, theta, c):
                stop = (4, "stopped by the callback")
        if stop is not None:
            status, message = stop
            break
    return {
        "solver": "trust-region LM (trf logic) on accumulated normal equations",
        "theta": theta,
        **c,
        "status": status,
        "message": message,
        "converged": status in (1, 2),
        "iterations": it,
        "nfev": nfev,
        "radius": radius,
        "gradient_norm": float(np.linalg.norm(g)),
        "wall_s": time.perf_counter() - clock,
        "history": history,
    }


# ---------------------------------------------------------------------------------------- #
# The staged fit of a learned field
# ---------------------------------------------------------------------------------------- #

FAMILIES = {"response": "MF1-MLP-TF", "mlp": "X1-MLP"}
FIELD_RECIPES: dict[str, dict[str, Any]] = {
    "response": {"ridge_rule": "weights"},
    "mlp": {"skip": True, "output_time_s": [0.005, 0.005, 0.5], "ridge_rule": "weights"},
}
#: MF1 constants the response family keeps (b10): T, tau_w and b_E in pA
CONSTANTS = {"closure_time_s": 0.005, "tau_w_s": 0.5, "b_pa": 10.0}
HORIZONS_MS = (300, 500, 1000, 2000, 4000)
BUDGETS = {300: 60, 500: 60, 1000: 80, 2000: 100, 4000: 200}
EXTEND = 150
INIT_STREAM = "x1-field-initial"
_SPAWN_KEY = {"graph": 0, "stochastic": 1, "ml": 2}


def ml_stream(seed: int, name: str) -> np.random.Generator:
    """The named random stream of a machine-learning seed.

    Graph, stochastic and learning randomness never share a stream. A stream depends only on
    the seed value, its category and ``name`` (two 32-bit words of the SHA-256 of the name
    extend the spawn key), so adding another stream never changes it.
    """
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    words = (int.from_bytes(digest[0:4], "little"), int.from_bytes(digest[4:8], "little"))
    sequence = np.random.SeedSequence(entropy=int(seed), spawn_key=(_SPAWN_KEY["ml"], *words))
    return np.random.default_rng(sequence)


def lm_plan(
    horizons_ms: Sequence[int] = HORIZONS_MS,
    budgets: Mapping[int, int] = BUDGETS,
    extend: int = EXTEND,
) -> list[dict[str, Any]]:
    """The prefix curriculum: LM per horizon, then two conditional extensions at 4 s."""
    plan = [
        {
            "label": f"h{h / 1000:g}s",
            "solver": "lm",
            "horizon_ms": int(h),
            "budget": int(budgets[h]),
        }
        for h in horizons_ms
    ]
    last = plan[-1]
    for k in (1, 2):
        if extend:
            plan.append(
                {**last, "label": f"{last['label']}+{k}", "budget": int(extend), "extension": k}
            )
    return plan


def new_field(spec: Mapping[str, Any], normalizer: learned.Normalizer) -> Any:
    """Build the field of a run spec (``family`` = ``response`` or ``mlp``)."""
    hidden = spec["hidden"]
    width = int(hidden[0] if isinstance(hidden, list | tuple) else hidden)
    recipe = spec.get("field_recipe") or FIELD_RECIPES[spec["family"]]
    if spec["family"] == "response":
        return learned.ResponseField(
            normalizer, hidden=width, ridge_rule=recipe.get("ridge_rule", "weights"), **CONSTANTS
        )
    if spec["family"] == "mlp":
        return learned.X1Field(
            normalizer,
            hidden=width,
            skip=bool(recipe.get("skip", False)),
            output_time_s=tuple(recipe.get("output_time_s", (0.1, 0.1, 0.1))),
            ridge_rule=recipe.get("ridge_rule", "weights"),
        )
    raise ValueError(f"unknown family {spec['family']!r}")


def initial_theta(field: Any, ml_seed: int) -> np.ndarray:
    """The declared random initialization of a field for an ML seed."""
    return field.initial_theta(ml_stream(ml_seed, INIT_STREAM))


def default_spec(family: str, ml_seed: int, *, name: str | None = None) -> dict[str, Any]:
    """The run spec of the retained fits (16 hidden units, ridge 1e-6, common objective)."""
    label = {"response": "mlptf", "mlp": "x1mlp"}[family]
    return {
        "name": name or f"{label}-h16-1s-s{ml_seed}",
        "family": family,
        "hidden": [16],
        "ml_seed": int(ml_seed),
        "ridge": 1e-06,
        "objective": "common",
        "field_recipe": dict(FIELD_RECIPES[family]),
        "scale": list(SCALES),
        "start_rule": "1s",
        "plan": lm_plan(),
    }


def spec_sha(spec: Mapping[str, Any]) -> str:
    """Digest of a run spec without its execution-only keys."""
    body = {k: v for k, v in spec.items() if k not in ("workers", "eval_workers")}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def judge(
    field: Any,
    theta: np.ndarray,
    x0: np.ndarray,
    drive_steps: np.ndarray,
    bins: np.ndarray,
    scale: Sequence[float] = SCALES,
) -> dict[str, Any]:
    """Guarded 4 s rollouts of a panel: mean loss over the valid rollouts and the validity."""
    from sciml_mf1.observation import common_loss

    run = learned.guarded_rollout(lambda x, u: field.drift(theta, x, u), x0, drive_steps)
    records = learned.rollout_records(run)
    valid = np.array([r["valid"] for r in records])
    loss = common_loss(run["bins"], bins, scale)
    ok = valid & np.isfinite(loss)
    return {
        "common": float(loss[ok].mean()) if ok.any() else None,
        "per_future": [float(v) if k else None for v, k in zip(loss, ok, strict=True)],
        "eligibility": learned.eligibility_summary(records),
        "valid": bool(valid.all()),
    }


def run_fit(
    spec: Mapping[str, Any],
    train: Mapping[str, np.ndarray],
    dev: Mapping[str, np.ndarray],
    *,
    folder: str | Path | None = None,
    workers: int = 1,
    normalizer: learned.Normalizer | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run one staged fit; return its record (and write stage files when ``folder`` is given).

    ``train`` and ``dev`` hold ``x0 (n, 3)`` (the 1 s past-only starts), ``bins (n, 800, 3)``
    (trial means) and ``drive (n, 8000, 2)`` (held drive per 0.5 ms). The normalizer is fitted
    on ``train`` only (a given ``normalizer`` is used only by the known-answer control, which
    restarts from a perturbed frozen model). A stage is skipped as an *extension* when the
    previous stage converged on its own tolerance or, for the second extension, when the first
    gained less than 2 % on development. The selected checkpoint is the admissible 4 s stage
    end with the lowest development loss; without one the fit ends with ``no admissible stage
    end`` and no checkpoint.
    """
    say = log or (lambda _m: None)
    clock = time.perf_counter()
    scale = np.asarray(spec.get("scale", SCALES), dtype=float)
    if normalizer is None:
        normalizer = learned.Normalizer.from_training(train["bins"], train["drive"])
    field = new_field(spec, normalizer)
    theta = (
        np.asarray(spec["init_theta"], dtype=float)
        if spec.get("init_theta") is not None
        else initial_theta(field, int(spec["ml_seed"]))
    )
    mask, ridge = field.penalty_mask(), float(spec["ridge"])
    digest = spec_sha(spec)
    folder = Path(folder) if folder is not None else None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    stages: list[dict[str, Any]] = []
    cpu_s = 0.0

    def stage_record(index: int, entry: Mapping[str, Any], th: np.ndarray, extra: dict) -> dict:
        d = judge(field, th, dev["x0"], dev["drive"], dev["bins"], scale)
        t = judge(field, th, train["x0"], train["drive"], train["bins"], scale)
        row = {
            "index": index,
            "stage": entry["label"],
            "plan": dict(entry),
            **extra,
            "dev": d,
            "train": t,
            "admissible": bool(d["valid"] and t["valid"] and d["common"] is not None),
            "theta": [float(x) for x in th],
        }
        if folder is not None:
            (folder / f"stage-{index:02d}-{entry['label']}.json").write_bytes(
                (json.dumps({"spec_sha256": digest, **row}, indent=1) + "\n").encode("utf-8")
            )
        say(
            f"{spec['name']} {entry['label']}: dev {d['common']}, train {t['common']}, "
            f"admissible {row['admissible']}, {time.perf_counter() - clock:.0f} s"
        )
        return row

    stages.append(stage_record(0, {"label": "initial", "solver": "none"}, theta, {}))
    for index, entry in enumerate(spec["plan"], start=1):
        previous = stages[-1]
        if entry.get("extension"):
            reason = None
            if previous.get("skipped"):
                reason = "the previous extension was skipped"
            elif (previous.get("fit") or {}).get("converged"):
                reason = "the previous stage stopped on its own tolerance"
            elif int(entry["extension"]) > 1:
                before, now = stages[-2]["dev"]["common"], previous["dev"]["common"]
                if before is None or now is None or now > 0.98 * before:
                    reason = "the previous extension gained less than 2 % on development"
            if reason is not None:
                row = {**previous, "index": index, "stage": entry["label"], "plan": dict(entry)}
                row.update({"skipped": True, "skip_reason": reason, "fit": None})
                stages.append(row)
                continue
        horizon_bins = int(entry["horizon_ms"]) // 5
        problem = compile_problem(train["x0"], train["drive"], train["bins"], horizon_bins, scale)
        stage_clock = time.perf_counter()
        with RolloutObjective(field, problem, ridge=ridge, mask=mask, workers=workers) as obj:
            radius0 = None
            if entry.get("extension") and (previous.get("fit") or {}).get("radius"):
                radius0 = float(previous["fit"]["radius"])
            out = fit_lm(obj, theta, max_iter=int(entry["budget"]), radius0=radius0)
            evaluations = dict(obj.evaluations)
        theta = np.asarray(out["theta"], dtype=float)
        wall = time.perf_counter() - stage_clock
        cpu_s += wall * workers
        brief = {k: out[k] for k in ("cost", "data", "ridge", "nonfinite", "status", "message",
                                     "converged", "iterations", "nfev", "radius",
                                     "gradient_norm", "wall_s")}  # fmt: skip
        stages.append(
            stage_record(
                index,
                entry,
                theta,
                {"fit": brief, "evaluations": evaluations, "wall_s": wall, "workers": workers},
            )
        )
    selectable = [
        s for s in stages
        if not s.get("skipped") and s["admissible"] and s["plan"].get("horizon_ms") == 4000
    ]  # fmt: skip
    best = min(selectable, key=lambda s: s["dev"]["common"]) if selectable else None
    record: dict[str, Any] = {
        "name": spec["name"],
        "family": FAMILIES[spec["family"]],
        "spec": {k: v for k, v in spec.items() if k != "init_theta"},
        "spec_sha256": digest,
        "n_params": int(field.n_params),
        "normalizer": normalizer.to_record(),
        "stages": [{k: v for k, v in s.items() if k != "theta"} for s in stages],
        "stage_thetas": {s["stage"]: s["theta"] for s in stages if not s.get("skipped")},
        "selection_rule": "lowest development loss among the admissible ends of stages "
        "trained on the full 4 s horizon (admissible: every training and development rollout "
        "valid under the physical guard)",
        "wall_s": time.perf_counter() - clock,
        "stage_cpu_s": cpu_s,
    }
    if best is None:
        record.update({"status": "no admissible stage end", "selected_stage": None,
                       "checkpoint": None})  # fmt: skip
    else:
        record.update(
            {
                "status": "complete",
                "selected_stage": best["stage"],
                "dev": best["dev"],
                "train": best["train"],
                "checkpoint": learned.checkpoint_record(
                    field,
                    np.asarray(best["theta"], dtype=float),
                    identity={
                        "name": spec["name"],
                        "ml_seed": int(spec["ml_seed"]),
                        "data": "b10 SNN futures (past-only start, 5 ms ensemble means)",
                        "start_rule": spec.get("start_rule"),
                    },
                    training={
                        "spec_sha256": digest,
                        "selected_stage": best["stage"],
                        "ridge": ridge,
                        "objective": spec.get("objective", "common"),
                    },
                ),
            }
        )
    if folder is not None:
        (folder / "record.json").write_bytes((json.dumps(record, indent=1) + "\n").encode("utf-8"))
    return record


def teacher_panel(model: learned.Model, x0: np.ndarray, drives: Sequence[Drive]) -> dict:
    """A known-answer panel: the forecasts of a frozen model serve as the targets.

    Fitting the same architecture to such a panel must bring the loss to zero; this checks
    the objective, its derivatives and the optimizer without any spiking-network data.
    """
    u = learned.drive_steps(drives)
    run = learned.forecast(model, x0, u)
    if not run["valid"].all():
        raise ValueError("the teacher forecast of a known-answer panel must be valid")
    return {"x0": np.asarray(x0, dtype=float), "drive": u, "bins": run["bins"]}


# ---------------------------------------------------------------------------------------- #
# Choosing one X1-MLP among several random starts
# ---------------------------------------------------------------------------------------- #


def screen(
    pred: np.ndarray, target: np.ndarray, valid: Sequence[bool], bound: Sequence[float]
) -> dict[str, Any]:
    """The drift screen: every forecast valid and every late [3, 4) s error inside ``bound``.

    ``bound`` is in physical units (Hz, Hz, pA); it rejects stage ends whose forecasts are
    valid but drift away from the network on some history.
    """
    from sciml_mf1.observation import late_error

    ok = np.asarray(valid, dtype=bool)
    late = late_error(np.nan_to_num(pred, nan=1e9, posinf=1e9, neginf=-1e9), target)
    outside = np.abs(late) > np.asarray(bound, dtype=float)
    return {
        "passed": bool(ok.all() and not outside.any()),
        "invalid": int((~ok).sum()),
        "futures_outside": int(outside.any(axis=1).sum()),
        "worst_late_abs": np.abs(late).max(axis=0).tolist(),
    }


def clopper_pearson(k: int, n: int, level: float = 0.90) -> list[float]:
    """Two-sided exact (Clopper-Pearson) interval of a binomial proportion."""
    from scipy import stats

    a = (1.0 - level) / 2.0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - a, k + 1, n - k))
    return [lo, hi]


def choose_bank(
    evaluated: Mapping[str, Mapping[str, Any]],
    fits: Sequence[str],
    reference: float,
    margin: float,
) -> dict[str, Any]:
    """Apply the declared stage-end, candidate and reliability rules to a bank of starts.

    ``evaluated["<fit>:<end>"]`` holds ``screen_passed`` and ``selection_loss`` (the
    graph-weighted loss on the selection graphs) of every admissible 4 s stage end.

    * per fit, the chosen end is the screened end with the lowest selection loss;
    * the candidate is the fit whose chosen end has the lowest selection loss;
    * a start *succeeds* when its chosen end exists and its selection loss is below the
      reference (the seed-mean MF1-MLP-TF) by at least ``margin``.
    """
    rows = {}
    for fit in fits:
        ends = {k.split(":", 1)[1]: v for k, v in evaluated.items() if k.split(":", 1)[0] == fit}
        passing = {e: v for e, v in ends.items() if v["screen_passed"] and v["selection_loss"]}
        chosen = min(passing, key=lambda e: passing[e]["selection_loss"]) if passing else None
        loss = passing[chosen]["selection_loss"] if chosen else None
        rows[fit] = {
            "ends_evaluated": sorted(ends),
            "ends_passing_screen": sorted(passing),
            "chosen_end": chosen,
            "selection_loss": loss,
            "success": bool(chosen is not None and loss <= reference - margin),
            "status": "chosen" if chosen else ("screen failure" if ends else "no admissible end"),
        }
    eligible = [f for f in fits if rows[f]["chosen_end"]]
    candidate = min(eligible, key=lambda f: (rows[f]["selection_loss"], f)) if eligible else None
    k = sum(rows[f]["success"] for f in fits)
    return {
        "fits": rows,
        "candidate": candidate,
        "candidate_end": rows[candidate]["chosen_end"] if candidate else None,
        "successes": int(k),
        "starts": len(fits),
        "success_interval_90": clopper_pearson(k, len(fits), 0.90),
        "reference_mlptf_selection_loss": reference,
        "margin": margin,
    }
