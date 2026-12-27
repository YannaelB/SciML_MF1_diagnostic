r"""A from-scratch teaching calibration of G and J, in four steps on your own simulations.

Notebook 01 fits a transfer function to isolated cells that receive *independent Poisson*
input. G and J (:mod:`sciml_mf1.input_statistics`, :mod:`sciml_mf1.joint_response`) are fitted
the same way, on isolated cells, but the cells receive input with the statistics that neurons
meet inside the recurrent network. This module runs that whole procedure on a small data
budget, with nothing taken from the published fits:

1. :func:`simulate_training_networks` simulates the circuit on a few graphs and constant
   external backgrounds and keeps what a neuron *receives*: the recurrent arrival counts of
   sampled neurons (as lag covariances) and every neuron's spike count.
2. :func:`estimate_input_statistics` turns those observations into the input law: the
   fraction of recurrent E and I arrivals that come as E-I pairs and their delay, the depth
   and correlation time of the slow modulation of excitation, the map from the network state
   to those descriptors and, for J, the regularity of unpaired inhibition and the dispersion
   of presynaptic rates.
3. :func:`measure_controlled_cells` drives isolated RS and FS cells with generated arrivals
   that follow those laws, at operating points taken from the network, and measures their
   firing rates at held adaptation.
4. :func:`fit_models` fits the G and J transfer functions to those rates and saves two
   records that :func:`sciml_mf1.input_statistics.load_model` and
   :func:`sciml_mf1.joint_response.load_model` read.

**What is reused and what is measured.** The circuit, the equations, the estimators and the
fitting conventions (lag windows, bounds, ridge grid, selection rules) are those of the
published procedure. Every number that the published models estimated from data is estimated
again here from the runs of step 1 and the cells of step 3: pair delay, paired fraction,
correlation time, modulation depth, map coefficients, renewal parameters, dispersion law,
threshold coefficients, supports and the declared domain.

**What differs from the published calibration** (read before comparing numbers):

* The training networks are *stationary*: one constant external background per run, measured
  over the last seconds. The published map of G also used 50 ms windows of evoked cohorts, so
  the map fitted here knows stationary states only; a forecast with fast transients leaves its
  support and is flagged.
* The sampled neurons are drawn uniformly with equal weights (published: 128 neurons per
  population, stratified by in-degree).
* The pair delay of a run is the centre of mass of the E-I covariance *averaged over its
  sampled neurons* (published: the average of one centre of mass per neuron). With a small
  sample the per-neuron ratio is unusable: a single neuron's covariance can sum to almost
  zero, and one such neuron then moves the average by milliseconds.
* The correlation time of the slow modulation is the geometric mean over the runs that show
  a modulation (published: over all members, which all showed one).
* One table of controlled cells serves both models. Its operating points are inputs met in
  the training runs: the mean input of every run, where a mean field evaluates the transfer
  function, and inputs of single observed neurons around it. The descriptors of the law
  (paired fraction, modulation depth) are those of the point's run; they are not varied
  independently of the rates. Each point is measured under five input laws (:data:`LAWS`);
  G is fitted on the ``independent`` and ``network`` rows, J on the ``independent``,
  paired-probe and ``network_regular`` rows.
* The budget is small. The fitted coefficients and their accuracy are those of *this* budget;
  they are not expected to equal the published ones.

Sources: the estimators follow the lab modules ``correlated_input_statistics``,
``correlated_input_map``, ``tf_stationary_science`` (pairs, slow modulation, map points),
``joint_response_law`` (renewal law and its generator) and ``moment_response_network`` /
``moment_response_cells`` (dispersion, cell families, fixed-prefactor fit, declared domain).
"""

from __future__ import annotations

import math
import multiprocessing
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erfc, gammaln

from sciml_mf1 import data, drives, network, replay
from sciml_mf1 import fit_input_statistics as fis
from sciml_mf1 import input_statistics as ins
from sciml_mf1 import joint_response as jr
from sciml_mf1.circuit import PA, Cell, Circuit
from sciml_mf1.transfer_functions import normalized

DT = network.DT
POPULATIONS = network.POPULATIONS
CELL_TYPE = network.CELL_TYPE
PER_BIN = round(network.BIN_S / DT)

# Declared conventions of the published estimators (not fitted values)
MAX_LAG_TICKS = 1000  # lag covariances of arrival counts up to 100 ms
KERNEL_TICKS = 2000  # length of the discrete voltage kernels (200 ms)
CENTROID_TICKS = 50  # the pair delay is the centroid of the E-I covariance over |lag| <= 5 ms
SLOW_FIT_TICKS = 250  # the slow modulation is fitted on lags 0.1 to 25 ms
SLOW_TAU_BOUNDS_S = (5e-4, 0.2)
SLOW_DEPTH_MAX = 0.95
RENEWAL_LAG_TICKS = (5, 200)  # the renewal law is fitted on lags 0.5 to 20 ms
RENEWAL_BOUNDS = {"h": (0.5, 4.0), "k": (0.25, 16.0)}
RENEWAL_START = {"h": 1.3, "k": 2.0}
QUADRATURE_NODES = 9  # Gauss-Hermite nodes per axis of J's average over neurons
FREQUENCY_NODES = 128  # frequency nodes of J's generalized moments
DOMAIN_PADDING = 0.1  # J's declared domain: the sampled ranges padded by 10 % on each side
MAP_REGIME = "teaching"  # name of the statistics map inside the saved G record
MIN_START_ROWS = 20  # firing conditions needed to start a threshold fit (10 coefficients)
MIN_SPREAD_POINTS = 10  # training points per cell type beyond the two that every run gives

#: Input laws measured at every operating point, in this order.
LAWS = ("independent", "paired_0.8", "paired_0.5", "network", "network_regular")
#: Zero-delay pair probes: the pair rate that multiplies the voltage variance by this ratio.
PROBE_RATIOS = {"paired_0.8": 0.8, "paired_0.5": 0.5}
G_LAWS = ("independent", "network")
J_LAWS = ("independent", "paired_0.8", "paired_0.5", "network_regular")
ROLES = ("assessment", "validation", "train")
ROLE_FRACTION = {"assessment": 0.2, "validation": 0.2}
CELL_BATCH = 128  # isolated cells simulated together by one worker task

#: The piloted teaching budget (the values written in the last cell of notebook 01).
TEACHING_PRESET: dict[str, Any] = {
    "seed": 2026,
    "workers": 4,
    "graphs": 2,
    "drive_histories": (
        (1.5, 0.0), (2.5, 0.0), (4.5, 0.0), (7.5, 0.0),
        (1.5, 0.5), (2.5, 0.5), (4.5, 0.5), (7.5, 0.5),
    ),
    "trials": 1,
    "conditions_per_cell_type": 640,
    "realizations_per_condition": 8,
}  # fmt: skip

#: Run times measured on the reference laptop (8 cores, 4 workers), for the printed estimate:
#: wall seconds of one round of 10 s network runs (one per worker) and CPU seconds of one
#: controlled-cell condition (16 cells of 12 s).
REFERENCE_SECONDS = {"network_run_10s": 100.0, "cell_condition_12s": 0.7}

Progress = Callable[[str], None] | None


class CalibrationError(ValueError):
    """The chosen design cannot support a step; the message says what is missing and why."""


# ---------------------------------------------------------------------------------------- #
# The plan
# ---------------------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Plan:
    """The whole experiment: circuit, random seed and data budget (see :func:`plan`)."""

    circuit: Circuit
    seed: int
    workers: int
    graphs: int
    drive_histories: tuple[tuple[float, float], ...]
    trials: int
    conditions_per_cell_type: int
    realizations_per_condition: int
    targets_per_population: int = 64
    run_s: float = 10.0
    window_s: float = 4.0
    cell_settle_s: float = 2.0
    cell_window_s: float = 10.0

    @property
    def window_ticks(self) -> tuple[int, int]:
        """First and one-past-last tick of the measurement window of a network run."""
        return round((self.run_s - self.window_s) / DT), round(self.run_s / DT)

    def network_runs(self) -> list[dict[str, Any]]:
        """One entry per network run: its name, graph, external rates (Hz) and seeds.

        The seeds depend on the plan's seed and on the run's own (graph, history, trial)
        indices only, so adding graphs, histories or trials never changes an existing run.
        """
        out = []
        for g in range(self.graphs):
            graph_seed = 1000 * self.seed + g
            for h, (u_e, u_i) in enumerate(self.drive_histories):
                for k in range(self.trials):
                    trial_seed = 1_000_000 * graph_seed + 1000 * h + k
                    out.append(
                        {
                            "name": f"g{g}-h{h}-k{k}",
                            "graph_index": g,
                            "history_index": h,
                            "trial": k,
                            "u_E": float(u_e),
                            "u_I": float(u_i),
                            "graph_seed": graph_seed,
                            "trial_seed": trial_seed,
                            "initializer_seed": trial_seed,
                        }
                    )
        return out

    def anchors(self) -> dict[str, int]:
        """Operating points per cell type and role (each is measured under every law).

        ``train`` counts all training points; ``state`` of them are the mean inputs of the
        network runs and as many are the observed neurons next to them (see
        :func:`choose_operating_points`).
        """
        n = self.conditions_per_cell_type // len(LAWS)
        held = {role: max(2, round(ROLE_FRACTION[role] * n)) for role in ROLE_FRACTION}
        return {**held, "train": n - sum(held.values()), "state": len(self.network_runs())}

    def summary(self) -> str:
        """The planned workload in plain words (nothing is simulated)."""
        n = network.sizes(self.circuit)
        runs = len(self.network_runs())
        anchors = self.anchors()
        cell_s = self.cell_settle_s + self.cell_window_s
        waves = math.ceil(runs / min(self.workers, runs))
        scale = (n["E"] + n["I"]) / 10000 * self.run_s / 10.0
        net_min = waves * REFERENCE_SECONDS["network_run_10s"] * scale / 60.0
        cell_min = (
            2 * self.conditions_per_cell_type * REFERENCE_SECONDS["cell_condition_12s"]
            * (self.realizations_per_condition / 16) * (cell_s / 12.0) / self.workers / 60.0
        )  # fmt: skip
        histories = ", ".join(f"({u_e:g}, {u_i:g})" for u_e, u_i in self.drive_histories)
        return "\n".join(
            [
                "Planned calibration of G and J",
                f"  network runs     : {self.graphs} graphs x {len(self.drive_histories)} drive "
                f"histories x {self.trials} trial(s) = {runs} runs of {self.run_s:g} s "
                f"({n['E'] + n['I']} neurons each)",
                f"  drive histories  : constant external rates (u_E, u_I) in Hz: {histories}",
                f"  measured window  : last {self.window_s:g} s of each run, "
                f"{self.targets_per_population} sampled neurons per population",
                f"  controlled cells : {self.conditions_per_cell_type} conditions per cell type "
                f"({self.conditions_per_cell_type // len(LAWS)} operating points x {len(LAWS)} "
                f"input laws), {self.realizations_per_condition} cells of {cell_s:g} s per "
                "condition",
                f"  operating points : {anchors['train']} to fit ({anchors['state']} network "
                f"states, {anchors['state']} neurons next to them, "
                f"{anchors['train'] - 2 * anchors['state']} spread), {anchors['validation']} "
                f"to choose the ridge, {anchors['assessment']} reserved for the final table",
                f"  workers          : {self.workers}",
                f"  expected time    : about {net_min:.0f} min of network runs and "
                f"{max(cell_min, 1):.0f} min of cells and fits (8-core laptop reference)",
            ]
        )


def plan(
    *,
    circuit: Circuit,
    seed: int,
    workers: int,
    graphs: int,
    drive_histories: Sequence[Sequence[float]],
    trials: int,
    conditions_per_cell_type: int,
    realizations_per_condition: int,
    **conventions: Any,
) -> Plan:
    """Check and return the plan of a calibration. Nothing runs here.
    It checks that the circuit has the expected afferent numbers, that the drive histories
    are distinct and positive, that the declared durations and the sample sizes are
    compatible with the published estimators, and that the budget is enough to fit the map
    and the transfer functions. It then prepares a :class:`Plan` record that describes
    the workload and can be used to run it.

    Parameters
    ----------
    circuit
        The circuit (:func:`sciml_mf1.circuit.b10`, with its ``b_E`` and synaptic decay
        times, or :func:`sciml_mf1.circuit.condition`). The expected afferent numbers must be
        ``K_E = 400`` and ``K_I = 100`` (the response-fit helpers assume them).
    seed
        One integer. Every graph, external-input realization, sampled neuron, operating
        point and generated arrival derives from it by name, never from the worker count.
    workers
        Parallel processes for the network runs and the controlled cells (1: no pool).
    graphs
        Independent wirings of the network (at least 2: the structure of the statistics map
        and the refinement of the renewal law are chosen by leaving one graph out).
    drive_histories
        One ``(u_E, u_I)`` pair per history: the external rate (Hz per external source) to
        the excitatory and inhibitory populations, constant over a whole run. At least 3
        distinct pairs, so that the statistics can vary with the network state.
    trials
        Input realizations per graph and history.
    conditions_per_cell_type
        Controlled-cell conditions per cell type, a multiple of 5 (one operating point is
        measured under the five laws of :data:`LAWS`); at least 100.
    realizations_per_condition
        Isolated cells simulated per condition (their mean rate is the measurement).
    conventions
        Optional overrides of the declared durations and sample sizes of :class:`Plan`
        (``targets_per_population``, ``run_s``, ``window_s``, ``cell_settle_s``,
        ``cell_window_s``).

    Returns
    -------
    Plan
        Immutable; ``plan.summary()`` describes the workload.
    """
    histories = tuple((float(u[0]), float(u[1])) for u in drive_histories)
    out = Plan(
        circuit=circuit,
        seed=int(seed),
        workers=int(workers),
        graphs=int(graphs),
        drive_histories=histories,
        trials=int(trials),
        conditions_per_cell_type=int(conditions_per_cell_type),
        realizations_per_condition=int(realizations_per_condition),
        **conventions,
    )
    n = network.sizes(circuit)
    problems = []
    if (circuit.k_e, circuit.k_i) != (400, 100):
        problems.append(
            "the circuit must keep K_E = 400 and K_I = 100 afferents (the response-fit "
            "helpers of fit_input_statistics assume them); change b_E or the synaptic decays"
        )
    if abs(circuit.p * n["E"] - circuit.k_e) > 0.5 or abs(circuit.p * n["I"] - circuit.k_i) > 0.5:
        problems.append("k_e and k_i must equal p times the population sizes")
    if out.seed < 0 or out.workers < 1 or out.trials < 1:
        problems.append("seed >= 0, workers >= 1 and trials >= 1 are required")
    if out.graphs < 2:
        problems.append(
            "at least 2 graphs: the statistics map and the renewal law are selected by "
            "leaving one graph out"
        )
    if len(set(histories)) != len(histories) or len(histories) < 3:
        problems.append("at least 3 drive histories, all different")
    if any(u_e <= 0 or u_i < 0 for u_e, u_i in histories):
        problems.append("external rates: u_E > 0 and u_I >= 0 (Hz)")
    if out.conditions_per_cell_type % len(LAWS) or out.conditions_per_cell_type < 100:
        problems.append(f"conditions_per_cell_type: a multiple of {len(LAWS)}, at least 100")
    else:
        anchors = out.anchors()
        needed = 2 * anchors["state"] + MIN_SPREAD_POINTS
        if anchors["train"] < needed:
            points = next(
                n
                for n in range(needed, 4 * needed + 20)
                if n - sum(max(2, round(f * n)) for f in ROLE_FRACTION.values()) >= needed
            )
            problems.append(
                f"conditions_per_cell_type: at least {len(LAWS) * points} for "
                f"{anchors['state']} network runs (every run gives two training points, its "
                f"mean input and a neuron next to it, and {MIN_SPREAD_POINTS} more are spread "
                "over the other inputs)"
            )
    if out.realizations_per_condition < 2:
        problems.append("at least 2 realizations per condition (the standard error needs them)")
    lo, hi = out.window_ticks
    if lo < 0 or (hi - lo) % (4 * PER_BIN) or lo % PER_BIN or hi - lo <= 2 * MAX_LAG_TICKS:
        problems.append("window_s: at most run_s, a multiple of 20 ms, longer than 200 ms")
    if not 2 <= out.targets_per_population <= min(n.values()):
        problems.append("targets_per_population: between 2 and the smallest population")
    if problems:
        raise CalibrationError("The plan cannot run:\n  - " + "\n  - ".join(problems))
    return out


def _say(progress: Progress, text: str) -> None:
    if progress is not None:
        progress(text)


def _run_jobs(function: Callable, jobs: Sequence[Any], workers: int, report: Callable) -> list:
    """Run ``function(job)`` for every job; results in job order, whatever the worker count.

    One worker runs in the calling process. More use a process pool started with ``spawn``,
    which works from a Jupyter kernel on Windows because ``function`` lives in this module.
    """
    results: list[Any] = [None] * len(jobs)
    if workers <= 1 or len(jobs) <= 1:
        for j, job in enumerate(jobs):
            results[j] = function(job)
            report(j, results[j])
        return results
    from concurrent.futures import ProcessPoolExecutor, as_completed  # only when a pool starts

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=context) as pool:
        futures = {pool.submit(function, job): j for j, job in enumerate(jobs)}
        for future in as_completed(futures):
            j = futures[future]
            results[j] = future.result()
            report(j, results[j])
    return results


# ---------------------------------------------------------------------------------------- #
# Step 1: training networks and what their neurons receive
# ---------------------------------------------------------------------------------------- #


def sample_targets(circuit: Circuit, graph_seed: int, per_population: int) -> dict[str, np.ndarray]:
    """The neurons whose arrivals are observed: a uniform draw per population and graph."""
    out = {}
    for p in POPULATIONS:
        rng = network.stream("graph", graph_seed, f"calibration-targets:{p}")
        out[p] = np.sort(rng.choice(network.sizes(circuit)[p], per_population, replace=False))
    return out


def observe_run(
    run: network.Run, targets: Mapping[str, np.ndarray], window_ticks: tuple[int, int]
) -> dict[str, Any]:
    """What one network run says about the input of its neurons, over the measurement window.
    It reduces a completed SNN run to its averae state, recurent arrival and lag covariances
    at sampled neurons, and spike counts for very neuron in four time blocks of the window.
    The network is assumed stationary inside the window.

    Parameters
    ----------
    run
        A finished simulation whose ``unit_traces["w_E"]`` holds the adaptation current of
        the excitatory ``targets`` at every step.
    targets
        Local indices of the observed neurons, per population.
    window_ticks
        First and one-past-last 0.1 ms tick of the window (the network is taken as
        stationary inside it).

    Returns
    -------
    dict
        ``state``: window means ``nu_E``, ``nu_I`` (Hz) and ``W_pa`` (pA) of the populations.
        ``targets[population]``: per observed neuron, ``lam_rec_e`` / ``lam_rec_i`` (its
        recurrent E / I arrival rates, Hz), ``w_pa`` (its own mean adaptation, pA; 0 for
        inhibitory neurons) and the lag covariances of its recurrent arrival counts per tick:
        ``D_ee`` and ``D_ii`` for lags ``0..100 ms`` and ``D_ei[h] = Cov(n_e[k], n_i[k + h])``
        for ``-100..100 ms``. External arrivals are independent Poisson by construction and
        are not recorded. ``quarter_counts[population]``: spikes of *every* neuron in four
        equal parts of the window, ``(4, N)``.
    """
    lo, hi = window_ticks
    bins = network.member_arrays(run)["bins"][lo // PER_BIN : hi // PER_BIN]
    state = {name: float(bins[:, j].mean()) for j, name in enumerate(("nu_E", "nu_I", "W_pa"))}
    observed = {}
    for p in POPULATIONS:
        counts = network.recurrent_target_counts(run, p, targets[p])
        x, y = counts["Ge"][:, lo:hi], counts["Gi"][:, lo:hi]
        d_ee, d_ii, d_ei = [], [], []
        for a in range(0, x.shape[0], 16):  # a few neurons at a time bounds the memory
            xa, ya = x[a : a + 16], y[a : a + 16]
            d_ee.append(replay.lag_covariance(xa, xa, MAX_LAG_TICKS)[:, MAX_LAG_TICKS:])
            d_ii.append(replay.lag_covariance(ya, ya, MAX_LAG_TICKS)[:, MAX_LAG_TICKS:])
            d_ei.append(replay.lag_covariance(xa, ya, MAX_LAG_TICKS))
        w_pa = (
            run.unit_traces["w_E"][:, lo:hi].mean(axis=1) / PA
            if p == "E"
            else np.zeros(len(targets[p]))
        )
        observed[p] = {
            "index": np.asarray(targets[p]),
            "lam_rec_e": x.mean(axis=1) / DT,
            "lam_rec_i": y.mean(axis=1) / DT,
            "w_pa": w_pa,
            "D_ee": np.concatenate(d_ee),
            "D_ii": np.concatenate(d_ii),
            "D_ei": np.concatenate(d_ei),
        }
    quarter = (hi - lo) // 4
    quarters = {}
    for p in POPULATIONS:
        ticks, units = run.population_spikes(p)
        inside = (ticks >= lo) & (ticks < hi)
        n = network.sizes(run.circuit)[p]
        flat = np.bincount(((ticks[inside] - lo) // quarter) * n + units[inside], minlength=4 * n)
        quarters[p] = flat.reshape(4, n).astype(np.int32)
    return {"state": state, "targets": observed, "quarter_counts": quarters}


def _network_job(job: tuple[Plan, dict[str, Any]]) -> dict[str, Any]:
    """Worker: simulate one run and reduce it to its observations."""
    design, spec = job
    start = time.perf_counter()
    targets = sample_targets(design.circuit, spec["graph_seed"], design.targets_per_population)
    run = network.simulate(
        design.circuit,
        drives.constant_drive(spec["u_E"], spec["u_I"], name=spec["name"]),
        graph_seed=spec["graph_seed"],
        trial_seed=spec["trial_seed"],
        initializer_seed=spec["initializer_seed"],
        t_end=design.run_s,
        record_units={"E": targets["E"]},
        record_unit_variables=("w",),
    )
    out = {**spec, **observe_run(run, targets, design.window_ticks)}
    out["wall_s"] = time.perf_counter() - start
    return out


def simulate_training_networks(design: Plan, *, progress: Progress = print) -> list[dict[str, Any]]:
    """Step 1: simulate every planned network run and keep what its neurons receive.

    Each run is the full spiking network (Brian 2) on one graph, under one constant external
    background ``(u_E, u_I)``, from the declared microscopic start; it is observed over its
    last ``window_s`` seconds, once the adaptation has settled.

    Parameters
    ----------
    design
        The plan (:func:`plan`): circuit, graphs, drive histories, trials, seed, workers.
    progress
        Called with one line per finished run (``None``: silent).

    Returns
    -------
    list of dict
        One entry per run, in the order of ``design.network_runs()``: the run's name, seeds
        and external rates, and the observations of :func:`observe_run` (population state,
        lag covariances of the recurrent arrivals of the sampled neurons, spike counts of
        every neuron). Assumes each run is stationary over the window.
    """
    specs = design.network_runs()
    started = time.perf_counter()
    done = [0]

    def report(j: int, result: Mapping[str, Any]) -> None:
        done[0] += 1
        s = result["state"]
        _say(
            progress,
            f"  run {done[0]:2d}/{len(specs)} {result['name']}: u_E {result['u_E']:g} Hz, "
            f"u_I {result['u_I']:g} Hz -> nu_E {s['nu_E']:.2f} Hz, nu_I {s['nu_I']:.2f} Hz, "
            f"W {s['W_pa']:.1f} pA ({time.perf_counter() - started:.0f} s elapsed)",
        )

    _say(progress, f"Step 1: {len(specs)} network runs with {design.workers} worker(s)")
    runs = _run_jobs(_network_job, [(design, spec) for spec in specs], design.workers, report)
    silent = [r["name"] for r in runs if r["state"]["nu_E"] <= 0 or r["state"]["nu_I"] <= 0]
    if silent:
        raise CalibrationError(
            f"A population is silent in the measured window of {', '.join(silent)}: there are "
            "no recurrent arrivals to measure. Raise the external rate u_E of these histories."
        )
    return runs


# ---------------------------------------------------------------------------------------- #
# Step 2: the input statistics
# ---------------------------------------------------------------------------------------- #


def voltage_kernels(cell: Cell, g0: Any, length: int = KERNEL_TICKS) -> dict[str, np.ndarray]:
    """Voltage response to one event, per unit driving force, on the network's 0.1 ms grid.

    ``g0`` (S) is the mean total conductance of each neuron. An event labelled at tick 0
    raises the conductance by ``Q`` at tick 1; the membrane is the linearized one,
    ``u[k+1] = (1 - dt g0 / C) u[k] + dt G[k] / C``. Returns ``k_e`` and ``k_i``,
    ``(neurons, length)``.
    """
    g0 = np.atleast_1d(np.asarray(g0, dtype=float))
    leak = 1.0 - DT * g0 / cell.C
    out = {}
    for name, quantum, tau in (("k_e", cell.Q_e, cell.tau_e), ("k_i", cell.Q_i, cell.tau_i)):
        decay = 1.0 - DT / tau
        kernel = np.zeros((g0.size, length))
        u, g = np.zeros(g0.size), 0.0
        for m in range(1, length):
            u = leak * u + DT * g / cell.C
            g = quantum if m == 1 else g * decay
            kernel[:, m] = u
        out[name] = kernel
    return out


def kernel_correlation(kx: np.ndarray, ky: np.ndarray, max_lag: int) -> np.ndarray:
    """``R_xy[h] = sum_m kx[m + h] ky[m]`` for ``h = -max_lag..max_lag`` (one row per neuron).

    With ``D_xy[h] = Cov(n_x[k], n_y[k + h])`` the arrival pair ``(x, y)`` contributes
    ``d_x d_y sum_h D_xy[h] R_xy[h]`` to the voltage variance.
    """
    m = 1 << int(np.ceil(np.log2(2 * kx.shape[1])))
    cc = np.fft.irfft(np.fft.rfft(kx, m, axis=1) * np.conj(np.fft.rfft(ky, m, axis=1)), m, axis=1)
    return np.concatenate([cc[:, m - max_lag :], cc[:, : max_lag + 1]], axis=1)


def target_statistics(
    cell: Cell, observed: Mapping[str, np.ndarray], lam_ext_e: float, lam_ext_i: float
) -> dict[str, np.ndarray]:
    """Voltage-weighted arrival statistics of each observed neuron of one run.
    This tells us which correlation of the recurrent arrivals is needed to produce
    the observed voltage variance and supplies the short-lag E-I centroid used to
    estimate the pair delay.

    ``observed`` is one ``targets[population]`` entry of :func:`observe_run`;
    ``lam_ext_e`` / ``lam_ext_i`` are the external arrival rates ``K u`` (Hz). Each neuron
    is linearized at its own mean input and adaptation. Returns per neuron: the driving
    force ``d_e`` (V), ``cross_sum = sum_h D_ei[h] R_ei[h]``, ``r_ei_delay`` (``R_ei`` at
    delays 0..5 ms, to convert ``cross_sum`` into a pair rate), ``excess_e`` (voltage
    variance of the recurrent E arrivals beyond Poisson, V^2) and ``r_ee`` (``R_ee`` for lags
    ``0..100 ms``); and for the run ``centroid_ms``, the centre of mass over
    ``|lag| <= 5 ms`` of ``D_ei`` averaged over the neurons (NaN when that covariance does
    not sum to a positive value). The covariance is averaged before the ratio is taken: the
    sum of one neuron's covariance can be close to zero, and the centre of mass of a single
    neuron then takes any value.
    """
    lam_e = observed["lam_rec_e"] + lam_ext_e
    lam_i = observed["lam_rec_i"] + lam_ext_i
    g_e, g_i = cell.Q_e * cell.tau_e * lam_e, cell.Q_i * cell.tau_i * lam_i
    g0 = cell.gL + g_e + g_i
    mu = (g_e * cell.E_e + g_i * cell.E_i + cell.gL * cell.EL - observed["w_pa"] * PA) / g0
    d_e = cell.E_e - mu
    kernels = voltage_kernels(cell, g0)
    r_ee = kernel_correlation(kernels["k_e"], kernels["k_e"], MAX_LAG_TICKS)[:, MAX_LAG_TICKS:]
    r_ei = kernel_correlation(kernels["k_e"], kernels["k_i"], MAX_LAG_TICKS)
    both_signs = np.full(MAX_LAG_TICKS + 1, 2.0)
    both_signs[0] = 1.0
    shot = observed["lam_rec_e"] * DT * r_ee[:, 0]  # a Poisson train of the same rate
    lags = np.arange(-MAX_LAG_TICKS, MAX_LAG_TICKS + 1)
    fast = np.abs(lags) <= CENTROID_TICKS
    d_ei = observed["D_ei"]
    panel = d_ei[:, fast].mean(axis=0)
    centroid = float(panel @ lags[fast] / panel.sum() * DT * 1e3) if panel.sum() > 0 else math.nan
    return {
        "d_e": d_e,
        "cross_sum": np.sum(d_ei * r_ei, axis=1),
        "r_ei_delay": r_ei[:, MAX_LAG_TICKS : MAX_LAG_TICKS + CENTROID_TICKS + 1],
        "centroid_ms": centroid,
        "excess_e": d_e**2 * ((observed["D_ee"] * r_ee) @ both_signs - shot),
        "r_ee": r_ee,
    }


def pair_delay(centroids_ms: Sequence[float]) -> dict[str, Any]:
    """The represented E-I pair delay from one centroid per run (ms).

    The mean over the runs with a defined centroid is kept when it is positive and more than
    two standard errors away from zero (``status = "resolved_positive"``); otherwise the
    delay is not identified and zero is represented (``status = "unidentified"``). Returns
    the mean, its standard error, the number of runs used, the status and ``delay_ticks``
    (0.1 ms ticks).
    """
    values = np.asarray(centroids_ms, dtype=float)
    values = values[np.isfinite(values)]
    mean = float(values.mean()) if values.size else math.nan
    se = float(values.std(ddof=1) / math.sqrt(values.size)) if values.size > 1 else math.inf
    resolved = mean > 0 and mean > 2 * se
    return {
        "mean_ms": mean,
        "se_ms": se,
        "runs": int(values.size),
        "status": "resolved_positive" if resolved else "unidentified",
        "delay_ticks": int(max(0, round(mean * 1e-3 / DT))) if resolved else 0,
    }


def fit_slow_modulation(
    excess_e: np.ndarray, excess_i: np.ndarray, rate_e: float, rate_i: float
) -> dict[str, Any]:
    """Depths and shared correlation time of the slow modulation of one run.

    ``excess_e`` / ``excess_i``: neuron-averaged covariance of the recurrent E / I counts
    minus the Poisson shot, at lags ``0..`` (tick units). ``rate_e`` / ``rate_i``: unpaired
    recurrent rates (Hz). Model, on lags 0.1 to 25 ms: ``((rate a) dt)^2 exp(-lag / tau_c)``
    with depths ``a_e``, ``a_i`` in ``[0, 0.95]`` and ``tau_c`` in ``[0.5, 200] ms``; the
    best of three starts. Returns ``a_e``, ``a_i``, ``tau_c_s`` and the cost.
    """
    lags = np.arange(1, SLOW_FIT_TICKS + 1)
    y_e, y_i = np.asarray(excess_e)[lags], np.asarray(excess_i)[lags]
    scale = max(float(np.max(np.abs(y_e))), 1e-30)
    r_e, r_i = rate_e * DT, rate_i * DT

    def residuals(x: np.ndarray) -> np.ndarray:
        shape = np.exp(-lags * DT / math.exp(x[2]))
        return np.concatenate([(r_e * x[0]) ** 2 * shape - y_e, (r_i * x[1]) ** 2 * shape - y_i])

    lower = [0.0, 0.0, math.log(SLOW_TAU_BOUNDS_S[0])]
    upper = [SLOW_DEPTH_MAX, SLOW_DEPTH_MAX, math.log(SLOW_TAU_BOUNDS_S[1])]
    best = None
    for tau_start in (2e-3, 8e-3, 30e-3):
        fit = least_squares(
            lambda x: residuals(x) / scale,
            np.array([0.2, 0.05, math.log(tau_start)]),
            bounds=(lower, upper),
            method="trf",
            xtol=1e-12,
            ftol=1e-12,
        )
        if best is None or fit.cost < best.cost:
            best = fit
    a_e, a_i, log_tau = best.x
    return {"a_e": float(a_e), "a_i": float(a_i), "tau_c_s": math.exp(log_tau), "cost": best.cost}


def renewal_density(tau: Any, rate: float, dead: float, shape: float) -> np.ndarray:
    """Renewal density (Hz) of one stream at lags ``tau > 0`` (s).

    The intervals of a stream are ``dead`` plus a gamma variable of shape ``shape``; the
    stream has rate ``rate`` (Hz). The density is the sum over ``m`` of the density of the
    ``m``-th following event.
    """
    t = np.asarray(tau, dtype=float)
    beta = rate / (1.0 - rate * dead)
    scale = 1.0 / (shape * beta)
    t_max = float(t.max())
    terms = math.ceil(2.0 * t_max * rate + 8.0 * math.sqrt(max(t_max * rate, 1.0)) + 8.0)
    if dead > 0:
        terms = min(terms, int(t_max / dead) + 1)  # later events cannot fall inside t_max
    m = np.arange(1, terms + 1)[:, None]
    s = t.ravel()[None, :] - m * dead
    inside = s > 0
    a = m * shape
    safe = np.where(inside, s, 1.0)
    log_density = (a - 1.0) * np.log(safe) - safe / scale - gammaln(a) - a * math.log(scale)
    return np.where(inside, np.exp(log_density), 0.0).sum(axis=0).reshape(t.shape)


def binned_excess_density(
    lags: np.ndarray, rate: float, dead: float, shape: float, sub: int = 16
) -> np.ndarray:
    """``renewal_density - rate`` (Hz) seen through 0.1 ms count bins, at integer lags >= 1."""
    u = (np.arange(2 * sub) + 0.5) / sub * DT - DT
    triangle = (DT - np.abs(u)) / DT / sub  # weights of two overlapping bins; they sum to 1
    taus = np.abs(np.asarray(lags, dtype=float)[:, None] * DT + u[None, :])
    return ((renewal_density(taus, rate, dead, shape) - rate) * triangle[None, :]).sum(axis=1)


def renewal_residuals(
    curves: Sequence[np.ndarray], nu_i: Sequence[float], lags: np.ndarray, h: float, k: float,
    dead: float,
) -> np.ndarray:  # fmt: skip
    """Model minus data of each normalized curve, divided by ``nu_I``: ``(curves, lags)``."""
    out = np.empty((len(curves), len(lags)))
    for j, (curve, nu) in enumerate(zip(curves, nu_i, strict=True)):
        rate = h * nu
        if not (rate > 0 and rate * dead < 1):
            out[j] = 1e3  # no interval fits: far from any data
            continue
        out[j] = (binned_excess_density(lags, rate, dead, k) - curve) / nu
    return out


def fit_renewal(
    curves: Sequence[np.ndarray], nu_i: Sequence[float], lags: np.ndarray, *, dead: float,
    dead_bounds: tuple[float, float] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Least-squares renewal law of the unpaired recurrent inhibition (all curves together).
    Pooled least-squares finds one (h,k,d) for all 320 curves.

    ``curves[j]`` is the covariance of the recurrent I counts beyond Poisson, divided by
    ``lambda_R dt^2`` (Hz), at ``lags`` (ticks); ``nu_i[j]`` the inhibitory rate of its run
    (Hz). A stream has rate ``h nu_I``, dead time ``dead`` (s) and gamma shape ``k``. With
    ``dead_bounds`` the dead time is fitted too, inside them. Every curve has the same
    weight. Returns ``h``, ``k``, ``dead_time_s``, the cost and which values sit on a bound.

    warning: several nearby minima exist; the fit is not guaranteed to find the global one.
        We found several combinations of (h,k,d) that reproduce the observed lag curves
        very well (e.g. a slightly longer gap can be offset by changing the stream rate and
        the shape of the random wait; numerical sampling of the sharp cutoff ad d also creates
        tiny local minima in that broad flat region). The largest differences in the predicted
        rates across the training states were ~(0.16, 0.08) Hz for (E, I).
    """
    lags = np.asarray(lags, dtype=int)
    free_dead = dead_bounds is not None
    lower = [RENEWAL_BOUNDS["h"][0], RENEWAL_BOUNDS["k"][0]]
    upper = [RENEWAL_BOUNDS["h"][1], RENEWAL_BOUNDS["k"][1]]
    start = [RENEWAL_START["h"], RENEWAL_START["k"]]
    if free_dead:
        lower, upper, start = [*lower, dead_bounds[0]], [*upper, dead_bounds[1]], [*start, dead]

    def residuals(x: np.ndarray) -> np.ndarray:
        d = float(x[2]) if free_dead else dead
        return renewal_residuals(curves, nu_i, lags, x[0], x[1], d).ravel() / math.sqrt(lags.size)

    fit = least_squares(
        residuals, np.array(start), bounds=(lower, upper), method="trf", x_scale="jac"
    )
    names = ("h", "k", "dead_time_s")[: fit.x.size]
    at_bound = {
        n: bool(abs(v - a) < 1e-9 or abs(v - b) < 1e-9)
        for n, v, a, b in zip(names, fit.x, lower, upper, strict=True)
    }
    return {
        "h": float(fit.x[0]),
        "k": float(fit.x[1]),
        "dead_time_s": float(fit.x[2]) if free_dead else float(dead),
        "cost": float(fit.cost),
        "at_bound": at_bound,
    }


def rate_dispersion(quarter_counts: np.ndarray, quarter_s: float) -> tuple[float, float]:
    """Mean rate (Hz) and squared coefficient of variation of the neurons' *true* rates.

    ``quarter_counts`` is ``(4, neurons)``: spikes in four equal parts of ``quarter_s``
    seconds. The variance across neurons of a measured rate contains counting noise; the
    covariance across neurons between two disjoint halves does not. The three ways of
    splitting four quarters into two halves are averaged.
    """
    rates = np.asarray(quarter_counts, dtype=float) / quarter_s
    mean = float(rates.mean())
    covariances = []
    for first, second in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
        a, b = rates[list(first)].mean(axis=0), rates[list(second)].mean(axis=0)
        covariances.append(float(np.mean((a - a.mean()) * (b - b.mean()))))
    return mean, (float(np.mean(covariances)) / mean**2 if mean > 0 else math.nan)


def _mean_finite(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    return float(values[np.isfinite(values)].mean())


def estimate_input_statistics(
    design: Plan, networks: Sequence[Mapping[str, Any]], *, progress: Progress = print
) -> dict[str, Any]:
    """Step 2: estimate the input law of G and J from the observed network runs.
    Combines the runs to estimate pair delay, paired fraction, modulation and the
    state-to-descriptor map. For J it also fits inhibitory regularity and
    the spread of presynaptic firing rates.

    For each target population (E, I), in this order:

    * **pair delay** (:func:`pair_delay`): centre of mass of the E-I arrival covariance of
      each run (:func:`target_statistics`), averaged over the runs;
    * **paired fraction** ``rho`` of each run: the pair rate that reproduces the measured
      E-I contribution to the voltage variance at that delay, divided by the smaller of the
      two recurrent rates;
    * **slow modulation** of the unpaired recurrent excitation: correlation time ``tau_c``
      (:func:`fit_slow_modulation`, geometric mean over the runs that show a modulation)
      and depth ``a_e`` of each run at that ``tau_c``;
    * **statistics map** (:func:`sciml_mf1.fit_input_statistics.fit_map`): ``rho`` and
      ``a_e`` as functions of the network state ``(nu_E, nu_I, q_rec)``; structure chosen by
      leaving one graph out. ``a_e`` is mapped only if at least half the runs show it.

    For J, shared by both populations:

    * **renewal law** of the unpaired recurrent inhibition (:func:`fit_renewal`): streams of
      rate ``h nu_I`` with gamma shape ``k``; the dead time is the FS refractory period
      unless a free dead time predicts the left-out graph better by two standard errors;
    * **dispersion law** ``CV_s^2 = a_s nu_E^c_s`` of the presynaptic rates
      (:func:`rate_dispersion`, log-log regression over the runs).

    Parameters
    ----------
    design
        The plan that produced ``networks``.
    networks
        The result of :func:`simulate_training_networks`.
    progress
        Called with a few summary lines (``None``: silent).

    Returns
    -------
    dict
        ``delay`` and ``slow_time`` per population, ``points`` (one map point per run and
        population), ``maps`` (records of :class:`~sciml_mf1.input_statistics.StatisticsMap`)
        and ``map_report``, ``renewal``, ``dispersion``, ``runs`` (state of every run),
        ``operating_points`` (the input of every observed neuron, for step 3) and ``notes``
        (plain-language warnings about quantities this design identified poorly). Rates in
        Hz, times in s unless a key ends in ``_ms``, adaptation in pA.

    Raises
    ------
    CalibrationError
        When a quantity cannot be estimated at all from these runs.
    """
    circuit = design.circuit
    notes: list[str] = []
    stats = {
        (r, p): target_statistics(
            circuit.cell(CELL_TYPE[p]), run["targets"][p],
            circuit.k_e * run["u_E"], circuit.k_i * run["u_I"],
        )
        for r, run in enumerate(networks)
        for p in POPULATIONS
    }  # fmt: skip
    n_runs = len(networks)

    # Pair delay, then the paired fraction of every run at that delay
    delay = {
        p: pair_delay([stats[r, p]["centroid_ms"] for r in range(n_runs)]) for p in POPULATIONS
    }
    for p in POPULATIONS:
        if delay[p]["status"] != "resolved_positive":
            notes.append(
                f"The delay between paired E and I arrivals at the {p} neurons is not resolved "
                f"from zero by these runs ({delay[p]['mean_ms']:.2f} +- {delay[p]['se_ms']:.2f} "
                "ms over the runs): pairs are represented without delay (the published rule). "
                "More runs or a longer measured window would resolve it."
            )
    pairs: dict[tuple[int, str], dict[str, Any]] = {}
    for (r, p), s in stats.items():
        obs = networks[r]["targets"][p]
        smaller = np.minimum(obs["lam_rec_e"], obs["lam_rec_i"])
        with np.errstate(divide="ignore", invalid="ignore"):
            c = s["cross_sum"] / (DT * s["r_ei_delay"][:, delay[p]["delay_ticks"]])
            rho = _mean_finite(c / smaller)
        pairs[r, p] = {"rho": rho, "c_hz": _mean_finite(c)}
    if not all(math.isfinite(v["rho"]) for v in pairs.values()):
        raise CalibrationError("The paired fraction is undefined in a run (no recurrent input).")
    if any(v["rho"] <= 0 for v in pairs.values()):
        notes.append(
            "E and I recurrent arrivals are not positively correlated in at least one run: "
            "its paired fraction is not positive and the map represents it as almost zero."
        )

    # Slow modulation of the unpaired recurrent excitation: time scale, then depth per run
    slow_time: dict[str, dict[str, Any]] = {}
    depth: dict[tuple[int, str], float] = {}
    for p in POPULATIONS:
        fits = []
        for r in range(n_runs):
            obs = networks[r]["targets"][p]
            excess_e, excess_i = obs["D_ee"].mean(axis=0), obs["D_ii"].mean(axis=0)
            excess_e[0] -= obs["lam_rec_e"].mean() * DT
            excess_i[0] -= obs["lam_rec_i"].mean() * DT
            fits.append(
                fit_slow_modulation(
                    excess_e, excess_i,
                    obs["lam_rec_e"].mean() - pairs[r, p]["c_hz"],
                    obs["lam_rec_i"].mean() - pairs[r, p]["c_hz"],
                )
            )  # fmt: skip
        seen = [f for f in fits if f["a_e"] > 1e-6]
        tau_c = math.exp(float(np.mean([math.log(f["tau_c_s"]) for f in seen]))) if seen else 0.0
        slow_time[p] = {"tau_c_s": tau_c, "runs_with_modulation": len(seen), "runs": n_runs,
                        "per_run": fits}  # fmt: skip
        both_signs = np.full(MAX_LAG_TICKS + 1, 2.0)
        both_signs[0] = 1.0
        for r in range(n_runs):
            if tau_c <= 0:
                depth[r, p] = 0.0
                continue
            obs, s = networks[r]["targets"][p], stats[r, p]
            unit = s["d_e"] ** 2 * (
                s["r_ee"] @ (both_signs * np.exp(-np.arange(MAX_LAG_TICKS + 1) * DT / tau_c))
            )
            unpaired = obs["lam_rec_e"] - pairs[r, p]["rho"] * np.minimum(
                obs["lam_rec_e"], obs["lam_rec_i"]
            )
            num, den = float(s["excess_e"].sum()), float(np.sum(unit * (unpaired * DT) ** 2))
            depth[r, p] = math.sqrt(num / den) if num > 0 and den > 0 else 0.0

    # Map points: one per run and target population
    points: dict[str, list[dict[str, Any]]] = {p: [] for p in POPULATIONS}
    for r, run in enumerate(networks):
        state = run["state"]
        for p in POPULATIONS:
            points[p].append(
                {
                    "population": p,
                    "unit": run["name"],
                    "graph": int(run["graph_seed"]),
                    "kind": "stationary",
                    "weight": 1.0,
                    "nu_E": state["nu_E"],
                    "nu_I": state["nu_I"],
                    "W_pa": state["W_pa"],
                    "u_E": run["u_E"],
                    "u_I": run["u_I"],
                    "q_rec": state["nu_E"] / (state["nu_E"] + run["u_E"]),
                    "rho": pairs[r, p]["rho"],
                    "a_e": depth[r, p],
                }
            )
    pooled = [pt for pts in points.values() for pt in pts]
    modulated = sum(pt["a_e"] > 1e-6 for pt in pooled)
    outputs = ("rho", "a_e") if 2 * modulated >= len(pooled) else ("rho",)
    if "a_e" not in outputs:
        notes.append(
            f"Only {modulated} of {len(pooled)} run-populations show a slow modulation of "
            "excitation: its depth is not mapped and the laws carry pairs only (the published "
            "rule). More or longer runs would be needed to measure it."
        )
    if any(pt["a_e"] >= SLOW_DEPTH_MAX for pt in pooled):
        notes.append(
            "A measured modulation depth reaches the largest representable value "
            f"({SLOW_DEPTH_MAX}); the map saturates there."
        )
    maps, map_report = fis.fit_map(
        points,
        delay_ticks={p: delay[p]["delay_ticks"] for p in POPULATIONS},
        tau_c_s={p: slow_time[p]["tau_c_s"] for p in POPULATIONS},
        outputs=outputs,
        circuit=MAP_REGIME,
    )
    described = {}
    for p in POPULATIONS:
        smap = ins.StatisticsMap.from_record(maps[p])
        runs_state = [
            np.array([pt[k] for pt in points[p]]) for k in ("nu_E", "nu_I", "u_E", "W_pa")
        ]
        described[p] = smap.evaluate(ins.map_features(*runs_state))
        map_report.setdefault("rms_error", {})[p] = {
            out: float(np.sqrt(np.mean((described[p][out] - [pt[out] for pt in points[p]]) ** 2)))
            for out in outputs
        }

    # J: regularity of the unpaired recurrent inhibition
    lags = np.arange(RENEWAL_LAG_TICKS[0], RENEWAL_LAG_TICKS[1] + 1)
    curves, curve_nu, curve_graph = [], [], []
    for r, run in enumerate(networks):
        for p in POPULATIONS:
            obs = run["targets"][p]
            smaller = np.minimum(obs["lam_rec_e"], obs["lam_rec_i"])
            remainder = float(np.mean(obs["lam_rec_i"] - described[p]["rho"][r] * smaller))
            if remainder <= 0:
                continue
            excess = obs["D_ii"].mean(axis=0)[lags]
            curves.append(excess / (remainder * DT**2))
            curve_nu.append(float(obs["lam_rec_i"].mean()) / circuit.k_i)
            curve_graph.append(int(run["graph_seed"]))
    if len(curves) < 2:
        raise CalibrationError(
            "No unpaired recurrent inhibition is left to describe (the fitted pairs use all "
            "of it): the renewal law of J cannot be estimated from these runs."
        )
    refractory = float(circuit.FS.refractory)
    dead_bounds = (refractory, 2.0 * refractory)
    base = fit_renewal(curves, curve_nu, lags, dead=refractory)
    refined = fit_renewal(curves, curve_nu, lags, dead=refractory, dead_bounds=dead_bounds)
    graph_of = np.array(curve_graph)
    gain = np.full(len(curves), np.nan)
    for g in sorted(set(curve_graph)):
        train, test = np.flatnonzero(graph_of != g), np.flatnonzero(graph_of == g)
        sub = ([curves[j] for j in train], [curve_nu[j] for j in train])
        held = ([curves[j] for j in test], [curve_nu[j] for j in test])
        fit_b = fit_renewal(*sub, lags, dead=refractory)
        fit_r = fit_renewal(*sub, lags, dead=refractory, dead_bounds=dead_bounds)
        err_b = renewal_residuals(*held, lags, fit_b["h"], fit_b["k"], fit_b["dead_time_s"])
        err_r = renewal_residuals(*held, lags, fit_r["h"], fit_r["k"], fit_r["dead_time_s"])
        gain[test] = np.mean(err_r**2, axis=1) - np.mean(err_b**2, axis=1)
    gain_se = float(gain.std(ddof=1) / math.sqrt(gain.size))
    adopt = bool(gain.mean() < -2.0 * gain_se)
    renewal = {
        **(refined if adopt else base),
        "refinement": "free dead time" if adopt else None,
        "curves": len(curves),
        "held_out_gain": {"mean": float(gain.mean()), "se": gain_se, "adopted": adopt},
        "fixed_dead_time_fit": base,
        "free_dead_time_fit": refined,
        "dead_time_bounds_s": list(dead_bounds),
    }
    stuck = [n for n, hit in renewal["at_bound"].items() if hit]
    if stuck:
        notes.append(
            f"The renewal law of unpaired inhibition stopped on a bound ({', '.join(stuck)}): "
            "these runs do not pin its regularity down. More drive histories with different "
            "inhibitory rates would help."
        )

    # J: dispersion of the presynaptic rates
    quarter_s = design.window_s / 4.0
    dispersion: dict[str, Any] = {"kind": "power_nu_E"}
    nu_e_runs = np.array([run["state"]["nu_E"] for run in networks])
    for p in POPULATIONS:
        cv2 = np.array(
            [rate_dispersion(run["quarter_counts"][p], quarter_s)[1] for run in networks]
        )
        used = np.isfinite(cv2) & (cv2 > 0)
        if used.sum() < 2:
            raise CalibrationError(
                f"The dispersion of the {p} firing rates is measurable in {int(used.sum())} "
                "run(s) only: a law of nu_E needs at least two. Add drive histories or "
                "lengthen the measured window."
            )
        x, y = np.log(nu_e_runs[used]), np.log(cv2[used])
        if np.ptp(x) == 0:
            a, c = float(np.exp(y.mean())), 0.0
        else:
            c, log_a = (float(v) for v in np.polyfit(x, y, 1))
            a = math.exp(log_a)
        relative = a * nu_e_runs[used] ** c / cv2[used] - 1.0
        dispersion[p] = {
            "a": a,
            "c": c,
            "runs": int(used.sum()),
            "rms_relative_error": float(np.sqrt(np.mean(relative**2))),
            "cv2_per_run": [float(v) for v in cv2],
        }
    dispersion["support_nu_E_hz"] = [float(nu_e_runs.min()), float(nu_e_runs.max())]

    # The input of every observed neuron: the operating points of step 3
    operating_points = {}
    for p in POPULATIONS:
        cols: dict[str, list] = {k: [] for k in ("run", "lam_rec_e", "lam_rec_i", "w_pa")}
        for r, run in enumerate(networks):
            obs = run["targets"][p]
            cols["run"].append(np.full(obs["index"].size, r))
            for k in ("lam_rec_e", "lam_rec_i", "w_pa"):
                cols[k].append(obs[k])
        operating_points[p] = {k: np.concatenate(v) for k, v in cols.items()}

    out = {
        "delay": delay,
        "slow_time": slow_time,
        "points": points,
        "map_outputs": list(outputs),
        "maps": maps,
        "map_report": map_report,
        "renewal": renewal,
        "dispersion": dispersion,
        "runs": [  # identity and state only: the saved statistics hold no run time
            {k: run[k] for k in run if k not in ("targets", "quarter_counts", "wall_s")}
            for run in networks
        ],
        "operating_points": operating_points,
        "notes": notes,
    }
    _say(progress, describe_statistics(out))
    return out


def describe_statistics(statistics: Mapping[str, Any]) -> str:
    """A few plain lines about estimated statistics (what step 2 prints)."""
    lines = ["Step 2: input statistics estimated from the network runs"]
    for p in POPULATIONS:
        d, s = statistics["delay"][p], statistics["slow_time"][p]
        rho = [pt["rho"] for pt in statistics["points"][p]]
        a_e = [pt["a_e"] for pt in statistics["points"][p]]
        resolved = (
            f"{d['delay_ticks'] * DT * 1e3:.1f} ms"
            if d["status"] == "resolved_positive"
            else "not resolved from zero, 0 ms used"
        )
        lines.append(
            f"  {p} targets: pair delay {d['mean_ms']:.2f} +- {d['se_ms']:.2f} ms ({resolved}); "
            f"paired fraction {min(rho):.2f} to {max(rho):.2f}; slow modulation tau_c "
            f"{s['tau_c_s'] * 1e3:.1f} ms, depth {min(a_e):.2f} to {max(a_e):.2f}"
        )
    for out, chosen in statistics["map_report"]["outputs"].items():
        errors = statistics["map_report"]["rms_error"]
        lines.append(
            f"  map of {out}: {chosen['order']} in ({', '.join(chosen['features']) or 'nothing'}),"
            f" rms error {errors['E'][out]:.3f} (E), {errors['I'][out]:.3f} (I)"
        )
    r, disp = statistics["renewal"], statistics["dispersion"]
    lines.append(
        f"  unpaired inhibition: streams of rate {r['h']:.2f} nu_I, dead time "
        f"{r['dead_time_s'] * 1e3:.1f} ms ({r['refinement'] or 'the FS refractory period'}), "
        f"gamma shape {r['k']:.2f}"
    )
    lines.append(
        "  rate dispersion: "
        + "; ".join(f"CV_{p}^2 = {disp[p]['a']:.3f} nu_E^{disp[p]['c']:.2f}" for p in POPULATIONS)
        + f" for nu_E in [{disp['support_nu_E_hz'][0]:.2f}, {disp['support_nu_E_hz'][1]:.2f}] Hz"
    )
    lines += [f"  NOTE: {note}" for note in statistics["notes"]]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------- #
# Step 3: controlled cells under the estimated laws
# ---------------------------------------------------------------------------------------- #


def choose_operating_points(
    coordinates: np.ndarray, run_of: np.ndarray, states: np.ndarray, counts: Mapping[str, int],
    seed: int, cell_type: str,
) -> dict[str, np.ndarray]:  # fmt: skip
    """Split the candidate operating points into assessment, validation and training sets.

    ``coordinates`` is ``(candidates, d)``: the input of every observed neuron (``f_e``,
    ``f_i`` in Hz and, for RS cells, ``W`` in pA); ``run_of`` gives the run of each candidate
    and ``states`` ``(runs, d)`` the mean input of each run, where a mean field evaluates the
    transfer function. In this order:

    * the **assessment** points are drawn at random and never looked at again before the
      final table;
    * the **validation** points are a second random draw;
    * the **training** points are, for every run, its mean input itself (not a candidate:
      it is added by :func:`design_conditions`) and the free candidate of that run nearest to
      it, so that every network state has training conditions next to it; the rest are
      spread over the free candidates (each new point is the one farthest from all the
      points already chosen).

    Distances use the declared response scales of
    :data:`sciml_mf1.fit_input_statistics.RESPONSE_SCALES` (about 1 Hz of cell response per
    unit), the metric of the calibration support. Returns candidate indices per role
    (``train``: the neurons next to the states first, in run order, then the spread points).
    """
    n, runs = coordinates.shape[0], states.shape[0]
    spread = counts["train"] - 2 * runs
    needed = counts["assessment"] + counts["validation"] + runs + spread
    if n < needed:
        raise CalibrationError(
            f"{needed} observed {cell_type} neurons are needed as operating points but only "
            f"{n} were observed: lower conditions_per_cell_type or add network runs."
        )
    free = np.ones(n, dtype=bool)
    out = {}
    for role in ("assessment", "validation"):
        rng = network.stream("stochastic", seed, f"calibration-points:{role}:{cell_type}")
        out[role] = np.sort(rng.choice(np.flatnonzero(free), counts[role], replace=False))
        free[out[role]] = False
    names = ("f_e", "f_i", "w_pa")[: coordinates.shape[1]]
    scales = np.array([fis.RESPONSE_SCALES[cell_type][name] for name in names])
    z, centres = coordinates / scales, states / scales
    chosen = []
    for r in range(runs):
        mine = np.flatnonzero(free & (run_of == r))
        if mine.size == 0:
            raise CalibrationError(
                f"Every observed {cell_type} neuron of run {r} is already reserved: lower "
                "conditions_per_cell_type or observe more neurons per run."
            )
        chosen.append(int(mine[np.argmin(np.sum((z[mine] - centres[r]) ** 2, axis=1))]))
        free[chosen[-1]] = False
    rest = np.flatnonzero(free)
    covered = np.concatenate([centres, z[chosen]])
    distance = np.min(np.sum((z[rest, None, :] - covered[None, :, :]) ** 2, axis=2), axis=1)
    for _ in range(spread):
        chosen.append(int(rest[np.argmax(distance)]))
        distance = np.minimum(distance, np.sum((z[rest] - z[chosen[-1]]) ** 2, axis=1))
    out["train"] = np.array(chosen)
    return out


def probe_pair_rate(cell: Cell, lam_e: Any, lam_i: Any, w_a: Any, ratio: float) -> np.ndarray:
    """Rate (Hz) of zero-delay E-I pairs that multiplies the voltage variance by ``ratio``.

    ``lam_e`` / ``lam_i`` are total arrival rates (Hz) and ``w_a`` the held adaptation (A).
    An E-I pair moves the voltage in opposite directions, so pairs lower the variance:
    ``sigma^2(c) = sigma_independent^2 + 2 d_e d_i A_ei(c)`` with ``A_ei`` proportional to
    the pair rate ``c``. The caller checks that the rate is realizable; nothing is clipped.
    """
    lam_e, lam_i = (np.atleast_1d(np.asarray(v, dtype=float))[:, None] for v in (lam_e, lam_i))
    none = np.zeros(lam_e.shape[0])
    law = jr.NodeLaw(
        lam_e, lam_i, lam_e, lam_i, np.ones_like(lam_e), 0.0, none, none, none, 0.0, 1.0
    )
    k = jr.kernels(cell, law, FREQUENCY_NODES)
    mu0 = k["mu_base"] - np.atleast_1d(np.asarray(w_a, dtype=float))[:, None] / k["G0"]
    d_e, d_i = cell.E_e - mu0, cell.E_i - mu0
    independent = d_e**2 * k["A_ee"] + d_i**2 * k["A_ii"]
    return ((ratio - 1.0) * independent / (2.0 * d_e * d_i * k["A_ei"]))[:, 0]


def law_problem(row: Mapping[str, Any]) -> str | None:
    """Why the law of a condition is not a valid point process (``None`` when it is)."""
    smaller = min(row["lambda_rec_e"], row["lambda_rec_i"])
    if not 0.0 <= row["c"] <= smaller:
        return f"pair rate {row['c']:.4g} Hz outside [0, {smaller:.4g}]"
    if not 0.0 <= row["a_e"] < 1.0 or (row["a_e"] > 0 and not row["tau_c_ms"] > 0):
        return f"modulation depth {row['a_e']:.3g} or its correlation time is not valid"
    if row["ren_rate_hz"] > 0:
        remainder = row["lambda_rec_i"] - row["c"]
        streams = max(1, round(remainder / row["ren_rate_hz"]))
        if remainder > 0 and remainder / streams * row["ren_dead_ms"] * 1e-3 >= 1.0:
            return "the renewal streams are faster than their dead time allows"
    return None


def design_conditions(design: Plan, statistics: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every controlled-cell condition of the plan, before any cell is simulated.
    It chooses inputs and held adaptation values for isolated cells, splits then into
    fitting, development and assessment sets, and specifies five arrival laws at each point.
    That lets the cell experiment change timing while holding the mean inputs fixed.

    An operating point is an input met in one training run: total arrival rates per afferent
    ``f_e``, ``f_i`` (Hz), their recurrent parts and, for RS cells, a mean adaptation
    ``w_pa`` (pA). It is either the input of one observed neuron (``source = "neuron"``) or
    the mean input of the run's population, ``f = nu + u`` and the population's ``W``
    (``source = "network state"``): the point where a mean field evaluates the transfer
    function. Each point is given one role (:func:`choose_operating_points`) and five laws
    (:data:`LAWS`):

    * ``independent``: all arrivals are independent Poisson trains;
    * ``paired_0.8`` / ``paired_0.5``: zero-delay E-I pairs at the rate that lowers the
      voltage variance to that fraction (:func:`probe_pair_rate`);
    * ``network``: pairs at the mapped fraction and the estimated delay, slow modulation of
      the unpaired recurrent excitation (the law of G);
    * ``network_regular``: the same, with the unpaired recurrent inhibition made of regular
      (renewal) streams (the law of J).

    Returns one dict per condition (rates in Hz, times in ms, adaptation in pA) with
    ``status = "planned"``, or ``"infeasible"`` / ``"unrealizable"`` and a ``reason`` when
    the law is not a valid point process at that point; such conditions are kept in the
    table and never repaired.
    """
    circuit, counts = design.circuit, design.anchors()
    runs = statistics["runs"]
    rows: list[dict[str, Any]] = []
    for p in POPULATIONS:
        cell_type = CELL_TYPE[p]
        cell = circuit.cell(cell_type)
        held = cell_type == "RS"
        state = {k: np.array([r["state"][k] for r in runs]) for k in ("nu_E", "nu_I", "W_pa")}
        neurons = statistics["operating_points"][p]
        n_neurons = neurons["run"].size
        means = {  # the mean input of each run, listed after the observed neurons
            "run": np.arange(len(runs)),
            "lam_rec_e": circuit.k_e * state["nu_E"],
            "lam_rec_i": circuit.k_i * state["nu_I"],
            "w_pa": state["W_pa"] if held else np.zeros(len(runs)),
        }
        cand = {k: np.concatenate([neurons[k], means[k]]) for k in means}
        u_e = np.array([runs[r]["u_E"] for r in cand["run"]])
        u_i = np.array([runs[r]["u_I"] for r in cand["run"]])
        lam_e = cand["lam_rec_e"] + circuit.k_e * u_e
        lam_i = cand["lam_rec_i"] + circuit.k_i * u_i
        coordinates = [lam_e / circuit.k_e, lam_i / circuit.k_i]
        if held:
            coordinates.append(cand["w_pa"])
        coordinates = np.column_stack(coordinates)
        roles = choose_operating_points(
            coordinates[:n_neurons], neurons["run"], coordinates[n_neurons:], counts,
            design.seed, cell_type,
        )  # fmt: skip
        roles["train"] = np.concatenate([n_neurons + means["run"], roles["train"]])
        smap = ins.StatisticsMap.from_record(statistics["maps"][p])
        mapped = smap.evaluate(
            ins.map_features(state["nu_E"], state["nu_I"], [r["u_E"] for r in runs], state["W_pa"])
        )
        delay_ms = smap.delay_ticks * DT * 1e3
        renewal = statistics["renewal"]
        for role in ROLES:
            index = roles[role]
            probes = {
                name: probe_pair_rate(
                    cell, lam_e[index], lam_i[index], cand["w_pa"][index] * PA, r2
                )
                for name, r2 in PROBE_RATIOS.items()
            }
            for j, a in enumerate(index):
                r = int(cand["run"][a])
                smaller = min(cand["lam_rec_e"][a], cand["lam_rec_i"][a])
                a_e = float(mapped["a_e"][r]) if "a_e" in mapped else 0.0
                network_law = {
                    "c": float(mapped["rho"][r]) * smaller,
                    "delay_ms": delay_ms,
                    "a_e": a_e,
                    "tau_c_ms": float(smap.tau_c_s or 0.0) * 1e3 if a_e > 0 else 0.0,
                }
                laws = {
                    "independent": {},
                    **{name: {"c": float(c[j])} for name, c in probes.items()},
                    "network": network_law,
                    "network_regular": {
                        **network_law,
                        "ren_rate_hz": renewal["h"] * float(state["nu_I"][r]),
                        "ren_dead_ms": renewal["dead_time_s"] * 1e3,
                        "ren_shape": renewal["k"],
                    },
                }
                for law in LAWS:
                    row = {
                        "condition": f"{cell_type}-{role}-{j:03d}-{law}",
                        "cell_type": cell_type,
                        "population": p,
                        "role": role,
                        "law": law,
                        "point": f"{cell_type}-{role}-{j:03d}",
                        "source": "neuron" if a < n_neurons else "network state",
                        "run": runs[r]["name"],
                        "f_e": float(lam_e[a] / circuit.k_e),
                        "f_i": float(lam_i[a] / circuit.k_i),
                        "w_pa": float(cand["w_pa"][a]),
                        "lambda_rec_e": float(cand["lam_rec_e"][a]),
                        "lambda_rec_i": float(cand["lam_rec_i"][a]),
                        "lambda_ext_e": float(circuit.k_e * u_e[a]),
                        "lambda_ext_i": float(circuit.k_i * u_i[a]),
                        "c": 0.0,
                        "delay_ms": 0.0,
                        "a_e": 0.0,
                        "a_i": 0.0,
                        "tau_c_ms": 0.0,
                        "ren_rate_hz": 0.0,
                        "ren_dead_ms": 0.0,
                        "ren_shape": 1.0,
                        **laws[law],
                    }
                    problem = None
                    if not math.isfinite(row["c"]):
                        problem, row["c"] = "the pair rate is not finite", 0.0
                    problem = problem or law_problem(row)
                    row["rho"] = row["c"] / smaller if smaller > 0 else 0.0
                    row["kappa"] = row["c"] / math.sqrt(float(lam_e[a] * lam_i[a]))
                    row["status"] = "planned"
                    row["reason"] = ""
                    if problem:
                        row["status"] = "infeasible" if law in PROBE_RATIOS else "unrealizable"
                        row["reason"] = problem
                    rows.append(row)
    return rows


def _telegraph(rng: np.random.Generator, n_cells: int, n_ticks: int, tau_c: float) -> np.ndarray:
    """A stationary +-1 signal per cell with correlation ``exp(-lag / tau_c)``.
    At every tick, it flips with probability p_flip = 1/2*(1-exp(-lag / tau_c))."""
    start = np.where(rng.random(n_cells) < 0.5, -1.0, 1.0)
    flips = rng.random((n_cells, n_ticks)) < 0.5 * (1.0 - math.exp(-DT / tau_c))
    # cumsum counts flips, and '&1' checks whether that count is odd, and reverses the initial
    # sign if it's odd (for parity). Larger tau_c mmakes high and low periods lasting longer.
    return np.where(np.cumsum(flips, axis=1) & 1, -start[:, None], start[:, None])


def renewal_counts(
    rng: np.random.Generator, n_cells: int, n_ticks: int, total_rate: float, stream_rate: float,
    dead: float, shape: float,
) -> np.ndarray:  # fmt: skip
    """Per-tick counts of a superposition of regular streams, ``(cells, ticks)``.

    Each cell receives ``round(total_rate / stream_rate)`` independent streams (at least
    one), whose common rate is adjusted so that they add up to ``total_rate`` exactly (Hz).
    The intervals of a stream are ``dead`` (s) plus a gamma variable of shape ``shape``;
    every stream starts in its stationary state.
    """
    streams = max(1, round(total_rate / stream_rate))
    rate = total_rate / streams
    if rate * dead >= 1.0:
        raise CalibrationError("A renewal stream is faster than its dead time allows.")
    scale = (1.0 - rate * dead) / (shape * rate)
    n, horizon = n_cells * streams, n_ticks * DT
    # stationary start: a length-biased interval covers time 0, at a uniform position
    short = rng.random(n) < rate * dead
    covering = np.where(short, rng.gamma(shape, scale, n), rng.gamma(shape + 1.0, scale, n))
    last = rng.random(n) * (dead + covering)
    block = math.ceil(rate * horizon + 6.0 * math.sqrt(rate * horizon + 1.0) + 10.0)
    times = [last[:, None]]
    while np.any(last < horizon):  # D_j = d + Y_j
        times.append(last[:, None] + np.cumsum(dead + rng.gamma(shape, scale, (n, block)), axis=1))
        last = times[-1][:, -1]
    t = np.concatenate(times, axis=1)
    cell_of = np.broadcast_to(np.repeat(np.arange(n_cells), streams)[:, None], t.shape)
    inside = t < horizon
    ticks = np.minimum((t[inside] / DT).astype(np.int64), n_ticks - 1)
    flat = np.bincount(cell_of[inside] * n_ticks + ticks, minlength=n_cells * n_ticks)
    return flat.reshape(n_cells, n_ticks)


def generate_arrivals(
    row: Mapping[str, Any], n_cells: int, n_ticks: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Event counts per 0.1 ms tick that follow the law of one condition, ``(cells, ticks)``.

    The kinds of event stay separate, as in the network:

    * ``external_e`` / ``external_i``: independent Poisson arrivals from outside, at the
      rates ``lambda_ext_e`` / ``lambda_ext_i`` (``K u``);
    * ``paired_e`` / ``paired_i``: the two events of each E-I pair (rate ``c``), the I event
      ``delay_ms`` after the E event;
    * ``unpaired_e``: the other recurrent E arrivals, Poisson with an intensity modulated by
      a slow +-1 signal of depth ``a_e`` and correlation time ``tau_c_ms``;
    * ``unpaired_i``: the other recurrent I arrivals, Poisson or regular streams
      (:func:`renewal_counts`) when ``ren_rate_hz > 0``.

    ``row`` is one condition of :func:`design_conditions`. The draws are made in a fixed
    order from ``rng`` alone, so a condition is the same in any batch and on any worker.
    """
    rec_e, rec_i, c = row["lambda_rec_e"], row["lambda_rec_i"], row["c"]
    delay = round(row["delay_ms"] * 1e-3 / DT)
    shape = (n_cells, n_ticks)
    if row["a_e"] > 0:
        signal = _telegraph(rng, n_cells, n_ticks, row["tau_c_ms"] * 1e-3)
    pairs = rng.poisson(c * DT, (n_cells, n_ticks + delay))
    if row["a_e"] > 0:
        unpaired_e = rng.poisson((rec_e - c) * DT * (1.0 + row["a_e"] * signal))
    else:
        unpaired_e = rng.poisson((rec_e - c) * DT, shape)
    if row["ren_rate_hz"] > 0 and rec_i - c > 0:
        unpaired_i = renewal_counts(
            rng, n_cells, n_ticks, rec_i - c, row["ren_rate_hz"], row["ren_dead_ms"] * 1e-3,
            row["ren_shape"],
        )  # fmt: skip
    else:
        unpaired_i = rng.poisson((rec_i - c) * DT, shape)
    return {
        "paired_e": pairs[:, delay:],
        "paired_i": pairs[:, :n_ticks],
        "unpaired_e": unpaired_e,
        "unpaired_i": unpaired_i,
        "external_e": rng.poisson(row["lambda_ext_e"] * DT, shape),
        "external_i": rng.poisson(row["lambda_ext_i"] * DT, shape),
    }


def _cell_job(job: tuple[Plan, list[dict[str, Any]]]) -> list[tuple[float, float, int]]:
    """Worker: simulate the cells of a few conditions of one cell type; rate, SE, spikes."""
    design, rows = job
    cell = design.circuit.cell(rows[0]["cell_type"])
    n_cells = design.realizations_per_condition
    settle, window = round(design.cell_settle_s / DT), round(design.cell_window_s / DT)
    n_ticks = settle + window
    shape = (len(rows) * n_cells, n_ticks)
    # Fortran order: the cell loop reads one tick (a column) at a time
    external = {name: np.zeros(shape, dtype=np.uint8, order="F") for name in ("Ge", "Gi")}
    recurrent = {name: np.zeros(shape, dtype=np.uint8, order="F") for name in ("Ge", "Gi")}
    for j, row in enumerate(rows):
        rng = network.stream("stochastic", design.seed, f"calibration-cells:{row['condition']}")
        a = generate_arrivals(row, n_cells, n_ticks, rng)
        block = slice(j * n_cells, (j + 1) * n_cells)
        for target, parts in (
            (external["Ge"], ("external_e",)),
            (external["Gi"], ("external_i",)),
            (recurrent["Ge"], ("paired_e", "unpaired_e")),
            (recurrent["Gi"], ("paired_i", "unpaired_i")),
        ):
            total = sum(a[name] for name in parts)
            if total.max(initial=0) > 255:
                raise OverflowError("More than 255 events on one tick.")
            target[block] = total
    held = np.repeat([row["w_pa"] * PA for row in rows], n_cells)
    start = {"v": np.full(shape[0], cell.v_init), "Ge": 0.0, "Gi": 0.0}
    out = replay.replay(cell, external=external, recurrent=recurrent, start=start, held_w=held)
    spikes = np.array([np.count_nonzero(t >= settle) for t in out["spike_ticks"]])
    spikes = spikes.reshape(len(rows), n_cells)
    rates = spikes / (window * DT)
    return [
        (float(r.mean()), float(r.std(ddof=1) / math.sqrt(n_cells)), int(s.sum()))
        for r, s in zip(rates, spikes, strict=True)
    ]


def measure_controlled_cells(
    design: Plan, statistics: Mapping[str, Any], *, progress: Progress = print
) -> dict[str, np.ndarray]:
    """Step 3: measure the firing rate of isolated cells under the estimated input laws.

    Every realizable condition of :func:`design_conditions` is simulated with
    ``realizations_per_condition`` isolated cells: the AdEx cell of the circuit with its
    adaptation current *held* at the condition's ``w_pa``, driven by generated arrivals
    (:func:`generate_arrivals`; recurrent events are added one by one and external events
    together, as in the network). A cell starts at rest, ``cell_settle_s`` seconds are
    discarded and spikes are counted over the next ``cell_window_s`` seconds.

    Parameters
    ----------
    design
        The plan (cells per condition, durations, seed, workers).
    statistics
        The result of :func:`estimate_input_statistics` (laws and operating points).
    progress
        Called with a few progress lines (``None``: silent).

    Returns
    -------
    dict of arrays
        One entry per condition (a table in columns): the fields of
        :func:`design_conditions`, ``rate`` (mean over the cells, Hz), ``se`` (its standard
        error, Hz) and ``spikes`` (total count). ``status`` is ``"measured"`` for simulated
        conditions; the others keep NaN rates. ``role`` separates the points used to fit
        (``train``), to choose the ridge (``validation``) and reserved for the final table
        (``assessment``).
    """
    rows = design_conditions(design, statistics)
    todo = [j for j, row in enumerate(rows) if row["status"] == "planned"]
    batches = []
    per_task = max(1, CELL_BATCH // design.realizations_per_condition)  # conditions per task
    for cell_type in ("RS", "FS"):
        mine = [j for j in todo if rows[j]["cell_type"] == cell_type]
        batches += [mine[a : a + per_task] for a in range(0, len(mine), per_task)]
    skipped = len(rows) - len(todo)
    _say(
        progress,
        f"Step 3: {len(todo)} controlled-cell conditions x {design.realizations_per_condition} "
        f"cells with {design.workers} worker(s)"
        + (f" ({skipped} conditions are not realizable and are skipped)" if skipped else ""),
    )
    started = time.perf_counter()
    done = [0, 0]

    def report(j: int, result: list) -> None:
        done[0] += len(result)
        if done[0] >= done[1] + len(todo) / 5 or done[0] == len(todo):
            done[1] = done[0]
            _say(
                progress,
                f"  {done[0]}/{len(todo)} conditions ({time.perf_counter() - started:.0f} s)",
            )

    jobs = [(design, [rows[j] for j in batch]) for batch in batches]
    results = _run_jobs(_cell_job, jobs, design.workers, report)
    for row in rows:
        row.update(rate=math.nan, se=math.nan, spikes=0)
    for batch, result in zip(batches, results, strict=True):
        for j, (rate, se, spikes) in zip(batch, result, strict=True):
            rows[j].update(rate=rate, se=se, spikes=spikes, status="measured")
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


# ---------------------------------------------------------------------------------------- #
# Step 4: the two fits, their records and the held-out table
# ---------------------------------------------------------------------------------------- #


def measured(cells: Mapping[str, np.ndarray], cell_type: str, laws: Sequence[str]) -> dict:
    """The measured rows of one cell type under the given laws."""
    keep = (
        (cells["cell_type"] == cell_type)
        & (cells["status"] == "measured")
        & np.isin(cells["law"], laws)
    )
    return fis.take(cells, keep)


def joint_moments(
    cell: Cell, rows: Mapping[str, np.ndarray], circuit: Circuit, nodes: int = FREQUENCY_NODES
) -> dict[str, np.ndarray]:
    """J's generalized moments of controlled-cell rows, each under its own law.

    Returns ``mu`` (the corrected mean, V), ``sigma`` (V), ``tau_v`` (s) and ``tau_n``, one
    value per row, from :func:`sciml_mf1.joint_response.kernels` (the evaluator the model
    itself uses, with the same ``nodes`` frequency nodes).
    """
    n = rows["f_e"].size
    out = {k: np.full(n, np.nan) for k in ("mu", "sigma", "tau_v", "tau_n")}
    regular = rows["ren_rate_hz"] > 0
    dead = float(rows["ren_dead_ms"][regular].max(initial=0.0)) * 1e-3
    shape = float(rows["ren_shape"][regular].max(initial=1.0))
    for delay_ms in np.unique(rows["delay_ms"]):  # the pair delay is one number per evaluation
        sel = np.flatnonzero(rows["delay_ms"] == delay_ms)
        law = jr.NodeLaw(
            lambda_e=(circuit.k_e * rows["f_e"][sel])[:, None],
            lambda_i=(circuit.k_i * rows["f_i"][sel])[:, None],
            rec_e=rows["lambda_rec_e"][sel][:, None],
            rec_i=rows["lambda_rec_i"][sel][:, None],
            c=rows["c"][sel][:, None],
            delay=float(delay_ms) * 1e-3,
            a_e=rows["a_e"][sel],
            tau_c=rows["tau_c_ms"][sel] * 1e-3,
            ren_rate=rows["ren_rate_hz"][sel],
            ren_dead=dead,
            ren_shape=shape,
        )
        k = jr.kernels(cell, law, nodes)
        m = jr.moments_from_kernels(cell, k, (rows["w_pa"][sel] * PA)[:, None])
        for name in out:
            out[name][sel] = m[name][:, 0]
    return out


def _fit_thresholds(
    design_matrix: np.ndarray, m: Mapping[str, np.ndarray], rate: np.ndarray, *, lam: float,
    start_v: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:  # fmt: skip
    """Ten threshold coefficients (V) at prefactor 1: mean squared rate error plus a ridge.

    The ridge ``lam`` weighs the squares of the six quadratic coefficients in mV. Trust
    region reflective least squares with the analytic Jacobian, from ``start_v``.
    """
    x_mat, mu, sigma, tau = design_matrix, m["mu"], m["sigma"], m["tau_v"]
    sw = np.full(rate.size, 1.0 / math.sqrt(rate.size))
    quadratic = np.arange(4, 10)

    def residuals(x: np.ndarray) -> np.ndarray:
        z = (x_mat @ (x * fis.MV) - mu) / (ins.SQRT2 * sigma)
        out = [sw * (erfc(z) / (2.0 * tau) - rate)]
        if lam > 0:
            out.append(math.sqrt(lam) * x[quadratic])
        return np.concatenate(out)

    def jacobian(x: np.ndarray) -> np.ndarray:
        z = (x_mat @ (x * fis.MV) - mu) / (ins.SQRT2 * sigma)
        dz = -2.0 / math.sqrt(math.pi) * np.exp(-(z**2)) / (2.0 * tau) / (ins.SQRT2 * sigma)
        jac = (sw * dz)[:, None] * x_mat * fis.MV
        if lam > 0:
            ridge = np.zeros((quadratic.size, x.size))
            ridge[np.arange(quadratic.size), quadratic] = math.sqrt(lam)
            jac = np.vstack([jac, ridge])
        return jac

    fit = least_squares(
        residuals, np.asarray(start_v) / fis.MV, jac=jacobian, method="trf", x_scale="jac",
        xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=fis.MAX_NFEV,
    )  # fmt: skip
    return fit.x * fis.MV, {"nfev": int(fit.nfev), "success": bool(fit.success)}


def _enough_firing(eligible: np.ndarray, cell_type: str, model: str) -> None:
    if int(eligible.sum()) < MIN_START_ROWS:
        raise CalibrationError(
            f"Only {int(eligible.sum())} training conditions of the {cell_type} cells fire "
            f"(at least {MIN_START_ROWS} are needed to start the {model} threshold fit): the "
            "isolated cells are silent at most operating points. Add drive histories with a "
            "larger u_E, or raise conditions_per_cell_type."
        )


def fit_joint_response(
    cell: Cell, cells: Mapping[str, np.ndarray], circuit: Circuit
) -> dict[str, Any]:
    """Fit J's cell response of one cell type: erfc, quadratic threshold, prefactor 1.

    The rows are the measured :data:`J_LAWS` conditions of ``cells``; each enters with the
    generalized moments of its own law (:func:`joint_moments`). The start is the
    least-squares threshold of the firing rows; the ridge on the quadratic coefficients is
    chosen in :data:`sciml_mf1.fit_input_statistics.LAMBDA_GRID` by the rate error on the
    validation points. Returns the record read by
    :meth:`sciml_mf1.joint_response.JointResponse.from_record`: ``coefficients_V``,
    ``alpha`` (1) and ``support`` (min / max over the fit rows of the per-afferent rates in
    Hz, the held adaptation in pA and the moments in mV and ms), with the ridge screen and
    the training and validation errors (Hz).
    """
    rows = measured(cells, cell.name, J_LAWS)
    train, val = (
        fis.take(rows, rows["role"] == "train"),
        fis.take(rows, rows["role"] == "validation"),
    )

    def features(part: Mapping[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        m = joint_moments(cell, part, circuit)
        return ins.threshold_basis(*normalized(m["mu"], m["sigma"], m["tau_n"])), m

    x_mat, m = features(train)
    rate = train["rate"]
    ok = np.isfinite(m["sigma"]) & np.isfinite(m["tau_v"]) & np.isfinite(rate)
    v_eff, eligible = fis.threshold_targets(m["mu"], m["sigma"], m["tau_v"], rate)
    start_rows = eligible & ok
    _enough_firing(start_rows, cell.name, "J")
    start = fis.fit_threshold_only(
        x_mat[start_rows], v_eff[start_rows], np.full(start_rows.sum(), 1.0 / start_rows.sum())
    )
    _, mv = features(val)
    kept = {k: v[ok] for k, v in m.items()}
    screen = []
    for lam in fis.LAMBDA_GRID:
        coefficients, report = _fit_thresholds(x_mat[ok], kept, rate[ok], lam=lam, start_v=start)
        with np.errstate(divide="ignore", invalid="ignore"):
            predicted = jr.erfc_rate(coefficients, 1.0, mv)
            fitted = jr.erfc_rate(coefficients, 1.0, kept)
        defined = np.isfinite(predicted)
        screen.append(
            {
                "lambda": float(lam),
                "coefficients_V": coefficients.tolist(),
                "validation_mse_hz2": float(
                    np.mean((predicted[defined] - val["rate"][defined]) ** 2)
                )
                if defined.any()
                else math.inf,
                "training_mse_hz2": float(np.mean((fitted - rate[ok]) ** 2)),
                **report,
            }
        )
    best = min(screen, key=lambda s: s["validation_mse_hz2"])
    finite = np.isfinite(m["sigma"]) & np.isfinite(m["tau_v"])
    return {
        "cell_type": cell.name,
        "family": "erfc / quadratic threshold in (V, S, T) / prefactor fixed at 1",
        "moments": "generalized moments of each row's own law, corrected mean (mu2)",
        "mean": "mu2",
        "coefficient_names": ["1", "V", "S", "T", "V^2", "S^2", "T^2", "V*S", "V*T", "S*T"],
        "coefficients_V": best["coefficients_V"],
        "alpha": 1.0,
        "lambda": best["lambda"],
        "ridge_screen": [{k: v for k, v in s.items() if k != "coefficients_V"} for s in screen],
        "training": {
            "rows": int(ok.sum()),
            "validation_rows": int(val["rate"].size),
            "threshold_start_rows": int(start_rows.sum()),
            "zero_spike_rows": int(np.count_nonzero(rate[ok] == 0)),
            "rmse_hz": math.sqrt(best["training_mse_hz2"]),
            "validation_rmse_hz": math.sqrt(best["validation_mse_hz2"]),
            "laws": list(J_LAWS),
        },
        "support": {
            "f_e_hz": [float(train["f_e"].min()), float(train["f_e"].max())],
            "f_i_hz": [float(train["f_i"].min()), float(train["f_i"].max())],
            "w_pa": [float(train["w_pa"].min()), float(train["w_pa"].max())],
            "mu_mV": [float(m["mu"][finite].min()) * 1e3, float(m["mu"][finite].max()) * 1e3],
            "sigma_mV": [
                float(m["sigma"][finite].min()) * 1e3,
                float(m["sigma"][finite].max()) * 1e3,
            ],
            "tau_V_ms": [
                float(m["tau_v"][finite].min()) * 1e3,
                float(m["tau_v"][finite].max()) * 1e3,
            ],
            "rule": "min / max over the fit rows",
        },
    }


def _padded(low: float, high: float, floor: float | None) -> list[float]:
    """``[low, high]`` widened by :data:`DOMAIN_PADDING` of its width, rounded outwards."""
    pad = DOMAIN_PADDING * (high - low)
    low, high = low - pad, high + pad
    if floor is not None:
        low = max(low, floor)
    return [math.floor(low * 1e3) / 1e3, math.ceil(high * 1e3) / 1e3]


def declared_domain(
    circuit: Circuit, statistics: Mapping[str, Any], cells: Mapping[str, np.ndarray]
) -> dict[str, Any]:
    """J's declared operating domain: where this calibration has looked, plus a margin.

    The boxes cover the training and validation operating points and the states of the
    training runs, widened by 10 % of each range: per cell type the per-afferent rates
    (Hz), the held adaptation (pA) and the classical moments (mV, ms); for the model state
    ``nu_E``, ``nu_I`` (Hz), ``W`` (pA), ``u_E`` (Hz) and ``q_rec``. A J forecast stops when
    it leaves them (:class:`sciml_mf1.joint_response.DeclaredDomain`).
    """
    runs = statistics["runs"]
    boxes: dict[str, Any] = {"cells": {}, "map_state": {}}
    for cell_type in ("RS", "FS"):
        rows = fis.take(
            cells,
            (cells["cell_type"] == cell_type)
            & (cells["law"] == "independent")
            & (cells["role"] != "assessment"),
        )
        held = cell_type == "RS"
        f_e = np.concatenate([rows["f_e"], [r["state"]["nu_E"] + r["u_E"] for r in runs]])
        f_i = np.concatenate([rows["f_i"], [r["state"]["nu_I"] + r["u_I"] for r in runs]])
        w = np.concatenate([rows["w_pa"], [r["state"]["W_pa"] if held else 0.0 for r in runs]])
        mu, sigma, tau_v, _ = ins.production_moments(
            circuit.cell(cell_type), circuit.k_e * f_e, circuit.k_i * f_i, w * PA
        )
        boxes["cells"][cell_type] = {
            "f_e_hz": _padded(f_e.min(), f_e.max(), 0.0),
            "f_i_hz": _padded(f_i.min(), f_i.max(), 0.0),
            "w_pa": _padded(w.min(), w.max(), 0.0) if held else [0.0, 0.0],
            "mu_mV": _padded(mu.min() * 1e3, mu.max() * 1e3, None),
            "sigma_mV": _padded(sigma.min() * 1e3, sigma.max() * 1e3, 0.0),
            "tau_V_ms": _padded(tau_v.min() * 1e3, tau_v.max() * 1e3, 0.0),
        }
    state = {
        "nu_E_hz": [r["state"]["nu_E"] for r in runs],
        "nu_I_hz": [r["state"]["nu_I"] for r in runs],
        "W_pa": [r["state"]["W_pa"] for r in runs],
        "q_rec": [r["state"]["nu_E"] / (r["state"]["nu_E"] + r["u_E"]) for r in runs],
        "u_E_hz": [r["u_E"] for r in runs],
    }
    boxes["map_state"] = {k: _padded(min(v), max(v), 0.0) for k, v in state.items()}
    boxes["rule"] = "training ranges padded by 10 % on each side; a forecast stops outside"
    return boxes


def _plain(value: Any) -> Any:
    """Arrays and NumPy scalars as plain Python, for JSON."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None  # JSON has no NaN or infinity
    return value


def fit_models(
    design: Plan,
    statistics: Mapping[str, Any],
    cells: Mapping[str, np.ndarray],
    *,
    out_dir: str | Path | None = None,
    progress: Progress = print,
) -> dict[str, Any]:
    """Step 4: fit G and J to the controlled cells and save two loadable models.

    **G** (per cell type): erfc transfer function with ten quadratic threshold coefficients
    and a free prefactor, in the *generalized* moments of the ``independent`` and
    ``network`` rows (:func:`sciml_mf1.fit_input_statistics.fit_response`), with its
    calibration support (:func:`sciml_mf1.fit_input_statistics.support_record`).
    **J** (per cell type): the same threshold form at prefactor 1, in J's moments (regular
    inhibition, corrected mean) of the ``independent``, paired-probe and
    ``network_regular`` rows (:func:`fit_joint_response`), with its support box and the
    declared domain (:func:`declared_domain`). Both ridges are chosen on the validation
    points; the assessment points are never read here.

    Parameters
    ----------
    design, statistics, cells
        The plan and the results of steps 2 and 3.
    out_dir
        Where to write (default: a fresh ``results/runs/calibration-<time>/``).
    progress
        Called with one line per fit (``None``: silent).

    Returns
    -------
    dict
        ``dir`` and the paths ``G`` and ``J`` of the saved models, each complete with the
        statistics map, timing constants and supports it needs:
        ``input_statistics.load_model("G", circuit, checkpoint=G, map_regime="teaching")``
        and ``joint_response.load_model(circuit, checkpoint=J)`` read them. Also written:
        ``input_statistics.json`` (everything step 2 estimated) and
        ``controlled_cells.npz`` (the table of step 3). ``fits`` holds the four fit records
        and ``notes`` plain-language warnings (a prefactor of G that the cells do not
        determine stops at a bound of :data:`sciml_mf1.fit_input_statistics.ALPHA_BOUNDS`).
    """
    circuit = design.circuit
    _say(progress, "Step 4: fitting G and J on the controlled cells")
    g_rows = {}
    for cell_type in ("RS", "FS"):
        part = measured(cells, cell_type, G_LAWS)
        g_rows[cell_type] = {**part, "stratum_v2": part["law"]}
    g_record: dict[str, Any] = {"tf": {}, "supports": {}, "maps": {}}
    j_tf = {}
    notes = []
    for cell_type in ("RS", "FS"):
        cell = circuit.cell(cell_type)
        population = "E" if cell_type == "RS" else "I"
        train, val = fis.split(g_rows[cell_type], population, "G")
        _enough_firing(train["rate"] > 0, cell_type, "G")
        fit = fis.fit_response("G", cell, g_rows[cell_type])
        tf = ins.ArmTF.from_record(fit)
        fit["training"]["validation_rmse_hz"] = fis.row_scores(tf, cell, val)["rmse_hz"]
        fit["training"]["alpha_at_bound"] = bool(
            min(abs(fit["alpha"] - bound) for bound in fis.ALPHA_BOUNDS) < 1e-6
        )
        if fit["training"]["alpha_at_bound"]:
            notes.append(
                f"The prefactor of G for the {cell_type} cells stopped at its bound "
                f"({fit['alpha']:g}): these cells do not determine it (a larger prefactor and "
                "a higher threshold give the same rates here). Do not trust this fit above "
                f"the rates it was fitted on (up to {np.nanmax(train['rate']):.0f} Hz)."
            )
        g_record["tf"][f"G/{cell_type}"] = fit
        g_record["supports"][f"G/{cell_type}"] = fis.support_record(tf, cell, train, val)
        j_tf[cell_type] = fit_joint_response(cell, cells, circuit)
        for name, record in (("G", fit), ("J", j_tf[cell_type])):
            t = record["training"]
            _say(
                progress,
                f"  {name} {cell_type}: {t['rows']} fit rows, ridge {record['lambda']:g}, "
                f"prefactor {record['alpha']:.2f}, rate error {t['rmse_hz']:.2f} Hz (fit), "
                f"{t['validation_rmse_hz']:.2f} Hz (validation points)",
            )
    for note in notes:
        _say(progress, f"  NOTE: {note}")
    plan_record = {
        "seed": design.seed,
        "graphs": design.graphs,
        "drive_histories_hz": [list(h) for h in design.drive_histories],
        "trials": design.trials,
        "conditions_per_cell_type": design.conditions_per_cell_type,
        "realizations_per_condition": design.realizations_per_condition,
        "targets_per_population": design.targets_per_population,
        "run_s": design.run_s,
        "window_s": design.window_s,
        "cell_settle_s": design.cell_settle_s,
        "cell_window_s": design.cell_window_s,
        "b_e_pA": circuit.b_e / PA,
        "tau_e_ms": circuit.RS.tau_e * 1e3,
        "tau_i_ms": circuit.RS.tau_i * 1e3,
    }
    what = (
        "teaching calibration (sciml_mf1.calibration): every statistic and coefficient was "
        "estimated from the runs of this plan; not the published model"
    )
    g_record["maps"] = {f"{MAP_REGIME}/{p}": statistics["maps"][p] for p in POPULATIONS}
    g_record.update(kind="input_statistics_teaching", what=what, plan=plan_record, notes=notes)
    j_record = {
        "kind": "joint_response_teaching",
        "label": "J (teaching calibration)",
        "what": what,
        "candidate": {
            "law": "L2",
            "mean": {"RS": "mu2", "FS": "mu2"},
            "tf": j_tf,
            "predictor": {k: statistics["renewal"][k] for k in ("h", "k", "dead_time_s")},
            "cv_law": statistics["dispersion"],
            "nodes_per_axis": QUADRATURE_NODES,
            "frequency_nodes": FREQUENCY_NODES,
        },
        "maps": {p: statistics["maps"][p] for p in POPULATIONS},
        "domain": declared_domain(circuit, statistics, cells),
        "plan": plan_record,
    }
    g_record, j_record = _plain(g_record), _plain(j_record)
    # both records must load before anything is written
    ins.model_from_record(g_record, "G", circuit, MAP_REGIME)
    jr.JointResponse.from_record(j_record, circuit)
    out = Path(out_dir) if out_dir is not None else data.new_run_dir("calibration")
    out.mkdir(parents=True, exist_ok=True)
    paths = {"G": out / "model_G.json", "J": out / "model_J.json"}
    data.write_json(paths["G"], g_record)
    data.write_json(paths["J"], j_record)
    kept = {k: v for k, v in statistics.items() if k != "operating_points"}
    data.write_json(out / "input_statistics.json", _plain({**kept, "plan": plan_record}))
    np.savez_compressed(out / "controlled_cells.npz", **cells)
    return {"dir": out, **paths, "fits": {"G": g_record["tf"], "J": j_tf}, "notes": notes}


def heldout_predictions(
    cells: Mapping[str, np.ndarray], g_model: Any, j_model: Any
) -> dict[str, dict[str, np.ndarray]]:
    """Measured and predicted rates (Hz) of the reserved assessment points, per cell type.

    ``g_model`` and ``j_model`` are loaded models. Each predicts the cells driven by its own
    law: G the ``network`` rows, J the ``network_regular`` rows of the same operating
    points. Returns per cell type the columns ``f_e``, ``f_i`` (Hz), ``w_pa`` (pA) and, for
    ``G`` and ``J``, ``<model>_measured``, ``<model>_se``, ``<model>_predicted``.
    """
    circuit = j_model.circuit
    out = {}
    for cell_type in ("RS", "FS"):
        cell = circuit.cell(cell_type)
        rows = {
            law: fis.take(part, part["role"] == "assessment")
            for law, part in (
                ("network", measured(cells, cell_type, ("network",))),
                ("network_regular", measured(cells, cell_type, ("network_regular",))),
            )
        }
        common = np.intersect1d(rows["network"]["point"], rows["network_regular"]["point"])
        g = fis.take(rows["network"], np.isin(rows["network"]["point"], common))
        j = fis.take(rows["network_regular"], np.isin(rows["network_regular"]["point"], common))
        g_rate, _ = g_model.tf[cell_type].rate(cell, fis.laws_of(g), g["w_pa"] * PA)
        moments = joint_moments(cell, j, circuit, j_model.frequency_nodes)
        j_rate = jr.erfc_rate(j_model.coefficients[cell_type], j_model.alpha[cell_type], moments)
        out[cell_type] = {
            "f_e": g["f_e"],
            "f_i": g["f_i"],
            "w_pa": g["w_pa"],
            "G_measured": g["rate"],
            "G_se": g["se"],
            "G_predicted": g_rate,
            "J_measured": j["rate"],
            "J_se": j["se"],
            "J_predicted": j_rate,
        }
    return out


def heldout_table(
    cells: Mapping[str, np.ndarray], g_model: Any, j_model: Any, *, examples: int = 4
) -> str:
    """A compact text table of :func:`heldout_predictions`: examples and errors in Hz.

    Per cell type: ``examples`` assessment points spread over the measured rates, then the
    root-mean-square error and the mean error (predicted minus measured) over all of them,
    beside the standard error of the measurements themselves.
    """
    lines = [
        "Held-out controlled cells (operating points reserved before any fit; rates in Hz)",
        "cell   f_e    f_i   W(pA) |  G: meas.  pred.  error |  J: meas.  pred.  error",
    ]
    summary = []
    for cell_type, t in heldout_predictions(cells, g_model, j_model).items():
        order = np.argsort(t["G_measured"], kind="stable")
        shown = order[np.unique(np.linspace(0, order.size - 1, examples).round().astype(int))]
        for j in shown:
            lines.append(
                f"{cell_type}  {t['f_e'][j]:6.2f} {t['f_i'][j]:6.2f} {t['w_pa'][j]:6.1f} |"
                f"  {t['G_measured'][j]:7.2f} {t['G_predicted'][j]:6.2f} "
                f"{t['G_predicted'][j] - t['G_measured'][j]:+6.2f} |"
                f"  {t['J_measured'][j]:7.2f} {t['J_predicted'][j]:6.2f} "
                f"{t['J_predicted'][j] - t['J_measured'][j]:+6.2f}"
            )
        parts = []
        for name in ("G", "J"):
            error = t[f"{name}_predicted"] - t[f"{name}_measured"]
            parts.append(
                f"{name} RMSE {np.sqrt(np.nanmean(error**2)):.2f}, mean error "
                f"{np.nanmean(error):+.2f}"
            )
        noise = float(np.sqrt(np.mean(t["G_se"] ** 2)))
        summary.append(
            f"{cell_type}, all {order.size} held-out points: {'; '.join(parts)}; "
            f"measurement SE {noise:.2f}"
        )
    return "\n".join([*lines, *summary])
