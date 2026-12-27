r"""Pulse transmission between coupled mean fields: nine identical nodes on a 3 x 3 grid.

Nine copies of one frozen model of the nominal b10 circuit sit on an open 3 x 3 grid with
reciprocal links between all immediate neighbours, diagonals included (20 links; 3, 5 and 8
neighbours at a corner, an edge and the centre). A link carries the sending node's excitatory
rate, delayed by 5 ms, into the *external excitatory drive* of the receiving node:

.. math::

    u_{E,i}(t) = 2.5\ \mathrm{Hz} + \mathrm{pulse}_i(t)
        + \frac{K_\mathrm{link}}{400} \sum_{j \in \mathcal{N}(i)} \nu_{E,j}(t - 5\ \mathrm{ms}),
    \qquad u_{I,i} = 0 .

``K_link`` afferents per neighbour firing at :math:`\nu_{E,j}` deliver ``K_link nu_E,j``
arrivals per second. The external pool of the circuit has 400 afferents per target neuron, so
the same arrivals are a per-afferent source rate of ``K_link nu_E,j / 400``: the projection
enters every model through its usual drive input, to both target populations, and is never
added to a model's recurrent arrivals. Links are not normalized by the number of neighbours.

The experiment (design of the laboratory study, recorded in ``data/coupled_grid/branches.json``):
every node starts from the same observed state with a constant history, the coupled grid is
prepared for 6 s at 2.5 Hz, and two 4 s runs branch from the identical prepared state and
delay history: one with the Gaussian pulse of Figure 1 on the external drive of one corner, one
without. The evoked rate is pulse minus no-pulse at the same time and site.

This module holds

* the graph (:func:`neighbour_matrix`) and the delayed fixed-step RK4 recursion
  (:func:`integrate`), ported from the laboratory code;
* one adapter per model family (:func:`load_nodes`), each evaluating a frozen model of this
  package at the node states under the grid's diagnostic policy: ranges a model was calibrated
  or trained on may be left (counted, never clipped), and a run stops only on an inadmissible
  value;
* the paired run of one model and strength (:func:`run_pair`), with every node free or with
  the stimulated corner broadcasting one prescribed waveform (:func:`prescribed_source`);
* the readouts on 5 ms bins (:func:`peak`, :func:`window_mean`, :func:`area`, :func:`ratio`)
  and the retained runs of the laboratory study (:func:`load_bundle`).

Nothing here is a spiking simulation or a fit, and no result ranks the accuracy of a model: the
receiving nodes have no independent reference.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sciml_mf1 import data, drives, learned
from sciml_mf1 import input_statistics as ins
from sciml_mf1 import joint_response as jr
from sciml_mf1 import transfer_functions as tf
from sciml_mf1.circuit import PA, Circuit, b10
from sciml_mf1.mf1 import T_S

# ---------------------------------------------------------------------------------------- #
# The design (laboratory study; every value is also in data/coupled_grid/branches.json)
# ---------------------------------------------------------------------------------------- #

#: integer clock, 1/32 ms: every RK4 step used here and its half are whole numbers of ticks,
#: so times are never compared as floats
TICKS_PER_S = 32_000
K_EXT = 400  # afferents of the external pool per target neuron (the circuit's K_e)
DELAY_S = 0.005  # delay of every link
PREP_S = 6.0  # coupled preparation at the background drive
HORIZON_S = 4.0  # forecast
BIN_S = 0.005  # observation bin
FINE_S = 0.0005  # sampling of the fine trace; the hold of the pulse
BACKGROUND_HZ = (2.5, 0.0)  # external drive (u_E, u_I) without the pulse
#: start of every node (Hz, Hz, pA): the past-only observed start of the Figure 1 example
#: (b10 circuit, graph 51, mean of eight trials)
START = (4.5640625, 15.95, 22.944903061571672)
SITES = {"corner": 0, "centre": 4, "opposite": 8}  # row-major node index
SITE_LABELS = {
    "corner": "stimulated corner",
    "centre": "centre",
    "opposite": "opposite corner",
}
#: the Gaussian of Figure 1: +5 Hz at 2 s on the 2.5 Hz background, 10 ms rise, 200 ms decay,
#: sampled at the left edge of each 0.5 ms hold
PULSE = drives.Drive(
    "gaussian",
    (
        drives.Channel(
            "external_exc",
            "asymmetric_gaussian",
            baseline=BACKGROUND_HZ[0],
            amplitude=5.0,
            t_on=2.0,
            sigma_before=0.01,
            sigma_after=0.2,
            hold_s=FINE_S,
        ),
        drives.Channel("external_inh", "constant", baseline=BACKGROUND_HZ[1]),
    ),
)
CONTROL = drives.constant_drive(*BACKGROUND_HZ)

MEAN_WINDOW_S = (2.0, 2.1)  # the 100 ms that begin at the drive peak
PEAK_WINDOW_S = (1.8, 2.7)
TOLERANCE_HZ = 1.0e-3  # amplitude below which a peak is not resolved
SIMILARITY = 0.10  # waveform criterion: largest difference over the mean of the two peaks

_CK = "results/checkpoints"
#: The twelve frozen runs in the order of the bundled arrays: family, published RK4 step (s)
#: and the checkpoint of this repository that holds the model.
MODELS: dict[str, dict[str, Any]] = {
    "cell": {"family": "classical", "step_s": 0.000125, "checkpoint": f"{_CK}/network/theta1.json"},
    "tvbsim": {
        "family": "classical",
        "step_s": 0.0005,
        "checkpoint": f"{_CK}/cells/tvbsim_pair_b10.json",
    },
    "th_nn": {
        "family": "classical",
        "step_s": 0.000125,
        "checkpoint": f"{_CK}/cells/th_nn_b10.json",
    },
    "rate_nn_raw": {
        "family": "classical",
        "step_s": 0.000125,
        "checkpoint": f"{_CK}/cells/rate_nn_raw_b10.json",
    },
    "C": {
        "family": "input_law",
        "step_s": 0.0005,
        "checkpoint": f"{_CK}/input_statistics/frozen.json",
    },
    "G": {
        "family": "input_law",
        "step_s": 0.0005,
        "checkpoint": f"{_CK}/input_statistics/frozen.json",
    },
    "J": {
        "family": "input_law",
        "step_s": 0.0005,
        "checkpoint": f"{_CK}/joint_response/frozen.json",
    },
    "theta1": {
        "family": "classical",
        "step_s": 0.000125,
        "checkpoint": f"{_CK}/network/theta1.json",
    },
    "mlptf-s141001": {
        "family": "learned",
        "step_s": 0.0005,
        "checkpoint": f"{_CK}/network/mlptf-s141001.json",
    },
    "mlptf-s141002": {
        "family": "learned",
        "step_s": 0.0005,
        "checkpoint": f"{_CK}/network/mlptf-s141002.json",
    },
    "mlptf-s141003": {
        "family": "learned",
        "step_s": 0.0005,
        "checkpoint": f"{_CK}/network/mlptf-s141003.json",
    },
    "x1mlp": {
        "family": "learned",
        "step_s": 0.0005,
        "checkpoint": f"{_CK}/network/x1mlp-s142103-h4s+1.json",
    },
}
MLPTF_RUNS = ("mlptf-s141001", "mlptf-s141002", "mlptf-s141003")
#: The ten displayed models. ``mlptf`` is the mean waveform of the three trained
#: initialisations, each run on its own grid (see :meth:`Bundle.branch`).
DISPLAYED = ("cell", "tvbsim", "th_nn", "rate_nn_raw", "C", "G", "J", "theta1", "mlptf", "x1mlp")
SHORT_LABELS = {
    "cell": "cell quadratic",
    "tvbsim": "TVBSim",
    "th_nn": "th_nn",
    "rate_nn_raw": "rate_nn",
    "C": "C",
    "G": "G",
    "J": "J",
    "theta1": r"$\theta_1$",
    "mlptf": "MF1-MLP-TF",
    "x1mlp": "X1-MLP",
}
SOURCE_MODEL = "cell"  # the prescribed source: the isolated cellular quadratic
STATE_BOX_FLAG = "declared_domain_state_box_exit"
BUNDLE = "data/coupled_grid/branches"


class NodeStop(Exception):
    """A node met an inadmissible value; the run of the whole grid ends there."""

    def __init__(self, node: int, reason: str, detail: str = "") -> None:
        super().__init__(f"node {node}: {reason}")
        self.node = int(node)
        self.reason = str(reason)
        self.detail = str(detail)[:600]


# ---------------------------------------------------------------------------------------- #
# The graph
# ---------------------------------------------------------------------------------------- #


def neighbour_matrix(rows: int = 3, cols: int = 3) -> np.ndarray:
    """Symmetric boolean adjacency of an open grid linked to all immediate neighbours.

    Node ``(r, c)`` has index ``r * cols + c``. Two nodes are linked when they differ by at
    most one row and one column (the eight king moves); no wrap-around, no self-link.
    """
    n = rows * cols
    adjacency = np.zeros((n, n), dtype=bool)
    for r in range(rows):
        for c in range(cols):
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if (dr or dc) and 0 <= rr < rows and 0 <= cc < cols:
                        adjacency[r * cols + c, rr * cols + cc] = True
    return adjacency


# ---------------------------------------------------------------------------------------- #
# The frozen models behind one right-hand-side interface
# ---------------------------------------------------------------------------------------- #
"""
Three classes adapt the different model interfaces to the single integrator objective that
computes the RHS at specific state and drive.

- 'ClassicalNodes' adds external and recurrent rates, calls the cellular TFs, and assembles
the MF1 derivatives. This includes \theta_1 and the cell-fitted neural TFs.
- 'InputLawNodes' keeps external and recurrent rates separate for C, G and J. It assembles
the same MF1 derivatives while recording calibration exits and stopping on undefined or
unrealizable evaluations.
- 'LearnedNodes' gets the derivatives directly from the saved MF1-MLP-TF or X1-MLP field. A
finite state outside the physical guard marks the run invalid. A non-finite state stops it.
"""

def _first(mask: np.ndarray) -> int:
    return int(np.flatnonzero(mask)[0])


def _inadmissible(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Rows with a non-finite value, a negative rate or a negative external rate."""
    with np.errstate(invalid="ignore"):
        bad = ~np.all(np.isfinite(x), axis=1) | np.any(x[:, :2] < 0, axis=1)
        return bad | ~np.all(np.isfinite(u), axis=1) | np.any(u < 0, axis=1)


class _Nodes:
    """What every adapter shares: no coverage flag, and the check of an accepted state."""

    soft_names: tuple[str, ...] = ()

    def soft_flags(self) -> np.ndarray | None:
        """``(n, flags)`` coverage flags of the last stage-1 evaluation, or ``None``."""
        return None

    def accept(self, x: np.ndarray, t: float) -> None:
        """Stop on a non-finite accepted state or a negative accepted rate."""
        with np.errstate(invalid="ignore"):
            bad = ~np.all(np.isfinite(x), axis=1) | (x[:, 0] < 0) | (x[:, 1] < 0)
        if bad.any():
            i = _first(bad)
            raise NodeStop(i, "inadmissible_state", f"state {x[i].tolist()}")


class ClassicalNodes(_Nodes):
    """MF1 with a transfer function of the total input (quadratic, neural, TVBSim pair).

    ``response`` is an object of :mod:`sciml_mf1.transfer_functions`. The run stops where the
    formula is undefined (invalid or zero input), where a rate is non-finite or negative and
    at an inadmissible state or drive. The three sampled-box flags of the response continue
    and are counted (the TVBSim pair has no known calibration box, hence no flag).
    """

    def __init__(self, response: Any, circuit: Circuit) -> None:
        self.response = response
        self.b_pa = circuit.b_e / PA
        self.tau_w = circuit.tau_w
        self._flags: np.ndarray | None = None
        if not isinstance(response, tf.TVBSimPair):
            self.soft_names = (
                "source_rate_outside_sampled_box",
                "adaptation_outside_sampled_range",
                "moments_outside_sampled_box",
            )

    def soft_flags(self) -> np.ndarray | None:
        return self._flags if self.soft_names else None

    def rhs(self, x: np.ndarray, u: np.ndarray, t: float, stage: int) -> np.ndarray:
        """MF1 right-hand side ``(n, 3)`` at states ``(n, 3)`` and drives ``(n, 2)``."""
        bad = _inadmissible(x, u)
        f_e = x[:, 0] + u[:, 0]
        f_i = x[:, 1] + u[:, 1]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            rate_e, flags_e, _ = self.response.evaluate("RS", f_e, f_i, x[:, 2] * PA)
            rate_i, flags_i, _ = self.response.evaluate("FS", f_e, f_i, np.zeros_like(f_e))
            for rate, flags in ((rate_e, flags_e), (rate_i, flags_i)):
                bad |= flags["invalid_input"] | flags["zero_input"]
                bad |= ~np.isfinite(rate) | (rate < 0)
        if bad.any():
            i = _first(bad)
            raise NodeStop(
                i,
                "undefined_or_inadmissible",
                f"rates RS {rate_e[i]}, FS {rate_i[i]}; state {x[i].tolist()}, "
                f"drive {u[i].tolist()}",
            )
        if stage == 1 and self.soft_names:
            self._flags = np.stack([flags_e[k] | flags_i[k] for k in self.soft_names], axis=1)
        out = np.empty_like(x)
        out[:, 0] = (rate_e - x[:, 0]) / T_S
        out[:, 1] = (rate_i - x[:, 1]) / T_S
        out[:, 2] = -x[:, 2] / self.tau_w + self.b_pa * x[:, 0]
        return out


class InputLawNodes(_Nodes):
    """MF1 with a response to the input law (C, G, J) under diagnostic continuation.

    Exits from the statistics map, the calibration support and the moment support continue
    and are counted; an undefined evaluation, an unrealizable arrival law, a non-finite value
    or a negative rate stops. With ``state_box`` (J) the state box of the model's declared
    domain is counted as one more flag instead of stopping the run. Identical node states and
    drives (mirror nodes of the grid) are evaluated once per stage.
    """

    def __init__(self, model: Any, state_box: bool = False) -> None:
        self.model = model
        self.state_box = bool(state_box)
        self.soft_names = (*ins.SOFT_FLAGS, *((STATE_BOX_FLAG,) if state_box else ()))
        self._flags: np.ndarray | None = None

    def soft_flags(self) -> np.ndarray | None:
        return self._flags

    def rhs(self, x: np.ndarray, u: np.ndarray, t: float, stage: int) -> np.ndarray:
        """MF1 right-hand side ``(n, 3)`` at states ``(n, 3)`` and drives ``(n, 2)``."""
        keys = [x[i].tobytes() + u[i].tobytes() for i in range(x.shape[0])]
        order = list(dict.fromkeys(keys))
        first = [keys.index(k) for k in order]
        back = [order.index(k) for k in keys]
        xs, us = x[first], u[first]
        bad = _inadmissible(xs, us)
        if bad.any():
            i = first[_first(bad)]
            raise NodeStop(i, "inadmissible_state_or_input", f"state {x[i].tolist()}")
        rhs, rates, flags = ins.drift(self.model, xs, us, T_S)
        with np.errstate(invalid="ignore"):
            numeric = ~np.all(np.isfinite(rhs), axis=1) | np.any(rates < 0, axis=1)
        reasons = {name: flags[name] for name in ins.HARD_FLAGS}
        reasons["non_finite_or_negative_rate"] = numeric
        for name, mask in reasons.items():
            if mask.any():
                i = first[_first(mask)]
                raise NodeStop(i, name, f"state {x[i].tolist()}, drive {u[i].tolist()}")
        if stage == 1:
            cols = [flags[name] for name in ins.SOFT_FLAGS]
            if self.state_box:
                left = np.zeros(len(first), dtype=bool)
                violations = self.model.domain.violations(self.model.circuit, xs, us)
                for name, mask in violations.items():
                    if name.startswith("state:"):
                        left |= mask
                cols.append(left)
            self._flags = np.stack(cols, axis=1)[back]
        return rhs[back]


class LearnedNodes(_Nodes):
    """A learned field (MF1-MLP-TF, X1-MLP) with the eligibility guard at accepted states.

    Nothing is clipped and the run goes on; it is valid only before the first accepted state
    outside the physical box (rates in [0, 200] Hz, ``W`` in [0, 1000] pA). A non-finite
    state stops.
    """

    def __init__(self, model: learned.Model) -> None:
        self.model = model
        self.reset()

    def reset(self) -> None:
        """Forget the guard state (called at the start of every integrated segment)."""
        self._step = 0
        self._first: dict[str, Any] | None = None

    def rhs(self, x: np.ndarray, u: np.ndarray, t: float, stage: int) -> np.ndarray:
        return np.asarray(self.model.drift(x, u), dtype=float)

    def accept(self, x: np.ndarray, t: float) -> None:
        self._step += 1
        if not np.all(np.isfinite(x)):
            i = _first(~np.all(np.isfinite(x), axis=1))
            raise NodeStop(i, "nonfinite", f"state {x[i].tolist()}")
        if self._first is None:
            code, var = learned._codes(x, learned.TOLERANCE)
            bad = np.flatnonzero(code != -1)
            if bad.size:
                i = int(bad[0])
                self._first = {
                    "first_step": self._step,
                    "node": i,
                    "reason": learned.REASONS[int(code[i])],
                    "variable": learned.VARIABLES[int(var[i])],
                    "state": x[i].tolist(),
                }

    def guard_record(self, *, step_s: float) -> dict[str, Any]:
        """Guard outcome of the segment (``first_step`` is ``None`` when it stayed inside)."""
        if self._first is None:
            return {"first_step": None}
        return {**self._first, "time_from_segment_start_s": self._first["first_step"] * step_s}


def load_nodes(key: str, circuit: Circuit | None = None) -> Any:
    """The adapter of one frozen model (a key of :data:`MODELS`) for the nominal b10 circuit.

    ``cell`` and ``theta1`` read the same record: the cellular quadratic and the quadratic
    with theta_1's twenty threshold corrections. Nothing is fitted or changed.
    """
    if key not in MODELS:
        raise KeyError(f"unknown model {key!r}; known: {list(MODELS)}")
    circ = circuit or b10()
    path = data.path(MODELS[key]["checkpoint"])
    if key in ("cell", "theta1"):
        record = data.load_json(path)
        response = tf.load_response(record["base"], circ)
        if key == "theta1":
            response = response.shifted(
                {ct: np.asarray(record["correction_V"][ct], dtype=float) for ct in ("RS", "FS")}
            )
        return ClassicalNodes(response, circ)
    family = MODELS[key]["family"]
    if family == "classical":
        return ClassicalNodes(tf.load_response(path, circ), circ)
    if family == "learned":
        return LearnedNodes(learned.load_checkpoint(path))
    if key == "J":
        return InputLawNodes(jr.load_model(circ, path), state_box=True)
    return InputLawNodes(ins.load_model(key, circ, path))


# ---------------------------------------------------------------------------------------- #
# A prescribed outgoing rate
# ---------------------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SourceTrace:
    """A fixed outgoing excitatory rate (Hz) as one function of time for every receiver.

    ``nodes[k]`` is the rate at tick ``k * step_ticks`` (tick 0: the start of the
    preparation); ``right[k]`` and ``left[k]`` are the slopes (Hz/s) at the start and at the
    end of step ``k``. Between two stored times the value is the cubic Hermite interpolant, so
    receivers with any step read the same function. At or before tick 0 it is ``nodes[0]``.
    """

    step_ticks: int
    nodes: np.ndarray
    right: np.ndarray
    left: np.ndarray

    def __call__(self, tick: int) -> float:
        if tick <= 0:
            return float(self.nodes[0])
        k, r = divmod(int(tick), self.step_ticks)
        if r == 0:
            return float(self.nodes[k])
        s = r / self.step_ticks
        h = self.step_ticks / TICKS_PER_S
        y0, y1 = float(self.nodes[k]), float(self.nodes[k + 1])
        d0, d1 = float(self.right[k]), float(self.left[k])
        return (
            (2 * s**3 - 3 * s**2 + 1) * y0
            + (s**3 - 2 * s**2 + s) * h * d0
            + (-2 * s**3 + 3 * s**2) * y1
            + (s**3 - s**2) * h * d1
        )


def _source_trace(pieces: Sequence[Mapping[str, np.ndarray]], node: int, step_ticks: int):
    """Join the dense ``nu_E`` of consecutive segments at one node into a :class:`SourceTrace`."""
    nodes = [np.asarray(pieces[0]["nodes"])[:1, node]]
    nodes += [np.asarray(p["nodes"])[1:, node] for p in pieces]
    return SourceTrace(
        step_ticks=int(step_ticks),
        nodes=np.concatenate(nodes),
        right=np.concatenate([np.asarray(p["right"])[:, node] for p in pieces]),
        left=np.concatenate([np.asarray(p["left"])[:, node] for p in pieces]),
    )


# ---------------------------------------------------------------------------------------- #
# The delayed RK4 recursion
# ---------------------------------------------------------------------------------------- #


@dataclass
class Segment:
    """One integrated stretch of a grid (preparation, pulse or control)."""

    bins: np.ndarray  # (n_bins, n, 3) bin means (Hz, Hz, pA); NaN from the bin of a stop
    fine: np.ndarray  # (n_fine + 1, n) nu_E at the start and every ``fine_ticks`` after
    final_state: np.ndarray  # (n, 3)
    past_nodes: np.ndarray  # (m + 1, n) nu_E over the last delay, for a continuation
    past_mids: np.ndarray  # (m, n)
    dense: dict[str, np.ndarray] | None  # nu_E of every step: nodes, right, left
    delivered: np.ndarray | None  # prescribed source at the fine times
    record: dict[str, Any]


def constant_history(x0: np.ndarray, delay_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Delay history of nodes held at their start for ``t <= 0``: step ends and midpoints."""
    e = np.asarray(x0, dtype=float)[:, 0]
    return np.tile(e, (delay_steps + 1, 1)), np.tile(e, (delay_steps, 1))


def held_drive(drive: drives.Drive, n_steps: int, step_ticks: int) -> np.ndarray:
    """Drive held over each step ``(n_steps, 2)``: the drive at the step midpoints.

    Every 0.5 ms hold of a drive is a whole number of steps, so a step never straddles a
    change of the held value.
    """
    mid = (np.arange(n_steps) * step_ticks + step_ticks / 2) / TICKS_PER_S
    return np.asarray(drive.evaluate(mid), dtype=float)


def external_drive(
    background: np.ndarray, n: int, *, pulse: np.ndarray | None = None, node: int | None = None
) -> np.ndarray:
    """``(n_steps, n, 2)``: ``background`` at every node, ``pulse`` at ``node`` only."""
    out = np.repeat(np.asarray(background, dtype=float)[:, None, :], n, axis=1)
    if pulse is not None:
        out[:, int(node), :] = np.asarray(pulse, dtype=float)
    return out


def integrate(
    model: Any,
    x0: np.ndarray,
    *,
    adjacency: np.ndarray,
    gain: float,
    step_ticks: int,
    n_steps: int,
    start_tick: int,
    external: np.ndarray,
    past_nodes: np.ndarray,
    past_mids: np.ndarray,
    delay_ticks: int,
    bin_ticks: int = 160,
    fine_ticks: int = 16,
    source: tuple[int, SourceTrace] | None = None,
    keep_dense: bool = False,
) -> Segment:
    """Integrate identical nodes with delayed excitatory projections (fixed-step RK4).

    Parameters
    ----------
    model
        An adapter (:func:`load_nodes`): ``rhs(x, u, t, stage)`` returns ``(n, 3)`` (Hz/s,
        Hz/s, pA/s) for states ``(n, 3)`` (Hz, Hz, pA) and drives ``(n, 2)`` (Hz per external
        source) or raises :class:`NodeStop`; ``accept(x, t)`` checks an accepted state;
        ``soft_flags()`` returns the coverage flags of the last stage-1 evaluation or ``None``.
    x0
        Start states ``(n, 3)``.
    adjacency, gain
        The links and ``K_link / 400``; a zero gain never reads the delayed rates.
    step_ticks, n_steps, start_tick
        The step, the number of steps and the tick of the first step start (1 tick = 1/32 ms).
    external
        ``(n_steps, n, 2)``: the external drive held over each step (Hz per source).
    past_nodes, past_mids
        ``nu_E`` over the delay before ``start_tick``: ``(m + 1, n)`` step-end values (the
        last row is the start) and ``(m, n)`` midpoint values, ``m`` the delay in steps.
    delay_ticks, bin_ticks, fine_ticks
        The delay, the averaging bin and the sampling interval of ``fine``.
    source
        ``(node, trace)``: the rate every link leaving ``node`` carries instead of the node's
        own (the node itself still evolves freely).
    keep_dense
        Keep ``nu_E`` and its end slopes at every step (to build a :class:`SourceTrace`).

    Notes
    -----
    Per step ``Q += h x + h^2 (k1 + k2 + k3) / 6`` and ``x += h (k1 + 2 k2 + 2 k3 + k4) / 6``;
    the bin mean is ``Q / bin``, the exact average of the RK4 polynomial. The external drive
    is held over the step. The delay is a whole number of steps, so the delayed rate at a
    step end is a stored accepted state; at the half step it is the cubic Hermite value
    ``(y0 + y1) / 2 + h (k1 - k4) / 8`` of the stored step. Every delayed value precedes the
    step being computed, so the result does not depend on the order in which nodes are
    visited. The sum over neighbours is exactly rounded (``math.fsum``). A stop of any node
    ends the run of the whole grid; the bins completed before it are kept.
    """
    a = np.asarray(adjacency, dtype=bool)
    n = a.shape[0]
    # stores all connected neighbors
    neighbours = [np.flatnonzero(a[i]).tolist() for i in range(n)]
    if delay_ticks % step_ticks or bin_ticks % step_ticks or fine_ticks % step_ticks:
        raise ValueError("the delay, the bin and the sampling interval must be whole steps")
    if step_ticks % 2:
        raise ValueError("the half step must be a whole number of ticks")
    m = delay_ticks // step_ticks
    per_bin, per_fine = bin_ticks // step_ticks, fine_ticks // step_ticks
    if n_steps % per_bin:
        raise ValueError("the segment must be a whole number of bins")
    if past_nodes.shape != (m + 1, n) or past_mids.shape != (m, n):
        raise ValueError("the delay history does not match the delay and the grid")
    if external.shape != (n_steps, n, 2):
        raise ValueError("external must be (n_steps, n, 2)")
    h = step_ticks / TICKS_PER_S
    width = bin_ticks / TICKS_PER_S
    x = np.array(x0, dtype=float)
    if hasattr(model, "reset"):
        model.reset()
    nodes = np.empty((m + 1 + n_steps, n))
    mids = np.empty((m + n_steps, n))
    nodes[: m + 1], mids[:m] = past_nodes, past_mids
    right = np.empty((n_steps, n)) if keep_dense else None
    left = np.empty((n_steps, n)) if keep_dense else None
    n_bins = n_steps // per_bin
    bins = np.full((n_bins, n, 3), np.nan)
    fine = np.full((n_steps // per_fine + 1, n), np.nan)
    fine[0] = x[:, 0]
    delivered = np.full(n_steps // per_fine + 1, np.nan) if source is not None else None
    coupled = gain != 0.0
    src_node, src = source if source is not None else (None, None)
    integral = np.zeros((n, 3))
    u_range = np.array([[math.inf, -math.inf]] * n)
    x_min, x_max = x.copy(), x.copy()
    soft_names: tuple[str, ...] = tuple(getattr(model, "soft_names", ()))
    soft_steps = np.zeros((n, len(soft_names)), dtype=int)
    soft_first = np.full((n, len(soft_names)), -1, dtype=int)
    status, stop, done = "completed", None, 0

    def delayed(row: np.ndarray, tick: int) -> np.ndarray:
        if src is None:
            return row
        row = row.copy()
        row[src_node] = src(tick - delay_ticks)
        return row

    def sums(row: np.ndarray) -> np.ndarray:
        """At ever step k, it sums the delayed excitatory rates of all neighbors.
        """
        return np.array([math.fsum(row[j] for j in nb) for nb in neighbours])

    clock = time.perf_counter()
    tick = start_tick
    if delivered is not None:
        delivered[0] = src(tick - delay_ticks)
    c_end = sums(delayed(nodes[0], tick)) if coupled else None
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(n_steps):
            t = tick / TICKS_PER_S
            u1 = external[k].copy()
            u2, u4 = u1.copy(), u1.copy()
            if coupled:
                #
                c1 = c_end
                c2 = sums(delayed(mids[k], tick + step_ticks // 2))
                c_end = sums(delayed(nodes[k + 1], tick + step_ticks))
                u1[:, 0] += gain * c1 # step start: delayed state from node_k
                u2[:, 0] += gain * c2 # half-step: delayed midpoint rate
                u4[:, 0] += gain * c_end # step end: delayed state node[k+1]
            try:
                k1 = model.rhs(x, u1, t, 1)
                flags = model.soft_flags() if soft_names else None
                k2 = model.rhs(x + h / 2 * k1, u2, t + h / 2, 2)
                k3 = model.rhs(x + h / 2 * k2, u2, t + h / 2, 3)
                k4 = model.rhs(x + h * k3, u4, t + h, 4)
                x_new = x + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
                model.accept(x_new, t + h)
            except NodeStop as exc:
                status = "stopped"
                stop = {
                    "node": exc.node,
                    "reason": exc.reason,
                    "detail": exc.detail,
                    "step": k,
                    "time_s": t,
                    "valid_bins": k // per_bin,
                }
                break
            if flags is not None:
                on = np.asarray(flags, dtype=bool)
                soft_steps += on
                soft_first[on & (soft_first < 0)] = k
            integral += h * x + h * h * (k1 + k2 + k3) / 6.0
            mids[m + k] = 0.5 * (x[:, 0] + x_new[:, 0]) + h / 8.0 * (k1[:, 0] - k4[:, 0])
            if keep_dense:
                right[k], left[k] = k1[:, 0], k4[:, 0]
            u_range[:, 0] = np.minimum(u_range[:, 0], u1[:, 0])
            u_range[:, 1] = np.maximum(u_range[:, 1], u1[:, 0])
            x = x_new
            nodes[m + 1 + k] = x[:, 0]
            x_min, x_max = np.fmin(x_min, x), np.fmax(x_max, x)
            tick += step_ticks
            done = k + 1
            if done % per_fine == 0:
                fine[done // per_fine] = x[:, 0]
                if delivered is not None:
                    delivered[done // per_fine] = src(tick - delay_ticks)
            if done % per_bin == 0:
                bins[done // per_bin - 1] = integral / width
                integral = np.zeros((n, 3))
    guard = model.guard_record(step_s=h) if hasattr(model, "guard_record") else None
    valid_bins = done // per_bin
    if guard is not None and guard.get("first_step") is not None:
        valid_bins = min(valid_bins, int(guard["first_step"]) // per_bin)
    record = {
        "status": status,
        "stop": stop,
        "guard": guard,
        "valid": status == "completed" and (guard is None or guard.get("first_step") is None),
        "valid_bins": int(valid_bins),
        "n_bins": int(n_bins),
        "steps": int(done),
        "step_s": h,
        "start_s": start_tick / TICKS_PER_S,
        "u_e_range_hz": u_range.tolist(),
        "state_min": x_min.tolist(),
        "state_max": x_max.tolist(),
        "coverage": {
            name: {
                "time_outside_s": (soft_steps[:, j] * h).tolist(),
                "first_exit_s": [
                    None if f < 0 else (start_tick + int(f) * step_ticks) / TICKS_PER_S
                    for f in soft_first[:, j]
                ],
            }
            for j, name in enumerate(soft_names)
        },
        "wall_s": time.perf_counter() - clock,
    }
    end = m + 1 + done
    dense = None
    if keep_dense:
        dense = {"nodes": nodes[m:end].copy(), "right": right[:done], "left": left[:done]}
    return Segment(
        bins=bins,
        fine=fine,
        final_state=x,
        past_nodes=nodes[end - (m + 1) : end].copy(),
        past_mids=mids[end - 1 - m : end - 1].copy(),
        dense=dense,
        delivered=delivered,
        record=record,
    )


# ---------------------------------------------------------------------------------------- #
# One paired run: preparation, then pulse and control from the same prepared state
# ---------------------------------------------------------------------------------------- #


@dataclass
class Pair:
    """The pulse run and its matched no-pulse run of one model, strength and source mode."""

    key: str
    k_link: float
    source: str
    step_s: float
    sites: dict[str, int]
    prep: Segment
    pulse: Segment | None
    control: Segment | None
    #: prescribed source only: 5 ms bin means of the waveform every link leaving the
    #: stimulated corner carries, ``{"pulse": (n_bins,), "control": (n_bins,)}``
    broadcast: dict[str, np.ndarray] | None = None
    wall_s: float = 0.0
    segments: dict[str, Segment] = field(default_factory=dict, repr=False)

    @property
    def valid(self) -> bool:
        """True when the preparation and both branches completed inside the admissible box."""
        return len(self.segments) == 3 and all(s.record["valid"] for s in self.segments.values())

    @property
    def valid_until_s(self) -> float:
        """Forecast time up to which both branches are valid (0 when a branch is missing)."""
        if self.pulse is None or self.control is None:
            return 0.0
        return min(s.record["valid_bins"] for s in (self.pulse, self.control)) * BIN_S

    def rates(self, branch: str) -> np.ndarray:
        """``nu_E`` of one branch at the sites, ``(n_sites, n_bins)`` in Hz (5 ms bin means)."""
        seg = self.segments[branch]
        return seg.bins[:, list(self.sites.values()), 0].T.copy()

    def evoked(self) -> np.ndarray:
        """Pulse minus control at the sites, ``(n_sites, n_bins)`` in Hz."""
        return self.rates("pulse") - self.rates("control")

    def broadcast_evoked(self) -> np.ndarray | None:
        """Prescribed source: pulse minus control of the broadcast waveform, ``(n_bins,)``."""
        if self.broadcast is None:
            return None
        return self.broadcast["pulse"] - self.broadcast["control"]

    def time_outside_s(self) -> dict[str, dict[str, float]]:
        """Per segment and coverage flag: the longest time any node spent outside (s)."""
        return {
            name: {
                flag: float(max(c["time_outside_s"])) for flag, c in seg.record["coverage"].items()
            }
            for name, seg in self.segments.items()
        }


_SOURCES: dict[tuple, dict[str, Any]] = {}


def _step_ticks(step_s: float) -> int:
    ticks = round(step_s * TICKS_PER_S)
    if abs(ticks / TICKS_PER_S - step_s) > 1e-15 or ticks < 2:
        raise ValueError("the RK4 step must be a whole even number of 1/32 ms ticks")
    return ticks


def _bin_guard(model: Any, record: dict[str, Any], bins: np.ndarray) -> None:
    """Learned models: the 5 ms bin means are checked against the physical box as well."""
    if record.get("guard") is None:
        return
    flat = np.nan_to_num(bins.reshape(-1, 3), nan=0.0)
    code, _var = learned._codes(flat, learned.TOLERANCE)
    outside = np.flatnonzero((code != -1).reshape(bins.shape[0], -1).any(axis=1))
    record["bin_guard_first_bin"] = int(outside[0]) if outside.size else None
    if outside.size:
        record["valid"] = False
        record["valid_bins"] = min(record["valid_bins"], int(outside[0]))


def prescribed_source(
    pulse: drives.Drive = PULSE,
    *,
    start: Sequence[float] = START,
    prep_s: float = PREP_S,
    horizon_s: float = HORIZON_S,
) -> dict[str, Any]:
    """The prescribed source: the stimulated node of the isolated cellular quadratic.

    One uncoupled node of the cellular quadratic is prepared and run with and without the
    pulse at its published step; its ``nu_E`` at every step, with the step-end slopes, is the
    waveform every link leaving the stimulated corner carries in the prescribed-source
    control, whatever model occupies the grid. Returns the two traces (``"pulse"``,
    ``"control"``; time from the start of the preparation) and their 5 ms bin means over the
    forecast (``"bins"``). The result is cached for the session.
    """
    cache_key = (pulse, tuple(float(v) for v in start), float(prep_s), float(horizon_s))
    if cache_key not in _SOURCES:
        pair = run_pair(
            SOURCE_MODEL,
            0,
            adjacency=np.zeros((1, 1), dtype=bool),
            stimulated=0,
            sites={"corner": 0},
            pulse=pulse,
            start=start,
            prep_s=prep_s,
            horizon_s=horizon_s,
            keep_dense=True,
        )
        if not pair.valid:
            raise RuntimeError("the source run is not valid over its whole length")
        ticks = _step_ticks(pair.step_s)
        _SOURCES[cache_key] = {
            **{
                b: _source_trace([pair.prep.dense, pair.segments[b].dense], 0, ticks)
                for b in ("pulse", "control")
            },
            "bins": {b: pair.rates(b)[0] for b in ("pulse", "control")},
            "step_s": pair.step_s,
            "wall_s": pair.wall_s,
        }
    return _SOURCES[cache_key]


def run_pair(
    key: str,
    k_link: float,
    *,
    source: str = "free",
    nodes: Any | None = None,
    adjacency: np.ndarray | None = None,
    stimulated: int = SITES["corner"],
    sites: Mapping[str, int] | None = None,
    pulse: drives.Drive = PULSE,
    background: drives.Drive = CONTROL,
    start: Sequence[float] = START,
    step_s: float | None = None,
    prep_s: float = PREP_S,
    horizon_s: float = HORIZON_S,
    keep_dense: bool = False,
) -> Pair:
    """Integrate one case: the coupled preparation, then the pulse and the no-pulse run.

    Parameters
    ----------
    key
        A frozen model of :data:`MODELS` (or any label when ``nodes`` is given).
    k_link
        Afferents per link; the gain on a neighbour's delayed rate is ``k_link / 400``.
    source
        ``"free"``: every node sends its own rate. ``"prescribed"``: every link leaving the
        stimulated node carries the waveform of :func:`prescribed_source` (the node itself
        and the eight others evolve freely).
    nodes
        An adapter to use instead of ``load_nodes(key)`` (your own model: see
        :func:`integrate` for the interface).
    adjacency, stimulated, sites
        The graph (default :func:`neighbour_matrix`), the node that receives the pulse and
        the nodes that are read (default :data:`SITES`).
    pulse, background, start
        The drive of the stimulated node, the drive of every other node and of the no-pulse
        run (forecast time), and the start state of every node (Hz, Hz, pA).
    step_s
        RK4 step; default the model's published step.

    Returns
    -------
    Pair
        The three segments with their records (status, validity, time outside each
        calibration or training range, range of the drive) and the readable waveforms.

    Notes
    -----
    Both branches start from the identical prepared state and delay history. A stop during
    the preparation leaves no branch. Wall time on one laptop core: about 7 s for a learned
    model, 30 s for the TVBSim pair, about 2 min for the quadratic and neural transfer functions
    (four times more steps), C and G, and 5 to 6 min for J.
    """
    if source not in ("free", "prescribed"):
        raise ValueError("source must be 'free' or 'prescribed'")
    if not (math.isfinite(k_link) and k_link >= 0):
        raise ValueError("k_link must be a non-negative number of afferents")
    clock = time.perf_counter()
    a = neighbour_matrix() if adjacency is None else np.asarray(adjacency, dtype=bool)
    n = a.shape[0]
    sites = dict(SITES if sites is None else sites)
    model = load_nodes(key) if nodes is None else nodes
    step = float(MODELS[key]["step_s"] if step_s is None else step_s)
    step_ticks = _step_ticks(step)
    delay_ticks = round(DELAY_S * TICKS_PER_S)
    prep_ticks = round(prep_s * TICKS_PER_S)
    horizon_ticks = round(horizon_s * TICKS_PER_S)
    traces = (
        prescribed_source(pulse, start=start, prep_s=prep_s, horizon_s=horizon_s)
        if source == "prescribed"
        else None
    )
    shared = {
        "adjacency": a,
        "gain": k_link / K_EXT,
        "step_ticks": step_ticks,
        "delay_ticks": delay_ticks,
        "bin_ticks": round(BIN_S * TICKS_PER_S),
        "fine_ticks": round(FINE_S * TICKS_PER_S),
        "keep_dense": keep_dense,
    }
    x0 = np.tile(np.asarray(start, dtype=float), (n, 1))
    n_prep = prep_ticks // step_ticks
    past = constant_history(x0, delay_ticks // step_ticks)
    prep = integrate(
        model,
        x0,
        n_steps=n_prep,
        start_tick=0,
        external=external_drive(held_drive(background, n_prep, step_ticks), n),
        past_nodes=past[0],
        past_mids=past[1],
        source=(stimulated, traces["control"]) if traces else None,
        **shared,
    )
    segments = {"prep": prep}
    n_fc = horizon_ticks // step_ticks
    base = held_drive(background, n_fc, step_ticks)
    held = held_drive(pulse, n_fc, step_ticks)
    if prep.record["status"] == "completed":
        for branch in ("pulse", "control"):
            segments[branch] = integrate(
                model,
                prep.final_state,
                n_steps=n_fc,
                start_tick=prep_ticks,
                external=external_drive(
                    base, n, pulse=held if branch == "pulse" else None, node=stimulated
                ),
                past_nodes=prep.past_nodes,
                past_mids=prep.past_mids,
                source=(stimulated, traces[branch]) if traces else None,
                **shared,
            )
    for seg in segments.values():
        _bin_guard(model, seg.record, seg.bins)
    return Pair(
        key=key,
        k_link=k_link,
        source=source,
        step_s=step_ticks / TICKS_PER_S,
        sites=sites,
        prep=prep,
        pulse=segments.get("pulse"),
        control=segments.get("control"),
        broadcast=None if traces is None else {b: traces["bins"][b] for b in ("pulse", "control")},
        wall_s=time.perf_counter() - clock,
        segments=segments,
    )


# ---------------------------------------------------------------------------------------- #
# Readouts on 5 ms bins
# ---------------------------------------------------------------------------------------- #


def bin_centres(n_bins: int = 800) -> np.ndarray:
    """Centre times (s) of the 5 ms bins: bin ``b`` covers ``[5 b, 5 b + 5)`` ms."""
    return (np.arange(n_bins) + 0.5) * BIN_S


def _bins(window: Sequence[float]) -> tuple[int, int]:
    """``(first, stop)`` of the whole bins inside ``[lo, hi)``."""
    return round(float(window[0]) / BIN_S), round(float(window[1]) / BIN_S)


def window_mean(
    signal: np.ndarray, window: Sequence[float] = MEAN_WINDOW_S, valid_until_s: float = math.inf
) -> float | None:
    """Signed mean of a signal over the bins of ``window`` (``None`` when invalid there)."""
    i0, i1 = _bins(window)
    v = np.asarray(signal, dtype=float)[i0:i1]
    if valid_until_s < i1 * BIN_S or v.size != i1 - i0 or not np.all(np.isfinite(v)):
        return None
    return float(v.mean())


def area(
    signal: np.ndarray, window: Sequence[float] = PEAK_WINDOW_S, valid_until_s: float = math.inf
) -> float | None:
    """Signed area ``0.005 * sum(bins)`` of an evoked rate over ``window``.

    A rate in Hz integrated over seconds: net extra spikes per neuron.
    """
    i0, i1 = _bins(window)
    v = np.asarray(signal, dtype=float)[i0:i1]
    if valid_until_s < i1 * BIN_S or v.size != i1 - i0 or not np.all(np.isfinite(v)):
        return None
    return float(BIN_S * v.sum())


def peak(
    signal: np.ndarray, valid_until_s: float = math.inf, window: Sequence[float] = PEAK_WINDOW_S
) -> dict[str, Any]:
    """The 5 ms peak of one evoked rate: its largest bin in ``window`` and that bin's centre.

    The peak is unresolved (``resolved`` false, ``t_peak_s`` ``None``, ``why`` says which)
    when the pair is invalid before the end of the window, when the largest bin is below
    :data:`TOLERANCE_HZ`, or when it is the first or the last bin of the window. An
    unresolved peak keeps its amplitude.
    """
    i0, i1 = _bins(window)
    out: dict[str, Any] = {"peak_hz": None, "t_peak_s": None, "resolved": False, "why": None}
    v = np.asarray(signal, dtype=float)[i0:i1]
    if valid_until_s < i1 * BIN_S or v.size != i1 - i0 or not np.all(np.isfinite(v)):
        out["why"] = "invalid before the end of the peak window"
        return out
    j = int(np.argmax(v))
    out["peak_hz"] = float(v[j])
    if v[j] < TOLERANCE_HZ:
        out["why"] = "peak increment below the amplitude tolerance"
    elif j in (0, v.size - 1):
        out["why"] = "largest bin on a border of the peak window"
    else:
        out["resolved"] = True
        out["t_peak_s"] = float((i0 + j + 0.5) * BIN_S)
    return out


def ratio(numerator: Mapping[str, Any], denominator: Mapping[str, Any]) -> dict[str, Any]:
    """Ratio of two peak increments (records of :func:`peak`) with its flag.

    The ratio has no value when its denominator is below :data:`TOLERANCE_HZ` and is flagged
    unresolved when either peak is.
    """
    a, b = numerator["peak_hz"], denominator["peak_hz"]
    value = None if a is None or b is None or b < TOLERANCE_HZ else a / b
    return {"value": value, "resolved": bool(numerator["resolved"] and denominator["resolved"])}


def readouts(
    evoked: np.ndarray,
    valid_until_s: float = math.inf,
    *,
    broadcast: np.ndarray | None = None,
    sites: Sequence[str] = tuple(SITES),
) -> dict[str, Any]:
    """Readouts of one evoked response ``(3, n_bins)`` at the three sites.

    Per site: the peak record of :func:`peak`, ``primary_hz`` (the signed mean over
    :data:`MEAN_WINDOW_S`) and ``area`` (net extra spikes per neuron over
    :data:`PEAK_WINDOW_S`). ``first_ratio`` is centre over stimulated corner and
    ``second_ratio`` opposite corner over centre (ratios of peak increments). With
    ``broadcast`` (prescribed source: the evoked 5 ms bins of the waveform actually
    broadcast) the denominator of the first ratio is the peak of that waveform.
    """
    out: dict[str, Any] = {"sites": {}}
    for i, name in enumerate(sites):
        rec = peak(evoked[i], valid_until_s)
        rec["primary_hz"] = window_mean(evoked[i], MEAN_WINDOW_S, valid_until_s)
        rec["area"] = area(evoked[i], PEAK_WINDOW_S, valid_until_s)
        out["sites"][name] = rec
    s = out["sites"]
    if broadcast is None:
        out["first_ratio"] = {"of": "centre / stimulated corner", **ratio(s["centre"], s["corner"])}
    else:
        src = peak(broadcast)
        src["primary_hz"] = window_mean(broadcast)
        src["area"] = area(broadcast)
        out["broadcast"] = src
        out["first_ratio"] = {"of": "centre / broadcast waveform", **ratio(s["centre"], src)}
    out["second_ratio"] = {"of": "opposite corner / centre", **ratio(s["opposite"], s["centre"])}
    return out


def waveform_distance(
    a: np.ndarray, b: np.ndarray, window: Sequence[float] = PEAK_WINDOW_S
) -> dict[str, float | None]:
    """Largest pointwise difference of two evoked rates over ``window``, over their mean peak.

    Two source responses are called similar when ``relative`` is at most :data:`SIMILARITY`.
    """
    i0, i1 = _bins(window)
    d = (np.asarray(a, dtype=float) - np.asarray(b, dtype=float))[i0:i1]
    peak_a, peak_b = peak(a, window=window)["peak_hz"], peak(b, window=window)["peak_hz"]
    if peak_a is None or peak_b is None or not np.all(np.isfinite(d)) or d.size == 0:
        return {"max_abs_hz": None, "relative": None}
    mean_peak = 0.5 * (peak_a + peak_b)
    worst = float(np.abs(d).max())
    return {"max_abs_hz": worst, "relative": worst / mean_peak if mean_peak > 0 else None}


def stimulus_timing(pulse: drives.Drive = PULSE, horizon_s: float = HORIZON_S) -> dict[str, float]:
    """Operational onset and peak of the held pulse.

    The onset is the left edge of the first 0.5 ms sample whose increment over the background
    reaches 10 % of the largest increment; the peak time is the left edge of the largest
    sample.
    """
    n = round(horizon_s / FINE_S)
    held = pulse.evaluate((np.arange(n) + 0.5) * FINE_S)[:, 0]
    inc = held - CONTROL.evaluate(np.array([0.0]))[0, 0]
    top = float(inc.max())
    first = int(np.flatnonzero(inc >= 0.1 * top)[0])
    return {
        "peak_increment_hz": top,
        "peak_time_s": float(np.argmax(inc) * FINE_S),
        "onset_threshold_hz": 0.1 * top,
        "onset_time_s": float(first * FINE_S),
    }


def input_increment(pulse: drives.Drive = PULSE, horizon_s: float = HORIZON_S) -> np.ndarray:
    """The external pulse increment on the 5 ms bins, ``(n_bins,)`` in Hz.

    The bin means of the held pulse minus the background: the same reading of the input as
    the readouts take of a response.
    """
    n = round(horizon_s / FINE_S)
    t = (np.arange(n) + 0.5) * FINE_S
    inc = pulse.evaluate(t)[:, 0] - CONTROL.evaluate(t)[:, 0]
    return inc.reshape(round(horizon_s / BIN_S), -1).mean(axis=1)


def first_link_estimate(k_link: float, isolated: float, increment: float) -> float:
    """Centre-over-source ratio expected from an isolated node alone.

    One link multiplies the source's evoked rate by ``k_link / 400`` on the receiver's drive;
    an isolated node turns a drive increment into ``isolated / increment`` of evoked rate
    (the same readout of both signals at zero coupling). The estimate ignores the other seven
    inputs of the centre, the changed operating point and the shape of the delivered pulse.
    """
    return k_link / K_EXT * isolated / increment


# ---------------------------------------------------------------------------------------- #
# The retained runs of the laboratory study
# ---------------------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Bundle:
    """The retained branch waveforms (``data/coupled_grid/``) and their sidecar."""

    arrays: dict[str, np.ndarray]
    side: dict[str, Any]

    @property
    def runs(self) -> list[str]:
        """The twelve archived runs (the three MF1-MLP-TF initialisations separately)."""
        return list(self.side["axes"]["run"])

    def strengths(self, source: str = "free") -> list[int]:
        return [int(k) for k in self.arrays[f"k_link_{source}"]]

    def has(self, key: str, k_link: float, source: str = "free") -> bool:
        """True when the case of a run or of a displayed model is bundled."""
        known = key == "mlptf" or key in self.runs
        return known and source in ("free", "prescribed") and k_link in self.strengths(source)

    def members(self, key: str) -> list[str]:
        """The archived runs behind a displayed model (three for ``mlptf``, else one)."""
        return list(MLPTF_RUNS) if key == "mlptf" else [key]

    def branch(self, key: str, k_link: int, branch: str, source: str = "free") -> np.ndarray:
        """``nu_E`` of one branch (``"pulse"`` or ``"control"``), ``(3 sites, 800 bins)`` in Hz.

        ``key`` is an archived run or a displayed model. For ``"mlptf"`` the result is the
        arithmetic mean of the three archived waveforms, per site and bin: the three grids
        were run separately and their waveforms averaged before any readout.
        """
        j = self.strengths(source).index(int(k_link))
        stack = self.arrays[f"{source}_{branch}"]
        rows = [stack[self.runs.index(m), j] for m in self.members(key)]
        return rows[0].copy() if len(rows) == 1 else np.mean(rows, axis=0)

    def evoked(self, key: str, k_link: int, source: str = "free") -> np.ndarray:
        """Pulse minus control of a run or displayed model, ``(3, 800)`` in Hz."""
        return self.branch(key, k_link, "pulse", source) - self.branch(
            key, k_link, "control", source
        )

    def broadcast_evoked(self) -> np.ndarray:
        """Evoked 5 ms bins of the prescribed source waveform, ``(800,)`` in Hz."""
        return self.arrays["broadcast_pulse"] - self.arrays["broadcast_control"]

    def case(self, run: str, k_link: int, source: str = "free") -> dict[str, Any]:
        """The sidecar record of one archived case (provenance, validity, lab readout)."""
        return self.side["cases"][f"{run}/{source}/k{int(k_link):02d}"]

    def valid_until_s(self, key: str, k_link: int, source: str = "free") -> float:
        """Forecast time up to which every member run of the case is valid (both branches)."""
        bins = min(
            self.case(m, k_link, source)["valid_bins"][b]
            for m in self.members(key)
            for b in ("pulse", "control")
        )
        return math.inf if bins == self.arrays["free_pulse"].shape[-1] else bins * BIN_S


def load_bundle() -> Bundle:
    """Load the retained waveforms of the 132 cases and their sidecar."""
    return Bundle(
        data.load_npz(data.path(f"{BUNDLE}.npz")), data.load_json(data.path(f"{BUNDLE}.json"))
    )


def compare(pair: Pair, bundle: Bundle) -> dict[str, float] | None:
    """Largest differences (Hz) between a rerun and the retained run of the same case.

    For a run of the default design (grid, start, pulse, sites). Returns ``None`` when the
    case is not bundled or the rerun has no branches; otherwise the largest absolute
    difference of the 5 ms bins over the three sites for each branch and for the evoked rate
    and, with a prescribed source, for the broadcast waveform.
    """
    if pair.pulse is None or pair.control is None:
        return None
    if not bundle.has(pair.key, pair.k_link, pair.source) or pair.key == "mlptf":
        return None
    k = int(pair.k_link)
    out = {
        b: float(np.abs(pair.rates(b) - bundle.branch(pair.key, k, b, pair.source)).max())
        for b in ("pulse", "control")
    }
    out["evoked"] = float(np.abs(pair.evoked() - bundle.evoked(pair.key, k, pair.source)).max())
    if pair.broadcast is not None:
        out["broadcast"] = max(
            float(np.abs(pair.broadcast[b] - bundle.arrays[f"broadcast_{b}"]).max())
            for b in ("pulse", "control")
        )
    return out
