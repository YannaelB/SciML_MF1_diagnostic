r"""The spiking reference network: 8,000 RS and 2,000 FS AdEx neurons in Brian 2.

This is the generator of every network simulation of the paper (Methods, "Network and
reference simulations"). One *member* is one 10 s run: a 6 s preparation at ``u_E = 2.5 Hz``
followed by a 4 s history, for one connectivity (graph seed), one realization of the external
input (trial seed) and one set of starting voltages (initializer seed).

**Cells.** Adaptive exponential integrate-and-fire neurons (Brette and Gerstner, 2005) with
conductance-based exponential synapses:

.. math::

   C \dot V = g_L (E_L - V) + g_L \Delta_T e^{(V - V_T)/\Delta_T}
              + G_e (E_e - V) + G_i (E_i - V) - w, \qquad
   \tau_w \dot w = a (V - E_L) - w, \qquad
   \tau_s \dot G_s = -G_s .

A spike is emitted when ``V > V_cut``; then ``V = V_r``, ``w += b`` and the voltage is held
for the refractory period. Each incoming event adds ``Q_e`` or ``Q_i`` to the conductance.
The integration is forward Euler with a 0.1 ms step (Brian 2's ``heun`` method, which reduces
to forward Euler for these noise-free equations), on Brian 2's NumPy target.

**Connectivity** (graph seed). Directed Bernoulli graph: every ordered pair (source, target)
carries one edge with probability ``p = 0.05``, without self-edges, no delays.

**External input** (trial seed). Each neuron receives, from each external channel, an
independent Poisson count on every 0.1 ms tick, with mean ``K u(t) dt``: ``K`` is the expected
number of afferents (400 excitatory, 100 inhibitory) and ``u`` the known source rate (Hz) at the
tick's midpoint. A count ``n`` raises the conductance by ``Q n``.

**Start** (initializer seed). Voltages uniform on ``[E_L, V_T)``, conductances at their
expected value for a prescribed mean state, ``w = 82.42 pA`` for RS and 0 for FS. The 6 s
preparation lets the network forget this start.

**Three seed categories, never mixed.** The graph seed draws only the edges, the trial seed
only the external counts, the initializer seed only the starting voltages. Each draws from its
own named random stream, so adding a stream never changes another.

**Order inside one time step** (Brian 2's default schedule): the state at ``t`` is sampled;
the cells are integrated to ``t + dt``; spikes are detected and labelled ``t``; recurrent
events are delivered (one ``+= Q`` per event), then the external counts (``+= Q n``); spiking
cells are reset. An event labelled ``t`` is therefore first visible in the sample at
``t + dt``.

Besides :func:`simulate`, the module reconstructs the events that reached chosen neurons
(:func:`target_arrivals`) and replays them into isolated cells (:func:`replay_targets`). When
the reconstruction is complete, each isolated cell emits exactly the spikes of the same
neuron in the network; :func:`replay_targets` is the check of that statement and the engine
of the paper's replay experiments.

Brian 2 is imported only inside the functions that run a simulation, so everything else here
(graph, external counts, start, observation, arrival reconstruction) works without it.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sciml_mf1.circuit import PA, Cell, Circuit
from sciml_mf1.drives import Channel, Drive

DT = 1e-4  # integration step and external-input tick (s)
BIN_S = 0.005  # observation bin (s)
POPULATIONS = ("E", "I")
CELL_TYPE = {"E": "RS", "I": "FS"}
CHANNELS = ("external_exc", "external_inh")
#: conductance raised by each external channel
CHANNEL_CONDUCTANCE = {"external_exc": "Ge", "external_inh": "Gi"}
#: ticks drawn per block of external counts (the counts equal one draw per tick, in order)
BLOCK_TICKS = 200
#: The prescribed mean state behind the starting conductances and RS adaptation. It is the
#: declared start of the reference simulations (the same arrays for every circuit variant),
#: not an equilibrium: the 6 s preparation follows it.
START = {"nu_E_hz": 1.6483765725690456, "nu_I_hz": 9.661189977103582, "u_E_hz": 2.5,
         "u_I_hz": 0.0, "W_E_pA": 82.41882862845229, "W_I_pA": 0.0}  # fmt: skip

# ---------------------------------------------------------------------------------------- #
# Random streams: one named stream per seed category
# ---------------------------------------------------------------------------------------- #

_CATEGORY_KEY = {"graph": 0, "stochastic": 1, "ml": 2}


def stream(category: str, seed: int, name: str) -> np.random.Generator:
    """Random generator of the named stream ``name`` of one seed category.

    The stream depends only on the category, the seed value and the name (two 32-bit words
    of the name's SHA-256 extend the spawn key), so streams are independent of each other
    and of the order in which they are created.
    """
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    words = (int.from_bytes(digest[0:4], "little"), int.from_bytes(digest[4:8], "little"))
    sequence = np.random.SeedSequence(
        entropy=int(seed), spawn_key=(_CATEGORY_KEY[category], *words)
    )
    return np.random.default_rng(sequence)


# ---------------------------------------------------------------------------------------- #
# Connectivity (graph seed)
# ---------------------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Pathway:
    """One directed projection: recurrent (E or I source) or from an external pool."""

    name: str  # "<source>-><target>"
    kind: str  # "recurrent" | "external"
    source: str
    target: str
    synapse: str  # "excitatory" | "inhibitory"
    n_source: int
    n_target: int
    probability: float
    exclude_self: bool

    @property
    def conductance(self) -> str:
        return "Ge" if self.synapse == "excitatory" else "Gi"


@dataclass(frozen=True)
class Graph:
    """Realized edges of every pathway (local indices, ordered by target then source)."""

    pathways: tuple[Pathway, ...]
    edges: dict[str, tuple[np.ndarray, np.ndarray]]  # name -> (sources, targets), int32
    graph_seed: int

    def digest(self) -> str:
        """SHA-256 over every pathway's definition and edges: the connectivity's identity."""
        h = hashlib.sha256(b"1.0.0")  # version of the edge generator
        for p in self.pathways:
            definition = {
                "name": p.name, "kind": p.kind, "source": p.source, "target": p.target,
                "synapse": p.synapse, "conductance": p.conductance, "n_source": p.n_source,
                "n_target": p.n_target, "probability": p.probability,
                "exclude_self": p.exclude_self,
            }  # fmt: skip
            sources, targets = self.edges[p.name]
            h.update(json.dumps(definition, sort_keys=True).encode())
            h.update(np.ascontiguousarray(sources, dtype="<i4").tobytes())
            h.update(np.ascontiguousarray(targets, dtype="<i4").tobytes())
        return h.hexdigest()


def sizes(circuit: Circuit) -> dict[str, int]:
    return {"E": int(circuit.n_exc), "I": int(circuit.n_inh)}


def pathways(circuit: Circuit, *, external: bool = True) -> tuple[Pathway, ...]:
    """All pathways in their fixed order: E->E, E->I, I->E, I->I, then the external pools.

    The external pools (8,000 excitatory and 2,000 inhibitory sources, ``p = 0.05``) define
    the expected afferent numbers ``K = 400`` and ``100``. Their edges are part of the graph's
    identity (:meth:`Graph.digest`) but are not used by the simulation, where every neuron
    receives independent external counts at the expected ``K``.
    """
    n = sizes(circuit)
    kind = {"E": "excitatory", "I": "inhibitory"}
    out = [
        Pathway(f"{s}->{t}", "recurrent", s, t, kind[s], n[s], n[t], float(circuit.p), s == t)
        for s in POPULATIONS
        for t in POPULATIONS
    ]
    if external:
        pools = (("external_exc", "excitatory", n["E"]), ("external_inh", "inhibitory", n["I"]))
        out += [
            Pathway(f"{pool}->{t}", "external", pool, t, syn, size, n[t], float(circuit.p), False)
            for pool, syn, size in pools
            for t in POPULATIONS
        ]
    return tuple(out)


def bernoulli_edges(
    rng: np.random.Generator,
    n_source: int,
    n_target: int,
    probability: float,
    *,
    exclude_self: bool,
    block_draws: int = 4_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a directed Bernoulli graph: one uniform number per ordered pair.

    Pairs are visited target by target; a pair carries an edge when its draw is below
    ``probability``; self pairs are then removed. ``block_draws`` only bounds the memory.
    => recurrent in-degree varies from neuron to neuron, and each target receives
    about 400 E and 100 I recurrent inputs on average
    """
    rows = max(1, block_draws // n_source)
    sources, targets = [], []
    for start in range(0, n_target, rows): # blocks limit memory use
        stop = min(start + rows, n_target)
        edges = rng.random((stop - start, n_source)) < probability
        if exclude_self:
            local = np.arange(start, stop)
            edges[local - start, local] = False
        target_local, source = np.nonzero(edges)
        sources.append(source.astype(np.int32))
        targets.append((target_local + start).astype(np.int32))
    return np.concatenate(sources), np.concatenate(targets)


def realize_graph(circuit: Circuit, graph_seed: int, *, external: bool = False) -> Graph:
    """Draw the edges of every pathway from the graph seed (one named stream per pathway).

    ``external=True`` also draws the external pool edges, which are needed only to compute
    the full identity digest recorded with the retained simulations.
    """
    paths = pathways(circuit, external=external)
    edges = {}
    for p in paths:
        rng = stream("graph", graph_seed, f"graph-pathway:{p.name}")
        edges[p.name] = bernoulli_edges(
            rng, p.n_source, p.n_target, p.probability, exclude_self=p.exclude_self
        )
    return Graph(pathways=paths, edges=edges, graph_seed=int(graph_seed))


# ---------------------------------------------------------------------------------------- #
# External input (trial seed)
# ---------------------------------------------------------------------------------------- #


def tick_rates(drive: Drive, n_ticks: int, input_dt: float = DT) -> dict[str, np.ndarray]:
    """Source rate (Hz) of each external channel at the midpoint of every input tick."""
    values = drive.evaluate((np.arange(n_ticks) + 0.5) * input_dt)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("The external input is negative or non-finite on some tick.")
    return {c: np.ascontiguousarray(values[:, j]) for j, c in enumerate(CHANNELS)}


class ExternalArrivals:
    """Independent Poisson counts of every external channel to every neuron.

    For channel ``c`` and population ``P`` the count of neuron ``j`` on tick ``k`` is
    ``Poisson(K_c u_c(t_k) dt)``, drawn from the trial seed's stream
    ``"independent-arrivals:<channel>:<population>"`` in blocks of :data:`BLOCK_TICKS` ticks
    (tick-major), which is the same sequence as one draw per tick. The counts depend only
    on the trial seed, the drive and the tick, never on the network state.
    """

    def __init__(self, circuit: Circuit, drive: Drive, trial_seed: int, n_ticks: int) -> None:
        self.n_ticks = int(n_ticks)
        rates = tick_rates(drive, self.n_ticks)
        afferents = {"external_exc": circuit.k_e, "external_inh": circuit.k_i}
        n = sizes(circuit)
        self.streams: dict[tuple[str, str], dict[str, Any]] = {}
        for channel in CHANNELS:
            for population in POPULATIONS:
                cell = circuit.cell(CELL_TYPE[population])
                excitatory = channel == "external_exc"
                name = f"independent-arrivals:{channel}:{population}"
                self.streams[(channel, population)] = {
                    "rng": stream("stochastic", trial_seed, name),
                    "k": np.full(n[population], float(afferents[channel])),
                    "quantal": cell.Q_e if excitatory else cell.Q_i,
                    "conductance": CHANNEL_CONDUCTANCE[channel],
                    "rate": rates[channel] * DT,  # expected count per afferent and tick
                    "block": None,
                    "totals": np.zeros(self.n_ticks, dtype=np.int64),
                    "hash": hashlib.sha256(),
                }

    def _block(self, entry: dict[str, Any], tick: int) -> np.ndarray:
        """External input to the SNN."""
        stop = min(tick + BLOCK_TICKS, self.n_ticks)
        return entry["rng"].poisson(entry["rate"][tick:stop, None] * entry["k"][None, :])

    def apply(self, tick: int, state: Mapping[str, Mapping[str, np.ndarray]]) -> None:
        """Add the counts of ``tick`` to the conductances (``state[population][name]``)."""
        for (_, population), entry in self.streams.items():
            if tick % BLOCK_TICKS == 0:
                entry["block"] = self._block(entry, tick)
            counts = entry["block"][tick % BLOCK_TICKS]
            state[population][entry["conductance"]] += entry["quantal"] * counts
            entry["totals"][tick] = int(counts.sum())
            entry["hash"].update(np.ascontiguousarray(counts, dtype="<i4").tobytes())

    def summary(self) -> tuple[dict[str, str], dict[str, np.ndarray]]:
        """Digest of all counts per stream, and counts per 5 ms bin beside their expectation."""
        per_bin = round(BIN_S / DT)
        digests, arrays = {}, {}
        for (channel, population), entry in self.streams.items():
            name = f"{channel}->{population}"
            usable = (self.n_ticks // per_bin) * per_bin
            expected = (entry["rate"][: self.n_ticks] * entry["k"].sum())[:usable]
            digests[name] = entry["hash"].hexdigest()
            arrays[f"arrivals/{name}/per_bin"] = (
                entry["totals"][:usable].reshape(-1, per_bin).sum(axis=1)
            )
            arrays[f"arrivals/{name}/expected_per_bin"] = expected.reshape(-1, per_bin).sum(axis=1)
        return digests, arrays


def external_target_counts(
    circuit: Circuit,
    drive: Drive,
    trial_seed: int,
    targets: Mapping[str, np.ndarray],
    n_ticks: int,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, str]]:
    """Regenerate the external counts received by chosen neurons, without the network.

    Returns ``counts[population][conductance]`` as ``(targets, ticks)`` ``int16`` arrays and
    the SHA-256 of all counts of each stream, which must equal the digest recorded by the
    simulation that used the same trial seed and drive.
    """
    plan = ExternalArrivals(circuit, drive, trial_seed, n_ticks)
    counts: dict[str, dict[str, np.ndarray]] = {p: {} for p in POPULATIONS}
    digests = {}
    for (channel, population), entry in plan.streams.items():
        keep = []
        for tick in range(0, n_ticks, BLOCK_TICKS):
            block = plan._block(entry, tick)
            entry["hash"].update(np.ascontiguousarray(block, dtype="<i4").tobytes())
            keep.append(block[:, np.asarray(targets[population])].astype(np.int16))
        counts[population][entry["conductance"]] = np.ascontiguousarray(np.concatenate(keep).T)
        digests[f"{channel}->{population}"] = entry["hash"].hexdigest()
    return counts, digests


# ---------------------------------------------------------------------------------------- #
# The microscopic start (initializer seed)
# ---------------------------------------------------------------------------------------- #


@dataclass(frozen=True)
class InitialState:
    """State installed before the first step (SI): one voltage per neuron, uniform w, Ge, Gi."""

    v: dict[str, np.ndarray]
    w: dict[str, float]
    Ge: dict[str, float]
    Gi: dict[str, float]

    def digest(self) -> str:
        """SHA-256 of every installed value (the identity recorded with each simulation)."""
        h = hashlib.sha256(b"external-input-1.0.0")
        for p in sorted(self.v):
            h.update(np.ascontiguousarray(self.v[p], dtype="<f8").tobytes())
            h.update(np.array([self.w[p], self.Ge[p], self.Gi[p]], dtype="<f8").tobytes())
        return h.hexdigest()

    def of_targets(self, population: str, targets: np.ndarray) -> dict[str, np.ndarray]:
        """The installed start of chosen neurons, for an isolated replay."""
        n = np.asarray(targets).size
        return {
            "v": np.asarray(self.v[population], dtype=float)[np.asarray(targets)],
            "w": np.full(n, float(self.w[population])),
            "Ge": np.full(n, float(self.Ge[population])),
            "Gi": np.full(n, float(self.Gi[population])),
        }


def initial_state(circuit: Circuit, initializer_seed: int) -> InitialState:
    """Build the declared start: ``v ~ U[E_L, V_T)``, expected conductances, fixed ``w``.

    ``Ge = Q_e tau_e K_e (nu_E + u_E)`` and ``Gi = Q_i tau_i K_i (nu_I + u_I)`` at the
    prescribed mean state :data:`START`, with the circuit's own synaptic values (a transfer
    condition with another decay therefore starts from its own expected conductance).
    """
    n = sizes(circuit)
    v, w, ge, gi = {}, {}, {}, {}
    for population in POPULATIONS:
        cell = circuit.cell(CELL_TYPE[population])
        rng = stream("stochastic", initializer_seed, f"initial-voltage:{population}")
        v[population] = rng.uniform(cell.EL, cell.VT, n[population])
        w[population] = float(START["W_E_pA" if population == "E" else "W_I_pA"]) * PA
        ge[population] = float(
            cell.Q_e * cell.tau_e * circuit.k_e * (START["nu_E_hz"] + START["u_E_hz"])
        )
        gi[population] = float(
            cell.Q_i * cell.tau_i * circuit.k_i * (START["nu_I_hz"] + START["u_I_hz"])
        )
    return InitialState(v=v, w=w, Ge=ge, Gi=gi)


# ---------------------------------------------------------------------------------------- #
# Brian 2 cells
# ---------------------------------------------------------------------------------------- #

_VOLTAGE = (
    "dv/dt = (gL*(EL - v) + gL*Delta*exp((v - VT)/Delta)"
    " + Ge*(E_e - v) + Gi*(E_i - v) - w)/C : volt (unless refractory)"
)
_CONSTANTS = """dGe/dt = -Ge/tau_e : siemens
dGi/dt = -Gi/tau_i : siemens
C : farad (constant)
gL : siemens (constant)
EL : volt (constant)
Delta : volt (constant)
VT : volt (constant)
Vcut : volt (constant)
Vr : volt (constant)
tau_w : second (constant)
a : siemens (constant)
b : amp (constant)
tau_e : second (constant)
E_e : volt (constant)
tau_i : second (constant)
E_i : volt (constant)
"""
#: The native cell, and the same cell with ``w`` held constant (no ``dw/dt``, no ``w += b``).
ADEX_EQUATIONS = _VOLTAGE + "\ndw/dt = (a*(v - EL) - w)/tau_w : amp\n" + _CONSTANTS
HELD_W_EQUATIONS = _VOLTAGE + "\nw : amp (constant)\n" + _CONSTANTS
_FIELD_UNITS = {
    "C": "farad", "gL": "siemens", "EL": "volt", "Delta": "volt", "VT": "volt", "Vcut": "volt",
    "Vr": "volt", "tau_w": "second", "a": "siemens", "b": "amp", "tau_e": "second",
    "E_e": "volt", "tau_i": "second", "E_i": "volt",
}  # fmt: skip


@contextmanager
def numpy_target():
    """Run Brian 2 on its NumPy code-generation target, then restore the previous setting."""
    from brian2 import prefs

    previous = prefs["codegen.target"]
    prefs["codegen.target"] = "numpy"
    try:
        yield
    finally:
        prefs["codegen.target"] = previous


def adex_group(cell: Cell, n: int, *, clock: Any, name: str, held_w: Any = None) -> Any:
    """A Brian 2 ``NeuronGroup`` of ``n`` identical cells (cold start: v_init, no input).

    With ``held_w`` (A, one value or one per cell) the adaptation current is a constant of
    each cell: neither ``dw/dt`` nor the spike increment exists, and ``-w`` still enters the
    voltage equation. This is how a response is measured at a held adaptation.
    """
    import brian2

    group = brian2.NeuronGroup(
        n,
        ADEX_EQUATIONS if held_w is None else HELD_W_EQUATIONS,
        threshold="v > Vcut",
        reset="v = Vr; w += b" if held_w is None else "v = Vr",
        refractory=cell.refractory * brian2.second,
        method="heun",
        clock=clock,
        name=name,
    )
    for field_name, unit in _FIELD_UNITS.items():
        setattr(group, field_name, getattr(cell, field_name) * getattr(brian2, unit))
    group.v = cell.v_init * brian2.volt
    if held_w is None:
        group.w = cell.a * (cell.v_init - cell.EL) * brian2.amp
    else:
        group.w = np.broadcast_to(np.asarray(held_w, dtype=float), (n,)) * brian2.amp
    group.Ge = 0 * brian2.siemens
    group.Gi = 0 * brian2.siemens
    return group


# ---------------------------------------------------------------------------------------- #
# One member
# ---------------------------------------------------------------------------------------- #


@dataclass
class Run:
    """Raw evidence of one simulation.

    ``spike_ticks`` / ``spike_units`` list every spike (integration tick and neuron id, E
    first, I offset by ``N_E``), ordered by tick then id. ``w_mean`` is the mean adaptation
    current (A) of each population at the start of every step.
    """

    circuit: Circuit
    graph: Graph
    drive: Drive
    seeds: dict[str, int]
    n_steps: int
    spike_ticks: np.ndarray
    spike_units: np.ndarray
    w_mean: dict[str, np.ndarray]
    start: InitialState
    external_digests: dict[str, str]
    external_arrays: dict[str, np.ndarray]
    unit_traces: dict[str, np.ndarray] = field(default_factory=dict)
    timing_s: dict[str, float] = field(default_factory=dict)

    def population_spikes(self, population: str) -> tuple[np.ndarray, np.ndarray]:
        """Spike ticks and *local* neuron indices of one population (tick-major order)."""
        n_e = self.circuit.n_exc
        mask = self.spike_units < n_e if population == "E" else self.spike_units >= n_e
        offset = 0 if population == "E" else n_e
        return self.spike_ticks[mask], self.spike_units[mask] - offset


def simulate(
    circuit: Circuit,
    drive: Drive,
    *,
    graph_seed: int,
    trial_seed: int,
    initializer_seed: int,
    t_end: float = 10.0,
    graph: Graph | None = None,
    record_units: Mapping[str, Sequence[int]] | None = None,
    record_unit_variables: Sequence[str] = ("v", "w", "Ge", "Gi"),
    progress: bool = False,
) -> Run:
    """Simulate one member over ``[0, t_end)`` and return its raw evidence.

    Parameters
    ----------
    circuit, drive
        The circuit (:func:`sciml_mf1.circuit.b10` or a transfer condition) and the drive of
        the whole run in absolute time (:func:`sciml_mf1.drives.simulation_drive`).
    graph_seed, trial_seed, initializer_seed
        Connectivity, external-input realization and starting voltages (module docstring).
    graph
        A graph already realized for ``graph_seed`` (to avoid redrawing it for every trial).
    record_units
        Optional ``{population: local indices}`` whose ``record_unit_variables`` are sampled
        at the start of every step (``run.unit_traces["<variable>_<population>"]``,
        ``(units, steps)``, SI). Reads state only: spikes and random numbers are unchanged.

    A 10 s member takes one to two minutes and about 0.4 GB on one laptop core.
    """
    import brian2

    n_steps = round(t_end / DT)
    if abs(n_steps * DT - t_end) > 1e-9:
        raise ValueError("t_end must be a whole number of 0.1 ms steps.")
    clock_start = time.perf_counter()
    if graph is None:
        graph = realize_graph(circuit, graph_seed)
    if graph.graph_seed != int(graph_seed):
        raise ValueError("The graph was realized for another graph seed.")
    start = initial_state(circuit, initializer_seed)
    arrivals = ExternalArrivals(circuit, drive, trial_seed, n_steps)
    n = sizes(circuit)
    clock_built = time.perf_counter()
    with numpy_target():
        clock = brian2.Clock(dt=DT * brian2.second, name="network_clock*")
        groups = {
            p: adex_group(circuit.cell(CELL_TYPE[p]), n[p], clock=clock, name=f"neurons_{p}*")
            for p in POPULATIONS
        }
        for p, group in groups.items():
            group.variables["v"].set_value(np.asarray(start.v[p], dtype=float))
            for name in ("w", "Ge", "Gi"):
                group.variables[name].set_value(np.full(n[p], float(getattr(start, name)[p])))
        synapses = []
        for pathway in graph.pathways:
            sources, targets = graph.edges[pathway.name]
            if pathway.kind != "recurrent" or sources.size == 0:
                continue
            target_cell = circuit.cell(CELL_TYPE[pathway.target])
            quantal = target_cell.Q_e if pathway.synapse == "excitatory" else target_cell.Q_i
            synapse = brian2.Synapses(
                groups[pathway.source],
                groups[pathway.target],
                on_pre=f"{pathway.conductance}_post += quantal",
                namespace={"quantal": quantal * brian2.siemens},
                delay=0.0 * brian2.second,
                clock=clock,
                name=f"syn_{pathway.source}_to_{pathway.target}*",
            )
            synapse.connect(i=sources, j=targets)
            synapses.append(synapse)

        w_mean = {p: np.empty(n_steps) for p in POPULATIONS}
        counter = [0]

        def sample_mean_adaptation(t: Any) -> None:
            k = counter[0]
            for p, group in groups.items():
                w_mean[p][k] = group.variables["w"].get_value().mean()
            counter[0] = k + 1
            if progress and k % 10000 == 0:
                print(f"  t = {k * DT:5.1f} s", flush=True)

        # NetworkOperationis a python callback that Brian2 calls at a scheduled point (at the
        # start of every integration step, 0.1 ms).
        # Here, it samples the mean adaptation current of every population and increments a counter.
        # Then Brian2 integrates the cells, detects spikes, and delivers recurrent arrivals.
        sampler = brian2.NetworkOperation(
            sample_mean_adaptation, clock=clock, when="start", order=0, name="mean_w_sampler*"
        )
        conductances = {
            p: {name: g.variables[name].get_value() for name in ("Ge", "Gi")}
            for p, g in groups.items()
        }
        tick = [0]

        def apply_arrivals(t: Any) -> None:
            arrivals.apply(tick[0], conductances)
            tick[0] += 1

        # Recurrent events (order -1 in the "synapses" slot) are delivered before this
        # operation (order 0), as stated in the module docstring.
        driver = brian2.NetworkOperation(
            apply_arrivals, clock=clock, when="synapses", order=0, name="arrivals*"
        )
        spike_monitors = {p: brian2.SpikeMonitor(g, name=f"spikes_{p}*") for p, g in groups.items()}
        unit_monitors = {
            p: brian2.StateMonitor(
                groups[p],
                list(record_unit_variables),
                record=[int(j) for j in units],
                clock=clock,
                name=f"units_{p}*",
            )
            for p, units in (record_units or {}).items()
        }
        net = brian2.Network(
            *groups.values(),
            *synapses,
            driver,
            sampler,
            *spike_monitors.values(),
            *unit_monitors.values(),
        )
        clock_run = time.perf_counter()
        net.run(n_steps * DT * brian2.second, namespace={})
        clock_done = time.perf_counter()
        times, units = [], []
        for p, monitor in spike_monitors.items():
            times.append(np.asarray(monitor.t_, dtype=float))
            units.append(np.asarray(monitor.i, dtype=np.int64) + (0 if p == "E" else n["E"]))
        traces = {}
        for p, monitor in unit_monitors.items():
            traces[f"index_{p}"] = np.asarray(record_units[p], dtype=np.int64)
            for name in record_unit_variables:
                traces[f"{name}_{p}"] = np.asarray(getattr(monitor, f"{name}_"), dtype=float)
    if counter[0] != n_steps or tick[0] != n_steps:
        raise RuntimeError("The sampler or the arrival driver missed a step.")
    all_times, all_units = np.concatenate(times), np.concatenate(units)
    order = np.lexsort((all_units, all_times))
    ticks = np.rint(all_times[order] / DT).astype(np.int64)
    for p in POPULATIONS:
        if not np.all(np.isfinite(w_mean[p])):
            raise RuntimeError(f"Non-finite adaptation in population {p}; nothing is clipped.")
    digests, arrays = arrivals.summary()
    return Run(
        circuit=circuit,
        graph=graph,
        drive=drive,
        seeds={
            "graph": int(graph_seed),
            "trial": int(trial_seed),
            "initializer": int(initializer_seed),
        },
        n_steps=n_steps,
        spike_ticks=ticks,
        spike_units=all_units[order],
        w_mean=w_mean,
        start=start,
        external_digests=digests,
        external_arrays=arrays,
        unit_traces=traces,
        timing_s={
            "graph_and_start": clock_built - clock_start,
            "build": clock_run - clock_built,
            "run": clock_done - clock_run,
        },
    )


# ---------------------------------------------------------------------------------------- #
# Observation of a member: counts, rates and W on 5 ms bins
# ---------------------------------------------------------------------------------------- #


def member_arrays(run: Run) -> dict[str, np.ndarray]:
    """The retained arrays of one member, from its raw evidence.

    * ``counts_E`` / ``counts_I``: spikes per 5 ms bin (a spike on a bin edge belongs to the
      following bin);
    * ``bins``: ``(n_bins, 3)`` = E rate, I rate (``count / (N * bin)``, Hz) and the bin mean
      of the all-E mean adaptation current (pA; the 50 start-of-step samples of the bin);
    * ``w_edges_pA``: the all-E mean adaptation at every bin edge (start-of-step sample);
    * ``arrivals/<channel>-><population>/per_bin`` and ``expected_per_bin``: external events
      delivered per bin to the whole population, beside their expectation.

    We keep both the bin mean and the edge value of the all-E mean adaptation because the bin
    mean is used for scoring and the edge values to initialize the replay of chosen neurons
    at the preparation boundary of each bin. 
    """
    per_bin = round(BIN_S / DT)
    n_bins = run.n_steps // per_bin
    n = sizes(run.circuit)
    out: dict[str, np.ndarray] = {}
    rates = []
    for p in POPULATIONS:
        ticks, _ = run.population_spikes(p)
        inside = ticks[ticks < run.n_steps]
        counts = np.bincount(inside // per_bin, minlength=n_bins)[:n_bins]
        out[f"counts_{p}"] = counts.astype(np.int32)
        rates.append(counts / (n[p] * (per_bin * DT)))
    w = run.w_mean["E"]
    w_bins = w[: n_bins * per_bin].reshape(n_bins, per_bin).mean(axis=1) * 1e12
    out["bins"] = np.column_stack([rates[0], rates[1], w_bins])
    edges = np.arange(0, n_bins + 1) * per_bin
    out["w_edges_pA"] = w[edges[edges < w.size]] * 1e12
    out.update(run.external_arrays)
    return out


def adaptation_identity(run: Run) -> dict[str, float]:
    """Check the exact one-step balance of the all-E mean adaptation.

    Forward Euler gives ``W[k+1] = W[k] (1 - dt / tau_w) + (b / N_E) * (E spikes labelled k)``.
    The residual is returned in units of one spike's increment ``b / N_E`` (not defined when
    ``b = 0``; the absolute residual in A is always returned).
    """
    cell, n_e = run.circuit.RS, run.circuit.n_exc
    ticks, _ = run.population_spikes("E")
    spikes = np.bincount(ticks[ticks < run.n_steps], minlength=run.n_steps)
    w = run.w_mean["E"]
    predicted = w[:-1] * (1.0 - DT / cell.tau_w) + (cell.b / n_e) * spikes[:-1]
    residual = np.abs(w[1:] - predicted).max()
    unit = cell.b / n_e
    return {
        "max_abs_residual_A": float(residual),
        "max_abs_residual_spikes": float(residual / unit) if unit > 0 else float("nan"),
    }


# ---------------------------------------------------------------------------------------- #
# The events that reached chosen neurons, and their replay into isolated cells
# ---------------------------------------------------------------------------------------- #


def recurrent_target_counts(
    run: Run, population: str, targets: np.ndarray
) -> dict[str, np.ndarray]:
    """Recurrent events delivered to chosen neurons: ``{"Ge", "Gi"}`` ``(targets, ticks)``.

    One event per incoming edge per spike of its source, labelled by the spike's tick (zero
    delay). Excitatory sources raise ``Ge``, inhibitory sources ``Gi``. Counts keep their
    multiplicity; they are reconstructed from the run's spikes and its graph.
    """
    targets = np.asarray(targets, dtype=np.int64)
    position = np.full(sizes(run.circuit)[population], -1, dtype=np.int64)
    position[targets] = np.arange(targets.size)
    out = {}
    for pathway in run.graph.pathways:
        if pathway.kind != "recurrent" or pathway.target != population:
            continue
        sources, edge_targets = run.graph.edges[pathway.name]
        keep = position[edge_targets] >= 0
        edge_sources, rows = sources[keep].astype(np.int64), position[edge_targets[keep]]
        ticks, units = run.population_spikes(pathway.source)
        inside = ticks < run.n_steps
        ticks, units = ticks[inside], units[inside]
        order = np.argsort(units, kind="stable")  # spikes grouped by source neuron
        by_unit, tick_by_unit = units[order], ticks[order]
        first = np.searchsorted(by_unit, edge_sources, side="left")
        n = np.searchsorted(by_unit, edge_sources, side="right") - first
        index = np.repeat(first, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
        flat = np.bincount(
            np.repeat(rows, n) * run.n_steps + tick_by_unit[index],
            minlength=targets.size * run.n_steps,
        )
        if flat.size and flat.max() > np.iinfo(np.int16).max:
            raise ValueError("An arrival count does not fit in int16.")
        out[pathway.conductance] = flat.astype(np.int16).reshape(targets.size, run.n_steps)
    return out


def target_arrivals(run: Run, targets: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    """Every event delivered to the chosen neurons during ``run``.

    Returns ``{"recurrent": {population: {"Ge", "Gi"}}, "external": {...}}`` with
    ``(targets, ticks)`` ``int16`` counts per 0.1 ms tick, and ``"external_digests_equal"``:
    whether the regenerated external counts of the whole population have the digests the
    simulation recorded (they must).
    """
    chosen = {p: np.asarray(targets[p], dtype=np.int64) for p in targets}
    external, digests = external_target_counts(
        run.circuit, run.drive, run.seeds["trial"], chosen, run.n_steps
    )
    return {
        "targets": chosen,
        "recurrent": {p: recurrent_target_counts(run, p, chosen[p]) for p in chosen},
        "external": {p: external[p] for p in chosen},
        "external_digests_equal": digests == run.external_digests,
    }


def replay_targets(
    cell: Cell,
    *,
    recurrent: Mapping[str, np.ndarray],
    external: Mapping[str, np.ndarray],
    start: Mapping[str, np.ndarray],
    n_steps: int,
    held_w: np.ndarray | None = None,
    record: Sequence[str] = (),
    last_spike_tick: np.ndarray | None = None,
) -> dict[str, Any]:
    """Replay recorded events into isolated cells with the network's own arithmetic.

    Cell ``j`` receives row ``j`` of the ``(cells, ticks)`` count arrays: on each tick the
    recurrent events as single additions (``+= Q`` once per event) and then the external
    count as ``+= Q n``, in the ``synapses`` slot of the step, exactly as in
    :func:`simulate`. ``start`` holds the ``v``, ``Ge``, ``Gi`` (and ``w`` for a native cell)
    of each cell at the first tick.

    With the recorded events of a neuron and its state at the first tick, the native cell
    reproduces that neuron's spikes tick for tick ("native replay"). A replay may start at
    ``t = 0`` from the installed start, or at any later tick from the recorded state; in the
    second case ``last_spike_tick`` gives each cell's last spike before the window, in ticks
    relative to its start (negative), so that a cell still refractory stays so.

    ``held_w`` (A per cell) instead holds the adaptation current, the intervention used to
    measure a response at a fixed ``W``; ``recurrent`` may be all zeros and ``external`` any
    count array (for example independent Poisson counts) to replay a different input law.

    Returns ``{"spike_ticks": [array per cell], "state": {variable: (cells, steps)}}``; spike
    ticks are relative to the first tick of the replay.
    """
    import brian2

    n = np.asarray(start["v"]).size
    rows = {
        kind: {c: np.ascontiguousarray(np.asarray(counts[c])[:, :n_steps].T) for c in ("Ge", "Gi")}
        for kind, counts in (("recurrent", recurrent), ("external", external))
    }
    quantal = {"Ge": cell.Q_e, "Gi": cell.Q_i}
    step = [0]
    with numpy_target():
        clock = brian2.Clock(dt=DT * brian2.second, name="probe_clock*")
        group = adex_group(cell, n, clock=clock, name="probes*", held_w=held_w)
        for name, values in start.items():
            if name == "w" and held_w is not None:
                continue
            group.variables[name].set_value(np.broadcast_to(np.asarray(values, float), (n,)))
        if last_spike_tick is not None:
            last = np.asarray(last_spike_tick, dtype=float) * DT
            spiked = last > -1e3  # cells without an earlier spike keep Brian 2's default
            group.variables["lastspike"].set_value(
                np.where(spiked, last, group.variables["lastspike"].get_value())
            )
        state = {c: group.variables[c].get_value() for c in ("Ge", "Gi")}

        def drive(t: Any) -> None:
            k = step[0]
            for c in ("Ge", "Gi"):
                events = rows["recurrent"][c][k]
                for r in range(int(events.max(initial=0))):
                    state[c][events > r] += quantal[c]  # one += Q per recurrent event
            for c in ("Ge", "Gi"):
                state[c] += quantal[c] * rows["external"][c][k]
            step[0] = k + 1

        driver = brian2.NetworkOperation(drive, clock=clock, when="synapses", order=0)
        monitor = brian2.SpikeMonitor(group, name="probe_spikes*")
        objects = [group, driver, monitor]
        recorder = None
        if record:
            recorder = brian2.StateMonitor(
                group, list(record), record=True, clock=clock, name="probe_state*"
            )
            objects.append(recorder)
        brian2.Network(*objects).run(n_steps * DT * brian2.second, namespace={})
        ticks = np.rint(np.asarray(monitor.t_, dtype=float) / DT).astype(np.int64)
        units = np.asarray(monitor.i, dtype=np.int64)
        recorded = (
            {v: np.asarray(getattr(recorder, f"{v}_"), dtype=float) for v in record}
            if recorder is not None
            else {}
        )
    if step[0] != n_steps:
        raise RuntimeError("The replay driver missed a step.")
    return {
        "spike_ticks": [np.sort(ticks[units == j]) for j in range(n)],
        "state": recorded,
    }


def window_rates(spike_ticks: Sequence[np.ndarray], lo: int, hi: int) -> np.ndarray:
    """Spike rate (Hz) of each cell over the ticks ``[lo, hi)``."""
    counts = [np.count_nonzero((t >= lo) & (t < hi)) for t in spike_ticks]
    return np.array(counts) / ((hi - lo) * DT)


# ---------------------------------------------------------------------------------------- #
# Named drives and target panels of the retained replay parents (graphs 51 and 52)
# ---------------------------------------------------------------------------------------- #


def replay_parent_drive(case: str) -> Drive:
    """Drive of a replay parent: the 6 s preparation, then the ``constant`` or ``gaussian`` case.

    ``constant`` continues ``u_E = 2.5 Hz``; ``gaussian`` adds an asymmetric Gaussian of
    5 Hz peaking 2 s after the 6 s edge (10 ms rise, 200 ms decay), sampled and held at
    0.5 ms. ``u_I = 0`` in both.
    """
    inhibition = Channel("external_inh", "constant", baseline=0.0)
    if case == "constant":
        excitation = Channel("external_exc", "constant", baseline=2.5, hold_s=0.0005)
    elif case == "gaussian":
        excitation = Channel(
            "external_exc", "asymmetric_gaussian", baseline=2.5, amplitude=5.0, t_on=2.0 + 6.0,
            sigma_before=0.01, sigma_after=0.2, hold_s=0.0005,
        )  # fmt: skip
    else:
        raise ValueError(f"unknown replay-parent case {case!r}")
    return Drive(f"{case}@+6s", (excitation, inhibition))


def replay_targets_of(circuit: Circuit, graph_seed: int, per_population: int = 64):
    """The sampled neurons of a replay graph: 64 E and 64 I, drawn without replacement.

    Drawn from the declared stream ``"reb-targets:g<graph>:<population>"`` of seed 95001,
    independently of any activity; the same neurons for every member of the graph.
    """
    n = sizes(circuit)
    return {
        p: stream("stochastic", 95001, f"reb-targets:g{int(graph_seed)}:{p}")
        .choice(n[p], size=per_population, replace=False)
        .astype(np.int64)
        for p in POPULATIONS
    }
