"""Fast checks of the network generator on a tiny circuit (a few hundred neurons, 0.3 s).

They cover what the retained 10,000-neuron simulations rely on: the three seed categories
stay separate, a run is a pure function of its seeds, the 5 ms observation (counts, rates,
``W``) equals a hand computation, the events reconstructed at chosen neurons equal a
brute-force count, and an isolated cell fed those events reproduces its neuron exactly.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sciml_mf1 import circuit as C
from sciml_mf1 import drives as D
from sciml_mf1 import network as N

pytest.importorskip("brian2")

T_END = 0.3
TINY = replace(C.b10(), n_exc=240, n_inh=60, p=0.2)
DRIVE = D.constant_drive(2.5, 0.2, name="tiny")  # u_E = 2.5 Hz, u_I = 0.2 Hz throughout
SEEDS = {"graph_seed": 7, "trial_seed": 11, "initializer_seed": 13}
RECORD = {"E": [0, 5, 17, 100], "I": [1, 2, 30]}


def run(**changes):
    return N.simulate(TINY, DRIVE, t_end=T_END, record_units=RECORD, **{**SEEDS, **changes})


@pytest.fixture(scope="module")
def reference():
    return run()


def test_named_streams_are_reproducible_and_separate():
    a = N.stream("stochastic", 5, "x").random(4)
    assert np.array_equal(a, N.stream("stochastic", 5, "x").random(4))
    assert not np.array_equal(a, N.stream("graph", 5, "x").random(4))  # other category
    assert not np.array_equal(a, N.stream("stochastic", 5, "y").random(4))  # other name
    assert not np.array_equal(a, N.stream("stochastic", 6, "x").random(4))  # other seed


def test_graph_is_a_function_of_the_graph_seed_only():
    g = N.realize_graph(TINY, 7, external=True)
    assert g.digest() == N.realize_graph(TINY, 7, external=True).digest()
    assert g.digest() != N.realize_graph(TINY, 8, external=True).digest()
    assert [p.name for p in g.pathways][:4] == ["E->E", "E->I", "I->E", "I->I"]
    for name in ("E->E", "I->I"):
        sources, targets = g.edges[name]
        assert not np.any(sources == targets)  # no self-edges
    sources, targets = g.edges["E->I"]
    assert np.all(np.diff(targets) >= 0)  # ordered by target, then source
    assert abs(sources.size / (240 * 60) - 0.2) < 0.02


def test_external_counts_are_a_function_of_the_trial_seed_and_drive():
    targets = {"E": np.array([3, 10, 200]), "I": np.array([0, 59])}
    everyone = {"E": np.arange(240), "I": np.arange(60)}
    some, d1 = N.external_target_counts(TINY, DRIVE, 11, targets, 600)
    full, d2 = N.external_target_counts(TINY, DRIVE, 11, everyone, 600)
    assert d1 == d2
    for p in ("E", "I"):
        for c in ("Ge", "Gi"):
            assert np.array_equal(some[p][c], full[p][c][targets[p]])
    # the mean count per tick is K u dt: 400 x 2.5 Hz x 0.1 ms = 0.1 per neuron and tick
    assert abs(full["E"]["Ge"].mean() - 0.1) < 0.005
    assert abs(full["E"]["Gi"].mean() - 100 * 0.2 * 1e-4) < 0.0005
    _, d3 = N.external_target_counts(TINY, DRIVE, 12, targets, 600)
    assert d3 != d1


def test_start_is_a_function_of_the_initializer_seed_only():
    a, b = N.initial_state(TINY, 13), N.initial_state(TINY, 13)
    assert a.digest() == b.digest() != N.initial_state(TINY, 14).digest()
    cell = TINY.RS
    assert np.all((a.v["E"] >= cell.EL) & (a.v["E"] < cell.VT))
    assert a.w["E"] == pytest.approx(82.41882862845229e-12) and a.w["I"] == 0.0
    # expected conductance of the prescribed mean state: Q tau K (nu + u)
    assert a.Ge["E"] == pytest.approx(1.5e-9 * 5e-3 * 400 * (1.6483765725690456 + 2.5))


def test_a_run_is_reproducible_and_seed_categories_do_not_leak(reference):
    again = run()
    assert np.array_equal(reference.spike_ticks, again.spike_ticks)
    assert np.array_equal(reference.spike_units, again.spike_units)
    assert np.array_equal(reference.w_mean["E"], again.w_mean["E"])
    other_trial = run(trial_seed=12)
    assert other_trial.graph.digest() == reference.graph.digest()
    assert other_trial.start.digest() == reference.start.digest()
    assert other_trial.external_digests != reference.external_digests
    assert not np.array_equal(other_trial.spike_ticks, reference.spike_ticks)
    other_graph = run(graph_seed=8)
    assert other_graph.external_digests == reference.external_digests  # same external input
    assert other_graph.start.digest() == reference.start.digest()
    assert other_graph.graph.digest() != reference.graph.digest()
    other_start = run(initializer_seed=14)
    assert other_start.external_digests == reference.external_digests
    assert other_start.graph.digest() == reference.graph.digest()
    assert other_start.start.digest() != reference.start.digest()


def test_observation_equals_a_hand_computation(reference):
    arrays = N.member_arrays(reference)
    n_bins = round(T_END / 0.005)
    for p, size in (("E", 240), ("I", 60)):
        ticks, _ = reference.population_spikes(p)
        by_hand = np.zeros(n_bins, dtype=int)
        for t in ticks:
            by_hand[int(t) // 50] += 1  # a spike on a bin edge belongs to the following bin
        assert np.array_equal(arrays[f"counts_{p}"], by_hand)
        column = 0 if p == "E" else 1
        assert np.allclose(arrays["bins"][:, column], by_hand / (size * 0.005), rtol=1e-13)
    w = reference.w_mean["E"]
    w_by_hand = np.array([w[k * 50 : (k + 1) * 50].mean() for k in range(n_bins)]) * 1e12
    assert np.allclose(arrays["bins"][:, 2], w_by_hand, rtol=1e-13)
    assert np.array_equal(arrays["w_edges_pA"], w[::50] * 1e12)
    assert arrays["counts_E"].sum() > 0 and arrays["counts_I"].sum() > 0
    # every external stream: delivered events per bin against K u dt N per bin
    per_bin = arrays["arrivals/external_exc->E/per_bin"]
    expected = arrays["arrivals/external_exc->E/expected_per_bin"]
    assert expected[0] == pytest.approx(400 * 2.5 * 0.005 * 240)
    assert abs(per_bin.sum() / expected.sum() - 1.0) < 0.02


def test_population_adaptation_follows_its_exact_one_step_balance(reference):
    # W[k+1] = W[k] (1 - dt / tau_w) + (b / N_E) x (E spikes labelled k)
    identity = N.adaptation_identity(reference)
    assert identity["max_abs_residual_spikes"] < 1e-6


def test_reconstructed_arrivals_equal_a_brute_force_count(reference):
    targets = {p: np.asarray(v) for p, v in RECORD.items()}
    arrivals = N.target_arrivals(reference, targets)
    assert arrivals["external_digests_equal"]
    for source, conductance in (("E", "Ge"), ("I", "Gi")):
        sources, edge_targets = reference.graph.edges[f"{source}->E"]
        ticks, units = reference.population_spikes(source)
        by_hand = np.zeros((targets["E"].size, reference.n_steps), dtype=int)
        for row, j in enumerate(targets["E"]):
            for s in sources[edge_targets == j]:
                for t in ticks[units == s]:
                    by_hand[row, t] += 1
        assert np.array_equal(arrivals["recurrent"]["E"][conductance], by_hand)
    # an event labelled t is first visible in the sample at t + dt (forward Euler decay)
    cell = TINY.RS
    ge = reference.unit_traces["Ge_E"]
    events = (
        arrivals["recurrent"]["E"]["Ge"].astype(float) + arrivals["external"]["E"]["Ge"]
    ) * cell.Q_e
    predicted = ge[:, :-1] * (1.0 - N.DT / cell.tau_e) + events[:, :-1]
    assert np.allclose(ge[:, 1:], predicted, rtol=1e-12, atol=1e-22)


def test_native_replay_reproduces_each_neuron_exactly(reference):
    targets = {p: np.asarray(v) for p, v in RECORD.items()}
    arrivals = N.target_arrivals(reference, targets)
    for p in ("E", "I"):
        cell = TINY.cell(N.CELL_TYPE[p])
        ticks, units = reference.population_spikes(p)
        network_ticks = [np.sort(ticks[units == j]) for j in targets[p]]
        got = N.replay_targets(
            cell,
            recurrent=arrivals["recurrent"][p],
            external=arrivals["external"][p],
            start=reference.start.of_targets(p, targets[p]),
            n_steps=reference.n_steps,
            record=("v", "w", "Ge", "Gi"),
        )
        assert sum(t.size for t in network_ticks) > 0
        for mine, theirs in zip(got["spike_ticks"], network_ticks, strict=True):
            assert np.array_equal(mine, theirs)
        for v in ("v", "w", "Ge", "Gi"):
            assert np.array_equal(got["state"][v], reference.unit_traces[f"{v}_{p}"])
        # the same replay started mid-run from the recorded state
        k0 = 1500
        last = np.array(
            [t[t < k0].max() - k0 if np.any(t < k0) else -(10**9) for t in network_ticks]
        )
        window = N.replay_targets(
            cell,
            recurrent={c: arrivals["recurrent"][p][c][:, k0:] for c in ("Ge", "Gi")},
            external={c: arrivals["external"][p][c][:, k0:] for c in ("Ge", "Gi")},
            start={v: reference.unit_traces[f"{v}_{p}"][:, k0] for v in ("v", "w", "Ge", "Gi")},
            n_steps=reference.n_steps - k0,
            last_spike_tick=last,
        )
        for mine, theirs in zip(window["spike_ticks"], network_ticks, strict=True):
            assert np.array_equal(mine + k0, theirs[theirs >= k0])


def test_held_adaptation_removes_the_spike_increment(reference):
    targets = np.asarray(RECORD["E"])
    arrivals = N.target_arrivals(reference, {"E": targets, "I": np.asarray(RECORD["I"])})
    held = np.full(targets.size, 20e-12)
    got = N.replay_targets(
        TINY.RS,
        recurrent=arrivals["recurrent"]["E"],
        external=arrivals["external"]["E"],
        start=reference.start.of_targets("E", targets),
        n_steps=reference.n_steps,
        held_w=held,
        record=("w",),
    )
    assert np.all(got["state"]["w"] == 20e-12)  # no decay, no increment at spikes
    assert sum(t.size for t in got["spike_ticks"]) > 0
