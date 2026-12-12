"""Coupled grid (notebook 07): bundled waveforms, readouts, the delayed integrator."""

from __future__ import annotations

import hashlib
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sciml_mf1 import coupled_grid as cg  # noqa: E402
from sciml_mf1 import data, drives  # noqa: E402

PCT = 100.0
MHZ = 1.0e3


@pytest.fixture(scope="module")
def bundle():
    return cg.load_bundle()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(bundle, key, k_link, source="free"):
    """Readouts of one run or displayed model from the bundled waveforms."""
    return cg.readouts(
        bundle.evoked(key, k_link, source),
        bundle.valid_until_s(key, k_link, source),
        broadcast=bundle.broadcast_evoked() if source == "prescribed" else None,
    )


# ---------------------------------------------------------------------------------------- #
# Design
# ---------------------------------------------------------------------------------------- #


def test_graph(bundle):
    a = cg.neighbour_matrix(3, 3)
    report = bundle.side["design"]["grid"]["report"]
    assert a.shape == (9, 9) and a.dtype == bool
    assert np.array_equal(a, a.T) and not a.diagonal().any()
    assert a.sum() // 2 == report["undirected_edges"] == 20
    assert a.sum(axis=1).tolist() == report["degree_per_node"] == [3, 5, 3, 5, 8, 5, 3, 5, 3]
    walks = a.astype(int)
    corner, centre, opposite = (cg.SITES[s] for s in ("corner", "centre", "opposite"))
    two, three = walks @ walks, walks @ walks @ walks
    assert (walks[corner, centre], two[corner, centre]) == (1, 2)
    assert (walks[corner, opposite], two[corner, opposite], three[corner, opposite]) == (0, 1, 6)
    assert cg.neighbour_matrix(1, 2).tolist() == [[False, True], [True, False]]


def test_design_constants_match_the_record(bundle):
    side = bundle.side
    design = side["design"]
    assert design["coupling"]["k_ext"] == cg.K_EXT
    assert design["coupling"]["delay_s"] == cg.DELAY_S
    assert tuple(design["start"]["x1"]) == cg.START
    assert design["preparation"]["duration_s"] == cg.PREP_S
    assert design["forecast"] == {"horizon_s": cg.HORIZON_S, "bin_s": cg.BIN_S, "fine_s": cg.FINE_S}
    assert tuple(side["readout"]["primary_window_s"]) == cg.MEAN_WINDOW_S
    assert tuple(side["readout"]["peak_window_s"]) == cg.PEAK_WINDOW_S
    assert side["readout"]["tolerance_hz"] == cg.TOLERANCE_HZ
    assert side["waveform_criterion"]["threshold"] == cg.SIMILARITY
    assert side["axes"]["site_node"] == cg.SITES
    assert side["displayed_models"]["order"] == list(cg.DISPLAYED)
    assert side["displayed_models"]["mlptf"]["runs"] == list(cg.MLPTF_RUNS)
    assert list(side["models"]) == list(cg.MODELS)
    for key, spec in cg.MODELS.items():
        assert side["models"][key]["step_s"] == spec["step_s"]
        assert spec["checkpoint"] in side["models"][key]["checkpoint"]


def test_held_pulse_is_the_recorded_one(bundle):
    held = cg.held_drive(cg.PULSE, 8000, 16)  # 4 s of 0.5 ms holds
    want = bundle.side["design"]["stimulus"]["held_values"]
    assert hashlib.sha256(np.ascontiguousarray(held).tobytes()).hexdigest() == want["sha256"]
    assert float(held[:, 0].max()) == want["peak_hz"] == 7.5
    assert float(np.argmax(held[:, 0]) * cg.FINE_S) == want["peak_time_s"] == 2.0
    first = np.flatnonzero(held[:, 0] != held[0, 0])[0]
    assert float(first * cg.FINE_S) == want["first_change_s"]
    assert cg.held_drive(cg.CONTROL, 1, 16)[0].tolist() == want["control_hz"]
    for step_ticks, per_hold in ((16, 1), (4, 4)):  # both published steps read the same holds
        fine = cg.held_drive(cg.PULSE, 8000 * per_hold, step_ticks)
        assert np.array_equal(fine.reshape(8000, per_hold, 2)[:, 0], held)
        assert np.array_equal(fine.reshape(8000, per_hold, 2)[:, -1], held)
    timing, recorded = cg.stimulus_timing(), bundle.side["stimulus_timing"]
    for name in ("peak_increment_hz", "peak_time_s", "onset_time_s", "onset_threshold_hz"):
        assert timing[name] == pytest.approx(recorded[name], abs=1e-12)
    assert timing["onset_time_s"] == pytest.approx(1.979)
    inc = cg.input_increment()
    assert inc.shape == (800,)
    assert cg.peak(inc)["peak_hz"] == pytest.approx(4.9996, abs=5e-5)
    assert cg.window_mean(inc) == pytest.approx(4.8007, abs=5e-5)
    assert cg.area(inc) == pytest.approx(1.3154, abs=5e-5)


# ---------------------------------------------------------------------------------------- #
# The bundle
# ---------------------------------------------------------------------------------------- #


def test_bundle_inventory(bundle):
    arrays, side = bundle.arrays, bundle.side
    assert bundle.runs == list(cg.MODELS) and len(bundle.runs) == 12
    assert bundle.strengths("free") == [0, 4, 8, 16, 24, 32]
    assert bundle.strengths("prescribed") == [4, 8, 16, 24, 32]
    shapes = {
        "free_pulse": (12, 6, 3, 800),
        "free_control": (12, 6, 3, 800),
        "prescribed_pulse": (12, 5, 3, 800),
        "prescribed_control": (12, 5, 3, 800),
        "broadcast_pulse": (800,),
        "broadcast_control": (800,),
    }
    for name, shape in shapes.items():
        assert arrays[name].shape == shape and arrays[name].dtype == np.float64, name
        assert np.all(np.isfinite(arrays[name])), name
    assert len(side["cases"]) == 132
    for run, source in itertools.product(bundle.runs, ("free", "prescribed")):
        for k in bundle.strengths(source):
            case = bundle.case(run, k, source)
            assert (case["run"], case["source"], case["k_link"]) == (run, source, k)
            assert case["step_s"] == cg.MODELS[run]["step_s"]
            assert case["valid_bins"] == {"prep": 1200, "pulse": 800, "control": 800}
            assert all(case["valid"].values()) and case["failure"] is None
            assert case["lab_bundle"] == ("v2" if k in (24, 32) else "v1")
            assert case["range_check"] in ("strict", "counted", "unknown", "guard")
    # the two strengths screened later come from the second lab bundle, in continuation
    assert side["screened_k_link"] == [24, 32]
    assert all(c["tree"] == "continuation" for c in side["cases"].values() if c["k_link"] > 16)
    reruns = [
        name
        for name, c in side["cases"].items()
        if c["lab_bundle"] == "v1" and c["tree"] == "continuation"
    ]
    assert sorted(reruns) == ["J/free/k16", "J/prescribed/k16"]


def test_checkpoints_are_the_recorded_files(bundle):
    for key, record in bundle.side["models"].items():
        for rel, digest in zip(record["checkpoint"], record["checkpoint_sha256"], strict=True):
            assert _sha256(data.path(rel)) == digest, (key, rel)


def test_branches_are_matched_and_causal(bundle):
    """Pulse and control share their past; a response cannot precede the 5 ms link delay."""
    changes = bundle.side["design"]["stimulus"]["held_values"]["first_change_s"]
    first = int(changes / cg.BIN_S)  # the bin in which the held pulse first leaves 2.5 Hz
    assert (changes, first) == (1.9135, 382)
    per_delay = round(cg.DELAY_S / cg.BIN_S)
    for source in ("free", "prescribed"):
        evoked = bundle.arrays[f"{source}_pulse"] - bundle.arrays[f"{source}_control"]
        assert not evoked[:, :, 0, :first].any()  # stimulated corner: before the pulse moves
        assert not evoked[:, :, 1, : first + per_delay].any()  # centre: one link
        assert not evoked[:, :, 2, : first + 2 * per_delay].any()  # opposite corner: two links
    free = bundle.arrays["free_pulse"] - bundle.arrays["free_control"]
    assert not free[:, 0, 1:].any()  # no link, no response away from the stimulated node
    # the opposite corner is the mirror image of the stimulated corner in the no-pulse run
    assert np.allclose(
        bundle.arrays["free_control"][:, :, 0],
        bundle.arrays["free_control"][:, :, 2],
        rtol=0,
        atol=1e-9,
    )


def test_broadcast_waveform_is_the_isolated_cellular_quadratic(bundle):
    cell = bundle.runs.index(cg.SOURCE_MODEL)
    for branch in ("pulse", "control"):
        own = bundle.arrays[f"free_{branch}"][cell, 0, 0]
        assert np.array_equal(bundle.arrays[f"broadcast_{branch}"], own)
    got = cg.peak(bundle.broadcast_evoked())
    want = bundle.side["lab_broadcast_readout"]
    assert got["peak_hz"] == pytest.approx(want["peak_hz"], abs=1e-12)
    assert (got["t_peak_s"], got["resolved"]) == (want["t_peak_s"], want["resolved"])
    assert cg.window_mean(bundle.broadcast_evoked()) == pytest.approx(want["primary_hz"], abs=1e-12)


# ---------------------------------------------------------------------------------------- #
# Readouts
# ---------------------------------------------------------------------------------------- #


def test_readouts_match_the_recorded_ones(bundle):
    """Every archived case: amplitudes, times, flags and ratios the lab notebook recorded."""
    n = 0
    for run, source in itertools.product(bundle.runs, ("free", "prescribed")):
        for k in bundle.strengths(source):
            got, lab = _read(bundle, run, k, source), bundle.case(run, k, source)["lab_readout"]
            for site in cg.SITES:
                g, want = got["sites"][site], lab["sites"][site]
                assert g["peak_hz"] == pytest.approx(want["peak_hz"], abs=1e-12)
                assert g["primary_hz"] == pytest.approx(want["primary_hz"], abs=1e-12)
                assert (g["t_peak_s"], g["resolved"]) == (want["t_peak_s"], want["resolved"])
            for name in ("first_ratio", "second_ratio"):
                g, want = got[name], lab[name]
                assert g["resolved"] == want["resolved"]
                if want["value"] is None:
                    assert g["value"] is None
                else:
                    assert g["value"] == pytest.approx(want["value"], abs=1e-12)
            n += 1
    assert n == 132


def test_peak_rule():
    signal = np.zeros(800)
    lo, hi = (round(w / cg.BIN_S) for w in cg.PEAK_WINDOW_S)
    assert (lo, hi) == (360, 540)
    signal[400] = 0.5
    rec = cg.peak(signal)
    assert rec["resolved"] and rec["peak_hz"] == 0.5
    assert rec["t_peak_s"] == pytest.approx(2.0025)  # the centre of bin [2.000, 2.005) s
    assert not cg.peak(0.001 * signal)["resolved"]  # below the 1 mHz tolerance
    assert cg.peak(0.001 * signal)["peak_hz"] == pytest.approx(0.0005)  # amplitude kept
    for border in (lo, hi - 1):
        edge = np.zeros(800)
        edge[border] = 1.0
        assert not cg.peak(edge)["resolved"] and cg.peak(edge)["t_peak_s"] is None
    assert cg.peak(signal, valid_until_s=2.5)["peak_hz"] is None  # invalid inside the window
    small = cg.peak(0.001 * signal)
    assert cg.ratio(rec, small)["value"] is None  # denominator below the tolerance
    assert cg.ratio(small, rec) == {"value": pytest.approx(0.001), "resolved": False}
    assert cg.window_mean(signal) == pytest.approx(0.5 / 20)
    assert cg.area(signal) == pytest.approx(0.5 * cg.BIN_S)
    assert cg.first_link_estimate(16, 3.0, 5.0) == pytest.approx(16 / 400 * 3.0 / 5.0)


def test_mlptf_row_is_read_from_the_mean_waveform(bundle):
    """Derived here from the three archived waveforms, without ``Bundle.branch``."""
    j = bundle.strengths("free").index(16)
    rows = [bundle.runs.index(m) for m in cg.MLPTF_RUNS]
    assert rows == [8, 9, 10]
    pulse = bundle.arrays["free_pulse"][rows, j].mean(axis=0)
    control = bundle.arrays["free_control"][rows, j].mean(axis=0)
    assert np.array_equal(bundle.branch("mlptf", 16, "pulse"), pulse)
    assert np.array_equal(bundle.branch("mlptf", 16, "control"), control)
    evoked = pulse - control
    assert np.array_equal(bundle.evoked("mlptf", 16), evoked)

    onset = cg.stimulus_timing()["onset_time_s"]
    peaks, times = [], []
    for row in evoked:  # written out: the largest bin of [1.8, 2.7) s and its centre
        window = row[360:540]
        b = int(np.argmax(window))
        assert 0 < b < 179 and window[b] >= 1e-3
        peaks.append(float(window[b]))
        times.append((360 + b + 0.5) * 0.005 - onset)
    for got, want, shown in zip(peaks, (2.732, 0.0468, 0.00230), (3, 4, 5), strict=True):
        assert round(got, shown) == want  # as printed in the table: Hz, 0.1 mHz, 0.01 mHz
    assert np.round(MHZ * np.array(times), 1).tolist() == [18.5, 13.5, 23.5]
    assert PCT * peaks[1] / peaks[0] == pytest.approx(1.71, abs=0.005)
    assert PCT * peaks[2] / peaks[1] == pytest.approx(4.90, abs=0.005)

    got = _read(bundle, "mlptf", 16)
    assert [got["sites"][s]["peak_hz"] for s in cg.SITES] == pytest.approx(peaks, abs=1e-15)
    assert all(got["sites"][s]["resolved"] for s in cg.SITES)
    assert got["first_ratio"]["resolved"] and got["second_ratio"]["resolved"]
    # the three runs taken one by one: the readout of a mean is not the mean of readouts
    singles = [_read(bundle, m, 16) for m in cg.MLPTF_RUNS]
    ratios = [PCT * s["first_ratio"]["value"] for s in singles]
    assert ratios == pytest.approx([1.82, 1.98, 1.32], abs=0.005)
    assert [s["sites"]["opposite"]["resolved"] for s in singles] == [True, True, False]


def test_ten_model_averages_at_the_reference_strength(bundle):
    """Equal weight per displayed model; the isolated-node estimate uses the same readout."""
    inc = cg.input_increment()
    observed, estimate, second, areas = {}, {}, {}, {}
    for key in cg.DISPLAYED:
        at16 = _read(bundle, key, 16)
        alone = _read(bundle, key, 0)["sites"]["corner"]
        observed[key] = {
            "peak": at16["first_ratio"]["value"],
            "mean": at16["sites"]["centre"]["primary_hz"] / at16["sites"]["corner"]["primary_hz"],
        }
        estimate[key] = {
            "peak": cg.first_link_estimate(16, alone["peak_hz"], cg.peak(inc)["peak_hz"]),
            "mean": cg.first_link_estimate(16, alone["primary_hz"], cg.window_mean(inc)),
        }
        second[key] = at16["second_ratio"]["value"]
        a = {s: at16["sites"][s]["area"] for s in cg.SITES}
        areas[key] = (a["centre"] / a["corner"], a["opposite"] / a["centre"])
        assert at16["first_ratio"]["resolved"] and at16["second_ratio"]["resolved"]

    def mean(values):
        values = list(values)
        assert len(values) == 10
        return PCT * sum(values) / 10

    assert mean(o["peak"] for o in observed.values()) == pytest.approx(2.81, abs=0.005)
    assert mean(e["peak"] for e in estimate.values()) == pytest.approx(2.40, abs=0.005)
    assert sum(estimate[k]["peak"] < observed[k]["peak"] for k in cg.DISPLAYED) == 9
    assert PCT * observed["mlptf"]["peak"] == pytest.approx(1.71, abs=0.005)
    assert PCT * estimate["mlptf"]["peak"] == pytest.approx(3.29, abs=0.005)
    assert mean(o["mean"] for o in observed.values()) == pytest.approx(1.83, abs=0.005)
    assert mean(e["mean"] for e in estimate.values()) == pytest.approx(1.78, abs=0.005)
    assert sum(estimate[k]["mean"] < observed[k]["mean"] for k in cg.DISPLAYED) == 8
    assert mean(second.values()) == pytest.approx(4.54, abs=0.005)
    assert mean(a[0] for a in areas.values()) == pytest.approx(1.58, abs=0.005)
    assert mean(a[1] for a in areas.values()) == pytest.approx(2.31, abs=0.005)
    # second link over the simple first-link estimate, the nine runs outside MF1-MLP-TF
    excess = [second[k] / estimate[k]["peak"] for k in cg.DISPLAYED if k != "mlptf"]
    assert min(excess) == pytest.approx(1.51, abs=0.01) and max(excess) == pytest.approx(
        3.27, abs=0.01
    )
    # the area is 0.005 * sum of the evoked bins of [1.8, 2.7) s
    e = bundle.evoked("cell", 16)
    assert _read(bundle, "cell", 16)["sites"]["centre"]["area"] == 0.005 * e[1, 360:540].sum()


def test_similar_sources_and_the_c_g_contrast(bundle):
    corner = {k: bundle.evoked(k, 16)[0] for k in cg.DISPLAYED}
    similar = {
        (a, b): cg.waveform_distance(corner[a], corner[b])["relative"]
        for a, b in itertools.combinations(cg.DISPLAYED, 2)
        if cg.waveform_distance(corner[a], corner[b])["relative"] <= cg.SIMILARITY
    }
    assert set(similar) == {("th_nn", "rate_nn_raw"), ("th_nn", "C"), ("rate_nn_raw", "C")}
    far = [
        abs(
            _read(bundle, a, 16)["sites"]["opposite"]["primary_hz"]
            - _read(bundle, b, 16)["sites"]["opposite"]["primary_hz"]
        )
        for a, b in similar
    ]
    assert MHZ * max(far) <= 0.31 and MHZ * max(far) == pytest.approx(0.30, abs=0.005)
    assert cg.waveform_distance(corner["C"], corner["G"])["relative"] == pytest.approx(
        0.23, abs=0.005
    )

    centre = {(key, k): _read(bundle, key, k)["sites"]["centre"] for key in "CG" for k in (16, 32)}
    for key in "CG":  # both peaks rise from 16 to 32
        assert centre[key, 32]["peak_hz"] > centre[key, 16]["peak_hz"]
    assert centre["C", 32]["primary_hz"] < centre["C", 16]["primary_hz"]  # C's mean falls
    assert centre["G", 32]["primary_hz"] > centre["G", 16]["primary_hz"]  # G's mean rises
    gap = {
        source: abs(
            _read(bundle, "G", 32, source)["sites"]["centre"]["primary_hz"]
            - _read(bundle, "C", 32, source)["sites"]["centre"]["primary_hz"]
        )
        for source in ("free", "prescribed")
    }
    assert MHZ * gap["free"] == pytest.approx(36.8, abs=0.05)
    assert MHZ * gap["prescribed"] == pytest.approx(34.0, abs=0.05)


def test_selection_rule_keeps_the_reference(bundle):
    """The gap of the cellular quadratic and TVBSim pair does not grow beyond its value at 16."""
    selection = bundle.side["selection"]

    def gap(k, site):
        a, b = (_read(bundle, key, k)["sites"][site]["primary_hz"] for key in ("cell", "tvbsim"))
        return abs(a - b)

    improves = False
    for k in (24, 32):
        for site in ("centre", "opposite"):
            want = selection["candidates"][str(k)]["sites"][site]
            assert gap(k, site) == pytest.approx(want["gap_hz"], abs=1e-12)
            assert gap(16, site) == pytest.approx(want["anchor_gap_hz"], abs=1e-12)
            improves |= gap(k, site) > gap(16, site) + want["resolution_hz"]
        assert selection["candidates"][str(k)]["improves"] is False
    assert not improves and selection["selected"] == 16


# ---------------------------------------------------------------------------------------- #
# The delayed integrator
# ---------------------------------------------------------------------------------------- #


class Leaky:
    """Three linear variables that relax to the excitatory drive (a test node)."""

    soft_names = ()

    def __init__(self, tau_s: float = 0.005) -> None:
        self.tau = tau_s

    def soft_flags(self):
        return None

    def rhs(self, x, u, t, stage):
        return (u[:, :1] - x) / self.tau

    def accept(self, x, t):
        if not np.all(np.isfinite(x)):
            raise cg.NodeStop(0, "nonfinite")


def _leaky_run(step_ticks, n, adjacency, external, gain=0.5, x0=1.0):
    m = 160 // step_ticks  # a 5 ms delay
    start = np.full((n, 3), x0)
    past_nodes, past_mids = cg.constant_history(start, m)
    return cg.integrate(
        Leaky(),
        start,
        adjacency=adjacency,
        gain=gain,
        step_ticks=step_ticks,
        n_steps=external.shape[0],
        start_tick=0,
        external=external,
        past_nodes=past_nodes,
        past_mids=past_mids,
        delay_ticks=160,
    )


def _step_drive(step_ticks, n, seconds, t_step=0.02, node=0):
    n_steps = round(seconds * cg.TICKS_PER_S) // step_ticks
    t = (np.arange(n_steps) + 0.5) * step_ticks / cg.TICKS_PER_S
    out = np.ones((n_steps, n, 2))
    out[t > t_step, node, 0] = 2.0
    return out


def test_integrator_bin_means_of_an_exact_solution():
    """One uncoupled linear node: fine samples and 5 ms bin means against the closed form."""
    tau, u, x0 = 0.005, 2.0, 1.0
    external = np.full((1280, 1, 2), u)  # 80 ms at 1/16 ms
    seg = _leaky_run(2, 1, np.zeros((1, 1), dtype=bool), external, gain=0.0, x0=x0)
    assert seg.record["status"] == "completed" and seg.record["valid_bins"] == 16
    t = np.arange(seg.fine.shape[0]) * cg.FINE_S
    assert np.allclose(seg.fine[:, 0], u + (x0 - u) * np.exp(-t / tau), rtol=0, atol=1e-10)
    edges = np.arange(17) * cg.BIN_S
    primitive = u * edges - (x0 - u) * tau * np.exp(-edges / tau)
    assert np.allclose(seg.bins[:, 0, 0], np.diff(primitive) / cg.BIN_S, rtol=0, atol=1e-10)


def test_integrator_delay_is_exactly_five_ms():
    """Two linked nodes: the receiver first differs one delay after the sender's drive steps."""
    chain = cg.neighbour_matrix(1, 2)
    for step_ticks in (16, 4):  # the two published steps
        stepped = _leaky_run(step_ticks, 2, chain, _step_drive(step_ticks, 2, 0.06))
        flat = _leaky_run(step_ticks, 2, chain, _step_drive(step_ticks, 2, 0.06, t_step=1.0))
        t = np.arange(stepped.fine.shape[0]) * cg.FINE_S
        sender = np.flatnonzero(stepped.fine[:, 0] != flat.fine[:, 0])
        receiver = np.flatnonzero(stepped.fine[:, 1] != flat.fine[:, 1])
        assert t[sender[0]] == pytest.approx(0.0205)  # first sample after the step at 20 ms
        assert t[receiver[0]] == pytest.approx(0.0255)  # 5 ms later, not before
        assert stepped.fine[receiver[0], 1] > flat.fine[receiver[0], 1]


def test_integrator_is_fourth_order_with_delays():
    """Halving the step divides the change of a delayed, coupled solution by about 16."""
    ring = cg.neighbour_matrix(1, 2)
    fine = {
        ticks: _leaky_run(ticks, 2, ring, _step_drive(ticks, 2, 0.06)).fine for ticks in (16, 8, 4)
    }
    coarse = np.abs(fine[16] - fine[8]).max()
    finer = np.abs(fine[8] - fine[4]).max()
    assert 1e-9 < finer < coarse < 1e-4
    assert 12.0 < coarse / finer < 20.0


def test_integrator_keeps_the_mirror_symmetry_of_the_grid():
    """Nodes that mirror each other across the stimulated diagonal stay bitwise equal."""
    a = cg.neighbour_matrix(3, 3)
    seg = _leaky_run(16, 9, a, _step_drive(16, 9, 0.08), gain=16 / cg.K_EXT)
    for i, j in ((1, 3), (2, 6), (5, 7)):
        assert np.array_equal(seg.bins[:, i], seg.bins[:, j])
    assert not np.array_equal(seg.bins[:, 0], seg.bins[:, 8])
    assert seg.record["u_e_range_hz"][4][0] == pytest.approx(1.0 + 8 * 16 / cg.K_EXT)


def test_integrator_stops_and_keeps_the_valid_prefix():
    class Failing(Leaky):
        def accept(self, x, t):
            if t > 0.0123:
                raise cg.NodeStop(1, "test_stop")

    start = np.ones((2, 3))
    past = cg.constant_history(start, 10)
    seg = cg.integrate(
        Failing(),
        start,
        adjacency=cg.neighbour_matrix(1, 2),
        gain=0.1,
        step_ticks=16,
        n_steps=80,
        start_tick=0,
        external=np.ones((80, 2, 2)),
        past_nodes=past[0],
        past_mids=past[1],
        delay_ticks=160,
    )
    assert seg.record["status"] == "stopped" and not seg.record["valid"]
    assert seg.record["stop"]["node"] == 1 and seg.record["stop"]["reason"] == "test_stop"
    assert seg.record["valid_bins"] == 2  # [0, 5) and [5, 10) ms are complete
    assert np.all(np.isfinite(seg.bins[:2])) and np.all(np.isnan(seg.bins[2:]))
    with pytest.raises(ValueError, match="whole steps"):
        cg.integrate(
            Leaky(),
            start,
            adjacency=cg.neighbour_matrix(1, 2),
            gain=0.1,
            step_ticks=6,
            n_steps=80,
            start_tick=0,
            external=np.ones((80, 2, 2)),
            past_nodes=past[0],
            past_mids=past[1],
            delay_ticks=160,
        )


def test_source_trace_is_one_function_for_every_step():
    """Stored values at the stored times; the cubic Hermite value in between."""
    h = 16 / cg.TICKS_PER_S
    t = np.arange(5) * h
    cubic = lambda s: 1.0 + 2.0 * s - 300.0 * s**2 + 4.0e4 * s**3  # noqa: E731
    slope = lambda s: 2.0 - 600.0 * s + 1.2e5 * s**2  # noqa: E731
    trace = cg.SourceTrace(16, cubic(t), slope(t[:-1]), slope(t[1:]))
    assert trace(-5) == trace(0) == 1.0
    for tick in (16, 48, 64):
        assert trace(tick) == cubic(tick / cg.TICKS_PER_S)
    for tick in (4, 8, 30, 57):  # a cubic is reproduced exactly up to rounding
        assert trace(tick) == pytest.approx(cubic(tick / cg.TICKS_PER_S), abs=1e-13)


# ---------------------------------------------------------------------------------------- #
# The frozen models on the grid
# ---------------------------------------------------------------------------------------- #


@pytest.mark.parametrize("key", list(cg.MODELS))
def test_adapters_evaluate_rows_independently(key):
    nodes = cg.load_nodes(key)
    x = np.tile(np.asarray(cg.START), (3, 1)) * np.array([[1.0], [1.05], [1.0]])
    u = np.array([[2.5, 0.0], [3.1, 0.0], [2.5, 0.0]])
    out = np.asarray(nodes.rhs(x, u, 0.0, 1))
    flags = nodes.soft_flags()  # of this stage-1 evaluation
    assert out.shape == (3, 3) and np.all(np.isfinite(out))
    # a row depends on its own state and drive only; batched linear algebra may round
    # the same row differently by position, so equality holds to round-off (Hz/s)
    assert np.allclose(out[0], out[2], rtol=0, atol=1e-9)
    assert np.abs(out[0] - out[1]).max() > 1e-3
    alone = np.asarray(nodes.rhs(x[1:2], u[1:2], 0.0, 1))[0]
    assert np.allclose(alone, out[1], rtol=0, atol=1e-9)
    family = cg.MODELS[key]["family"]
    names = tuple(nodes.soft_names)
    if key == "tvbsim" or family == "learned":
        assert names == ()  # no known calibration box; learned fields carry the guard instead
    elif family == "classical":
        assert len(names) == 3 and flags.shape == (3, 3)
    else:
        assert (cg.STATE_BOX_FLAG in names) == (key == "J")
        assert flags.shape == (3, len(names))
    if family != "learned":  # a negative rate is inadmissible for a transfer function
        bad = x.copy()
        bad[1, 0] = -1.0
        with pytest.raises(cg.NodeStop) as stop:
            nodes.rhs(bad, u, 0.0, 1)
        assert stop.value.node == 1


def test_learned_guard_marks_the_first_state_outside_the_physical_box():
    nodes = cg.load_nodes("x1mlp")
    inside = np.tile(np.asarray(cg.START), (2, 1))
    nodes.accept(inside, 0.0005)
    assert nodes.guard_record(step_s=0.0005) == {"first_step": None}
    outside = inside.copy()
    outside[1, 1] = 250.0  # above 200 Hz: the run continues and is no longer valid
    nodes.accept(outside, 0.0010)
    record = nodes.guard_record(step_s=0.0005)
    assert (record["first_step"], record["node"]) == (2, 1)
    assert record["time_from_segment_start_s"] == pytest.approx(0.001)
    nodes.reset()
    assert nodes.guard_record(step_s=0.0005) == {"first_step": None}
    with pytest.raises(cg.NodeStop):
        nodes.accept(np.full((2, 3), np.nan), 0.0015)


def test_rerun_of_a_learned_grid_reproduces_the_retained_run(bundle):
    """One whole case (6 s preparation, both 4 s branches, nine nodes): about 7 s."""
    pair = cg.run_pair("mlptf-s141002", 16)
    assert pair.valid and pair.valid_until_s == cg.HORIZON_S
    difference = cg.compare(pair, bundle)
    assert difference == {"pulse": 0.0, "control": 0.0, "evoked": 0.0}
    got = cg.readouts(pair.evoked(), pair.valid_until_s)
    lab = bundle.case("mlptf-s141002", 16)["lab_readout"]
    for site in cg.SITES:
        assert got["sites"][site]["t_peak_s"] == lab["sites"][site]["t_peak_s"]
    assert pair.time_outside_s() == {"prep": {}, "pulse": {}, "control": {}}
    assert pair.rates("pulse").shape == (3, 800)


def test_prescribed_source_replaces_the_outgoing_rate_only():
    """A short case: the links leaving the corner carry the isolated cellular quadratic."""
    pulse = drives.Drive(
        "gaussian",
        (
            drives.Channel(
                "external_exc",
                "asymmetric_gaussian",
                baseline=cg.BACKGROUND_HZ[0],
                amplitude=5.0,
                t_on=0.03,
                sigma_before=0.005,
                sigma_after=0.02,
                hold_s=cg.FINE_S,
            ),
            drives.Channel("external_inh", "constant", baseline=cg.BACKGROUND_HZ[1]),
        ),
    )
    short = {"pulse": pulse, "prep_s": 0.05, "horizon_s": 0.06}
    alone = cg.run_pair(
        "cell", 0, adjacency=np.zeros((1, 1), dtype=bool), sites={"corner": 0}, **short
    )
    fixed = cg.run_pair("x1mlp", 16, source="prescribed", **short)
    free = cg.run_pair("x1mlp", 16, **short)
    assert alone.valid and fixed.valid and free.valid
    for branch in ("pulse", "control"):
        seg = fixed.segments[branch]
        # the rate delivered at time t is the isolated node's rate at t - 5 ms
        assert np.array_equal(seg.delivered[10:], alone.segments[branch].fine[:-10, 0])
        assert np.array_equal(fixed.broadcast[branch], alone.rates(branch)[0])
    assert free.broadcast is None and free.broadcast_evoked() is None
    assert cg.peak(fixed.broadcast_evoked(), window=(0.01, 0.055))["peak_hz"] > 1.0
    # the stimulated corner itself still evolves freely, and its neighbours now hear the
    # cellular quadratic instead of it: the centre differs between the two source modes
    assert not np.array_equal(fixed.rates("pulse")[1], free.rates("pulse")[1])
    assert np.abs(fixed.evoked()[1]).max() > 0
    with pytest.raises(ValueError, match="source"):
        cg.run_pair("x1mlp", 16, source="common", **short)
    with pytest.raises(ValueError, match="k_link"):
        cg.run_pair("x1mlp", -1, **short)
    with pytest.raises(KeyError):
        cg.load_nodes("mlptf")  # the displayed mean has no single model: run its three members


def test_step_halving_record(bundle):
    """The numbers quoted in notebook 07 about the laboratory's runs at half the RK4 step."""
    cases = bundle.side["step_refinement"]["cases"]
    assert len(cases) == 96 and set(cases) <= set(bundle.side["cases"])
    covered = {tuple(name.split("/")[1:]) for name in cases}
    assert covered == {("free", f"k{k:02d}") for k in (4, 8, 16, 24, 32)} | {
        ("prescribed", f"k{k:02d}") for k in (8, 24, 32)
    }
    worst = {
        site: max(abs(rec[site]["signal_max_abs_change_hz"]) for rec in cases.values())
        for site in cg.SITES
    }
    assert 0.2 < MHZ * worst["corner"] < 0.3
    assert 0.004 < MHZ * worst["centre"] < 0.005
    assert 0.0004 < MHZ * worst["opposite"] < 0.0005
    moves = [rec[site]["peak_time_change_ms"] for rec in cases.values() for site in rec]
    assert len(moves) == 288 and set(moves) <= {0.0, None}  # None: a peak that is unresolved
    assert moves.count(None) < 20
