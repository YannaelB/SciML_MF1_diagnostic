"""Fast checks of the shared pieces: circuit constants, drives, paths and figure style."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sciml_mf1 import circuit, data, drives, style

ROOT = Path(__file__).resolve().parents[1]

HISTORY = {
    "name": "example",
    "levels": {"E": [[0.0, 2.5], [1.0, 4.0], [2.0, 2.5]], "I": [[0.0, 0.0]]},
    "components": [
        {"pop": "E", "kind": "raised_cosine", "amplitude": 0.4, "t_on": 2.5, "frequency_hz": 3.0},
        {
            "pop": "I",
            "kind": "asymmetric_gaussian",
            "amplitude": 0.5,
            "t_peak": 1.5,
            "sigma_before": 0.01,
            "sigma_after": 0.1,
        },
    ],
}


def test_b10_values_follow_the_reference_conversion():
    """
    Checks population sizes, indegrees, units, reset threshold and adaptation constants.
    """
    c = circuit.b10()
    assert (c.n_exc, c.n_inh, c.k_e, c.k_i) == (8000, 2000, 400, 100)
    assert c.RS.Q_e == 1.5 * 1e-9  # one multiplication, as in the reference configuration
    assert c.RS.b == 10e-12 and c.FS.b == 0.0
    assert c.RS.Vcut == pytest.approx(c.RS.VT + 5 * c.RS.Delta)
    # ensure spike threshold Vcut is 5 Delta above VT
    assert c.FS.Vcut == pytest.approx(c.FS.VT + 5 * c.FS.Delta)
    assert c.tau_w == 0.5


def test_transfer_conditions_change_exactly_one_value():
    """
    Checks one physiological variable per condition, with synaptic peaks fixed.
    """
    nominal = circuit.b10()
    assert len(circuit.TRANSFER_CONDITIONS) == 14
    for name in circuit.TRANSFER_CONDITIONS:
        c = circuit.condition(name)
        changed = [
            (ct, f)
            for ct in ("RS", "FS")
            for f in nominal.RS.__dataclass_fields__
            if getattr(getattr(c, ct), f) != getattr(getattr(nominal, ct), f)
        ]
        fields = {f for _ct, f in changed}
        assert len(fields) == (0 if name == "nominal" else 1), (name, changed)
        # the synaptic peaks never change, so Q tau changes with the decay
        assert c.RS.Q_e == nominal.RS.Q_e and c.RS.Q_i == nominal.RS.Q_i


def test_forecast_drive_is_the_simulation_drive_after_the_preparation():
    """
    Checks time-origin alignment and the constant preparation drive.
    """
    sim = drives.simulation_drive(HISTORY)
    fore = drives.forecast_drive(HISTORY)
    tau = np.arange(8000) * 0.0005 + 0.00025
    np.testing.assert_allclose(sim.evaluate(drives.PREP_S + tau), fore.evaluate(tau), atol=1e-12)
    prep = sim.evaluate(np.arange(0, 6, 0.01) + 0.005)
    assert np.all(prep[:, 0] == 2.5) and np.all(prep[:, 1] == 0.0)


def test_channels_are_sampled_and_held():
    """
    Checks that input values update only at the declared hold ticks.
    """
    ramp = drives.Channel("external_exc", "ramp", amplitude=1.0, t_on=0.0, t_off=1.0, hold_s=0.0005)
    t = np.array([0.0100, 0.0101, 0.0104, 0.0105])
    v = ramp.evaluate(t)
    assert v[0] == v[1] == v[2] and v[3] > v[0]  # constant inside one 0.5 ms hold


def test_new_run_dirs_are_fresh(tmp_path, monkeypatch):
    """
    Checks that two runs get separate output directories.
    """
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    monkeypatch.setenv("SCIML_MF1_ROOT", str(tmp_path))
    a, b = data.new_run_dir("check"), data.new_run_dir("check")
    assert a != b and a.is_dir() and b.is_dir()
    assert a.parent == tmp_path / "results" / "runs"


def test_every_model_has_a_distinct_identity():
    """
    Checks unique plot styles for each model label.
    """
    seen = set()
    for key, (label, colour, ls, marker) in style.MODELS.items():
        assert label and colour.startswith("#")
        assert (colour, str(ls), marker) not in seen, key
        seen.add((colour, str(ls), marker))
