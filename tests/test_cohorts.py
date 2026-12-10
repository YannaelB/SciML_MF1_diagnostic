"""The cohort identity files (data/cohorts) and the training panels (data/network_fits).

Fast consistency checks only: the regeneration of runs (Brian 2, minutes per run) is
``recipes/network_simulate_cohort.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from sciml_mf1 import circuit, data, drives

COHORTS = sorted(p.stem for p in data.path("data/cohorts").glob("*.json"))
RULE = {  # trial-seed base of the cohorts with a seed rule (initializer = 751000 + graph)
    "training": 6100000,
    "development": 6100000,
    "sealed_test": 6100000,
    "exposed_assessment": 6100000,
    "transfer_assessment": 6400000,
    "transfer_refit_training": 6400000,
}


def cohort(name: str) -> dict:
    """
    Loads a named `data/cohorts/*.json` identity file.
    """
    return data.load_json(data.path(f"data/cohorts/{name}.json"))


def test_the_seven_cohorts_are_present():
    """
    Checks the expected names of all seven public cohorts.
    """
    assert COHORTS == [
        "development",
        "exposed_assessment",
        "figure1_panel",
        "sealed_test",
        "training",
        "transfer_assessment",
        "transfer_refit_training",
    ]


@pytest.mark.parametrize("name", COHORTS)
def test_counts_seeds_and_histories_are_consistent(name):
    """
    Checks graph and history membership, unique futures and trial seeds, run counts,
    seed formulas where present and the declared b_E for each condition.
    """
    c = cohort(name)
    n, k = c["counts"], c["trials_per_future"]
    assert n["futures"] == len(c["futures"]) and n["histories"] == len(c["histories"])
    assert n["runs"] == n["conditions"] * n["futures"] * k == n["simulated_seconds"] // 10
    assert sorted({g for g, _h in c["futures"]}) == c["graphs"]
    assert {h for _g, h in c["futures"]} == set(c["histories"])
    assert len({(g, h) for g, h in c["futures"]}) == len(c["futures"])
    for g in c["graphs"]:
        seeds = c["seeds"]["trial_seeds"][str(g)]
        assert len(seeds) == k == len(set(seeds))
        if name in RULE:
            assert seeds == [RULE[name] + 100 * (g - 100) + j for j in range(1, k + 1)]
            assert c["seeds"]["initializer_seed"][str(g)] == 751000 + g
    for cond in c["conditions"]:
        circ = circuit.condition(cond)
        assert circ.b_e * 1e12 == pytest.approx(c["conditions"][cond]["b_E_pA"])


@pytest.mark.parametrize("name", COHORTS)
def test_every_history_builds_a_drive(name):
    """
    Builds every supplied waveform. Checks finite nonnegative E/I input and
    the constant 6 s preparation.
    """
    c = cohort(name)
    t = np.arange(0, 10.0, 0.01)
    for h, d in c["histories"].items():
        u = drives.simulation_drive({"name": h, **d}).evaluate(t)
        # ensure nonnegative and finite
        assert u.shape == (t.size, 2) and np.all(u >= 0) and np.all(np.isfinite(u))
        assert np.all(u[t < 6.0, 0] == 2.5) and np.all(u[t < 6.0, 1] == 0.0)  # the preparation


@pytest.mark.parametrize("name", ["training", "development"])
def test_training_panels_follow_their_cohort(name):
    """
    Checks that rows follow each cohort's graph/history order and carry finite 800-bin targets
    and both 3-channel past-only start fields.
    The three channels are (nu_E, nu_I, W) (Hz, Hz, pA).
    `trial_mean`stores those three values for each of the 800 five-ms bins in each
    forecast. Both start arrays use the same channel order.
    """
    c = cohort(name)
    z = data.load_npz(data.path(f"data/network_fits/{name}_panel.npz"))
    n = len(c["futures"])
    assert [[int(g), str(h)] for g, h in zip(z["graph"], z["history"], strict=True)] == c["futures"]
    assert z["trial_mean"].shape == (n, 800, 3)
    assert z["start_1s"].shape == z["start_20ms"].shape == (n, 3)
    # ensure that all three channelsa re finite and that both firing rates are nonnegative.
    assert np.isfinite(z["trial_mean"]).all() and (z["trial_mean"][..., :2] >= 0).all()


def test_cohort_futures_match_the_bundled_scores():
    """
    Matches sealed, exposed and transfer metadata against their score tables.
    Checks Figure 1's graphs and the retained graph-51 trial seeds.
    """
    sealed = data.load_json(data.path("data/figure_cases/d06_cases.json"))
    assert cohort("sealed_test")["futures"] == [[c["graph"], c["history"]] for c in sealed["cases"]]
    exposed = data.load_json(data.path("data/figure_cases/d06_exposed_assessment.json"))
    assert cohort("exposed_assessment")["futures"] == [
        [c["graph"], c["history"]] for c in exposed["cases"]
    ]
    transfer = data.load_json(data.path("data/figure_cases/transfer_cases.json"))
    c = cohort("transfer_assessment")
    assert c["futures"] == [[x["graph"], x["history"]] for x in transfer["cases"]]
    assert list(c["conditions"]) == [x["name"] for x in transfer["conditions"]]
    fig1 = data.load_npz(data.path("data/figure_cases/fig1_network_panel.npz"))
    c = cohort("figure1_panel")
    assert c["graphs"] == fig1["graphs"].tolist()
    assert c["seeds"]["trial_seeds"]["51"] == fig1["trial_seeds"].tolist()
