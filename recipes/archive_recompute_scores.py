"""Recipe: recompute the scores of Figures 3 and 4 from the trial-level extended data.

    python recipes/archive_recompute_scores.py --data-root PATH      (about 10 s)

``PATH`` is the extracted archive ``network_observations_and_forecasts`` (see DATASETS.md):
the trials of the network simulations and the forecasts of every model variant, which this
repository does not bundle. This repository holds per-future summaries; the recipe rebuilds
them from the archived arrays and compares.

For the sealed comparison (Figure 3), the exposed assessment and the physiological transfer
(Figure 4), from the trials and the forecasts alone:

* the reference of every future, the mean over its trials;
* the validity of every forecast, read from the recorded flags (finite values alone do not
  make a forecast valid) and counted: 1,468 valid forecasts in the sealed comparison, 8,084 in
  the transfer study, 653 of them forecasts of J;
* the loss over [0.2, 4) s, the per-trial losses, the channel RMSE, the late error or late
  mean, the sampling term of the reference and the evoked-change errors;
* the original aggregation: graph means, the mean of the losses of the three MF1-MLP-TF seeds,
  the planned graph-paired contrasts with their 90 % Student t intervals and margin readings,
  the trial-level standard errors and the changes from the nominal setting.

For the training cohort of the network fits, from its 4,608 runs
(``network_fits/training_trials.npz``): the 288 references (the mean over the 16 trials of the
4 s future) and both starts of every future (rates over the last 20 ms or the last second of
the preparation, mean adaptation at the 6 s edge). The graph, history, trial number and seeds
of every run are compared exactly with ``data/cohorts/training.json``.

Every value is compared with the bundled arrays (``data/figure_cases/``,
``data/network_fits/``) and every summary with the stored full-precision scores. The scoring
functions are those of ``sciml_mf1.observation``; the summaries of the two figures are
computed by the functions of ``recipes/network_rescore_d06.py`` and
``recipes/transfer_rescore.py``, given the rebuilt per-future values in place of the bundled
ones.

A readable summary is printed and the full report is written to
``results/runs/archive_recompute_scores-<time>/report.json``. It lists what the archive does
not allow to rebuild (``not_reconstructed``).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import network_rescore_d06 as d06  # noqa: E402
import transfer_common as tc  # noqa: E402
import transfer_rescore  # noqa: E402
from sciml_mf1 import data  # noqa: E402
from sciml_mf1 import observation as obs  # noqa: E402

ARCHIVE_NAME = "network_observations_and_forecasts"
TRAINING_TRIALS = "network_fits/training_trials.npz"
#: runs of the training cohort: 24 graphs x 12 histories x 16 trials
TRAINING_RUNS = (288, 16)
#: valid forecasts over the stored model variants (sealed comparison; transfer without J; J)
EXPECTED = {"sealed": 1468, "transfer": 7431, "joint": 653}
#: largest accepted difference of a recomputed value from its reference
TOLERANCE = 1e-10

NOT_RECONSTRUCTED = [
    {
        "what": "sealed comparison: the losses of the two declared disjoint trial blocks "
        "(data/figure_cases/d06_per_case.npz, block/*/loss/*)",
        "why": "they score forecasts restarted from each block's own start; those forecasts "
        "are not archived and need the models to be run. The block starts and the sampling "
        "terms of the block references are rebuilt and compared.",
    },
    {
        "what": "sealed comparison: the event summary of the score record (event_diagnostics)",
        "why": "its aggregation is defined in the laboratory code, not in this package. The "
        "evoked-change errors of every level change, which it summarizes, are rebuilt and "
        "compared.",
    },
    {
        "what": "exposed assessment: a validity flag per future",
        "why": "its record keeps the number of valid futures of each model (42 of 42), which "
        "fixes the flags only because no forecast is invalid.",
    },
    {
        "what": "transfer study: the evoked-change numbers listed as cited only "
        "(data/figure_cases/transfer_cases.json, cited_only)",
        "why": "their definition (oscillation amplitude and pulse response of the laboratory "
        "analysis) is not in this package.",
    },
    {
        "what": "transfer study: stored summary scores of J",
        "why": "no full-precision summary was stored for J. Its per-case scores are rebuilt "
        "and compared; its mean loss and its contrast with theta_1 are computed from the "
        "rebuilt and from the bundled per-case values.",
    },
]


# ---------------------------------------------------------------------------------------- #
# helpers
# ---------------------------------------------------------------------------------------- #


class Ledger:
    """Largest difference between recomputed values and their references, by family."""

    def __init__(self, rows: dict | None = None, tag: str = "") -> None:
        self.rows: dict[str, dict] = {} if rows is None else rows
        self.tag = tag

    def section(self, tag: str) -> Ledger:
        """The same ledger, its families prefixed with ``tag``."""
        return Ledger(self.rows, tag)

    def _row(self, label: str) -> dict:
        blank = {"values": 0, "identical": True, "max_abs": 0.0, "max_rel": 0.0}
        return self.rows.setdefault(f"{self.tag}: {label}", blank)

    def add(self, label: str, mine, reference) -> None:
        """Compare float values; missing values (NaN) must sit at the same places."""
        a, b = np.asarray(mine, dtype=float), np.asarray(reference, dtype=float)
        if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
            raise AssertionError(f"{self.tag}: {label}: shape or missing values differ")
        ok = ~np.isnan(b)
        diff, size = np.abs(a - b)[ok], np.abs(b)[ok]
        row = self._row(label)
        row["values"] += int(ok.sum())
        row["identical"] = bool(row["identical"] and np.array_equal(a[ok], b[ok]))
        if diff.size:
            row["max_abs"] = max(row["max_abs"], float(diff.max()))
        if (size > 0).any():
            row["max_rel"] = max(row["max_rel"], float((diff[size > 0] / size[size > 0]).max()))

    def same(self, label: str, mine, reference) -> None:
        """Flags, counts and names: they must be equal."""
        if not np.array_equal(np.asarray(mine), np.asarray(reference)):
            raise AssertionError(f"{self.tag}: {label}: differs from the reference")
        self._row(label)["values"] += int(np.asarray(reference).size)

    def bound(self, label: str, largest: float) -> None:
        """A largest absolute difference computed by another recipe (no relative value)."""
        row = self._row(label)
        row.update(max_abs=max(row["max_abs"], float(largest)), max_rel=None, identical=None)

    def worst(self) -> float:
        return max(r["max_abs"] for r in self.rows.values())


def array_name(key: str) -> str:
    """Name of a model key in the ``.npz`` files of the archive (no ':' and no '+')."""
    return key.replace(":", "__").replace("+", "plus")


def masked(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-future values with NaN wherever the recorded validity flag is false."""
    out = np.array(values, dtype=float)
    out[~np.asarray(valid, dtype=bool)] = np.nan
    return out


def checked(pred: np.ndarray, valid: np.ndarray, label: str) -> int:
    """Refuse a non-finite forecast flagged valid; count the finite ones flagged invalid."""
    finite = np.isfinite(pred).all(axis=(1, 2))
    if not finite[valid].all():
        raise AssertionError(f"{label}: a forecast flagged valid is not finite")
    return int((finite & ~valid).sum())


def late_mean(pred: np.ndarray) -> np.ndarray:
    """Mean over [3, 4) s of each future and channel."""
    return pred[:, obs.LATE_BINS].mean(axis=1)


def by_channel(record: dict) -> list:
    return [record[c] for c in "EIW"]


# ---------------------------------------------------------------------------------------- #
# the archive
# ---------------------------------------------------------------------------------------- #


def check_files(root: Path) -> dict:
    """Compare every file of the archive with ``MANIFEST.json`` (size and SHA-256)."""
    listing = root / "MANIFEST.json"
    if not listing.is_file():
        raise SystemExit(f"--data-root must be the extracted archive {ARCHIVE_NAME}")
    manifest = data.load_json(listing)
    if manifest.get("name") != ARCHIVE_NAME:
        raise SystemExit(f"--data-root holds another archive: {manifest.get('name')}")
    wrong = [
        f["path"]
        for f in manifest["files"]
        if not (root / f["path"]).is_file()
        or (root / f["path"]).stat().st_size != f["bytes"]
        or data.sha256(root / f["path"]) != f["sha256"]
    ]
    if wrong:
        raise SystemExit("missing or different from MANIFEST.json: " + ", ".join(wrong))
    return {
        "version": manifest["version"],
        "files": len(manifest["files"]),
        "bytes": sum(f["bytes"] for f in manifest["files"]),
        "sha256": {f["path"]: f["sha256"] for f in manifest["files"]},
    }


# ---------------------------------------------------------------------------------------- #
# cohorts scored against 16-trial references (sealed comparison, exposed assessment)
# ---------------------------------------------------------------------------------------- #


def per_future(forecasts: dict, valid: dict, trials: np.ndarray) -> dict:
    """Loss, per-trial loss, channel RMSE and late error of every forecast set."""
    reference = trials.mean(axis=1)
    out: dict = {"loss": {}, "trial_loss": {}, "rmse": {}, "late_error": {}, "finite_invalid": {}}
    for key, pred in forecasts.items():
        ok = valid[key]
        out["finite_invalid"][key] = checked(pred, ok, key)
        out["loss"][key] = masked(obs.common_loss(pred, reference), ok)
        out["trial_loss"][key] = masked(obs.trial_losses(pred, trials), ok)
        out["rmse"][key] = masked(obs.channel_rmse(pred, reference), ok)
        out["late_error"][key] = masked(obs.late_error(pred, reference), ok)
    return out


def evoked_changes(cases, histories, forecasts, valid, trials) -> dict[str, np.ndarray]:
    """Evoked-change error of every level change of every future (onset, plateau)."""
    keys = list(forecasts)
    head: dict[str, list] = {"case": [], "kind": [], "t_mid_s": [], "pop": [], "snn_change": []}
    errors: dict[str, list] = {k: [] for k in keys}
    for i, (_graph, history) in enumerate(cases):
        events = obs.level_changes(histories[history])
        rows = {k: obs.evoked_change_errors(forecasts[k][i], trials[i], events) for k in keys}
        for j, row in enumerate(rows[keys[0]]):
            head["case"].append(i)
            head["kind"].append(0 if row["kind"] == "onset" else 1)
            head["t_mid_s"].append(row["t_mid"])
            head["pop"].append(0 if row["pop"] == "E" else 1)
            head["snn_change"].append(row["snn_change"])
            for k in keys:
                err = rows[k][j]["signed_change_error"]
                errors[k].append(err if valid[k][i] else np.full(3, np.nan))
    out = {f"event/{k}": np.array(v) for k, v in head.items()}
    out.update({f"event/error/{array_name(k)}": np.array(v) for k, v in errors.items()})
    return out


def sealed(root: Path, ledger: Ledger) -> dict:
    """The sealed comparison of Figure 3: 144 futures, 16 trials, eleven stored forecasts."""
    fits, led = root / "network_fits", ledger.section("sealed comparison")
    ident = data.load_json(fits / "d06_identities.json")
    final = data.load_json(fits / "d06_records/final.json")
    export = data.load_json(fits / "d06_records/export.json")
    info = data.load_json(data.path("data/figure_cases/d06_cases.json"))
    bundled = data.load_npz(data.path("data/figure_cases/d06_per_case.npz"))
    panel = data.load_npz(fits / "d06_panel.npz")
    stored = data.load_npz(fits / "d06_forecasts.npz")

    cases = [(c["graph"], c["history_name"]) for c in ident["combinations"]]
    if cases != [(c["graph"], c["history"]) for c in info["cases"]]:
        raise AssertionError("the futures of the archive are not those of the bundled table")
    graphs = np.array([g for g, _h in cases])
    trials = panel["trials"]
    valid = {k: np.asarray(v, dtype=bool) for k, v in ident["forecast_validity"].items()}
    forecasts = {k: stored[array_name(k)] for k in valid}
    for k in valid:
        led.same("validity flags", valid[k], info["valid"][k])

    # observations: the reference, the trials of graph 111 (Figure 2), the starts
    g111 = data.load_npz(data.path("data/figure_cases/fig2_graph111.npz"))
    led.add("reference, against the mean stored in the archive", trials.mean(axis=1), panel["bins"])
    led.add("trials of graph 111", trials[g111["history_index"]], g111["trials"])
    led.add("start (last second, 16 trials)", panel["x0_1s"], bundled["x0_1s"])

    # per-future values
    q = per_future(forecasts, valid, trials)
    sampling = obs.sampling_term(trials)
    led.add("sampling term", sampling, bundled["sampling"])
    filler = {}
    for k, ok in valid.items():
        name = array_name(k)
        led.add("loss", q["loss"][k], bundled[f"loss/{name}"])
        led.add("per-trial loss", q["trial_loss"][k], bundled[f"trial_loss/{name}"])
        led.add("channel RMSE", q["rmse"][k], bundled[f"rmse/{name}"])
        led.add("late error", q["late_error"][k], bundled[f"late_error/{name}"])
        record = np.array([np.nan if v is None else v for v in final["per_case_loss"][k]], float)
        led.add("loss [score record of the archive]", q["loss"][k][ok], record[ok])
        if not ok.all():  # the record holds a finite filler number where no forecast is valid
            filler[k] = {
                "invalid_futures": int((~ok).sum()),
                "finite_numbers_in_the_score_record": int(np.isfinite(record[~ok]).sum()),
                "smallest_of_them": float(np.nanmin(record[~ok])),
            }
    events = evoked_changes(cases, ident["histories"], forecasts, valid, trials)
    for name, values in events.items():
        if name in ("event/case", "event/kind", "event/pop"):
            led.same("level changes (future, window, population)", values, bundled[name])
        else:
            led.add("evoked-change errors", values, bundled[name])

    # the two declared trial blocks: starts and sampling terms of the block references
    win = data.load_npz(fits / "d06_start_windows.npz")
    split = data.load_json(fits / "d06_records/blocks_declaration.json")["split_by_trial_index"]
    blocks = {"a": [t - 1 for t in split["block_a"]], "b": [t - 1 for t in split["block_b"]]}
    row = np.searchsorted(win["graph"], graphs)
    counts = (win["counts_E"], win["counts_I"], win["w_edge_pA"])
    start = obs.block_starts(*counts, range(trials.shape[1]))[row]
    led.add("start rebuilt from the spike counts [archive]", start, panel["x0_1s"])
    for origin, other in (("a", "b"), ("b", "a")):
        start = obs.block_starts(*counts, blocks[origin])[row]
        led.add("block starts", start, bundled[f"block/{origin}{other}/x0"])
        term = obs.sampling_term(trials[:, blocks[other]])
        led.add("block sampling terms", term, bundled[f"block/{origin}{other}/sampling"])

    # rows, planned contrasts and context rows, by the functions of network_rescore_d06.py
    result = d06.score(q["loss"], valid, q["trial_loss"], sampling, info)
    worst = d06.compare(result, info["reference"])
    led.bound("rows, contrasts, intervals, trial-level SE [stored scores]", worst)
    for fam, ref in final["rows"].items():
        mine = result["rows"][fam]["loss"]
        if (mine is None) != (ref is None):
            raise AssertionError(f"availability of row {fam} differs from the score record")
        if ref is not None:
            led.add("rows [score record of the archive]", mine, ref)
    for name, ref in final["contrasts"].items():
        mine = result["contrasts"][name]
        if bool(mine["verdict_withheld"]) != bool(ref["verdict_withheld"]):
            raise AssertionError(f"verdict status of {name} differs from the score record")
        if ref["verdict_withheld"]:
            continue
        for item in ("mean", "low", "high", "se", "per_graph"):
            led.add("contrasts [score record of the archive]", mine[item], ref[item])
        se, se_ref = mine["within_graph_trial_se_mean"], ref["within_graph_trial_se"]["mean"]
        led.add("contrasts [score record of the archive]", se, se_ref)
    members = info["keys"]["primary"]
    seeds = {k: obs.mean_over_graphs(q["loss"][k], graphs) for k in members["mlptf"]}
    for k, value in seeds.items():
        led.add("MF1-MLP-TF loss of each seed [archive]", value, export["mlptf_seed_losses"][k])
    seed_mean = float(np.mean(list(seeds.values())))
    led.add("MF1-MLP-TF row as the mean of the seed losses", seed_mean, final["rows"]["mlptf"])
    # late point: the late error on the constant probe, one future per graph
    probe = np.array([h == "probe_constant" for _g, h in cases])
    label = "late error on the constant probe: mean, RMS [archive]"
    for fam, ref in final["late_point"].items():
        late = np.mean([q["late_error"][k] for k in members[fam]], axis=0)[probe]
        led.add(label, late.mean(axis=0), ref["mean"])
        led.add(label, np.sqrt((late**2).mean(axis=0)), ref["rms"])

    counts_valid = {k: int(v.sum()) for k, v in valid.items()}
    return {
        "futures": len(cases),
        "trials_per_future": int(trials.shape[1]),
        "valid_forecasts": counts_valid,
        "valid_forecasts_total": sum(counts_valid.values()),
        "finite_forecasts_flagged_invalid": q["finite_invalid"],
        "filler_numbers_in_the_score_record": filler,
        "mlptf_seed_losses": seeds,
        "level_change_windows": len(events["event/case"]),
        **result,
    }


def exposed(root: Path, ledger: Ledger) -> dict:
    """The exposed assessment: 42 futures, 16 trials, 21 stored forecasts."""
    fits, led = root / "network_fits", ledger.section("exposed assessment")
    record = data.load_json(fits / "bank_records/assessment.json")
    side = data.load_json(data.path("data/figure_cases/d06_exposed_assessment.json"))
    bundled = data.load_npz(data.path("data/figure_cases/d06_exposed_assessment.npz"))
    panel = data.load_npz(fits / "assessment_panel.npz")
    stored = data.load_npz(fits / "assessment_forecasts.npz")
    cases = [(c["graph"], c["history"]) for c in side["cases"]]
    graphs = np.array([g for g, _h in cases])
    led.same("graphs", graphs, bundled["graph"])
    keys = list(record["model_valid"])
    # the record keeps the number of valid futures of each model, not one flag per future
    if any(record["model_valid"][k] != len(cases) for k in keys):
        raise AssertionError("an invalid forecast in the exposed assessment: no flag says which")
    valid = {k: np.ones(len(cases), dtype=bool) for k in keys}
    forecasts = {k: stored[array_name(k)] for k in keys}
    trials = panel["trials"]
    q = per_future(forecasts, valid, trials)
    sampling = obs.sampling_term(trials)
    led.add("reference, against the mean stored in the archive", trials.mean(axis=1), panel["bins"])
    led.add("sampling term", sampling, bundled["sampling"])
    for k, name in side["array_names"].items():
        led.same("validity flags", valid[k], side["valid"][k])
        led.add("loss", q["loss"][k], bundled[f"loss/{name}"])
        if f"trial_loss/{name}" in bundled:
            led.add("per-trial loss", q["trial_loss"][k], bundled[f"trial_loss/{name}"])
    rows = "model, family and sampling rows [score record of the archive]"
    led.add(rows, obs.mean_over_graphs(sampling, graphs), record["sampling_term"])
    model_loss = {k: obs.mean_over_graphs(q["loss"][k], graphs) for k in keys}
    for k in keys:
        led.add(rows, model_loss[k], record["model_loss"][k])
    family = {f: obs.family_loss(q["loss"], valid, ks) for f, ks in record["families"].items()}
    family_loss = {f: obs.mean_over_graphs(loss, graphs) for f, (loss, _ok) in family.items()}
    for f, value in family_loss.items():
        led.add(rows, value, record["family_loss"][f])
    contrasts = {}
    for name, ref in record["contrasts"].items():
        a, b = name.split(" minus ")
        c = obs.planned_contrast(family[a][0], family[b][0], family[a][1], family[b][1], cases)
        for item in ("mean", "low", "high", "se", "per_graph"):
            led.add("contrasts [score record of the archive]", c[item], ref[item])
        contrasts[name] = {k: c[k] for k in ("mean", "low", "high", "n_graphs")}
    return {
        "futures": len(cases),
        "valid_forecasts": {k: int(v.sum()) for k, v in valid.items()},
        "finite_forecasts_flagged_invalid": q["finite_invalid"],
        "model_loss": model_loss,
        "family_loss": family_loss,
        "contrasts": contrasts,
    }


# ---------------------------------------------------------------------------------------- #
# the physiological transfer (Figure 4)
# ---------------------------------------------------------------------------------------- #


def case_scores(pred: np.ndarray, valid: np.ndarray, reference: np.ndarray) -> dict:
    """Loss, channel RMSE and late mean of one forecast set; NaN where the flag is false."""
    return {
        "loss": masked(obs.common_loss(pred, reference), valid),
        "rmse": masked(obs.channel_rmse(pred, reference), valid),
        "late": masked(late_mean(pred), valid),
    }


def transfer_tables(root: Path, index: dict, side: dict, files: dict) -> tuple[dict, dict, dict]:
    """Per-case tables of the 13 forecast sets and of J, rebuilt from the archive.

    Returns the table in the layout of ``data/figure_cases/transfer_cases.npz``, the table of
    J in the layout of ``transfer_joint.npz`` and, per forecast set, the number of finite
    forecasts whose recorded flag is 'invalid'.
    """
    names = tc.conditions(side)
    cases = [(c["graph"], c["history"]) for c in side["cases"]]
    graph = np.array([g for g, _h in cases])
    j_side = data.load_json(data.path("data/figure_cases/transfer_joint.json"))
    if j_side["conditions"] != names or j_side["cases"] != [f"{g}/{h}" for g, h in cases]:
        raise AssertionError("the J table does not follow the settings and cases of the study")
    scored_on = {s["path"].split("/")[-1]: s["sha256"] for s in j_side["scoring"]["sources"]}
    j_stored = data.load_npz(root / "transfer/assessment_joint.npz")

    shape = (len(names), len(cases))
    table: dict[str, np.ndarray] = {
        "graph": np.zeros(shape, dtype=np.int64),
        "snn_late": np.zeros((*shape, 3)),
        "snn_late_trials": np.zeros((*shape, 12, 3)),
        "sampling_term": np.zeros(shape),
        "x0": np.zeros((*shape, 3)),
        "offset_shift": np.zeros((*shape, 3)),
    }
    joint: dict[str, np.ndarray] = {}
    for prefix, target in [(f"/{arm}", table) for arm in tc.ARMS] + [("", joint)]:
        target[f"valid{prefix}"] = np.zeros(shape, dtype=bool)
        target[f"valid_bins{prefix}"] = np.zeros(shape, dtype=np.int32)
        target[f"loss{prefix}"] = np.zeros(shape)
        target[f"rmse{prefix}"] = np.zeros((*shape, 3))
        target[f"late{prefix}"] = np.zeros((*shape, 3))
    finite_invalid = dict.fromkeys([*tc.ARMS, "J"], 0)
    for ci, cond in enumerate(names):
        entry = index["assessment"][cond]
        if [tuple(c) for c in entry["cases"]] != cases:
            raise AssertionError(f"{cond}: the cases of the archive are not those of the table")
        if files[entry["file"]] != scored_on[f"{cond}.npz"]:
            raise AssertionError(f"{cond}: not the file the bundled J table was scored on")
        z = data.load_npz(root / entry["file"])
        trials = z["trials"]
        reference = trials.mean(axis=1)
        table["graph"][ci] = z["graph"]
        table["snn_late"][ci] = late_mean(reference)
        table["snn_late_trials"][ci] = trials[:, :, obs.LATE_BINS].mean(axis=2)
        table["sampling_term"][ci] = obs.sampling_term(trials)
        table["x0"][ci] = z["x0"]
        offsets = entry["origin_offsets"]
        table["offset_shift"][ci] = np.array(
            [[np.nan if v is None else v for v in offsets[str(g)]["offset"]] for g in graph]
        )
        sets = {
            f"/{arm}": (z[f"forecast/{arm}"], z[f"valid/{arm}"], z[f"valid_bins/{arm}"])
            for arm in tc.ARMS
        }
        bins = j_stored[f"{cond}/valid_bins"]  # J is complete when its 800 bins are valid
        sets[""] = (j_stored[f"{cond}/forecast"], bins == obs.N_BINS, bins)
        for prefix, (pred, ok, valid_bins) in sets.items():
            target = table if prefix else joint
            finite_invalid[prefix[1:] or "J"] += checked(pred, ok, f"{cond}{prefix}")
            target[f"valid{prefix}"][ci], target[f"valid_bins{prefix}"][ci] = ok, valid_bins
            for quantity, values in case_scores(pred, ok, reference).items():
                target[f"{quantity}{prefix}"][ci] = values
    return table, joint, finite_invalid


def rescore_table(side: dict, table: dict[str, np.ndarray]) -> dict:
    """The summaries of ``transfer_rescore.py``, computed from a rebuilt per-case table.

    ``transfer_rescore.rescore`` reads its table through ``transfer_common.load_table``; the
    rebuilt table is handed to it there, with the bundled sidecar (cases and stored scores),
    so that the same code computes the summaries and compares them with the stored ones.
    """
    reader = tc.load_table
    tc.load_table = lambda: (side, table)
    try:
        return transfer_rescore.rescore(tc.conditions(side))
    finally:
        tc.load_table = reader


def stored_summaries(side: dict, table: dict, report: dict, led: Ledger) -> None:
    """Stored summaries of each setting that ``transfer_rescore.py`` does not compare."""
    names = tc.conditions(side)
    graph = np.array([c["graph"] for c in side["cases"]])
    steady = np.array([c["kind"] == "steady" for c in side["cases"]])
    nominal = names.index("nominal")
    continued = {"C_diag": "C_continued", "G_diag": "G_continued"}

    def arms(ref: dict) -> list:
        """The stored rows of the forecast sets that have a valid case in the setting."""
        return [(arm, s) for arm, s in ref["arms"].items() if s["valid"]]

    for ci, cond in enumerate(names):
        ref = side["reference"]["conditions"][cond]
        snn_late = table["snn_late"][ci]
        mean_term = table["sampling_term"][ci].mean()
        led.add("sampling term, mean of a setting", mean_term, ref["sampling_term_mean"])
        probe_mean = snn_late[steady].mean(axis=0)
        label = "late mean of the network on the constant probe"
        led.add(label, probe_mean, by_channel(ref["snn_steady_late"]))
        rows = {a: (s["loss_valid_mean"], by_channel(s["rmse_valid_mean"])) for a, s in arms(ref)}
        own = ref["cg"]["own"]  # C and G continued past the edge of their calibrated domain
        rows.update({a: (own[k]["loss_mean"], own[k]["rmse_mean"]) for k, a in continued.items()})
        label = "mean loss and channel RMSE of a model"
        for arm, (loss_ref, rmse_ref) in rows.items():
            led.add(label, np.nanmean(table[f"loss/{arm}"][ci]), loss_ref)
            led.add(label, np.nanmean(table[f"rmse/{arm}"][ci], axis=0), rmse_ref)
        label = "late bias of a model on the constant probe"
        for arm, s in arms(ref):
            ok = table[f"valid/{arm}"][ci] & steady
            if ok.any():
                bias = (table[f"late/{arm}"][ci] - snn_late)[ok].mean(axis=0)
                led.add(label, bias, by_channel(s["steady_late_bias"]))
        for name, s in ref["contrasts"].items():
            a, b = name.split(" minus ")
            both = table[f"valid/{a}"][ci] & table[f"valid/{b}"][ci]
            if not both.any():
                continue
            c = tc.contrast_on_common(table[f"loss/{a}"][ci], table[f"loss/{b}"][ci], both, graph)
            for item in ("mean", "low", "high"):
                if s.get(item) is not None:
                    led.add("paired contrasts of a setting", c[item], s[item])
        if cond == "nominal":
            continue
        for j, ch in enumerate("EIW"):
            mine = report["conditions"][cond]["late_change_from_nominal"][ch]
            s = side["reference"]["change_from_nominal"][cond][f"late_{ch}"]
            label = "late change of the network, its trial-level SE"
            for item in ("mean", "low", "high"):
                led.add(label, mine["network"][item], s["d_snn"][item])
            led.add(label, mine["network_within_graph_se_rms"], s["d_snn_within_graph_se_rms"])
            d_snn = (snn_late - table["snn_late"][nominal])[steady][:, j]
            label = "late change of a model and its error"
            for arm, t in s["arms"].items():
                ok = (table[f"valid/{arm}"][ci] & table[f"valid/{arm}"][nominal])[steady]
                led.same("late change of a model: valid graphs", int(ok.sum()), t["valid_rows"])
                if not ok.any():
                    continue
                late = table[f"late/{arm}"]
                d_model = (late[ci] - late[nominal])[steady][:, j]
                for name, values in (("d_pred", d_model[ok]), ("error", (d_model - d_snn)[ok])):
                    interval = obs.t_interval(values)
                    for item in ("mean", "low", "high"):
                        if t[name].get(item) is not None:
                            led.add(label, interval[item], t[name][item])


def joint_summary(names, graph, scores, theta1, theta1_valid) -> dict:
    """J per setting: valid cases, mean loss over them, contrast with theta_1 on common cases."""
    loss, valid = scores["loss"], scores["valid"]
    out = {}
    for ci, cond in enumerate(names):
        both = valid[ci] & theta1_valid[ci]
        entry = {
            "valid": int(valid[ci].sum()),
            "loss_mean_over_valid": float(np.nanmean(loss[ci])) if valid[ci].any() else None,
        }
        if both.any():
            entry["minus_theta1"] = tc.contrast_on_common(loss[ci], theta1[ci], both, graph)
        out[cond] = entry
    return out


def local_refits(root: Path, index: dict, side: dict, table: dict, led: Ledger) -> dict:
    """The two local refits: the retained refit forecasts against the same references."""
    names = tc.conditions(side)
    graph = np.array([c["graph"] for c in side["cases"]])
    steady = np.array([c["kind"] == "steady" for c in side["cases"]])
    panels = data.load_npz(data.path("data/figure_cases/transfer_refit_panels.npz"))
    out = {}
    for cond, entry in index["refit"].items():
        ci = names.index(cond)
        z = data.load_npz(root / entry["file"])
        archive = data.load_npz(root / index["assessment"][cond]["file"])
        reference = archive["trials"].mean(axis=1)
        pred, ok = z["refit_forecast"], z["refit_valid"]
        finite_invalid = checked(pred, ok, f"refit {cond}")
        loss = case_scores(pred, ok, reference)["loss"]
        bundled = {k.split("/")[1]: v for k, v in panels.items() if k.startswith(f"{cond}/")}
        led.same("validity flags", ok, bundled["refit_valid_reference"])
        led.add("loss", loss, bundled["refit_loss_reference"])
        led.add("late mean of the forecasts", late_mean(pred), bundled["refit_late_reference"])
        led.add("assessment reference and start", reference, bundled["assessment_snn_mean"])
        led.add("assessment reference and start", archive["x0"], bundled["assessment_x0"])
        training = z["training_trials"].mean(axis=1)
        led.add("training reference and start", training, bundled["training_snn_mean"])
        led.add("training reference and start", z["training_x0"], bundled["training_x0"])
        # the stored record of the refit: mean losses, contrast with frozen theta_1, late bias
        record = side["refits"][cond]["record"]
        frozen, frozen_ok = table["loss/theta1"][ci], table["valid/theta1"][ci]
        stored = "mean losses, contrast with theta_1, late bias [stored record]"
        led.add(stored, np.nanmean(loss), record["loss_mean"]["refit"])
        led.add(stored, np.nanmean(frozen), record["loss_mean"]["frozen"])
        contrast = tc.contrast_on_common(loss, frozen, ok & frozen_ok, graph)
        for item in ("mean", "low", "high"):
            led.add(stored, contrast[item], record["loss_refit_minus_frozen"][item])
        bias = (late_mean(pred) - table["snn_late"][ci])[ok & steady].mean(axis=0)
        led.add(stored, bias, record["steady_late_bias"]["refit"])
        out[cond] = {
            "valid": int(ok.sum()),
            "finite_forecasts_flagged_invalid": finite_invalid,
            "loss_mean_over_valid": float(np.nanmean(loss)),
            "minus_frozen_theta1": contrast,
        }
    return out


def transfer(root: Path, ledger: Ledger, files: dict) -> dict:
    """The transfer study: 14 settings x 48 cases, 12 trials, 13 forecast sets and J."""
    led, led_j = ledger.section("transfer study"), ledger.section("transfer study, J")
    index = data.load_json(root / "transfer/index.json")
    side, bundled = tc.load_table()
    names = tc.conditions(side)
    graph = np.array([c["graph"] for c in side["cases"]])
    j_bundled = data.load_npz(data.path("data/figure_cases/transfer_joint.npz"))
    table, joint, finite_invalid = transfer_tables(root, index, side, files)

    labels = {
        "loss": "loss",
        "rmse": "channel RMSE",
        "late": "late mean of the forecasts",
        "snn_late": "late mean of the network (reference)",
        "snn_late_trials": "late mean of the network (every trial)",
        "sampling_term": "sampling term",
        "x0": "start (last second, 12 trials)",
        "offset_shift": "offsets of the offset model (index of the archive)",
    }
    led.same("graphs", table.pop("graph"), np.broadcast_to(graph, (len(names), len(graph))))
    for name, values in table.items():
        group = name.split("/")[0]
        if group in ("valid", "valid_bins"):
            led.same("validity flags and valid bins", values, bundled[name])
        else:
            led.add(labels[group], values, bundled[name])
    for name, values in joint.items():
        if name in ("valid", "valid_bins"):
            led_j.same("validity flags and valid bins", values, j_bundled[name])
        else:
            led_j.add(labels[name], values, j_bundled[name])

    # summaries: the function of transfer_rescore.py on the rebuilt table, then the others
    report = rescore_table(side, table)
    worst = report["largest_differences"]["summary_vs_stored"]
    led.bound("summaries of transfer_rescore.py [stored scores]", worst)
    stored_summaries(side, table, report, ledger.section("transfer study [stored scores]"))
    seeds = [arm for arm in tc.ARMS if arm.startswith("mlptf_")]
    family = {}
    for ci, cond in enumerate(names):  # MF1-MLP-TF: the mean of the losses of its three seeds
        losses = {k: table[f"loss/{k}"][ci] for k in seeds}
        loss, ok = obs.family_loss(losses, {k: table[f"valid/{k}"][ci] for k in seeds}, seeds)
        mean = float(loss[ok].mean()) if ok.any() else None
        family[cond] = {"valid": int(ok.sum()), "loss_mean_over_valid": mean}

    # J: no stored summary; the same summary from the rebuilt and from the bundled values
    theta1 = ("loss/theta1", "valid/theta1")
    j_mine = joint_summary(names, graph, joint, *(table[k] for k in theta1))
    j_ref = joint_summary(names, graph, j_bundled, *(bundled[k] for k in theta1))
    label = "mean loss, contrast with theta_1 [bundled per-case values]"
    for cond in names:
        mine, ref = j_mine[cond], j_ref[cond]
        led_j.add(label, mine["loss_mean_over_valid"], ref["loss_mean_over_valid"])
        for item in ("mean", "low", "high"):
            if ref.get("minus_theta1", {}).get(item) is not None:
                led_j.add(label, mine["minus_theta1"][item], ref["minus_theta1"][item])

    refits = local_refits(root, index, side, table, ledger.section("transfer study, local refits"))
    per_arm = {arm: int(table[f"valid/{arm}"].sum()) for arm in tc.ARMS}
    return {
        "settings": len(names),
        "cases_per_setting": len(graph),
        "trials_per_case": int(table["snn_late_trials"].shape[2]),
        "valid_forecasts": per_arm,
        "valid_forecasts_total": sum(per_arm.values()),
        "valid_forecasts_J": int(joint["valid"].sum()),
        "valid_forecasts_J_per_setting": {
            c: int(joint["valid"][i].sum()) for i, c in enumerate(names)
        },
        "finite_forecasts_flagged_invalid": finite_invalid,
        "mlptf_mean_of_the_three_seed_losses": family,
        "joint": j_mine,
        "local_refits": refits,
        "summaries": report,
    }


# ---------------------------------------------------------------------------------------- #
# the other observations of the archive
# ---------------------------------------------------------------------------------------- #


def panels(root: Path, ledger: Ledger) -> dict:
    """Figure 1 panel, development and training cohorts against the bundled arrays."""
    members = data.load_npz(root / "figure1_panel/fig1_network_panel_members.npz")
    fig1 = data.load_npz(data.path("data/figure_cases/fig1_network_panel.npz"))
    future = members["bins"][:, :, :, obs.ORIGIN_BIN :]  # the 4 s after the 6 s preparation
    ledger.section("Figure 1 panel").add("trials of the 4 s future", future, fig1["trials"])
    out = {"figure1_trials": int(np.prod(future.shape[:3]))}
    for label, stem, name in (
        ("development cohort", "dev_panel", "development_panel"),
        ("training cohort", "train_panel", "training_panel"),
    ):
        led = ledger.section(label)
        z = data.load_npz(root / f"network_fits/{stem}.npz")
        ident = data.load_json(root / f"network_fits/{stem}.json")
        bundled = data.load_npz(data.path(f"data/network_fits/{name}.npz"))
        order = [(c["graph"], c["history_name"]) for c in ident["combinations"]]
        pairs = zip(bundled["graph"].tolist(), bundled["history"].tolist(), strict=True)
        led.same("futures (graph, history)", order, list(pairs))
        if "trials" in z:  # the training trials are a file of their own: training_cohort()
            rebuilt = z["trials"].mean(axis=1)
            led.add("reference rebuilt from the trials", rebuilt, bundled["trial_mean"])
        led.add("reference stored in the archive", z["bins"], bundled["trial_mean"])
        led.add("starts", z["x0_1s"], bundled["start_1s"])
        led.add("starts", z["x0"], bundled["start_20ms"])
        out[f"{stem}_futures"] = len(order)
    return out


def training_cohort(root: Path, ledger: Ledger) -> dict:
    """References and starts of the training cohort, rebuilt from its 4,608 runs.

    A run holds 2,000 bins of 5 ms: the 6 s preparation, then the 4 s future. The reference
    of a future is the mean of its 16 trials over the last 800 bins. A start is the rate
    averaged over the last bins of the preparation and over the trials (4 bins: 20 ms; 200
    bins: 1 s), with the trial mean of the adaptation at the 6 s edge.
    """
    if not (root / TRAINING_TRIALS).is_file():
        raise SystemExit(f"{TRAINING_TRIALS} is missing: this release needs the training trials")
    z = data.load_npz(root / TRAINING_TRIALS)
    cohort = data.load_json(data.path("data/cohorts/training.json"))
    bundled = data.load_npz(data.path("data/network_fits/training_panel.npz"))
    stored = data.load_npz(root / "network_fits/train_panel.npz")
    ident = data.load_json(root / "network_fits/train_panel.json")
    led = ledger.section("training cohort")
    trials, w_edge = z["trials"], z["w_edge_6s_pA"]
    if trials.shape != (*TRAINING_RUNS, obs.ORIGIN_BIN + obs.N_BINS, 3):
        raise AssertionError(f"training trials: unexpected shape {trials.shape}")

    # identities, compared exactly
    futures = [(int(g), str(h)) for g, h in cohort["futures"]]
    seeds = [cohort["seeds"]["trial_seeds"][str(g)] for g, _ in futures]
    names = [
        [f"b10ws-g{g}-s{s}-{h}" for s in row] for (g, h), row in zip(futures, seeds, strict=True)
    ]
    mine = list(zip(z["graph"].tolist(), z["history"].tolist(), strict=True))
    led.same("identity of the trials: futures (graph, history)", mine, futures)
    pairs = zip(bundled["graph"].tolist(), bundled["history"].tolist(), strict=True)
    led.same("identity of the trials: futures [rows of the bundled panel]", mine, list(pairs))
    led.same("identity of the trials: trial seeds", z["trial_seed"], seeds)
    numbers = np.tile(np.arange(1, TRAINING_RUNS[1] + 1), (TRAINING_RUNS[0], 1))
    led.same("identity of the trials: trial numbers", z["trial"], numbers)
    initializer = [cohort["seeds"]["initializer_seed"][str(g)] for g, _ in futures]
    led.same("identity of the trials: initializer seeds", z["initializer_seed"], initializer)
    recorded = [c["members"]["names"] for c in ident["combinations"]]
    led.same("identity of the trials: run names of the panel record", names, recorded)
    runs = int(np.prod(TRAINING_RUNS))
    distinct = {len({n for row in names for n in row}), np.unique(z["member_sha256"]).size}
    if distinct != {runs}:
        raise AssertionError("training trials: a run occurs twice")

    # values
    reference = trials[:, :, obs.ORIGIN_BIN :, :].mean(axis=1)

    def start(window_bins: int) -> np.ndarray:
        last = trials[:, :, obs.ORIGIN_BIN - window_bins : obs.ORIGIN_BIN, :2]
        return np.column_stack([last.mean(axis=(1, 2)), w_edge.mean(axis=1)])

    largest = {}
    for label, rebuilt, key, key_stored in (
        ("reference rebuilt from the 4,608 trials", reference, "trial_mean", "bins"),
        ("start (last 20 ms) rebuilt from the 4,608 trials", start(4), "start_20ms", "x0"),
        ("start (last 1 s) rebuilt from the 4,608 trials", start(200), "start_1s", "x0_1s"),
    ):
        led.add(label, rebuilt, bundled[key])
        led.add(f"{label} [panel stored in the archive]", rebuilt, stored[key_stored])
        largest[key] = float(
            max(np.abs(rebuilt - bundled[key]).max(), np.abs(rebuilt - stored[key_stored]).max())
        )
    return {
        "runs": runs,
        "futures": TRAINING_RUNS[0],
        "trials_per_future": TRAINING_RUNS[1],
        "bins_per_run": int(trials.shape[2]),
        "identities": "graph, history, trial number, trial seed, initializer seed and run "
        "name of every run equal to data/cohorts/training.json and to the panel record",
        "largest_absolute_difference": largest,
    }


# ---------------------------------------------------------------------------------------- #
# report
# ---------------------------------------------------------------------------------------- #


def recompute(root: Path) -> dict:
    """Run every check on the archive at ``root``; raise if a count or a value disagrees."""
    clock = time.perf_counter()
    ledger = Ledger()
    files = check_files(root)
    report = {
        "archive": {"name": ARCHIVE_NAME, **{k: files[k] for k in ("version", "files", "bytes")}},
        "sealed_comparison": sealed(root, ledger),
        "exposed_assessment": exposed(root, ledger),
        "transfer_study": transfer(root, ledger, files["sha256"]),
        "other_observations": panels(root, ledger),
        "training_cohort": training_cohort(root, ledger),
    }
    counts = {
        "sealed": report["sealed_comparison"]["valid_forecasts_total"],
        "transfer": report["transfer_study"]["valid_forecasts_total"],
        "joint": report["transfer_study"]["valid_forecasts_J"],
    }
    report["valid_forecast_counts"] = {"found": counts, "expected": EXPECTED}
    report["differences"] = ledger.rows
    report["largest_absolute_difference"] = ledger.worst()
    report["tolerance"] = TOLERANCE
    report["not_reconstructed"] = NOT_RECONSTRUCTED
    report["seconds"] = round(time.perf_counter() - clock, 1)
    if counts != EXPECTED:
        raise AssertionError(f"valid forecasts {counts}, expected {EXPECTED}")
    if not ledger.worst() < TOLERANCE:
        raise AssertionError(f"a recomputed value differs by {ledger.worst():.2e}")
    return report


def show(report: dict) -> None:
    a, s, t = report["archive"], report["sealed_comparison"], report["transfer_study"]
    print(f"archive {a['name']}: {a['files']} files, {a['bytes'] / 1e6:.1f} MB,", end=" ")
    print("every file as listed in MANIFEST.json")
    print(
        f"\nSealed comparison (Figure 3): {s['futures']} futures x {s['trials_per_future']} trials"
    )
    n = len(s["valid_forecasts"])
    print(f"  valid forecasts: {s['valid_forecasts_total']} over the {n} stored variants")
    for key, count in s["valid_forecasts"].items():
        print(f"    {key:34s} {count:3d} of {s['futures']}")
    d06.show(s)
    for key, value in s["mlptf_seed_losses"].items():
        print(f"  {key:10s} {value:.6f}  (one seed; the mlptf row is the mean of the three)")
    cases = t["settings"] * t["cases_per_setting"]
    print(f"\nPhysiological transfer (Figure 4): {t['settings']} settings x", end=" ")
    print(f"{t['cases_per_setting']} cases x {t['trials_per_case']} trials")
    total, n = t["valid_forecasts_total"] + t["valid_forecasts_J"], len(t["valid_forecasts"])
    print(f"  valid forecasts: {total} = {t['valid_forecasts_total']} over the {n} stored", end=" ")
    print(f"variants + {t['valid_forecasts_J']} of J")
    for key, count in {**t["valid_forecasts"], "J": t["valid_forecasts_J"]}.items():
        print(f"    {key:34s} {count:3d} of {cases}")
    flagged = {**s["finite_forecasts_flagged_invalid"]}
    flagged.update({f"{k} (transfer)": v for k, v in t["finite_forecasts_flagged_invalid"].items()})
    flagged = {k: v for k, v in flagged.items() if v}
    print(f"\nFinite forecasts whose recorded flag is 'invalid' (not scored): {flagged}")
    c = report["training_cohort"]
    print(f"\nTraining cohort: {c['futures']} futures x {c['trials_per_future']} trials =", end=" ")
    print(f"{c['runs']} runs, every identity equal to data/cohorts/training.json")
    for key, value in c["largest_absolute_difference"].items():
        print(f"  {key:12s} rebuilt from the trials: largest difference {value:.1e}")
    print("\nDifferences from the references: values compared, largest absolute and relative")
    print("difference. The reference is the bundled array unless a bracket names another.")
    for family, r in report["differences"].items():
        rel = "    --  " if r["max_rel"] is None else f"{r['max_rel']:.1e}"
        note = "  identical" if r["identical"] else ""
        print(f"  {family:84s} {r['values']:7d}  {r['max_abs']:.1e}  {rel}{note}")
    print("\nNot rebuilt from this archive:")
    for item in report["not_reconstructed"]:
        print(f"  - {item['what']}")
    print(f"\nlargest absolute difference {report['largest_absolute_difference']:.1e}", end=" ")
    print(f"(tolerance {report['tolerance']:.0e}); {report['seconds']} s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-root", required=True, help=f"extracted archive {ARCHIVE_NAME}")
    args = parser.parse_args()
    report = recompute(Path(args.data_root))
    show(report)
    out = data.new_run_dir("archive_recompute_scores")
    data.write_json(out / "report.json", report)
    print("written:", (out / "report.json").relative_to(data.root()).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
