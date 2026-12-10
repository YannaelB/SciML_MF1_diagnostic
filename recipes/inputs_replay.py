"""Replay recorded arrivals and mean-matched independent Poisson input into isolated cells.

    python recipes/inputs_replay.py --quick [--seed 1]    # bundled 2 s example (seconds)
    python recipes/network_regenerate_events.py --full    # first: regenerate the events
    python recipes/inputs_replay.py --full --events <that run folder>/b10-g51-s54340-constant.npz

``--quick`` uses ``data/recurrent_inputs/replay_events_b10-g51-s54340.npz``: the events
delivered to 64 RS neurons of one b10 network (graph 51, trial 54340) over [8, 10) s.

1. *Native replay* from each neuron's own state: the isolated cells must reproduce the
   network's spikes tick for tick.
2. *Recorded arrivals at held W*: the same events, adaptation held at the population mean of
   the late window; the late rates must equal the retained ones (bank A/H).
3. *Independent Poisson at matched means and the same held W*: fresh counts at each
   neuron's own mean E and I arrival rates of the late window (``--seed``).

``--full`` uses the whole 10 s event extract of that network, which
``recipes/network_regenerate_events.py --full`` regenerates from the circuit, the graph seed
and the trial seed (Brian 2, 2 to 4 minutes; the extract is not bundled). It replays both
populations from ``t = 0`` and redraws the *retained* Poisson surrogate from its named random
stream, so that every per-neuron late rate of the retained banks A/N, A/H, P/H (RS) and A, P
(FS) is reproduced exactly. About 15 s.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sciml_mf1 import circuit, data, replay

EXAMPLE = "data/recurrent_inputs/replay_events_b10-g51-s54340.npz"
PROBES = "data/recurrent_inputs/replay_probes_b10.npz"
MEMBER = "b10-g51-s54340-constant"
SURROGATE_SEED = 95002  # stochastic seed of the retained surrogates


def _ragged(flat: np.ndarray, offsets: np.ndarray) -> list[np.ndarray]:
    return [flat[offsets[j] : offsets[j + 1]] for j in range(offsets.size - 1)]


def quick(seed: int) -> dict:
    ev = data.load_npz(data.path(EXAMPLE))
    cell = circuit.b10().RS
    rec = {"Ge": ev["recurrent_Ge"], "Gi": ev["recurrent_Gi"]}
    ext = {"Ge": ev["external_Ge"], "Gi": ev["external_Gi"]}
    n_ticks = rec["Ge"].shape[1]
    late = (n_ticks - 10000, n_ticks)
    native = replay.replay(
        cell,
        external=ext,
        recurrent=rec,
        start={k: ev[f"native_start_{k}"] for k in ("v", "w", "Ge", "Gi")},
        last_spike_tick=ev["native_last_spike_tick"],
    )
    network = _ragged(ev["network_spikes_flat"], ev["network_spikes_offsets"])
    same = sum(np.array_equal(a, b) for a, b in zip(native["spike_ticks"], network, strict=True))
    held = float(ev["held_w_A"])
    start = {k: ev[f"held_start_{k}"] for k in ("v", "Ge", "Gi")}
    recorded = replay.replay(
        cell,
        external=ext,
        recurrent=rec,
        start=start,
        held_w=held,
        last_spike_tick=ev["held_last_spike_tick"],
    )
    rate_a = replay.window_rates(recorded["spike_ticks"], *late)
    counts = replay.poisson_counts(
        ev["intended_lambda_e_hz"],
        ev["intended_lambda_i_hz"],
        n_ticks,
        np.random.default_rng(seed),
    )
    poisson = replay.replay(
        cell,
        external=counts,
        start=start,
        held_w=held,
        last_spike_tick=ev["held_last_spike_tick"],
    )
    rate_p = replay.window_rates(poisson["spike_ticks"], *late)
    diff = replay.paired_difference(rate_a, rate_p)
    out = {
        "native_identical_spike_trains": int(same),
        "targets": len(network),
        "held_w_pA": held / 1e-12,
        "recorded_at_held_w_equals_retained": bool(
            np.array_equal(rate_a, ev["retained_rate_AH_hz"])
        ),
        "mean_rate_recorded_hz": float(rate_a.mean()),
        "mean_rate_poisson_hz": float(rate_p.mean()),
        "retained_poisson_mean_hz": float(ev["retained_rate_PH_hz"].mean()),
        "paired_difference_over_targets": diff,
        "poisson_seed": seed,
    }
    print(f"native replay: {same} of {len(network)} spike trains identical to the network")
    print(
        f"held W {out['held_w_pA']:.2f} pA; recorded arrivals {rate_a.mean():.2f} Hz "
        f"(equal to the retained bank: {out['recorded_at_held_w_equals_retained']}); "
        f"independent Poisson at matched means {rate_p.mean():.2f} Hz "
        f"(retained surrogate {out['retained_poisson_mean_hz']:.2f} Hz)"
    )
    print(
        f"recorded minus Poisson, 64 targets: {diff['mean']:+.2f} Hz "
        f"[{diff['low']:+.2f}, {diff['high']:+.2f}] (95 % t interval over targets of one network)"
    )
    return out


def full(events: Path) -> dict:
    from sciml_mf1 import network  # the named random streams (no simulator is imported)

    st = data.load_npz(events)  # written by recipes/network_regenerate_events.py --full
    probes = data.load_npz(data.path(PROBES))
    row = list(probes["member"]).index(MEMBER)
    circ = circuit.b10()
    lo, hi = 90000, 100000
    held = float(st["w_population_A"][lo:hi].mean())  # population mean W of [9, 10) s
    out: dict = {
        "member": MEMBER,
        "held_w_equals_retained": held / 1e-12 == float(probes["held_w_pa"][row]),
    }
    for p, ct in (("E", "RS"), ("I", "FS")):
        cell = circ.cell(ct)
        rec = {c: st[f"recurrent/{p}/{c}"] for c in ("Ge", "Gi")}
        ext = {c: st[f"external/{p}/{c}"] for c in ("Ge", "Gi")}
        start = {k: st[f"initial/{p}/{k}"] for k in ("v", "w", "Ge", "Gi")}
        network_ticks = _ragged(st[f"spikes/{p}/flat"], st[f"spikes/{p}/offsets"])
        native = replay.replay(cell, external=ext, recurrent=rec, start=start)
        same = sum(
            np.array_equal(a, b) for a, b in zip(native["spike_ticks"], network_ticks, strict=True)
        )
        out[f"native_{p}"] = f"{same} of {len(network_ticks)} spike trains identical"
        total = {c: rec[c].astype(np.int64) + ext[c].astype(np.int64) for c in ("Ge", "Gi")}
        lam = {c: total[c][:, lo:hi].sum(axis=1) / 1.0 for c in ("Ge", "Gi")}
        rng = network.stream(
            "stochastic", SURROGATE_SEED, f"reb-surrogate:b10:g51:s54340:constant:{p}"
        )
        surrogate = replay.poisson_counts(lam["Ge"], lam["Gi"], rec["Ge"].shape[1], rng)
        if p == "E":
            init = {k: start[k] for k in ("v", "Ge", "Gi")}
            a = replay.replay(cell, external=ext, recurrent=rec, start=init, held_w=held)
            b = replay.replay(cell, external=surrogate, start=init, held_w=held)
            ra = replay.window_rates(a["spike_ticks"], lo, hi)
            rb = replay.window_rates(b["spike_ticks"], lo, hi)
            out["bank_A_N_equal"] = bool(
                np.array_equal(replay.window_rates(network_ticks, lo, hi), probes["rate_E_AN"][row])
            )
            out["bank_A_H_equal"] = bool(np.array_equal(ra, probes["rate_E_AH"][row]))
            out["bank_P_H_equal"] = bool(np.array_equal(rb, probes["rate_E_PH"][row]))
            out["mean_rates_hz"] = {
                "recorded_held_w": float(ra.mean()),
                "poisson_held_w": float(rb.mean()),
            }
        else:
            b = replay.replay(cell, external=surrogate, start=start)
            rb = replay.window_rates(b["spike_ticks"], lo, hi)
            out["bank_FS_P_equal"] = bool(np.array_equal(rb, probes["rate_I_P"][row]))
    for k, v in out.items():
        print(f"{k}: {v}")
    return out


def main(argv: list[str]) -> int:
    clock = time.perf_counter()
    if "--full" in argv:
        if "--events" not in argv:
            print(
                "--full needs --events <path>: the extract written by "
                "'python recipes/network_regenerate_events.py --full' (2 to 4 minutes)."
            )
            return 1
        result = full(Path(argv[argv.index("--events") + 1]))
        name = "inputs_replay_full"
    else:
        seed = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 1
        result = quick(seed)
        name = "inputs_replay"
    result["wall_s"] = time.perf_counter() - clock
    out = data.new_run_dir(name)
    data.write_json(out / "replay.json", result)
    print(f"written: {out.relative_to(data.root()).as_posix()}/replay.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
