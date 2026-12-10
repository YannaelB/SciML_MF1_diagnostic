# Target-event extracts of the replay parents

The replay experiments feed the arrivals *recorded at sampled neurons* of the b10 network to
isolated cells. A replay parent is one 10 s network run of graph 51 or 52 (trial seeds 54340
to 54343, cases `constant` and `gaussian`); 64 excitatory (RS) and 64 inhibitory (FS) neurons
of each graph were sampled once, independently of any activity.

The lab runs kept measurements and compact witnesses of those arrivals. The full per-tick
histories were disposable there. They are regenerated, exactly, by

```bash
python recipes/network_regenerate_events.py --full --parent b10-g51-s54340-constant
```

(2 to 4 minutes and under 1 GB on one laptop core; Brian 2 required). The run is a
deterministic function of the circuit, the drive and three seeds, and the recipe checks the
result against the identities the lab run recorded and by native replay (each sampled neuron,
as an isolated cell fed its events, emits exactly its network spikes).

## Files

`<parent>.npz` with its sidecar `<parent>.json` (identities, seeds, digests, units, checks).
The extracts are not bundled (about 6 MB each); the recipe writes this format for any of the
sixteen parents, and `recipes/inputs_replay.py --full --events <extract>` replays one.

| Array | Shape, type | Content |
|---|---|---|
| `targets/E`, `targets/I` | (64,) int64 | local index of each sampled neuron in its population |
| `recurrent/<P>/Ge`, `recurrent/<P>/Gi` | (64, 100000) int16 | recurrent events delivered to each target on each 0.1 ms tick: excitatory (`Ge`) and inhibitory (`Gi`) |
| `external/<P>/Ge`, `external/<P>/Gi` | (64, 100000) int16 | external Poisson counts delivered on each tick |
| `spikes/<P>/flat`, `spikes/<P>/offsets` | int64 | the target's own spike ticks in the network; target `j` owns `flat[offsets[j]:offsets[j + 1]]` |
| `initial/<P>/v`, `w`, `Ge`, `Gi` | (64,) float64 | installed state at `t = 0` (V, A, S, S) |
| `w_population_A` | (100000,) float64 | mean adaptation current of all 8,000 E neurons at the start of every step (A) |

`<P>` is `E` or `I`. Tick `k` covers `[k, k + 1) x 0.1 ms` from the start of the run; the
6 s preparation ends at tick 60000 and the late window `[9, 10) s` is ticks 90000 to 99999.

## How an event acts

Within the step that starts at tick `k`: the cell is integrated to `k + 1` (forward Euler),
then the events labelled `k` are added, first each recurrent event as one `+= Q`, then the
external count `n` as `+= Q n` (`Q_e = 1.5 nS`, `Q_i = 5 nS`). An event labelled `k` is
therefore first visible in the state at tick `k + 1`. `sciml_mf1.network.replay_targets`
applies exactly this schedule:

```python
import numpy as np
from sciml_mf1 import circuit, network

z = np.load("b10-g51-s54340-constant.npz")
rs = circuit.b10().RS
out = network.replay_targets(
    rs,
    recurrent={c: z[f"recurrent/E/{c}"] for c in ("Ge", "Gi")},
    external={c: z[f"external/E/{c}"] for c in ("Ge", "Gi")},
    start={v: z[f"initial/E/{v}"] for v in ("v", "w", "Ge", "Gi")},
    n_steps=100000,
)
# out["spike_ticks"][j] equals z["spikes/E/flat"][offsets[j]:offsets[j + 1]] for every j
```

Passing `held_w=` (A per cell) holds the adaptation current instead of letting it evolve;
passing other count arrays (for example independent Poisson counts with the same mean
rates) replays a different input law into the same cells.

The default checkout carries a short example of the same content,
`data/recurrent_inputs/generator_event_example.npz`: 8 + 8 of these neurons over the last
second `[9, 10) s`, with their recorded state at 9 s so that the replay can start there.
