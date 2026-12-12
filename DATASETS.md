# Datasets: what was simulated, and how to make it again

Every result of this repository rests on simulations of a spiking network (and of isolated
cells). This page says, for each simulated dataset, **what it is for**, **what it is made of**,
**what this repository holds of it** and **how to regenerate it**. The repository ships the
small, derived data the notebooks need (per-case scores, trial means, a few whole trials); it
does not ship the raw trajectories of every run. Those are fully specified here and in
`data/cohorts/`, and they are available from the authors on request (see the end of this
page). Setup: [README, Setup](README.md#setup). Which results a reader can recompute directly
from the bundled files, refit, or regenerate by simulation is summarized in
[README, What you can reproduce](README.md#what-you-can-reproduce).

## The datasets at a glance

| Dataset | Purpose | Graphs × histories × trials (conditions) | Runs | In this repository | Identity file |
|---|---|---|---:|---|---|
| Cells-to-network panel | network reference of Figure 1; its constant and Gaussian runs are the replay parents of notebook 03 | 2 × 3 × 8 | 48 | every trial | `data/cohorts/figure1_panel.json` |
| Training cohort | the data the three network fits (theta_1, MF1-MLP-TF, X1-MLP) are fitted to | 24 × 12 × 16 | 4,608 | trial means and starts | `data/cohorts/training.json` |
| Development cohort | chooses when each fit stops; compares starts and learning curves | 6 × 8 × 16 | 768 | trial means and starts | `data/cohorts/development.json` |
| Sealed test cohort | the final comparison of Figure 3, simulated and scored once; its graph-111 evoked probe is also the reference of Figure 2 | 24 × 6 × 16 | 2,304 | per-future scores; every trial of graph 111 | `data/cohorts/sealed_test.json` |
| Exposed assessment | the earlier assessment of the same frozen models (seen, so not sealed) | 6 × 7 × 16 | 672 | per-future and per-trial scores; share-probe means | `data/cohorts/exposed_assessment.json` |
| Transfer assessment | Figure 4: the frozen models on networks with changed physiology | 12 × 4 × 12 (14 conditions) | 8,064 | per-case scores; late means of every trial | `data/cohorts/transfer_assessment.json` |
| Local-refit training | the training data of the two local refits | 4 × 4 × 12 (2 conditions) | 384 | trial means and starts | `data/cohorts/transfer_refit_training.json` |
| Isolated cells | the transfer-function data of the cellular fits | 2,297 conditions × 64 cells | — | rate, SD and SE of every condition | `data/cells/` |
| Other diagnostic simulations | input statistics, b_E = 0, learner diagnostics (notebooks 03 and 06) | see the table below | — | derived values only | the records named below |

A *run* is one 10 s simulation of the network. A *future* is one (graph, history) pair; its
trials repeat the same graph and input with different random input events.

## How a network run is made

Every network run of the study follows one protocol, implemented in `src/sciml_mf1/`:

* **Circuit** (`circuit.py`, `circuit.b10()`): 8,000 regular-spiking (RS) excitatory and
  2,000 fast-spiking (FS) inhibitory adaptive exponential integrate-and-fire (AdEx) neurons;
  directed Bernoulli connectivity with p = 0.05; conductance-based exponential synapses
  (Q_e = 1.5 nS, Q_i = 5 nS, decay times tau_e = tau_i = 5 ms); RS spike-triggered adaptation
  b_E = 10 pA. The transfer study changes exactly one of b_E, tau_e or tau_i
  (`circuit.condition(name)`, 14 named conditions).
* **External input** (`drives.py`): each neuron receives independent Poisson counts from 400
  excitatory and 100 inhibitory external afferents, each firing at the known rates u_E(t) and
  u_I(t). A run is a 6 s *preparation* at u_E = 2.5 Hz, u_I = 0 Hz, which lets the network
  forget its start, followed by a 4 s *history*: the input of the future. A history is a
  small definition (piecewise-constant levels plus raised cosines, Gaussian pulses or ramps),
  turned into the input by `drives.simulation_drive(definition)`.
* **Seeds** (`network.py`): three seeds, each drawing from its own random stream. The *graph
  seed* (the graph number) draws the connections; the *initializer seed* draws the starting
  voltages; the *trial seed* draws the external Poisson counts. Trials of one graph differ
  only in the trial seed. The trials of a graph use the same trial seeds for every history,
  so their 6 s preparations are identical.
* **Simulation** (`network.simulate`): Brian 2 on its NumPy target, forward Euler at 0.1 ms.
* **Observation** (`network.member_arrays`): on 5 ms bins, the E and I population rates
  (spike count / (population size x 5 ms), in Hz) and W, the mean RS adaptation current (pA).
  A future is the 4 s after the preparation: 800 bins x 3 channels.
* **Start of a forecast** (`observation.past_only_start`): the E and I rates averaged over the
  last second of the preparation (or the last 20 ms, the earlier rule used by Figure 1 and by
  the theta_1 training) and over the trials, and the trial-mean W at the 6 s edge.

**Cost.** About 75 to 130 s and 0.4 GB per run on one laptop core, depending on the load.

**Regenerate runs.** `recipes/network_simulate_cohort.py` reads a cohort file and simulates
any selection of its runs:

```bash
python recipes/network_simulate_cohort.py                    # list the cohorts and their sizes
python recipes/network_simulate_cohort.py sealed_test --graph 111 --history probe_constant --trial 1
python recipes/network_simulate_cohort.py transfer_assessment --condition tauE6p0 --graph 225 --history g225_gaussian --trial 1
python recipes/network_simulate_cohort.py development --graph 107 --history g107_gaussian --workers 4
python recipes/network_simulate_cohort.py development --graph 107 --workers 8 --yes
```

The first two simulations are single runs (about 2 minutes each). The third is one future: its
16 trials, about 7 minutes on 4 workers. The last selects 128 runs: any selection of more than
16 runs stops at a confirmation guard unless `--yes` is given. Each run is written whole (10 s,
5 ms bins, spike counts, adaptation, external input per bin) to
`results/runs/cohort_<cohort>-<time>/`; the futures whose trials are all present are assembled
in the format of `data/network_fits/*_panel.npz` (trials, trial mean, both starts); and the
result is compared with whatever this repository holds for those runs (next section). A whole
cohort is a job for a cluster.

**The recorded arrivals of a replay parent** are regenerated, and replayed into isolated cells,
in two steps:

```bash
python recipes/network_regenerate_events.py --full
python recipes/inputs_replay.py --full --events results/runs/network_events-<time>/b10-g51-s54340-constant.npz
```

The first command simulates the replay parent `b10-g51-s54340-constant` (2 to 4 minutes),
reconstructs every event that reached its 64 RS and 64 FS sampled neurons, checks them, and
prints the folder it wrote (`written: results/runs/network_events-<time>`); the second replays
that extract. This is one parent, a witness. Notebook 03's replay result (about 1.8 Hz less for
RS cells under the recorded arrivals than under mean-matched Poisson input) is a calculation
across the eight retained constant-input parents of graphs 51 and 52 (trial seeds 54340 to
54343), from their bundled per-neuron rates (`data/recurrent_inputs/replay_probes_b10.npz`).

### Regeneration witnesses

Three kinds of check appear in this repository and should not be confused:

* **re-aggregation of stored scores**: `recipes/network_rescore_d06.py` and
  `recipes/transfer_rescore.py` recompute every summary, interval and count from the bundled
  per-case losses; no trajectory is simulated;
* **recomputation of forecasts**: the notebooks and `recipes/transfer_forward_check.py` rerun
  the frozen models from bundled starts and inputs and compare the forecasts with the stored
  ones (agreement to about 1e-13);
* **regeneration of network runs** from the cohort files, compared with stored observations.
  The runs checked so far, on one Windows laptop (Python 3.11.15, NumPy 2.3.5, Brian 2.9.0 on
  its NumPy target), are:

| Regenerated | Compared with | What is compared | Result |
|---|---|---|---|
| sealed test, graph 111, `probe_constant`, trial 1 | `data/figure_cases/fig2_graph111.npz` | the whole 4 s observation (800 bins x nu_E, nu_I, W) | equal bit for bit |
| cells-to-network panel, graph 51 `oscillatory` trial 1, graph 52 `gaussian` trial 2 | `data/figure_cases/fig1_network_panel.npz` | the whole 4 s observation | equal bit for bit |
| transfer assessment, tau_e = 6 ms, graph 225, `g225_gaussian`, trial 1 | `data/figure_cases/transfer_cases.npz` | the trial's late [3, 4) s means of nu_E, nu_I and W | equal |
| training cohort, graph 115, `g115_pulses`, all 16 trials | `data/network_fits/training_panel.npz` | the trial mean of the future and its two starts | W and the 1 s start equal; rates within 7e-15, 20 ms start within 1.2e-13 |
| development cohort, graph 107, `g107_gaussian`, all 16 trials | `data/network_fits/development_panel.npz` | the trial mean and the two starts | within 5e-15 (mean), 4e-15 (1 s start), 1.1e-13 (20 ms start) |
| local-refit training, b_E = 0, graph 237, `probe_constant`, all 12 trials | `data/figure_cases/transfer_refit_panels.npz` | the trial mean and the 1 s start | mean equal; start within 4e-15 |
| `recipes/network_simulate_member.py --full` (the sealed run of graph 111, 10 s) | `data/recurrent_inputs/generator_member_reference.npz` | every stored array, spike counts and digests | equal bit for bit |
| `recipes/network_regenerate_events.py --full` and `inputs_replay.py --full` (parent `b10-g51-s54340-constant`) | the parent's stored identities, witnesses and replay rates | spike counts, start, input digests, per-neuron late rates; native replay; banks A/H, P/H (RS) and P (FS) | equal |

The trial means and starts differ in the last digits because the stored values were averaged in
another order of floating-point operations: the stored mean also differs by 5e-15 from NumPy's
mean of the stored trials. Before release, the maintainers also compared regenerated trials one
by one with the study's archive (not part of this repository): the 16 trials of the development
future above, the 12 of the local-refit future, development graph 108 `probe_evoked` trial 3 and
exposed-assessment graph 173 `tfr_exc` trial 1 were equal bit for bit.

These equalities hold for the arrays listed, in that environment. A spiking network can turn a
last-digit difference (another NumPy version, BLAS or processor) into different spikes; the
regenerated futures then differ from the stored ones by about the trial-to-trial noise, and
results computed from them should be compared statistically, not bit for bit.

## The cohort files

Each file in `data/cohorts/` describes one cohort in the same plain format:

| Field | Content |
|---|---|
| `title`, `purpose`, `used_by`, `data_in_this_repository` | what the cohort is for and where it is used |
| `circuit`, `conditions` | the network and the physiological condition(s): b_E (pA), tau_e and tau_i (ms) |
| `run`, `starts` | the simulation protocol and the past-only start rule(s) |
| `graphs`, `trials_per_future`, `counts` | the size of the cohort |
| `seed_rules`, `seeds` | the seed of every run: `initializer_seed[graph]` and `trial_seeds[graph][k - 1]` for trial k |
| `regeneration` | a command and the estimated cost |
| `futures` | every (graph, history) pair, one per line; the rows of the cohort's bundled arrays follow this order |
| `histories` | every history definition: `levels` (piecewise-constant u_E and u_I, Hz, from forecast time t in s) and `components` (waveforms added on top) |

A history definition, for example the constant probe:

```json
"probe_constant": {"family": "probe", "levels": {"E": [[0.0, 2.5]], "I": [[0.0, 0.0]]}, "components": []}
```

means u_E = 2.5 Hz and u_I = 0 Hz for the whole 4 s future (time 0 = the end of the
preparation). `drives.forecast_drive(definition)` gives the input a mean-field forecast
receives.

## The network cohorts

### Cells-to-network panel (`figure1_panel.json`)

* **Purpose.** The network reference of Figure 1 (notebook 02): forecasts of the mean field with
  the three cell-fitted responses are compared with these futures. Its constant and Gaussian
  runs of trial seeds 54340 to 54343 are the sixteen *replay parents* of notebook 03, whose
  recorded arrivals are replayed into isolated cells.
* **Composition.** b10 nominal; graphs 51 and 52; histories `constant`, `gaussian` (a 5 Hz
  asymmetric Gaussian pulse at 2 s) and `oscillatory` (a 5 Hz raised cosine from 1.8 s);
  8 trials. 48 runs.
* **Seeds.** Initializer 73102 (graph 51) and 73103 (graph 52); trial seeds 54340 to 54347
  for both graphs.
* **In this repository.** Every trial: `data/figure_cases/fig1_network_panel.npz`.
* **Regenerate.** `python recipes/network_simulate_cohort.py figure1_panel --graph 51 --history oscillatory --trial 1`.
  The events delivered to sampled neurons of a replay parent:
  `python recipes/network_regenerate_events.py --full`, then the replay command shown in
  [How a network run is made](#how-a-network-run-is-made).

### Training cohort (`training.json`)

* **Purpose.** The futures that theta_1, MF1-MLP-TF and X1-MLP are fitted to (their trial
  means). The learning curves of notebook 06 refit on subsets of its graphs, histories and
  trials.
* **Composition.** b10 nominal; 24 graphs (101-106, 115-122, 124-131, 133, 134); 12 histories
  per graph: ten drawn from ten families (step, ramp, pulses, train, Gaussian, irregular,
  multisine, constant, and abrupt and smooth paired E-I changes) and the two shared probes;
  196 distinct histories; 16 trials. 4,608 runs.
* **Seeds.** Initializer 751000 + graph; trial seed 6100000 + 100 (graph - 100) + k, k = 1..16.
* **In this repository.** `data/network_fits/training_panel.npz`: the trial mean of each of the
  288 futures (800 x 3) and its two past-only starts (1 s and 20 ms). This is all the network
  fits read: `python recipes/network_fit_theta1.py --full`, `network_fit_mlptf.py --full` and
  `network_fit_x1mlp.py --full` repeat the recorded fits from it.
* **Regenerate.** `python recipes/network_simulate_cohort.py training --graph 101 --history anchor_abrupt --trial 1`
  (one run; without `--trial 1`, the future's 16 trials); about 96 to 128 CPU-hours for the
  whole cohort.

### Development cohort (`development.json`)

* **Purpose.** Separate graphs on which the fits choose their stage ends (when to stop a
  training stage) and on which the X1-MLP starts and the learning curves are compared.
* **Composition.** b10 nominal; 6 graphs (107-109, 135-137); 8 histories per graph (step,
  Gaussian, irregular, oscillation, abrupt and smooth paired changes, the two probes);
  38 distinct histories; 16 trials. 768 runs.
* **Seeds.** As the training cohort.
* **In this repository.** `data/network_fits/development_panel.npz` (trial means and starts of
  the 48 futures); the 16-trial targets in `data/learners/trees.npz`.
* **Regenerate.** `python recipes/network_simulate_cohort.py development --graph 107 --history g107_gaussian --trial 1`
  (one run); about 16 to 21 CPU-hours for the whole cohort.

### Sealed test cohort (`sealed_test.json`)

* **Purpose.** The comparison of Figure 3 (notebook 04): 24 new graphs, simulated once after
  every model, rule and margin had been frozen, and scored once. The evoked probe of graph
  111 is also the reference of Figure 2 (notebook 03, section 8).
* **Composition.** b10 nominal; 24 graphs (111-114, 138-157); 6 histories per graph (step,
  Gaussian, irregular, oscillation drawn for the graph, and the two shared probes); 98
  distinct histories; 16 trials. 2,304 runs.
* **Seeds.** As the training cohort.
* **In this repository.** `data/figure_cases/d06_per_case.npz`: every model's loss on every
  future and trial, and the 16-trial sampling term; `fig2_graph111.npz`: every trial of
  graph 111. The other trial trajectories are not shipped.
* **Regenerate.** `python recipes/network_simulate_cohort.py sealed_test --graph 111 --history probe_constant --trial 1`;
  about 48 to 64 CPU-hours for the whole cohort.

### Exposed assessment (`exposed_assessment.json`)

* **Purpose.** The earlier assessment of the same frozen models, made before the sealed test
  was designed; its results were seen (hence *exposed*). It is where the calibration contrast
  is complete (notebook 04, section 7); the eight X1-MLP starts were scored on it; its
  excitatory- and inhibitory-share probes are the fast-transient probes of notebook 06.
* **Composition.** b10 nominal; 6 graphs (173-178); 7 histories shared by all six graphs
  (`audit_sharp`, `audit_smooth`, `g161_step`, `g166_irregular`, `probe_constant`, `tfr_exc`,
  `tfr_inh`); 16 trials. 672 runs.
* **Seeds.** As the training cohort.
* **In this repository.** `data/figure_cases/d06_exposed_assessment.npz` (per-future and
  per-trial losses); `data/learners/fast_transients.npz` (trial means of the share probes).
* **Regenerate.** `python recipes/network_simulate_cohort.py exposed_assessment --graph 173 --history tfr_exc --trial 1`.

### Transfer assessment (`transfer_assessment.json`)

* **Purpose.** Figure 4 (notebook 05): the frozen b10 models forecast networks whose
  physiology changed. Never used for fitting or selection.
* **Composition.** 14 conditions: nominal; b_E = 0, 5, 20, 30, 100 pA; tau_e = 4, 4.5, 5.5,
  6 ms; tau_i = 4, 4.5, 5.5, 6 ms. 12 graphs (225-236); 4 histories per graph (the constant
  probe and a Gaussian, an irregular and an oscillation history drawn for the graph);
  12 trials. Every condition repeats the same graphs, histories and seeds; each run makes its
  own preparation under its own physiology. 8,064 runs.
* **Seeds.** Initializer 751000 + graph; trial seed 6400000 + 100 (graph - 100) + k,
  k = 1..12.
* **In this repository.** `data/figure_cases/transfer_cases.npz`: every model's scores per
  condition and case, and the late [3, 4) s mean of every trial; trial means at b_E = 0 pA and
  tau_e = 6 ms in `transfer_refit_panels.npz`; plot traces of graph 225. J's forecasts of the
  same cases, made afterwards with this package, are in `data/figure_cases/transfer_joint.npz`
  (`python recipes/transfer_joint_forecasts.py --full` recomputes them; no network is simulated).
* **Regenerate.** `python recipes/network_simulate_cohort.py transfer_assessment --condition tauE6p0 --graph 225 --history g225_gaussian --trial 1`;
  about 168 to 224 CPU-hours for all 14 conditions.

### Local-refit training (`transfer_refit_training.json`)

* **Purpose.** At b_E = 0 pA and at tau_e = 6 ms, the 20 threshold coefficients of theta_1
  are refitted on these separate graphs and scored on the transfer assessment (notebook 05,
  section 7; `recipes/transfer_local_refit.py`).
* **Composition.** Conditions bE0 and tauE6p0; 4 graphs (237-240); 4 histories per graph;
  12 trials. 384 runs.
* **Seeds.** As the transfer assessment.
* **In this repository.** `data/figure_cases/transfer_refit_panels.npz`: trial means and
  starts of the 16 training futures of each condition, all the refit reads.
* **Regenerate.** `python recipes/network_simulate_cohort.py transfer_refit_training --condition bE0 --graph 237 --history probe_constant --trial 1`
  (one run).

## Isolated-cell data

**Purpose.** The transfer-function experiment: unconnected RS or FS cells receive independent
Poisson input at fixed rates f_e and f_i (per afferent; 400 excitatory and 100 inhibitory
afferents) with the adaptation held at a fixed W, and their firing rate is measured. These
rows train, select and test the cellular fits of notebook 02 (cellular quadratic, th_nn,
rate_nn_raw).

**Composition.** 2,297 conditions (RS: 1,130 training, 524 development, 100 final; FS: 292
training, 211 development, 40 final), each with 64 cells, 2 s discarded and 10 s measured,
0.1 ms steps. The final conditions were chosen from their coordinates only and simulated after
the fits were frozen. Protocol: `data/cells/fit_settings.json` (`cell_protocol`).

**In this repository.** `data/cells/cell_rows.csv`: per condition the rates, the held W, the
mean firing rate and its SD and SE across cells, the role and the stratum. The recipes
`recipes/cells_fit_*.py` refit the cellular models from it.

**Generator.** The rows were simulated with Brian 2 by the study's code.
`sciml_mf1.adex.simulate_cells` implements the same scheme in NumPy (notebook 01 uses it for
its teaching data); this repository does not check it against the stored rows, and the
per-cell spike counts are not shipped.

## Evidence from saved diagnostics (notebooks 03 and 06)

These simulations enter only through derived values (statistics, residuals, scores). The
notebooks recompute what these values support and state which numbers are extracted from the
study's records. Their identities are recorded in the files named below; this repository does
not regenerate them, and their raw records are available on request
([Getting the full data](#getting-the-full-data)).

| Simulations | Circuit, graphs, inputs, trials | Used for | Derived values in |
|---|---|---|---|
| Statistics-map networks | b10 graphs 58 and 59: stationary runs at eight constant inputs (u_E = 1.5, 2.5, 4.5 or 7.5 Hz with u_I = 0 or 0.5 Hz; two trial seeds each), and four evoked histories (`gaussian`, `oscillatory`, `dev_pulse_2`, `dev_osc_3hz`) | the recurrent-input statistics and the statistics map of C and G (notebook 03, sections 1 and 3) | `data/recurrent_inputs/arrival_statistics_b10.npz`, `statistics_map_points_b10.npz` |
| Evoked panel | b10 graphs 71 and 72: constant, Gaussian pulse, 5 Hz raised cosine; 16 trials (member names in the record); b100 cohorts of the same graphs | C and G against th_nn on fresh graphs (notebook 03, sections 4-5) | `evoked_panel_g71_g72_b10.npz`, `evoked_panel_record.json`, `joint_candidate_*` |
| b_E = 0 parents and forecast cohorts | b_E = 0 graphs 73 and 74 (16 constant-input runs); forecast cohorts of graphs 73-75 and 76-77, 16 trials | the compensation at b_E = 0 (notebook 03, section 6) | `b0_*.json` in `data/recurrent_inputs/` |
| Controlled-input cells | isolated RS and FS cells under correlated, paired or renewal input laws, 64 cells per condition | the C and G response fits and the conductance and drive-distance tests (notebook 03, sections 3 and 7) | `controlled_cells.npz`, `conductance_*.json`, `drive_renewal_cells.json`, `b0_common_cells.json` |
| Learner-validation panels | b10 selection panels of the X1 starts (graphs 161-166 and 167-172) and the priming panel (graphs 181-186; also at N = 5,000 neurons); the known-field (teacher) problems simulate mean fields, not the network | notebook 06 | `data/learners/*.json` |

## Mean-field runs without a network (notebook 07)

The optional notebook 07 couples nine copies of each frozen mean-field model on a 3 × 3 grid.
No spiking network was simulated for it. `data/coupled_grid/` holds the excitatory rates of
its 132 mean-field runs at three nodes, with the design and one record per run
([`data/README.md`](data/README.md)). They can be regenerated here:
`python recipes/coupled_grid_rerun.py --check` integrates one case per kind of model with this
package and compares it with the bundled trajectory, and `--all` does so for every case.

## Getting the full data

The raw outputs of every run listed here (5 ms observations of every trial, spike counts,
external input, and for the cells the per-cell spike counts) are available on request from
the authors: Yannaël Bossard, yannael.bossard@ens-paris-saclay.fr. Please name the cohort (the
file name in `data/cohorts/`) and, if you need only part of it, the graphs, histories or
conditions.
