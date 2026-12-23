# Datasets: what was simulated, and how to make it again

Every result of this repository rests on simulations of a spiking network (and of isolated
cells). This page says, for each simulated dataset, **what it is for**, **what it is made of**,
**what this repository holds of it** and **how to regenerate it**. The repository ships the
small, derived data the notebooks need (per-case scores, trial means, a few whole trials); it
does not ship the trajectories of every run (quite heavy, but we detail how to precisely
regenerate every runs). The seven network cohorts are fully specified
here and in `data/cohorts/` and can be simulated again; the trials, forecasts and calibration
records that were retained are in an optional extended data archive deposited on
Zenodo ([Getting the full data](#getting-the-full-data), at the end of this page, says what
it holds and what was never retained). Setup: [README, Setup](README.md#setup).
Which results a reader can recompute directly
from the bundled files, refit, or regenerate by simulation is summarized in
[README, What can be reproduced](README.md#what-can-be-reproduced).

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
| Isolated cells, independent input | the transfer-function data of the cellular fits | 2,297 conditions, 297,088 cell realisations (128 per condition, 256 for 24 of them) | — | rate, SD and SE of every condition | `data/cells/` |
| Isolated cells, generated input laws | the transfer-function data of C and G | 2,297 conditions, 209,728 cell realisations (916 conditions reused from the row above; 1,381 new ones with 64 or 128 cells) | — | rate and SE of every condition, with its input law | `data/recurrent_inputs/controlled_cells.npz` |
| Calibration data of J | the measurements J was calibrated on: input statistics of training networks and isolated cells under declared input laws | 40 stationary network runs; 320 lag curves of recurrent inhibition; 1,348 simulated cell conditions, 27,456 cell realisations (16 or 32 per condition) | 40 | per-neuron arrival summaries and spike counts of the runs; the spike count of every cell | `data/joint_calibration/` |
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

### Regeneration codes

**Regenerate runs:** `recipes/network_simulate_cohort.py` reads a cohort file and simulates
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
  The runs checked, on one Windows laptop (Python 3.11.15, NumPy 2.3.5, Brian 2.9.0 on
  its NumPy target), with this public repository, are:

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

* **Purpose:** The network reference of Figure 1 (notebook 02): forecasts of the mean field with
  the three cell-fitted responses are compared with these futures. Its constant and Gaussian
  runs of trial seeds 54340 to 54343 are the sixteen *replay parents* of notebook 03, whose
  recorded arrivals are replayed into isolated cells.
* **Composition:** b10 nominal; graphs 51 and 52; histories `constant`, `gaussian` (a 5 Hz
  asymmetric Gaussian pulse at 2 s) and `oscillatory` (a 5 Hz raised cosine from 1.8 s);
  8 trials. 48 runs.
* **Seeds:** Initializer 73102 (graph 51) and 73103 (graph 52); trial seeds 54340 to 54347
  for both graphs.
* **In this repository:** Every trial: `data/figure_cases/fig1_network_panel.npz`.
* **Regenerate:** `python recipes/network_simulate_cohort.py figure1_panel --graph 51 --history oscillatory --trial 1`.
  The events delivered to sampled neurons of a replay parent:
  `python recipes/network_regenerate_events.py --full`, then the replay command shown in
  [How a network run is made](#how-a-network-run-is-made).

### Training cohort (`training.json`)

* **Purpose:** The futures that theta_1, MF1-MLP-TF and X1-MLP are fitted to (their trial
  means). The learning curves of notebook 06 refit on subsets of its graphs, histories and
  trials.
* **Composition:** b10 nominal; 24 graphs (101-106, 115-122, 124-131, 133, 134); 12 histories
  per graph: ten drawn from ten families (step, ramp, pulses, train, Gaussian, irregular,
  multisine, constant, and abrupt and smooth paired E-I changes) and the two shared probes;
  196 distinct histories; 16 trials. 4,608 runs.
* **Seeds:** Initializer 751000 + graph; trial seed 6100000 + 100 (graph - 100) + k, k = 1..16.
* **In this repository:** `data/network_fits/training_panel.npz`: the trial mean of each of the
  288 futures (800 x 3) and its two past-only starts (1 s and 20 ms). This is all the network
  fits read: `python recipes/network_fit_theta1.py --full`, `network_fit_mlptf.py --full` and
  `network_fit_x1mlp.py --full` repeat the recorded fits from it.
* **In the extended data:** The 4,608 runs, trial by trial:
  `network_fits/training_trials.npz` of `network_observations_and_forecasts` (288 futures x
  16 trials x 2,000 bins of 5 ms x 3 channels: the 6 s preparation and the 4 s future of every
  run at the original precision, with the adaptation of each trial at the 6 s edge, the trial
  seeds and the digests recorded with each run). `python recipes/archive_recompute_scores.py
  --data-root PATH` rebuilds the 288 references and both starts of the panel above from these
  runs and compares them with the bundled arrays (largest difference 1e-13). No notebook
  reads this file.
* **Regenerate:** `python recipes/network_simulate_cohort.py training --graph 101 --history anchor_abrupt --trial 1`
  (one run; without `--trial 1`, the future's 16 trials); about 96 to 128 CPU-hours for the
  whole cohort.

### Development cohort (`development.json`) 
(equivalent to 'Validation cohort' in ML terminology)

* **Purpose:** Separate graphs on which the fits choose their stage ends (when to stop a
  training stage) and on which the X1-MLP starts and the learning curves are compared.
* **Composition:** b10 nominal; 6 graphs (107-109, 135-137); 8 histories per graph (step,
  Gaussian, irregular, oscillation, abrupt and smooth paired changes, the two probes);
  38 distinct histories; 16 trials. 768 runs.
* **Seeds:** As the training cohort.
* **In this repository:** `data/network_fits/development_panel.npz` (trial means and starts of
  the 48 futures); the 16-trial targets in `data/learners/trees.npz`.
* **Regenerate:** `python recipes/network_simulate_cohort.py development --graph 107 --history g107_gaussian --trial 1`
  (one run); about 16 to 21 CPU-hours for the whole cohort.

### Sealed test cohort (`sealed_test.json`)

* **Purpose:** The comparison of Figure 3 (notebook 04): 24 new graphs, simulated once after
  every model, rule and margin had been frozen, and scored once. The evoked probe of graph
  111 is also the reference of Figure 2 (notebook 03, section 8).
* **Composition:** b10 nominal; 24 graphs (111-114, 138-157); 6 histories per graph (step,
  Gaussian, irregular, oscillation drawn for the graph, and the two shared probes); 98
  distinct histories; 16 trials. 2,304 runs.
* **Seeds:** As the training cohort.
* **In this repository:** `data/figure_cases/d06_per_case.npz`: every model's loss on every
  future and trial, and the 16-trial sampling term; `fig2_graph111.npz`: every trial of
  graph 111. The other trial trajectories are not shipped.
* **Regenerate:** `python recipes/network_simulate_cohort.py sealed_test --graph 111 --history probe_constant --trial 1`;
  about 48 to 64 CPU-hours for the whole cohort.

### Exposed assessment (`exposed_assessment.json`)

* **Purpose:** The earlier assessment of the same frozen models, made before the sealed test
  was designed; its results were seen (hence *exposed*). It is where the calibration contrast
  is complete (notebook 04, section 7); the eight X1-MLP starts were scored on it; its
  excitatory- and inhibitory-share probes are the fast-transient probes of notebook 06.
* **Composition:** b10 nominal; 6 graphs (173-178); 7 histories shared by all six graphs
  (`audit_sharp`, `audit_smooth`, `g161_step`, `g166_irregular`, `probe_constant`, `tfr_exc`,
  `tfr_inh`); 16 trials. 672 runs.
* **Seeds:** As the training cohort.
* **In this repository:** `data/figure_cases/d06_exposed_assessment.npz` (per-future and
  per-trial losses); `data/learners/fast_transients.npz` (trial means of the share probes).
* **Regenerate:** `python recipes/network_simulate_cohort.py exposed_assessment --graph 173 --history tfr_exc --trial 1`.

### Transfer assessment (`transfer_assessment.json`)

* **Purpose:** Figure 4 (notebook 05): the frozen b10 models forecast networks whose
  physiology changed. Never used for fitting or selection.
* **Composition:** 14 conditions: nominal; b_E = 0, 5, 20, 30, 100 pA; tau_e = 4, 4.5, 5.5,
  6 ms; tau_i = 4, 4.5, 5.5, 6 ms. 12 graphs (225-236); 4 histories per graph (the constant
  probe and a Gaussian, an irregular and an oscillation history drawn for the graph);
  12 trials. Every condition repeats the same graphs, histories and seeds; each run makes its
  own preparation under its own physiology. 8,064 runs.
* **Seeds:** Initializer 751000 + graph; trial seed 6400000 + 100 (graph - 100) + k,
  k = 1..12.
* **In this repository:** `data/figure_cases/transfer_cases.npz`: every model's scores per
  condition and case, and the late [3, 4) s mean of every trial; trial means at b_E = 0 pA and
  tau_e = 6 ms in `transfer_refit_panels.npz`; plot traces of graph 225. J's forecasts of the
  same cases, made afterwards with this package, are in `data/figure_cases/transfer_joint.npz`
  (`python recipes/transfer_joint_forecasts.py --full` recomputes them; no network is simulated).
* **Regenerate:** `python recipes/network_simulate_cohort.py transfer_assessment --condition tauE6p0 --graph 225 --history g225_gaussian --trial 1`;
  about 168 to 224 CPU-hours for all 14 conditions.

### Local-refit training (`transfer_refit_training.json`)

* **Purpose:** At b_E = 0 pA and at tau_e = 6 ms, the 20 threshold coefficients of theta_1
  are refitted on these separate graphs and scored on the transfer assessment (notebook 05,
  section 7; `recipes/transfer_local_refit.py`).
* **Composition:** Conditions bE0 and tauE6p0; 4 graphs (237-240); 4 histories per graph;
  12 trials. 384 runs.
* **Seeds:** As the transfer assessment.
* **In this repository:** `data/figure_cases/transfer_refit_panels.npz`: trial means and
  starts of the 16 training futures of each condition, all the refit reads.
* **Regenerate:** `python recipes/network_simulate_cohort.py transfer_refit_training --condition bE0 --graph 237 --history probe_constant --trial 1`
  (one run).

## Isolated-cell data

**Purpose:** The transfer-function experiment: unconnected RS or FS cells receive independent
Poisson input at fixed rates f_e and f_i (per afferent; 400 excitatory and 100 inhibitory
afferents) with the adaptation held at a fixed W, and their firing rate is measured. These
rows train, select and test the cellular fits of notebook 02 (cellular quadratic, th_nn,
rate_nn_raw).

**Composition:** 2,297 conditions (RS: 1,130 training, 524 development, 100 final; FS: 292
training, 211 development, 40 final). A *condition* is one `(cell type, f_e, f_i, W)`; a
*realisation* is one cell simulated at that condition with its own random arrivals, 2 s
discarded and 10 s measured, 0.1 ms steps. The cells were simulated in batches of 64 per
condition, and two batches were pooled: 2,273 conditions have 128 realisations and 24
conditions have 256 (the column `n_cells`), 297,088 realisations in all. The 1,422 training
conditions are the ones the cellular fits read. The final conditions were chosen from their
coordinates only and simulated after the fits were frozen. Protocol:
`data/cells/fit_settings.json` (`cell_protocol`).

**In this repository:** `data/cells/cell_rows.csv`: per condition the rates, the held W, the
mean firing rate and its SD and SE across the pooled cells, their number, the role and the
stratum. The recipes `recipes/cells_fit_*.py` refit the cellular models from it.

**Generator:** The rows were simulated with Brian 2 by the study's code, and their random
arrivals are not regenerated here. `sciml_mf1.adex.simulate_cells` implements the same scheme
in NumPy (notebook 01 uses it for its teaching data).
`python recipes/cells_regenerate_check.py --full` repeats the measurement protocol on 48
stored conditions with new random arrivals and compares the rates with the stored ones: on the
laptop that built this repository every difference was below three standard errors and no
group showed a bias (about 1 minute; `--quick`: 8 conditions, 20 s). The check is statistical,
not bit for bit.

## Isolated-cell data under generated input laws (C and G)

**Purpose:** The cells that C and G are fitted to (notebook 03, section 3): the same
held-adaptation experiment, but the cell receives arrivals that follow the input law of the
paper instead of independent Poisson trains. External arrivals stay independent Poisson;
recurrent arrivals contain excitatory-inhibitory pairs at rate `c` (the inhibitory event
`delay_ms` after the excitatory one) and unpaired excitatory arrivals whose rate is modulated
by a random telegraph signal of depth `a_e` and correlation time `tau_c_ms`.

**Composition:** 2,297 conditions and 209,728 realisations, in three parts:

| Part | Conditions | Realisations per condition | Realisations |
|---|---:|---:|---:|
| Independent-input rows reused from the table above (column `origin` = `adr0017`; same measurements, not simulated again) | 916 | 128 (256 for 8) | 118,272 |
| New conditions of the first C / G calibration (`adr0022`), including 48 derivative-check conditions at 128 | 628 | 64 (128 for 48) | 43,264 |
| New conditions of its refinement (`adr0023`) | 753 | 64 | 48,192 |

The response fits read the 1,435 conditions of the roles `train` and `extension` that are not
stress controls (550 of them reused independent-input rows); `validation` rows choose the
ridge; `confirmation` rows were simulated after the fits were frozen. The operating points of
the new conditions were taken from states of the training and development networks of the
calibration study and of model forecasts on them; no state of a final network was read. Of
the 1,381 new conditions, 318 have independent input (no pairs, no modulation) and 260 are
strong-correlation stress controls that no fit reads.

**In this repository:** `data/recurrent_inputs/controlled_cells.npz`: per condition the rates
`f_e`, `f_i`, the held `w_pa`, the law (`lambda_rec_e`, `lambda_rec_i`, `c`, `delay_ms`, `a_e`,
`tau_c_ms`), the measured `rate` and `se`, `n_cells`, the role, the stratum and the origin.
`python recipes/inputs_fit_response.py --full` refits C, G and the two controls from it.

**Generator:** The lab generator drew, for each cell, per-tick counts of pairs, unpaired and
external arrivals and added them to the conductances of a Brian 2 cell at held adaptation
(0.1 ms steps, 2 s discarded, 10 s measured). `sciml_mf1.calibration.generate_arrivals` draws
arrivals with the same law and `sciml_mf1.replay.replay` is the NumPy cell;
`python recipes/cells_regenerate_check.py --full` measures 48 stored conditions of this table
again with new random arrivals (same result as above: every difference below three standard
errors).

## Calibration data of J (`data/joint_calibration/`)

**Purpose:** The measurements behind the published J (notebook 03, section 5 onwards;
Figures 2 and 4). `python recipes/inputs_fit_joint.py --full` refits J from them
([below](#how-each-cell-level-transfer-function-was-calibrated)). `record.json` in the folder
describes every array, its unit and order, and the declared settings of the original study.

**Composition:**

| File | What was simulated | In the file |
|---|---|---|
| `training_runs.npz` | 40 stationary networks: graphs 58 and 59, b_E = 0, 10, 30, 60 and 100 pA (8 runs each: the eight constant inputs u_E = 1.5, 2.5, 4.5 or 7.5 Hz with u_I = 0 or 0.5 Hz, spread over the two graphs and two trial seeds), 10 s, statistics over [6, 10) s | per run and target population, for 128 sampled neurons: recurrent arrival rates, mean conductance, the summed E-I count covariance and its centre of mass, the voltage variance carried by E arrivals; panel-weighted lag curves of the E and I arrival counts (0 to 25 ms); the spike count of every neuron in four 1 s quarters |
| `renewal_curves.npz` | 160 stationary networks of the earlier stationary-transfer study (graphs 58 and 59, the same five b_E values), two target populations each | 320 lag curves (0.5 to 20 ms) of the recurrent inhibitory arrival counts beyond Poisson, with the inhibitory rate and the unpaired rate that normalize them |
| `controlled_cells.npz`, `cell_realisations.npz` | isolated RS and FS cells at held adaptation, 2 s discarded and 10 s measured at 0.1 ms, in blocks of 8 cells with one random stream per block (2 blocks, or 4 for the FS conditions of families A and B) | one row per designed condition (1,392; 1,348 simulated, 44 pair probes recorded as infeasible and never clipped) with its input law, rate, SD and SE; and the spike count of each of the 27,456 simulated cells |

The cell conditions sit at 120 operating points (anchors) taken from neuron states of the
training networks (80 training and 40 validation anchors), in five families:

| Family | Input | Simulated conditions | Cell realisations |
|---|---|---:|---:|
| A | independent Poisson, both intensities times m and both event weights divided by m (m = 0.75, 1, 1.25, 1.6, 2) | 600 | 13,440 |
| B | zero-delay E-I pairs that lower the voltage variance to r2 = 0.8, 0.625 or 0.5 of the independent one | 316 | 7,104 |
| C | the paired, slowly modulated law of the anchor's network | 120 | 1,920 |
| D | C with renewal (regular) unpaired inhibition: the law of J | 120 | 1,920 |
| E | replay of recorded recurrent trains (1 s discarded, 3 s measured): witnesses, never fitted | 192 | 3,072 |

The published fit (called F3 in the records) uses, at the training anchors, the native
independent condition (A, m = 1), the feasible pair probes (B) and the network-law
conditions (D): 48 + 83 + 48 = 179 RS and 32 + 54 + 32 = 118 FS conditions. The same families
at the validation anchors (108 RS, 79 FS conditions) choose the ridge. The scaled conditions
with m different from 1 never enter F3: at equal voltage moments they give a different rate
from the pair probes (the collapse test of the original procedure), which is why the pair
probes were retained.

**In this repository:** All of the above, 2.4 MB. `lab_reference.json` holds the values the
original code computed from the same measurements; it is a verification reference and is not
read by a fit.

**Generator:** The networks and cells are not simulated again by a recipe. The network runs
follow [How a network run is made](#how-a-network-run-is-made); the cells follow the
held-adaptation protocol of the other cell tables, with arrivals generated under the law of
each row (`sciml_mf1.calibration.generate_arrivals` implements the same laws for the teaching
calibration of notebook 01). The per-run statistics files of the 40 networks are part of the
extended data ([Getting the full data](#getting-the-full-data)). No dense spike or arrival
train of these runs was retained by the original study.

## How each cell-level transfer function was calibrated

Six transfer functions of the paper are fitted to isolated cells, never to a network
trajectory (C, G and J also use input statistics measured on training networks). Each block below gives the definition, the code, the data, the start, the loss,
the optimizer, the selection, the result and the command that repeats the fit. *Inherited*
names what a recipe reads from a recorded study value instead of estimating it again. The
calibrations of notebook 01 (its teaching fit and its optional from-scratch calibration of G
and J, `sciml_mf1.calibration`) are separate, smaller experiments on new simulations; they
show the procedure and are not the published fits.

**Cellular quadratic** (`quad_start`)

* *Definition:* F = alpha erfc((V_thr - mu_V) / (sqrt(2) sigma_V)) / (2 tau_V), with V_thr a
  quadratic polynomial of the three normalized voltage moments: ten coefficients and one
  prefactor alpha per cell type. Code: `transfer_functions.QuadraticErfc`,
  `transfer_functions.membrane_moments`; fit: `fit_cells.fit_quadratic`.
* *Data:* The independent-input table: 1,130 RS and 292 FS training conditions are fitted,
  524 and 211 development conditions choose the ridge, 100 and 40 final conditions are only
  scored.
* *Starts:* Three per ridge value: the least-squares fit of the thresholds obtained by
  inverting the erfc on each row (alpha = 1); an earlier quadratic of the project
  (*inherited*: `results/checkpoints/cells/released_quadratic_start.json`); and a 5 %
  random perturbation of the first (seed 91001).
* *Loss and optimizer:* Rate mean squared error (Hz^2) with equal total weight per design
  stratum, plus a ridge on the six second-order coefficients, ridge in {0, 1e-6, 1e-4, 1e-2};
  alpha in [0.25, 4]; SciPy trust-region least squares with an analytic Jacobian. The start
  with the lowest training objective is kept; the development error chooses the ridge.
* *Result:* Ridge 0 for both cell types; alpha 1.199 (RS) and 1.333 (FS); held-out weighted
  RMSE 0.69 Hz (RS) and 0.59 Hz (FS). Record: `results/checkpoints/cells/quad_start_b10.json`.
* *Command:* `python recipes/cells_fit_quadratic.py --full` (1 s). On the laptop that built
  this repository the refitted coefficients equal the frozen ones exactly.

**Neural threshold** (`th_nn`)

* *Definition:* The same erfc expression with V_thr = g(V, S, T) mV, g a one-hidden-layer tanh
  network. Code: `transfer_functions.NeuralThreshold`; fit: `fit_cells.fit_neural`.
* *Data:* The same rows, weights and roles as the cellular quadratic.
* *Inherited:* alpha is frozen at the cellular quadratic's value for each cell type.
* *Starts:* Two random starts per grid point (seed 91001): Gaussian weights, uniform hidden
  biases, output bias at the weighted mean inverted threshold.
* *Loss and optimizer:* The same rate error plus a ridge on the weights; grid of hidden width
  {16, 32} and ridge {1e-6, 1e-3}; trust-region least squares, at most 2,000 evaluations. The
  development error chooses width, ridge and start.
* *Result:* Hidden width 16 for both cell types; held-out weighted RMSE 0.07 Hz (RS) and
  0.11 Hz (FS). Record: `results/checkpoints/cells/th_nn_b10.json`.
* *Command:* `python recipes/cells_fit_th_nn.py --full` (16 fits, about 5 minutes).

**Neural rate** (`rate_nn_raw`)

* *Definition:* F = softplus(g(z)) Hz, g the same kind of network and z the standardized raw
  inputs (f_e, f_i, W); no voltage moments, no erfc, no prefactor. Code:
  `transfer_functions.NeuralRate`; fit: `fit_cells.fit_neural`.
* *Data, starts, loss, optimizer, selection:* As `th_nn`; the output bias starts at the
  inverse softplus of the weighted mean training rate; nothing is inherited from another fit.
* *Result:* Hidden width 32 and ridge 1e-6 for both cell types; held-out weighted RMSE
  0.08 Hz (RS) and 0.15 Hz (FS). Record: `results/checkpoints/cells/rate_nn_raw_b10.json`.
* *Command:* `python recipes/cells_fit_rate_nn.py --full` (16 fits, a few minutes).

**C and G** (input-statistics transfer functions)

* *Definition:* G keeps the erfc and the quadratic threshold and replaces the voltage moments
  by generalized moments of the input law (pairs lower the variance, the slow modulation
  raises it). C keeps the classical moments and adds three terms to the threshold that vanish
  for independent input. Code: `input_statistics.generalized_moments`,
  `input_statistics.ArmTF`, `input_statistics.StatisticsMap`; fits:
  `fit_input_statistics.fit_response` and `fit_input_statistics.fit_map`.
* *Data of the response fit:* The table of cells under generated input laws
  ([above](#isolated-cell-data-under-generated-input-laws-c-and-g)): 937 RS and 498 FS
  conditions are fitted, 297 and 196 validation conditions choose the ridge, 32 and 16
  confirmation conditions were simulated after the freeze.
* *Data of the statistics map:* The paired fraction rho and the modulation depth a_e measured
  on the recurrent arrivals of 128 excitatory and 128 inhibitory neurons of two training
  graphs (58, 59) at b_E = 10 pA: one point per stationary run (8 constant inputs x 2 graphs x
  2 trial seeds = 32 runs, last 4 s) and one per 50 ms window of 8 evoked cohorts (4 histories
  x 2 graphs, 8 trials each = 64 runs). `data/recurrent_inputs/statistics_map_points_b10.npz`.
* *Inherited:* The measured points of the map (the estimation of rho and a_e from raw
  arrivals is not repeated by a recipe; `sciml_mf1.calibration.estimate_input_statistics`
  implements the estimators for the from-scratch calibration of notebook 01); the pair delay
  (0.7 ms for excitatory and 0.6 ms for inhibitory targets) and the correlation time of the
  modulation (about 2.2 ms), which are training-run averages stored in
  `data/recurrent_inputs/statistics_map_record.json` and in the rows of the cell table.
* *Start:* The least-squares fit of the thresholds obtained by inverting the erfc on each row.
* *Loss and optimizer:* Rate mean squared error over the fitted rows (stress controls weigh
  0), ten threshold coefficients, alpha in [0.25, 4] and, for C, the three input-law terms;
  ridge on the non-affine coefficients in {0, 1e-4, 1e-2}, chosen on the validation rows;
  trust-region least squares, at most 4,000 evaluations. The map: weighted least squares
  (weights: trial-seconds) of `upper * sigmoid(polynomial)` with a ridge 1e-4, the structure
  chosen by leaving one training graph out.
* *Result:* C: ridge 0, alpha 1.136 (RS) and 1.269 (FS); G: ridge 1e-4 and alpha 1.176 (RS),
  ridge 0 and alpha 1.314 (FS). Map: rho is a quadratic and a_e a linear function of the
  standardized (nu_E, nu_I, q_rec). Record: `results/checkpoints/input_statistics/frozen.json`.
* *Commands:* `python recipes/inputs_fit_response.py --full` and
  `python recipes/inputs_fit_map.py --full` (seconds). On the laptop that built this
  repository both reproduce the frozen coefficients exactly.

**J** (joint generalized-moment response)

* *Definition:* The erfc with a ten-coefficient quadratic threshold and the prefactor fixed
  at 1, on generalized moments of an input law that adds two things to the law of G: regular
  (renewal) unpaired inhibition, and a second-order correction of the mean voltage. The
  population rate is the average of this cell response over a 9 x 9 Gauss-Hermite grid of
  per-neuron recurrent inputs, whose spread follows a dispersion law of the presynaptic
  rates. Code: `joint_response.JointResponse` (the model); `fit_joint_response` (this
  calibration); `calibration` (the estimators, shared with the teaching calibration).
* *Data:* [`data/joint_calibration/`](#calibration-data-of-j-datajoint_calibration): 40
  training networks, 320 inhibitory lag curves, 1,348 simulated cell conditions.
* *Input statistics:* Per target population: the E-I pair delay is the centre of mass of the
  E-I count covariance within 5 ms, averaged over runs; the paired fraction of each run
  follows at that delay; the correlation time and depth of the slow modulation come from a
  least-squares fit of each run's excitatory lag curve. The statistics map sends the network
  state (nu_E, nu_I, q_rec) to the paired fraction and the depth: `upper * sigmoid` of a
  quadratic, weighted least squares, ridge from {1e-4, 1e-2, 1} by leaving one graph out.
  The dispersion law CV^2 = a nu_E^c is a straight-line fit, in logarithms, to the
  sampling-corrected spread of the neurons' rates.
* *Renewal law:* One pooled least-squares fit of the 320 lag curves (lags 0.5 to 20 ms, every
  curve the same weight): rate factor h, gamma shape k and dead time, from the declared start
  (h = 1.3, k = 2, dead time 5 ms).
* *Cell response:* Rate mean squared error over the fitted conditions (179 RS, 118 FS); ridge
  on the non-affine threshold coefficients from {0, 1e-4, 1e-2}, chosen on the validation
  conditions (108 RS, 79 FS); start: the least-squares fit of the thresholds obtained by
  inverting the erfc on the firing conditions; trust-region least squares, at most 4,000
  evaluations. Three nested fits are made (F1: independent conditions; F2: + pair probes; F3:
  + the network law).
* *Selection:* F3 has the lowest validation error on the network-law conditions for both
  cell types (RS 0.55 Hz against 2.58 for F1; FS 2.51 Hz against 12.34) and is the fit of the
  published J; its gain over F1 is resolved for FS and not for RS (24 validation conditions).
  The corrected mean voltage is adopted for both cell types.
* *Result:* Ridge 0.01 for both cell types; training RMSE 0.72 Hz (RS) and 2.02 Hz (FS). Pair
  delay 1.2 ms (excitatory targets) and 0.5 ms (inhibitory targets); correlation time 3.0 and
  2.9 ms; CV^2 = 0.090 nu_E^1.46 (excitatory sources) and 0.257 nu_E^0.47 (inhibitory
  sources); renewal law h = 1.54, k = 1.00, dead time 7.81 ms. Record:
  `results/checkpoints/joint_response/frozen.json`.
* *Inherited:* Decisions taken upstream on material that is not bundled, read as declared
  settings: the quadratic structure of the map and the constancy of the timing in b_E (chosen
  in the earlier stationary-transfer study on its 160 networks); the choice of renewal over
  Poisson unpaired inhibition (input statistics of the 40 networks: joint squared relative
  error 0.0089 against 0.0471) and of a fitted over a pinned dead time (a leave-one-b_E-out
  test of the earlier renewal study); the unpaired rate that normalizes each lag curve
  (computed with the earlier map and bundled); the boxes of the declared operating domain;
  the numerical settings. The recipe prints this list.
* *Command:* `python recipes/inputs_fit_joint.py --full` (about 30 s; `--quick` about 10 s).
  No published value is a target or a start, and the frozen model is opened only after the
  fits. The refit returns the frozen thresholds within 1e-13 mV, the map coefficients within
  3e-7, the pair delays exactly, the correlation times within 1e-7 (relative) and the
  dispersion law exactly; with the dead time pinned at 5 ms the renewal fit is unique and
  agrees to 2e-9.
* *One fitted quantity is not unique:* With the dead time fitted, the renewal objective has
  one local minimum per 6.25 microseconds of dead time (the binned model samples a density
  that jumps at the dead time at 16 points per 0.1 ms tick), in a flat valley: between 7.6 and
  8.0 ms the cost changes by 0.5 %, against 34 % for a dead time of 5 ms. Where the optimizer
  stops depends on rounding. The published fit stopped at 7.81 ms (h = 1.54, k = 1.00); the
  recipe, from the same start, stops at 7.92 ms (h = 1.47, k = 0.97) with a cost 0.1 % lower.
  The objective evaluated at the published law equals the cost recorded by the original fit
  to all digits, so the data and the objective are those of the original. The rates of J
  under the two laws differ by 0.07 Hz on average and at most 0.16 Hz (E) and 0.08 Hz (I) at
  the 40 training-network states. The recipe therefore compares the costs and the rates, and
  shows the three numbers without judging them.
* *Teaching calibration:* `python recipes/inputs_calibrate_from_scratch.py --full` and the last
  cell of notebook 01 run the same estimators on new simulations with a small budget (preset:
  16 network runs and 640 cell conditions of 8 cells). They show the procedure; they do not
  return the published J.


## Mean-field runs without a network (notebook 07, Figure 5)

Notebook 07 couples nine copies of each frozen mean-field model on a 3 × 3 grid.
No spiking network was simulated for it. `data/coupled_grid/` holds the excitatory rates of
its 132 mean-field runs at three nodes, with the design and one record per run
([`data/README.md`](data/README.md)). They can be regenerated here:
`python recipes/coupled_grid_rerun.py --check` integrates one case per kind of model with this
package and compares it with the bundled trajectory, and `--all` does so for every case.

## Getting the full data

This repository holds the compact data its notebooks and recipes need. Beyond it, a reader
has three sources, from the most direct to the least.

**1. Regenerate.** Every run of the seven network cohorts is defined in `data/cohorts/` and
can be simulated again with `recipes/network_simulate_cohort.py`
([regeneration witnesses](#regeneration-witnesses)). The recorded arrivals of a replay parent
regenerate with `recipes/network_regenerate_events.py`, and sample conditions of the
isolated-cell tables with `recipes/cells_regenerate_check.py`.

**2. The extended data** (optional). Three archives are deposited on Zenodo under the DOI
[10.5281/zenodo.25465858](https://doi.org/10.5281/zenodo.25465858). Each archive stands
alone, with a README (what each file is, which statement of the paper it supports, how to
read it) and a manifest (size, SHA-256, content, units, axis order and origin of every file).

| Archive (size unpacked) | What it holds | Finest level |
|---|---|---|
| `network_observations_and_forecasts` (396 MB) | The single trials of the seven cohorts: cells-to-network panel (48 runs, the whole 10 s), training (4,608, the whole 10 s), development (768), sealed test (2,304), exposed assessment (672), transfer assessment (8,064) and local-refit training (384). The trial means of the training cohort. The forecast of every model variant on every future, with its recorded validity. Run identities and the original score records | one trial: nu_E, nu_I and W on 5 ms bins |
| `calibration_and_mechanistic_experiments` (200 MB) | Independent-input cells: the per-cell spike counts of the conditions simulated for this study. Cells of C and G: the per-condition tables of the two studies. Statistics-map networks: the input statistics of the calibration runs, per sampled target neuron. J: the 40 training-run files, the 70 cell batches, design, fits and gate records. Recorded-input replay: per-target rates of the b10 parents and three event histories. The study without adaptation and its ablation. The conductance and drive-distance cell tests. The calibration-efficiency controls (the reduced calibration "Lean C" and the recalibration at p = 0.04) | per cell, per sampled neuron or per condition, as retained |
| `learner_validation` (300 MB) | Known-teacher recovery: verdicts, fit records and held-out trajectories of the recovery studies. Training curves and initialization: fit records, per-future and per-graph losses of the pilot, architecture, ridge and learning-curve fits. The eight X1-MLP initializations: records, stage ends, forecasts and trials of the selection graphs, the 20 s stability check. Numerical controls: step halving of the mean fields and of the network. Alternative learners. The first milliseconds and the priming experiment. Transfer controls: the development runs with the conductance integral kept, the local-refit records. The coupled grid: the runs at K_link 0, 16 and 32 and the tables of both studies. The declared protocols of the studies | fit records and scores; trials where the study kept them |

`python recipes/archive_recompute_scores.py --data-root PATH` rebuilds every per-future loss
of Figures 3 and 4, and the references and starts of the training cohort, from the first
archive. The other two are read directly (NumPy and JSON); their READMEs give, statement by
statement, the file and the field to read.


**Never retained.** Spike trains, membrane traces and dense arrival trains of the network
runs were not kept: 5 ms observations and per-neuron or per-population statistics are the
most detailed records that exist, apart from the arrival events of the replay parents, which
regenerate exactly. For the cells of C and G only the rate, SD and SE of each condition were
kept, not per-cell values.
