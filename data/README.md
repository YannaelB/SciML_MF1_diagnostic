# The bundled data

Everything the notebooks and recipes read, in eight folders. All files are reference material:
nothing in the repository writes here (new results go to `results/runs/`). Units: rates in Hz,
the adaptation W in pA, times in seconds unless stated; network trajectories are on 5 ms bins
with the channels (nu_E, nu_I, W). How the simulations behind these files were made, and how to
regenerate them, is in [`DATASETS.md`](../DATASETS.md). The frozen models are in
`results/checkpoints/` (one JSON record per model; `joint_response/frozen.json` holds the
candidate, statistics map and declared domain of J).

Every file was extracted from the retained, hash-checked study records of the ongoing MesoReduce
project; the notebooks recompute the numbers they show from these files and compare them with
the recorded values. A few JSON records are edited copies (e.g., changing the names which
were sometimes non-readable (or private) for external readers).
Their numbers, seeds and digests are unchanged.
In `coupled_grid/branches.json`, a SHA-256 under `lab_identity` is the digest of
the original laboratory record and `checkpoint_sha256` the digest of the checkpoint file of
this repository; the two differ for one edited copy
(`results/checkpoints/cells/theta1_fit_erfc-main-zero.json`).

Licence: these data, the frozen parameters and checkpoints of `results/checkpoints/` and the
figures are under CC BY 4.0 ([`LICENSE-DATA`](../LICENSE-DATA)); the software is under the
MIT License.

## `cohorts/`: who was simulated

One file per network cohort: purpose, circuit and conditions, graphs, history definitions,
trials and every seed. Format and contents: [`DATASETS.md`](../DATASETS.md#the-cohort-files).

| File | Cohort |
|---|---|
| `figure1_panel.json` | the cells-to-network panel of Figure 1 (graphs 51, 52) |
| `training.json` | training cohort of the network fits (24 graphs) |
| `development.json` | development cohort of the network fits (6 graphs) |
| `sealed_test.json` | sealed test cohort of Figure 3 (24 graphs); its graph 111 is also the probe of Figure 2 |
| `exposed_assessment.json` | exposed six-graph assessment (graphs 173-178) |
| `transfer_assessment.json` | physiological transfer of Figure 4 (14 conditions, 12 graphs) |
| `transfer_refit_training.json` | training graphs of the two local refits (237-240) |

## `network_fits/`: the data of the network fits

| File | Contents | Used by |
|---|---|---|
| `training_panel.npz` | for the 288 training futures (rows in the order of `cohorts/training.json`): `trial_mean` (288 x 800 x 3, mean of 16 trials), `start_1s` and `start_20ms` (past-only starts), `graph`, `history`. The 4,608 single runs behind it are in the extended data (`network_fits/training_trials.npz`), from which `recipes/archive_recompute_scores.py` rebuilds these arrays | `recipes/network_fit_*.py --full` |
| `development_panel.npz` | the same for the 48 development futures | `recipes/network_fit_mlptf.py`, `network_fit_x1mlp.py --full` |

## `cells/`: isolated cells (notebook 02)

| File | Contents |
|---|---|
| `cell_rows.csv` | the 2,297 isolated-cell conditions: cell type, role (train, development, final), stratum, input rates f_e and f_i (Hz per afferent), held W, mean firing rate with its SD and SE over the `n_cells` simulated cells (128, or 256 for 24 conditions: two pooled batches) |
| `fit_settings.json` | the recorded settings of the cellular fits (losses, weights, regularization grids, starts, MLP grid, optimizer, selection rules, seeds) and the cell simulation protocol |
| `retained_fit_summary.json` | what the retained cellular fits recorded (objectives, coefficients, MLP grid results, held-out errors), to compare with a refit |

## `figure_cases/`: per-case results behind the figures and scores (notebooks 02 to 05)

| File | Contents |
|---|---|
| `fig1_network_panel.npz`, `.json` | Figure 1 network panel: every trial (2 graphs x 3 histories x 8 trials x 800 bins x 3), the starts, the identities and the stored scores |
| `fig1_frozen_forecasts.npz` | the stored forecasts of the three cell-fitted responses on that panel |
| `d06_cases.json` | sealed comparison: the 144 futures, the history definitions, the forecast keys with their validity, support exits, origin offsets and the stored scores |
| `d06_per_case.npz` | sealed comparison, one row per future: each model's loss, per-trial losses, late error, channel RMSE and evoked-change errors; the 16-trial sampling term; the 1 s starts; the disjoint-block losses |
| `fig2_graph111.npz` | graph 111 of the sealed comparison: its six futures with all 16 trials, the drive, the start and the eleven stored forecasts (Figures 2 and 3) |
| `d06_exposed_assessment.npz`, `.json` | exposed six-graph assessment: per-future and per-trial losses of every model and of every X1-MLP start, identities, validity, stored losses and the bank selection record |
| `transfer_cases.npz`, `.json` | physiological transfer, one value per condition (14), case (48) and model: loss, RMSE, late means, validity; SNN late means of every trial; the sampling term; the starts; conditions, cases, history definitions, unavailable scores and stored summaries |
| `transfer_traces.npz` | plot traces of graph 225 (trial mean and SE, stored forecasts) under seven conditions |
| `transfer_joint.npz`, `.json` | J (joint response) on the same 14 conditions and 48 cases, made with this package (`recipes/transfer_joint_forecasts.py`), not extracted: loss, RMSE, late means, validity and valid bins per case; time outside each support, first support exit and stop time; the whole forecasts of graph 225 at four settings for the rerun check; the sidecar holds the model identity, one outcome per case, the stop reasons and the record of the cluster run |
| `transfer_refit_panels.npz` | the local refits at b_E = 0 pA and tau_e = 6 ms: trial means and starts of the 48 assessment and 16 training futures, refit losses and late means |

## `recurrent_inputs/`: the network's input and the input-statistics models (notebook 03)

| File | Contents |
|---|---|
| `arrival_statistics_b10.npz`, `arrival_statistics_record.json` | lag covariances of the recurrent arrivals at 128 E and 128 I target neurons of the statistics-map networks (graphs 58, 59), and the recorded Fano factors and E-I delays |
| `replay_events_b10-g51-s54340.npz` | the events delivered to 64 sampled RS neurons of one replay parent over [8, 10) s (counts per 0.1 ms tick, start states, spikes) |
| `replay_probes_b10.npz`, `replay_ledger_record.json` | matched replay of the replay parents: late firing rates of 64 RS and 64 FS targets under recorded and Poisson input; the recorded group means |
| `replay_witness_b10.npz` | exact-replay witnesses: two targets per population, their network state and spikes over the first 0.2 s |
| `generator_reference.json`, `generator_member_reference.npz`, `.json`, `generator_replay_parent_reference.npz`, `generator_event_example.npz`, `.json` | references of the network generator: one sealed run (all its arrays and digests), the sixteen replay parents (spike counts, late means, sampled targets) and a short event example; read by `recipes/network_simulate_member.py` and `network_regenerate_events.py` |
| `controlled_cells.npz` | the 2,297 isolated-cell conditions of the C and G response fits (916 reused independent-input conditions and 1,381 under a generated input law): rates f_e and f_i, held W, the law (recurrent rates, pair rate `c`, pair delay, modulation depth `a_e` and correlation time), measured rate and SE over `n_cells` cells (64, 128 or 256), role, stratum and origin |
| `response_fit_record.json` | recorded scores and settings of the C and G response fits |
| `statistics_map_points_b10.npz`, `statistics_map_record.json` | training points and recorded fits of the statistics map |
| `cg_forecasts_nb03.npz` | the C and G forecasts of section 4, made with this package (their graph-111 evoked runs are the C and G curves of Figure 2) |
| `evoked_panel_g71_g72_b10.npz`, `evoked_panel_record.json` | fresh graphs 71 and 72: SNN trial means and SD under three histories with the stored forecasts; starts, members and response metrics |
| `limiting_case_g111.npz`, `limiting_case_record.json` | graph 111 of the sealed comparison under the two probes: SNN mean and SE, the C, G and th_nn forecasts and their strict stops |
| `joint_response_g111.npz`, `joint_response_g111.json` | J, the joint response of section 5, on the graph-111 evoked probe (Figure 2, section 8): one new forecast of the frozen model made with the laboratory's implementation (800 bins, bin-edge states, start) and its record (identity, case, integration, support events, the checks of that run, code provenance); `recipes/inputs_joint_forecast.py` reruns it with this package |
| `joint_response_lab_points.json` | values of the laboratory's implementation of J, given each transfer setting's cells, at the 168 observed late states of the transfer cohort and at states on both sides of declared bounds: the independent reference of `sciml_mf1.joint_response` (tests, notebook 05) |
| `joint_candidate_b100_w.npz`, `joint_candidate_record.json` | the joint response on six b100 cohorts: W trials and forecasts, and the recorded development gates |
| `b0_consistency_record.json`, `b0_common_cells.json`, `b0_open_loop_parents.json`, `b0_replay_ledger.json`, `b0_forecast_late_bias.json` | the b_E = 0 study (section 6): consistency matrix, common cell conditions, parent states with open-loop residuals, the exact-replay ledger and the forecast biases |
| `g2_ablation_record.json`, `g2_ablation_support.npz` | the fixed-coefficient ablation of section 6.1, made executable (`recipes/inputs_ablation.py`): the fixed records of the G2 candidate (cell responses, statistics map, renewal and dispersion laws, 7 nodes per axis), the drive and the 16 observed states without adaptation; and the calibration-support points its support flags are computed from. The retained evaluations it is compared with are in `b0_open_loop_parents.json` |
| `conductance_matched_moments.json`, `conductance_renewal_cells.json`, `drive_renewal_cells.json` | the conductance and drive-distance cell tests (section 7) |

## `joint_calibration/`: the measurements J was calibrated on (`recipes/inputs_fit_joint.py`)

| File | Content |
|---|---|
| `record.json` | what every array is (unit, shape, order), the counts and the declared settings of the original calibration |
| `training_runs.npz` | the 40 stationary training networks (graphs 58 and 59; b_E = 0, 10, 30, 60, 100 pA): state and input of each run; for 128 sampled neurons per population the recurrent arrival rates, mean conductance, E-I covariance summaries and E-arrival voltage variance; panel-weighted lag curves of the arrival counts; the spike count of every neuron in four 1 s quarters |
| `renewal_curves.npz` | 320 lag curves (0.5 to 20 ms) of the recurrent inhibitory arrival counts beyond Poisson (160 stationary networks, two target populations), with the rates that normalize them |
| `controlled_cells.npz` | one row per designed condition of isolated cells at held adaptation (1,392; 1,348 simulated): cell type, operating point, family and level of the input law, role, the law's parameters, number of cells, rate, SD and SE, and the moments the original code computed (reference) |
| `cell_realisations.npz` | the spike count of each of the 27,456 simulated cells (condition, block, count in the measurement window and in its first half) |
| `lab_reference.json` | values the original code computed from the same measurements (per-run descriptors, dispersion rows, the two renewal fits with their costs, the decisions of the cell fits). A verification reference: no fit reads it |

[`DATASETS.md`](../DATASETS.md#calibration-data-of-j-datajoint_calibration) gives the
composition by family and what the published fit uses.

## `learners/`: the learner validation (notebook 06)

| File | Contents |
|---|---|
| `known_flow.json` | known-field (teacher) recovery: the historical gates and the later task-matched controls, per seed |
| `convergence.json` | stage ends and per-iteration traces of the frozen fits and of the X1 starts; the sampling contributions |
| `learning_curves.json` | development losses of every learning-curve fit (training subsets, status) |
| `architecture.json` | one layer of 16 against two layers of 32, and the ridge screen |
| `start_bank.json` | the X1 starts with a changed initialization, the selection and the 20 s stability check |
| `trees.json`, `trees.npz` | boosted-tree and discrete-step MLP check: design, one-bin losses, recursive 4 s forecasts and targets of the 48 development futures |
| `safeguards.json` | step halving, constant-drive roots and 20 s rollouts, refused stage ends, pulse responses |
| `fast_transients.json`, `fast_transients.npz` | the first milliseconds after the share probes: starts, drive and SNN means; the priming panel and the conductance controls |

## `coupled_grid/`: nine coupled mean-field nodes (notebook 07, Figure 5)

Mean-field runs of the frozen models; no network was simulated for these files.

| File | Contents |
|---|---|
| `branches.npz` | excitatory rate nu_E (Hz, 5 ms bin means over 4 s of forecast time) of the run with the pulse and of the matched run without it, at the stimulated corner, the centre and the opposite corner of the 3 x 3 grid. `free_pulse`, `free_control`: 12 runs x 6 link strengths x 3 sites x 800 bins, every node sends its own rate. `prescribed_pulse`, `prescribed_control`: 12 x 5 x 3 x 800, every link leaving the stimulated corner carries one prescribed waveform. `broadcast_pulse`, `broadcast_control`: that waveform (800 bins). `k_link_free`, `k_link_prescribed`: the strengths (0, 4, 8, 16, 24, 32 afferents per link; the prescribed-source runs start at 4). The 12 runs are the frozen models in the order of the sidecar, the three MF1-MLP-TF initialisations separately |
| `branches.json` | axes, units and branches; the design (grid, coupling rule, pulse with the digest of its held values, start, preparation, source modes, numerics); the 12 models with their checkpoints and digests; one record per case (132): source file of the laboratory bundle and its digest, RK4 step, policy, validity, baseline class, time outside each calibration range, range of the external drive and the readouts the laboratory notebook recorded; the recorded choice of the reference strength, the training ranges of the learned models, the declared state box of J and the laboratory's step-halving changes of the readouts; `python recipes/coupled_grid_rerun.py --check` reruns one case per kind of model with this package |
