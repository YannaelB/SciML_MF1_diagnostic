# Source guide: `src/sciml_mf1/`

This guide maps the package for external readers who start from a notebook or a recipe and want the code behind it. It first lists the call paths the notebooks and recipes follow, then indexes every function and class of each module, grouped by the operation they support. Every name links to its definition line; the equations, units, array shapes and implementation details are in the module and function docstrings at those links and are not repeated here. Names with a leading underscore are private helpers, listed for completeness only.

Notebooks: [01 transfer function basics](../../notebooks/01_transfer_function_basics.ipynb), [02 cells to network](../../notebooks/02_cells_to_network.ipynb), [03 recurrent input replay](../../notebooks/03_recurrent_input_replay.ipynb), [04 network fits](../../notebooks/04_network_fits.ipynb), [05 physiological transfer](../../notebooks/05_physiological_transfer.ipynb), [06 learner validation](../../notebooks/06_learner_validation.ipynb), [07 coupled node transmission](../../notebooks/07_coupled_node_transmission.ipynb). Recipes are the scripts in `recipes/`. Units: a state `(nu_E, nu_I, W)` is in Hz, Hz and pA wherever it is stored or plotted; the transfer functions work in SI internally ([`__init__.py`](__init__.py)).

## Reader paths

1. **Define, simulate and observe one SNN run:** [`circuit.b10`](circuit.py#L81) or [`circuit.condition`](circuit.py#L127) (one of the 14 [`TRANSFER_CONDITIONS`](circuit.py#L109)) gives the circuit; [`drives.simulation_drive`](drives.py#L160) turns a history definition into the 10 s drive (6 s preparation, then the 4 s history); [`network.simulate`](network.py#L505) runs the Brian 2 network for one graph, trial and initializer seed and returns a [`network.Run`](network.py#L475); [`network.member_arrays`](network.py#L682) reduces it to the 5 ms observation (spike counts, `nu_E`, `nu_I`, `W`); [`observation.past_only_start`](observation.py#L51) averages the trials of one graph into the forecast start `x0`. A model receives the same history in forecast time from [`drives.forecast_drive`](drives.py#L165).
   - Simulator vs observation: `simulate` integrates every neuron on 0.1 ms ticks and keeps raw evidence (spike ticks, per-step mean adaptation); `member_arrays` and [observation.py](observation.py) define what a forecast is compared with (5 ms bins, past-only start, loss).
   - Used by [recipes/network_simulate_member.py](../../recipes/network_simulate_member.py), [recipes/network_simulate_cohort.py](../../recipes/network_simulate_cohort.py) (which also calls `past_only_start`) and [recipes/network_regenerate_events.py](../../recipes/network_regenerate_events.py). The notebooks do not run the SNN, except the optional last cell of notebook 01 (path 9); they load its bundled observations with [`data.load_npz`](data.py#L46).
2. **Strict first-order forecast from a cellular transfer function:** [`transfer_functions.load_response`](transfer_functions.py#L519) reads a stored record with a circuit and returns a response ([`QuadraticErfc`](transfer_functions.py#L154), [`NeuralThreshold`](transfer_functions.py#L356), [`NeuralRate`](transfer_functions.py#L437) or [`TVBSimPair`](transfer_functions.py#L263)); [`mf1.rollout`](mf1.py#L42) integrates MF1 from the starts `x0` under [`drives.forecast_drive`](drives.py#L165) drives, calling only the response's `population_rates`, and returns 5 ms bin averages and `valid_bins`.
   - Strict: a trajectory stops at the first evaluation the response flags (outside its calibration box, or undefined) or at the first inadmissible state; later bins are NaN and nothing is clipped. [`mf1.origin_offset`](mf1.py#L155) reuses the rollout for the past-only level offset of one graph.
   - Used by notebooks [01](../../notebooks/01_transfer_function_basics.ipynb), [02](../../notebooks/02_cells_to_network.ipynb), [04](../../notebooks/04_network_fits.ipynb) (which builds [`QuadraticErfc.from_record`](transfer_functions.py#L170) directly), [05](../../notebooks/05_physiological_transfer.ipynb), [06](../../notebooks/06_learner_validation.ipynb); [recipes/transfer_common.py](../../recipes/transfer_common.py), [recipes/transfer_forward_check.py](../../recipes/transfer_forward_check.py).
3. **Input-statistics forecasts C and G:** [`input_statistics.load_model`](input_statistics.py#L830) loads a frozen arm (`"C"`, `"G"`, `"pooled"` or `"independent"`) for a circuit as an [`InputStatisticsModel`](input_statistics.py#L743); [`input_statistics.forecast`](input_statistics.py#L892) integrates RK4 at 0.5 ms, and every stage calls [`input_statistics.drift`](input_statistics.py#L870), which evaluates [`InputStatisticsModel.evaluate`](input_statistics.py#L770): the law from [`StatisticsMap.law`](input_statistics.py#L581), the rate from [`ArmTF.rate`](input_statistics.py#L475), the support from [`CalibrationSupport.check`](input_statistics.py#L702).
   - Strict vs diagnostic (`policy`): strict stops at the first support flag ([`SOFT_FLAGS`](input_statistics.py#L87)) or hard flag ([`HARD_FLAGS`](input_statistics.py#L88)); diagnostic continues through support flags as a labelled extrapolation and still stops on hard flags, inadmissible states or inputs and non-finite values. A diagnostic run also reports where the strict policy stops on the same trajectory (`strict_valid_bins`, `strict_stop`).
   - Used by notebooks [03](../../notebooks/03_recurrent_input_replay.ipynb), [04](../../notebooks/04_network_fits.ipynb), [05](../../notebooks/05_physiological_transfer.ipynb); [recipes/transfer_forward_check.py](../../recipes/transfer_forward_check.py).
   - J (joint response): [`joint_response.load_model`](joint_response.py#L764) reads the frozen record with a circuit as a [`JointResponse`](joint_response.py#L531); [`joint_response.response`](joint_response.py#L779) evaluates it at given states (open loop) and [`joint_response.forecast`](joint_response.py#L811) integrates it with the same integrator under a third policy, `declared_domain`: support flags are recorded and continued, and the forecast stops on a hard flag or outside the declared operating boxes ([`DeclaredDomain`](joint_response.py#L447)). Used by notebooks [03](../../notebooks/03_recurrent_input_replay.ipynb) (section 8) and [05](../../notebooks/05_physiological_transfer.ipynb); [recipes/inputs_joint_forecast.py](../../recipes/inputs_joint_forecast.py), [recipes/transfer_joint_forecasts.py](../../recipes/transfer_joint_forecasts.py).
4. **Learned forecasts (guarded):** [`learned.load_checkpoint`](learned.py#L540) verifies a checkpoint (content digest, architecture, solver) and returns a [`learned.Model`](learned.py#L489); [`learned.forecast`](learned.py#L709) samples the held drive ([`learned.drive_steps`](learned.py#L696)), integrates [`learned.guarded_rollout`](learned.py#L589) (RK4, 0.5 ms) and labels every rollout with [`learned.rollout_records`](learned.py#L645).
   - Guarded, not strict: a learned field has no calibration support, so its forecast is checked against physical bounds (finite, rates in [0, 200] Hz, `W` in [0, 1000] pA; reason codes [`learned.REASONS`](learned.py#L71)). An invalid forecast is integrated to the end and never clipped; its valid prefix and first reason are recorded. Given a `circuit`, MF1-MLP-TF uses that circuit's `b_E`; X1-MLP reads no circuit parameter.
   - Used by notebooks [04](../../notebooks/04_network_fits.ipynb), [05](../../notebooks/05_physiological_transfer.ipynb), [06](../../notebooks/06_learner_validation.ipynb); [recipes/network_fit_mlptf.py](../../recipes/network_fit_mlptf.py), [recipes/transfer_forward_check.py](../../recipes/transfer_forward_check.py).
5. **Cellular fits (isolated-cell rates):** [`fit_cells.load_rows`](fit_cells.py#L60) and [`fit_cells.table`](fit_cells.py#L72) give the rows of one cell type and role; [`fit_cells.fit_quadratic`](fit_cells.py#L345) fits the cellular quadratic (starts from [`threshold_targets`](fit_cells.py#L199) and [`fit_threshold_only`](fit_cells.py#L222), refined by [`fit_rate_quadratic`](fit_cells.py#L248), stored by [`quadratic_record`](fit_cells.py#L323)); [`fit_cells.fit_neural`](fit_cells.py#L582) fits `th_nn` or `rate_nn_raw` through [`fit_mlp`](fit_cells.py#L485); [`fit_cells.rate_errors`](fit_cells.py#L101) scores a response on held rows; [`transfer_functions.load_response`](transfer_functions.py#L519) reads the records back.
   - The C/G counterpart uses controlled cells under generated input laws: [`fit_input_statistics.load_rows`](fit_input_statistics.py#L73), [`fit_input_statistics.fit_response`](fit_input_statistics.py#L226), [`fit_input_statistics.row_scores`](fit_input_statistics.py#L332), [`fit_input_statistics.support_record`](fit_input_statistics.py#L348); the statistics map is fitted on training-network points with [`fit_input_statistics.load_points`](fit_input_statistics.py#L441) and [`fit_input_statistics.fit_map`](fit_input_statistics.py#L599).
   - Used by notebooks [01](../../notebooks/01_transfer_function_basics.ipynb), [02](../../notebooks/02_cells_to_network.ipynb) (fit_cells) and [03](../../notebooks/03_recurrent_input_replay.ipynb) (fit_input_statistics); [recipes/cells_fit_quadratic.py](../../recipes/cells_fit_quadratic.py), [recipes/cells_fit_th_nn.py](../../recipes/cells_fit_th_nn.py), [recipes/cells_fit_rate_nn.py](../../recipes/cells_fit_rate_nn.py), [recipes/inputs_fit_response.py](../../recipes/inputs_fit_response.py), [recipes/inputs_fit_map.py](../../recipes/inputs_fit_map.py).
6. **Network fits (SNN trajectories):** theta_1: [`fit_network.Theta1Objective`](fit_network.py#L74) turns the 20 threshold corrections into residuals of strict [`mf1.rollout`](mf1.py#L42) forecasts (the base corrected through [`QuadraticErfc.shifted`](transfer_functions.py#L185); a stopped forecast is charged [`FAILURE_RESIDUAL`](fit_network.py#L51) on its missing bins); [`fit_network.fit_theta1`](fit_network.py#L239) refines the zero and perturbed starts with [`fit_network.refine_theta1`](fit_network.py#L203). Learned fields: [`fit_network.default_spec`](fit_network.py#L809) and [`fit_network.lm_plan`](fit_network.py#L760) define a run; [`fit_network.run_fit`](fit_network.py#L857) fits the scaling ([`Normalizer.from_training`](learned.py#L129)), builds the field ([`new_field`](fit_network.py#L784)) and, per stage, compiles a [`Problem`](fit_network.py#L305) ([`compile_problem`](fit_network.py#L334)), minimizes the [`RolloutObjective`](fit_network.py#L474) with [`fit_lm`](fit_network.py#L616) and judges the stage end with guarded 4 s rollouts ([`judge`](fit_network.py#L833)); its record carries the selected [`learned.checkpoint_record`](learned.py#L517). [`fit_network.choose_bank`](fit_network.py#L1063) chooses one X1-MLP among several starts; [`fit_network.teacher_panel`](fit_network.py#L1014) builds a known-answer panel.
   - Cellular vs network fit: [fit_cells.py](fit_cells.py) fits the rates of isolated cells; [fit_network.py](fit_network.py) fits the autonomous 4 s forecast to network trial means, with the loss of [`observation.common_loss`](observation.py#L72) ([0.2, 4) s, frozen scales).
   - Used by notebooks [04](../../notebooks/04_network_fits.ipynb), [06](../../notebooks/06_learner_validation.ipynb); [recipes/network_fit_theta1.py](../../recipes/network_fit_theta1.py), [recipes/network_fit_mlptf.py](../../recipes/network_fit_mlptf.py), [recipes/network_fit_x1mlp.py](../../recipes/network_fit_x1mlp.py), [recipes/transfer_local_refit.py](../../recipes/transfer_local_refit.py).
7. **Scoring against the SNN:** [`observation.common_loss`](observation.py#L72) gives the loss of each future (scaled squared error over [0.2, 4) s with the frozen [`SCALES`](observation.py#L41)); [`observation.family_loss`](observation.py#L225) averages the losses of a family's members; [`observation.planned_contrast`](observation.py#L238) forms the graph-paired contrast `a - b` with the completeness rule and [`readings`](observation.py#L187) at [`MARGINS`](observation.py#L180); [`observation.t_interval`](observation.py#L106), [`observation.graph_means`](observation.py#L100), [`observation.mean_over_graphs`](observation.py#L220) and [`observation.within_graph_se`](observation.py#L297) give the graph-level statistics.
   - [`observation.paired_contrast`](observation.py#L120) (the simpler graph-paired contrast with a `withheld` flag) and [`observation.sampling_term`](observation.py#L87) (finite-trial sampling contribution of a trial-mean reference) are not called by a notebook or recipe; notebooks 04 to 06 read precomputed sampling contributions from bundled data.
   - Used by notebooks [04](../../notebooks/04_network_fits.ipynb), [05](../../notebooks/05_physiological_transfer.ipynb), [06](../../notebooks/06_learner_validation.ipynb); [recipes/network_rescore_d06.py](../../recipes/network_rescore_d06.py), [recipes/transfer_rescore.py](../../recipes/transfer_rescore.py), [recipes/transfer_local_refit.py](../../recipes/transfer_local_refit.py).
8. **Isolated cells and replay:** [`adex.simulate_cells`](adex.py#L60) measures isolated-cell rates under independent Poisson input at a held `W` (NumPy; the transfer-function experiment). For recorded input, [`network.replay_targets_of`](network.py#L921) names the sampled neurons, [`network.target_arrivals`](network.py#L779) reconstructs every event delivered to them during a [`network.Run`](network.py#L475), and [`network.replay_targets`](network.py#L799) replays those events into isolated Brian 2 cells (native replay reproduces the network's spikes). [`replay.replay`](replay.py#L151) is the NumPy isolated cell fed recorded counts or [`replay.poisson_counts`](replay.py#L293); [`replay.window_rates`](replay.py#L285) and [`replay.paired_difference`](replay.py#L320) compare the two input laws.
   - Used by notebooks [01](../../notebooks/01_transfer_function_basics.ipynb) (simulate_cells) and [03](../../notebooks/03_recurrent_input_replay.ipynb) (replay); [recipes/network_regenerate_events.py](../../recipes/network_regenerate_events.py), [recipes/inputs_replay.py](../../recipes/inputs_replay.py).
9. **From-scratch calibration of G and J (teaching budget):** [`calibration.plan`](calibration.py#L244) checks a design (circuit, seed, workers, graphs, drive histories, trials, controlled-cell budget) and returns a [`calibration.Plan`](calibration.py#L146); [`calibration.simulate_training_networks`](calibration.py#L491) runs the training networks with [`network.simulate`](network.py#L505) and keeps the recurrent arrivals of sampled neurons ([`calibration.observe_run`](calibration.py#L402)); [`calibration.estimate_input_statistics`](calibration.py#L804) estimates the pair fraction and delay, the slow modulation, the statistics map ([`fit_input_statistics.fit_map`](fit_input_statistics.py#L599)), the renewal law of inhibition and the rate dispersion; [`calibration.measure_controlled_cells`](calibration.py#L1506) generates arrivals under five laws ([`calibration.generate_arrivals`](calibration.py#L1423)) and measures isolated cells with [`replay.replay`](replay.py#L151); [`calibration.fit_models`](calibration.py#L1837) fits G ([`fit_input_statistics.fit_response`](fit_input_statistics.py#L226)) and J ([`calibration.fit_joint_response`](calibration.py#L1671)) and saves two records that [`input_statistics.load_model`](input_statistics.py#L830) and [`joint_response.load_model`](joint_response.py#L764) read; [`calibration.heldout_table`](calibration.py#L2013) compares the reloaded models with the reserved operating points.
   - From scratch: the data and every fitted quantity are new (runs, statistics, map, renewal and dispersion laws, cell rates, thresholds, supports, declared domain); the circuit, the equations and the declared conventions of the estimators are reused. Operating points of the `assessment` role are drawn first and never enter a fit, a ridge choice, a support or the declared domain. A quantity the design cannot identify raises [`calibration.CalibrationError`](calibration.py#L136) or is reported as a `NOTE:` line ([`calibration.describe_statistics`](calibration.py#L1105)).
   - Used by notebook [01](../../notebooks/01_transfer_function_basics.ipynb) (last cell, off by default) and [recipes/inputs_calibrate_from_scratch.py](../../recipes/inputs_calibrate_from_scratch.py).

10. **Published calibration of J, refitted from its measurements:** [`fit_joint_response.load`](fit_joint_response.py#L127) reads the measurements of the original calibration (`data/joint_calibration/`: 40 training networks, 320 lag curves of recurrent inhibition, 1,348 simulated controlled-cell conditions with the spike count of each of their 27,456 cells); [`fit_joint_response.refit`](fit_joint_response.py#L916) runs the three stages: the input statistics of the networks ([`fit_delay`](fit_joint_response.py#L573), [`run_pairing`](fit_joint_response.py#L590), [`fit_slow_time`](fit_joint_response.py#L620), [`run_depth`](fit_joint_response.py#L649), [`fit_statistics_map`](fit_joint_response.py#L750), [`fit_dispersion`](fit_joint_response.py#L821)), the renewal law of unpaired inhibition ([`fit_renewal_law`](fit_joint_response.py#L874)) and the cell response of RS and FS ([`fit_cell_response`](fit_joint_response.py#L459)); [`fit_joint_response.compare`](fit_joint_response.py#L1108) and [`fit_joint_response.rate_differences`](fit_joint_response.py#L1018) set the result beside the frozen J, which no fit reads.
   - This is the calibration of the J used in the paper. Path 9 is a teaching calibration on new, small simulations; both share the estimators of [calibration.py](calibration.py). Decisions taken upstream on material that is not bundled are listed in [`INHERITED`](fit_joint_response.py#L92); the tolerances of the comparison and their reasons in [`TOLERANCES`](fit_joint_response.py#L1065) and [`TOLERANCE_REASONS`](fit_joint_response.py#L1077) (the renewal law with a fitted dead time has several local minima and is judged by its cost, not by its three numbers).
   - Used by [recipes/inputs_fit_joint.py](../../recipes/inputs_fit_joint.py).
11. **Fixed-coefficient ablation of G2:** [`joint_response_g2.load_model`](joint_response_g2.py#L465) reads the fixed records of G2, an earlier joint-response candidate (not J), as a [`G2Response`](joint_response_g2.py#L265); [`joint_response_g2.ablation`](joint_response_g2.py#L475) evaluates the five retained configurations ([`Configuration`](joint_response_g2.py#L122): full response, averaging over heterogeneous inputs off, E-I pairing off, inhibitory regularity off, independent-input control) in open loop at the 16 observed states of networks without adaptation; [`joint_response_g2.contributions`](joint_response_g2.py#L512) gives, per state, the full response minus each ablated one.
   - Each contribution is a single ablation at fixed coefficients; the three do not form a unique additive decomposition.
   - Used by [recipes/inputs_ablation.py](../../recipes/inputs_ablation.py); notebook [03](../../notebooks/03_recurrent_input_replay.ipynb) (section 6.1) reads the stored evaluations of the same experiment.
12. **Pulse transmission on the 3 x 3 grid of coupled mean fields:** [`coupled_grid.load_nodes`](coupled_grid.py#L418) wraps one frozen model as identical nodes ([`ClassicalNodes`](coupled_grid.py#L269), [`InputLawNodes`](coupled_grid.py#L321), [`LearnedNodes`](coupled_grid.py#L373)); [`coupled_grid.run_pair`](coupled_grid.py#L882) integrates the coupled preparation, then the pulse run and its matched no-pulse run with [`coupled_grid.integrate`](coupled_grid.py#L541) (fixed-step RK4 with delayed excitatory projections between neighbours, [`neighbour_matrix`](coupled_grid.py#L205)) and returns a [`Pair`](coupled_grid.py#L760); [`coupled_grid.readouts`](coupled_grid.py#L1093) reads the evoked response at the stimulated, adjacent and far nodes ([`peak`](coupled_grid.py#L1054), [`area`](coupled_grid.py#L1040), [`ratio`](coupled_grid.py#L1082), [`waveform_distance`](coupled_grid.py#L1128)); [`coupled_grid.load_bundle`](coupled_grid.py#L1253) loads the retained waveforms of the 132 cases (`data/coupled_grid/`) and [`coupled_grid.compare`](coupled_grid.py#L1260) sets a rerun beside them.
   - Used by notebook [07](../../notebooks/07_coupled_node_transmission.ipynb) and [recipes/coupled_grid_rerun.py](../../recipes/coupled_grid_rerun.py).

## Modules

### [circuit.py](circuit.py)

b10 cell, synapse and topology parameters, and the one-parameter transfer conditions (SI units).

**Parameters**
- [`Cell`](circuit.py#L24): one conductance-based AdEx cell type (frozen dataclass).
- [`Circuit`](circuit.py#L55): the RS and FS cell types, network sizes, connection probability and expected afferents `K`.
  - [`cell`](circuit.py#L67) cell type by name; [`b_e`](circuit.py#L71) RS adaptation increment (A); [`tau_w`](circuit.py#L76) RS adaptation time constant (s).

**Build a circuit**
- [`b10`](circuit.py#L81): the b10 reference circuit, optionally with one changed `b_E`, `tau_e` or `tau_i`.
- [`condition`](circuit.py#L127): the circuit of one named condition of [`TRANSFER_CONDITIONS`](circuit.py#L109).
- [`with_cells`](circuit.py#L132): the same field changed on both cell types.

### [drives.py](drives.py)

The delivered known E/I input histories and their sampling convention: a 6 s preparation, then a 4 s history, every non-constant waveform sampled and held on a 0.5 ms clock.

**Waveforms**
- [`Channel`](drives.py#L33): one waveform (constant, pulse, ramp, asymmetric Gaussian, raised cosine) on one external pool.
  - [`evaluate`](drives.py#L47) value at given times, sampled at the left edge of each hold.
- [`Drive`](drives.py#L80): a named sum of channels giving `(u_E, u_I)` in Hz.
  - [`evaluate`](drives.py#L86) drive at given times; [`on_bins`](drives.py#L93) mean per 5 ms bin (for plots).

**From a history definition**
- [`_channels`](drives.py#L100): absolute-time channels of a definition (preparation first; checks the level segments).
- [`simulation_drive`](drives.py#L160): the whole 10 s drive in absolute time, for the network simulation.
- [`forecast_drive`](drives.py#L165): the history alone in forecast time (0 = the 6 s edge), as a mean field receives it.
- [`constant_drive`](drives.py#L178): a constant drive.

**Samples for an integrator**
- [`midpoint_samples`](drives.py#L189): held drive at the midpoint of every integration step.
- [`stack_midpoints`](drives.py#L195): the same for several drives, stacked by step and case.

### [network.py](network.py)

Seeded Brian 2 network, graph, external arrivals, spike counting and target-event reconstruction. [`network.simulate`](network.py#L505) is the simulator (8,000 RS and 2,000 FS AdEx neurons, raw spikes on 0.1 ms ticks); [`network.member_arrays`](network.py#L682) turns a run into the 5 ms observation that [observation.py](observation.py) scores. Three seed categories never mix: the graph seed draws edges, the trial seed external counts, the initializer seed starting voltages.

**Random streams**
- [`stream`](network.py#L92): generator of one named stream of a seed category.

**Build the graph**
- [`Pathway`](network.py#L113): one directed projection, recurrent or from an external pool.
  - [`conductance`](network.py#L127) the conductance it raises (`Ge` or `Gi`).
- [`Graph`](network.py#L132): realized edges of every pathway.
  - [`digest`](network.py#L139) SHA-256 identity of the connectivity.
- [`sizes`](network.py#L156): population sizes by population name.
- [`pathways`](network.py#L160): all pathways in their fixed order, external pools last.
- [`bernoulli_edges`](network.py#L185): directed Bernoulli graph, one uniform draw per ordered pair.
- [`realize_graph`](network.py#L215): draw every pathway's edges from the graph seed.

**External input**
- [`tick_rates`](network.py#L236): source rate of each external channel at every 0.1 ms tick midpoint.
- [`ExternalArrivals`](network.py#L244): independent Poisson counts of every external channel to every neuron.
  - [`apply`](network.py#L281) adds one tick's counts to the conductances; [`summary`](network.py#L291) digests, and counts per 5 ms bin beside their expectation.
- [`external_target_counts`](network.py#L307): regenerate the external counts of chosen neurons without the network.

**Initial state**
- [`InitialState`](network.py#L340): voltages, `w`, `Ge` and `Gi` installed before the first step.
  - [`digest`](network.py#L348) identity of the installed values; [`of_targets`](network.py#L356) start of chosen neurons, for a replay.
- [`initial_state`](network.py#L367): build the declared start (uniform voltages, expected conductances, fixed `w`).

**Run the simulator**
- [`numpy_target`](network.py#L426): context manager that runs Brian 2 on its NumPy target.
- [`adex_group`](network.py#L438): Brian 2 `NeuronGroup` of identical cells, native or with held `w`.
- [`Run`](network.py#L475): raw evidence of one simulation (every spike, per-step mean adaptation, start, digests).
  - [`population_spikes`](network.py#L497) spike ticks and local indices of one population.
- [`simulate`](network.py#L505): simulate one member over `[0, t_end)` and return its `Run`.

**Observe a member**
- [`member_arrays`](network.py#L682): the retained 5 ms arrays (spike counts; E rate, I rate and `W` per bin; `W` at bin edges; external arrivals per bin).
- [`adaptation_identity`](network.py#L717): check of the exact one-step balance of the mean E adaptation.

**Event reconstruction and replay**
- [`recurrent_target_counts`](network.py#L742): recurrent events delivered to chosen neurons per tick, from the run's spikes and graph.
- [`target_arrivals`](network.py#L779): every recurrent and external event delivered to chosen neurons, with the external-digest check.
- [`replay_targets`](network.py#L799): replay recorded events into isolated Brian 2 cells with the network's arithmetic (native or held `w`).
- [`window_rates`](network.py#L890): spike rate of each cell over a tick window.
- [`replay_parent_drive`](network.py#L901): drive of a replay parent (`constant` or `gaussian` case).
- [`replay_targets_of`](network.py#L921): the 64 E and 64 I sampled neurons of a replay graph.

### [observation.py](observation.py)

Observation bins, common loss, reference sampling contribution and paired graph intervals: what a forecast is compared with, and how. The graph is the independent unit of inference.

**Observe**
- [`rates_from_counts`](observation.py#L46): population rate of spike counts per bin.
- [`past_only_start`](observation.py#L51): start `(nu_E, nu_I, W)` from the trials of one graph (rates over a window before the 6 s edge, `W` at the edge).
- [`block_starts`](observation.py#L382): the same rule restricted to a subset of trials, for several graphs.

**Score one forecast**
- [`common_loss`](observation.py#L72): scaled loss of each future over [0.2, 4) s with the frozen [`SCALES`](observation.py#L41).
- [`channel_rmse`](observation.py#L80): RMSE of each channel over [0.2, 4) s, in physical units.
- [`late_error`](observation.py#L95): forecast minus reference, averaged over [3, 4) s.
- [`trial_losses`](observation.py#L289): loss of a fixed forecast against each single trial.
- [`sampling_term`](observation.py#L87): sampling contribution of the trial-mean reference.
- [`level_changes`](observation.py#L318): level changes of a history in forecast time.
- [`_window`](observation.py#L344): bin slice of a time window, clipped to the 4 s future.
- [`evoked_change_errors`](observation.py#L348): error of the evoked change after each level change, each side from its own baseline.

**Graph-level inference**
- [`graph_means`](observation.py#L100): mean of per-future values within each graph.
- [`mean_over_graphs`](observation.py#L220): mean over graphs of each graph's mean (graphs weighted equally).
- [`t_interval`](observation.py#L106): mean and two-sided Student t interval of per-graph values.
- [`paired_contrast`](observation.py#L120): graph-level contrast `a - b`; the verdict is withheld when a forecast is missing or invalid.
- [`margin_reading`](observation.py#L148): one-phrase reading of an interval against a practical margin.
- [`readings`](observation.py#L187): direction, past-margin and equivalence readings of an interval at one margin.
- [`family_loss`](observation.py#L225): per-future loss of a model family (mean of its members' losses; valid only if every member is).
- [`planned_contrast`](observation.py#L238): planned graph-paired contrast with the completeness rule and readings at [`MARGINS`](observation.py#L180).
- [`within_graph_se`](observation.py#L297): trial-level standard error of each graph's contrast, the forecasts held fixed.

### [adex.py](adex.py)

Held-adaptation isolated-cell simulation driven by independent Poisson input: the transfer-function experiment, in plain NumPy with the network's scheme and ordering, so it runs without a simulator.

- [`CellRun`](adex.py#L43): result of `simulate_cells` (rate, SD and SE per condition, per-cell rates, delivered event rates, optional trace).
- [`simulate_cells`](adex.py#L60): measure the firing rate of isolated cells at held adaptation, one condition per `(f_e, f_i, W)`.
- [`empirical_moments`](adex.py#L191): mean, SD and correlation time of a recorded voltage trace (spikes excluded).

### [replay.py](replay.py)

Arrival-count statistics and recorded or Poisson input replay into isolated targets, in NumPy. [`network.replay_targets`](network.py#L799) is the Brian 2 engine of the same replay; this module needs no simulator.

**Count statistics**
- [`lag_covariance`](replay.py#L55): lagged covariance of two count arrays, one row per target.
- [`count_fano`](replay.py#L78): count Fano factor over a window, from a two-sided autocovariance.
- [`count_fano_from_excess`](replay.py#L95): count Fano factor from an excess autocovariance stored for non-negative lags.
- [`direct_count_fano`](replay.py#L114): Fano factor from non-overlapping windows.
- [`cross_lag_summary`](replay.py#L123): summaries of an E-I cross-covariance (excess pair rate, centroid lag).

**Replay into isolated cells**
- [`replay`](replay.py#L151): drive isolated cells with per-tick event counts (recurrent events one by one, then the external count), native or at held `W`; returns their spikes.
- [`poisson_counts`](replay.py#L293): independent Poisson counts at each cell's own mean E and I arrival rates.
- [`events_to_counts`](replay.py#L312): dense per-tick counts from `(tick, count)` rows.
- [`window_rates`](replay.py#L285): firing rate of each cell over a tick window.
- [`paired_difference`](replay.py#L320): mean of `a - b` over paired units with its Student t interval.

### [transfer_functions.py](transfer_functions.py)

Voltage moments, erfc and learned cellular TFs, TVBSim pair and calibration support. Every response exposes `population_rates(f_e, f_i, w_pA) -> (F_E, F_I, flagged)`, the only call the mean field makes; `flagged` is what stops a strict forecast.

**Moments and the erfc rate**
- [`membrane_moments`](transfer_functions.py#L61): `(mu_V, sigma_V, tau_V, tau_N)` for per-afferent rates and held `w`.
- [`normalized`](transfer_functions.py#L82): threshold coordinates `(V, S, T)` of the moments.
- [`quadratic_basis`](transfer_functions.py#L88): the ten quadratic monomials of `(V, S, T)`.
- [`erfc_rate`](transfer_functions.py#L94): the erfc rate for a given threshold.

**Calibration support**
- [`SupportBox`](transfer_functions.py#L106): bounding box of the calibration conditions of one cell type.
  - [`from_record`](transfer_functions.py#L117) build from a record; [`flags`](transfer_functions.py#L128) named support flags of an evaluation.
- [`_support_flags`](transfer_functions.py#L344): support flags of a neural response.

**Quadratic-threshold erfc responses**
- [`QuadraticErfc`](transfer_functions.py#L154): erfc TF with a quadratic effective threshold for RS and FS (the cellular quadratic and theta_1 differ only in coefficients).
  - [`from_record`](transfer_functions.py#L170) and [`load`](transfer_functions.py#L182) build from a record or file; [`shifted`](transfer_functions.py#L185) copy with coefficient corrections added; [`on`](transfer_functions.py#L195) same function read with another circuit's cells.
  - [`threshold`](transfer_functions.py#L201) effective threshold; [`evaluate`](transfer_functions.py#L210) rate, flags and optional sensitivity; [`rate`](transfer_functions.py#L251) rate only; [`population_rates`](transfer_functions.py#L255) mean-field interface.
- [`TVBSimPair`](transfer_functions.py#L263): the pinned TVBSim coefficient pair read with b10 cells; no calibration box, an external comparator.
  - [`from_record`](transfer_functions.py#L275) build without a box; [`population_rates`](transfer_functions.py#L287) flags undefined evaluations only.

**Neural responses**
- [`mlp_unpack`](transfer_functions.py#L307): split a packed parameter vector into `(A, a, v, c)`.
- [`mlp`](transfer_functions.py#L318): one-hidden-layer tanh network, optionally with its parameter Jacobian.
- [`softplus`](transfer_functions.py#L335): numerically stable softplus.
- [`NeuralThreshold`](transfer_functions.py#L356): `th_nn`, the erfc TF with a small network as effective threshold (`alpha` frozen at the cellular quadratic's value).
  - [`from_record`](transfer_functions.py#L373); [`on`](transfer_functions.py#L384) another circuit's cells; [`features`](transfer_functions.py#L391) inputs `(V, S, T)` and moments; [`threshold`](transfer_functions.py#L401); [`evaluate`](transfer_functions.py#L406) rate and flags; [`rate`](transfer_functions.py#L424); [`population_rates`](transfer_functions.py#L428).
- [`NeuralRate`](transfer_functions.py#L437): `rate_nn_raw`, a direct neural rate of the standardized raw inputs, with no moments and no erfc.
  - [`from_record`](transfer_functions.py#L455); [`on`](transfer_functions.py#L467); [`features`](transfer_functions.py#L478) standardized inputs; [`evaluate`](transfer_functions.py#L484) rate and flags; [`rate`](transfer_functions.py#L497); [`population_rates`](transfer_functions.py#L501).

**Load a stored response**
- [`load_response`](transfer_functions.py#L519): build the response of a stored record for a circuit (dispatch on the record's `kind`).

### [mf1.py](mf1.py)

First-order E/I rate and adaptation equations, integration, bin averages and validity. Every forecast here is strict.

- [`rollout`](mf1.py#L42): strict MF1 forecasts of several cases (fixed-step RK4, default step [`STRICT_STEP_S`](mf1.py#L39)): stop at the first flagged evaluation or inadmissible state, NaN afterwards, nothing clipped.
- [`drive_from_channels`](mf1.py#L142): build a drive from channel dictionaries written in forecast time.
- [`origin_offset`](mf1.py#L155): past-only operating-point offset of one graph (the model's late level under the constant probe vs the observed start).

### [input_statistics.py](input_statistics.py)

Generalized input moments, C/G TFs, autonomous statistics map and strict/diagnostic support policies. C keeps the classical moments and adds input-law threshold terms; G uses generalized moments; during a forecast the law comes from the model's own state through the frozen map, never from network statistics.

**Input law**
- [`Law`](input_statistics.py#L113): arrival law of one target (total and recurrent rates, E-I pairs with a delay, slow modulation).
  - [`independent`](input_statistics.py#L154) independent Poisson law; [`from_rows`](input_statistics.py#L171) laws of controlled-cell rows; [`size`](input_statistics.py#L196) number of laws; [`unrealizable`](input_statistics.py#L199) not a valid point process (never repaired); [`kappa`](input_statistics.py#L214) E-I count correlation of the pairs; [`excess_e`](input_statistics.py#L221) zero-frequency excess of the E arrivals; [`rho`](input_statistics.py#L228) paired fraction.
- [`law_from_descriptors`](input_statistics.py#L612): law from dimensionless descriptors at given recurrent rates.

**Voltage moments**
- [`production_moments`](input_statistics.py#L240): classical moments for total arrival rates.
- [`_gauss_legendre`](input_statistics.py#L258): cached Gauss-Legendre nodes and weights for the frequency integrals.
- [`_frequency_integral`](input_statistics.py#L265): integral over frequency per row, by quadrature.
- [`pair_kernel`](input_statistics.py#L274): voltage variance carried by one E-I pair per unit pair rate.
- [`generalized_moments`](input_statistics.py#L305): moments under a paired or modulated law (G), with the variance parts.
- [`_cox_kernels`](input_statistics.py#L369): unit-amplitude integrals of the slow-modulation terms.
- [`threshold_basis`](input_statistics.py#L407): the ten quadratic monomials of `(V, S, T)`.

**C and G transfer functions**
- [`ArmTF`](input_statistics.py#L421): fitted erfc TF of one arm and cell type (frozen record).
  - [`from_record`](input_statistics.py#L438); [`generalized`](input_statistics.py#L448) reads generalized moments (G); [`corrected`](input_statistics.py#L452) adds the input-law threshold terms (C); [`moments`](input_statistics.py#L455); [`design`](input_statistics.py#L462) threshold design matrix; [`rate`](input_statistics.py#L475) rate and moments.

**Statistics map**
- [`sigmoid`](input_statistics.py#L489): logistic function.
- [`map_features`](input_statistics.py#L493): state features `nu_E`, `nu_I`, `q_rec` and `W_pa`.
- [`map_basis`](input_statistics.py#L504): constant, linear or quadratic basis of standardized features.
- [`StatisticsMap`](input_statistics.py#L516): frozen map of one target population from the state to `rho`, `a_e` and the pair delay.
  - [`from_record`](input_statistics.py#L534); [`evaluate`](input_statistics.py#L553) outputs at feature values; [`distance_outside`](input_statistics.py#L568) distance to the training box; [`law`](input_statistics.py#L581) the law at a model state.

**Calibration support**
- [`CalibrationSupport`](input_statistics.py#L652): where the controlled-cell calibration of one arm and cell type was sampled.
  - [`from_record`](input_statistics.py#L672); [`query`](input_statistics.py#L685) coordinates of laws and held `W`; [`check`](input_statistics.py#L702) calibration exit, moment exit and nearest distance.

**Model and forecast**
- [`InputStatisticsModel`](input_statistics.py#L743): C or G for one circuit (TFs, statistics maps, supports).
  - [`law`](input_statistics.py#L758) input law of one population at a state; [`evaluate`](input_statistics.py#L770) rate, flags and diagnostics (flags are returned, never raised); [`population_rates`](input_statistics.py#L810) `(F_E, F_I, flagged)` given the external rates.
- [`load_model`](input_statistics.py#L830): load a frozen arm for a circuit (default: the bundled checkpoint).
- [`model_from_record`](input_statistics.py#L846): build a model from a frozen record.
- [`drift`](input_statistics.py#L870): MF1 right-hand side with the model's response, the rates and every flag.
- [`forecast`](input_statistics.py#L892): forecast several cases under the `"strict"` or `"diagnostic"` policy (or `"declared_domain"` for a model with a declared outer domain, see [joint_response.py](joint_response.py)); [`SOFT_FLAGS`](input_statistics.py#L87) stop only the strict one, [`HARD_FLAGS`](input_statistics.py#L88) stop both.

### [joint_response.py](joint_response.py)

J, the joint generalized-moment response: the input law of C and G plus regular (renewal) unpaired inhibition, a corrected mean voltage, and an average of the fitted cell response over a 9 x 9 Gauss-Hermite grid of per-neuron recurrent inputs with a node-specific adaptation. Frozen records ([`CHECKPOINT`](joint_response.py#L103)) are read with any circuit; the circuit enters through the equations only.

**Quadrature grids**
- [`hermite_nodes`](joint_response.py#L117): Gauss-Hermite nodes of a standard normal variable, weights summing to 1 (cached).
- [`frequency_grid`](joint_response.py#L125): frequencies and weights of the spectral integrals ([`OMEGA_SCALE`](joint_response.py#L102)).

**Input law, spectra and generalized moments**
- [`renewal_unit_excess`](joint_response.py#L143): spectrum of the regular inhibitory remainder minus Poisson, per unit rate.
- [`NodeLaw`](joint_response.py#L163): arrival law of one target population at the quadrature nodes of several states.
  - [`remainder_i`](joint_response.py#L187) unpaired recurrent inhibitory arrivals; [`regular`](joint_response.py#L192) nodes whose remainder is not Poisson; [`unrealizable`](joint_response.py#L197) states with a node that is not a valid point process (never repaired).
- [`synaptic_filters`](joint_response.py#L215): frequency grid and synaptic factors of the kernels, cached per decay times and pair delay.
- [`kernels`](joint_response.py#L238): the W-independent kernels `A` (variance), `B` (zero-frequency power) and `P` (mean correction) at every node; the cell's `tau_e`, `tau_i` and quanta enter here.
- [`_contract`](joint_response.py#L301): frequency integral of each node's membrane filter against a spectral shape.
- [`moments_from_kernels`](joint_response.py#L306): corrected mean, `sigma_V`, `tau_V` at held adaptation (NaN where undefined).
- [`erfc_rate`](joint_response.py#L331): rate of the fitted response at generalized moments (quadratic threshold, erfc).

**Node-specific adaptation**
- [`allocate_adaptation`](joint_response.py#L356): `W_i = kappa r_i` at every node with the population mean kept (bracketed Newton iterations; a non-converged state is undefined).

**Declared operating domain**
- [`DeclaredDomain`](joint_response.py#L447): the study's declared boxes of the state, the cell inputs and the classical moments.
  - [`from_record`](joint_response.py#L461); [`violations`](joint_response.py#L467) which declared coordinates each state has left; [`exit`](joint_response.py#L517) states outside any box.

**Model, open loop and forecast**
- [`JointResponse`](joint_response.py#L531): J for one circuit (thresholds, calibration boxes, statistics maps, renewal predictor, dispersion law, declared domain).
  - [`from_record`](joint_response.py#L558); [`dispersion`](joint_response.py#L589) `CV^2` of the presynaptic rates; [`node_grid`](joint_response.py#L598) recurrent intensities at the tensor nodes; [`node_law`](joint_response.py#L606) the arrival law at the nodes of given states; [`evaluate`](joint_response.py#L652) population-averaged rate, flags and node values (flags are returned, never raised); [`domain_exit`](joint_response.py#L755) states outside the declared domain; [`domain_left`](joint_response.py#L759) names of the coordinates one state has left.
- [`load_model`](joint_response.py#L764): load the frozen J for a circuit (default: nominal b10).
- [`response`](joint_response.py#L779): open loop: rates, MF1 right-hand side and validity at given states.
- [`forecast`](joint_response.py#L811): closed-loop forecasts under the declared-domain continuation ([`POLICY`](joint_response.py#L105), stop class [`STOP_DOMAIN`](joint_response.py#L104)), through [`input_statistics.forecast`](input_statistics.py#L892).

### [joint_response_g2.py](joint_response_g2.py)

G2, an earlier joint-response candidate, kept for one experiment: the fixed-coefficient ablation of the paper (which mechanism of the recurrent input moves the response, and in which direction). G2 is the response of G with a regular inhibitory remainder, averaged over a 7 x 7 Gauss-Hermite grid of per-neuron inputs, prefactor 1. It is not J: the figures of the paper that show J use [joint_response.py](joint_response.py). The record ([`RECORD`](joint_response_g2.py#L117)) holds the fixed coefficients, the drive and the 16 observed states.

- [`Configuration`](joint_response_g2.py#L122): what one evaluation keeps (averaging, pairing, regularity, or the independent-input control); [`MECHANISMS`](joint_response_g2.py#L143) names the three single ablations.
- [`NodeLaw`](joint_response_g2.py#L156): the law of C and G at the quadrature nodes with the regular remainder; [`moments`](joint_response_g2.py#L197): its generalized moments at held adaptation; [`Support`](joint_response_g2.py#L250): the calibration support with the regularity as one more coordinate.
- [`G2Response`](joint_response_g2.py#L265): the model for one circuit.
  - [`from_record`](joint_response_g2.py#L284); [`dispersion`](joint_response_g2.py#L307); [`node_law`](joint_response_g2.py#L317); [`evaluate`](joint_response_g2.py#L374) rates, unsupported probability mass and flags of one configuration.
- [`load_record`](joint_response_g2.py#L460), [`load_model`](joint_response_g2.py#L465): the bundled record and the model (default circuit: b10 with `b_E = 0`).
- [`ablation`](joint_response_g2.py#L475): every configuration at the 16 states; [`contributions`](joint_response_g2.py#L512): full minus each single ablation, per state.

### [learned.py](learned.py)

MF1-MLP-TF and X1-MLP definitions, frozen checkpoints, scaling and guarded forecasts. A learned field has no calibration support: its forecasts are guarded by physical bounds instead of a strict support stop.

**Train-only scaling**
- [`Normalizer`](learned.py#L90): centring and scales of the state `x`, the drive `u` and `f = nu + u`, from training futures only.
  - [`to_record`](learned.py#L102) and [`from_record`](learned.py#L116) serialize; [`from_training`](learned.py#L129) fit from training bins and drive.

**One head (one-hidden-layer tanh perceptron)**
- [`n_head_parameters`](learned.py#L162): parameter count of a head.
- [`pack`](learned.py#L167) and [`unpack`](learned.py#L172): flat parameter layout `(A, a, v, c)` and back.
- [`weight_mask`](learned.py#L183): ridge mask of a head (weights, never biases).
- [`head`](learned.py#L191): evaluate a head, optionally with input and parameter gradients.
- [`softplus`](learned.py#L208): numerically stable softplus.
- [`sigmoid`](learned.py#L214): the derivative of the softplus.
- [`_random_head`](learned.py#L219): random head initialization with a given output bias.

**Fields**
- [`_Field`](learned.py#L234): shared normalizer arrays and drift interface.
  - [`drift`](learned.py#L253) drift of a batch of states; [`drift_blocks`](learned.py#L256) drift with exact state and parameter derivatives (implemented by the subclasses).
- [`ResponseField`](learned.py#L260): MF1-MLP-TF, neural TFs inside the unchanged MF1 equations.
  - [`slices`](learned.py#L287) RS and FS head slices; [`penalty_mask`](learned.py#L291) ridge mask of both heads; [`initial_theta`](learned.py#L294) random start at the training mean; [`response`](learned.py#L308) the two learned TFs in Hz; [`drift_blocks`](learned.py#L317) drift and exact derivatives; [`to_record`](learned.py#L345) architecture record.
- [`X1Field`](learned.py#L361): X1-MLP, three heads on `(nu_E, nu_I, W, u_E, u_I)` plus a trained affine term.
  - [`slices`](learned.py#L386) head slices; [`skip_slices`](learned.py#L391) and [`skip_matrices`](learned.py#L399) the affine term; [`penalty_mask`](learned.py#L405) ridge on head weights only; [`initial_theta`](learned.py#L410) near-zero start; [`drift_blocks`](learned.py#L418); [`to_record`](learned.py#L443).
- [`build_field`](learned.py#L459): rebuild a field from its architecture record.

**Checkpoints**
- [`Model`](learned.py#L489): a frozen learned model (field, parameters, source record).
  - [`name`](learned.py#L497) identity name and stage; [`label`](learned.py#L503) display label; [`drift`](learned.py#L506) drift at the frozen parameters.
- [`content_sha256`](learned.py#L510): digest of a checkpoint's content.
- [`checkpoint_record`](learned.py#L517): self-contained checkpoint with its digest.
- [`load_checkpoint`](learned.py#L540): load a checkpoint and verify its digest, architecture and solver.

**Guarded forecast**
- [`_codes`](learned.py#L568): first reason code and variable of each state outside the physical bounds.
- [`guarded_rollout`](learned.py#L589): fixed-step RK4 bin averages with the guard on every step state; integrated to the end, never clipped.
- [`rollout_records`](learned.py#L645): one eligibility record per rollout (step states and 5 ms bins checked).
- [`eligibility_summary`](learned.py#L679): counts of a set of eligibility records.
- [`drive_steps`](learned.py#L696): held drive of every 0.5 ms hold of each case.
- [`forecast`](learned.py#L709): guarded 4 s forecast of a frozen model from past-only starts (reason codes in [`REASONS`](learned.py#L71)).

### [fit_cells.py](fit_cells.py)

Cellular thresholds and direct rate calibration, ridge, initialization and held-out scores: the cellular quadratic, `th_nn` and `rate_nn_raw` fitted to isolated-cell rates (never to network trajectories), with the settings of `data/cells/fit_settings.json`.

**Rows, weights and errors**
- [`load_rows`](fit_cells.py#L60): read the isolated-cell rows (`data/cells/cell_rows.csv`).
- [`table`](fit_cells.py#L72): arrays of one cell type over the rows of given roles.
- [`stratum_weights`](fit_cells.py#L90): equal total weight per stratum, equal within one.
- [`rate_errors`](fit_cells.py#L101): stratum-weighted rate error, median residual over SE and supported count on rows of some roles.
- [`moments_of`](fit_cells.py#L142): voltage moments, normalized coordinates and design matrix of a table.
- [`support_box`](fit_cells.py#L155): bounding box of the fitted conditions (the record's calibration box).
- [`named_stream`](fit_cells.py#L178): named machine-learning random stream of the original study.
- [`settings`](fit_cells.py#L189): the recorded fit settings.

**Cellular quadratic**
- [`threshold_targets`](fit_cells.py#L199): invert the erfc for the threshold each measured rate implies.
- [`fit_threshold_only`](fit_cells.py#L222): weighted ridge least squares of the thresholds (a start only).
- [`_condition`](fit_cells.py#L243): condition number of a matrix (`None` when singular).
- [`fit_rate_quadratic`](fit_cells.py#L248): weighted rate-MSE fit of the quadratic threshold from one start.
- [`quadratic_record`](fit_cells.py#L323): loadable record of fitted quadratic thresholds.
- [`fit_quadratic`](fit_cells.py#L345): the full recipe: up to three starts per ridge value (one from an earlier released quadratic, when given), the ridge chosen on development rows.

**Neural cellular functions**
- [`initial_theta`](fit_cells.py#L477): random start of one network with a given output bias.
- [`fit_mlp`](fit_cells.py#L485): weighted rate-MSE fit of a threshold or rate head with a ridge on the weights.
- [`raw_normalization`](fit_cells.py#L571): training means and SDs of the raw inputs.
- [`fit_neural`](fit_cells.py#L582): fit `th_nn` or `rate_nn_raw` over the width, ridge and start grid; development rows choose.
- [`_neural_record`](fit_cells.py#L702): loadable record of fitted networks.

### [fit_input_statistics.py](fit_input_statistics.py)

Controlled C/G cell calibrations and selection/fitting of the statistics map. Neither fit uses a population firing rate of the network as a target.

**Controlled-cell rows**
- [`load_rows`](fit_input_statistics.py#L73): the controlled-cell table as columns.
- [`take`](fit_input_statistics.py#L78): rows selected by a mask or an index array.
- [`row_weights`](fit_input_statistics.py#L83): loss weight of each row (stress rows weigh 0).
- [`laws_of`](fit_input_statistics.py#L88): the generated input law of each row.
- [`split`](fit_input_statistics.py#L110): training and validation rows of one population for one arm.

**Response fit (C, G and the two controls)**
- [`threshold_targets`](fit_input_statistics.py#L125): thresholds implied by measured rates.
- [`fit_threshold_only`](fit_input_statistics.py#L144): weighted least squares of the thresholds (the start of the rate fit).
- [`fit_rate_surface`](fit_input_statistics.py#L155): fit the threshold coefficients and `alpha` to rates.
- [`fit_response`](fit_input_statistics.py#L226): fit one arm for one cell type; the ridge is chosen on validation rows.
- [`_median_ratio`](fit_input_statistics.py#L326): median of absolute residual over SE.
- [`row_scores`](fit_input_statistics.py#L332): RMSE, bias and median residual over SE on held rows.
- [`support_record`](fit_input_statistics.py#L348): calibration support of a fitted arm (points, bounds, moment box, radius).

**Statistics map**
- [`load_points`](fit_input_statistics.py#L441): training points of the b10 map, per population.
- [`standardize`](fit_input_statistics.py#L452): weighted mean and scale of each feature.
- [`standardized`](fit_input_statistics.py#L463): standardized feature matrix of a set of points.
- [`fit_output`](fit_input_statistics.py#L471): weighted least squares of one sigmoid map output with a ridge on the slopes.
- [`grouped_heldout`](fit_input_statistics.py#L489): graph-held-out weighted squared error per unit.
- [`nested_structure`](fit_input_statistics.py#L521): choose the map structure by graph-held-out error.
- [`weighted_r2`](fit_input_statistics.py#L588): weighted `R^2` with an intercept.
- [`fit_map`](fit_input_statistics.py#L599): fit the statistics maps of one regime from training points.

### [calibration.py](calibration.py)

A from-scratch teaching calibration of G and J in four steps on new simulations: training networks, input statistics, controlled cells, fits. Nothing is read from the published fits; the declared conventions of the published estimators are the module constants (lag windows, bounds, [`LAWS`](calibration.py#L105), [`ROLES`](calibration.py#L110)), and [`TEACHING_PRESET`](calibration.py#L115) is the piloted budget of notebook 01.

**Plan**
- [`Plan`](calibration.py#L146): the whole experiment (circuit, seed, budget, declared durations).
  - [`window_ticks`](calibration.py#L164) measurement window of a run; [`network_runs`](calibration.py#L168) name, external rates and seeds of every run; [`anchors`](calibration.py#L195) operating points per role; [`summary`](calibration.py#L206) the planned workload in words.
- [`plan`](calibration.py#L244): check a design and return its `Plan`; lists every reason a design cannot run ([`CalibrationError`](calibration.py#L136)).
- [`_say`](calibration.py#L359): one progress line; [`_run_jobs`](calibration.py#L364): jobs in the calling process or on a `spawn` process pool, results in job order.

**Step 1: training networks**
- [`sample_targets`](calibration.py#L393): the observed neurons of a graph (uniform draw).
- [`observe_run`](calibration.py#L402): reduce one run to its state, the lag covariances of the recurrent arrivals of the sampled neurons and every neuron's spike counts per quarter window.
- [`_network_job`](calibration.py#L471): worker: simulate one run and observe it.
- [`simulate_training_networks`](calibration.py#L491): step 1, every run of the plan.

**Step 2: input statistics**
- [`voltage_kernels`](calibration.py#L543): discrete voltage response to one E or I arrival.
- [`kernel_correlation`](calibration.py#L566): lag correlation of two kernels.
- [`target_statistics`](calibration.py#L577): per-neuron pair evidence and excess voltage variance, and the delay centroid of the run.
- [`pair_delay`](calibration.py#L624): the E-I delay, kept only when resolved at two standard errors.
- [`fit_slow_modulation`](calibration.py#L647): depth and correlation time of the modulation of excitation.
- [`renewal_density`](calibration.py#L685): conditional rate of a superposition of gamma renewal streams with a dead time; [`binned_excess_density`](calibration.py#L708): its excess as seen in 0.1 ms counts; [`renewal_residuals`](calibration.py#L718): residuals of the pooled fit; [`fit_renewal`](calibration.py#L733): stream rate ratio, shape and dead time of unpaired inhibition.
- [`rate_dispersion`](calibration.py#L782): squared coefficient of variation of the rates across neurons, with the counting noise removed.
- [`_mean_finite`](calibration.py#L799): mean of the finite values.
- [`estimate_input_statistics`](calibration.py#L804): step 2, every statistic and the statistics map.
- [`describe_statistics`](calibration.py#L1105): the estimates in words, with `NOTE:` lines.

**Step 3: controlled cells**
- [`choose_operating_points`](calibration.py#L1148): assessment then validation points drawn at random among the observed inputs; training points: the neuron nearest to the mean input of every run, then points spread over the remaining inputs.
- [`probe_pair_rate`](calibration.py#L1210): zero-delay pair rate that scales the voltage variance by a given ratio.
- [`law_problem`](calibration.py#L1230): why a law cannot be generated (`None` when it can).
- [`design_conditions`](calibration.py#L1245): one row per operating point (observed neurons and the mean input of every run) and input law.
- [`_telegraph`](calibration.py#L1379): two-state modulation signal; [`renewal_counts`](calibration.py#L1389): counts of superposed renewal streams; [`generate_arrivals`](calibration.py#L1423): external, paired and unpaired arrival counts of one condition.
- [`_cell_job`](calibration.py#L1469): worker: generate and measure a batch of conditions.
- [`measure_controlled_cells`](calibration.py#L1506): step 3, the table of measured rates.

**Step 4: fits and saved models**
- [`measured`](calibration.py#L1578): measured rows of one cell type under given laws.
- [`joint_moments`](calibration.py#L1588): J's generalized moments of controlled-cell rows.
- [`_fit_thresholds`](calibration.py#L1624): rate fit of the thresholds at prefactor 1; [`_enough_firing`](calibration.py#L1661): refuse a fit on silent cells; [`fit_joint_response`](calibration.py#L1671): J's fit for one cell type, ridge chosen on validation points.
- [`_padded`](calibration.py#L1766): a padded range; [`declared_domain`](calibration.py#L1775): J's declared operating boxes from the sampled points and states.
- [`_plain`](calibration.py#L1822): NumPy values as JSON values.
- [`fit_models`](calibration.py#L1837): step 4, fit both models, check that both records load, save; a prefactor of G that stops at its bound is reported as a note.
- [`heldout_predictions`](calibration.py#L1972): measured and predicted rates of the assessment points; [`heldout_table`](calibration.py#L2013): the same as a text table with errors in Hz.

### [fit_joint_response.py](fit_joint_response.py)

The published calibration of J, refitted from the measurements of the original study (`data/joint_calibration/`, described by its `record.json`). The simulations are not repeated; every number the original calibration estimated from these measurements is estimated again, from the starts of the original procedure, without reading the frozen model. The estimators are those of [calibration.py](calibration.py), whose own entry point (the teaching calibration) runs them on new simulations.

**Measurements**
- [`load`](fit_joint_response.py#L127): the four arrays and the record; [`check_settings`](fit_joint_response.py#L139): refuse declared settings that differ from the conventions of the shared estimators.
- [`cell_rates`](fit_joint_response.py#L162): rate and standard error of every condition from the spike count of each cell; [`condition_mask`](fit_joint_response.py#L187): conditions of a family and role; [`row_moments`](fit_joint_response.py#L205): generalized moments of conditions, each under its own law.

**Cell response**
- [`fit_thresholds`](fit_joint_response.py#L267): one erfc fit with a quadratic threshold and prefactor 1 (ridge screened on validation conditions); [`predict`](fit_joint_response.py#L363): its rates at conditions.
- [`collapse_test`](fit_joint_response.py#L388): do scaled and paired events give the same rate at equal moments; [`mean_correction`](fit_joint_response.py#L415): is the second-order correction of the mean resolved and material; [`paired`](fit_joint_response.py#L256): mean, standard error and resolution of paired differences.
- [`fit_cell_response`](fit_joint_response.py#L459): the nested fits F1 (independent conditions), F2 (+ pair probes), F3 (+ the network law) and the selection; [`NESTED`](fit_joint_response.py#L87) names their condition groups.

**Input statistics of the training networks**
- [`fit_delay`](fit_joint_response.py#L573), [`run_pairing`](fit_joint_response.py#L590): pair delay and paired fraction; [`fit_slow_time`](fit_joint_response.py#L620), [`run_depth`](fit_joint_response.py#L649): correlation time and depth of the slow modulation.
- [`map_points`](fit_joint_response.py#L682), [`choose_ridge`](fit_joint_response.py#L714), [`fit_statistics_map`](fit_joint_response.py#L750): the map from the network state to the paired fraction and the depth.
- [`fit_dispersion`](fit_joint_response.py#L821): dispersion law of the presynaptic rates.
- [`fit_renewal_law`](fit_joint_response.py#L874): renewal law of unpaired inhibition, with the dead time pinned and fitted; [`renewal_cost`](fit_joint_response.py#L900): its objective at one law.

**Refit and comparison**
- [`refit`](fit_joint_response.py#L916): all stages, returning a record that [`JointResponse.from_record`](joint_response.py#L558) reads; [`with_domain`](fit_joint_response.py#L1007) adds the declared domain; [`INHERITED`](fit_joint_response.py#L92) lists what is read as a declaration.
- [`compare`](fit_joint_response.py#L1108): every refitted quantity beside the frozen one ([`TOLERANCES`](fit_joint_response.py#L1065), [`TOLERANCE_REASONS`](fit_joint_response.py#L1077)); [`representative_states`](fit_joint_response.py#L1012), [`rate_differences`](fit_joint_response.py#L1018): open-loop rates of both models at the 40 training-network states.

### [fit_network.py](fit_network.py)

Network rollout objectives, gradients, optimization, horizon schedule and checkpoint selection: theta_1, MF1-MLP-TF and X1-MLP fitted to the same SNN trajectories with the same autonomous-forecast loss.

**theta_1 (strict MF1 forecasts)**
- [`_HeldDrive`](fit_network.py#L61): a drive whose samples are computed once and reused.
  - [`evaluate`](fit_network.py#L67) cached samples.
- [`Theta1Objective`](fit_network.py#L74): residuals of strict MF1 forecasts as a function of the 20 corrections.
  - [`rollouts`](fit_network.py#L131) strict forecasts of several corrections; [`batch`](fit_network.py#L153) residual rows; [`residuals`](fit_network.py#L171) cached residuals; [`jacobian`](fit_network.py#L178) forward differences; [`loss`](fit_network.py#L187) training objective; [`complete`](fit_network.py#L192) forecasts that reach the horizon.
- [`perturbed_starts`](fit_network.py#L198): Gaussian perturbations of the zero correction.
- [`refine_theta1`](fit_network.py#L203): bounded trust-region least squares from one start.
- [`fit_theta1`](fit_network.py#L239): the retained recipe: zero and perturbed starts, lowest training objective kept.

**Learned fields: rollout objective with exact sensitivities**
- [`Problem`](fit_network.py#L305): compiled rollouts (starts, held drive per step, targets, bin weights, scales).
  - [`n_segments`](fit_network.py#L317) number of rollouts; [`n_bins`](fit_network.py#L321) bins per rollout.
- [`common_weights`](fit_network.py#L325): equal bins over [0.2 s, horizon), equal futures.
- [`compile_problem`](fit_network.py#L334): rollouts from the past-only starts over the first bins.
- [`_stream`](fit_network.py#L351): integrate segments with forward sensitivities and accumulate the normal equations.
- [`_plain_rollout`](fit_network.py#L428): forward pass only.
- [`_evaluate_chunk`](fit_network.py#L452): process-pool worker for one chunk of segments.
- [`RolloutObjective`](fit_network.py#L474): weighted, scaled bin residuals plus a ridge, optionally over worker processes (a context manager).
  - [`cost`](fit_network.py#L546) costs only; [`normal`](fit_network.py#L554) costs, gradient and Gauss-Newton matrix; [`close`](fit_network.py#L523) stop the workers.

**Optimizer**
- [`_trust_step`](fit_network.py#L575): minimize the Gauss-Newton model inside a ball.
- [`fit_lm`](fit_network.py#L616): trust-region Levenberg-Marquardt.

**Staged fits**
- [`ml_stream`](fit_network.py#L747): named random stream of a machine-learning seed.
- [`lm_plan`](fit_network.py#L760): prefix curriculum over growing horizons, then conditional extensions at 4 s.
- [`new_field`](fit_network.py#L784): build the field of a run spec.
- [`initial_theta`](fit_network.py#L804): declared random initialization of a field for an ML seed.
- [`default_spec`](fit_network.py#L809): run spec of the retained fits.
- [`spec_sha`](fit_network.py#L826): digest of a run spec.
- [`judge`](fit_network.py#L833): guarded 4 s rollouts of a panel: mean loss over the valid rollouts, and validity.
- [`run_fit`](fit_network.py#L857): one staged fit; the checkpoint is the admissible 4 s stage end with the lowest development loss.

**Checks and selection**
- [`teacher_panel`](fit_network.py#L1014): known-answer panel whose targets are a frozen model's forecasts.
- [`screen`](fit_network.py#L1032): drift screen (every forecast valid, every late error inside a bound).
- [`clopper_pearson`](fit_network.py#L1053): exact binomial interval.
- [`choose_bank`](fit_network.py#L1063): declared stage-end, candidate and reliability rules over a bank of starts.

### [coupled_grid.py](coupled_grid.py)

Pulse transmission between coupled mean fields: nine identical nodes on a 3 x 3 grid, each projecting its excitatory rate to its immediate neighbours with a delay ([`DELAY_S`](coupled_grid.py#L68)). One corner node receives a pulse ([`PULSE`](coupled_grid.py#L85)); the readouts are taken at the stimulated node, an adjacent node and the far corner ([`SITES`](coupled_grid.py#L77)). Every model runs under diagnostic continuation: a run ends only on an inadmissible value ([`NodeStop`](coupled_grid.py#L190)).

- [`neighbour_matrix`](coupled_grid.py#L205): adjacency of the open grid.
- Node adapters: [`ClassicalNodes`](coupled_grid.py#L269) (a transfer function of the total input), [`InputLawNodes`](coupled_grid.py#L321) (C, G, J), [`LearnedNodes`](coupled_grid.py#L373) (MF1-MLP-TF, X1-MLP, with the eligibility guard); [`load_nodes`](coupled_grid.py#L418) builds the adapter of one frozen model.
- Integration: [`constant_history`](coupled_grid.py#L515), [`held_drive`](coupled_grid.py#L521), [`external_drive`](coupled_grid.py#L531), [`integrate`](coupled_grid.py#L541) (fixed-step RK4 with delayed projections), [`Segment`](coupled_grid.py#L502) (one integrated stretch); [`SourceTrace`](coupled_grid.py#L452) and [`prescribed_source`](coupled_grid.py#L837) replace the stimulated node by a fixed outgoing rate.
- [`run_pair`](coupled_grid.py#L882): preparation, pulse run and matched no-pulse run of one case, as a [`Pair`](coupled_grid.py#L760) (branches, evoked response, validity).
- Readouts: [`bin_centres`](coupled_grid.py#L1019), [`window_mean`](coupled_grid.py#L1029), [`area`](coupled_grid.py#L1040), [`peak`](coupled_grid.py#L1054), [`ratio`](coupled_grid.py#L1082), [`readouts`](coupled_grid.py#L1093), [`waveform_distance`](coupled_grid.py#L1128); [`stimulus_timing`](coupled_grid.py#L1145), [`input_increment`](coupled_grid.py#L1165), [`first_link_estimate`](coupled_grid.py#L1177) (the ratio expected from an isolated node alone).
- Retained runs: [`Bundle`](coupled_grid.py#L1194) and [`load_bundle`](coupled_grid.py#L1253) (`data/coupled_grid/`); [`compare`](coupled_grid.py#L1260): largest differences between a rerun and the retained run of a case.

### [data.py](data.py)

Resolves bundled data, loads JSON/NPZ and creates fresh output directories; nothing in the package writes into `data/` or `results/checkpoints/`.

- [`root`](data.py#L22): repository root (or the `SCIML_MF1_ROOT` environment variable).
- [`path`](data.py#L34): path of a bundled file; raises if it is missing.
- [`load_json`](data.py#L42): read a JSON file.
- [`load_npz`](data.py#L46): load every array of an `.npz` file (no pickles).
- [`sha256`](data.py#L52): SHA-256 of a file.
- [`new_run_dir`](data.py#L60): create a fresh `results/runs/<name>-<time>` directory.
- [`write_json`](data.py#L73): write JSON with LF line endings.

### [style.py](style.py)

Shared model labels, colours and line styles ([`MODELS`](style.py#L14)): one per model in every figure.

- [`label`](style.py#L39): display label of a model key.
- [`color`](style.py#L43): colour of a model key.
- [`line`](style.py#L47): `ax.plot` keyword arguments of a model's curve.
- [`marker`](style.py#L53): `ax.plot` keyword arguments of a model's points.
- [`apply`](style.py#L59): Matplotlib defaults of the companion figures.
- [`save`](style.py#L88): save a figure as `results/figures/<stem>.svg` and `.pdf`.

### [__init__.py](__init__.py)

Package identity and units convention: [`__version__`](__init__.py#L14); rates in Hz and `W` in pA wherever a state is stored or plotted, SI inside the transfer functions.
