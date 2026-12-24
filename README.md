# SciML diagnosis of a first-order mean field: reproduction notebooks

*Diagnosing mean-field reductions of spiking networks with machine learning:*
*from single-neuron fits to network forecasts* (Bossard et
al., 2026, preprint, [arXiv:2612.33347](https://arxiv.org/abs/2612.33347)).

## Authors :
- Yannaël Bossard (Y.B): main author and scientific leader [conceptualization, methodology, software, validation, formal analysis, investigation, writing -- orignal draft -- reviewing & editing]
- Axel Even (A.E): [writing -- reviewing & editing]
- Hugo M. Martin (H.M): [writing -- reviewing & editing]
- Pr. Alain Destexhe (A.D): [project administration, funding acquisition, writing -- reviewing & editing]

Contact: [yannael.bossard@ens-paris-saclay.fr](mailto:yannael.bossard@ens-paris-saclay.fr)


## AI usage declaration :

Two AI assistants were used throughout this project under the scientific direction of authors.

- Anthropic (Claude) frontier public models  : Coding assistant         (under the lead of Y.B)
- OpenAI (ChatGPT) frontier public models    : Brainstorming assistant  (under the lead of Y.B)


**Claude Code (Anthropic)** assisted Y.B. with developing, testing, and documenting the original research code and this public companion repository.
**ChatGPT/Codex (OpenAI)** assisted Y.B. with scientific brainstorming, hypothesis development, experimental design, literature searches, critical review of methods and code, and numerical cross-checks of selected results.
Both assistants also contributed to drafting and revising scientific documentation.

Y.B always had the lead for all scientific decisions and reviewing throughout the project. The authors take full responsibility for the methods, results and interpretations presented in the study.

**History of the study:**
Y.B and A.E observed that population forecasts from the transfer function (TVBSim model) were very sensitive to circuit settings. --> In preliminary comparisons, Y.B. replaced the quadratic effective threshold first with a cubic polynomial, and surprinsingly measured that it was fitting better single neurons, but performing worst on network forecast. --> Y.B replaced the threshold by a small multilayer perceptron, which confirmed the previous observation: a transfer function that predicts firing-neuron more accurately can give a worse forecast of population activity. That reversal motivated the study. --> Y.B suspected the independent Poisson hypothesis in the threshold moments and calibration, the erfc-form of the transfer function, and the first-order truncation of the mean-field, and wanted to identify which parts of an existing reduction need to change in priority, and to estimate margin of improvement (which parts are responsible for largest discrepancies). --> Y.B used the component-replacement approach with data-driven surrogates described in the review [arXiv:2608.00306](https://doi.org/10.48550/arXiv.2608.00306). --> With Claude Code assistance, they implemented and tested three approaches to fitting network trajectories: refitting the original effective threshold, learning the transfer function, and learning the full population dynamics. The quantitative comparisons assessed how much forecast error each change could recover.
--> While interpreting these results, Y.B. discussed the Poisson-input hypothesis with ChatGPT/Codex. These discussions helped connect the forecast errors to the statistics of recurrent synaptic inputs, identify relevant literature, and develop the ideas behind models C, G, and J. ChatGPT/Codex also helped
review the methods and code and cross-check selected numerical results.
--> With Claude Code assistance, under the suggestions of Codex, Y.B used spike replay to assess how recurrent inputs affected single-neuron firing at matched mean input rates. Comparing population responses at the observed network state with full network forecasts then showed how errors could compensate through recurrent feedback. Y.B. led the interpretation and reviewed the results. Both assistants helped draft and revise the companion repository's documentation.



## Overview

A mean field of a spiking network can miss the network's dynamics for several reasons: the
single-neuron response it uses may be miscalibrated, its equations may use the population
state poorly, or the state may lack a variable. This repository lets a reader reproduce the
paper's figures and main comparisons, refit its principal models and regenerate its principal
network simulations on a laptop. Seven notebooks follow the argument of the paper,
rebuild its five figures, write out the equations and let the reader inspect, repeat or retrain
every retained fit with the principal models and reproduce every result presented in the study.
[`DATASETS.md`](DATASETS.md) describes every simulated dataset and how to
regenerate it; the [source guide](src/sciml_mf1/helper.md) maps the package `sciml_mf1`.

This repository is the entry point and is self-contained: the notebooks and recipes need
nothing else. An optional [extended data archive](#extended-data-optional), deposited on
Zenodo (DOI [10.5281/zenodo.25465858](https://doi.org/10.5281/zenodo.25465858)), adds the trial-level observations, forecasts and calibration records for
readers who want to audit the results further.

The reference network is the "b10" circuit: 8,000 regular-spiking (RS) excitatory and 2,000
fast-spiking (FS) inhibitory conductance-based adaptive exponential integrate-and-fire (AdEx)
neurons, directed random connectivity p = 0.05, RS spike-triggered adaptation b_E = 10 pA.
Every model forecasts four seconds of the population rates and mean adaptation
X1 = (nu_E, nu_I, W) from a past-only start and the known external input.

## Reading order

We strongly recommend to read the notebooks in this order.
Each one opens with its question and ends with what it
established and what it leaves open. Notebook k assumes that all statements
and results from previous notebooks [1,k-1] are known.

Some of the notebooks (especially notebook 3) go a little bit further, and in
more details, beyond the results presented in the attached article. We
recommend first reading the article to get the big picture, and then delving
into specific notebooks/codes/data that interest you.


| # | Notebook | Question | Paper figure | Run All |
|---|---|---|---|---:|
| 1 | [`01_transfer_function_basics`](notebooks/01_transfer_function_basics.ipynb) | How is a transfer function measured, and where does it enter the mean field? | — | about 35 s |
| 2 | [`02_cells_to_network`](notebooks/02_cells_to_network.ipynb) | Does a better cellular fit give a better network forecast? | Figure 1 | about 45 s |
| 3 | [`03_recurrent_input_replay`](notebooks/03_recurrent_input_replay.ipynb) | Is the network's input Poisson, does the difference matter, development of three network-recurrent input statistics informed models (C, G, and J), what fails at zero adaptation, and what does conductance add on cells? | Figure 2 | 1.5-2 min |
| 4 | [`04_network_fits`](notebooks/04_network_fits.ipynb) | What can be learned from b10 SNN trajectories? | Figure 3 | about 2.5 min |
| 5 | [`05_physiological_transfer`](notebooks/05_physiological_transfer.ipynb) | What survives a change in physiology? | Figure 4 | 5-6 min |
| 6 | [`06_learner_validation`](notebooks/06_learner_validation.ipynb) | How were the learners validated and chosen, and which errors remain? | — | 30-35 s |
| 7 | [`07_coupled_node_transmission`](notebooks/07_coupled_node_transmission.ipynb) | Nine coupled copies of a model: how much of the response one and two links away could a reader predict from an isolated node? | Figure 5 (file `figS2`); the notebook's second figure (`figS1`) is not in the paper | about 10 s |


Notebook 01 ends with an optional cell, switched off by default, that calibrates the
network-informed transfer functions G and J from scratch on a small teaching budget: new
network runs, the statistics of what their neurons receive, isolated cells driven with those
statistics, and the two fits, saved and reloaded from a fresh `results/runs/calibration-<time>/`.
With the switch off the cell prints the planned workload and Run All is unchanged. Switched on
(`RUN_CALIBRATION = True`) it needs Brian 2 and took 8 minutes with four workers on the 8-core
laptop that built this repository (a network run needs about 0.4 GB of free memory per worker);
`python recipes/inputs_calibrate_from_scratch.py --full` runs the same four steps from a
terminal (without `--full` it only prints the plan; `--workers`, `--seed`, `--graphs`,
`--trials`, `--conditions`, `--cells` and `--condition` change the experiment). The teaching
budget demonstrates the published procedure. It is not expected to reproduce the fitted
coefficients or the forecast accuracy of the paper, and its models are valid only for the
circuit and the range of stationary states they were calibrated on.

Notebooks 02 to 05 rebuild the paper's first four figures and notebook 07 the fifth.
Notebook 03 holds the input-law
diagnostics, including the compensation at b_E = 0 (section 6), the conductance and
drive-distance cell tests (section 7) and Figure 2 (section 8). Notebook 06 holds the
learner validation: known-field recovery, convergence and learning curves, starts and
alternative learners, numerical safeguards and the first milliseconds after a fast input
change.
Notebook 07 stands outside the paper's single mean-field study: 9 copies of each
frozen model on a 3 × 3 grid, linked by delayed excitatory projections and compared model
against model. It produces figure 5 of the preprint. It has no spiking reference for the
coupled grid (which was estimate to very expensive computational cost regarding the very
low signal level at the opposite corner, hence requiring to average over large
number of simulations).

## Setup

Python 3.11. `requirements-lock.txt` pins every package this repository was built and checked
with (on Windows, Python 3.11.15): the science (NumPy, SciPy, Matplotlib), Brian 2 for the
network simulations, Jupyter for the notebooks, pytest and Ruff for the checks. From the
repository root, on Windows (PowerShell or Command Prompt):

```bat
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
.venv\Scripts\python -m jupyter lab notebooks
```

On Linux or macOS:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m jupyter lab notebooks
```

The commands below write `python` for the interpreter of that environment
(`.venv\Scripts\python` or `.venv/bin/python`, or `python` after activating it). Instead of the
pinned versions, `python -m pip install -e ".[notebooks,snn,dev]"` installs this package with
its three optional groups: `notebooks` (Jupyter), `snn` (Brian 2) and `dev` (pytest, Ruff).
The package itself needs no install: the notebooks and recipes find `src/` on their own, and
the tests through `pythonpath` in `pyproject.toml`.

Open a notebook and run all cells. Its first cell prints where `sciml_mf1` was imported from.
The notebooks read only the files shipped in `data/` and `results/checkpoints/`, need no
network access or cluster, and write only to `results/figures/` and fresh
`results/runs/<name>-<time>/` directories: a second Run All never changes a reference file.
The Run All times above were measured on a Windows laptop from a fresh copy of the
public files; all seven take about 15 minutes together.

Checks (about 2 minutes):

```bash
python -m pytest                 # 180 tests: the bundled data reproduce the recorded numbers
python -m ruff check . && python -m ruff format --check .
```

The tests need pytest and, for the network tests (`tests/test_network.py` and one test of
`tests/test_calibration.py`), Brian 2; without Brian 2 those tests are skipped. One test of
`tests/test_archive_scores.py` needs the extended data and is skipped without them.

## Computing environments

The code was developed and tested across three computing environments.

| Environment | Operating system | Processor | CPU cores |
|---|---|---|---:|
| Laptop | Windows 11 | Intel Core Ultra 7 256V | 8 |
| Workstation | Ubuntu 24.04 LTS | Intel Core i7-4770 | 4 (8 threads) |
| Cluster | Linux | Dual AMD EPYC 7502 per node | 4 × 64 |

All computations, including neural network training, were performed on CPUs.
The cluster was used to parallelize large simulation and calibration campaigns.
Selected reference simulations were reproduced identically across all three
environments.

All seven notebooks can be executed on a standard laptop using the bundled
datasets, without requiring a GPU or access to a computing cluster.

## What can be reproduced

This companion grew out of MesoReduce, our exploratory repository for a larger
project with several ongoing studies and publications. We assembled the code,
data and notebooks for this paper in a small standalone repository so readers
can find and reproduce the results easily. We ran the notebooks from a fresh
copy to check that the public files reproduced our results. We invite readers
to repeat that check and try the same approach for their own studies.

We selected the data included here to make the main results reproducible
on a laptop while keeping the repository lightweight. We provide the
single-cell measurements, network training targets, fitted parameters,
selected individual trials and per-case results needed to reconstruct
the five figures and verify the main comparisons. The seven principal
network datasets, comprising 16,848 simulations, can be regenerated
from the supplied simulation code, configurations and random seeds.
Some additional calibration and validation experiments are documented
through their recorded measurements and results. The [dataset guide](DATASETS.md)
describes which data are included, how to regenerate the network
simulations and what the optional [extended data](#extended-data-optional) add. The
[retained claims](#retained-claims) table specifies the level of
reproduction provided for each listed result.

### 1. Figures and scores from the bundled arrays

| What | Command | Time |
|---|---|---|
| All five figures and every score of the notebooks | Run All in the seven notebooks | about 15 minutes |
| The sealed comparison of Figure 3: losses 0.004122 (theta_1), 0.003878 (MF1-MLP-TF, mean of three seeds), 0.002672 (X1-MLP) and 0.002763 (theta_1 + offset), contrasts and intervals | `python recipes/network_rescore_d06.py` | seconds |
| The physiological transfer of Figure 4: losses, coverage (strict C 166 of 672 cases, strict G 149 of 672, both continued 672 of 672) and changes from nominal | `python recipes/transfer_rescore.py --full` | seconds |
| The frozen forecasts rerun on the transfer settings | `python recipes/transfer_forward_check.py --quick` (`--full`, `--full --cg`) | 1 min (15 min, 45 min) |
| J, the joint response, rerun with this package: its Figure 2 trace against the bundled lab trace | `python recipes/inputs_joint_forecast.py --quick` (`--full`) | under 1 min (1.5-3 min) |
| J on the transfer settings: the 672 forecasts behind its curves in Figure 4 (653 complete, 19 stops at its declared boundary) | `python recipes/transfer_joint_forecasts.py --quick` (`--full --workers 6`) | 1.5-3 min (about 8 CPU-h) |
| The coupled grid of notebook 07 rerun with this package against the bundled trajectories: one case per kind of model and source (all 132 cases) | `python recipes/coupled_grid_rerun.py --check --workers 4` (`--all --workers 4`) | 8 min (about 1 h) |
| The mechanistic ablation of notebook 03, section 6.1, run again: the earlier joint-response candidate G2 at the 16 observed states without adaptation, in five configurations; all 80 evaluations compared with the retained ones; contributions to the excitatory rate +3.76 Hz (averaging over heterogeneous inputs), -1.76 Hz (E-I pairing), -1.68 Hz (inhibitory regularity) | `python recipes/inputs_ablation.py` (`--states` for every state) | seconds |
| Every per-future loss of Figures 3 and 4 rebuilt from the trials and the forecasts: 1,468 valid forecasts in the sealed comparison and 8,084 in the transfer study, 653 of them of J; the 288 references and starts of the training cohort rebuilt from its 4,608 runs | `python recipes/archive_recompute_scores.py --data-root PATH` (needs the [extended data](#extended-data-optional)) | about 10 s |

The two rescoring recipes re-aggregate the bundled per-case losses: they simulate nothing. The
notebooks and the forward check recompute forecasts from the frozen models, starts and inputs
and compare them with the stored forecasts (agreement to about 1e-13). J
(`sciml_mf1.joint_response`) is implemented in this package from its frozen record and checked
against values of the laboratory's implementation; its transfer forecasts were made with this
package on a cluster and are bundled (`data/figure_cases/transfer_joint.npz`). The three
contributions of the ablation are single ablations at fixed coefficients: each switches one
mechanism off in the full response, and they do not form a unique additive decomposition
(the three sum to +0.31 Hz; pairing and regularity taken one at a time give -3.45 Hz, while
the independent-input control, which removes them together with the slow excitatory
modulation, gives -3.15 Hz).

### 2. Refits of the principal models from the included fitting inputs

| Model | Command | Cost | Inputs |
|---|---|---|---|
| Cellular quadratic, th_nn, rate_nn_raw | `python recipes/cells_fit_quadratic.py --full` (also `cells_fit_th_nn.py --full`, `cells_fit_rate_nn.py --full`) | seconds to about 5 min | `data/cells/` |
| C and G responses, statistics map | `python recipes/inputs_fit_response.py --full`; `python recipes/inputs_fit_map.py --full` | seconds to minutes | `data/recurrent_inputs/` |
| J, the published calibration: input statistics of 40 training networks, renewal law of inhibition, RS and FS cell responses (179 and 118 fitted conditions) | `python recipes/inputs_fit_joint.py --full` (`--quick`) | about 30 s (10 s) | `data/joint_calibration/` |
| theta_1 | `python recipes/network_fit_theta1.py --full --yes` | recorded 2.5 h (zero start) + 1.3 h (perturbed start) on one core | `data/network_fits/training_panel.npz`, `data/cohorts/training.json` |
| MF1-MLP-TF | `python recipes/network_fit_mlptf.py --full --yes` (`--seed 141002`, `--workers 4`) | recorded about 9 CPU-h per seed | training and development panels and cohorts |
| X1-MLP | `python recipes/network_fit_x1mlp.py --full --yes` (`--seed 142101` ... `142108`) | recorded about 18 CPU-h per start | training and development panels and cohorts |
| Local refits at b_E = 0 pA and tau_e = 6 ms | `python recipes/transfer_local_refit.py --full --condition bE0` (`tauE6p0`) | recorded 0.4-1.6 CPU-h per start on the cluster, 3-12 h on a laptop | `data/figure_cases/transfer_refit_panels.npz` |

Without `--yes`, the three network fits print their recorded cost and stop (to prevent unwanted
heavy calculs); the local refit starts at once.
Each recipe also has a `--quick` mode (seconds to minutes) that runs the same
code on a bounded case or a known answer. The full network trainings were not repeated for
this repository. Their starts were checked: initial parameters, normalizers, specification
digests and stage-0 losses equal the recorded ones, the first curriculum stage of MF1-MLP-TF
and X1-MLP repeats the recorded stage (parameters within 6e-11), the theta_1 objective equals
the recorded one at the zero and the frozen correction (relative difference below 2e-14), and
every cellular, C / G and map fit reproduces its frozen coefficients. From the shipped panels,
the frozen MF1-MLP-TF (seed 141001) and X1-MLP give their recorded training and development
losses (relative difference below 2e-16), and the theta_1 objective at the frozen correction is
the recorded 0.003786.

The J recipe repeats the calibration of the J used in the paper from the measurements of the
original study, without reading the frozen model before the fits are done. It is separate from
the teaching calibration of notebook 01, which runs the same procedure on new, small
simulations. The recipe
prints both and lists the seven items it reads as declared settings and does not refit: four
decisions taken in earlier studies (the quadratic structure of the statistics map, the
constancy of the timing in b_E, the choice of renewal inhibition and of a fitted dead time),
the normalization of the lag curves, the declared operating domain and the numerical settings
([`DATASETS.md`](DATASETS.md#how-each-cell-level-transfer-function-was-calibrated), *J*).

### 3. Simulations regenerated from the cohort definitions

These need Brian 2. A network run takes about 75-130 s and 0.4 GB on one laptop core.

| What | Command | Time |
|---|---|---|
| One run of any cohort, compared with the bundled data | `python recipes/network_simulate_cohort.py sealed_test --graph 111 --history probe_constant --trial 1` | about 2 min |
| One future (all its trials), or more | `python recipes/network_simulate_cohort.py development --graph 107 --history g107_gaussian --workers 4`; add `--yes` above 16 runs | about 90 s per run and core |
| The generator on its reference run | `python recipes/network_simulate_member.py --quick` (`--full`) | 15 s (about 2 min) |
| The recorded arrivals of one replay parent, then their replay into isolated cells | `python recipes/network_regenerate_events.py --full`, then `python recipes/inputs_replay.py --full --events results/runs/network_events-<time>/b10-g51-s54340-constant.npz` with the folder the first command printed | 2-4 min, then seconds |
| Sample conditions of the isolated-cell tables simulated again (independent input, and the generated input laws of C and G) and compared with the stored rates; no Brian 2 needed | `python recipes/cells_regenerate_check.py --quick` (`--full`) | 20 s (about 1 min) |

`python recipes/network_simulate_cohort.py` alone lists the seven cohorts (16,848 runs in
all). [`DATASETS.md`](DATASETS.md) gives each cohort's composition, seeds and cost, and
[which arrays each regeneration was compared with](DATASETS.md#regeneration-witnesses): on the
laptop that built this repository the checked runs were equal bit for bit; on another platform
expect agreement within the trial-to-trial noise, not bit for bit.


## Data

* [`data/README.md`](data/README.md) lists every bundled file and what it holds: the
  per-case results behind every figure and score, the trial means and starts the network fits
  are trained on, the isolated-cell data and the derived input statistics.
* [`DATASETS.md`](DATASETS.md) describes every simulated dataset: its purpose, its circuit
  and conditions, its graphs, histories, trials and seeds, its size and cost, what this
  repository holds of it and the command that regenerates it. The identities of the seven
  network cohorts (graphs, history definitions, seeds) are in `data/cohorts/`.
* Selected trajectories are bundled (trial means and starts of the fitted cohorts, the trials
  of the graph-111 probe, the Figure 1 panel, the traces of the figures); the complete set of
  trials is not (the seven network cohorts alone hold 16,848 runs of 10 s). The single
  trials of the seven cohorts and the stored forecasts of the sealed comparison, the exposed
  assessment and the transfer study are in the extended data below; any run of the seven
  cohorts can be regenerated from `data/cohorts/` with `recipes/network_simulate_cohort.py`.

## Extended data (optional)

The extended reproduction archive is deposited on Zenodo under the DOI
[10.5281/zenodo.25465858](https://doi.org/10.5281/zenodo.25465858). This
repository stays the starting point: the archive is not needed by any notebook, nor by any
recipe except the one named below.

| Archive | Holds | Use it to |
|---|---|---|
| `network_observations_and_forecasts` | Trial-level network observations (population rates and adaptation on 5 ms bins), among them the 4,608 single runs of the training cohort, the forecasts of every model variant with their recorded validity, run identities and the original score records of Figures 1, 3 and 4 | Rebuild every per-future loss from trials and forecasts, and the training panel from its single runs: `python recipes/archive_recompute_scores.py --data-root PATH` |
| `calibration_and_mechanistic_experiments` | The retained measurements and records behind the cell-level calibrations (cell batches, controlled cells, input statistics of the training networks), the comparison of input laws, the recorded-input replay, the study without adaptation with its ablation, and the calibration-efficiency controls | Audit a calibration beyond the compact tables bundled here |
| `learner_validation` | The retained records and settings behind notebook 06 (teacher recovery, convergence, learning curves, the eight X1-MLP initializations, alternative learners, numerical controls, the first milliseconds), the transfer controls that the first archive does not hold, and the runs of the coupled grid of notebook 07 | Check a number that notebook 06 marks as *extracted* |
| `companion_v0.1.0` | A frozen copy of this repository (version 0.1.0) | Cite or reuse the exact code and data of the paper |

Each archive has its own README and a manifest with the size, SHA-256, content and origin of
every file, and can be used on its own. [`DATASETS.md`](DATASETS.md#getting-the-full-data)
says which archive holds what.

## What is in the repository

```
notebooks/            the seven notebooks, the published sources (shipped with their outputs)
src/sciml_mf1/        the package: circuit, inputs, network, responses, mean fields, fits,
                      scores (src/sciml_mf1/helper.md: the source guide)
recipes/              command-line recipes: --quick (minutes) and --full (explicit, costly)
data/                 bundled reference data (immutable); data/README.md lists every file
  cohorts/, network_fits/, cells/, figure_cases/, recurrent_inputs/, joint_calibration/,
  learners/, coupled_grid/ (notebook 07)
results/checkpoints/  frozen provider records and network weights (immutable)
results/figures/      the five paper figures, rebuilt by the notebooks (SVG and PDF): fig1 to
                      fig4 and figS2 (Figure 5 of the paper), and figS1 (notebook 07 only)
tests/                fast checks (python -m pytest)
DATASETS.md           the simulated datasets and how to regenerate them
CITATION.cff          how to cite this work
LICENSE               MIT terms for the companion software
LICENSE-DATA          CC BY 4.0 notice for the data, frozen parameters, checkpoints and figures
pyproject.toml, requirements-lock.txt   package metadata and the pinned environment
```

Sizes of the public file set: about 36 MB in all (about 190 files, none above 3 MB), of which
bundled data 27.2 MB (`data/figure_cases` 7.3 MB, `data/recurrent_inputs` 6.5 MB,
`data/network_fits` 3.3 MB, `data/learners` 3.0 MB, `data/coupled_grid` 2.9 MB,
`data/joint_calibration` 2.4 MB, `data/cohorts` 0.6 MB, `data/cells` 0.3 MB,
`results/checkpoints` 0.9 MB), the seven notebooks with their outputs 5.2 MB and the figures
(SVG and PDF) 2.2 MB.

## Retained claims

The table lists the paper's retained claims, the notebook section that shows each one and how
far it is reproduced here: *recomputed* means the notebook recomputes the number from bundled
per-case, per-anchor or per-graph data and compares it with the recorded value; *rerun* means
it runs the models or simulations again; *refitted* means a fit is repeated from bundled
measurements and compared with the frozen coefficients; *extracted* means it shows a recorded
value whose inputs are not bundled, with the boundary stated in the notebook (the retained
records are in the [extended data](#extended-data-optional)).

| # | Result | Notebook | Reproduced here |
|---|---|---|---|
| C01 | The erfc transfer function and where it enters MF1 | 01, sections 3-6 | rerun |
| C02 | Held-out cell errors of the cellular quadratic, th_nn and rate_nn_raw | 02, section 2 | recomputed |
| C03 | theta_1's own held-out cell error, 5.87 / 11.91 Hz (RS / FS) | 02, section 2 (theta_1 row of Figure 1a) and section 7 | computed here |
| C04 | Better cell fits do not give better network forecasts (6 of 6 cases) | 02, sections 4-6 | rerun |
| C05 | Recorded recurrent arrivals are not Poisson (Fano 1.22 E, 0.78 I) | 03, section 1 | recomputed |
| C06 | Mean-matched replay: recorded arrivals give RS cells about 1.8 Hz less than Poisson | 03, section 2 | recomputed (every target: after regenerating the events) |
| C07 | Recorded arrivals and their native replay regenerate exactly | 03, section 2 (bundled example) | rerun (Brian2) |
| C08 | C and G: equations, controlled-cell fits and the statistics map | 03, section 3 | rerun |
| C09 | C and G raise the b10 5 Hz gain; their open-loop offsets | 03, sections 4.1-4.3 | recomputed |
| C10 | The joint response fails its W criterion in 19 of 21 b100 cohorts | 03, section 5 | 6 of 21 recomputed, 15 extracted |
| C24 | b0 consistency: th_nn is right on independent-input cells, +2 / +3.5 Hz too high on network-like ones, close in open loop | 03, section 6 | recomputed (some cell columns extracted) |
| C25 | b0 compensation: averaging +3.76 Hz against pairing -1.76 and regularity -1.68 Hz (G2 ablation) | 03, section 6.1; `recipes/inputs_ablation.py` | recomputed from stored evaluations (notebook); rerun: all 80 evaluations (recipe) |
| C26 | The exact-replay ledger at b0: a separate attribution sequence with the same signs | 03, section 6.2 | recomputed |
| C27 | One b0 forecast failure of C beside its supported b10 result (graphs 76 / 77) | 03, section 6.3 | extracted (per-cohort biases) |
| C28 | Conductance at fixed calculated moments: -4.86 -> -0.39 Hz, 92 % of the FS gap removed | 03, section 7.1 | recomputed |
| C29 | Conductance-aware FS threshold: renewal RMSE 7.47 -> 1.42 Hz | 03, section 7.2 | recomputed (baseline within 0.007 Hz) |
| C30 | Drive-aware FS threshold: renewal RMSE 1.343 -> 0.689 Hz | 03, section 7.2 | recomputed |
| C31 | Neither cell-level gain passed a network development gate; no fresh cohort was run | 03, section 7.3 | extracted |
| C42 | Figure 2: six cell-level transfer functions on the graph-111 probe, including one new forecast of the frozen joint response J | 03, section 8 | recomputed (C and G rerun; J: bundled lab trace, its first 0.6 s rerun with this package, all 4 s by recipe) |
| C43 | J implemented in this package: the Figure 2 trace and 168 observed transfer states agree with the laboratory's implementation to round-off | 03, section 8; 05, section 4 | rerun (lab values bundled) |
| C11 | Sealed I06a losses of the three fits, the offset and the sampling term | 04, sections 4-5 | recomputed (from per-future losses) |
| C12 | Planned contrasts; the offset recovers 93.7 % of X1's gain | 04, section 5.1 | recomputed |
| C13 | Figure 3: the graph-111 probe and the paired scores | 04, sections 4 and 6 | rerun |
| C14 | Context models on the sealed cohort (th_nn, strict C / G, TVBSim) | 04, section 5.2 (losses) and section 6 (traces) | recomputed |
| C15 | Late bias, onset and plateau errors; disjoint start / reference blocks | 04, sections 5.3-5.4 | recomputed |
| C16 | The three fitting recipes and the X1 bank (4 of 8 starts) | 04, section 7 | first stages rerun; full fits: longer compute |
| C23 | Exposed six-graph assessment and the X1 bank | 04, section 7 | recomputed |
| C17 | Figure 4: physiological transfer on 14 settings | 05, sections 2-5 | rerun |
| C44 | J on the transfer settings: 653 of 672 forecasts complete; lowest loss after the origin offset at b_E = 0 pA, about a third of the change along tau_i | 05, sections 2-4 | recomputed (16 forecasts rerun; all by recipe) |
| C18 | C / G coverage on transfer, strict and continued | 05, section 2 | recomputed |
| C19 | theta_1 predicts the wrong sign of the change at tau_e = 6 ms | 05, section 6 | recomputed |
| C20 | Local refits recover the accuracy at b_E = 0 pA and tau_e = 6 ms | 05, section 7 | recomputed (refit: longer compute) |
| C21 | Which physiological parameter each model can read | 05, section 1 | documentation |
| C32 | Known-field recovery: the strict historical gate failed; task-matched controls recover MF1 teachers on 4 s, not the slow teacher | 06, sections 1.1-1.2 | extracted verdicts; slow-mode ratios recomputed |
| C33 | An executable known-answer check of the objective, its gradient and the LM solver | 06, section 1.3 | rerun |
| C34 | Convergence: every LM stage of the four frozen fits stopped at its budget; losses plateau 0.0008-0.0010 above the sampling floor (MF1-MLP-TF) | 06, section 2.1 | extracted (stage records) |
| C35 | Learning curves: histories matter, graphs give diminishing returns near 12, repeats add little | 06, section 2.2 | recomputed |
| C36 | One layer of 16 against two of 32, and the ridge screen, at the pilot budget | 06, section 2.3 | recomputed |
| C37 | Changed X1 initialization: 6 of 8 starts meet the selection rule (exploratory) | 06, section 3.1 | recomputed |
| C38 | Trees and a discrete-step MLP beat persistence one bin ahead but lose to MF1-erfc in 4 s recursion | 06, section 3.2 | recursive scores recomputed; one-bin losses extracted |
| C39 | Numerical safeguards: step halving, constant-drive roots and slow modes, validity screens, pulse amplitudes | 06, sections 4.1-4.3 | extracted; counts and medians recomputed |
| C40 | The first 5 ms after the excitatory-share probe: every mean field reacts too early | 06, section 4.4 | rerun |
| C41 | Priming leaves -0.37 Hz after forwarding the start mismatch; edge conductances did not help a held-out prediction | 06, section 4.5 | intervals recomputed from per-graph values |
| C22 | The reference SNN regenerates retained members (bit for bit apart from 1e-11 round-off in expected arrivals) | recipe only | rerun (Brian2) |
| C45 | The published J follows from its original measurements (40 training networks, 1,348 simulated cell conditions, 179 RS and 118 FS fitted conditions): thresholds, statistics map, pair timing and dispersion law to rounding; the renewal law with a fitted dead time is one of several equivalent local minima | `recipes/inputs_fit_joint.py` | refitted (simulations not repeated; four upstream decisions and three inherited settings read as declared) |
| C46 | Given the measured excitatory rate, the adaptation equation reproduces W to about 0.01 pA over four seconds: the W error of a forecast comes from its rate error | 05, *Does the adaptation error come from the rate forecast?* | recomputed |
| C47 | Figure 5: a pulse on a 3 x 3 grid of coupled mean fields. The centre keeps 2.81 % of the source peak on average (2.40 % estimated from an isolated node); the opposite-corner peak stays below 0.3 % of the source peak; sources that agree stay within 0.30 mHz two links away | 07 | recomputed from the retained runs of the ten models; rerun by `recipes/coupled_grid_rerun.py`; no spiking reference exists for the grid |
| C48 | Every per-future loss of Figures 3 and 4 follows from the trials and the forecasts (1,468 and 8,084 valid forecasts; each loss equal to the bundled one); the 288 references and the two starts of the training panel follow from the 4,608 single runs of the training cohort (largest difference 1e-13, tolerance 1e-10) | `recipes/archive_recompute_scores.py` | recomputed from the extended data |
| C49 | Stored isolated-cell rates are met again by new simulations of sample conditions (96 conditions, independent input and the input laws of C and G; every difference within 3 standard errors) | `recipes/cells_regenerate_check.py` | rerun |
| C50 | The calibration data of the cell-fitted transfer functions: 2,297 conditions, 1,422 fitted, 297,088 cell realisations (independent input); 2,297, 1,435, 209,728 (C and G); 1,348, 297, 27,456 and 40 network runs (J); 532, 384, 4,256 (the reduced calibration Lean C) | [`DATASETS.md`](DATASETS.md), isolated-cell sections and calibration data of J | counted from the bundled tables (first three); Lean C: extracted (extended data) |
| C51 | Calibration cost: Lean C took 1.58 core-hours and matched the full C within the margins in 20 of 24 continued forecasts (every b_E >= 5 pA; not at 0 and 2.5 pA), while all 24 strict forecasts left the calibrated support; a recalibration at p = 0.04 (1,928 conditions, 183,040 realisations, a 40-run map) took about 2.4 core-hours | none | extracted: retained records of the extended data (`calibration_and_mechanistic_experiments`, folder `calibration_efficiency/`); not rerun |
| C52 | The input laws were chosen on arrival statistics: the law of C and G fitted on one graph and tested on the other; for J, renewal against Poisson unpaired inhibition (joint squared relative error 0.0089 against 0.0471 on the 40 training networks) | 03, sections 1 and 3 (the laws); `recipes/inputs_fit_joint.py` (prints the choice it inherits) | extracted (selection records of the extended data, folder `input_law_selection/`) |
| C53 | With the peak excitatory conductance lowered at tau_e = 6 ms to keep the integral Q_e tau_e, the rate increase of the network nearly vanishes (+0.93 to -0.06 Hz on the development graphs), while theta_1 and the cellular quadratic still predict decreases of 2.1 and 2.9 Hz | none | extracted: retained scores, trials and forecasts of the extended data (`learner_validation`, folder `adaptation_and_transfer_controls/`); the network side can be recomputed there |
| C54 | What the average over neurons does in J: at the late states of the 12 transfer graphs (nominal physiology, constant probe, drive 2.5 Hz), the excitatory response of the frozen J is 2.78 Hz at the mean input alone and 4.31 Hz with its 9 x 9 average over the spread of inputs, against 4.69 Hz in the network | [`DATASETS.md`](DATASETS.md#worked-example-the-average-over-neurons-in-j) (source and calculation); `tests/test_joint_response.py` | recomputed (open loop at observed states, frozen J; the 9 x 9 evaluation carries support flags at the 12 states) |

## How to cite

Please cite the article: Y. Bossard, A. Even, H. M. Martin and A. Destexhe, 
*Diagnosing mean-field reductions of spiking networks with machine learning:
from single-neuron fits to network forecasts*, preprint, 2026,
[arXiv:2612.33347](https://arxiv.org/abs/2612.33347) [q-bio.NC].
[`CITATION.cff`](CITATION.cff).
The repository is <https://github.com/YannaelB/SciML_MF1_diagnostic>.

The archived reproduction package, a snapshot of this repository (`companion_v0.1.0.zip`,
version 0.1.0) with the [extended data](#extended-data-optional), has the Zenodo DOI
[10.5281/zenodo.25465858](https://doi.org/10.5281/zenodo.25465858).

## License

Two licences apply, by kind of material.

* **Software: MIT.** The original companion software, including the notebook code and the
  software documentation, is available under the [MIT License](LICENSE), with the copyright
  notice of that file.
* **Data, frozen parameters, checkpoints and figures: CC BY 4.0.** The original data
  (`data/`), the frozen model parameters and checkpoints (`results/checkpoints/`) and the
  figures (`results/figures/` and the figures stored in the notebooks) are available under
  the Creative Commons Attribution 4.0 International licence: see
  [`LICENSE-DATA`](LICENSE-DATA). The extended data carry the same terms.

Material from other sources keeps its attribution: see [Data provenance and
attribution](#data-provenance-and-attribution). To give credit, see [How to cite](#how-to-cite).

## Data provenance and attribution

Every bundled file was extracted from the retained, hash-checked study records of the ongoing
MesoReduce project (not distributed with this repository); [`data/README.md`](data/README.md)
describes each file and [`DATASETS.md`](DATASETS.md) the simulations behind them. The code
here is a compact re-implementation of the MesoReduce code used for the paper: the notebooks
compare its forecasts with the retained ones (agreement to about 1e-13 Hz), and the spiking
network regenerates retained runs (see the
[regeneration witnesses](DATASETS.md#regeneration-witnesses)).

Scientific sources of the models:

- Review of master-equation mean-field models: Bossard, Bekri and Destexhe
  (2026), *Mechanistic bridges from receptors to whole-brain dynamics: promise and limits of
  master-equation mean-field models*, [arXiv:2608.00306](https://arxiv.org/abs/2608.00306).
- The rate prefactor of the cellular fits: Carlu et al. (2020), *J Neurophysiol* 123, 1042.
- Deterministic rheobase of the exponential integrate-and-fire neuron (the drive distance of
  notebook 03, section 7): Fourcaud-Trocmé et al. (2003), *J Neurosci* 23, 11628.
- The TVBSim transfer-function pair is a coefficient pair of the laboratory's internal TVBSim
  code (revision `90bb733`), calibrated within the team (Hugo M. Martin); it is used here as
  an external context model only and has no separate publication. The TVB-AdEx framework of
  that code: Sacha et al. (2025), *Nat Comput Sci* 5, 405.
