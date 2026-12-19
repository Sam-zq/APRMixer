# APRMixer

**Adaptive empirical reference mixing for multistep photovoltaic power forecasting with limited historical data**

Penghui Fu, Xinwei Li, Yi Yang and Bingfeng Li · Henan Polytechnic University

[中文说明](README_zh.md) · [Data format](datasets/README.md) · [Learning curves](learning-curves/README.md) · [Reproducibility](docs/REPRODUCIBILITY.md)

APRMixer forecasts photovoltaic (PV) power **4, 8, 12 or 24 hours ahead** from the preceding 24 hours of power and weather observations. It uses known timestamps to describe the forecast period. It does not require weather forecasts or future weather measurements.

## How it works

Instead of predicting the entire power trajectory from scratch, APRMixer starts with a plant-specific estimate and learns how to correct it.

1. **Fit the empirical rules.** Use training data only to estimate the typical intraday generation profile, its seasonal variation and the generation window. Keep these rules fixed during model training and evaluation.
2. **Mix two references.** The daily reference uses the previous day's relative generation at the corresponding time. The recent-state reference uses a weighted average of recent relative generation. A learned gate combines them separately for each forecast step.
3. **Encode the history.** A PatchMixer branch processes overlapping patches of historical observations and empirical features. A parallel branch captures changes in the plant's operating state.
4. **Correct the reference.** The network combines a main correction with a gated short-term correction. The mixed reference and generation envelope set different limits for upward and downward adjustments. The model clips the resulting capacity factor to `[0, 1]` and sets it to zero outside the estimated generation window.

## Quick start

Use Python 3.9 or later. Install a PyTorch build compatible with your hardware, then run the following commands from the repository root:

```bash
python -m pip install -r requirements.txt
python examples/inference.py
python -m unittest discover -s tests -v
```

The example and tests use synthetic data. The example returns a tensor of shape `(2, 96, 1)`: two samples, 96 forecast steps and one capacity factor per step. These checks do not measure forecasting accuracy on real plants.

## Prepare the data

The four-station experiments use the [preprocessed PV records on Figshare](https://doi.org/10.6084/m9.figshare.17304221). Prepare one CSV per station following the [input specification](datasets/README.md). Raw data and trained checkpoints are not included.

| Station | Expected file in `datasets/` | Default capacity |
| --- | --- | ---: |
| 1 | `solar_station_1.csv` | 50 MW |
| 2 | `solar_station_2.csv` | 130 MW |
| 3 | `solar_station_3.csv` | 30 MW |
| 4 | `solar_station_4.csv` | 130 MW |

- Use unique, chronological timestamps at regular 15-minute intervals, five historical weather covariates and a raw power column named `OT`. Supply power and capacity in the same units. Do not normalize `OT` in advance.
- One covariate name must contain `total solar irradiance` (case-insensitive). Measured irradiance above 1 W/m² defines the daylight subset **for evaluation only**. The model's generation window is estimated from training data.
- The chronological split is approximately 70% training, 10% validation and 20% test. Preprocessing statistics and empirical rules are fitted on the training partition. Validation and test samples may use earlier observations as history.

## Train and evaluate

Train on Station 1 for a 24-hour forecast, then evaluate the checkpoint selected by validation MSE:

```bash
python train.py --data-root ./datasets --station 1 --horizon 96 --seed 2021 --device cuda:0
python evaluate.py --data-root ./datasets --station 1 --horizon 96 --seed 2021 --device cuda:0
```

Use `--device cpu` for CPU diagnostics. The horizon is measured in **15-minute steps**, not hours: 16 = 4 h, 32 = 8 h, 48 = 12 h and 96 = 24 h.

For a custom file, specify its name, installed capacity and a separate output directory. For example, if `OT` is in kW and the plant is rated at 500 kW:

```bash
python train.py --data-root ./datasets --csv my_station.csv --capacity 500 --horizon 96 --seed 2021 --device cuda:0 --output ./runs/my_station_h96
```

To evaluate a custom run, use the same arguments with `evaluate.py`. The launcher checks the configuration, input data and source files against the saved run. Choose a new `--output` path when any of these change.

### Four-station experiment

Run the 48 APRMixer combinations (four stations, four horizons and three seeds) sequentially:

```bash
python run_experiments.py --data-root ./datasets --stations 1 2 3 4 --horizons 16 32 48 96 --seeds 2021 2022 2023 --device cuda:0
```

Completed matching runs are skipped. Interrupted training restarts from the initial seed rather than resuming the optimizer state.

| Setting | Default |
| --- | --- |
| History length | 96 steps (24 h) |
| Patch length / stride | 16 / 8 steps |
| Mixer blocks / model width / feed-forward width | 2 / 128 / 256 |
| Dropout / batch size | 0.1 / 32 |
| Optimizer / initial learning rate | Adam / 0.0001 |
| Maximum epochs / early-stopping patience | 10 / 3 |
| Training loss / checkpoint selection | All-day MSE / lowest global all-day validation MSE |

Each run saves its configuration, environment, epoch history, checkpoint, validation and test metrics, predictions and targets under `runs/` by default. Predictions and targets are capacity factors. Multiply by the plant's installed capacity to recover power in the original units.

## Learning curves and model selection

The [learning-curves directory](learning-curves/README.md) contains the archived comparison results for **Stations 1–3**. These records are separate from the 48-run APRMixer command above.

| File | Contents |
| --- | --- |
| [Curve index](learning-curves/README.md) | 12 PDF plots grouped by station and horizon, with eight neural models and three seeds per plot |
| [Run inventory](learning-curves/inventory.csv) | All 288 neural runs, including the available epoch counts and selected epochs |
| [Epoch histories](learning-curves/curves.csv) | Training and validation MSE for the 287 runs with archived histories |
| [Candidate scores](learning-curves/candidate_scores.csv) | Validation MSE for 60 ETS and SARIMA candidate fits, not optimizer iteration traces |

For PatchTST at Station 1, 4 h, seed 2021, only test results were retained. The missing training history is marked in the plot and inventory; it was not reconstructed.

The accompanying supplementary material reports the learning curves for Station 4 and [DKASC Site 10](https://dkasolarcentre.com.au/source/alice-springs/dka-m7-a-phase) in Figures S1–S8. The DKASC experiment used separate site-specific preprocessing and training. The four-station launcher does not run that experiment.

## Implementation and reproducibility

- [Training implementation](reproduction/APRMixer.py) — the default. It preserves the original initialization order and checkpoint keys.
- [Clean implementation](models/APRMixer.py) — the active architecture for reading and inference. Select it with `--implementation clean`. It accepts the same checkpoints, but fresh training with the same seed can start from different weights.
- [Data loader](data_provider/pv_data_loader.py) — preprocessing, empirical features and window construction.
- [Configuration](configuration.py) and [training engine](training/engine.py) — model settings, optimization, checkpoint selection and evaluation.

Both implementations return a tensor of shape `[batch, horizon, 1]`. The last historical input channel is the power capacity factor. See the [inference example](examples/inference.py) for the input tensors and time features.

This repository provides the APRMixer training and evaluation pipeline, not the training code for the external baselines or every experiment in the manuscript. See the [reproducibility notes](docs/REPRODUCIBILITY.md), [validation checks](docs/VALIDATION.md) and [source manifest](docs/source_manifest.json) for details.

## Acknowledgments

Parts of the data loader and learning-rate utility were adapted from Time-Series-Library. The [third-party MIT notice](third_party/LICENSE_TSLIB) applies to that code and does not establish a license for the original APRMixer code.
