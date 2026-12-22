# APRMixer learning curves

This directory covers five sites. The original CSV files here cover Stations 1–3. The [Station 4 and DKASC Site 10 archive](station4-dkasc/README.md) adds the other 192 histories, the [iteration traces](station4-dkasc/README.md#iteration-traces), and the [DKASC results by horizon](station4-dkasc/results.md).

## Stations 1–3

Each link opens a PDF showing eight neural models (rows) and three seeds (columns). Station numbers are site identifiers, not supplementary figure numbers. At 15-minute resolution the four horizons correspond to 16, 32, 48 and 96 steps.

| Site | 4 h | 8 h | 12 h | 24 h |
| --- | --- | --- | --- | --- |
| Station 1 | [4 h](plots/station1_4h.pdf) | [8 h](plots/station1_8h.pdf) | [12 h](plots/station1_12h.pdf) | [24 h](plots/station1_24h.pdf) |
| Station 2 | [4 h](plots/station2_4h.pdf) | [8 h](plots/station2_8h.pdf) | [12 h](plots/station2_12h.pdf) | [24 h](plots/station2_24h.pdf) |
| Station 3 | [4 h](plots/station3_4h.pdf) | [8 h](plots/station3_8h.pdf) | [12 h](plots/station3_12h.pdf) | [24 h](plots/station3_24h.pdf) |

### Neural models

- [inventory.csv](inventory.csv) lists all 288 model–site–horizon–seed combinations. [curves.csv](curves.csv) contains 287 original training histories and one rerun.
- **Rerun (S1, PatchTST, H=16, seed=2021).** For PatchTST at Station 1 (4 h, seed 2021), the original log contained only test results. We reran training with the same data, configuration and seed. The rerun reproduced the original test MSE and MAE before external postprocessing. We retained the original test results in the analysis. The rerun ended after nine epochs. Epoch 6 had the lowest validation MSE (0.0087086). The corresponding panel is labeled “Rerun” in the [4 h plot](plots/station1_4h.pdf).
- In both files, `site` is S1, S2 or S3 and `H` counts forecast steps. In curves.csv, `train` and `validation` are capacity-factor MSE values before the plotting multiplier; `selected=1` identifies the selected epoch. PDF values are multiplied by 1,000 and displayed on a log axis.
- Solid lines with circles show training loss, dashed lines with squares show validation loss and a ring marks the selected epoch. Curves end at the last recorded epoch. Training used at most ten epochs with a patience of three.
- Training loss is the epoch mean of mini-batch MSE. APRMixer and BarePatchMixer use all validation targets to compute validation MSE; the six Time-Series-Library models average validation-batch MSE values here. Losses precede external postprocessing. APRMixer applies its own output constraints internally.

### Statistical models

[candidate_scores.csv](candidate_scores.csv) contains 60 validation scores after common postprocessing. These are candidate comparisons, **not** optimizer traces. For each site, model and horizon, `selected=1` denotes the chosen candidate. ETS uses additive seasonality with period 96: 0 = no trend; 1 = damped additive trend. SARIMA uses seasonal order (0,1,0) with period 96 and nonseasonal orders 0 = (1,0,0), 1 = (0,0,1), 2 = (1,0,1).
