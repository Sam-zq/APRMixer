# Station 4 and DKASC Site 10

[Results by horizon, candidate scores and selected epochs](results.md) · [Iteration traces](#iteration-traces) · [Stations 1–3](../README.md)

## Epoch histories

Each plot contains eight models (rows) and seeds 2021, 2022 and 2023 (columns). Each forecast step is 15 minutes.

| Site | 4 h (16 steps) | 8 h (32) | 12 h (48) | 24 h (96) |
| --- | --- | --- | --- | --- |
| Station 4 | [4 h](plots/station4_4h.pdf) | [8 h](plots/station4_8h.pdf) | [12 h](plots/station4_12h.pdf) | [24 h](plots/station4_24h.pdf) |
| DKASC Site 10 | [4 h](plots/dkasc10_4h.pdf) | [8 h](plots/dkasc10_8h.pdf) | [12 h](plots/dkasc10_12h.pdf) | [24 h](plots/dkasc10_24h.pdf) |

The solid line with circles shows training MSE, the dashed line with squares validation MSE, and a ring the minimum validation MSE. Plots use 1,000 × MSE on a logarithmic axis. The CSV contains unscaled capacity-factor MSE. Curves stop after the last recorded epoch, without smoothing or extension.

- [inventory.csv](inventory.csv): 192 runs, their plots, epoch counts and selected epochs; S4 = Station 4, DKASC = DKASC Site 10. H is the forecast horizon in steps.
- [curves.csv](curves.csv): 1,710 epoch records. Training MSE is the unweighted average of mini-batch MSEs. Validation MSE uses all target points at both sites. The column `selected` marks the chosen checkpoint. Losses precede external postprocessing; APRMixer imposes output constraints internally.
- [selected_epochs.csv](selected_epochs.csv): 64 sets of selected epochs with their median across three seeds. The training cap was 10 epochs, with early stopping after three successive epochs without validation improvement. Selection time is not an accuracy score.
- [candidate_scores.csv](candidate_scores.csv): 40 validation MSEs after common postprocessing. The lowest unrounded score per site, horizon and model family is marked `selected=1`. These are not optimizer steps.
- [dkasc_test.csv](dkasc_test.csv): 40 all-day test records for DKASC Site 10 after common postprocessing. Statistics refer to the original experiments, not the diagnostic reruns.

## Iteration traces

[Figure 7](plots/figure7.pdf) combines the eight neural traces at DKASC Site 10 with the ETS and SARIMA optimization traces at both sites. Larger plots are available for [Station 4](plots/station4_batches.pdf), [DKASC Site 10](plots/dkasc10_batches.pdf), and [statistical model fitting](plots/optimizer_traces.pdf).

**Neural models.** We reran all eight models for the 24 h forecast (H = 96, seed 2021) at both sites to record MSE at each training update. The [iteration files](iterations/) contain 94,860 updates at Station 4 and 113,602 at DKASC. A light line shows every mini-batch loss before external postprocessing. The dark line starts at update 50 and shows the arithmetic mean of the latest 50 losses including the current batch, without resetting at epoch boundaries. The dashed vertical lines mark epochs, not validation losses. All mini-batch MSE values were positive. Figure 7 uses a base-10 log axis for 1,000 × MSE and expresses neural update counts in thousands. APRMixer stopped after nine epochs at DKASC; the other models reached ten.

**Statistical models.** Each candidate used a fixed training interval across horizons and was refitted once per site. Iteration zero is the initial objective; the remaining 132 points across the ten fits are accepted updates, not function evaluations. The ETS objective is training SSE; inset axes exclude iteration zero. The SARIMA objective is negative log-likelihood divided by the model's observation count. The short, nearly flat traces correspond to genuine accepted updates. Different objectives and vertical scales should not be compared as forecast errors. Candidate definitions are in [the results tables](results.md).

**Reproducibility.** All 16 neural reruns selected the original best epoch. The [audit](iterations/audit.csv) compares the recorded metrics with the original logs at absolute tolerance 1e-7 and relative tolerance 1e-5. Only two TimesNet runs fell outside tolerance: after common postprocessing, all-day test MSE increased from 0.01374489 to 0.01378818 at Station 4 and from 0.00758011 to 0.00758304 at DKASC. The original test scores were retained. In the audit, `clip` includes both clipping and the generation-window mask. Percentage columns equal 100 × (rerun − original) / original. Statistical comparisons use fitted parameters and the 24 h validation MSE.

Run `python plot_iterations.py --output figure7.pdf` in this directory to rebuild the composite from the CSV files. The script uses NumPy and Matplotlib and does not train models. See [plot_iterations.py](plot_iterations.py) for tested versions.

### Software note

Plot preparation and visual checks only: Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065). This is not a source of experimental measurements.

