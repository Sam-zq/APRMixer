# Results by horizon and model selection

[Return to plots and data](README.md)

## DKASC Site 10: all-day test results

The models shared forecast origins at each horizon. All outputs were clipped and masked using the common generation window. Neural results are means ± sample standard deviations across seeds 2021, 2022 and 2023. The statistical models each have a single result per horizon. Rows are ordered by mean MSE. Bold indicates the best unrounded value for each metric. [Full precision](dkasc_test.csv).

### 4 h (16 steps)

| Model | MAE | MSE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| TimesNet | **0.02698 ± 0.00030** | **0.00434 ± 0.00008** | **0.06588 ± 0.00064** | **0.94681 ± 0.00103** |
| APRMixer | 0.02830 ± 0.00033 | 0.00468 ± 0.00008 | 0.06843 ± 0.00057 | 0.94262 ± 0.00096 |
| TimeMixer | 0.02891 ± 0.00058 | 0.00481 ± 0.00005 | 0.06938 ± 0.00037 | 0.94101 ± 0.00063 |
| iTransformer | 0.02828 ± 0.00016 | 0.00489 ± 0.00003 | 0.06991 ± 0.00023 | 0.94011 ± 0.00040 |
| PatchTST | 0.03375 ± 0.00031 | 0.00497 ± 0.00002 | 0.07048 ± 0.00016 | 0.93913 ± 0.00028 |
| TimeXer | 0.03431 ± 0.00049 | 0.00511 ± 0.00002 | 0.07149 ± 0.00016 | 0.93737 ± 0.00029 |
| BarePatchMixer | 0.03190 ± 0.00033 | 0.00545 ± 0.00009 | 0.07379 ± 0.00061 | 0.93328 ± 0.00111 |
| DLinear | 0.03260 ± 0.00003 | 0.00634 ± 0.00003 | 0.07960 ± 0.00017 | 0.92236 ± 0.00033 |
| ETS | 0.04413 | 0.00754 | 0.08686 | 0.90756 |
| SARIMA | 0.03243 | 0.00764 | 0.08739 | 0.90643 |

### 8 h (32 steps)

| Model | MAE | MSE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| APRMixer | **0.03193 ± 0.00050** | **0.00599 ± 0.00015** | **0.07741 ± 0.00098** | **0.92660 ± 0.00187** |
| TimesNet | 0.03207 ± 0.00035 | 0.00610 ± 0.00027 | 0.07806 ± 0.00175 | 0.92534 ± 0.00333 |
| PatchTST | 0.03786 ± 0.00014 | 0.00651 ± 0.00004 | 0.08071 ± 0.00027 | 0.92022 ± 0.00054 |
| TimeMixer | 0.03368 ± 0.00067 | 0.00663 ± 0.00006 | 0.08140 ± 0.00035 | 0.91884 ± 0.00069 |
| iTransformer | 0.03278 ± 0.00014 | 0.00668 ± 0.00003 | 0.08170 ± 0.00016 | 0.91823 ± 0.00031 |
| BarePatchMixer | 0.03515 ± 0.00037 | 0.00671 ± 0.00010 | 0.08194 ± 0.00062 | 0.91776 ± 0.00125 |
| TimeXer | 0.03869 ± 0.00041 | 0.00681 ± 0.00004 | 0.08251 ± 0.00026 | 0.91660 ± 0.00053 |
| DLinear | 0.03531 ± 0.00003 | 0.00754 ± 0.00001 | 0.08681 ± 0.00005 | 0.90770 ± 0.00011 |
| SARIMA | 0.03487 | 0.00909 | 0.09535 | 0.88864 |
| ETS | 0.05605 | 0.01083 | 0.10407 | 0.86733 |

### 12 h (48 steps)

| Model | MAE | MSE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| APRMixer | **0.03313 ± 0.00114** | **0.00644 ± 0.00011** | **0.08028 ± 0.00066** | **0.92109 ± 0.00129** |
| TimesNet | 0.03430 ± 0.00040 | 0.00672 ± 0.00010 | 0.08198 ± 0.00062 | 0.91772 ± 0.00124 |
| PatchTST | 0.03891 ± 0.00116 | 0.00721 ± 0.00003 | 0.08488 ± 0.00018 | 0.91178 ± 0.00038 |
| BarePatchMixer | 0.03657 ± 0.00021 | 0.00724 ± 0.00008 | 0.08509 ± 0.00050 | 0.91135 ± 0.00104 |
| TimeMixer | 0.03574 ± 0.00048 | 0.00743 ± 0.00015 | 0.08617 ± 0.00089 | 0.90908 ± 0.00189 |
| iTransformer | 0.03470 ± 0.00004 | 0.00748 ± 0.00001 | 0.08648 ± 0.00008 | 0.90844 ± 0.00017 |
| TimeXer | 0.03976 ± 0.00068 | 0.00752 ± 0.00007 | 0.08670 ± 0.00039 | 0.90796 ± 0.00083 |
| DLinear | 0.03624 ± 0.00001 | 0.00796 ± 0.00003 | 0.08922 ± 0.00016 | 0.90253 ± 0.00036 |
| SARIMA | 0.03574 | 0.00965 | 0.09822 | 0.88189 |
| ETS | 0.05995 | 0.01214 | 0.11019 | 0.85133 |

### 24 h (96 steps)

| Model | MAE | MSE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| APRMixer | **0.03597 ± 0.00341** | **0.00700 ± 0.00008** | **0.08366 ± 0.00046** | **0.91431 ± 0.00094** |
| BarePatchMixer | 0.03774 ± 0.00010 | 0.00772 ± 0.00002 | 0.08788 ± 0.00009 | 0.90544 ± 0.00019 |
| TimesNet | 0.03616 ± 0.00050 | 0.00779 ± 0.00019 | 0.08828 ± 0.00105 | 0.90457 ± 0.00227 |
| PatchTST | 0.04105 ± 0.00023 | 0.00797 ± 0.00007 | 0.08925 ± 0.00040 | 0.90247 ± 0.00087 |
| TimeXer | 0.04152 ± 0.00010 | 0.00820 ± 0.00003 | 0.09057 ± 0.00016 | 0.89957 ± 0.00036 |
| TimeMixer | 0.03746 ± 0.00013 | 0.00822 ± 0.00020 | 0.09067 ± 0.00112 | 0.89933 ± 0.00248 |
| iTransformer | 0.03697 ± 0.00008 | 0.00830 ± 0.00002 | 0.09108 ± 0.00010 | 0.89843 ± 0.00023 |
| DLinear | 0.03716 ± 0.00001 | 0.00837 ± 0.00002 | 0.09151 ± 0.00009 | 0.89747 ± 0.00021 |
| SARIMA | 0.03650 | 0.01016 | 0.10079 | 0.87561 |
| ETS | 0.05858 | 0.01224 | 0.11062 | 0.85017 |

## ETS and SARIMA: validation MSE

Bold indicates the selected candidate at each site and horizon, using unrounded all-day validation MSE after common postprocessing. The two ETS candidates have additive seasonality with a period of 96 (candidate 0: no trend; 1: damped additive trend). SARIMA orders 0, 1 and 2 are (1,0,0), (0,0,1) and (1,0,1), respectively, all with seasonal order (0,1,0) at period 96. At DKASC, ETS filled gaps in the fitting input with the most recent available observation at the same time of day. SARIMA retained missing observations. Test targets were unchanged. [Full precision](candidate_scores.csv).

### Station 4

| Candidate | 4 h | 8 h | 12 h | 24 h |
| --- | ---: | ---: | ---: | ---: |
| ETS: No trend | **0.0100339** | **0.0160982** | **0.0194671** | **0.0235046** |
| ETS: Damped additive trend | 0.0106212 | 0.0174264 | 0.0208475 | 0.0249586 |
| SARIMA: (1,0,0) | 0.0124533 | 0.0161346 | 0.0176013 | 0.0191523 |
| SARIMA: (0,0,1) | 0.0197934 | 0.0201370 | 0.0202790 | 0.0205003 |
| SARIMA: (1,0,1) | **0.0116667** | **0.0155738** | **0.0172220** | **0.0189731** |

### DKASC Site 10

| Candidate | 4 h | 8 h | 12 h | 24 h |
| --- | ---: | ---: | ---: | ---: |
| ETS: No trend | **0.0037849** | **0.0056824** | **0.0066082** | **0.0061467** |
| ETS: Damped additive trend | 0.0037849 | 0.0056824 | 0.0066082 | 0.0061467 |
| SARIMA: (1,0,0) | 0.0048851 | 0.0056801 | 0.0059096 | 0.0061576 |
| SARIMA: (0,0,1) | 0.0062931 | 0.0063820 | 0.0063808 | 0.0063983 |
| SARIMA: (1,0,1) | **0.0043952** | **0.0053892** | **0.0057143** | **0.0060579** |

## Median selected epoch

For each seed, the selected checkpoint minimizes validation MSE. Cells give the median across the three seeds. Earlier selection does not imply better test performance. [Values for each seed](selected_epochs.csv).

### Station 4

| Model | 4 h | 8 h | 12 h | 24 h |
| --- | ---: | ---: | ---: | ---: |
| APRMixer | [5](plots/station4_4h.pdf) | [6](plots/station4_8h.pdf) | [4](plots/station4_12h.pdf) | [4](plots/station4_24h.pdf) |
| BarePatchMixer | [6](plots/station4_4h.pdf) | [6](plots/station4_8h.pdf) | [4](plots/station4_12h.pdf) | [4](plots/station4_24h.pdf) |
| iTransformer | [8](plots/station4_4h.pdf) | [9](plots/station4_8h.pdf) | [5](plots/station4_12h.pdf) | [6](plots/station4_24h.pdf) |
| PatchTST | [9](plots/station4_4h.pdf) | [9](plots/station4_8h.pdf) | [5](plots/station4_12h.pdf) | [7](plots/station4_24h.pdf) |
| TimeMixer | [8](plots/station4_4h.pdf) | [9](plots/station4_8h.pdf) | [9](plots/station4_12h.pdf) | [8](plots/station4_24h.pdf) |
| TimeXer | [6](plots/station4_4h.pdf) | [10](plots/station4_8h.pdf) | [8](plots/station4_12h.pdf) | [7](plots/station4_24h.pdf) |
| TimesNet | [4](plots/station4_4h.pdf) | [2](plots/station4_8h.pdf) | [3](plots/station4_12h.pdf) | [1](plots/station4_24h.pdf) |
| DLinear | [10](plots/station4_4h.pdf) | [10](plots/station4_8h.pdf) | [8](plots/station4_12h.pdf) | [6](plots/station4_24h.pdf) |

### DKASC Site 10

| Model | 4 h | 8 h | 12 h | 24 h |
| --- | ---: | ---: | ---: | ---: |
| APRMixer | [4](plots/dkasc10_4h.pdf) | [3](plots/dkasc10_8h.pdf) | [4](plots/dkasc10_12h.pdf) | [2](plots/dkasc10_24h.pdf) |
| BarePatchMixer | [9](plots/dkasc10_4h.pdf) | [10](plots/dkasc10_8h.pdf) | [9](plots/dkasc10_12h.pdf) | [8](plots/dkasc10_24h.pdf) |
| iTransformer | [8](plots/dkasc10_4h.pdf) | [10](plots/dkasc10_8h.pdf) | [9](plots/dkasc10_12h.pdf) | [10](plots/dkasc10_24h.pdf) |
| PatchTST | [6](plots/dkasc10_4h.pdf) | [8](plots/dkasc10_8h.pdf) | [6](plots/dkasc10_12h.pdf) | [6](plots/dkasc10_24h.pdf) |
| TimeMixer | [10](plots/dkasc10_4h.pdf) | [9](plots/dkasc10_8h.pdf) | [10](plots/dkasc10_12h.pdf) | [10](plots/dkasc10_24h.pdf) |
| TimeXer | [7](plots/dkasc10_4h.pdf) | [6](plots/dkasc10_8h.pdf) | [6](plots/dkasc10_12h.pdf) | [6](plots/dkasc10_24h.pdf) |
| TimesNet | [8](plots/dkasc10_4h.pdf) | [10](plots/dkasc10_8h.pdf) | [5](plots/dkasc10_12h.pdf) | [6](plots/dkasc10_24h.pdf) |
| DLinear | [10](plots/dkasc10_4h.pdf) | [9](plots/dkasc10_8h.pdf) | [9](plots/dkasc10_12h.pdf) | [10](plots/dkasc10_24h.pdf) |
