# Final SVR implementation — CS4451A

## 1. Scope
Forecast next-week U.S. finished motor gasoline product supplied (thousand barrels/day). The SVR is an **independent model**. It shares only the task with the other models:

| Shared with the group | SVR's own |
|---|---|
| Frozen processed dataset (`dataset/processed/fuel_demand_weekly.csv`) | 48 engineered features (section 3) |
| Target and units | Residual target around the 4-week mean |
| The 354 comparison weeks, 2019-03-22 to 2025-12-26 (last 20% of rows) | Walk-forward validation, 2009-01-02 to 2019-03-08 |
| Release rule: a forecast uses demand up to target − 2 weeks | Refit schedule (every 4 weeks, selected on validation) |
| Metric definitions (MAE, RMSE, R², MAPE) and baselines | Search space and selection |

It does not use the LSTM's 26 × 12 window (`shared_split`), its validation folds or its refit schedule, and it does not import PyTorch. Code: `fuel_forecaster/models/svr.py`. Frozen configuration: `configs/svr_final.json`. The previous SVR (v1), which used the LSTM's inputs and folds, is archived in `docs/experiments/svr_v1/`.

## 2. Reproduce

```bash
.venv/bin/python -m pytest -q tests/test_svr.py
.venv/bin/python -m fuel_forecaster.models.svr final     # frozen config on 2019–2025, seconds
.venv/bin/python -m fuel_forecaster.models.svr holdout   # frozen config on 2026, rebuilt from dataset/raw
.venv/bin/python -m fuel_forecaster.models.svr search    # full validation search, ~1.75 h on 10 cores
```

On Windows use `.\.venv\Scripts\python.exe`. Runs write to `outputs/` (Git-ignored). Curated results are in `results/svr/`; the search table is in `docs/experiments/svr_search/`.

## 3. Model

**Features (48).** Every value is known at the forecast origin (the Friday before the target week). Demand terms use only demand lagged two or more weeks; a test checks that changing demand at week *k* first changes the features at week *k* + 2.

| Group | Features |
|---|---|
| recent | demand at t−2 … t−8 |
| smooth | 4-, 13- and 52-week means and exponential averages (half-life 2 and 8 weeks) of released demand |
| annual | demand at t−51, t−52, t−53; year-over-year change of the 4-week mean; last year's move from t−54 to t−52 |
| calendar | sine/cosine of day of year, harmonics 1–3 |
| holidays | target week contains Thanksgiving, Christmas, New Year, July 4, Memorial Day, Labor Day; federal holiday count |
| holiday_lags | the same six flags for weeks t−2 and t−52 (holidays that distorted the lagged demand) |
| market | gasoline price, 4-week log change of gasoline and crude prices, inventory, its 4-week and 52-week change (all from the dataset's lag-2 columns) |

**Estimator.** `StandardScaler` on inputs and on the residual target, fitted on the training rows of each refit, then `sklearn.svm.SVR`.

| Setting | Value |
|---|---|
| Features | all 48 (`through_market`) |
| Target | demand − 4-week mean of released demand, added back after prediction |
| Kernel | RBF, C = 3, gamma = 0.1 / 48, epsilon = 1.0 (standardized units) |
| Protocol | walk-forward: refit every 4 weeks on all labels released by the forecast origin (expanding window) |

The residual target matters for an RBF kernel: it cannot predict outside the range of its training targets, and April 2020 demand (5,065) is below anything seen before 2019 (6,321).

## 4. Selection (validation only)
1,582 configurations, scored by walk-forward RMSE (then MAE) on 532 validation weeks, 2009-01-02 to 2019-03-08. Validation ends two weeks before the first test week, so no test label is ever used.

* **Stage 1 (1,512):** 6 nested feature sets × 3 anchors (last released week, 4-week mean, 4-week mean + last year's move) × 84 kernel settings (RBF: C ∈ {3, 10, 30, 100}, gamma_scale ∈ {0.01, 0.03, 0.1, 0.3}, epsilon ∈ {0.1, 0.25, 0.5, 1.0}; linear: C ∈ {0.01 … 1}, same epsilons), refit every 13 weeks.
* **Stage 2 (70 new):** the top 10 with refit every 1, 4, 13 or 52 weeks and an expanding or 10-year window.

| Variant (best of its kind) | Validation RMSE |
|---|---:|
| recent + smooth | 270.16 |
| + annual | 253.76 |
| + calendar | 242.35 |
| + holidays | 239.71 |
| + holiday lags | 239.75 |
| **+ market (all 48; selected)** | **237.19** |
| Best linear kernel | 238.28 |
| Best with "last released week" anchor | 239.93 |
| Selected settings, 10-year window instead of expanding | 240.58 |
| Persistence (same weeks) | 329.31 |

Findings: (1) almost all of the gain comes from features, especially the annual and seasonal terms; (2) kernel, anchor and refit frequency change validation RMSE by less than 1%, so the result does not hinge on one setting; (3) using all history beats a 10-year window.

## 5. Results, 2019–2025 (exploratory)
These weeks were inspected during the earlier LSTM and SVR v1 work, so the numbers are exploratory. Nothing in this model was selected on them.

| Model | MAE | RMSE | R² | MAPE |
|---|---:|---:|---:|---:|
| **SVR (refit every 4 weeks)** | 332.93 | **533.74** | **0.3416** | **4.13%** |
| SVR (single fit) | 342.54 | 540.11 | 0.3256 | 4.23% |
| SVR v1 (archived) | 350.01 | 546.61 | 0.3095 | 4.33% |
| Random Forest (single fit) | 334.94 | 553.93 | 0.2909 | 4.21% |
| LSTM (fixed tuned) | 335.49 | 562.02 | 0.2700 | 4.22% |
| LSTM (annual retraining) | 330.46 | 558.45 | 0.2793 | 4.16% |
| Persistence | 397.91 | 552.88 | 0.2935 | 4.74% |
| Seasonal naive | 610.46 | 933.75 | −1.0150 | 7.44% |

In the notebook's main comparison (models trained once), the entry is **SVR (single fit)**; the refitted SVR is compared with the annually retrained LSTM.

RMSE excluding 2020: SVR (refit) 351.66, SVR (single fit) 363.64, Random Forest 347.5, LSTM fixed 352.4, LSTM annual 345.2, persistence 481.14. The SVR's overall RMSE lead over the other models comes from 2020, where it missed the collapse by less; in other years they are level or slightly ahead.

| Year | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SVR RMSE | 255.8 | 1105.1 | 412.6 | 410.7 | 359.6 | 309.4 | 315.2 |
| Persistence RMSE | 329.9 | 858.2 | 482.7 | 582.1 | 530.4 | 450.0 | 445.4 |

The SVR beats persistence in every year except 2020. With demand data two weeks old, no model can anticipate the March–April 2020 collapse; persistence wins that year only because it copies the collapse after it happens. Walk-forward refitting matters most just after the shock: in 2021 the SVR's RMSE is 412.6 against 495.9 for the single fit.

Diebold–Mariano tests (h = 1, Harvey correction) on the 354 errors (squared loss / absolute loss):

| SVR vs | p (squared) | p (absolute) |
|---|---:|---:|
| Persistence | 0.66 | < 0.001 |
| Seasonal naive | < 0.001 | < 0.001 |
| LSTM (fixed tuned) | 0.31 | 0.81 |
| LSTM (annual retraining) | 0.37 | 0.82 |
| SVR v1 | 0.51 | 0.11 |

The SVR's absolute errors are significantly smaller than persistence's. Its leads over the LSTMs and SVR v1 are not significant at 5%; the squared-loss tests are dominated by the 2020 weeks. The notebook (Section 5.4) runs the same test for the single-fit models: SVR vs Random Forest p = 0.58 / 0.46, and no pair of models differs significantly.

## 6. 2026 holdout
48 weeks, 2026-01-02 to 2026-11-27, rebuilt in memory from the archived raw files (the frozen processed CSV is unchanged). Same walk-forward protocol. The 2026 weeks were not used in any v2 design or selection decision. They were scored once before with SVR v1, so treat this as a near out-of-sample check, not a pristine one.

| Model | MAE | RMSE | R² | MAPE |
|---|---:|---:|---:|---:|
| **SVR** | **166.37** | **212.07** | **0.4873** | **1.93%** |
| LSTM (annual retraining) | 185.01 | 222.39 | 0.4362 | 2.13% |
| SVR v1 (archived) | 208.16 | 250.71 | 0.2835 | 2.40% |
| Seasonal naive | 234.98 | 307.09 | −0.0750 | 2.69% |
| Persistence | 273.71 | 332.08 | −0.2571 | 3.14% |

Diebold–Mariano (squared / absolute): SVR vs persistence p = 0.001 / < 0.001; vs seasonal naive p = 0.03 / 0.03; vs SVR v1 p = 0.03 / 0.01; vs LSTM (annual) p = 0.44 / 0.14.

## 7. Limitations
- 2019–2025 is exploratory (inspected before this model was built). The 2026 holdout has now been used for SVR v1 and v2; do not tune on it further.
- The SVR's inputs differ from the shared 312-column window on purpose. All inputs come from the same frozen dataset under the same release rule, but the comparison is between full forecasting approaches, not between learners on identical inputs.
- The SVR refits every 4 weeks on released test-period labels (as the adaptive LSTM does annually); the single-fit version is the like-for-like entry in the main comparison with the other single-fit models.
- EIA values are revised vintages; publication delays are approximated (same as all models).
- The search is slow (~1.75 h on 10 cores) because 1,512 stage-1 configurations each refit 41 times; `final` and `holdout` take seconds.
