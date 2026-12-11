# Final SVR implementation — CS4451A

## 1. Scope
The SVR forecasts next-week U.S. finished motor gasoline product supplied (thousand barrels/day). It follows the same protocol as XGBoost and the Random Forest, so the four models are compared on equal terms:

- **Inputs:** the shared 312-column window (26 weekly rows × 12 release-lagged predictors from `shared_split`).
- **Tuning:** the shared chronological fit/validation split; settings are chosen by validation MAE only.
- **Testing:** one fit on all pre-test observations, then one evaluation on the 354 shared test weeks (2019-03-22 to 2025-12-26).

The code is in `final.ipynb`, section 4.4 (cells `svr-tune` and `svr-test`). The search takes about 15 seconds.

## 2. Model
`TransformedTargetRegressor(make_pipeline(StandardScaler(), SVR()), transformer=StandardScaler())`: inputs and target are standardized on the training rows only, so C and epsilon are in standard deviations.

An SVR fits a function that ignores errors smaller than epsilon and penalizes larger ones; C sets how closely it fits the training data. A linear kernel fits a weighted sum of the inputs; an RBF kernel fits a smooth nonlinear function whose locality is set by gamma.

**Search (444 settings).** Three target formulations, each with 148 kernel settings:

| Target formulation | What the SVR predicts (added back before scoring) |
|---|---|
| level | demand |
| change from latest demand | demand − `gasoline_demand_lag_2` |
| change from 4-week mean | demand − `gasoline_demand_mean_4` |

- RBF (120): C ∈ {0.3, 1, 3, 10, 30, 100}, gamma ∈ {0.03, 0.1, 0.3, 1, 3} / 312, epsilon ∈ {0.05, 0.1, 0.25, 0.5}
- Linear (28): C ∈ {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1}, epsilon ∈ {0.05, 0.1, 0.25, 0.5}

The change formulations matter for the RBF kernel: like a tree model, it cannot predict far outside the range of its training targets, and April 2020 demand was below anything in the training data.

## 3. Selection (validation only)

Best validation MAE (thousand barrels/day):

| Target formulation | Linear | RBF |
|---|---:|---:|
| level | 227.82 | 236.07 |
| change from latest demand | **224.62** | 232.24 |
| change from 4-week mean | 227.26 | 225.06 |

**Selected:** linear kernel, C = 0.1, epsilon = 0.25, predicting the change from the latest demand. The best RBF setting is within 0.4 MAE, so the kernel choice matters little. Predicting a change rather than the level helps both kernels, as it did for XGBoost.

## 4. Results, 2019–2025 (exploratory)

| Model | MAE | RMSE | R² | MAPE |
|---|---:|---:|---:|---:|
| XGBoost | **310.54** | **472.24** | **0.485** | **3.79%** |
| Random Forest | 334.94 | 553.93 | 0.291 | 4.21% |
| LSTM (fixed tuned) | 335.49 | 562.02 | 0.270 | 4.22% |
| **SVR** | 346.82 | 546.12 | 0.311 | 4.27% |
| Persistence | 397.91 | 552.88 | 0.294 | 4.74% |
| Seasonal naive | 610.46 | 933.75 | −1.015 | 7.44% |

| Year | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | All except 2020 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SVR RMSE | 272.2 | 1062.0 | 554.4 | 416.0 | 388.1 | 327.8 | 315.5 | 394.2 |
| Persistence RMSE | 329.9 | 858.2 | 482.7 | 582.1 | 530.4 | 450.0 | 445.4 | 481.1 |

Diebold–Mariano tests (h = 1, Harvey correction), p-values for squared / absolute loss:

| SVR vs | p (squared) | p (absolute) | Better |
|---|---:|---:|---|
| Persistence | 0.883 | 0.011 | SVR on absolute error |
| XGBoost | 0.020 | 0.005 | XGBoost |
| Random Forest | 0.643 | 0.294 | tied |
| LSTM (fixed tuned) | 0.389 | 0.319 | tied |

**Interpretation.** The SVR beats persistence on typical weekly error (MAE 12.8% lower, significant) and in every year except 2020 and 2021. It is statistically tied with the Random Forest and LSTM and significantly behind XGBoost. Its RMSE is the second best because it missed the 2020 collapse by less than the Random Forest and LSTM. Outside 2020 it has the highest RMSE of the four models. 2021, the recovery year, is its weakest year relative to the others: a model trained once on pre-2019 data has no information about the post-2020 level.

## 5. Limitations
- 2019–2025 is exploratory: the group examined this period during development.
- The model is fitted once, before 2019, and is never updated with later data. This matches the other models in the comparison, but it hurts after regime changes such as 2020–2021.
- EIA values are revised vintages, and publication delays are approximated (same as all models).
- On macOS the notebook limits OpenMP to one thread (first code cell), because XGBoost and PyTorch ship conflicting OpenMP libraries. This does not affect the SVR. XGBoost's results can differ slightly from runs on other platforms.
