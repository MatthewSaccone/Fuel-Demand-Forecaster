# Final research results

This directory is the tracked evidence for the selected LSTM. Other algorithms should add their own verified results here when completed; no placeholder metrics are provided. Generated reruns go to the ignored `outputs/` directory.

## Historical comparison (2019–2025; 354 weeks, exploratory)

| Model | MAE | RMSE | R² | MAPE |
|---|---:|---:|---:|---:|
| Fixed tuned LSTM | 335.49 | 562.02 | 0.2700 | 4.22% |
| Annual retraining LSTM (separate protocol) | 330.46 | 558.45 | 0.2793 | 4.16% |
| Persistence | 397.91 | 552.88 | 0.2935 | 4.74% |
| Seasonal naive | 610.46 | 933.75 | -1.0150 | 7.44% |

[Metrics](lstm/historical/metrics.csv) · [Predictions and fit dates](lstm/historical/predictions.csv) · [Yearly metrics](lstm/historical/yearly_metrics.csv) · [Metadata](lstm/historical/run_metadata.json)

![Historical forecasts](lstm/historical/forecasts.png)

[RMSE comparison](lstm/historical/rmse.png) · [Yearly RMSE](lstm/historical/yearly_rmse.png)

## 2026 evaluation (48 weeks; previously evaluated)

| Model | MAE | RMSE | R² | MAPE |
|---|---:|---:|---:|---:|
| Selected LSTM | 185.01 | 222.39 | 0.4362 | 2.13% |
| Persistence | 273.71 | 332.08 | -0.2571 | 3.14% |
| Seasonal naive | 234.98 | 307.09 | -0.0750 | 2.69% |

[Metrics](lstm/holdout/metrics.csv) · [Predictions](lstm/holdout/predictions.csv) · [Yearly metrics](lstm/holdout/yearly_metrics.csv) · [Metadata](lstm/holdout/run_metadata.json)

![2026 forecasts](lstm/holdout/forecasts.png)

[RMSE comparison](lstm/holdout/rmse.png)

The 48-week period is shorter than the 52-week refit schedule, so one fit occurs. Historical persistence still has the lowest RMSE; the LSTM wins MAE/MAPE and beats both baselines in 2026. No comparisons with the other three ML algorithms have been established. Data are EIA revised historical values, not real-time vintages. For earlier experiments see [the archive](../docs/experiments/README.md), for methodology see [the final LSTM guide](../docs/LSTM-FINAL.md), and for frozen parameters see [configuration](../configs/lstm_final.json).

## SVR (independent model; see [SVR methodology](../docs/SVR-FINAL.md))

Walk-forward RBF SVR on its own 48 features, refitted every 4 weeks on released labels; selected on 2009–2019 validation only ([configuration](../configs/svr_final.json)).

| Version | Period | MAE | RMSE | R² | MAPE |
|---|---|---:|---:|---:|---:|
| Refit every 4 weeks | 2019–2025 (354 weeks, exploratory) | 332.93 | 533.74 | 0.3416 | 4.13% |
| Single fit | 2019–2025 (354 weeks, exploratory) | 342.54 | 540.11 | 0.3256 | 4.23% |
| Refit every 4 weeks | 2026 (48 weeks) | 166.37 | 212.07 | 0.4873 | 1.93% |
| Single fit | 2026 (48 weeks) | 165.93 | 212.47 | 0.4851 | 1.92% |

The single-fit SVR is the entry in the notebook's main comparison of models trained once; the refitted SVR is compared with the annually retrained LSTM.

[Metrics](svr/metrics.csv) · [Predictions and fit dates](svr/predictions.csv) · [Yearly metrics](svr/yearly_metrics.csv) · [Metadata](svr/run_metadata.json) · [Forecasts](svr/forecasts.png) · [Yearly RMSE](svr/yearly_rmse.png) · [2026 metrics](svr/holdout_metrics.csv) · [2026 predictions](svr/holdout_predictions.csv) · [2026 forecasts](svr/holdout_forecasts.png)

The SVR's leads over the LSTM and Random Forest are not statistically significant (Diebold–Mariano p ≥ 0.14), and outside 2020 the other models are level or slightly ahead. Its inputs and refit schedule differ from the LSTM's by design, so this compares forecasting approaches, not learners on identical inputs.
