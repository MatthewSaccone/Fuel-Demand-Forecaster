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

## SVR

The SVR uses the shared 312-column inputs and fit/validation split, like XGBoost and the Random Forest. It is tuned and evaluated inside the [final notebook](../final.ipynb) (section 4.4), which takes about 15 seconds, so no separate result files are kept. 2019–2025 test (exploratory): MAE 346.82, RMSE 546.12, R² 0.311, MAPE 4.27%. See [SVR methodology](../docs/SVR-FINAL.md).
