# Final LSTM implementation — CS4451A

## 1. Scope
Forecast next-week U.S. finished motor gasoline product supplied (thousand barrels/day), a consumption proxy, from four EIA historical series. Keep the original data cutoff and the exact original raw and processed CSVs for reproducibility. No new features, architecture selection, or tuning were performed during consolidation. The frozen configuration is `configs/lstm_final.json`.

## 2. Reproduce the final implementation (PowerShell)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m fuel_forecaster.final_lstm historical
.\.venv\Scripts\python.exe -m fuel_forecaster.final_lstm holdout
.\.venv\Scripts\python.exe -m jupyter notebook final.ipynb
```

The notebook is already integrated in the clean snapshot. If needed, `python scripts/finalize_lstm_notebook.py` is safe to rerun. It checks the exact original LSTM cells, creates a backup, and refuses to replace an unexpectedly modified LSTM section. Other model cells are not changed. The holdout command is explicit; notebook execution does not evaluate 2026. Use existing local datasets rather than downloading current revised EIA values again. The frozen runner rejects dataset mismatches. Numerical results may vary slightly across Python/PyTorch versions and platforms. Pin `pytest==8.4.2` for the Windows Python 3.10 environment that previously failed with pytest 9.2.0.

## 3. Final configuration and comparison protocol

- 26 weekly feature rows, 12 features, one LSTM layer with 32 hidden units, output dropout 0.15, linear head.
- AdamW, learning rate 0.001, weight decay 0.0001, batch size 32, shuffled training windows, MSE, 26 epochs, seed 42.
- Two expanding-window validation folds (2008–2013 and 2013–2019) selected trial 11 and then a 52-week refitting schedule; no test data were used in the objective. The historical test had already been inspected when designing subsequent experiments; selection validation was reused.
- The shared fixed-fit comparison uses 354 target weeks, 2019-03-22 to 2025-12-26, one fit and a one-week embargo. Other models use the same 26-week flattened inputs and target dates. The adaptive model uses the same dates but refits every 52 weeks using newly released labels, so report its results separately until the other models adopt the same schedule.
- The additional 48 target weeks, 2026-01-02 to 2026-11-27, were evaluated after selection and before consolidation. The interval is shorter than the annual refit period, so only one fit occurs. No further tuning using these results. A new unseen period would be needed for another confirmatory experiment.
- Rolling one-week forecasts are issued the prior Friday. Measured inputs are at least two weeks old; calendar inputs are known in advance. Scalers are fit only on available training data. EIA historical values are revised, not real-time vintages; release dates are approximated. Persistence uses lag 2, seasonal naive uses lag 52.

## 4. Results and evidence

| Model | Historical MAE | Historical RMSE | Historical R² | Historical MAPE |
|---|---:|---:|---:|---:|
| Original LSTM | 340.79 | 582.90 | 0.2147 | 4.29% |
| Fixed tuned LSTM | 335.49 | 562.02 | 0.2700 | 4.22% |
| Multi-seed ensemble | 355.46 | 573.42 | 0.2401 | 4.46% |
| Annual retraining LSTM | 330.46 | 558.45 | 0.2793 | 4.16% |
| Persistence | 397.91 | 552.88 | 0.2935 | 4.74% |
| Seasonal naive | 610.46 | 933.75 | -1.0150 | 7.44% |

| Model | 2026 MAE | 2026 RMSE | 2026 R² | 2026 MAPE |
|---|---:|---:|---:|---:|
| Selected LSTM | 185.01 | 222.39 | 0.4362 | 2.13% |
| Persistence | 273.71 | 332.08 | -0.2571 | 3.14% |
| Seasonal naive | 234.98 | 307.09 | -0.0750 | 2.69% |

The annual model reduces average absolute error but does not beat persistence on historical RMSE. It beats both baselines on the shorter 2026 period. Do not claim that LSTM is superior to XGBoost, Random Forest or SVR until the other algorithms are evaluated under matched protocols. Keep the pandemic in the historical evaluation.

The [experiment archive](experiments/README.md) contains earlier search tables, configurations, predictions, metrics and metadata. The canonical final evidence is in [results/lstm](../results/README.md). `outputs/final_lstm/historical` and `outputs/final_lstm/holdout` contain generated predictions, per-year metrics, graphs and run metadata. These outputs are Git-ignored; track the small curated evidence files and frozen config, not model weights or virtual environments.

Earlier commands `fuel_forecaster.experiment`, `fuel_forecaster.tuning`, and `fuel_forecaster.adaptive` remain available to reproduce the development experiments. They are not the final workflow.

## 5. Development experiments (archived)

These experiments explain model selection; they are not prerequisites for the final runner. Use the frozen weekly dataset and run commands from the repository root with the project environment activated. Archived metrics and predictions remain in [experiments/](experiments/README.md). No additional predictors were adopted after the original weekly dataset. Do not tune against the already evaluated historical or 2026 periods.

### 5.1 Initial Ontario price demonstration

The first repository had historical prices and vehicle-efficiency records but no dated aggregate demand target. An initial demonstration used Ontario monthly regular gasoline prices (legacy Sheet 4) and crude oil prices (Sheet 1). It used 408 observations (January 1990–December 2023), 260 selection-training rows, 66 validation rows and 82 test rows. The 12-month input window fed two 32-unit LSTM layers, dropout 0.15 and a linear head; Adam (0.001), MSE, batch size 32, gradient clipping 1.0, maximum 100 epochs, patience 12 and seed 42. Epoch 45 was selected. Scaling and epoch selection used only permitted training/validation rows; the model was refitted before rolling one-step evaluation.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Initial price LSTM | 15.5862 | 20.0325 | 0.3412 |
| Price persistence | 6.4712 | 8.6425 | 0.8774 |

These are price errors, not fuel-volume errors. The [price demonstration evidence](experiments/price_demo/README.md) is retained for historical context. The old notebook installer is not the current workflow. The `fit_lstm`, `predict_next`, and `load_demo_data` APIs remain in `fuel_forecaster/models/lstm.py` for legacy tests and experiments; do not confuse their forecast alignment with the current release-lagged weekly protocol.

### 5.2 Original weekly demand model

After collecting four EIA series, the project moved to 1,769 weekly targets and 12 predictors, with a 26-week lookback, two 32-unit recurrent layers, dropout 0.15, Adam (0.001), MSE, batch size 32, maximum 100 epochs, patience 12 and seed 42. The original run selected epoch 30. Its results are in [experiments/lstm/](experiments/lstm/). The original weekly runner is available with `python -m fuel_forecaster.experiment`; it is not the frozen final runner.

### 5.3 Hyperparameter tuning and residual/ensemble experiments

The initial search evaluated 12 configurations on two expanding-window folds (282 validation weeks each; 849 and 1,131 fit rows), using only the 1,414 eligible pre-test rows. The larger search evaluated 24 configurations using seeds 42, 43 and 44. Curated and reproducibly sampled trials varied lookback, hidden size, layer count, dropout, learning rate, batch size, MSE/MAE/Huber loss, weight decay and training-window order. Training used AdamW, train-only scaling and gradient clipping. Shuffled independent windows did not reorder observations within a sequence. Early stopping monitored original-unit validation RMSE, restoring the best epoch; candidates were ranked by pooled validation RMSE, then MAE. Median selected epochs determined refit length. Residual models predict demand minus the latest available lag-2 demand, then add that anchor back in original units; their residual target scaler is fitted on training data only. Multi-seed runs average forecasts.

```powershell
.\.venv\Scripts\python.exe -m fuel_forecaster.tuning search --trials 12 --folds 2 --epochs 60 --patience 10
.\.venv\Scripts\python.exe -m fuel_forecaster.tuning evaluate
.\.venv\Scripts\python.exe -m fuel_forecaster.tuning search --trials 24 --folds 2 --epochs 80 --patience 12 --seeds 42 43 44 --output-dir outputs/tuning_multi
.\.venv\Scripts\python.exe -m fuel_forecaster.tuning evaluate --config outputs/tuning_multi/best_config.json --output-dir outputs/lstm_tuned_multi
```

For a smoke test use `--trials 2 --folds 1 --epochs 3 --output-dir outputs/tuning_smoke`; this is not an optimization study. CPU is the default; `--device cuda` requires a compatible PyTorch installation and `--threads` controls CPU threads. Search writes trials, fold metrics, validation baselines, validation predictions and best configuration; evaluation writes test metrics, predictions, yearly errors, histories, metadata and checkpoints into ignored `outputs/`. The archived [single-seed search](experiments/tuning/), [multi-seed search](experiments/tuning_multi/), [fixed evaluation](experiments/lstm_tuned/) and [ensemble evaluation](experiments/lstm_tuned_multi/) retain the research evidence. Trial 11 (direct, single layer) achieved 241.88 validation RMSE versus 322.62 persistence; the best multi-seed trial achieved 242.69. The single-seed model was retained for subsequent experiments.

### 5.4 Adaptive, hybrid and demand-shock experiments

Using the selected architecture and 26 fixed refit epochs, the adaptive search compared periods 0 (no retraining), 104 and 52 weeks, four blend weights and two guard options (24 combinations). Each refit uses an expanding training history; at target row s, fitting uses rows strictly before s-1. The optional guard attenuates the LSTM weight when the available demand deviates from its trailing mean beyond a training-only 99th percentile. All measured features follow the shared release-lag convention. Selection used pooled RMSE on the same two historical validation folds, not test targets.

| Refit interval | Best validation RMSE |
|---|---:|
| No refit | 248.75 |
| 104 weeks | 246.54 |
| 52 weeks | 243.26 |
| Persistence | 322.62 |

The selected annual model uses weight 1.0 and no guard. It reduces historical MAE/MAPE relative to the fixed tuned LSTM, although persistence retains slightly better historical RMSE. The adaptive and fixed protocols are reported separately. The 48-week 2026 evaluation requires only one initial fit because the interval is shorter than 52 weeks.

```powershell
.\.venv\Scripts\python.exe -m fuel_forecaster.adaptive search
.\.venv\Scripts\python.exe -m fuel_forecaster.adaptive evaluate
.\.venv\Scripts\python.exe -m fuel_forecaster.adaptive holdout
```

The final command reproduces an already observed period; it is not a new blind test. It extends the data in memory from the frozen raw sources without replacing the base CSV. See [adaptive search](experiments/adaptive_search/) and [adaptive evaluation](experiments/adaptive_eval/) for evidence. The preferred current commands are in section 2, which verify frozen data fingerprints and do not perform additional tuning.

## 6. Verification and limitations

Run `python -m pytest -q`. Tests cover sequence alignment, prediction shape, input checks, dataset parsing and causality, chronological splits, embargoes, model training, reproducible tuning, adaptive evaluation, artifact generation, frozen-data verification and notebook integration. Synthetic test fixtures validate software behavior, not research performance. The archived experiments and final evidence were generated from the real datasets (the first demonstration used the legacy price data). The 2019–2025 test period was inspected during development, the validation folds were reused, and the 2026 period has already been evaluated. Revised EIA data and approximate availability dates are limitations. The annual model's performance during major disruptions should be interpreted separately from its performance in more stable periods; retain all dates in reported aggregate metrics.
