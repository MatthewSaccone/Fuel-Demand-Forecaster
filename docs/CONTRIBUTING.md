# Shared experimental protocol and contributor guide

## Where to work

Implement your assigned model in its own section of `final.ipynb`. If the code becomes large, put reusable functions in `fuel_forecaster/models/` (for example `xgboost.py`, `random_forest.py`, `svr.py`), and import them in your own cell. These files are suggested locations, not existing implementations. Avoid modifying someone else's cells or the frozen data without group agreement. Work on a branch and open a pull request.

## Common data contract

The notebook calls `shared_split(df, LOOKBACK)` with 26 weekly rows × 12 features. Tabular models receive 312 columns in chronological order; the LSTM uses the corresponding 26 × 12 sequence. `X_fit`, `y_fit`, `X_val`, `y_val` are for selection. `X_train`, `y_train` are the full eligible pre-test set for refit; `X_test`, `y_test` contain exactly the 354 historical forecast dates (2019-03-22 through 2025-12-26). The one-week label embargo is already applied. Do not reshuffle the chronological split or refit preprocessing on the test data. Shuffling training minibatches within the training set is allowed.

Use the notebook's `evaluate(name, y_test, predictions)` with predictions indexed by `y_test.index`. For example, after choosing hyperparameters using validation only:

```python
# model is the estimator/pipeline configured using validation only
model.fit(X_train, y_train)
predictions = pd.Series(model.predict(X_test), index=y_test.index)
evaluate("Your model name", y_test, predictions)
```

Use a training-only scaler in a pipeline where needed. The comparison reports MAE, RMSE, R² and MAPE (percentage); MAE/RMSE are in thousand barrels/day. Baselines are the latest available demand (lag 2) and seasonal naive (lag 52). Lower errors and higher R² are preferable. No accuracy percentage is defined for this regression problem.

## Evaluation tracks

1. Primary: fixed-fit rolling one-week predictions on identical dates and available information. Compare fixed tuned LSTM against the three other fixed-fit models.
2. Secondary: annual adaptive LSTM. Compare against other adaptive models only if they follow the same refitting and publication-delay rules.
3. 2026: 48 weekly targets from Jan 2 to Nov 27, already evaluated for LSTM; report separately. It is not an untouched holdout anymore. The earlier test period was inspected during development, so describe subsequent historical experiments as exploratory. EIA revised values are not historical release vintages.

## Before opening a pull request

Run `python -m pytest -q` in the project environment. Run the notebook from the root and ensure your predictions align with the shared dates. Keep results in `outputs/` while developing; promote only verified final metrics/predictions/plots to `results/<model>/` with run metadata. Archive previous evidence under `docs/experiments/` with experiment name, split, parameters, and limitations. Keep the frozen dataset unchanged. Do not claim superiority until all models have been evaluated under matched protocols.
