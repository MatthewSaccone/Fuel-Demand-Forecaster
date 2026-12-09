# Archived experiment evidence

Previous results remain part of the research record, not the main results table. They document the selection process, including unsuccessful or mixed improvements. The final frozen reproduction is now in [results/lstm](../../results/README.md).

| Folder | Evidence |
|---|---|
| [price_demo](price_demo/README.md) | Initial Ontario price demonstration (not a demand experiment) |
| [lstm](lstm/) | Original weekly demand model |
| [tuning](tuning/) | 12-configuration, two-fold search |
| [tuning_multi](tuning_multi/) | 24-configuration, three-seed search |
| [lstm_tuned](lstm_tuned/) | Fixed tuned LSTM |
| [lstm_tuned_multi](lstm_tuned_multi/) | Ensemble LSTM |
| [adaptive_search](adaptive_search/) | Retraining, blending, shock protection search |
| [adaptive_eval](adaptive_eval/) | Historical adaptive evaluation |
| [svr_v1](svr_v1/) | First SVR: LSTM's 312-column inputs and folds; code, config, results, search table (superseded) |
| [svr_search](svr_search/) | Independent SVR: 1,582-configuration walk-forward validation search |

The weekly original and tuning files come from the uploaded real-data experiment ZIP; adaptive files come from the real-data reproduction runs. Final evidence is from the frozen runner (see [reproduction environment](reproduction_environment.json)); the user's Windows run used PyTorch 2.14.1 CPU. Small numeric differences are expected. Earlier prediction CSVs are kept where available, together with metrics, trial settings, training histories and metadata. Model weights and duplicate intermediate charts are not required for the archive. The 2019–2025 results are exploratory because they were inspected during development; the 2026 holdout has already been evaluated. Do not select parameters based on either of these observed periods or merge different evaluation protocols into one ranking.
