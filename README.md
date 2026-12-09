# Fuel Demand Forecaster — CS4451A

A Western University group machine-learning project comparing XGBoost, Random Forest, Long Short-Term Memory (LSTM) and Support Vector Regression (SVR) for next-week U.S. gasoline demand forecasting. The target is EIA finished motor gasoline product supplied (thousand barrels/day), a proxy for demand rather than measured retail consumption.

## Start here

| Resource | Purpose |
|---|---|
| [Final notebook](final.ipynb) | Shared data, feature engineering, model implementations and comparison |
| [Results](results/README.md) | Final LSTM and SVR tables, predictions and report-ready plots |
| [Dataset](dataset/README.md) | Frozen data, sources, units and preprocessing |
| [Experimental protocol](docs/CONTRIBUTING.md) | Model-owner instructions and fair evaluation rules |
| [LSTM methodology](docs/LSTM-FINAL.md) | Selected architecture and reproduction commands |
| [SVR methodology](docs/SVR-FINAL.md) | SVR selection, results and reproduction commands |
| [Experiment archive](docs/experiments/README.md) | Previous trials, metrics, configurations and predictions |

## Quick start

Run from the repository root. Python 3.11 is recommended; the original Windows experiments also ran on Python 3.10. Use CPU for closest numerical reproduction.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m jupyter notebook final.ipynb
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m jupyter notebook final.ipynb
```

Select the `.venv` Python kernel in Jupyter or VS Code. Run the notebook from top to bottom. The supplied frozen snapshot contains real EIA raw and processed data. **Do not refresh the EIA data to reproduce published metrics.** If the processed file is missing but the original raw CSVs are present, run `python -m fuel_forecaster.data --offline` using the environment's Python. If raw files are missing, obtain the exact snapshot from the group before reproducing final results.

## Project layout

```text
final.ipynb           Shared notebook (start here)
README.md             Project overview and setup
requirements.txt      Shared dependencies
configs/              Frozen LSTM configuration and data fingerprints
dataset/
  raw/                Frozen EIA workbooks, CSVs and provenance
  processed/          Shared modeling table and metadata
  legacy/             Original datasets (reference only)
fuel_forecaster/
  data.py             Data pipeline
  experiment.py       Shared split and initial experiment
  models/lstm.py      Core LSTM implementation
  tuning.py           Historical tuning experiments
  adaptive.py         Adaptive and hybrid experiments
  final_lstm.py       Final reproducible LSTM runner
  models/svr.py       SVR model, validation search and runner
results/              Curated, tracked final results and plots
docs/                 Methodology, contributor guide and experiment archive
scripts/              Notebook integration and maintenance helpers
tests/                Automated checks
outputs/              Local generated runs (ignored by Git)
```

`lstm_forecaster.py` and `integrate_lstm_notebook.py` are compatibility entry points retained for earlier commands/tests. Use the package and the single `requirements.txt` for new work. All LSTM methodology and earlier experiment instructions are consolidated in [docs/LSTM-FINAL.md](docs/LSTM-FINAL.md).

## Team responsibilities

| Model | Owner |
|---|---|
| XGBoost | Matthew D. |
| Random Forest | Armin |
| LSTM | Matthew S. |
| SVR | Issar |

The Random Forest, LSTM and SVR are implemented and compared in Section 5 of the [final notebook](final.ipynb); the three are statistically tied, and all beat the persistence baseline on typical weekly error. The XGBoost section is still a placeholder; its owner should complete it following [the shared protocol](docs/CONTRIBUTING.md).

## Reproduce the final LSTM

With the environment activated, use:

```bash
python -m fuel_forecaster.final_lstm historical
python -m fuel_forecaster.final_lstm holdout
```

These commands regenerate `outputs/final_lstm/`. The second command reproduces the previously evaluated 2026 period, not a new blind test. Final parameters are frozen; no tuning occurs. For convenience, the actual saved results are already in `results/lstm/`.

The primary group comparison uses fixed-fit models. Annual LSTM retraining is reported separately because it uses additional released observations. The 2019–2025 evaluation is exploratory, and the 2026 holdout was already evaluated. EIA historical revisions and approximate release lags are limitations. See [methodology](docs/LSTM-FINAL.md) for details.

## Working with Git

Commit source, notebooks (clear large outputs before committing), tests, frozen datasets/configuration, and curated research evidence. Do not commit virtual environments, caches, generated `outputs/` runs, or model checkpoints. Keep prior results in the experiment archive rather than deleting them. Review `git status` before committing and avoid overwriting other owners' notebook sections.
