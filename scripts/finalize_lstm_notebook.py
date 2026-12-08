"""Replace only the known original LSTM section; preserve teammates' cells."""
import argparse
import hashlib
from pathlib import Path
import shutil
import nbformat

ROOT = Path(__file__).resolve().parents[1]
OLD_HASHES = ('c1e72ee16c4a1297fd1c2335d33e17795bde041f55301da728666fee3409a826',
              '3f2629ae87ed712bba72653fed09cdd39e1cc4d3a41acf7a926df9e2d1af3ada')
MARKDOWN = '''## 4.3 LSTM
**Owner:** Matthew S.

The selected direct LSTM uses 26 weekly rows of 12 release-lagged predictors, one recurrent layer with 32 hidden units, 15% output dropout, and a linear regression head. AdamW (learning rate 0.001, weight decay 0.0001), MSE loss and 26 fixed epochs reproduce the validation-selected configuration (seed 42). Scaling is fitted only on available training observations.

Two protocols are reported: **fixed tuned LSTM** (one fit, included in the shared model comparison) and **adaptive LSTM** (refit every 52 weeks, reported separately until all other algorithms use the same refit schedule). Both predict the same 354 historical target weeks and use the same 26-week input history and one-week label embargo. This is rolling one-week forecasting, not a multi-week forecast issued in 2019.

The historical 2019–2025 period is exploratory because it was examined during development. The 48-week 2026 holdout was evaluated before this consolidation; it is reproduced only by an explicit separate command, not by running this notebook. All EIA data are revised vintages; publication delays are approximated. See `docs/LSTM-FINAL.md` for the protocol and recorded experiments.'''
CODE = '''from fuel_forecaster.final_lstm import run_historical, FIXED, ADAPTIVE

lstm_predictions, lstm_metrics = run_historical(df)
assert lstm_predictions.index.equals(y_test.index)
evaluate(FIXED, y_test, lstm_predictions["fixed_lstm"])

print("Fixed-fit results (main comparison):")
display(lstm_metrics.loc[[FIXED, "Persistence", "Seasonal naive"]])
print("Adaptive results (separate protocol; annual retraining):")
display(lstm_metrics.loc[[ADAPTIVE, "Persistence", "Seasonal naive"]])
lstm_predictions[["actual", "adaptive_lstm", "fixed_lstm", "persistence"]].plot(
    figsize=(12, 4), ylabel="Thousand barrels/day",
    title="Exploratory historical weekly gasoline demand forecasts");'''


def update_notebook(path):
    path = Path(path)
    nb = nbformat.read(path, as_version=4)
    matches = [i for i,c in enumerate(nb.cells) if c.cell_type == 'markdown' and c.source.splitlines()[0:1] == ['## 4.3 LSTM']]
    if len(matches) != 1 or matches[0]+1 >= len(nb.cells):
        raise ValueError('Could not uniquely locate the LSTM section; no changes made.')
    i = matches[0]; cells = nb.cells[i:i+2]
    if cells[1].cell_type != 'code':
        raise ValueError('LSTM section layout changed; no changes made.')
    if [c.source for c in cells] == [MARKDOWN,CODE]:
        return False
    if tuple(hashlib.sha256(c.source.encode()).hexdigest() for c in cells) != OLD_HASHES:
        raise ValueError('The LSTM cells differ from the known original; no changes made. Review manually to avoid losing work.')
    backup = path.with_name(path.name + '.final-lstm.ipynb.lstm-backup')
    if not backup.exists(): shutil.copy2(path, backup)
    cells[0].source = MARKDOWN; cells[1].source = CODE
    cells[1].outputs = []; cells[1].execution_count = None
    nbformat.validate(nb)
    tmp = path.with_suffix('.ipynb.tmp')
    nbformat.write(nb, tmp); tmp.replace(path)
    return True


def update_readme(path):
    if not path.exists(): return False
    before = path.read_text(encoding='utf-8')
    if 'docs/LSTM-FINAL.md' in before: return False
    after = before.replace('.\\.venv\\Scripts\\python.exe -m fuel_forecaster.experiment\n', '.\\.venv\\Scripts\\python.exe -m fuel_forecaster.final_lstm historical\n')
    after = after.replace('No actual weekly demand metrics are bundled because the EIA downloads could not be executed in the build environment.', 'Real EIA experiment metrics and selected configurations are recorded in `docs/experiments/`.')
    after += '\n## Final LSTM\n\nSee [LSTM final implementation and reproduction guide](docs/LSTM-FINAL.md). The shared notebook compares fixed-fit models; the annually retrained LSTM is reported separately. Earlier tuning and adaptive experiments remain available for reproducibility. Do not tune against the already evaluated 2026 holdout.\n'
    path.write_text(after, encoding='utf-8')
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--notebook', type=Path, default=ROOT/'final.ipynb')
    a = p.parse_args()
    changed = update_notebook(a.notebook)
    if a.notebook.resolve() == (ROOT/'final.ipynb').resolve(): update_readme(ROOT/'README.md')
    print('Updated LSTM cells (backup retained).' if changed else 'LSTM cells already finalized.')

if __name__ == '__main__': main()
