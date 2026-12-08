"""Update the LSTM section and guard an empty shared comparison table."""
import argparse
import json
from pathlib import Path

MARKDOWN = '''## 4.3 LSTM
**Owner:** Matthew S.

A stacked PyTorch LSTM predicts the next observation from the preceding 12 observations of the target and historical predictors. A chronological 80/20 split is used by default; the last 20% of the training partition selects the training epoch count. Standardization is fitted on training data only. Predictions are evaluated in the original target units using MAE, RMSE and R². Evaluation is rolling one-step-ahead, not a fixed-origin multi-month forecast.

If the shared modelling table is not ready, this section runs a standalone Ontario gasoline **price** demonstration (not actual fuel demand), without adding its scores to the shared model comparison. When the shared table is ready, the model uses its target, features and chronological split. Confirm that all compared models use the same forecast dates, information available at the forecast origin, and forecast horizon.'''

CODE = '''# LSTM implementation lives in lstm_forecaster.py for reuse and unit testing.
from lstm_forecaster import LSTMConfig, fit_lstm, load_demo_data

lstm_demo = globals().get("df") is None or globals().get("TARGET") is None
if lstm_demo:
    print("DEMONSTRATION ONLY: Ontario gasoline price, not fuel demand.")
    lstm_frame = load_demo_data("dataset")
    lstm_target = "gasoline_price"
    lstm_features = ["crude_oil_price"]
    lstm_split = int(len(lstm_frame) * 0.8)
else:
    lstm_frame = df.copy()
    lstm_target = TARGET
    lstm_features = list(FEATURES)
    if "Date" in lstm_frame.columns:
        lstm_frame["Date"] = pd.to_datetime(lstm_frame["Date"], errors="raise")
        lstm_frame = lstm_frame.set_index("Date")
    if not lstm_frame.index.is_monotonic_increasing or not lstm_frame.index.is_unique:
        raise ValueError("Sort and deduplicate the shared table before splitting.")
    lstm_split = int(globals().get("split", int(len(lstm_frame) * 0.8)))
    if "y_train" in globals() and "y_test" in globals():
        if len(y_train) != lstm_split or len(y_test) != len(lstm_frame) - lstm_split:
            raise ValueError("LSTM split does not match the shared train/test split.")
        if not (np.array_equal(np.asarray(y_train).reshape(-1), lstm_frame[lstm_target].iloc[:lstm_split].to_numpy())
                and np.array_equal(np.asarray(y_test).reshape(-1), lstm_frame[lstm_target].iloc[lstm_split:].to_numpy())):
            raise ValueError("Shared targets must match the chronological modelling table.")

lstm_config = LSTMConfig(seed=RANDOM_STATE)
lstm_result = fit_lstm(lstm_frame, lstm_target, lstm_features,
                       train_end=lstm_split, config=lstm_config)
lstm_preds = lstm_result.predictions["lstm"].to_numpy()
lstm_actual = lstm_result.predictions["actual"].to_numpy()
if not lstm_demo:
    evaluate("LSTM", lstm_actual, lstm_preds)
else:
    # Prevent a stale shared result when rerunning this cell in demo mode.
    results.pop("LSTM", None)

print(lstm_result.metrics.round(4).to_string())
print("Selected epoch:", lstm_result.metadata["best_epoch"])
ax = lstm_result.predictions.plot(figsize=(11, 4),
                                  color=["black", "dimgray", "silver"],
                                  style=["-", "--", ":"])
ax.set(title="LSTM: held-out one-step forecasts", ylabel=lstm_target)
plt.tight_layout()
plt.show()
ax = lstm_result.history.set_index("epoch").plot(figsize=(8, 4), color=["black", "gray"])
ax.axvline(lstm_result.metadata["best_epoch"], linestyle=":", color="black")
ax.set(title="LSTM training and validation loss", ylabel="Scaled MSE")
plt.tight_layout()
plt.show()'''

PLACEHOLDER = '# Reshape inputs into sequences: (samples, timesteps, features)'


def integrate(path: Path):
    raw = path.read_bytes()
    notebook = json.loads(raw)
    cells = notebook['cells']
    matches = [i for i, cell in enumerate(cells) if cell['cell_type'] == 'markdown'
               and ''.join(cell['source']).startswith('## 4.3 LSTM')]
    if len(matches) != 1:
        raise ValueError('Expected exactly one section headed ## 4.3 LSTM; no changes made.')
    i = matches[0]
    if i + 1 >= len(cells) or cells[i+1]['cell_type'] != 'code':
        raise ValueError('Expected code immediately after the LSTM heading; no changes made.')
    old = ''.join(cells[i+1]['source'])
    if old == CODE and ''.join(cells[i]['source']) == MARKDOWN:
        print('LSTM section is already integrated.'); return
    if not old.startswith(PLACEHOLDER):
        raise ValueError('The LSTM section contains other work; no changes made. Merge manually.')
    cells[i]['source'] = MARKDOWN.splitlines(keepends=True)
    cells[i+1]['source'] = CODE.splitlines(keepends=True)
    cells[i+1]['outputs'] = []
    cells[i+1]['execution_count'] = None
    # The original comparison crashes with KeyError if no shared models ran.
    # Guard only the exact original placeholder, never overwrite other edits.
    for cell in cells:
        if cell['cell_type'] == 'code' and ''.join(cell['source']).strip() == 'pd.DataFrame(results).T.sort_values("RMSE")':
            cell['source'] = ['if results:\n', '    display(pd.DataFrame(results).T.sort_values("RMSE"))\n', 'else:\n', '    print("No shared model results yet. Finish the shared dataset and model sections first.")']
            cell['outputs'] = []
            cell['execution_count'] = None
    # Preserve original newline convention to minimize Git diffs on Windows.
    updated = json.dumps(notebook, indent=1, ensure_ascii=False) + '\n'
    if b'\r\n' in raw:
        updated = updated.replace('\n', '\r\n')
    backup = path.with_suffix('.ipynb.lstm-backup')
    if not backup.exists():
        backup.write_bytes(raw)
    path.write_bytes(updated.encode('utf-8'))
    print(f'Integrated LSTM and guarded empty comparison in {path}. Backup: {backup}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebook', nargs='?', type=Path, default=Path('final.ipynb'))
    integrate(parser.parse_args().notebook)
