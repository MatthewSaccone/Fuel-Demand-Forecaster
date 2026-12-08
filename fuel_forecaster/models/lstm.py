"""One-step-ahead LSTM regression for the group's chronological model comparison.

Legacy mode uses rows [t-lookback, t) with historical target values.
Aligned weekly mode uses already-lagged features through row t, excludes
the raw target from inputs, and embargoes unavailable labels at split
boundaries. Test targets never fit the model or scalers.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class LSTMConfig:
    lookback: int = 12
    hidden_size: int = 32
    num_layers: int = 2
    dropout: float = 0.15
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 100
    patience: int = 12
    validation_fraction: float = 0.2
    seed: int = 42
    device: str = "cpu"
    threads: int = 1

    def __post_init__(self):
        for name in ("lookback", "hidden_size", "num_layers", "batch_size", "epochs", "patience", "threads"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if not 0 <= self.dropout < 1 or not 0 < self.validation_fraction < 1:
            raise ValueError("Invalid dropout or validation fraction")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")


class FuelLSTM(nn.Module):
    """Stacked recurrent layers followed by a linear regression head."""

    def __init__(self, input_size: int, config: LSTMConfig):
        super().__init__()
        self.lstm = nn.LSTM(input_size, config.hidden_size, config.num_layers,
                            batch_first=True,
                            dropout=config.dropout if config.num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(config.dropout), nn.Linear(config.hidden_size, 1))

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.head(sequence[:, -1, :]).squeeze(-1)


@dataclass
class ForecastResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    history: pd.DataFrame
    metadata: dict
    model: FuelLSTM
    x_scaler: StandardScaler
    y_scaler: StandardScaler


def load_demo_data(dataset_dir: str | Path) -> pd.DataFrame:
    """Monthly Ontario regular gasoline price, with historical crude prices.

    This is PRICE forecasting, not demand forecasting. The repository does
    not supply a dated aggregate fuel-volume series.
    """
    root = Path(dataset_dir)
    pattern = "CS4451A Initial Datasets  - Sheet{}.csv"
    ont = pd.read_csv(root / pattern.format(4), skiprows=2)
    ont = ont.loc[ont['Fuel Type'].eq('Regular Unleaded Gasoline'),
                  ['Date', 'Ontario Average/Moyenne provinciale']].copy()
    ont.columns = ['Date', 'gasoline_price']
    ont['Date'] = pd.to_datetime(ont['Date'], errors='raise')
    ont['gasoline_price'] = pd.to_numeric(ont['gasoline_price'], errors='raise')
    if (ont['gasoline_price'] <= 0).any() or ont['Date'].duplicated().any():
        raise ValueError('Unexpected invalid Ontario gasoline records')
    monthly = ont.set_index('Date').sort_index().resample('MS').mean()
    crude = pd.read_csv(root / pattern.format(1), skiprows=6)
    crude['Date'] = pd.to_datetime(crude['Date'], format='%m/%d/%Y', errors='raise')
    crude['Crude_Oil_Price'] = pd.to_numeric(crude['Crude_Oil_Price'], errors='raise')
    crude = crude.set_index('Date').sort_index().rename(columns={'Crude_Oil_Price': 'crude_oil_price'})
    monthly = monthly.join(crude, how='left')
    if monthly.isna().any().any():
        raise ValueError('Missing monthly observations: inspect source data before fitting')
    return monthly


def make_sequences(x: np.ndarray, y: np.ndarray, lookback: int, *, aligned: bool = False):
    """Windows exclude row t by default; aligned mode includes its pre-lagged features."""
    if x.ndim != 2 or len(x) != len(y) or lookback < 1 or len(x) <= lookback:
        raise ValueError('Need aligned 2-D features and enough rows for lookback')
    offset = int(aligned)
    positions = np.arange(lookback - offset, len(x))
    windows = np.stack([x[t-lookback+offset:t+offset] for t in positions]).astype(np.float32)
    return windows, np.asarray(y).reshape(-1)[positions].astype(np.float32), positions


def regression_metrics(actual, predicted):
    return {'MAE': float(mean_absolute_error(actual, predicted)),
            'RMSE': float(np.sqrt(mean_squared_error(actual, predicted))),
            'R2': float(r2_score(actual, predicted)),
            'MAPE': float(np.mean(np.abs((np.asarray(actual) - np.asarray(predicted)) / np.where(np.asarray(actual) == 0, np.nan, np.asarray(actual)))) * 100) if np.all(np.asarray(actual) != 0) else float('nan')}


def _seed(config):
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    if config.device.startswith('cuda'):
        if not torch.cuda.is_available():
            raise ValueError('CUDA requested but unavailable')
        torch.cuda.manual_seed_all(config.seed)


def _scaled_windows(frame, inputs, target, fit_end, lookback, aligned=False):
    xs = StandardScaler().fit(frame[inputs].iloc[:fit_end])
    ys = StandardScaler().fit(frame[[target]].iloc[:fit_end])
    x, y, positions = make_sequences(xs.transform(frame[inputs]),
                                      ys.transform(frame[[target]]), lookback, aligned=aligned)
    return x, y, positions, xs, ys


def _loader(x, y, config):
    return DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                      batch_size=config.batch_size, shuffle=False)


def _train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)


@torch.no_grad()
def _predict(model, x, device):
    model.eval()
    return model(torch.from_numpy(x).to(device)).cpu().numpy()


def fit_lstm(frame: pd.DataFrame, target: str, features: list[str], *,
             train_end: int | None = None, config: LSTMConfig | None = None,
             aligned: bool = False, embargo: int = 0) -> ForecastResult:
    """Fit on ordered rows and predict every held-out row, aligned by index.

    `train_end` is the exclusive training boundary (default 80% of rows).
    The final 20% of training rows selects the epoch count; then a fresh
    model is refitted on the full training partition for that many epochs.
    In aligned mode features at the target row must already be available at
    the prior Friday; the raw target is excluded and the label embargo
    removes unreleased labels. In either mode do not pass future features
    or globally fitted transformations.
    """
    config = config or LSTMConfig()
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError('Frame must have a unique, chronologically sorted index')
    if not frame.columns.is_unique:
        raise ValueError('Frame columns must be unique')
    if embargo < 0 or (aligned and embargo < 1):
        raise ValueError('Aligned weekly mode requires a positive label embargo')
    if aligned and (target in features or not features):
        raise ValueError('Aligned features must be nonempty and exclude the raw target')
    inputs = list(dict.fromkeys(features if aligned else [target, *features]))
    columns = list(dict.fromkeys([target, *inputs]))
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    frame = frame[columns].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError('Inputs contain missing or infinite values; clean them causally first')
    n = len(frame)
    train_end = int(n * 0.8) if train_end is None else train_end
    fit_end = train_end - embargo
    val_end = fit_end
    val_start = int(train_end * (1 - config.validation_fraction))
    selection_end = val_start - embargo
    if not config.lookback < selection_end <= val_start < val_end <= n - 2 or train_end > n - 2:
        raise ValueError('Not enough rows for lookback, training, validation and at least 2 test rows')
    _seed(config)
    x, y, pos, _, _ = _scaled_windows(frame, inputs, target, selection_end, config.lookback, aligned)
    tr = pos < selection_end
    va = (pos >= val_start) & (pos < val_end)
    model = FuelLSTM(len(inputs), config).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loader = _loader(x[tr], y[tr], config)
    history = []
    best_loss, best_epoch, stale = float('inf'), 0, 0
    for epoch in range(1, config.epochs + 1):
        loss = _train_epoch(model, loader, optimizer, config.device)
        val_loss = float(np.mean((_predict(model, x[va], config.device) - y[va]) ** 2))
        if not np.isfinite(loss) or not np.isfinite(val_loss):
            raise RuntimeError('Nonfinite loss; inspect data or lower learning rate')
        history.append({'epoch': epoch, 'train_mse_scaled': loss, 'validation_mse_scaled': val_loss})
        if val_loss < best_loss - 1e-7:
            best_loss, best_epoch, stale = val_loss, epoch, 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    # Refit using the full pre-test partition; test rows never fit the scalers.
    _seed(config)
    x, y, pos, xs, ys = _scaled_windows(frame, inputs, target, fit_end, config.lookback, aligned)
    tr, te = pos < fit_end, pos >= train_end
    model = FuelLSTM(len(inputs), config).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loader = _loader(x[tr], y[tr], config)
    for _ in range(best_epoch):
        loss = _train_epoch(model, loader, optimizer, config.device)
        if not np.isfinite(loss):
            raise RuntimeError('Nonfinite loss during refit')
    prediction = ys.inverse_transform(_predict(model, x[te], config.device).reshape(-1, 1)).ravel()
    values = frame[target].to_numpy(dtype=float)
    test_positions = pos[te]
    predictions = pd.DataFrame({'actual': values[test_positions], 'lstm': prediction,
                                'persistence': values[test_positions - (2 if aligned else 1)]},
                               index=frame.index[test_positions])
    predictions.index.name = frame.index.name or 'index'
    if not np.isfinite(predictions.to_numpy()).all():
        raise RuntimeError('Nonfinite prediction')
    models = [('LSTM', 'lstm'), ('Persistence', 'persistence')]
    if aligned:
        if test_positions.min() < 52:
            raise ValueError('Need at least 52 weeks before the test for seasonal baseline')
        predictions['seasonal_naive'] = values[test_positions - 52]
        models.append(('Seasonal naive', 'seasonal_naive'))
    metrics = pd.DataFrame({name: regression_metrics(predictions['actual'], predictions[col])
                            for name, col in models}).T
    metadata = {'target': target, 'inputs': inputs, 'config': asdict(config),
                'protocol': ('rolling next-week forecast; aligned features known at prior Friday' if aligned else
                             'rolling one-step ahead; observed prior test rows allowed'),
                'aligned_features': aligned, 'label_embargo_weeks': embargo,
                'rows': n, 'train_rows': fit_end, 'selection_train_rows': selection_end,
                'selection_train_windows': selection_end - config.lookback + int(aligned),
                'validation_rows': val_end - val_start, 'test_rows': n - train_end,
                'train_end_index': str(frame.index[fit_end-1]),
                'test_start_index': str(frame.index[train_end]),
                'test_end_index': str(frame.index[-1]), 'best_epoch': best_epoch,
                'parameter_count': sum(p.numel() for p in model.parameters()),
                'torch_version': str(torch.__version__)}
    return ForecastResult(predictions, metrics, pd.DataFrame(history), metadata, model, xs, ys)



def predict_next(result: ForecastResult, observed: pd.DataFrame) -> float:
    """Forecast one observation after the latest available historical row."""
    if result.metadata.get('aligned_features'):
        raise ValueError('Aligned mode requires a new row of as-of features; use predict_aligned instead')
    inputs = result.metadata['inputs']
    lookback = result.metadata['config']['lookback']
    if len(observed) < lookback or not observed.index.is_unique or not observed.index.is_monotonic_increasing:
        raise ValueError('Need enough chronologically ordered, unique observations')
    recent = observed[inputs].iloc[-lookback:]
    if not np.isfinite(recent.to_numpy(dtype=float)).all():
        raise ValueError('Recent observations must be finite')
    x = result.x_scaler.transform(recent).astype(np.float32)[None, :, :]
    device = next(result.model.parameters()).device
    scaled = _predict(result.model, x, device)
    return float(result.y_scaler.inverse_transform(scaled.reshape(-1, 1))[0, 0])


def predict_aligned(result: ForecastResult, feature_rows: pd.DataFrame) -> float:
    """Predict the target of the last supplied row; all features must be as-of safe."""
    if not result.metadata.get('aligned_features'):
        raise ValueError('Model was not trained in aligned mode')
    lookback = result.metadata['config']['lookback']
    if len(feature_rows) < lookback or not feature_rows.index.is_unique or not feature_rows.index.is_monotonic_increasing:
        raise ValueError('Need enough chronologically ordered, unique feature rows')
    recent = feature_rows[result.metadata['inputs']].iloc[-lookback:]
    if not np.isfinite(recent.to_numpy(dtype=float)).all():
        raise ValueError('Recent features must be finite')
    x = result.x_scaler.transform(recent).astype(np.float32)[None, :, :]
    device = next(result.model.parameters()).device
    return float(result.y_scaler.inverse_transform(_predict(result.model, x, device).reshape(-1, 1))[0, 0])


def save_results(result: ForecastResult, output_dir: str | Path):
    """Write numerical evidence, plots and model weights for reproducibility."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(out / 'predictions.csv')
    result.metrics.to_csv(out / 'metrics.csv', index_label='model')
    result.history.to_csv(out / 'training_history.csv', index=False)
    (out / 'run_metadata.json').write_text(json.dumps(result.metadata, indent=2), encoding='utf-8')
    torch.save({'state_dict': result.model.cpu().state_dict(), 'metadata': result.metadata,
                'x_mean': result.x_scaler.mean_.tolist(), 'x_scale': result.x_scaler.scale_.tolist(),
                'y_mean': result.y_scaler.mean_.tolist(), 'y_scale': result.y_scaler.scale_.tolist()},
               out / 'lstm_checkpoint.pt')
    fig, ax = plt.subplots(figsize=(10, 4))
    result.predictions.plot(ax=ax, color=['black', 'dimgray', 'silver', 'gray'], style=['-', '--', ':', '-.'])
    ax.set(ylabel=result.metadata['target'], xlabel='Time', title='Held-out one-step forecasts')
    fig.tight_layout(); fig.savefig(out / 'predictions.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    result.history.set_index('epoch').plot(ax=ax, color=['black', 'gray'])
    ax.axvline(result.metadata['best_epoch'], color='black', linestyle=':', label='Selected epoch')
    ax.set(ylabel='Scaled MSE', title='Training and validation loss'); ax.legend()
    fig.tight_layout(); fig.savefig(out / 'training_history.png', dpi=180); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, default=Path(__file__).resolve().parents[2] / 'dataset' / 'legacy')
    parser.add_argument('--csv', type=Path, help='Optional actual demand or shared modelling CSV')
    parser.add_argument('--date-column', default='Date')
    parser.add_argument('--target', help='Target column (required with --csv)')
    parser.add_argument('--features', nargs='*', default=None, help='Historical numeric predictor columns')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/lstm'))
    parser.add_argument('--lookback', type=int, default=12)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--train-end', type=int, help='Exclusive training boundary by row position')
    args = parser.parse_args()
    if args.csv:
        if not args.target:
            parser.error('--target is required with --csv')
        frame = pd.read_csv(args.csv)
        frame[args.date_column] = pd.to_datetime(frame[args.date_column], errors='raise')
        frame = frame.set_index(args.date_column).sort_index()
        target, features = args.target, args.features or []
    else:
        if args.target or args.features is not None:
            parser.error('--target and --features are only used with --csv')
        frame = load_demo_data(args.dataset_dir)
        target, features = 'gasoline_price', ['crude_oil_price']
        print('DEMO: Ontario gasoline PRICE, not fuel demand.')
    config = LSTMConfig(lookback=args.lookback, epochs=args.epochs, device=args.device)
    result = fit_lstm(frame, target, features, train_end=args.train_end, config=config)
    print(f'Next observation forecast ({target}, after {frame.index[-1]}): {predict_next(result, frame):.4f}')
    save_results(result, args.output_dir)
    print(result.metrics.to_string(float_format=lambda x: f'{x:.4f}'))
    print(json.dumps(result.metadata, indent=2))
    print(f'Outputs: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
