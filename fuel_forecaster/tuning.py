"""Validation-only LSTM search and explicitly requested held-out evaluation.

Uses the existing 12 as-of predictors and shared 80% test boundary. No test
rows are passed into search, and no test metrics are generated during tuning.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import FEATURES, TARGET, ROOT, load_processed
from .experiment import EMBARGO
from .models.lstm import FuelLSTM, LSTMConfig, make_sequences, regression_metrics, _seed

ANCHOR = 'gasoline_demand_lag_2'
VERSION = 1


@dataclass(frozen=True)
class Trial:
    lookback: int = 26
    hidden_size: int = 32
    layers: int = 2
    dropout: float = .15
    lr: float = .001
    batch_size: int = 32
    mode: str = 'direct'
    loss: str = 'mse'
    weight_decay: float = 0.
    shuffle: bool = True

    def __post_init__(self):
        if self.mode not in ('direct', 'residual') or self.loss not in ('mse', 'huber', 'mae'):
            raise ValueError('Invalid mode or loss')
        if self.weight_decay < 0:
            raise ValueError('Negative weight decay')
        self.config(1, 1, 42, 'cpu', 1)

    def config(self, epochs, patience, seed, device, threads):
        return LSTMConfig(lookback=self.lookback, hidden_size=self.hidden_size,
                          num_layers=self.layers, dropout=self.dropout,
                          learning_rate=self.lr, batch_size=self.batch_size,
                          epochs=epochs, patience=patience, seed=seed,
                          device=device, threads=threads)


def candidates(count, seed=42):
    if count < 1:
        raise ValueError('Need at least one trial')
    # Paired direct/residual comparisons plus deliberately small networks.
    presets = [Trial(shuffle=False), Trial(mode='residual'),
               Trial(12, 16, 1, .1, .001, 32, 'residual', 'huber', .0001),
               Trial(4, 16, 1, .1, .001, 32, 'residual', 'mse', .0001),
               Trial(52, 16, 1, .1, .001, 32, 'residual', 'mse', .0001),
               Trial(12, 16, 1, .1, .001, 32, 'direct', 'huber', .0001),
               Trial(26, 16, 1, .2, .003, 64, 'residual', 'mse', .001),
               Trial(52, 32, 2, .2, .0005, 32, 'residual', 'huber', .0001),
               Trial(4, 8, 1, 0., .003, 32, 'residual', 'mse', .0001),
               Trial(12, 32, 1, .1, .001, 64, 'residual', 'mae', .0001),
               Trial(26, 32, 1, .15, .001, 32, 'direct', 'mse', .0001),
               Trial(52, 32, 1, .15, .001, 64, 'direct', 'mse', .0001)]
    rng = np.random.default_rng(seed)
    while len(presets) < count:
        t = Trial(int(rng.choice([4, 8, 12, 26, 52])), int(rng.choice([8, 16, 32, 64])),
                  int(rng.choice([1, 2])), float(rng.choice([0., .1, .2, .3])),
                  float(rng.choice([.0003, .001, .003])), int(rng.choice([32, 64])),
                  str(rng.choice(['direct', 'residual', 'residual'])),
                  str(rng.choice(['mse', 'huber', 'mae'])), float(rng.choice([0., .0001, .001])))
        if t not in presets:
            presets.append(t)
    return presets[:count]


def validation_folds(n, count=2, max_lookback=52):
    """Expanding training, disjoint validation blocks, one-week label embargo.

    Last fold matches the original validation dates exactly; earlier folds
    have the same length. n is the length of pre-test data only (embargoed
    row already removed). Each tuple: exclusive fit end, val start, val end.
    """
    if count < 1:
        raise ValueError('Need at least one fold')
    split = n + EMBARGO
    width = n - int(split * .8)
    if width < 2:
        raise ValueError('Validation block too short')
    folds = [(n - k*width - EMBARGO, n-k*width, n-(k-1)*width)
             for k in range(count, 0, -1)]
    if folds[0][0] < max_lookback + 2:
        raise ValueError('Not enough training rows for folds/lookback')
    return folds


def fingerprint(frame):
    # pandas 3 parses dates as datetime64[us]; hash in ns so fingerprints match those recorded under pandas 2.
    if isinstance(frame.index, pd.DatetimeIndex):
        frame = frame.set_axis(frame.index.as_unit('ns'))
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()).hexdigest()


def prepare(frame, trial, fit_end):
    """Train-only scaling. Residual labels are y minus the available anchor."""
    xraw = frame[FEATURES]
    raw_y = frame[TARGET].to_numpy(dtype=float)
    anchor = frame[ANCHOR].to_numpy(dtype=float) if trial.mode == 'residual' else np.zeros(len(frame))
    target = (raw_y - anchor).reshape(-1, 1)
    xs = StandardScaler().fit(xraw.iloc[:fit_end])
    ys = StandardScaler().fit(target[:fit_end])
    x, y, pos = make_sequences(xs.transform(xraw), ys.transform(target), trial.lookback, aligned=True)
    return x, y, pos, xs, ys, anchor


def train_model(frame, trial, fit_end, *, epochs, patience, seed, device, threads=1, val_start=None):
    """If validation is supplied, restore best epoch by unscaled RMSE."""
    config = trial.config(epochs, patience, seed, device, threads)
    _seed(config)
    x, y, pos, xs, ys, anchor = prepare(frame, trial, fit_end)
    tr = pos < fit_end
    if not tr.any():
        raise ValueError('No training windows')
    model = FuelLSTM(len(FEATURES), config).to(device)
    if trial.mode == 'residual':
        # Initial correction is the training mean residual, not arbitrary demand.
        nn.init.zeros_(model.head[-1].weight)
        nn.init.zeros_(model.head[-1].bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=trial.lr, weight_decay=trial.weight_decay)
    criterion = {'mse': nn.MSELoss, 'huber': nn.SmoothL1Loss, 'mae': nn.L1Loss}[trial.loss]()
    loader = DataLoader(TensorDataset(torch.from_numpy(x[tr]), torch.from_numpy(y[tr])),
                        batch_size=trial.batch_size, shuffle=trial.shuffle,
                        generator=torch.Generator().manual_seed(seed))
    va = pos >= val_start if val_start is not None else None
    best_score, best_epoch, stale, best_state = float('inf'), 0, 0, None
    history = []
    for epoch in range(1, epochs+1):
        model.train(); total = 0.
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += float(loss.detach()) * len(by)
        record = {'epoch': epoch, 'training_loss_scaled': total / int(tr.sum())}
        if va is not None:
            pred = predict_windows(model, x[va], ys, anchor[pos[va]], device)
            actual = frame[TARGET].to_numpy()[pos[va]]
            score = float(np.sqrt(np.mean((pred - actual)**2)))
            if not np.isfinite(score):
                raise RuntimeError('Nonfinite validation RMSE')
            record['validation_rmse'] = score
            if score < best_score - 1e-6:
                best_score, best_epoch, stale = score, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                stale += 1
            history.append(record)
            if stale >= patience:
                break
        else:
            history.append(record)
            best_epoch = epoch
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, xs, ys, best_epoch, history


@torch.no_grad()
def predict_windows(model, x, scaler, anchor, device):
    model.eval()
    scaled = []
    for i in range(0, len(x), 256):
        scaled.append(model(torch.from_numpy(x[i:i+256]).to(device)).cpu().numpy())
    return scaler.inverse_transform(np.concatenate(scaled).reshape(-1,1)).ravel() + anchor


def predict_frame(frame, trial, model, xs, ys, start, device):
    # No target values needed for inference; use dummy labels solely to form windows.
    x, _, pos = make_sequences(xs.transform(frame[FEATURES]), np.zeros(len(frame)), trial.lookback, aligned=True)
    mask = pos >= start
    anchor = frame[ANCHOR].to_numpy()[pos[mask]] if trial.mode == 'residual' else np.zeros(mask.sum())
    return predict_windows(model, x[mask], ys, anchor, device), pos[mask]


def search(pretest, trials, *, output, folds=2, epochs=60, patience=10, seeds=(42,), device='cpu', threads=1):
    """Receives only pre-test rows. Each candidate scores on identical dates."""
    if not seeds or len(set(seeds)) != len(seeds) or not trials:
        raise ValueError('Need trials and unique seeds')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    (output/'best_config.json').unlink(missing_ok=True)
    splits = validation_folds(len(pretest), folds, max(t.lookback for t in trials))
    rows, details, validation_predictions = [], [], {}
    actual = np.concatenate([pretest[TARGET].iloc[s:e].to_numpy() for _,s,e in splits])
    baseline = np.concatenate([pretest[ANCHOR].iloc[s:e].to_numpy() for _,s,e in splits])
    seasonal = np.concatenate([pretest['gasoline_demand_lag_52'].iloc[s:e].to_numpy() for _,s,e in splits])
    baseline_metrics = regression_metrics(actual, baseline)
    pd.DataFrame({'Persistence': baseline_metrics, 'Seasonal naive': regression_metrics(actual, seasonal)}).T.to_csv(output/'validation_baselines.csv', index_label='model')
    for i, trial in enumerate(trials, 1):
        preds, best_epochs = [], []
        for fold, (fit_end, start, end) in enumerate(splits, 1):
            subset = pretest.iloc[:end]
            members = []
            for seed in seeds:
                model,xs,ys,epoch,_ = train_model(subset, trial, fit_end, epochs=epochs, patience=patience,
                                                  seed=seed, device=device, threads=threads, val_start=start)
                p, pos = predict_frame(subset, trial, model, xs, ys, start, device)
                if not np.array_equal(pos, np.arange(start,end)):
                    raise RuntimeError('Incorrect validation dates')
                members.append(p); best_epochs.append(epoch)
                details.append({'trial':i, 'fold':fold, 'seed':seed, 'best_epoch':epoch,
                                **regression_metrics(subset[TARGET].iloc[start:end], p)})
            preds.append(np.mean(members, axis=0))
        validation_predictions[i] = np.concatenate(preds)
        metrics = regression_metrics(actual, validation_predictions[i])
        row = {'trial':i, **asdict(trial), 'refit_epochs':max(1, round(statistics.median(best_epochs))), **metrics}
        rows.append(row)
        print(f'Trial {i}/{len(trials)} {trial.mode:8} lookback={trial.lookback:2} hidden={trial.hidden_size:2} | validation RMSE={metrics["RMSE"]:.2f} MAE={metrics["MAE"]:.2f}', flush=True)
        pd.DataFrame(rows).sort_values(['RMSE','MAE','trial']).to_csv(output/'trials.csv', index=False)
        pd.DataFrame(details).to_csv(output/'fold_metrics.csv', index=False)
    best = min(rows, key=lambda r:(r['RMSE'],r['MAE'],r['trial']))
    validation_index = pretest.index[np.concatenate([np.arange(s,e) for _,s,e in splits])]
    pd.DataFrame({'actual':actual, 'lstm':validation_predictions[best['trial']],
                  'persistence':baseline, 'seasonal_naive':seasonal}, index=validation_index).to_csv(output/'best_validation_predictions.csv')
    record = {'version':VERSION,'dataset_pretest_hash':fingerprint(pretest),'pretest_rows':len(pretest),
              'features':FEATURES, 'trial':asdict(trials[best['trial']-1]),'refit_epochs':best['refit_epochs'],
              'seeds':list(seeds), 'validation_metrics':{k:best[k] for k in baseline_metrics},
              'validation_persistence':baseline_metrics,'selection_metric':'RMSE',
              'validation_folds':[{'fit_last':str(pretest.index[f-1]),'validation_first':str(pretest.index[s]),
                                   'validation_last':str(pretest.index[e-1])} for f,s,e in splits],
              'epochs_cap':epochs,'patience':patience,'torch_version':str(torch.__version__),
              'device':device,'threads':threads,'selected_trial':best['trial']}
    (output/'best_config.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(f'Best validation RMSE: {best["RMSE"]:.2f}; persistence: {baseline_metrics["RMSE"]:.2f}', flush=True)
    return record


def evaluate(frame, record, *, output, device='cpu', threads=1):
    """Explicit refit and evaluation; original test was already inspected."""
    split = int(len(frame)*.8); fit_end = split-EMBARGO
    if (record['version'] != VERSION or record['features'] != FEATURES or
        record['pretest_rows'] != fit_end or record['dataset_pretest_hash'] != fingerprint(frame.iloc[:fit_end])):
        raise ValueError('Tuning configuration does not match pre-test dataset')
    trial = Trial(**record['trial']); out = Path(output); out.mkdir(parents=True, exist_ok=True)
    members, histories = [], []
    for seed in record['seeds']:
        # Physical slice ensures no held-out targets or features enter training.
        model,xs,ys,_,history = train_model(frame.iloc[:fit_end],trial,fit_end,epochs=record['refit_epochs'],
                                           patience=1,seed=seed,device=device,threads=threads)
        p, pos = predict_frame(frame,trial,model,xs,ys,split,device)
        if not np.array_equal(pos,np.arange(split,len(frame))):
            raise RuntimeError('Incorrect test dates')
        members.append(p); histories.extend({'seed':seed,**r} for r in history)
        torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                    'trial':asdict(trial),'features':FEATURES,'seed':seed,
                    'x_mean':xs.mean_.tolist(),'x_scale':xs.scale_.tolist(),
                    'y_mean':ys.mean_.tolist(),'y_scale':ys.scale_.tolist()},out/f'lstm_seed_{seed}.pt')
    test = frame.iloc[split:]
    predictions = pd.DataFrame({'actual':test[TARGET],'lstm':np.mean(members,axis=0),
                                'persistence':test[ANCHOR],'seasonal_naive':test['gasoline_demand_lag_52']})
    metrics = pd.DataFrame({name:regression_metrics(predictions.actual,predictions[col]) for name,col in
                            [('Tuned LSTM','lstm'),('Persistence','persistence'),('Seasonal naive','seasonal_naive')]}).T
    predictions.to_csv(out/'predictions.csv'); metrics.to_csv(out/'metrics.csv',index_label='model')
    pd.DataFrame(histories).to_csv(out/'training_history.csv',index=False)
    meta = {**record,'evaluation_device':device,'evaluation_threads':threads,'test_first':str(test.index[0]),
            'test_last':str(test.index[-1]),'test_rows':len(test), 'test_dataset_hash':fingerprint(frame),
            'limitation':'Previously inspected test period; exploratory comparison, not a new untouched holdout.'}
    (out/'run_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,4)); predictions[['actual','lstm','persistence']].plot(ax=ax,color=['black','dimgray','silver'],style=['-','--',':'])
    ax.set(ylabel='Thousand barrels/day',title='Rolling one-week forecasts (previously inspected test period)')
    fig.tight_layout(); fig.savefig(out/'predictions.png',dpi=180); plt.close(fig)
    error=predictions[['lstm','persistence','seasonal_naive']].sub(predictions.actual,axis=0)
    yearly=[]
    for year,group in predictions.groupby(predictions.index.year):
        for name in error.columns:
            yearly.append({'year':year,'model':name,'weeks':len(group),**regression_metrics(group.actual,group[name])})
    pd.DataFrame(yearly).to_csv(out/'yearly_metrics.csv',index=False)
    print(metrics.to_string(),flush=True)
    return predictions, metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('search','evaluate'):
        a=sub.add_parser(name); a.add_argument('--csv',type=Path); a.add_argument('--device',choices=['cpu','cuda'],default='cpu'); a.add_argument('--threads',type=int,default=1)
        a.add_argument('--output-dir',type=Path,default=ROOT/'outputs'/('tuning' if name=='search' else 'lstm_tuned'))
        if name=='search':
            a.add_argument('--trials',type=int,default=12); a.add_argument('--folds',type=int,default=2)
            a.add_argument('--epochs',type=int,default=60); a.add_argument('--patience',type=int,default=10)
            a.add_argument('--seeds',type=int,nargs='+',default=[42]); a.add_argument('--search-seed',type=int,default=42)
        else:
            a.add_argument('--config',type=Path,default=ROOT/'outputs'/'tuning'/'best_config.json')
    a=p.parse_args(); frame=load_processed(a.csv)
    if a.command=='search':
        pretest=frame.iloc[:int(len(frame)*.8)-EMBARGO].copy()
        search(pretest,candidates(a.trials,a.search_seed),output=a.output_dir,folds=a.folds,epochs=a.epochs,patience=a.patience,seeds=tuple(a.seeds),device=a.device,threads=a.threads)
    else:
        evaluate(frame,json.loads(a.config.read_text(encoding='utf-8')),output=a.output_dir,device=a.device,threads=a.threads)
    print(f'Outputs: {a.output_dir}')

if __name__=='__main__':
    main()
