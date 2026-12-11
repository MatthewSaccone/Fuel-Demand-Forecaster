"""Download EIA weekly series and build a reproducible U.S. demand dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
import requests
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'dataset'
TARGET = 'gasoline_demand'
START = '1991-02-08'
END = '2025-12-26'
# Conservatively use observations ending at least two Fridays before the target.
# EIA weekly supply data are normally released the following Wednesday.
SERIES = {
    TARGET: ('WGFUPUS2', 'thousand barrels/day', 'Friday'),
    'gasoline_price': ('EMM_EPMR_PTE_NUS_DPG', 'USD/gallon', 'Monday'),
    'crude_oil_price': ('RWTC', 'USD/barrel', 'Friday'),
    'gasoline_inventory': ('WGTSTUS1', 'thousand barrels', 'Friday'),
}
FEATURES = [
    'gasoline_demand_lag_2', 'gasoline_demand_lag_4', 'gasoline_demand_lag_13',
    'gasoline_demand_lag_52', 'gasoline_demand_mean_4', 'gasoline_demand_mean_13',
    'gasoline_price_lag_2', 'crude_oil_price_lag_2', 'gasoline_inventory_lag_2',
    'week_sin', 'week_cos', 'federal_holiday_count',
]


def source_url(series_id: str) -> str:
    return f'https://www.eia.gov/dnav/pet/hist_xls/{series_id}w.xls'


def parse_workbook(content: bytes, name: str) -> pd.Series:
    """EIA history workbook: Data 1 tab, two metadata rows, Date/value header."""
    with pd.ExcelFile(BytesIO(content)) as book:
        sheet = next((s for s in book.sheet_names if s.strip().lower() == 'data 1'), None)
        if sheet is None:
            raise ValueError(f'{name}: expected EIA Data 1 worksheet')
        df = pd.read_excel(book, sheet_name=sheet, skiprows=2)
    if len(df.columns) < 2 or str(df.columns[0]).strip().lower() != 'date':
        raise ValueError(f'{name}: unexpected date/value header: {list(df.columns)}')
    date = pd.to_datetime(df.iloc[:, 0], errors='coerce')
    value = pd.to_numeric(df.iloc[:, 1].astype(str).str.replace(',', '', regex=False), errors='coerce')
    if (date.isna() & value.notna()).any():
        raise ValueError(f'{name}: numeric observation with invalid date')
    result = pd.Series(value[date.notna()].to_numpy(), index=pd.DatetimeIndex(date[date.notna()]), name=name).sort_index()
    result.index.name = 'date'
    return validate_series(result, name)


def validate_series(series: pd.Series, name: str) -> pd.Series:
    if series.empty or not series.index.is_unique or not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError(f'{name}: missing, invalid or duplicate dates')
    series = pd.to_numeric(series, errors='raise').sort_index().astype(float)
    expected = 0 if SERIES[name][2] == 'Monday' else 4
    if not (series.index.day_of_week == expected).all():
        raise ValueError(f'{name}: unexpected observation weekday')
    valid = series.dropna()
    if valid.empty or not np.isfinite(valid).all():
        raise ValueError(f'{name}: no finite observations or infinite data')
    if name != 'crude_oil_price' and (valid <= 0).any():
        raise ValueError(f'{name}: expected positive values')
    return series


def download_all(raw_dir: Path) -> None:
    """Fetch all four workbooks; validate everything before replacing raw CSVs."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    downloaded = {}
    manifest = {'retrieved_utc': datetime.now(timezone.utc).isoformat(), 'series': {}}
    with requests.Session() as session:
        session.headers['User-Agent'] = 'FuelDemandForecaster/1.0 (academic project)'
        for name, (sid, unit, weekday) in SERIES.items():
            url = source_url(sid)
            print(f'Downloading {name}: {url}', flush=True)
            response = session.get(url, timeout=(15, 90))
            response.raise_for_status()
            content = response.content
            data = parse_workbook(content, name)
            downloaded[name] = (content, data)
            manifest['series'][name] = {'series_id': sid, 'source_url': url, 'units': unit,
                'observation_weekday': weekday, 'workbook_sha256': hashlib.sha256(content).hexdigest(),
                'first_date': str(data.index.min().date()), 'last_date': str(data.index.max().date()),
                'nonmissing_observations': int(data.notna().sum())}
    for name, (content, data) in downloaded.items():
        (raw_dir / f'{name}.xls').write_bytes(content)
        csv = raw_dir / f'{name}.csv'
        data.to_csv(csv, header=True)
        manifest['series'][name]['csv_sha256'] = hashlib.sha256(csv.read_bytes()).hexdigest()
    (raw_dir / 'sources.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


def read_raw(raw_dir: Path) -> dict[str, pd.Series]:
    result = {}
    for name in SERIES:
        path = raw_dir / f'{name}.csv'
        if not path.exists():
            raise FileNotFoundError(f'{path} not found. Run python -m fuel_forecaster.data first (without --offline).')
        frame = pd.read_csv(path, parse_dates=['date'])
        result[name] = validate_series(frame.set_index('date')[name], name)
    return result


def build_dataset(raw: dict[str, pd.Series], start: str = START, end: str = END) -> tuple[pd.DataFrame, dict]:
    """One row per target Friday. All measured predictors lagged >=2 weeks.

    No interpolation of demand, no backfill, no dropping internal weeks. Retail
    Monday belongs to the Friday of the same calendar week. Short predictor gaps
    can be filled with previously observed values (max two weeks).
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start > end or start.day_of_week != 4 or end.day_of_week != 4:
        raise ValueError('Start/end must be ordered Fridays')
    aligned = {}
    for name in SERIES:
        s = validate_series(raw[name], name).copy()
        if SERIES[name][2] == 'Monday':
            s.index = s.index + pd.Timedelta(days=4)
        aligned[name] = s
    # Avoid falsely treating missing target periods as consecutive observations.
    index = pd.date_range(start, end, freq='W-FRI', name='date')
    base = pd.DataFrame({name: s.reindex(index) for name, s in aligned.items()}, index=index)
    if base[TARGET].isna().any():
        missing = base.index[base[TARGET].isna()].strftime('%Y-%m-%d').tolist()
        raise ValueError(f'Missing demand weeks (never imputed): {missing[:12]}')
    missing_counts = {name: int(base[name].isna().sum()) for name in SERIES}
    for name in SERIES:
        if name != TARGET:
            base[name] = base[name].ffill(limit=2)
    f = pd.DataFrame({TARGET: base[TARGET]}, index=index)
    for lag in (2, 4, 13, 52):
        f[f'{TARGET}_lag_{lag}'] = base[TARGET].shift(lag)
    for window in (4, 13):
        f[f'{TARGET}_mean_{window}'] = base[TARGET].shift(2).rolling(window).mean()
    for name in SERIES:
        if name != TARGET:
            f[f'{name}_lag_2'] = base[name].shift(2)
    angle = 2 * np.pi * (index.day_of_year.to_numpy() - 1) / 365.2425
    f['week_sin'], f['week_cos'] = np.sin(angle), np.cos(angle)
    holidays = USFederalHolidayCalendar().holidays(index[0] - pd.Timedelta(days=6), index[-1])
    # A week is Saturday through Friday; map observed federal holidays to Friday.
    holiday_fridays = holidays.to_period('W-FRI').end_time.normalize()
    f['federal_holiday_count'] = pd.Series(holiday_fridays).value_counts().reindex(index, fill_value=0).astype(int)
    # Only trim initial lag warmup; refuse any later gaps.
    f = f.iloc[52:].copy()
    if f.empty or f.isna().any().any() or not np.isfinite(f.to_numpy()).all():
        bad = f.columns[f.isna().any()].tolist()
        raise ValueError(f'Insufficient data or unresolved predictor gaps after warmup: {bad}')
    meta = {'requested_start': str(start.date()), 'requested_end': str(end.date()),
            'first_target': str(f.index[0].date()), 'last_target': str(f.index[-1].date()),
            'raw_weeks': len(base), 'processed_weeks': len(f), 'warmup_weeks': 52,
            'missing_raw_values': missing_counts, 'predictor_fill': 'forward only, at most 2 weeks',
            'target': TARGET, 'target_units': SERIES[TARGET][1], 'features': FEATURES,
            'forecast_origin': 'previous Friday; measured predictors at target minus >=2 weeks',
            'vintage_limitation': 'Current revised historical releases, not real-time archival vintages; publication timing approximated.'}
    return f[[TARGET, *FEATURES]], meta


def load_processed(path: Path | None = None) -> pd.DataFrame:
    path = path or DATA_DIR / 'processed' / 'fuel_demand_weekly.csv'
    if not path.exists():
        raise FileNotFoundError(f'{path} not found. Run python -m fuel_forecaster.data from the repository root.')
    df = pd.read_csv(path, parse_dates=['date']).set_index('date')
    if df.empty or list(df.columns) != [TARGET, *FEATURES] or not df.index.equals(pd.date_range(df.index[0], periods=len(df), freq='W-FRI', name='date')):
        raise ValueError('Processed dataset has wrong columns or nonconsecutive Fridays')
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError('Processed dataset has nonfinite data')
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=DATA_DIR)
    p.add_argument('--offline', action='store_true', help='Rebuild from saved raw CSVs without downloading')
    p.add_argument('--start', default=START)
    p.add_argument('--end', default=END)
    args = p.parse_args()
    raw, processed = args.data_dir / 'raw', args.data_dir / 'processed'
    if not args.offline:
        download_all(raw)
    frame, meta = build_dataset(read_raw(raw), args.start, args.end)
    processed.mkdir(parents=True, exist_ok=True)
    path = processed / 'fuel_demand_weekly.csv'
    frame.to_csv(path)
    meta['processed_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    if (raw / 'sources.json').exists():
        meta['source_manifest_sha256'] = hashlib.sha256((raw / 'sources.json').read_bytes()).hexdigest()
    (processed / 'dataset_metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(json.dumps(meta, indent=2))
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
