#!/usr/bin/env python3
"""Full trainer for Fingrow Pro V2.0

Usage examples:
  python train_with_fmp_full.py --key YOUR_KEY --tickers TCS.NS INFY.NS RELIANCE.NS --timeseries 800
  python train_with_fmp_full.py --key YOUR_KEY --tickers-file tickers.txt --timeseries 800

This script fetches historical data from FMP, builds simple features, trains XGBoost and LightGBM
(if available), and writes model_xgb.joblib, model_lgb.joblib, and model_stats.json into backend/app/model.
"""
import argparse, os, time, json
import requests
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None
try:
    import lightgbm as lgb
except Exception:
    lgb = None

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app", "model")
os.makedirs(OUT_DIR, exist_ok=True)
FMP_HIST_URL = "https://financialmodelingprep.com/api/v3/historical-price-full/{symbol}?timeseries={timeseries}&apikey={key}"

def fetch_history(symbol, key, timeseries=800, max_retries=3, pause=1.0):
    url = FMP_HIST_URL.format(symbol=symbol, timeseries=timeseries, key=key)
    for attempt in range(max_retries):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            data = r.json()
            return data.get('historical') or []
        except Exception as e:
            print(f"[fetch_history] {symbol} attempt {attempt+1} failed: {e}")
            time.sleep(pause * (attempt+1))
    return []

def build_features_from_history(hist, lookback=30, forward=30):
    if not hist or len(hist) < (lookback + forward):
        return None
    hist = list(reversed(hist))
    rows = []
    for i in range(0, len(hist) - lookback - forward + 1):
        window = hist[i:i+lookback]
        future = hist[i+lookback+forward-1]
        closes = [d['close'] for d in window]
        if any((c is None) for c in closes):
            continue
        close = float(closes[-1])
        ret1 = (closes[-1] - closes[-2]) / closes[-2] if len(closes) >= 2 and closes[-2] != 0 else 0.0
        ret5 = (closes[-1] - closes[-6]) / closes[-6] if len(closes) >= 6 and closes[-6] != 0 else 0.0
        mean30 = float(np.mean(closes))
        std30 = float(np.std(closes))
        label = (float(future['close']) - close) / close if close != 0 else 0.0
        rows.append([close, ret1, ret5, mean30, std30, label])
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=['close','ret1','ret5','mean30','std30','label'])
    return df

def train_ensemble(X, y):
    results = {}
    models = {}
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.12, random_state=42)
    if XGBRegressor is not None:
        m = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, verbosity=0, random_state=42)
        m.fit(X_train, y_train)
        preds = m.predict(X_test)
        results['xgb_mae'] = float(mean_absolute_error(y_test, preds))
        models['xgb'] = m
    if lgb is not None:
        m2 = lgb.LGBMRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, random_state=42)
        m2.fit(X_train, y_train)
        preds2 = m2.predict(X_test)
        results['lgb_mae'] = float(mean_absolute_error(y_test, preds2))
        models['lgb'] = m2
    return models, results

def main(args):
    tickers = []
    if args.tickers:
        tickers = args.tickers
    if args.tickers_file:
        with open(args.tickers_file, 'r') as fh:
            tickers += [l.strip() for l in fh if l.strip()]
    tickers = list(dict.fromkeys([t.strip().upper() for t in tickers if t.strip()]))
    print(f"[train] will process {len(tickers)} tickers (first 10): {tickers[:10]}")
    all_dfs = []
    for idx, t in enumerate(tickers):
        print(f"[train] fetching history for {t} ({idx+1}/{len(tickers)})")
        hist = fetch_history(t, args.key, timeseries=args.timeseries, max_retries=3, pause=args.pause)
        if not hist or len(hist) < (args.lookback + args.forward):
            print(f"  skipping {t}: insufficient history ({len(hist)} rows)")
            time.sleep(args.pause)
            continue
        df = build_features_from_history(hist, lookback=args.lookback, forward=args.forward)
        if df is None or df.empty:
            print(f"  skipping {t}: no feature rows")
            time.sleep(args.pause)
            continue
        df['ticker'] = t
        all_dfs.append(df)
        time.sleep(args.pause)
    if not all_dfs:
        raise SystemExit("No training data collected. Check tickers and API key.")
    data = pd.concat(all_dfs, ignore_index=True).dropna()
    X = data[['close','ret1','ret5','mean30','std30']].astype(float)
    y = data['label'].astype(float)
    print(f"[train] total training rows: {len(X)}")
    models, stats = train_ensemble(X, y)
    if 'xgb' in models:
        joblib.dump(models['xgb'], os.path.join(OUT_DIR, "model_xgb.joblib"))
    if 'lgb' in models:
        joblib.dump(models['lgb'], os.path.join(OUT_DIR, "model_lgb.joblib"))
    stats['rows'] = int(len(X))
    stats['tickers_trained'] = len(tickers)
    stats['version'] = args.version
    stats['trained_at'] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(os.path.join(OUT_DIR, "model_stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)
    print("[train] done. models saved to", OUT_DIR)
    print("[train] stats:", stats)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--key', required=True, help='FMP API key')
    p.add_argument('--tickers', nargs='*', help='Tickers list (space separated)')
    p.add_argument('--tickers-file', help='Path to file with tickers (one per line)')
    p.add_argument('--timeseries', type=int, default=800, help='Days of history to fetch')
    p.add_argument('--lookback', type=int, default=30)
    p.add_argument('--forward', type=int, default=30)
    p.add_argument('--pause', type=float, default=1.0, help='Pause seconds between API requests (throttle)')
    p.add_argument('--version', default='2.0', help='Model version tag')
    args = p.parse_args()
    main(args)
