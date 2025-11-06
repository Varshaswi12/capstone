# prepare_all_states.py
import os, pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

CSV = "data/long_data_.csv"
OUT_DIR = "models"
os.makedirs(OUT_DIR, exist_ok=True)

def autodetect_cols(df):
    cols = [c.strip() for c in df.columns]
    date_col = next((c for c in cols if c.lower() in ("date","dates","ds","datetime","timestamp")), None)
    state_col = next((c for c in cols if c.lower() in ("state","states","region","regions")), None)
    val_col = next((c for c in cols if c.lower() in ("usage","value","consumption","power","y","usage_mw")), None)
    return date_col, state_col, val_col

def resample_series(series, resolution):
    if resolution == "hour":
        rule = "h"
    elif resolution == "minute":
        rule = "T"
    elif resolution == "day":
        rule = "D"
    else:
        raise ValueError("resolution must be 'hour'|'minute'|'day'")
    s = series.resample(rule).mean()
    s = s.ffill()
    return s

def make_windows(series, lookback, horizon, stride=1):
    vals = series.values
    X, Y = [], []
    n = len(vals)
    for start in range(0, n - lookback - horizon + 1, stride):
        X.append(vals[start:start+lookback])
        Y.append(vals[start+lookback:start+lookback+horizon])
    return np.array(X), np.array(Y)

def prepare_all(resolution="hour", lookback=72, horizon=24, stride=1):
    df = pd.read_csv(CSV)
    date_col, state_col, val_col = autodetect_cols(df)
    if not date_col or not state_col or not val_col:
        raise ValueError("Could not detect columns. Rename to include Date, State, Usage.")
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df = df.dropna(subset=[date_col, state_col, val_col])
    states = sorted(df[state_col].astype(str).unique())
    print(f"Preparing {len(states)} states at {resolution} resolution.")
    for state in states:
        s = df[df[state_col].astype(str) == state].copy()
        s = s.set_index(date_col).sort_index()
        series = s[val_col].astype(float)
        series_r = resample_series(series, resolution).dropna()
        if len(series_r) < lookback + 1:
            print(f"Skip {state}: not enough points ({len(series_r)})")
            continue
        X, Y = make_windows(series_r, lookback, horizon, stride)
        # fit scaler to both X and Y value sets
        scaler = StandardScaler().fit(np.concatenate([X.reshape(-1,1), Y.reshape(-1,1)], axis=0))
        Xs = scaler.transform(X.reshape(-1,1)).reshape(X.shape)
        Ys = scaler.transform(Y.reshape(-1,1)).reshape(Y.shape)
        fname = f"{OUT_DIR}/train_{state.replace(' ','_')}_res{resolution}_lb{lookback}_h{horizon}.npz"
        np.savez(fname, X=Xs, Y=Ys, index=series_r.index.astype(str))
        with open(f"{OUT_DIR}/scaler_{state.replace(' ','_')}_res{resolution}.pkl","wb") as f:
            pickle.dump(scaler, f)
        print("Saved", fname)
    print("Done.")

if __name__ == "__main__":
    # defaults: hourly, last 72 hours as context, predict next 24 hours
    prepare_all(resolution="hour", lookback=72, horizon=24, stride=1)
