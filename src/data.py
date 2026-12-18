"""Data loading and feature engineering for the UGRansome evaluation study.

Feature set replicates the original manuscript: 6 numeric columns plus
one-hot Protocol (3), Flag (9) and Threats (9) = 27 features.
IPaddress, Family, SeddAddress and ExpAddress are excluded from the
feature matrix; Family and SeddAddress are kept for grouped splits.
"""
import numpy as np
import pandas as pd

NUMERIC = ["Time", "Clusters", "BTC", "USD", "Netflow_Bytes", "Port"]
ONEHOT = ["Protcol", "Flag", "Threats"]
LABEL_MAP = {"A": 0, "S": 1, "SS": 2}


def load(path="data/final(2).csv"):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def build_features(df, feature_set="all27"):
    """Return (X float32 array, feature names, groups dict name->indices)."""
    parts, names, groups = [], [], {}
    start = 0

    def add(block, block_names, group):
        nonlocal start
        parts.append(block)
        names.extend(block_names)
        groups[group] = list(range(start, start + block.shape[1]))
        start += block.shape[1]

    numeric_cols = list(NUMERIC)
    if feature_set == "no_btc_usd":
        numeric_cols = [c for c in numeric_cols if c not in ("BTC", "USD")]
    if feature_set == "no_clusters":
        numeric_cols = [c for c in numeric_cols if c != "Clusters"]
    if feature_set != "onehot_only":
        add(df[numeric_cols].to_numpy(dtype=np.float64), numeric_cols, "numeric")
    if feature_set != "numeric_only":
        for col in ONEHOT:
            if feature_set == "no_threats" and col == "Threats":
                continue
            if feature_set == "no_flag" and col == "Flag":
                continue
            cats = sorted(df[col].unique())
            block = np.zeros((len(df), len(cats)), dtype=np.float64)
            idx = {c: i for i, c in enumerate(cats)}
            block[np.arange(len(df)), df[col].map(idx).to_numpy()] = 1.0
            add(block, [f"{col}={c}" for c in cats], col)
    X = np.hstack(parts).astype(np.float32)
    return X, names, groups


def labels(df):
    return df["Prediction"].map(LABEL_MAP).to_numpy()


def make_windows(X, y, window=20, stride=5):
    """Sliding windows labelled by the last record (original design)."""
    starts = np.arange(0, len(X) - window + 1, stride)
    idx = starts[:, None] + np.arange(window)[None, :]
    return X[idx], y[starts + window - 1], starts + window - 1
