"""Run the full corrected evaluation and write results/results.json.

Splits
  random_window : original design, windows built then randomly split
                  (leaky: overlapping windows share records)
  order         : first 80% of records train, last 20% test, 20-record
                  purge gap, windows built inside each part
  sender        : leave-one-sender-out over the 6 SeddAddress values
  family        : leave-one-family-out over the 5 largest families

Models: majority, logistic regression, random forest, XGBoost,
MLP (window=1), LSTM, Transformer, fair hybrid (order split only).
Ablations: window size, feature groups.
"""
import json, time, sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, "src")
from data import build_features, labels, load, make_windows

RESULTS = {}


def record(key, y_true, y_pred, extra=None):
    rep = classification_report(y_true, y_pred, labels=[0,1,2], target_names=["A", "S", "SS"],
                                output_dict=True, zero_division=0)
    RESULTS[key] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")}
                      for c in ("A", "S", "SS")},
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        **(extra or {}),
    }
    print(f"{key:55s} acc={RESULTS[key]['accuracy']:.4f} "
          f"macroF1={RESULTS[key]['macro_f1']:.4f}", flush=True)


def scale(Xtr, Xte, n_numeric):
    """Standardise numeric columns only, fit on train."""
    Xtr, Xte = Xtr.copy(), Xte.copy()
    if n_numeric == 0:
        return Xtr.astype(np.float32), Xte.astype(np.float32)
    sc = StandardScaler().fit(Xtr[:, :n_numeric])
    Xtr[:, :n_numeric] = sc.transform(Xtr[:, :n_numeric])
    Xte[:, :n_numeric] = sc.transform(Xte[:, :n_numeric])
    return Xtr.astype(np.float32), Xte.astype(np.float32)


def tabular_models(prefix, Xtr, ytr, Xte, yte, seed=0):
    record(f"{prefix}/majority", yte, np.full_like(yte, 1))
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(Xtr, ytr); record(f"{prefix}/logreg", yte, lr.predict(Xte))
    rf = RandomForestClassifier(n_estimators=300, n_jobs=4,
                                class_weight="balanced_subsample",
                                random_state=seed)
    t = time.time(); rf.fit(Xtr, ytr)
    record(f"{prefix}/random_forest", yte, rf.predict(Xte),
           {"train_seconds": round(time.time() - t, 1)})
    xgb = XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.08,
                        subsample=0.9, colsample_bytree=0.9, n_jobs=4,
                        random_state=seed, tree_method="hist")
    t = time.time(); xgb.fit(Xtr, ytr)
    record(f"{prefix}/xgboost", yte, xgb.predict(Xte),
           {"train_seconds": round(time.time() - t, 1)})


def main():
    df = load()
    y = labels(df)
    X, names, groups = build_features(df, "all27")
    n_num = len(groups["numeric"])
    print("features:", len(names), names)
    RESULTS["_meta"] = {"n_records": len(df), "features": names,
                        "class_counts": {c: int((y == i).sum())
                                         for i, c in enumerate("A S SS".split())}}

    # ---------- record-level splits, tabular models (window=1) ----------
    rng_idx = np.arange(len(df))
    tr, te = train_test_split(rng_idx, test_size=0.2, random_state=0, stratify=y)
    Xtr, Xte = scale(X[tr], X[te], n_num)
    tabular_models("record_random", Xtr, y[tr], Xte, y[te])

    cut = int(0.8 * len(df))
    tr, te = np.arange(cut - 20), np.arange(cut, len(df))
    Xtr, Xte = scale(X[tr], X[te], n_num)
    tabular_models("record_order", Xtr, y[tr], Xte, y[te])

    # leave-one-sender-out (record level, RF + XGB)
    for sender in sorted(df["SeddAddress"].unique()):
        te = np.where(df["SeddAddress"].to_numpy() == sender)[0]
        tr = np.where(df["SeddAddress"].to_numpy() != sender)[0]
        if len(np.unique(y[te])) < 2:
            continue
        Xtr, Xte = scale(X[tr], X[te], n_num)
        rf = RandomForestClassifier(n_estimators=300, n_jobs=4,
                                    class_weight="balanced_subsample",
                                    random_state=0).fit(Xtr, y[tr])
        record(f"sender_out/{sender}/random_forest", y[te], rf.predict(Xte))

    # leave-one-family-out, 5 largest families (record level, RF)
    for fam in df["Family"].value_counts().head(5).index:
        te = np.where(df["Family"].to_numpy() == fam)[0]
        tr = np.where(df["Family"].to_numpy() != fam)[0]
        Xtr, Xte = scale(X[tr], X[te], n_num)
        rf = RandomForestClassifier(n_estimators=300, n_jobs=4,
                                    class_weight="balanced_subsample",
                                    random_state=0).fit(Xtr, y[tr])
        record(f"family_out/{fam}/random_forest", y[te], rf.predict(Xte))

    # ---------- feature-group ablation (record random, RF) ----------
    for fs in ["numeric_only", "onehot_only", "no_threats", "no_flag",
               "no_btc_usd", "no_clusters"]:
        Xf, _, gf = build_features(df, fs)
        nn_ = len(gf.get("numeric", []))
        tr, te = train_test_split(rng_idx, test_size=0.2, random_state=0, stratify=y)
        Xtr, Xte = scale(Xf[tr], Xf[te], nn_)
        rf = RandomForestClassifier(n_estimators=300, n_jobs=4,
                                    class_weight="balanced_subsample",
                                    random_state=0).fit(Xtr, y[tr])
        record(f"ablation_features/{fs}/random_forest", y[te], rf.predict(Xte))

    with open("results/results_tabular.json", "w") as f:
        json.dump(RESULTS, f, indent=1)
    print("wrote results/results_tabular.json")


if __name__ == "__main__":
    main()
