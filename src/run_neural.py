"""Neural models: MLP (window=1), LSTM, Transformer, fair hybrid.

Splits: random_window (original leaky design), order (leakage-free).
Window ablation 1/5/20 and feature ablation for the Transformer.
Three seeds for headline configurations.
"""
import json, time, sys
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from data import build_features, labels, load, make_windows
from models import HybridClassifier, LSTMClassifier, MLPClassifier, TransformerClassifier

RESULTS = {}
torch.set_num_threads(4)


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


def train_model(model, Xtr, ytr, Xte, epochs=10, seed=0, extra_tr=None, extra_te=None):
    torch.manual_seed(seed); np.random.seed(seed)
    counts = np.bincount(ytr, minlength=3).astype(np.float64)
    weights = torch.tensor(len(ytr) / (3 * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.long)
    n, bs = len(Xtr_t), 64
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            if extra_tr is None:
                out = model(Xtr_t[idx])
            else:
                out = model(Xtr_t[idx], extra_tr[0][idx], extra_tr[1], extra_tr[2])
            loss = loss_fn(out, ytr_t[idx])
            loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        Xte_t = torch.tensor(Xte)
        preds = []
        for i in range(0, len(Xte_t), 1024):
            chunk = Xte_t[i:i + 1024]
            if extra_te is None:
                out = model(chunk)
            else:
                out = model(chunk, extra_te[0][i:i + 1024], extra_te[1], extra_te[2])
            preds.append(out.argmax(1).numpy())
    params = sum(p.numel() for p in model.parameters())
    return np.concatenate(preds), {"train_seconds": round(time.time() - t0, 1),
                                   "parameters": params}


def scale_records(X, tr_idx, n_numeric):
    X = X.copy()
    sc = StandardScaler().fit(X[tr_idx, :n_numeric])
    X[:, :n_numeric] = sc.transform(X[:, :n_numeric])
    return X.astype(np.float32)


def main():
    df = load(); y = labels(df)
    X, names, groups = build_features(df, "all27")
    n_num = len(groups["numeric"])

    # ----- original leaky design: windows first, random split -----
    Xw, yw, _ = make_windows(X, y, 20, 5)
    tr, te = train_test_split(np.arange(len(yw)), test_size=0.2,
                              random_state=0, stratify=yw)
    # scale numerics using train windows' records approx via window means fit
    flat_tr = Xw[tr].reshape(-1, X.shape[1])
    sc = StandardScaler().fit(flat_tr[:, :n_num])
    Xw_s = Xw.copy(); Xw_s[:, :, :n_num] = sc.transform(
        Xw[:, :, :n_num].reshape(-1, n_num)).reshape(Xw.shape[0], 20, n_num)
    for seed in range(3):
        pred, extra = train_model(TransformerClassifier(27, 20), Xw_s[tr], yw[tr],
                                  Xw_s[te], epochs=10, seed=seed)
        record(f"random_window/transformer/seed{seed}", yw[te], pred, extra)
    pred, extra = train_model(LSTMClassifier(27), Xw_s[tr], yw[tr], Xw_s[te],
                              epochs=10, seed=0)
    record("random_window/lstm/seed0", yw[te], pred, extra)

    # ----- leakage-free order split -----
    cut = int(0.8 * len(df))
    tr_idx, te_idx = np.arange(cut - 20), np.arange(cut, len(df))
    Xs = scale_records(X, tr_idx, n_num)
    Xw_tr, yw_tr, last_tr = make_windows(Xs[tr_idx], y[tr_idx], 20, 5)
    Xw_te, yw_te, last_te = make_windows(Xs[te_idx], y[te_idx], 20, 5)
    for seed in range(3):
        pred, extra = train_model(TransformerClassifier(27, 20), Xw_tr, yw_tr,
                                  Xw_te, epochs=10, seed=seed)
        record(f"order/transformer/seed{seed}", yw_te, pred, extra)
    pred, extra = train_model(LSTMClassifier(27), Xw_tr, yw_tr, Xw_te,
                              epochs=10, seed=0)
    record("order/lstm/seed0", yw_te, pred, extra)

    # window ablation on order split (Transformer, mean pooling for fairness)
    for w in (1, 5):
        if w == 1:
            pred, extra = train_model(MLPClassifier(27), Xs[tr_idx], y[tr_idx],
                                      Xs[te_idx], epochs=10, seed=0)
            record("order/window1_mlp/seed0", y[te_idx], pred, extra)
        else:
            Xa_tr, ya_tr, _ = make_windows(Xs[tr_idx], y[tr_idx], w, 5)
            Xa_te, ya_te, _ = make_windows(Xs[te_idx], y[te_idx], w, 5)
            pred, extra = train_model(
                TransformerClassifier(27, w, pooling="mean"), Xa_tr, ya_tr,
                Xa_te, epochs=10, seed=0)
            record(f"order/window{w}_transformer_mean/seed0", ya_te, pred, extra)
    pred, extra = train_model(
        TransformerClassifier(27, 20, pooling="mean"), Xw_tr, yw_tr,
        Xw_te, epochs=10, seed=0)
    record("order/window20_transformer_mean/seed0", yw_te, pred, extra)

    # MLP window=1 on random record split (compare with tabular)
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2,
                              random_state=0, stratify=y)
    Xs2 = scale_records(X, tr, n_num)
    pred, extra = train_model(MLPClassifier(27), Xs2[tr], y[tr], Xs2[te],
                              epochs=10, seed=0)
    record("record_random/window1_mlp/seed0", y[te], pred, extra)

    # ----- fair hybrid on order split -----
    addresses = sorted(set(df["SeddAddress"]) | set(df["ExpAddress"]))
    addr_idx = {a: i for i, a in enumerate(addresses)}
    n_nodes = len(addresses)
    adj = np.eye(n_nodes, dtype=np.float32)
    for s, e in zip(df["SeddAddress"], df["ExpAddress"]):
        adj[addr_idx[s], addr_idx[e]] += 1
        adj[addr_idx[e], addr_idx[s]] += 1
    deg = adj.sum(1, keepdims=True)
    adj_norm = torch.tensor(adj / np.sqrt(deg @ deg.T), dtype=torch.float32)
    # node features from training records only: mean BTC, USD, Netflow, Port
    node_feats = np.zeros((n_nodes, 4), dtype=np.float32)
    train_df = df.iloc[tr_idx]
    for a, i in addr_idx.items():
        sub = train_df[train_df["SeddAddress"] == a]
        if len(sub):
            node_feats[i] = sub[["BTC", "USD", "Netflow_Bytes", "Port"]].mean()
    node_feats = torch.tensor(
        StandardScaler().fit_transform(node_feats), dtype=torch.float32)
    sender_of_window_tr = torch.tensor(
        [addr_idx[a] for a in df["SeddAddress"].to_numpy()[tr_idx][last_tr]],
        dtype=torch.long)
    sender_of_window_te = torch.tensor(
        [addr_idx[a] for a in df["SeddAddress"].to_numpy()[te_idx][last_te]],
        dtype=torch.long)
    RESULTS["_graph"] = {"nodes": n_nodes,
                         "edges_directed_pairs": int((adj > np.eye(n_nodes)).sum() // 2),
                         "addresses": addresses}
    for seed in range(3):
        pred, extra = train_model(
            HybridClassifier(27, 4, 20), Xw_tr, yw_tr, Xw_te, epochs=10,
            seed=seed,
            extra_tr=(sender_of_window_tr, adj_norm, node_feats),
            extra_te=(sender_of_window_te, adj_norm, node_feats))
        record(f"order/hybrid_fair/seed{seed}", yw_te, pred, extra)

    # GCN-only node labelling diagnostic (original construction)
    node_labels = {}
    for a in addresses:
        sub = df[df["SeddAddress"] == a]
        if len(sub) == 0:
            continue
        vc = sub["Prediction"].value_counts(normalize=True)
        node_labels[a] = {"n_records": int(len(sub)),
                          "majority": vc.index[0],
                          "majority_share": round(float(vc.iloc[0]), 4),
                          "distribution": {k: round(float(v), 4)
                                           for k, v in vc.items()}}
    RESULTS["_node_labels"] = node_labels
    print(json.dumps(node_labels, indent=1))

    with open("results/results_neural.json", "w") as f:
        json.dump(RESULTS, f, indent=1)
    print("wrote results/results_neural.json")


if __name__ == "__main__":
    main()
