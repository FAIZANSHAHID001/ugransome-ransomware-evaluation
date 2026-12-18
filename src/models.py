"""Models: Transformer (original config), LSTM, MLP, fair hybrid."""
import torch
import torch.nn as nn


class TransformerClassifier(nn.Module):
    def __init__(self, n_features, window=20, d_model=64, nhead=4,
                 num_layers=2, dropout=0.3, pooling="flatten"):
        super().__init__()
        self.pooling = pooling
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.randn(1, window, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128,
            dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        head_in = d_model * window if pooling == "flatten" else d_model
        self.head = nn.Sequential(
            nn.Linear(head_in, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 3))

    def forward(self, x):
        h = self.encoder(self.input_proj(x) + self.pos[:, :x.size(1)])
        h = h.flatten(1) if self.pooling == "flatten" else h.mean(1)
        return self.head(h)


class LSTMClassifier(nn.Module):
    def __init__(self, n_features, hidden=64, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 3))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class MLPClassifier(nn.Module):
    """Single-record (window=1) classifier."""
    def __init__(self, n_features, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 3))

    def forward(self, x):
        return self.net(x)


class HybridClassifier(nn.Module):
    """Fair hybrid: same 27-feature Transformer branch (mean pooling)
    plus a graph branch embedding the sender node.

    The communication graph has only 13 distinct addresses, so the
    graph branch is a two-layer GCN over node features computed from
    training records only, implemented directly (no PyG dependency).
    """
    def __init__(self, n_features, node_features, window=20, d_model=64):
        super().__init__()
        self.temporal = TransformerClassifier(
            n_features, window=window, d_model=d_model, pooling="mean")
        # reuse temporal encoder, replace its head with identity-sized output
        self.temporal.head = nn.Identity()
        self.gcn1 = nn.Linear(node_features, 32)
        self.gcn2 = nn.Linear(32, d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 3))

    def forward(self, x, node_idx, adj_norm, node_feats):
        t = self.temporal(x)
        h = torch.relu(adj_norm @ self.gcn1(node_feats))
        emb = adj_norm @ self.gcn2(h)
        return self.head(torch.cat([t, emb[node_idx]], dim=1))
