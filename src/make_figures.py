"""Figures and headline summary tables from results JSON files."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

tab = json.load(open("results/results_tabular.json"))
neu = json.load(open("results/results_neural.json"))


def mean_seeds(prefix):
    vals = [v for k, v in neu.items() if k.startswith(prefix)]
    return (np.mean([v["accuracy"] for v in vals]),
            np.std([v["accuracy"] for v in vals]),
            np.mean([v["macro_f1"] for v in vals]))


# Figure 1: evaluation design effect
labels = ["Random window\n(leaky)", "Random record", "Order split\n(leakage-free)"]
trans = [mean_seeds("random_window/transformer")[0], np.nan,
        mean_seeds("order/transformer")[0]]
rf = [np.nan, tab["record_random/random_forest"]["accuracy"],
      tab["record_order/random_forest"]["accuracy"]]
mlp1 = [np.nan, neu["record_random/window1_mlp/seed0"]["accuracy"],
        neu["order/window1_mlp/seed0"]["accuracy"]]
x = np.arange(3); w = 0.25
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(x - w, [v * 100 for v in trans], w, label="Transformer (window 20)")
ax.bar(x, [v * 100 for v in rf], w, label="Random Forest (single record)")
ax.bar(x + w, [v * 100 for v in mlp1], w, label="MLP (single record)")
ax.axhline(44.5, ls="--", c="grey", label="Majority baseline")
ax.set_xticks(x, labels); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 105)
ax.legend(fontsize=8); ax.set_title("Evaluation design changes the headline number")
fig.tight_layout(); fig.savefig("figures/fig1_evaluation_design.png", dpi=200)

# Figure 2: feature ablation
keys = ["numeric_only", "onehot_only", "no_threats", "no_flag",
        "no_btc_usd", "no_clusters"]
vals = [tab[f"ablation_features/{k}/random_forest"]["accuracy"] * 100 for k in keys]
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(keys, vals); ax.set_xlabel("Random Forest accuracy, random record split (%)")
ax.set_xlim(70, 100); ax.axvline(tab["record_random/random_forest"]["accuracy"] * 100,
                                ls="--", c="grey", label="All 27 features")
ax.legend(); ax.set_title("Feature-group ablation")
fig.tight_layout(); fig.savefig("figures/fig2_feature_ablation.png", dpi=200)

# Figure 3: grouped splits
senders = {k.split("/")[1]: v["accuracy"] * 100 for k, v in tab.items()
           if k.startswith("sender_out/")}
fams = {k.split("/")[1]: v["accuracy"] * 100 for k, v in tab.items()
        if k.startswith("family_out/")}
fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
axes[0].barh(list(senders), list(senders.values()))
axes[0].set_xlabel("Accuracy (%)"); axes[0].set_title("Leave-one-sender-out (RF)")
axes[1].barh(list(fams), list(fams.values()))
axes[1].set_xlabel("Accuracy (%)"); axes[1].set_title("Leave-one-family-out (RF)")
fig.tight_layout(); fig.savefig("figures/fig3_grouped_splits.png", dpi=200)
print("figures written")
for p in ["random_window/transformer", "order/transformer", "order/hybrid_fair"]:
    m, s, f = mean_seeds(p)
    print(p, f"acc {m*100:.2f} +- {s*100:.2f}", f"macroF1 {f:.4f}")
