# How Evaluation Design Inflates Ransomware Traffic Classification Results: A Case Study on UGRansome

Code, results and revised manuscript for Shahid and Mansor's re-evaluation
of Transformer, hybrid Transformer-GCN and GCN classifiers on the
UGRansome ransomware traffic dataset.

## Headline findings

- With numeric feature scaling, the Transformer reaches 97.1% accuracy
  under the original random window split, not 82%. The original number
  was depressed by unscaled numeric inputs.
- That split is leaky: overlapping windows share records between train
  and test. Under a leakage-free order split the Transformer falls to
  90.8% (macro F1 0.913).
- A Random Forest on single records scores 97.7% (random split) and
  95.7% (order split), beating every neural model. Temporal modelling
  is not where the signal is.
- Adjacent records share a label 99.5% of the time and 90.8% of
  20-record windows are label-pure, so "sequences" in file order are
  mostly homogeneous blocks.
- The communication graph has only 6 senders and 7 receivers. A fair
  hybrid (same 27 features) scores 91.2%, slightly above the
  Transformer, so the original hybrid collapse was an artefact of
  starving it of features, not evidence against graph learning.

## Layout

- `src/data.py` dataset loading and the 27-feature construction
- `src/models.py` Transformer, LSTM, MLP and fair hybrid
- `src/run_tabular.py` baselines, grouped splits, feature ablation
- `src/run_neural.py` neural models, window ablation, hybrid, graph diagnostics
- `src/make_figures.py` paper figures from results JSON
- `results/` machine-readable results and logs
- `figures/` generated figures
- `paper/` revised manuscript

## Reproduce

```bash
pip install -r requirements.txt
# download UGRansome from https://www.kaggle.com/datasets/nkongolo/ugransome-dataset
# place the CSV at data/final(2).csv
python src/run_tabular.py
python src/run_neural.py
python src/make_figures.py
```

Dataset: Nkongolo et al., UGRansome, Kaggle
(https://www.kaggle.com/datasets/nkongolo/ugransome-dataset),
149,043 records, accessed 12 December 2026. The dataset itself is not
redistributed here.
