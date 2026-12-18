# How Evaluation Design Inflates Ransomware Traffic Classification Results: A Case Study on UGRansome

Faizan Shahid¹*, Ihsaan Mansor¹

¹ University of Greater Manchester, Deane Road, Bolton, BL3 5AB, United Kingdom

* Corresponding author: Faizan Shahid (email: [to be added])

## Abstract

Reported accuracies for deep learning intrusion detectors vary widely, and part of that variation comes from evaluation design rather than from the models. This paper re-evaluates Transformer, hybrid Transformer-GCN and GCN classifiers on the UGRansome ransomware traffic dataset (149,043 flagged records, three behaviour classes: anomalous, signature and synthetic signature) under four evaluation designs: the original random split of overlapping windows, a random record split, a leakage-free order split, and grouped splits holding out senders and ransomware families. Three findings stand out. First, with numeric features scaled, the Transformer reaches 97.1% accuracy under the original design, so the 82% reported in earlier work was an artefact of unscaled inputs; under the leakage-free order split it falls to 90.8% (macro F1 0.913). Second, a Random Forest on single records outperforms every neural model under every split (97.7% random, 95.7% order), and a single-record MLP is within a point of the windowed Transformer, so the signal is largely per-record rather than temporal. Adjacent records share a label 99.5% of the time and 90.8% of 20-record windows are label-pure, which explains why window models look strong under random splits. Third, the communication graph contains only six senders and seven receivers; a hybrid given the same 27 features as the Transformer scores 91.2%, slightly above it, so earlier hybrid failure reflected feature starvation, not a limit of graph learning. The contribution is a worked example of how split design, scaling and missing baselines can manufacture or destroy headline results, with all code and results released.

Keywords: intrusion detection; ransomware; UGRansome; evaluation methodology; data leakage; Transformer; graph neural network; baselines

## 1. Introduction

Learning-based intrusion detection systems (IDS) are usually compared by headline accuracy, yet the same model on the same data can produce very different numbers depending on how the data are split, scaled and windowed. Arp et al. (2022) catalogue the resulting pitfalls in machine learning for computer security, including leakage between training and test data and evaluation that does not match deployment conditions. This paper provides a concrete case study.

We revisit a comparison of three architectures for classifying flagged ransomware-related records in the UGRansome dataset (Nkongolo et al., 2021): a Transformer sequence classifier over 20-record windows, a hybrid Transformer-GCN, and a GCN-only node classifier. The original study reported 82% accuracy for the Transformer, collapse to the majority class (44.5%) for the hybrid, and an untrainable GCN. Rebuilding the pipeline from the public dataset, we show that each of those three results changes under corrected evaluation, and we identify why.

Research questions: (RQ1) How much of the reported performance survives leakage-free evaluation? (RQ2) Is the predictive signal temporal, or is it present in single records? (RQ3) What do the graph results actually show once the hybrid is given the same inputs as the Transformer?

Contributions: (i) a reproducible reimplementation with released code; (ii) a four-way split comparison (random window, random record, order, grouped by sender and family); (iii) classical baselines (logistic regression, Random Forest, XGBoost) and window and feature ablations; (iv) dataset diagnostics (label runs, window purity, duplicate feature vectors, graph size) that explain the numbers.

## 2. Related Work

Signature-based IDS match traffic against known patterns and miss novel variants; anomaly-based systems flag deviation from normal behaviour at the cost of false alarms. Machine learning IDS learn decision boundaries from labelled traffic. For tabular data, tree ensembles remain hard to beat: Grinsztajn et al. (2022) show that gradient-boosted and random forest models outperform deep networks on typical tabular benchmarks, which makes them mandatory baselines for flow-record classification. Transformers (Vaswani et al., 2017) model long-range dependencies with self-attention and have been applied to intrusion detection (Wu et al., 2022; Kheddar, 2024). Graph neural networks model communicating hosts as nodes and flows as edges (Kipf and Welling, 2017; Hamilton et al., 2017; Velickovic et al., 2018); flow-level variants such as E-GraphSAGE classify edges rather than nodes, which matters when node labels are scarce. UGRansome (Nkongolo et al., 2021) provides 149,043 labelled ransomware-related records across 17 families with three behaviour classes. Subsequent work on the dataset reports high accuracies with tree and hybrid models, which motivates checking how much of that performance is evaluation design.

## 3. Materials and Methods

### 3.1 Dataset

UGRansome was downloaded from Kaggle (nkongolo/ugransome-dataset, accessed 12 December 2026). It contains 149,043 records and 14 attributes with no missing values: Time, Protcol, Flag, Family, Clusters, SeddAddress, ExpAddress, BTC, USD, Netflow_Bytes, IPaddress, Threats, Port and the target Prediction with classes A (anomalous, 42,561 records, 28.6%), S (signature, 66,380, 44.5%) and SS (synthetic signature, 40,102, 26.9%). There is no benign class: the task is classification of already-flagged records by behaviour type, not detection of ransomware in normal traffic, and claims are scoped accordingly. Only six distinct sender addresses and seven receiver addresses occur.

### 3.2 Features

Following the original design, the feature matrix has 27 columns: six numeric (Time, Clusters, BTC, USD, Netflow_Bytes, Port) and one-hot Protocol (3), Flag (9) and Threats (9). Family, addresses and IPaddress are excluded from features; Family and SeddAddress define grouped splits. Unlike the original study, numeric columns are standardised using training-set statistics only. The full feature list is in the appendix.

### 3.3 Evaluation designs

Four designs are compared. (1) Random window split (original): 20-record windows with stride 5 are built over the whole file (29,805 windows) and split randomly 80:20 stratified. Overlapping windows share up to 15 records, so training and test windows can contain the same records: this design leaks. (2) Random record split: records split 80:20 stratified, single-record models. (3) Order split: the first 80% of records train, the last 20% test, with a 20-record purge gap; windows are built inside each part, so no record appears on both sides. File order is used because the Time column is not monotonic (range -10 to 96); this is a limitation discussed in Section 5. (4) Grouped splits: leave-one-sender-out over the six senders and leave-one-family-out over the five largest families, testing generalisation to unseen hosts and unseen ransomware families.

### 3.4 Models

Majority-class baseline; logistic regression; Random Forest (300 trees, balanced subsample weights); XGBoost (400 trees, depth 8); MLP on single records; LSTM (hidden 64) and Transformer (d_model 64, 2 layers, 4 heads, learnable positional embedding, flatten or mean pooling) on 20-record windows; and a fair hybrid combining the same 27-feature Transformer branch with a two-layer GCN over the 13-node address graph, where each window takes the embedding of its last record's sender. Neural models use Adam (learning rate 1e-3), class-weighted cross-entropy, batch size 64, 10 epochs. Headline neural results are means over three seeds. Metrics are accuracy, macro and weighted F1, per-class precision/recall/F1 and confusion matrices; macro F1 is primary under class imbalance.

## 4. Results

### 4.1 Dataset diagnostics

Adjacent records share a label 99.5% of the time, a family 99.8% and a sender 99.7%; the file contains only 798 label runs (mean length 187 records). Consequently 90.8% of 20-record windows are label-pure and mean window label purity is 95.7%. Windows in file order are therefore mostly homogeneous blocks, not interleaved host behaviour. There are 108,688 duplicate feature rows. These properties make random splits easy and inflate window-model scores.

### 4.2 Split design changes the headline

Under the original random window split, the scaled Transformer reaches 97.1% ± 0.2 accuracy (macro F1 0.971), far above the 82% reported without scaling and above the 44.5% majority baseline. The LSTM reaches 97.2%. Under the leakage-free order split, the Transformer falls to 90.8% ± 0.5 (macro F1 0.913) and the LSTM to 94.5%. A gap of about six points is therefore attributable to split leakage and distribution shift along the file, not to model quality (Figure 1).

### 4.3 Baselines beat the neural models

On single records, Random Forest scores 97.7% (random split) and 95.7% (order split); XGBoost 97.6% and 93.0%; logistic regression 84.4% and 81.7%. A single-record MLP scores 96.7% (random) and 90.0% (order), close to the windowed Transformer on the order split (90.8%). Window ablation on the order split gives 90.0% (window 1, MLP), 93.2% (window 5) and 94.4% (window 20, mean pooling), so longer windows help somewhat, but most signal is per-record and tree ensembles extract it best, consistent with Grinsztajn et al. (2022).

### 4.4 Grouped generalisation

Leave-one-sender-out Random Forest accuracy ranges from 67.7% to 100% across senders (macro F1 0.639 to 1.000), showing that performance depends heavily on which host is held out; one sender is single-class and cannot be evaluated. Leave-one-family-out accuracy ranges from 92.2% (SamSam) to 99.7% (WannaCry). Family generalisation looks strong, but with only six senders the host-generalisation estimate is fragile, and neither grouped result supports zero-day claims beyond this dataset's construction.

### 4.5 Feature ablation

Random Forest accuracy under the random record split: all 27 features 97.7%; numeric only 97.9%; one-hot only 83.7%; without Threats 97.9%; without Flag 97.7%; without BTC/USD 97.2%; without Clusters 97.7% (Figure 2). The six numeric columns carry nearly all the signal, which also explains the original hybrid collapse: it received only those six columns, unscaled, while the Transformer received all 27. Scaling, not architecture, was the decisive difference.

### 4.6 Graph models, fairly compared

The address graph has 13 nodes. Majority-vote node labelling is meaningless here: sender label distributions are mixed (for example the largest sender is 54.7% S, 27.2% SS, 18.0% A), so a GCN-only node classifier has almost nothing to learn, as originally found. But hybrid supervision comes from window labels, not node labels, so node-label scarcity cannot explain hybrid collapse. Given the same 27 features, the fair hybrid scores 91.2% ± 0.3 on the order split (macro F1 0.917), slightly above the Transformer (90.8%). With six senders, however, the graph branch can only encode sender identity, so this is not evidence that relational learning helps in general; it shows the original comparison was uncontrolled.

## 5. Discussion

The three original results each had a mundane cause: 82% reflected unscaled numerics, hybrid collapse reflected feature starvation plus unscaled inputs, and GCN failure reflected a 13-node graph with mixed node labels. Under corrected evaluation the ranking also changes: tree ensembles on single records beat sequence models, and the honest Transformer number is about 91%, not 82% or 97%. For practitioners, the lessons are to scale numeric inputs, split before windowing, purge boundary records, always run tree baselines on flow records, and report grouped splits before claiming generalisation. For UGRansome specifically, label-blocked file order, duplicate feature vectors and six senders limit what any model comparison can prove; results should be read as behaviour classification of flagged records, not ransomware detection.

Limitations: file order is a proxy for time because the Time column is not monotonic; grouped estimates rest on six senders; a single dataset is used; hyperparameters were fixed rather than searched; and no benign traffic is present, so false-alarm rates cannot be estimated.

## 6. Conclusion and Future Work

Evaluation design, not architecture, drove the headline results in this case study. Leakage-free splitting costs about six accuracy points, scaling gains about fifteen, and a Random Forest beats every neural model. Future work should evaluate on datasets with benign traffic and many hosts, use edge-level graph models such as E-GraphSAGE, test streaming inference and drift, and pre-register split designs. Code and results are released with this paper.

## Declarations

Data availability: UGRansome is publicly available on Kaggle (Nkongolo et al., 2021). Code and results accompany this paper in the project repository.
Funding: This research received no external funding.
Conflict of interest: The authors declare no conflict of interest.
Author contributions: [to be completed]

## Appendix: features and hyperparameters

Features (27): Time, Clusters, BTC, USD, Netflow_Bytes, Port, Protcol=ICMP, Protcol=TCP, Protcol=UDP, Flag=A, Flag=AF, Flag=AP, Flag=APRSF, Flag=APS, Flag=APSF, Flag=ARF, Flag=ASF, Flag=R, Threats=Blacklist, Threats=Bonet, Threats=DoS, Threats=NerisBonet, Threats=Port Scanning, Threats=SSH, Threats=Scan, Threats=Spam, Threats=UDP Scan.
Transformer: d_model 64, 2 encoder layers, 4 heads, feed-forward 128, dropout 0.3, learnable positional embedding, head Linear(128)-ReLU-Dropout(0.3)-Linear(3). LSTM: hidden 64, same head. MLP: 128-128 hidden units, dropout 0.3. Hybrid: Transformer branch with mean pooling plus GCN 4-32-64 over sender node features (mean BTC, USD, Netflow_Bytes, Port from training records). Training: Adam lr 1e-3, batch 64, 10 epochs, class-weighted cross-entropy, seeds 0-2 for headline results. Random Forest: 300 trees, balanced subsample. XGBoost: 400 trees, depth 8, lr 0.08, subsample 0.9, colsample 0.9, histogram method.

## References

Arp, D. et al. (2022) 'Dos and don'ts of machine learning in computer security', USENIX Security Symposium.
Grinsztajn, L., Oyallon, E. and Varoquaux, G. (2022) 'Why do tree-based models still outperform deep learning on typical tabular data?', NeurIPS Datasets and Benchmarks.
Hamilton, W.L., Ying, R. and Leskovec, J. (2017) 'Inductive representation learning on large graphs', NeurIPS.
Kheddar, H. (2024) 'Transformers and large language models for efficient intrusion detection systems: a comprehensive survey', arXiv:2408.07583.
Kipf, T.N. and Welling, M. (2017) 'Semi-supervised classification with graph convolutional networks', ICLR.
Nkongolo, M., van Deventer, J.P. and Kasongo, S.M. (2021) 'UGRansome1819: a novel dataset for anomaly detection and zero-day threats', Information, 12(10), p. 446.
Vaswani, A. et al. (2017) 'Attention is all you need', NeurIPS.
Velickovic, P. et al. (2018) 'Graph attention networks', ICLR.
Wu, Z. et al. (2022) 'RTIDS: a robust transformer-based approach for intrusion detection system', IEEE Access, 10, pp. 64375-64387.
[Remaining references from the original manuscript to be retained after verification; weak and irrelevant sources removed.]
