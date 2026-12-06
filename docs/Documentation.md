# Explainable DoH Tunneling Detection and Feature Reduction

COMP466 / ISE466 — Introduction to Machine Learning, Fall 2026  
Author: Fatih Berat Bakırtaş, 20230205013

## 1. Overview and Repository Structure

This project studies binary classification of encrypted DNS-over-HTTPS traffic into benign browsing and DNS tunneling using flow-level packet-length, byte-rate, and timing statistics. Models are trained and validated on Layer 2 DoH traffic from CIRA-CIC-DoHBrw-2020, totaling 269,643 flows, and then tested on held-out `iodine` traffic as well as two external datasets: 10,000 benign DoH flows from `XAKK/DoH-dataset` collected in 2022 and 1,008 delayed tunnel flows from `Caudron DNScat2` collected in 2023.

The code is organized both as a 9-step batch pipeline in `src/` and as a single self-contained notebook, `Explainable_DoH_Tunneling_Detection.ipynb`. Section comments inside the notebook such as `# === [2.1] ... ===` correspond directly to the numbered subsections below.

| Script | Notebook Cell | Section | Role | Main Outputs |
| :--- | :--- | :--- | :--- | :--- |
| `01 prepare_data.py` | Cell 1 | 2.1 | Reads CIRA ZIP archives in memory and checks `DoH=True` row counts against UNB Layer 2 reference files. | `01_capture_envanteri/*.csv` |
| `02 make_splits.py` | Cell 1 | 2.2 | Splits known sources ~60/20/20 by capture file and holds out all `iodine` captures for unseen testing. | `02_capture_split/*.csv` |
| `03 train_baseline.py` | Cell 2 | 3.1–3.3 | Checks preprocessing, L2 logistic loss via `scipy.optimize.minimize`, and `<= 1%` validation FPR thresholding. | `03_egitim_hatti/*` |
| `04 train_sklearn.py` | Cells 1–2 | 2.1, 3.3 | Shared 29-feature schema, ZIP loader, threshold evaluator, and baseline `scikit-learn` models. | `04_sklearn/*` |
| `05 deney.py` | Cell 3 | 4.1 | Runs the 46-configuration first pass: 1 Dummy baseline plus 3 model families x 3 weightings x 5 feature counts. | `05_model_karsilastirma/*` |
| `06 tum_model_test.py` | Cell 3 | 4.1 | Reloads saved validation cutoffs and SHAP rankings, verifies validation TP/FP counts, and scores CIRA test splits. | `06_iodine_test/*.csv` |
| `07 hata_analizi.py` | Cells 3, 6 | 7.1 | Computes test F1, Average Precision, runtime speed, capture-level FP counts, median/IQR error profiles, and LR/RF error overlap. | `07_hata_analizi/*` |
| `08 dis_test.py` | Cell 4 | 5.1–5.2 | Extracts 29 `DoHLyzer` features from `XAKK` JSON packet lists, loads `Caudron DNScat2`, and runs external tests. | `08_dis_test/*` |
| `09 temiz_deney.py` | Cells 5–6 | 6.1–6.4 | Drops `PacketLengthMode` and `PacketLengthMedian`, replaces `-1` and `-10` error codes with `NaN`, and reruns all 46 configurations. | `09_temiz_egitim/*` |

---

## 2. Data Ingestion and Capture-Grouped Splitting

### 2.1 Feature Schema and In-Memory ZIP Reading

Raw CIRA CSV files have 35 columns: 5 session identifiers, 29 numeric `DoHLyzer` flow statistics, and the `DoH` boolean column. Because UNB generated class labels from fixed lab IP pairs, keeping `SourceIP`, `DestinationIP`, `SourcePort`, `DestinationPort`, or `TimeStamp` lets a classifier memorize the lab setup. All experiments drop those 5 columns and keep only the 29 numeric features:

- Flow volume and rates: `Duration`, `FlowBytesSent`, `FlowSentRate`, `FlowBytesReceived`, `FlowReceivedRate`
- `PacketLength*`: `Variance`, `StandardDeviation`, `Mean`, `Median`, `Mode`, `SkewFromMedian`, `SkewFromMode`, `CoefficientofVariation`
- `PacketTime*`: the same 8 summary statistics computed on relative timestamps `t - t[0]`
- `ResponseTimeTime*`: the same 8 summary statistics computed on paired request-to-response intervals

```python
FEATURES = ["Duration", "FlowBytesSent", "FlowSentRate", "FlowBytesReceived", "FlowReceivedRate"]
for _family in ("PacketLength", "PacketTime", "ResponseTimeTime"):
    FEATURES.extend(_family + _stat for _stat in (
        "Variance", "StandardDeviation", "Mean", "Median",
        "Mode", "SkewFromMedian", "SkewFromMode", "CoefficientofVariation",
    ))  # 5 + 3 * 8 = 29 numeric features
```

`prepare_data.py` and `load_cira_dev_splits` stream `CSVs/<Source>/Separate/*.csv` directly from `BenignDoH-NonDoH-CSVs.zip` and `MaliciousDoH-CSVs.zip` in memory. Benign captures from `Chrome` and `Firefox` receive label `0`, while `dns2tcp`, `dnscat2`, and `iodine` receive label `1`. Filtering to `DoH == "true"` gives 19,807 benign flows and 249,836 tunnel flows across 13,378 active captures, matching UNB's official Layer 2 reference files in `Total_CSVs.zip` with zero row difference.

### 2.2 Capture-Grouped Allocation and `iodine` Holdout

`DoHLyzer` cuts long connections into consecutive 120-second flow windows. A random row-level split places adjacent windows from the same session into both training and test sets. To avoid session overlap, `make_splits.py` and `allocate_captures` split the dataset by `capture_id` file:

1. Every `iodine` capture is assigned to `test_unseen`. `load_cira_dev_splits` raises a `ValueError` if any `iodine` file is requested during training or validation.
2. Captures for `Chrome`, `Firefox`, `dns2tcp`, and `dnscat2` are sorted from largest to smallest flow count and assigned greedily as whole files toward 60% `train`, 20% `validation`, and 20% `test_known`:

```python
SPLIT_TARGET = {"train": 0.60, "validation": 0.20, "test_known": 0.20}

def allocate_captures(captures):
    remaining = dict(SPLIT_TARGET)
    total = sum(int(row["doh_true"]) for row in captures)
    ordered = sorted(captures, key=lambda row: (-int(row["doh_true"]), row["capture_id"]))
    for index, row in enumerate(ordered):
        empty = [s for s in SPLIT_TARGET if remaining[s] == SPLIT_TARGET[s]]
        choices = empty if len(ordered) - index == len(empty) else SPLIT_TARGET
        split = max(choices, key=remaining.__getitem__)
        remaining[split] -= int(row["doh_true"]) / total
        yield dict(row, split=split)
```

The `empty` check guarantees that every split receives at least one file even when a source has very few recordings. Firefox has 16,273 flows across only 6 capture files, which are split into 3 training, 1 validation, and 2 test files.

| Split | Chrome | Firefox | dns2tcp | dnscat2 | iodine | Benign Total | Tunnel Total | All Flows |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 2,120 | 10,042 | 100,493 | 21,462 | 0 | 12,162 | 121,955 | 134,117 |
| `validation` | 706 | 2,700 | 33,499 | 7,154 | 0 | 3,406 | 40,653 | 44,059 |
| `test_known` | 708 | 3,531 | 33,494 | 7,154 | 0 | 4,239 | 40,648 | 44,887 |
| `test_unseen` | 0 | 0 | 0 | 0 | 46,580 | 0 | 46,580 | 46,580 |
| Total | 3,534 | 16,273 | 167,486 | 35,770 | 46,580 | 19,807 | 249,836 | 269,643 |

---

## 3. Preprocessing, Sample Weighting, and Threshold Selection

### 3.1 Train-Only Imputation and Feature Scaling

Feature medians are computed on `train` only with `np.nanmedian` and used to fill missing entries in `train`, `validation`, CIRA test splits, and both external datasets. `StandardScaler` is also fit on `train` alone and applied only to `LogisticRegression`, since L2 regularization depends on feature scale. Tree ensembles split on single-feature ordering thresholds and are trained on unscaled imputed values.

Before running the full grid, `src/train_baseline.py` implemented L2-regularized binary cross-entropy with `C = 1.0` and an unpenalized intercept in SciPy using `L-BFGS-B` to verify that the data loader, scaling, and cutoff logic matched `scikit-learn`.

### 3.2 Sample Weighting Modes

CIRA Layer 2 is 92.7% tunnel traffic overall and 90.9% tunnel traffic in `train`, with roughly 4.7 times more `dns2tcp` flows than `dnscat2`. Each model family is trained under three weighting schemes:

```python
def compute_sample_weights(y_train, train_meta):
    n = len(y_train)
    w_natural = np.ones(n, dtype=float)
    w_class = n / (2.0 * np.bincount(y_train)[y_train])

    w_class_source = w_class.copy()
    for _, source, label, start, stop in train_meta:
        n_sources = len({g[1] for g in train_meta if g[2] == label})
        n_source = sum(g[4] - g[3] for g in train_meta if g[1] == source)
        w_class_source[start:stop] = n / (2.0 * n_sources * n_source)

    return {"natural": w_natural, "class": w_class, "class_source": w_class_source}
```

- `natural`: uniform weight `1.0` per flow.
- `class`: equal total weight for the benign and tunnel classes, 50% each.
- `class_source`: equal total weight for each training traffic source, 25% each across `Chrome`, `Firefox`, `dns2tcp`, and `dnscat2`.

### 3.3 Validation Threshold Selection at `<= 1%` FPR

Because tunnel flows outnumber benign flows by more than 10 to 1 in CIRA, a trivial constant predictor achieves `Average Precision = 0.9166` on the `iodine` test mix while catching 0% of tunnels at low false-alarm rates. Rather than using a default `0.50` cutoff, each model sets its decision threshold on `validation` benign probabilities to allow at most 1% false positives:

```python
def evaluate_at_strict_fpr(name, scores, y_true, target_fpr=0.01):
    normal = np.sort(scores[y_true == 0])[::-1]
    budget = int(len(normal) * target_fpr)  # 34 of 3,406 benign flows
    cutoff = float(normal[budget])
    alarm = scores > cutoff
```

Strict inequality `scores > cutoff` is used instead of `>=` because decision trees assign identical leaf probabilities to many flows at once; if dozens of benign validation flows tie at `normal[34]`, using `>=` would push the validation false-positive rate above 1%.

---

## 4. Model Grid, SHAP Feature Pruning, and First-Pass Results

### 4.1 46-Configuration Grid and SHAP Ranking

Each pass evaluates 46 configurations:
- 1 prior baseline: `DummyClassifier` with `strategy="prior"` on natural weights and all features
- 3 model families x 3 weightings x 5 feature subset sizes = 45 configurations:
  - `LogisticRegression` with `C=1.0`, `solver="lbfgs"`, `max_iter=1000`
  - `RandomForestClassifier` with `n_estimators=150`, `max_depth=16`, `min_samples_leaf=5`, `random_state=42`
  - `ExtraTreesClassifier` with the same tree hyperparameters

For each full-feature model, SHAP values are computed on a fixed random subset of 256 training flows seeded with `42`:

```python
def compute_shap_ranking(model_name, fitted_model, x_train_mat, feature_names, sample_idx=SHAP_SAMPLE_IDX):
    sub = x_train_mat[sample_idx]
    if model_name == "logistic":
        values = shap.LinearExplainer(fitted_model, sub)(sub).values
    else:
        values = shap.TreeExplainer(fitted_model)(sub).values[:, :, 1]
    importance = np.abs(values).mean(axis=0)
    order = np.argsort(-importance, kind="stable")
```

Features are ordered by mean `|SHAP|` on those 256 training rows, and each model/weighting pair is retrained from scratch on its top `20, 15, 10`, and `5` features with a newly locked validation cutoff.

### 4.2 First-Pass Results on 29 Features

| Model | Feats | Val Recall | Known Recall | iodine Recall | iodine F1 | CIRA Benign FPR | Chrome FPR | Firefox FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy/natural/29` | 29 | 0.00% | 0.00% | 0.00% | 0.0000 | 0.00% | 0.00% | 0.00% |
| `logistic/class_source/29` | 29 | 24.98% | 23.70% | 60.59% | 0.7518 | 6.46% | 1.55% | 7.45% |
| `logistic/class_source/5` | 5 | 6.57% | 5.52% | 9.95% | 0.1785 | 16.73% | 0.14% | 20.05% |
| `random_forest/class_source/29` | 29 | 99.93% | 99.95% | 99.43% | 0.9942 | 6.46% | 0.42% | 7.67% |
| `random_forest/class_source/5` | 5 | 100.00% | 100.00% | 99.91% | 0.9981 | 3.26% | 0.99% | 3.71% |
| `random_forest/class/5` | 5 | 99.96% | 99.97% | 91.86% | 0.9575 | 0.21% | 0.00% | 0.25% |
| `extra_trees/natural/15` | 15 | 98.59% | 98.69% | 85.14% | 0.9194 | 0.78% | 0.00% | 0.93% |

Reaching `99.91%` recall on unseen `iodine` with only 5 features motivated checking the SHAP rankings and testing on external captures.

---

## 5. External Datasets and Packet-Length Offset Check

### 5.1 External Feature Extraction

Two outside datasets were evaluated only at test time so the models could not learn collection-year or resolver differences during training:

1. `XAKK/DoH-dataset`, benign DoH from 2022: Chrome 97 + Selenium visits across 1,000 domains via AliDNS. Each JSON file records packet lengths in `ps_list`, timestamps in `ts_list`, and packet directions in `direction_list`, where `0` is outgoing and `1` is incoming. `extract_xakk_json_flow` reads the first 10 JSON files per domain for 10,000 flows total and computes the 29 `DoHLyzer` features:

```python
def compute_family_stats(arr):
    mean, median = float(np.mean(arr)), float(np.median(arr))
    var = float(np.var(arr, ddof=0))
    std = float(np.sqrt(var))
    vals, cnts = np.unique(arr, return_counts=True)
    mode = float(vals[int(np.argmax(cnts))])
    skew_med = 3.0 * (mean - median) / std if std > 1e-12 else 0.0
    skew_mode = (mean - mode) / std if std > 1e-12 else 0.0
    cov = std / mean if abs(mean) > 1e-12 else 0.0
    return [var, std, mean, median, mode, skew_med, skew_mode, cov]
```

For `ResponseTimeTime*`, each outgoing packet `d == 0` is paired with the next incoming packet `d == 1` to record `t - last_req_ts`, after which `last_req_ts` is reset to `None`. Extracted rows are cached in `sonuclar/08_dis_test/doh_dataset_main_10k_features.csv`.

2. `Caudron DNScat2`, delayed tunnel DoH from 2023: 1,008 `DoH=True` flows across 500–1000 ms beacon delays, already formatted in the 29-column `DoHLyzer` CSV layout.

### 5.2 +2-Byte Packet-Length Offset in CIRA

In Pass 1, `PacketLengthMode` had a mean `|SHAP|` of `0.214` on `random_forest/class_source/29`, almost four times the second-ranked feature `PacketLengthMedian` at `0.056`. At the same time, the 5-feature models dropped to `0.00%–0.10%` recall on `Caudron DNScat2`. Tabulating `PacketLengthMode` across sources showed a consistent 2-byte offset inside CIRA:

| Dataset / Source | Flows | Mode in `{54, 60, 66}` B | Mode in `{56, 62, 68}` B | Most Frequent Mode |
| :--- | ---: | ---: | ---: | :--- |
| CIRA Chrome, benign | 708 | 71.3% | 0.0% | 54 B |
| CIRA Firefox, benign | 3,531 | 74.0% | 0.0% | 66 B |
| CIRA `dns2tcp`, tunnel | 33,494 | 0.0% | 95.7% | 68 B |
| CIRA `dnscat2`, tunnel | 7,154 | 0.0% | 100.0% | 68 B |
| CIRA `iodine`, unseen tunnel | 46,580 | 0.0% | 97.6% | 68 B |
| `XAKK/DoH-dataset`, benign 2022 | 10,000 | 100.0% | 0.0% | 66 B |
| `Caudron DNScat2`, tunnel 2023 | 1,008 | 100.0% | 0.0% | 66 B |

On standard 14-byte Ethernet, bare TCP ACK frames with or without TCP timestamps measure 54, 60, or 66 bytes. Shifting those exact modes to 56, 62, and 68 bytes across all three CIRA tunnel tools matches a 16-byte link-layer header such as Linux cooked capture `tcpdump -i any` vs. 14-byte Ethernet on benign captures, although confirming the exact encapsulation header would require inspecting UNB's raw `.pcap` files directly.

A 1-feature `RandomForestClassifier` trained on `PacketLengthMode` alone reached `100.00%` validation recall, `0.17%` CIRA test FPR, and `100.00%` `iodine` recall, while scoring `0.00%` recall on `Caudron DNScat2`. Because `iodine` shared the same +2-byte shift as `dns2tcp` and `dnscat2`, holding out `iodine` inside CIRA did not catch this issue on its own.

---

## 6. Second Pass: Feature Cleanup, Sentinel Handling, and Results

### 6.1 Removing `Mode`/`Median` and Sanitizing `-1` and `-10` Sentinels

In `src/temiz_deney.py` and Cell 5, two data-cleaning steps were applied before rerunning all 46 configurations:

1. `PacketLengthMode` and `PacketLengthMedian` were dropped from every split, reducing the schema from 29 to 27 features. Both quantile features separated the +2-byte offset directly; `PacketLengthMedian` alone still reached `91.2%` validation recall.
2. Undocumented `DoHLyzer` error codes — negative values such as `-1` in non-negative rate/response columns and exact `-10.0` values in `*Skew*` columns when `std == 0` — were replaced with `np.nan` across 10,433 cells in `train` and imputed from `train` medians only:

```python
DROPPED_LEAK_FEATURES = {"PacketLengthMode", "PacketLengthMedian"}
CLEAN_INDICES = [i for i, f in enumerate(FEATURES) if f not in DROPPED_LEAK_FEATURES]
CLEAN_FEATURES = [FEATURES[i] for i in CLEAN_INDICES]  # 27 features
SKEW_MASK = np.array(["Skew" in f for f in CLEAN_FEATURES], dtype=bool)

def sanitize_sentinels(matrix_29):
    mat = np.asarray(matrix_29[:, CLEAN_INDICES], dtype=float).copy()
    mat[~np.isfinite(mat)] = np.nan
    for j, is_skew in enumerate(SKEW_MASK):
        if is_skew:
            mat[mat[:, j] == -10.0, j] = np.nan
        else:
            mat[mat[:, j] < 0.0, j] = np.nan
    return mat
```

Among the remaining packet-length features, `PacketLengthVariance`, `PacketLengthStandardDeviation`, `PacketLengthSkewFromMedian`, and `PacketLengthSkewFromMode` are invariant to adding a constant 2 bytes per packet, as are all 16 `PacketTime*` and `ResponseTimeTime*` features. By contrast, `PacketLengthMean` shifts by `+2`, `PacketLengthCoefficientofVariation` changes from `sigma / mu` to `sigma / (mu + 2)`, and aggregate byte and rate columns add 2 bytes per packet. Testing `PacketLengthMean` alone gives `0.00%` validation recall at 1% FPR, though combinations of features in a tree model can still retain minor sensitivity to header size. Removing header effects completely would require re-extracting flows from raw PCAPs after stripping link-layer headers.

### 6.2 Second-Pass Benchmark Results

In the 27-feature pass, `random_forest/class/27` achieved the highest validation recall at `99.08%` under the `<= 1%` validation FPR rule:

| Model | Feats | Val Recall | Known Recall | iodine Recall | iodine F1 | CIRA FPR | XAKK FPR | Caudron Recall | XAKK+Caudron AP | Fit s | Flows/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy/natural/27` | 27 | 0.00% | 0.00% | 0.00% | 0.0000 | 0.00% | 0.00% | 0.00% | 0.0916 | 0.04 | 3.98M |
| `logistic/class_source/27` | 27 | 23.20% | 22.30% | 46.20% | 0.6302 | 4.51% | 0.01% | 0.00% | 0.1514 | 2.45 | 6.21M |
| `extra_trees/class_source/27` | 27 | 97.65% | 97.57% | 91.53% | 0.9518 | 8.89% | 0.00% | 9.23% | 0.9980 | 3.80 | 732k |
| `random_forest/natural/27` | 27 | 98.77% | 98.75% | 91.05% | 0.9493 | 8.47% | 0.00% | 7.04% | 0.9914 | 6.55 | 777k |
| `random_forest/class/5` | 5 | 94.78% | 94.92% | 56.91% | 0.7218 | 8.54% | 0.01% | 3.77% | 0.9861 | 5.87 | 346k |
| `random_forest/class/15` | 15 | 98.19% | 98.11% | 91.41% | 0.9519 | 7.01% | 0.00% | 10.52% | 1.0000 | 9.09 | 357k |
| `random_forest/class/20` | 20 | 98.66% | 98.64% | 92.89% | 0.9612 | 4.41% | 0.00% | 10.22% | 1.0000 | 11.38 | 347k |
| `random_forest/class/27` | 27 | 99.08% | 99.07% | 95.65% | 0.9737 | 9.04% | 0.00% | 99.80% | 1.0000 | 10.74 | 316k |

### 6.3 Probability Separation vs. Validation Cutoff

Both `random_forest/class/20` and `random_forest/class/27` reach `1.0000` Average Precision on the combined external benchmark, yet `Caudron` recall increases from `10.22%` at 20 features to `99.80%` at 27 features:

| Model | `XAKK` Max Score | `Caudron` 1st pct | `Caudron` Median | `Caudron` 90th pct | Validation Cutoff | `Caudron` Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_forest/class/20` | 0.4547 | 0.7047 | 0.7379 | 0.7859 | 0.7761 | 10.22% |
| `random_forest/class/27` | 0.4607 | 0.7289 | 0.7801 | 0.8083 | 0.7072 | 99.80% |

In both models, all 10,000 `XAKK` flows score at or below `0.461` while 99% of delayed `Caudron` flows sit between `0.705` and `0.937`. Expanding from 20 to 27 features restores 7 low-ranked features: `PacketTimeSkewFromMode` and 6 `ResponseTimeTime*` columns, namely `Std`, `Mean`, `CoV`, `Variance`, `Mode`, and `SkewFromMedian`. Keeping those 7 features nudges median `Caudron` probabilities up from `0.7379` to `0.7801` and lowers benign validation probabilities so the 1% validation FPR cutoff drops from `0.7761` to `0.7072`, below the `Caudron` score band.

### 6.4 Second-Pass SHAP Rankings and Feature Pruning

Top 10 features by mean `|SHAP|` on 256 training flows for `random_forest/class/27`:

| Rank | Feature | Mean `|SHAP|` |
| ---: | :--- | ---: |
| 1 | `PacketLengthVariance` | 0.0885 |
| 2 | `PacketLengthStandardDeviation` | 0.0881 |
| 3 | `PacketLengthMean` | 0.0823 |
| 4 | `Duration` | 0.0467 |
| 5 | `PacketLengthCoefficientofVariation` | 0.0388 |
| 6 | `FlowBytesSent` | 0.0339 |
| 7 | `PacketLengthSkewFromMode` | 0.0303 |
| 8 | `FlowBytesReceived` | 0.0285 |
| 9 | `PacketTimeVariance` | 0.0176 |
| 10 | `PacketTimeStandardDeviation` | 0.0153 |

With `PacketLengthMode` and `PacketLengthMedian` removed, SHAP attribution is distributed across packet-length spread, mean length, duration, and byte volume rather than concentrated on a single feature. Pruning to 5 features lowers unseen `iodine` recall to `56.91%`. Keeping 20 features drops `PacketTimeSkewFromMode` and 6 `ResponseTimeTime*` columns while cutting CIRA benign test FPR from `9.04%` to `4.41%` with `92.89%` `iodine` recall, but raises the validation cutoff above most delayed `Caudron` flows.

---

## 7. Error Analysis and Limitations

### 7.1 False Positives, False Negatives, and Model Overlap

At `cutoff = 0.7072`, `random_forest/class/27` produces 383 false positives across 4,239 CIRA benign test flows and 2,024 false negatives across 46,580 `iodine` flows:

| Feature | Benign TN, n=3,856 | Benign FP, n=383 | FP Shift, x IQR_TN | iodine FN, n=2,024 | iodine TP, n=44,556 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Duration`, s | 1.23 | 1.52 | +0.01 | 39.59 | 120.01 |
| `FlowBytesSent`, B | 1,700.5 | 1,053.0 | -0.24 | 14,424.0 | 46,653.0 |
| `FlowBytesReceived`, B | 2,652.5 | 6,121.0 | +0.65 | 13,249.5 | 47,278.5 |
| `PacketLengthStandardDeviation`, B | 107.04 | 811.24 | +8.16 | 80.40 | 116.66 |
| `PacketLengthMean`, B | 140.93 | 512.43 | +6.16 | 132.78 | 143.89 |

- False positives: 382 of the 383 CIRA false alarms occur in Firefox, mainly inside the long multi-tab recording `dump.1da2a3.csv`, whereas Chrome has 1 false positive out of 708 flows and `XAKK/DoH-dataset` has 0 out of 10,000. Flagged benign flows show much wider packet-length standard deviation, with median `811.2 B` compared with `107.0 B` on true negatives.
- False negatives: Missed `iodine` flows have shorter median duration at `39.6 s` vs. `120.0 s` and lower sent volume at `14.4 KB` vs. `46.7 KB`, making brief low-volume sessions harder to separate from normal browsing.
- Model overlap: Comparing Logistic Regression and Random Forest predictions in `model_failure_comparison.csv` shows largely separate benign false-alarm sets, sharing only 45 of 274 false positives in Pass 1, while RF's tunnel misses are a subset of LR's misses.

### 7.2 Methodological Limitations

1. Post-audit test reuse: Because the +2-byte offset was diagnosed after observing Pass 1 failure on `Caudron DNScat2`, Pass 2 test evaluation is not strictly independent of error diagnosis. Pass 2 kept the same 46-model grid and chose `random_forest/class/27` by validation recall alone, but any further changes would require fresh unseen captures.
2. Residual header dependence: Dropping `PacketLengthMode` and `PacketLengthMedian` removes the discrete +2-byte quantile split, yet `PacketLengthMean`, `PacketLengthCoefficientofVariation`, and byte-count columns still shift slightly with link-layer header length. Full removal requires re-extracting flows from raw PCAPs at the IP or TLS layer.
3. Validation FPR generalization: Having a single Firefox capture file in `validation` makes the empirical 1% threshold sensitive to session differences on unseen persistent multi-tab Firefox traffic, where CIRA benign test FPR reaches `9.04%`.
4. External dataset differences: `XAKK/DoH-dataset` has short page-load flows with median duration `1.35 s`, whereas `Caudron DNScat2` uses longer flow timeouts with median duration `614.5 s`. Although neither external dataset was used in training, matched benign and tunnel traffic recorded in the same environment with identical 120-second windows is needed to rule out setup differences.
5. Dependency versions: `requirements.txt` uses `>=` bounds so packages install across Python 3.11–3.14; the runs reported here used Python `3.14`, `numpy 2.4.4`, `scikit-learn 1.9.1`, `shap 0.54.1`, and `matplotlib 3.11.2`.

---

## References

1. M. MontazeriShatoori, L. Davidson, G. Kaur, and A. Habibi Lashkari, "Detection of DoH Tunnels using Time-series Classification of Encrypted Traffic," IEEE DASC/PiCom/CBDCom/CyberSciTech, 2020.
2. Canadian Institute for Cybersecurity, "CIRA-CIC-DoHBrw-2020 Dataset," University of New Brunswick. https://www.unb.ca/cic/datasets/dohbrw-2020.html
3. S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," NeurIPS, 2017. https://arxiv.org/abs/1705.07874
4. XAKK, "DoH-dataset: DNS-over-HTTPS Traffic Dataset," GitHub: `github.com/XAKK/DoH-dataset`, 2022.
5. Caudron, "Delayed DNScat2 DoH C2 Dataset," 2023.
