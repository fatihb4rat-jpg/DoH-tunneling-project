"""Adım 7: Tam test metrikleri (F1, AP, hız), SHAP görselleri ve FP/FN hata analizi."""
import csv
import html
from io import TextIOWrapper
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from train_sklearn import ARCHIVES, FEATURES, load_data, write_table


ROOT = Path(__file__).resolve().parents[1]
KEY_ANALYSIS_FEATURES = [
    "PacketLengthMode",
    "PacketLengthMedian",
    "PacketLengthMean",
    "PacketLengthStandardDeviation",
    "PacketLengthCoefficientofVariation",
    "Duration",
    "FlowBytesSent",
    "FlowBytesReceived",
    "FlowSentRate",
    "FlowReceivedRate",
    "PacketTimeMean",
    "PacketTimeMedian",
    "PacketTimeStandardDeviation",
    "PacketTimeCoefficientofVariation",
    "ResponseTimeTimeMean",
    "ResponseTimeTimeMedian",
    "ResponseTimeTimeStandardDeviation",
]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_test_data_with_captures(directory, manifest_path, median):
    entries = read_rows(manifest_path)
    test_x = {}
    test_captures = {}
    for filename, (_, sources) in ARCHIVES.items():
        with ZipFile(directory / filename) as archive:
            for source in sources:
                split = "test_unseen" if source == "iodine" else "test_known"
                rows_x = []
                rows_cap = []
                for row in entries:
                    if row["source"] != source or row["split"] != split:
                        continue
                    before = len(rows_x)
                    with TextIOWrapper(archive.open(row["capture_id"]), encoding="utf-8-sig", newline="") as stream:
                        for flow in csv.DictReader(stream):
                            if flow["DoH"].strip().lower() == "true":
                                rows_x.append([float(flow[k].strip() or "nan") for k in FEATURES])
                                rows_cap.append(row["capture_id"])
                    if len(rows_x) - before != int(row["doh_true"]):
                        raise ValueError(row["capture_id"])
                arr = np.asarray(rows_x, dtype=float)
                test_x[source] = np.where(np.isfinite(arr), arr, median)
                test_captures[source] = np.asarray(rows_cap, dtype=object)
    return test_x, test_captures


def binary_metrics(y_true, scores, cutoff):
    alarm = scores > cutoff
    tp = int(alarm[y_true == 1].sum())
    fn = int((~alarm[y_true == 1]).sum())
    fp = int(alarm[y_true == 0].sum())
    tn = int((~alarm[y_true == 0]).sum())
    positives = tp + fn
    negatives = fp + tn
    recall = tp / positives if positives else 0.0
    fpr = fp / negatives if negatives else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    ap = float(average_precision_score(y_true, scores))
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, recall=recall, fpr=fpr,
                precision=precision, f1=f1, average_precision=ap)


def summarize_feature_groups(model_tag, subset_name, x_raw, mask_err, mask_ok, err_label, ok_label,
                             x_ref=None, ref_label=""):
    rows = []
    n_err = int(mask_err.sum())
    n_ok = int(mask_ok.sum())
    if n_err == 0 or n_ok == 0:
        return rows
    for feat in KEY_ANALYSIS_FEATURES:
        idx = FEATURES.index(feat)
        vals_err = x_raw[mask_err, idx]
        vals_ok = x_raw[mask_ok, idx]
        med_err = float(np.median(vals_err))
        q25_err, q75_err = [float(v) for v in np.percentile(vals_err, [25, 75])]
        med_ok = float(np.median(vals_ok))
        q25_ok, q75_ok = [float(v) for v in np.percentile(vals_ok, [25, 75])]
        mean_err = float(np.mean(vals_err))
        mean_ok = float(np.mean(vals_ok))
        iqr_ok = q75_ok - q25_ok
        std_ok = float(np.std(vals_ok))
        denom = iqr_ok if iqr_ok > 1e-12 else (std_ok if std_ok > 1e-12 else 1.0)
        shift_iqr = (med_err - med_ok) / denom
        ratio = med_err / med_ok if abs(med_ok) > 1e-12 else float("nan")
        row = dict(
            model=model_tag,
            subset=subset_name,
            error_group=err_label,
            ok_group=ok_label,
            n_error=n_err,
            n_ok=n_ok,
            feature=feat,
            error_median=med_err,
            error_q25=q25_err,
            error_q75=q75_err,
            error_mean=mean_err,
            ok_median=med_ok,
            ok_q25=q25_ok,
            ok_q75=q75_ok,
            ok_mean=mean_ok,
            median_ratio=ratio,
            shift_in_ok_iqr=shift_iqr,
        )
        if x_ref is not None and len(x_ref) > 0:
            row["ref_group"] = ref_label
            row["ref_median"] = float(np.median(x_ref[:, idx]))
        rows.append(row)
    return rows


def plot_shap_charts(out, ranks, x_train, y_train, weights_cs, options):
    # 1) Top-15 mean |SHAP| bar chart for RF (class_source/29 and natural/29)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=False)
    for ax, tag, title in [
        (axes[0], "random_forest/class_source/29", "Random Forest (class + source weights)"),
        (axes[1], "random_forest/natural/29", "Random Forest (natural distribution)"),
    ]:
        rows = sorted(
            [r for r in ranks if r["model"] == tag],
            key=lambda r: int(r["rank"]),
        )[:15]
        feats = [r["feature"] for r in rows][::-1]
        vals = [float(r["mean_abs_shap"]) for r in rows][::-1]
        colors = ["#1f77b4" if i < 10 else "#d62728" for i in range(len(feats))]
        ax.barh(feats, vals, color=colors)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Mean |SHAP value| (256 train flows)")
        ax.grid(axis="x", alpha=0.3)
    axes[0].legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color="#d62728", label="Top 5 (selected)"),
            plt.Rectangle((0, 0), 1, 1, color="#1f77b4", label="Rank 6-15"),
        ],
        loc="lower right",
    )
    fig.suptitle("SHAP Feature Importance (Top 15 of 29 Flow Features)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "shap_importance_rf.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2) SHAP beeswarm plot showing push direction toward tunnel vs. benign
    sample_idx = np.random.default_rng(42).choice(len(x_train), min(256, len(x_train)), replace=False)
    rf_full = RandomForestClassifier(**options).fit(x_train, y_train, sample_weight=weights_cs)
    explainer = shap.TreeExplainer(rf_full)
    exp = explainer(x_train[sample_idx])
    exp_pos = shap.Explanation(
        values=exp.values[:, :, 1],
        base_values=exp.base_values[:, 1],
        data=x_train[sample_idx],
        feature_names=FEATURES,
    )
    plt.figure(figsize=(10, 6.5))
    shap.plots.beeswarm(exp_pos, max_display=15, show=False)
    plt.title("SHAP Beeswarm — Random Forest (class + source weights, Top 15)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out / "shap_beeswarm_rf.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_feature_reduction_tradeoff(out, full_metrics):
    ks = [5, 10, 15, 20, 29]
    series = [
        ("random_forest", "class_source", "RF (class+source)", "#d62728", "o"),
        ("random_forest", "class", "RF (class)", "#ff7f0e", "s"),
        ("random_forest", "natural", "RF (natural)", "#9467bd", "^"),
        ("extra_trees", "natural", "Extra Trees (natural)", "#2ca02c", "D"),
        ("logistic", "class_source", "Logistic (class+source)", "#1f77b4", "x"),
    ]
    lookup = {r["model"]: r for r in full_metrics}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for family, mode, label, color, marker in series:
        xs, rec, fpr, spd = [], [], [], []
        for k in ks:
            row = lookup[f"{family}/{mode}/{k}"]
            xs.append(k)
            rec.append(row["iodine_recall"] * 100)
            fpr.append(row["normal_fpr"] * 100)
            spd.append(row["fit_seconds"])
        axes[0].plot(xs, rec, marker=marker, color=color, label=label, linewidth=2)
        axes[1].plot(xs, fpr, marker=marker, color=color, label=label, linewidth=2)
        axes[2].plot(xs, spd, marker=marker, color=color, label=label, linewidth=2)

    axes[0].set_title("Unseen Tool (iodine) Recall vs. Features")
    axes[0].set_xlabel("Number of SHAP-selected features")
    axes[0].set_ylabel("iodine Recall (%)")
    axes[0].set_xticks(ks)
    axes[0].set_ylim(0, 105)
    axes[0].grid(alpha=0.3)

    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="1% FPR target")
    axes[1].set_title("Benign Test FPR vs. Features")
    axes[1].set_xlabel("Number of SHAP-selected features")
    axes[1].set_ylabel("Normal Test FPR (%)")
    axes[1].set_xticks(ks)
    axes[1].grid(alpha=0.3)

    axes[2].set_title("Training Time vs. Features")
    axes[2].set_xlabel("Number of SHAP-selected features")
    axes[2].set_ylabel("Fit Time (seconds)")
    axes[2].set_xticks(ks)
    axes[2].grid(alpha=0.3)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("SHAP Feature Reduction Trade-off on Held-Out Test Set", fontsize=13)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(out / "feature_reduction_tradeoff.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fp_fn_patterns(out, x_benign, x_iodine, rf_cs5_benign_alarm, rf_cs5_iodine_alarm, rf_c5_iodine_alarm):
    feats = [
        ("PacketLengthMode", "Packet Length Mode (bytes)", False),
        ("PacketLengthMedian", "Packet Length Median (bytes)", False),
        ("PacketLengthStandardDeviation", "Packet Length Std (bytes)", False),
        ("Duration", "Flow Duration (s, log1p)", True),
        ("FlowBytesSent", "Flow Bytes Sent (log1p)", True),
        ("PacketTimeCoefficientofVariation", "Packet Time CoV", False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    groups = [
        ("Benign TN\n(RF cs/5)", x_benign[~rf_cs5_benign_alarm]),
        ("Benign FP\n(RF cs/5)", x_benign[rf_cs5_benign_alarm]),
        ("iodine FN\n(RF cs/5)", x_iodine[~rf_cs5_iodine_alarm]),
        ("iodine FN\n(RF class/5)", x_iodine[~rf_c5_iodine_alarm]),
        ("iodine TP\n(RF cs/5)", x_iodine[rf_cs5_iodine_alarm]),
    ]
    colors = ["#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#1f77b4"]
    for ax, (feat, title, use_log) in zip(axes.flat, feats):
        idx = FEATURES.index(feat)
        data_series = []
        for _, mat in groups:
            vals = mat[:, idx]
            if use_log:
                vals = np.log1p(np.maximum(vals, 0.0))
            data_series.append(vals)
        bp = ax.boxplot(data_series, tick_labels=[g[0] for g in groups], showfliers=False, patch_artist=True)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        ax.set_title(title, fontsize=10.5)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Error Analysis: Flow Feature Distributions for Benign FPs and Missed iodine Tunnels (FNs)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "error_analysis_fp_fn.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_lr_vs_rf_comparison(out, full_metrics):
    lookup = {r["model"]: r for r in full_metrics}
    tags = [
        ("logistic/class_source/29", "LR (cs/29)"),
        ("logistic/class_source/5", "LR (cs/5)"),
        ("random_forest/class_source/29", "RF (cs/29)"),
        ("random_forest/class_source/5", "RF (cs/5, val pick)"),
        ("random_forest/class/5", "RF (class/5)"),
        ("extra_trees/natural/15", "ET (nat/15)"),
    ]
    sources = ["dns2tcp_recall", "dnscat2_recall", "iodine_recall", "chrome_fpr", "firefox_fpr"]
    source_labels = ["dns2tcp\nRecall", "dnscat2\nRecall", "iodine (unseen)\nRecall", "Chrome\nFPR", "Firefox\nFPR"]

    x = np.arange(len(sources))
    width = 0.13
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for i, (tag, label) in enumerate(tags):
        vals = [lookup[tag][s] * 100 for s in sources]
        ax.bar(x + (i - len(tags) / 2 + 0.5) * width, vals, width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(source_labels, fontsize=10)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Per-Tool Recall and Per-Browser FPR: Logistic Regression vs. Tree Ensembles (Test Set)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "model_comparison_lr_vs_rf.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def html_table(rows):
    if not rows:
        return "<p>Veri yok.</p>"
    cols = list(rows[0].keys())
    head = "<tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols) + "</tr>"
    body = []
    for r in rows:
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                s = "NaN" if not np.isfinite(v) else f"{v:.6g}"
            else:
                s = str(v)
            cells.append(f"<td>{html.escape(s)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead>{head}</thead><tbody>{''.join(body)}</tbody></table>"


def build_html_report(out, full_metrics, fp_caps, fp_profile, fn_profile, overlap_rows):
    lookup = {r["model"]: r for r in full_metrics}
    rf_cs5 = lookup["random_forest/class_source/5"]
    rf_c5 = lookup["random_forest/class/5"]
    lr_cs29 = lookup["logistic/class_source/29"]
    lr_cs5 = lookup["logistic/class_source/5"]

    key_tags = [
        "dummy/natural/29",
        "logistic/natural/29",
        "logistic/class_source/29",
        "logistic/class_source/20",
        "logistic/class_source/5",
        "random_forest/natural/29",
        "random_forest/natural/5",
        "random_forest/class_source/29",
        "random_forest/class_source/5",
        "random_forest/class/5",
        "extra_trees/natural/15",
        "extra_trees/class/10",
    ]
    key_summary = [
        dict(
            model=t,
            iodine_recall=lookup[t]["iodine_recall"],
            iodine_f1=lookup[t]["iodine_f1"],
            iodine_ap=lookup[t]["iodine_ap"],
            known_recall=lookup[t]["known_recall"],
            normal_fpr=lookup[t]["normal_fpr"],
            chrome_fpr=lookup[t]["chrome_fpr"],
            firefox_fpr=lookup[t]["firefox_fpr"],
            fit_seconds=lookup[t]["fit_seconds"],
            predict_seconds=lookup[t]["predict_seconds"],
            flows_per_sec=lookup[t]["flows_per_sec"],
        )
        for t in key_tags
    ]

    fp_top_rf = [r for r in fp_profile if r["model"] == "random_forest/class_source/5"]
    fn_top_rf_cs5 = [r for r in fn_profile if r["model"] == "random_forest/class_source/5" and r["subset"] == "iodine"]
    fn_top_rf_c5 = [r for r in fn_profile if r["model"] == "random_forest/class/5" and r["subset"] == "iodine"]
    fp_caps_rf = [r for r in fp_caps if r["model"] == "random_forest/class_source/5"]

    doc = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>Adım 07 — Tam Test Metrikleri ve Hata Analizi</title>
<style>
  body {{ font-family: Segoe UI, Arial, sans-serif; margin: 24px; color: #1a1a1a; line-height: 1.5; }}
  h1, h2, h3 {{ color: #10375c; }}
  .summary-box {{ background: #f4f7fa; border-left: 4px solid #10375c; padding: 14px 18px; margin: 16px 0; }}
  img {{ max-width: 100%; height: auto; border: 1px solid #ddd; margin: 12px 0; }}
  table {{ border-collapse: collapse; font-size: 13px; margin: 12px 0 24px 0; width: 100%; }}
  th, td {{ border: 1px solid #ccc; padding: 5px 8px; text-align: left; }}
  th {{ background: #eef3f8; }}
  tr:nth-child(even) {{ background: #fafafa; }}
</style>
</head>
<body>
<h1>DoH Tünelleme Tespiti — Adım 07: Tam Test Metrikleri, SHAP Görselleri ve Hata Analizi</h1>

<div class="summary-box">
  <h3>Temel Bulgular</h3>
  <ul>
    <li><b>Doğrulama seçimi (random_forest/class_source/5):</b> Görülmemiş <code>iodine</code> testinde
      <b>Recall = {rf_cs5['iodine_recall']*100:.2f}%</b>, <b>F1 = {rf_cs5['iodine_f1']:.4f}</b>,
      <b>AP = {rf_cs5['iodine_ap']:.4f}</b>, <b>FPR = {rf_cs5['normal_fpr']*100:.2f}%</b> ({rf_cs5['normal_fp']}/4.239 normal akış).
      Bilinen araçlarda <b>Recall = {rf_cs5['known_recall']*100:.2f}%</b> (dns2tcp &amp; dnscat2 %100).
      Eğitim süresi 29 özellikten 5 özelliğe inince {lookup['random_forest/class_source/29']['fit_seconds']:.2f}s &rarr; {rf_cs5['fit_seconds']:.2f}s oldu.</li>
    <li><b>Testte %1 FPR hedefini koruyan en iyi model (random_forest/class/5):</b>
      <code>iodine</code> <b>Recall = {rf_c5['iodine_recall']*100:.2f}%</b>, <b>F1 = {rf_c5['iodine_f1']:.4f}</b>,
      <b>AP = {rf_c5['iodine_ap']:.4f}</b>, <b>FPR = {rf_c5['normal_fpr']*100:.2f}%</b> (yalnızca {rf_c5['normal_fp']}/4.239 yanlış alarm).</li>
    <li><b>Lojistik Regresyon vs. Random Forest:</b> En iyi doğrusal modeller bile düşük FPR eşiğinde doğrusal olmayan
      tünel örüntülerini yakalamakta zorlandı (<code>logistic/class_source/29</code>: iodine Recall {lr_cs29['iodine_recall']*100:.2f}%,
      F1 {lr_cs29['iodine_f1']:.4f}, FPR {lr_cs29['normal_fpr']*100:.2f}%; <code>logistic/class_source/5</code>: iodine Recall {lr_cs5['iodine_recall']*100:.2f}%).</li>
  </ul>
</div>

<h2>1. Öne Çıkan Modellerin Tam Test Özeti (F1, AP, Hız)</h2>
{html_table(key_summary)}

<h2>2. SHAP Özellik Önemi ve Yön Analizi</h2>
<p>SHAP değerleri, her özelliğin model çıktısını tünel (+ yön) veya normal DoH (- yön) lehine ne kadar ittiğini gösterir.</p>
<img src="shap_importance_rf.png" alt="SHAP importance">
<img src="shap_beeswarm_rf.png" alt="SHAP beeswarm">

<h2>3. SHAP Özellik Azaltma Dengesi (Performans, FPR, Hız)</h2>
<img src="feature_reduction_tradeoff.png" alt="SHAP feature reduction tradeoff">

<h2>4. Hata Analizi: Yanlış Pozitifler (FP) ve Kaçırılan Tüneller (FN)</h2>
<img src="error_analysis_fp_fn.png" alt="FP and FN feature distributions">

<h3>4.1 Yanlış Pozitiflerin (FP) Capture Bazlı Dağılımı — random_forest/class_source/5</h3>
{html_table(fp_caps_rf)}

<h3>4.2 Yanlış Pozitif (FP) vs. Doğru Negatif (TN) Özellik Profili — random_forest/class_source/5</h3>
{html_table(fp_top_rf)}

<h3>4.3 Kaçırılan iodine Tünelleri (FN) vs. Yakalananlar (TP) — random_forest/class_source/5 (41 FN)</h3>
{html_table(fn_top_rf_cs5)}

<h3>4.4 Kaçırılan iodine Tünelleri (FN) vs. Yakalananlar (TP) — random_forest/class/5 (3.792 FN)</h3>
{html_table(fn_top_rf_c5)}

<h2>5. Lojistik Regresyon vs. Random Forest Hata Karşılaştırması</h2>
<img src="model_comparison_lr_vs_rf.png" alt="LR vs RF comparison">
{html_table(overlap_rows)}

<h2>6. Tüm 46 Koşulun Eksiksiz Test Metrikleri</h2>
{html_table(full_metrics)}

</body>
</html>
"""
    (out / "hata_analizi_raporu.html").write_text(doc, encoding="utf-8")


def main():
    manifest = ROOT / "sonuclar/02_capture_split/split_manifest.csv"
    directory = ROOT / "data/CSVs/CSVs"
    step5_dir = ROOT / "sonuclar/05_model_karsilastirma"
    step6_dir = ROOT / "sonuclar/06_iodine_test"
    out = ROOT / "sonuclar/07_hata_analizi"
    out.mkdir(parents=True, exist_ok=True)

    conditions = read_rows(step5_dir / "metrics.csv")
    ranks = read_rows(step5_dir / "shap.csv")
    step6_rows = {r["model"]: r for r in read_rows(step6_dir / "test_metrics.csv")}
    if len(conditions) != 46:
        raise ValueError("Adım 5 eksik: 46 koşul bekleniyor.")

    print("Veri yükleniyor...", flush=True)
    data = load_data(directory, manifest)
    x_raw, y, groups = data["train"]
    v_raw, truth, _ = data["validation"]
    median = np.nanmedian(x_raw, axis=0)
    x = np.where(np.isfinite(x_raw), x_raw, median)
    v = np.where(np.isfinite(v_raw), v_raw, median)

    test_raw, test_captures = load_test_data_with_captures(directory, manifest, median)

    options = dict(n_estimators=150, max_depth=16, min_samples_leaf=5, random_state=42, n_jobs=-1)
    models = dict(
        dummy=DummyClassifier(strategy="prior"),
        logistic=LogisticRegression(max_iter=1000),
        random_forest=RandomForestClassifier(**options),
        extra_trees=ExtraTreesClassifier(**options),
    )

    weighted = np.empty(len(y))
    for _, source, label, start, stop in groups:
        n_sources = len({g[1] for g in groups if g[2] == label})
        n_source = sum(g[4] - g[3] for g in groups if g[1] == source)
        weighted[start:stop] = len(y) / (2 * n_sources * n_source)
    weights = dict(
        natural=np.ones(len(y)),
        class_source=weighted,
    )
    weights["class"] = len(y) / (2 * np.bincount(y)[y])

    scaler = StandardScaler().fit(x)
    scaled_x, scaled_v = scaler.transform(x), scaler.transform(v)
    scaled_test = {s: scaler.transform(m) for s, m in test_raw.items()}

    # Combined matrices for vectorized evaluation and timing
    x_benign_raw = np.vstack([test_raw["Chrome"], test_raw["Firefox"]])
    cap_benign = np.concatenate([test_captures["Chrome"], test_captures["Firefox"]])
    src_benign = np.array(["Chrome"] * len(test_raw["Chrome"]) + ["Firefox"] * len(test_raw["Firefox"]))
    n_benign = len(x_benign_raw)

    x_known_pos_raw = np.vstack([test_raw["dns2tcp"], test_raw["dnscat2"]])
    x_iodine_raw = test_raw["iodine"]
    n_dns2tcp = len(test_raw["dns2tcp"])
    n_dnscat2 = len(test_raw["dnscat2"])
    n_iodine = len(x_iodine_raw)

    all_test_raw = np.vstack([x_benign_raw, x_known_pos_raw, x_iodine_raw])
    all_test_scaled = np.vstack([
        scaled_test["Chrome"], scaled_test["Firefox"],
        scaled_test["dns2tcp"], scaled_test["dnscat2"],
        scaled_test["iodine"],
    ])
    total_test_flows = len(all_test_raw)

    idx_chrome = slice(0, len(test_raw["Chrome"]))
    idx_firefox = slice(len(test_raw["Chrome"]), n_benign)
    idx_benign = slice(0, n_benign)
    idx_dns2tcp = slice(n_benign, n_benign + n_dns2tcp)
    idx_dnscat2 = slice(n_benign + n_dns2tcp, n_benign + n_dns2tcp + n_dnscat2)
    idx_known_pos = slice(n_benign, n_benign + n_dns2tcp + n_dnscat2)
    idx_iodine = slice(n_benign + n_dns2tcp + n_dnscat2, total_test_flows)

    y_iodine_eval = np.concatenate([np.zeros(n_benign, dtype=int), np.ones(n_iodine, dtype=int)])
    y_known_eval = np.concatenate([np.zeros(n_benign, dtype=int), np.ones(n_dns2tcp + n_dnscat2, dtype=int)])
    y_all_eval = np.concatenate([np.zeros(n_benign, dtype=int), np.ones(n_dns2tcp + n_dnscat2 + n_iodine, dtype=int)])

    detail_models = {
        "random_forest/class_source/5",
        "random_forest/class_source/29",
        "random_forest/class/5",
        "random_forest/natural/29",
        "random_forest/natural/5",
        "logistic/class_source/29",
        "logistic/class_source/20",
        "logistic/class_source/5",
        "logistic/natural/29",
        "extra_trees/natural/15",
    }
    saved_alarms = {}
    full_metrics = []
    step6_mismatches = []

    for row in conditions:
        tag = row["model"]
        name, mode, k = tag.split("/")
        cols = list(range(len(FEATURES)))
        if int(k) < len(cols):
            ordered = sorted(
                (int(r["rank"]), FEATURES.index(r["feature"]))
                for r in ranks
                if r["model"] == f"{name}/{mode}/29"
            )
            cols = [index for rank, index in ordered if rank <= int(k)]

        a, b = (scaled_x, scaled_v) if name == "logistic" else (x, v)
        t_mat = all_test_scaled if name == "logistic" else all_test_raw

        t0 = perf_counter()
        model = clone(models[name]).fit(a[:, cols], y, sample_weight=weights[mode])
        fit_sec = perf_counter() - t0

        cutoff = float(row["strict_cutoff"])
        val_alarm = model.predict_proba(b[:, cols])[:, 1] > cutoff
        val_tp = int(val_alarm[truth == 1].sum())
        val_fp = int(val_alarm[truth == 0].sum())
        reproduced = (val_tp == int(row["tp"]) and val_fp == int(row["fp"]))

        t1 = perf_counter()
        all_scores = model.predict_proba(t_mat[:, cols])[:, 1]
        pred_sec = perf_counter() - t1

        scores_benign = all_scores[idx_benign]
        scores_known = all_scores[idx_known_pos]
        scores_iodine = all_scores[idx_iodine]

        m_iodine = binary_metrics(y_iodine_eval, np.concatenate([scores_benign, scores_iodine]), cutoff)
        m_known = binary_metrics(y_known_eval, np.concatenate([scores_benign, scores_known]), cutoff)
        m_all = binary_metrics(y_all_eval, all_scores, cutoff)

        chrome_fp = int((all_scores[idx_chrome] > cutoff).sum())
        firefox_fp = int((all_scores[idx_firefox] > cutoff).sum())
        dns2tcp_tp = int((all_scores[idx_dns2tcp] > cutoff).sum())
        dnscat2_tp = int((all_scores[idx_dnscat2] > cutoff).sum())

        # Cross-check against Step 06 saved results
        s6 = step6_rows[tag]
        if m_iodine["tp"] != int(s6["iodine_tp"]) or m_iodine["fp"] != int(s6["normal_fp"]):
            step6_mismatches.append((tag, m_iodine["tp"], int(s6["iodine_tp"]), m_iodine["fp"], int(s6["normal_fp"])))

        if tag in detail_models:
            saved_alarms[tag] = all_scores > cutoff

        full_metrics.append(dict(
            model=tag,
            family=name,
            weighting=mode,
            n_features=int(k),
            cutoff=cutoff,
            val_recall=float(row["recall"]),
            val_f1=float(row["f1"]),
            val_ap=float(row["average_precision"]),
            val_counts_match=reproduced,
            iodine_tp=m_iodine["tp"],
            iodine_fn=m_iodine["fn"],
            iodine_recall=m_iodine["recall"],
            iodine_precision=m_iodine["precision"],
            iodine_f1=m_iodine["f1"],
            iodine_ap=m_iodine["average_precision"],
            normal_fp=m_iodine["fp"],
            normal_tn=m_iodine["tn"],
            normal_fpr=m_iodine["fpr"],
            chrome_fp=chrome_fp,
            chrome_fpr=chrome_fp / len(test_raw["Chrome"]),
            firefox_fp=firefox_fp,
            firefox_fpr=firefox_fp / len(test_raw["Firefox"]),
            known_tp=m_known["tp"],
            known_fn=m_known["fn"],
            known_recall=m_known["recall"],
            known_f1=m_known["f1"],
            known_ap=m_known["average_precision"],
            dns2tcp_recall=dns2tcp_tp / n_dns2tcp,
            dnscat2_recall=dnscat2_tp / n_dnscat2,
            all_test_recall=m_all["recall"],
            all_test_f1=m_all["f1"],
            all_test_ap=m_all["average_precision"],
            fit_seconds=fit_sec,
            predict_seconds=pred_sec,
            flows_per_sec=total_test_flows / pred_sec if pred_sec > 0 else float("inf"),
        ))
        print(f"{tag:30} iodine F1={m_iodine['f1']:.4f} AP={m_iodine['average_precision']:.4f} "
              f"FPR={m_iodine['fpr']*100:.2f}% fit={fit_sec:.2f}s pred={pred_sec:.3f}s", flush=True)

    write_table(out / "complete_test_metrics.csv", full_metrics)

    # 1) FP capture breakdown
    fp_capture_rows = []
    for tag in sorted(detail_models):
        b_alarm = saved_alarms[tag][idx_benign]
        for cap_id in sorted(set(cap_benign)):
            mask = cap_benign == cap_id
            src = str(src_benign[mask][0])
            flows = int(mask.sum())
            fps = int(b_alarm[mask].sum())
            fp_capture_rows.append(dict(
                model=tag,
                source=src,
                capture_id=cap_id,
                flows=flows,
                false_positives=fps,
                fpr=fps / flows,
            ))
    write_table(out / "fp_capture_breakdown.csv", fp_capture_rows)

    # 2) FP & FN feature profiles
    fp_profile_rows = []
    fn_profile_rows = []
    for tag in [
        "random_forest/class_source/5",
        "random_forest/class_source/29",
        "random_forest/class/5",
        "logistic/class_source/29",
        "logistic/class_source/5",
        "extra_trees/natural/15",
    ]:
        alarm = saved_alarms[tag]
        b_alarm = alarm[idx_benign]
        fp_profile_rows.extend(
            summarize_feature_groups(
                tag, "benign_all", x_benign_raw, b_alarm, ~b_alarm, "FP", "TN",
                x_ref=x_iodine_raw, ref_label="iodine_all",
            )
        )
        ff_mask = src_benign == "Firefox"
        fp_profile_rows.extend(
            summarize_feature_groups(
                tag, "benign_firefox", x_benign_raw[ff_mask], b_alarm[ff_mask], ~b_alarm[ff_mask], "FP", "TN",
                x_ref=x_iodine_raw, ref_label="iodine_all",
            )
        )

        io_alarm = alarm[idx_iodine]
        fn_profile_rows.extend(
            summarize_feature_groups(
                tag, "iodine", x_iodine_raw, ~io_alarm, io_alarm, "FN", "TP",
                x_ref=x_benign_raw, ref_label="benign_all",
            )
        )
        d2_alarm = alarm[idx_dns2tcp]
        fn_profile_rows.extend(
            summarize_feature_groups(
                tag, "dns2tcp", test_raw["dns2tcp"], ~d2_alarm, d2_alarm, "FN", "TP",
                x_ref=x_benign_raw, ref_label="benign_all",
            )
        )
        dc_alarm = alarm[idx_dnscat2]
        fn_profile_rows.extend(
            summarize_feature_groups(
                tag, "dnscat2", test_raw["dnscat2"], ~dc_alarm, dc_alarm, "FN", "TP",
                x_ref=x_benign_raw, ref_label="benign_all",
            )
        )
    write_table(out / "fp_feature_profile.csv", fp_profile_rows)
    write_table(out / "fn_feature_profile.csv", fn_profile_rows)

    # 3) Model failure overlap: LR vs RF (and full vs SHAP-reduced)
    pairs = [
        ("logistic/class_source/29", "random_forest/class_source/29"),
        ("logistic/class_source/29", "random_forest/class_source/5"),
        ("logistic/class_source/5", "random_forest/class_source/5"),
        ("random_forest/class_source/29", "random_forest/class_source/5"),
        ("random_forest/class_source/5", "random_forest/class/5"),
    ]
    overlap_rows = []
    subsets = [
        ("benign_all", idx_benign, 0),
        ("Chrome", idx_chrome, 0),
        ("Firefox", idx_firefox, 0),
        ("iodine", idx_iodine, 1),
        ("dns2tcp", idx_dns2tcp, 1),
        ("dnscat2", idx_dnscat2, 1),
    ]
    for m_a, m_b in pairs:
        a_all = saved_alarms[m_a]
        b_all = saved_alarms[m_b]
        for sub_name, slc, true_label in subsets:
            err_a = (a_all[slc] != bool(true_label))
            err_b = (b_all[slc] != bool(true_label))
            total = len(err_a)
            both_ok = int((~err_a & ~err_b).sum())
            only_a = int((err_a & ~err_b).sum())
            only_b = int((~err_a & err_b).sum())
            both_err = int((err_a & err_b).sum())
            overlap_rows.append(dict(
                model_a=m_a,
                model_b=m_b,
                subset=sub_name,
                error_type="FP" if true_label == 0 else "FN",
                total_flows=total,
                both_correct=both_ok,
                only_a_fails=only_a,
                only_b_fails=only_b,
                both_fail=both_err,
                a_error_rate=(only_a + both_err) / total,
                b_error_rate=(only_b + both_err) / total,
            ))
    write_table(out / "model_failure_comparison.csv", overlap_rows)

    # 4) SHAP feature reduction summary table
    reduction_rows = [
        dict(
            family=r["family"],
            weighting=r["weighting"],
            n_features=r["n_features"],
            val_recall=r["val_recall"],
            iodine_recall=r["iodine_recall"],
            known_recall=r["known_recall"],
            normal_fpr=r["normal_fpr"],
            iodine_f1=r["iodine_f1"],
            iodine_ap=r["iodine_ap"],
            fit_seconds=r["fit_seconds"],
            predict_seconds=r["predict_seconds"],
            flows_per_sec=r["flows_per_sec"],
        )
        for r in full_metrics
        if r["family"] != "dummy"
    ]
    write_table(out / "shap_reduction_tradeoff.csv", reduction_rows)

    # 5) Generate visualizations
    print("Grafikler üretiliyor...", flush=True)
    plot_shap_charts(out, ranks, x, y, weights["class_source"], options)
    plot_feature_reduction_tradeoff(out, full_metrics)
    plot_fp_fn_patterns(
        out,
        x_benign_raw,
        x_iodine_raw,
        saved_alarms["random_forest/class_source/5"][idx_benign],
        saved_alarms["random_forest/class_source/5"][idx_iodine],
        saved_alarms["random_forest/class/5"][idx_iodine],
    )
    plot_lr_vs_rf_comparison(out, full_metrics)

    # 6) Build HTML report
    build_html_report(out, full_metrics, fp_capture_rows, fp_profile_rows, fn_profile_rows, overlap_rows)

    if step6_mismatches:
        print("UYARI: Adım 6 ile uyuşmayan koşullar:", step6_mismatches, flush=True)
    else:
        print("DOĞRULAMA OK: Tüm 46 koşul Adım 6 iodine_tp ve normal_fp sayılarıyla birebir eşleşti.", flush=True)
    print(f"Tamamlandı: {out}", flush=True)


if __name__ == "__main__":
    main()
