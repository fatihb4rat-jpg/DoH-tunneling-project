"""Adım 9: Bağlantı katmanı (+2 bayt SLL) sızıntısı ve -1/-10 sentinel kodları temizlenmiş tam yeniden eğitim."""
import csv
import html
from pathlib import Path
from time import perf_counter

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

from train_sklearn import FEATURES, evaluate, load_data, write_table
from dis_test import load_cira_test_subsets, load_external_benign, load_external_dnscat2


ROOT = Path(__file__).resolve().parents[1]
DROPPED_LEAK_FEATURES = {"PacketLengthMode", "PacketLengthMedian"}
CLEAN_INDICES = [i for i, f in enumerate(FEATURES) if f not in DROPPED_LEAK_FEATURES]
CLEAN_FEATURES = [FEATURES[i] for i in CLEAN_INDICES]
SKEW_MASK = np.array(["Skew" in f for f in CLEAN_FEATURES], dtype=bool)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sanitize_sentinels(matrix_29):
    """Select the 27 clean features and replace UNB DoHLyzer -1 / -10 error codes with NaN."""
    mat = np.asarray(matrix_29[:, CLEAN_INDICES], dtype=float).copy()
    mat[~np.isfinite(mat)] = np.nan
    for j, is_skew in enumerate(SKEW_MASK):
        if is_skew:
            mat[mat[:, j] == -10.0, j] = np.nan
        else:
            mat[mat[:, j] < 0.0, j] = np.nan
    return mat


def impute_with_median(mat, median):
    out = mat.copy()
    rows, cols = np.where(~np.isfinite(out))
    out[rows, cols] = median[cols]
    return out


def load_raw_external_benign(cache_csv):
    rows = read_rows(cache_csv)
    mat = np.asarray(
        [[float(r[f]) if r[f] != "" else float("nan") for f in FEATURES] for r in rows],
        dtype=float,
    )
    return mat


def load_raw_external_dnscat2(dnscat_dir):
    rows_x = []
    delays = []
    for fp in sorted(dnscat_dir.rglob("*.csv")):
        delay = fp.parent.name
        with fp.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["DoH"].strip().lower() == "true":
                    rows_x.append([float(row[k].strip() or "nan") for k in FEATURES])
                    delays.append(delay)
    return np.asarray(rows_x, dtype=float), np.array(delays, dtype=object)


def load_raw_cira_test(directory, manifest):
    from io import TextIOWrapper
    from zipfile import ZipFile
    from train_sklearn import ARCHIVES

    entries = read_rows(manifest)
    out = {}
    for filename, (_, sources) in ARCHIVES.items():
        with ZipFile(directory / filename) as archive:
            for source in sources:
                split = "test_unseen" if source == "iodine" else "test_known"
                rows_x = []
                for row in entries:
                    if row["source"] != source or row["split"] != split:
                        continue
                    with TextIOWrapper(archive.open(row["capture_id"]), encoding="utf-8-sig", newline="") as stream:
                        for flow in csv.DictReader(stream):
                            if flow["DoH"].strip().lower() == "true":
                                rows_x.append([float(flow[k].strip() or "nan") for k in FEATURES])
                out[source] = np.asarray(rows_x, dtype=float)
    return out


def binary_metrics(y_true, scores, cutoff):
    alarm = scores > cutoff
    tp = int(alarm[y_true == 1].sum())
    fn = int((~alarm[y_true == 1]).sum())
    fp = int(alarm[y_true == 0].sum())
    tn = int((~alarm[y_true == 0]).sum())
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    ap = float(average_precision_score(y_true, scores))
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, recall=recall, fpr=fpr, precision=precision, f1=f1, ap=ap)


def plot_clean_shap(out, rankings, x_train, y_train, weights_map, best_mode, options):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6))
    for ax, mode, title in [
        (axes[0], "class_source", "Clean RF (class + source weights)"),
        (axes[1], "class", "Clean RF (class weights)"),
    ]:
        tag = f"random_forest/{mode}/{len(CLEAN_FEATURES)}"
        rows = sorted([r for r in rankings if r["model"] == tag], key=lambda r: int(r["rank"]))[:15]
        feats = [r["feature"] for r in rows][::-1]
        vals = [float(r["mean_abs_shap"]) for r in rows][::-1]
        colors = ["#1f77b4" if i < 10 else "#d62728" for i in range(len(feats))]
        ax.barh(feats, vals, color=colors)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Mean |SHAP value| (256 train flows)")
        ax.grid(axis="x", alpha=0.3)
    axes[0].legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color="#d62728", label="Top 5"),
            plt.Rectangle((0, 0), 1, 1, color="#1f77b4", label="Rank 6-15"),
        ],
        loc="lower right",
    )
    fig.suptitle("Clean SHAP Importance (27 Features — PacketLengthMode & Median Removed)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "clean_shap_importance_rf.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Beeswarm for best_mode
    sample_idx = np.random.default_rng(42).choice(len(x_train), min(256, len(x_train)), replace=False)
    rf = RandomForestClassifier(**options).fit(x_train, y_train, sample_weight=weights_map[best_mode])
    exp = shap.TreeExplainer(rf)(x_train[sample_idx])
    exp_pos = shap.Explanation(
        values=exp.values[:, :, 1],
        base_values=exp.base_values[:, 1],
        data=x_train[sample_idx],
        feature_names=CLEAN_FEATURES,
    )
    plt.figure(figsize=(10, 6.5))
    shap.plots.beeswarm(exp_pos, max_display=15, show=False)
    plt.title(f"Clean SHAP Beeswarm — Random Forest ({best_mode} weights, Top 15)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out / "clean_shap_beeswarm_rf.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_clean_tradeoff(out, results):
    ks = [5, 10, 15, 20, len(CLEAN_FEATURES)]
    series = [
        ("random_forest", "class_source", "RF (class+source)", "#d62728", "o"),
        ("random_forest", "class", "RF (class)", "#ff7f0e", "s"),
        ("random_forest", "natural", "RF (natural)", "#9467bd", "^"),
        ("extra_trees", "class", "Extra Trees (class)", "#2ca02c", "D"),
        ("logistic", "class_source", "Logistic (class+source)", "#1f77b4", "x"),
    ]
    lookup = {r["model"]: r for r in results}
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.6))
    for fam, mode, label, col, mk in series:
        xs, io_r, dn_r, fpr_c, fit_s = [], [], [], [], []
        for k in ks:
            r = lookup[f"{fam}/{mode}/{k}"]
            xs.append(k)
            io_r.append(r["iodine_recall"] * 100)
            dn_r.append(r["ext_dnscat2_recall"] * 100)
            fpr_c.append(r["cira_benign_fpr"] * 100)
            fit_s.append(r["fit_seconds"])
        axes[0].plot(xs, io_r, marker=mk, color=col, label=label, linewidth=2)
        axes[1].plot(xs, dn_r, marker=mk, color=col, label=label, linewidth=2)
        axes[2].plot(xs, fpr_c, marker=mk, color=col, label=label, linewidth=2)
        axes[3].plot(xs, fit_s, marker=mk, color=col, label=label, linewidth=2)

    axes[0].set(title="Unseen iodine Recall", xlabel="# Clean Features", ylabel="Recall (%)", ylim=(0, 105))
    axes[1].set(title="External Slow DNScat2 Recall", xlabel="# Clean Features", ylabel="Recall (%)", ylim=(0, 105))
    axes[2].axhline(1.0, color="black", linestyle="--", linewidth=1.1, label="1% FPR target")
    axes[2].set(title="CIRA Benign Test FPR", xlabel="# Clean Features", ylabel="FPR (%)")
    axes[3].set(title="Training Time", xlabel="# Clean Features", ylabel="Fit Time (s)")
    for ax in axes:
        ax.set_xticks(ks)
        ax.grid(alpha=0.3)

    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09))
    fig.suptitle("Clean (Leakage-Free) SHAP Feature Reduction Trade-off Across CIRA & External Stress Tests", fontsize=13)
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig(out / "clean_feature_reduction_tradeoff.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_before_vs_after(out, old_ext_csv, clean_results):
    old_rows = {r["model"]: r for r in read_rows(old_ext_csv)}
    new_rows = {r["model"]: r for r in clean_results}
    pairs = [
        ("RF (class+source, 5)", "random_forest/class_source/5", "random_forest/class_source/5"),
        ("RF (class, 5)", "random_forest/class/5", "random_forest/class/5"),
        ("RF (class, 15)", "random_forest/class/15", "random_forest/class/15"),
        ("RF (class, 20)", "random_forest/class/20", "random_forest/class/20"),
        ("RF (class, Full)", "random_forest/class/29", f"random_forest/class/{len(CLEAN_FEATURES)}"),
        ("RF (class+source, Full)", "random_forest/class_source/29", f"random_forest/class_source/{len(CLEAN_FEATURES)}"),
    ]
    labels = [p[0] for p in pairs]
    x = np.arange(len(pairs))
    w = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    metrics_spec = [
        (axes[0], "cira_iodine_recall", "iodine_recall", "Unseen iodine Recall (%)", 100),
        (axes[1], "ext_dnscat2_recall", "ext_dnscat2_recall", "External Slow DNScat2 Recall (%)", 100),
        (axes[2], "cira_benign_fpr", "cira_benign_fpr", "CIRA Benign Test FPR (%)", 100),
    ]
    for ax, old_k, new_k, title, scale in metrics_spec:
        old_v = [float(old_rows[p[1]][old_k]) * scale for p in pairs]
        new_v = [float(new_rows[p[2]][new_k]) * scale for p in pairs]
        ax.bar(x - w / 2, old_v, w, label="Before (29 feats, +2B SLL leak)", color="#aec7e8")
        ax.bar(x + w / 2, new_v, w, label="After (27 clean feats, leak removed)", color="#1f77b4")
        ax.set_title(title, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylim(0, 108)
    axes[1].set_ylim(0, 108)
    axes[2].axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="1% FPR target")
    handles, leg_labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Impact of Removing CIRA +2-Byte Link-Layer Leakage (PacketLengthMode & PacketLengthMedian)", fontsize=13)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(out / "before_vs_after_leakage_fix.png", dpi=150, bbox_inches="tight")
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
            s = ("NaN" if not np.isfinite(v) else f"{v:.6g}") if isinstance(v, float) else str(v)
            cells.append(f"<td>{html.escape(s)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead>{head}</thead><tbody>{''.join(body)}</tbody></table>"


def build_html_report(out, results, rankings, best_val_row):
    lookup = {r["model"]: r for r in results}
    n_clean = len(CLEAN_FEATURES)
    key_tags = [
        f"dummy/natural/{n_clean}",
        f"logistic/class_source/{n_clean}",
        "logistic/class_source/5",
        f"random_forest/natural/{n_clean}",
        "random_forest/natural/5",
        f"random_forest/class/{n_clean}",
        "random_forest/class/20",
        "random_forest/class/15",
        "random_forest/class/10",
        "random_forest/class/5",
        f"random_forest/class_source/{n_clean}",
        "random_forest/class_source/20",
        "random_forest/class_source/15",
        "random_forest/class_source/10",
        "random_forest/class_source/5",
        f"extra_trees/class/{n_clean}",
        "extra_trees/class/15",
    ]
    key_rows = [lookup[t] for t in key_tags]
    best_top5 = [r for r in rankings if r["model"] == f"random_forest/{best_val_row['weighting']}/{n_clean}"][:10]

    doc = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>Adım 09 — Sızıntı Temizlenmiş Yeniden Eğitim ve Değerlendirme</title>
<style>
  body {{ font-family: Segoe UI, Arial, sans-serif; margin: 24px; color: #1a1a1a; line-height: 1.5; }}
  h1, h2 {{ color: #10375c; }}
  .box {{ background: #f4f7fa; border-left: 4px solid #10375c; padding: 14px 18px; margin: 16px 0; }}
  img {{ max-width: 100%; height: auto; border: 1px solid #ddd; margin: 12px 0; }}
  table {{ border-collapse: collapse; font-size: 12px; margin: 12px 0 24px 0; width: 100%; }}
  th, td {{ border: 1px solid #ccc; padding: 4px 6px; text-align: left; }}
  th {{ background: #eef3f8; }}
  tr:nth-child(even) {{ background: #fafafa; }}
</style>
</head>
<body>
<h1>DoH Tünelleme Tespiti — Adım 09: Sızıntısız Yeniden Eğitim (27 Temiz Özellik)</h1>
<div class="box">
  <h3>Ne Düzeltildi?</h3>
  <ul>
    <li><b>+2 Bayt Link-Layer Sızıntısı Kaldırıldı:</b> CIRA’da temiz trafik Ethernet (14 bayt başlık → 54/60/66), tüm tünel trafiği ise Linux SLL (<code>tcpdump -i any</code>, 16 bayt → 56/62/68) ile yakalandığı için doğrudan bu kısayolu sızdıran <code>PacketLengthMode</code> ve <code>PacketLengthMedian</code> çıkarıldı (29 &rarr; <b>27 temiz özellik</b>).</li>
    <li><b>Hata Kodları Temizlendi:</b> CIRA’daki <code>-1</code> (negatif oran/yanıt süresi) ve <code>-10</code> (tanımsız çarpıklık) sentinel değerleri <code>NaN</code> yapılıp yalnızca eğitim medyanı ile dolduruldu.</li>
    <li><b>Sıfırdan SHAP ve Doğrulama Eşiği:</b> Tüm 46 koşul temiz 27 özellik üzerinde yeniden eğitildi, yeni SHAP sıralamaları üretildi ve doğrulamada ≤%1 FPR eşiği kilitlendi.</li>
  </ul>
  <h3>Doğrulamada Seçilen Temiz Model: <code>{best_val_row['model']}</code></h3>
  <ul>
    <li><b>Doğrulama Recall:</b> {best_val_row['val_recall']*100:.2f}% (FPR {best_val_row['val_fpr']*100:.2f}%, F1 {best_val_row['val_f1']:.4f})</li>
    <li><b>CIRA Bilinen Araçlar (dns2tcp/dnscat2):</b> {best_val_row['known_recall']*100:.2f}%</li>
    <li><b>CIRA Görülmemiş <code>iodine</code>:</b> Recall <b>{best_val_row['iodine_recall']*100:.2f}%</b>, F1 <b>{best_val_row['iodine_f1']:.4f}</b>, AP <b>{best_val_row['iodine_ap']:.4f}</b>, CIRA Normal FPR <b>{best_val_row['cira_benign_fpr']*100:.2f}%</b></li>
    <li><b>Dış 10.000 Temiz AliDNS DoH:</b> FPR <b>{best_val_row['ext_benign_fpr']*100:.2f}%</b> ({best_val_row['ext_benign_fp']}/10.000)</li>
    <li><b>Dış 1.008 Gecikmeli DNScat2:</b> Recall <b>{best_val_row['ext_dnscat2_recall']*100:.2f}%</b> ({best_val_row['ext_dnscat2_tp']}/1.008), Gerçekçi Dış AP <b>{best_val_row['ext_realistic_ap']:.4f}</b></li>
  </ul>
</div>

<h2>1. Önce vs. Sonra (Sızıntı Temizliğinin Etkisi)</h2>
<img src="before_vs_after_leakage_fix.png" alt="Before vs After">

<h2>2. Temiz SHAP Özellik Önemi ve Yönü</h2>
<img src="clean_shap_importance_rf.png" alt="Clean SHAP bar">
<img src="clean_shap_beeswarm_rf.png" alt="Clean SHAP beeswarm">
{html_table(best_top5)}

<h2>3. Temiz SHAP Özellik Azaltma Dengesi (5 / 10 / 15 / 20 / 27)</h2>
<img src="clean_feature_reduction_tradeoff.png" alt="Clean feature reduction tradeoff">

<h2>4. Öne Çıkan Temiz Modeller</h2>
{html_table(key_rows)}

<h2>5. Tüm 46 Temiz Koşulun Tam Sonuçları</h2>
{html_table(results)}
</body>
</html>
"""
    (out / "temiz_rapor.html").write_text(doc, encoding="utf-8")


def main():
    manifest = ROOT / "sonuclar/02_capture_split/split_manifest.csv"
    cira_dir = ROOT / "data/CSVs/CSVs"
    out = ROOT / "sonuclar/09_temiz_egitim"
    out.mkdir(parents=True, exist_ok=True)

    print(f"Temiz özellik sayısı: {len(CLEAN_FEATURES)} (çıkarılanlar: {sorted(DROPPED_LEAK_FEATURES)})", flush=True)
    print("CIRA ve dış veri kümeleri yükleniyor...", flush=True)
    data = load_data(cira_dir, manifest)
    x_tr_raw, y, groups = data["train"]
    x_va_raw, truth, val_captures = data["validation"]

    x_tr_nan = sanitize_sentinels(x_tr_raw)
    x_va_nan = sanitize_sentinels(x_va_raw)
    median = np.nanmedian(x_tr_nan, axis=0)
    if not np.isfinite(median).all():
        raise ValueError("Eğitimde tamamen eksik özellik var")

    x = impute_with_median(x_tr_nan, median)
    v = impute_with_median(x_va_nan, median)

    cira_test_raw = load_raw_cira_test(cira_dir, manifest)
    cira_test = {s: impute_with_median(sanitize_sentinels(m), median) for s, m in cira_test_raw.items()}
    x_cb = np.vstack([cira_test["Chrome"], cira_test["Firefox"]])
    x_kn = np.vstack([cira_test["dns2tcp"], cira_test["dnscat2"]])
    x_io = cira_test["iodine"]

    ext_b_raw = load_raw_external_benign(ROOT / "sonuclar/08_dis_test/doh_dataset_main_10k_features.csv")
    ext_dn_raw, _ = load_raw_external_dnscat2(ROOT / "data/DNScat2")
    x_eb = impute_with_median(sanitize_sentinels(ext_b_raw), median)
    x_edn = impute_with_median(sanitize_sentinels(ext_dn_raw), median)

    all_eval_raw = np.vstack([x_cb, x_kn, x_io, x_eb, x_edn])
    n_ch = len(cira_test["Chrome"])
    n_cb = len(x_cb)
    n_d2 = len(cira_test["dns2tcp"])
    n_dc = len(cira_test["dnscat2"])
    n_kn = len(x_kn)
    n_io = len(x_io)
    n_eb = len(x_eb)
    n_edn = len(x_edn)
    total_eval = len(all_eval_raw)

    s_ch = slice(0, n_ch)
    s_ff = slice(n_ch, n_cb)
    s_cb = slice(0, n_cb)
    s_d2 = slice(n_cb, n_cb + n_d2)
    s_dc = slice(n_cb + n_d2, n_cb + n_kn)
    s_kn = slice(n_cb, n_cb + n_kn)
    s_io = slice(n_cb + n_kn, n_cb + n_kn + n_io)
    s_eb = slice(n_cb + n_kn + n_io, n_cb + n_kn + n_io + n_eb)
    s_edn = slice(n_cb + n_kn + n_io + n_eb, total_eval)

    y_io_eval = np.concatenate([np.zeros(n_cb, dtype=int), np.ones(n_io, dtype=int)])
    y_kn_eval = np.concatenate([np.zeros(n_cb, dtype=int), np.ones(n_kn, dtype=int)])
    y_ext_real = np.concatenate([np.zeros(n_eb, dtype=int), np.ones(n_edn, dtype=int)])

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
    modes = {
        "natural": np.ones(len(y)),
        "class": len(y) / (2 * np.bincount(y)[y]),
        "class_source": weighted,
    }

    scaler = StandardScaler().fit(x)
    sx, sv, sall = scaler.transform(x), scaler.transform(v), scaler.transform(all_eval_raw)
    sample = np.random.default_rng(42).choice(len(x), min(256, len(x)), replace=False)

    results, rankings, source_details = [], [], []
    n_clean = len(CLEAN_FEATURES)

    for name, template in models.items():
        a, b, ev = (sx, sv, sall) if name == "logistic" else (x, v, all_eval_raw)
        for mode, weights in modes.items():
            if name == "dummy" and mode != "natural":
                continue
            order = np.arange(n_clean)
            for k in ([n_clean] if name == "dummy" else [n_clean, 5, 10, 15, 20]):
                cols = order[:k]
                tag = f"{name}/{mode}/{k}"
                model = clone(template)

                t0 = perf_counter()
                model.fit(a[:, cols], y, sample_weight=weights)
                fit_sec = perf_counter() - t0

                val_scores = model.predict_proba(b[:, cols])[:, 1]
                val_m, _ = evaluate(tag, val_scores, truth, val_captures, 0.01)
                cutoff = val_m["strict_cutoff"]

                if k == n_clean and name != "dummy":
                    if name == "logistic":
                        sh = shap.LinearExplainer(model, a[sample])(a[sample]).values
                    else:
                        sh = shap.TreeExplainer(model)(a[sample]).values[:, :, 1]
                    imp = np.abs(sh).mean(axis=0)
                    order = np.argsort(-imp, kind="stable")
                    rankings.extend(
                        dict(model=tag, rank=i, feature=CLEAN_FEATURES[j], mean_abs_shap=float(imp[j]))
                        for i, j in enumerate(order, 1)
                    )

                t1 = perf_counter()
                scores = model.predict_proba(ev[:, cols])[:, 1]
                pred_sec = perf_counter() - t1

                m_io = binary_metrics(y_io_eval, np.concatenate([scores[s_cb], scores[s_io]]), cutoff)
                m_kn = binary_metrics(y_kn_eval, np.concatenate([scores[s_cb], scores[s_kn]]), cutoff)
                m_ext = binary_metrics(y_ext_real, np.concatenate([scores[s_eb], scores[s_edn]]), cutoff)

                ch_fp = int((scores[s_ch] > cutoff).sum())
                ff_fp = int((scores[s_ff] > cutoff).sum())
                d2_tp = int((scores[s_d2] > cutoff).sum())
                dc_tp = int((scores[s_dc] > cutoff).sum())

                results.append(dict(
                    model=tag,
                    family=name,
                    weighting=mode,
                    n_features=k,
                    cutoff=cutoff,
                    val_recall=val_m["recall"],
                    val_fpr=val_m["fpr"],
                    val_f1=val_m["f1"],
                    val_ap=val_m["average_precision"],
                    known_recall=m_kn["recall"],
                    dns2tcp_recall=d2_tp / n_d2,
                    dnscat2_recall=dc_tp / n_dc,
                    iodine_tp=m_io["tp"],
                    iodine_fn=m_io["fn"],
                    iodine_recall=m_io["recall"],
                    iodine_f1=m_io["f1"],
                    iodine_ap=m_io["ap"],
                    cira_benign_fp=m_io["fp"],
                    cira_benign_fpr=m_io["fpr"],
                    chrome_fpr=ch_fp / n_ch,
                    firefox_fpr=ff_fp / (n_cb - n_ch),
                    ext_benign_fp=m_ext["fp"],
                    ext_benign_fpr=m_ext["fpr"],
                    ext_dnscat2_tp=m_ext["tp"],
                    ext_dnscat2_fn=m_ext["fn"],
                    ext_dnscat2_recall=m_ext["recall"],
                    ext_realistic_f1=m_ext["f1"],
                    ext_realistic_ap=m_ext["ap"],
                    fit_seconds=fit_sec,
                    predict_seconds=pred_sec,
                    flows_per_sec=total_eval / pred_sec if pred_sec > 0 else float("inf"),
                ))

                for src_name, cnt, tot, met in [
                    ("Chrome", ch_fp, n_ch, "FPR"),
                    ("Firefox", ff_fp, n_cb - n_ch, "FPR"),
                    ("dns2tcp", d2_tp, n_d2, "recall"),
                    ("dnscat2", dc_tp, n_dc, "recall"),
                    ("iodine", m_io["tp"], n_io, "recall"),
                    ("ext_AliDNS", m_ext["fp"], n_eb, "FPR"),
                    ("ext_DNScat2", m_ext["tp"], n_edn, "recall"),
                ]:
                    source_details.append(dict(model=tag, source=src_name, flows=tot, alarms=cnt, metric=met, rate=cnt / tot))

                print(f"{tag:30} val={val_m['recall']*100:6.2f}% | iodine={m_io['recall']*100:6.2f}% | "
                      f"ciraFPR={m_io['fpr']*100:5.2f}% | extFPR={m_ext['fpr']*100:5.2f}% | "
                      f"extDNScat2={m_ext['recall']*100:6.2f}%", flush=True)

    write_table(out / "clean_metrics.csv", results)
    write_table(out / "clean_shap.csv", rankings)
    write_table(out / "clean_sources.csv", source_details)

    # Pick best validation model (highest val_recall at <=1% val FPR)
    best_val_row = max(results, key=lambda r: (r["val_recall"], -r["n_features"]))
    print(f"\nDoğrulama seçimi (temiz): {best_val_row['model']} (val_recall={best_val_row['val_recall']*100:.2f}%)", flush=True)

    plot_clean_shap(out, rankings, x, y, modes, best_val_row["weighting"], options)
    plot_clean_tradeoff(out, results)
    plot_before_vs_after(out, ROOT / "sonuclar/08_dis_test/external_test_metrics.csv", results)
    build_html_report(out, results, rankings, best_val_row)
    print(f"Tamamlandı: {out}", flush=True)


if __name__ == "__main__":
    main()
