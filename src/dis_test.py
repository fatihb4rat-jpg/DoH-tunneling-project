"""Adım 8: Dış veri kümeleriyle (DoH-dataset-main temiz DoH + Caudron gecikmeli DNScat2) stres testi."""
from concurrent.futures import ThreadPoolExecutor
import csv
import html
import json
import os
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from train_sklearn import FEATURES, load_data, write_table


ROOT = Path(__file__).resolve().parents[1]
FLOWS_PER_DOMAIN = 10  # 1000 domain * 10 = 10,000 temiz DoH akışı


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compute_family_stats(arr):
    if len(arr) == 0:
        return [float("nan")] * 8
    arr = np.asarray(arr, dtype=float)
    mean = float(np.mean(arr))
    median = float(np.median(arr))
    var = float(np.var(arr, ddof=0))
    std = float(np.sqrt(var))
    vals, cnts = np.unique(arr, return_counts=True)
    mode = float(vals[int(np.argmax(cnts))])
    skew_med = 3.0 * (mean - median) / std if std > 1e-12 else 0.0
    skew_mode = (mean - mode) / std if std > 1e-12 else 0.0
    cov = std / mean if abs(mean) > 1e-12 else 0.0
    return [var, std, mean, median, mode, skew_med, skew_mode, cov]


def extract_json_flow(filepath):
    obj = json.loads(Path(filepath).read_bytes())
    rows = []
    for _, payload in obj.items():
        ps = np.asarray(payload.get("ps_list", []), dtype=float)
        ts = np.asarray(payload.get("ts_list", []), dtype=float)
        dirs = np.asarray(payload.get("direction_list", []), dtype=int)
        if len(ps) < 2 or len(ps) != len(ts) or len(ps) != len(dirs):
            continue
        duration = float(ts[-1] - ts[0])
        sent_bytes = float(ps[dirs == 0].sum())
        recv_bytes = float(ps[dirs == 1].sum())
        sent_rate = sent_bytes / duration if duration > 0 else 0.0
        recv_rate = recv_bytes / duration if duration > 0 else 0.0

        pkt_len_stats = compute_family_stats(ps)
        rel_ts = ts - ts[0]
        pkt_time_stats = compute_family_stats(rel_ts)

        # ResponseTime: outgoing (0) -> incoming (1) transitions
        resp_times = []
        last_req_ts = None
        for t, d in zip(ts, dirs):
            if d == 0:
                last_req_ts = t
            elif d == 1 and last_req_ts is not None:
                dt = float(t - last_req_ts)
                if dt >= 0:
                    resp_times.append(dt)
                last_req_ts = None
        resp_stats = compute_family_stats(resp_times) if resp_times else [float("nan")] * 8

        feats = [duration, sent_bytes, sent_rate, recv_bytes, recv_rate] + pkt_len_stats + pkt_time_stats + resp_stats
        rows.append(feats)
    return rows


def load_external_benign(dataset_dir, cache_csv, median):
    if cache_csv.exists():
        print(f"Önbellekten okunuyor: {cache_csv}", flush=True)
        rows = read_rows(cache_csv)
        domains = np.array([r["domain"] for r in rows], dtype=object)
        mat = np.asarray([[float(r[f]) if r[f] != "" else float("nan") for f in FEATURES] for r in rows], dtype=float)
        return np.where(np.isfinite(mat), mat, median), domains

    domain_dirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir())
    tasks = []
    for d in domain_dirs:
        names = sorted(e.name for e in os.scandir(d) if e.name.endswith(".json"))[:FLOWS_PER_DOMAIN]
        for name in names:
            tasks.append((d.name, str(d / name)))

    print(f"DoH-dataset-main: {len(domain_dirs)} alan adından {len(tasks)} JSON okunuyor...", flush=True)
    t0 = perf_counter()
    all_rows = []
    all_domains = []
    cache_records = []

    def worker(item):
        dom, fp = item
        return dom, extract_json_flow(fp)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (dom, flow_list) in enumerate(pool.map(worker, tasks), 1):
            for feats in flow_list:
                all_rows.append(feats)
                all_domains.append(dom)
                rec = dict(domain=dom)
                for k, v in zip(FEATURES, feats):
                    rec[k] = "" if not np.isfinite(v) else v
                cache_records.append(rec)
            if i % 2000 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} JSON işlendi ({perf_counter()-t0:.1f}s)", flush=True)

    write_table(cache_csv, cache_records)
    mat = np.asarray(all_rows, dtype=float)
    return np.where(np.isfinite(mat), mat, median), np.array(all_domains, dtype=object)


def load_external_dnscat2(dnscat_dir, median):
    rows_x = []
    delays = []
    for fp in sorted(dnscat_dir.rglob("*.csv")):
        delay = fp.parent.name
        with fp.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["DoH"].strip().lower() == "true":
                    rows_x.append([float(row[k].strip() or "nan") for k in FEATURES])
                    delays.append(delay)
    mat = np.asarray(rows_x, dtype=float)
    return np.where(np.isfinite(mat), mat, median), np.array(delays, dtype=object)


def load_cira_test_subsets(directory, manifest, median):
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
                mat = np.asarray(rows_x, dtype=float)
                out[source] = np.where(np.isfinite(mat), mat, median)
    return out


def plot_stress_test(out, results):
    lookup = {r["model"]: r for r in results}
    tags = [
        ("logistic/class_source/29", "LR (cs/29)"),
        ("logistic/class_source/5", "LR (cs/5)"),
        ("random_forest/class_source/29", "RF (cs/29)"),
        ("random_forest/class_source/5", "RF (cs/5, val)"),
        ("random_forest/class/5", "RF (class/5)"),
        ("random_forest/natural/5", "RF (nat/5)"),
        ("extra_trees/natural/15", "ET (nat/15)"),
    ]
    labels = [t[1] for t in tags]
    x = np.arange(len(tags))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    # Left: FPR comparison (CIRA benign test vs External 10k AliDNS benign)
    cira_fpr = [lookup[t[0]]["cira_benign_fpr"] * 100 for t in tags]
    ext_fpr = [lookup[t[0]]["ext_benign_fpr"] * 100 for t in tags]
    axes[0].bar(x - w / 2, cira_fpr, w, label="CIRA Benign Test (4,239 flows)", color="#1f77b4")
    axes[0].bar(x + w / 2, ext_fpr, w, label="External AliDNS Benign (10,000 flows)", color="#d62728")
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1.1, label="1% FPR target")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=22, ha="right")
    axes[0].set_ylabel("False Positive Rate (%)")
    axes[0].set_title("False Alarms on CIRA vs. External 2022 Benign DoH")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    # Right: Tunnel Recall comparison (CIRA unseen iodine vs External delayed DNScat2)
    io_rec = [lookup[t[0]]["cira_iodine_recall"] * 100 for t in tags]
    dn_rec = [lookup[t[0]]["ext_dnscat2_recall"] * 100 for t in tags]
    axes[1].bar(x - w / 2, io_rec, w, label="CIRA Unseen iodine (46,580 flows)", color="#2ca02c")
    axes[1].bar(x + w / 2, dn_rec, w, label="External Delayed DNScat2 (1,008 flows)", color="#ff7f0e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=22, ha="right")
    axes[1].set_ylabel("Tunnel Recall (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Tunnel Detection: Unseen iodine vs. External Slow DNScat2")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()

    fig.suptitle("External Stress Test: Out-of-Dataset Benign DoH & Delayed C2 Tunnels (Locked CIRA Models)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "external_stress_test.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_shift(out, x_cira_benign, x_ext_benign, x_iodine, x_ext_dnscat2):
    feats = [
        ("PacketLengthMode", "Packet Length Mode (bytes)", False),
        ("PacketLengthMedian", "Packet Length Median (bytes)", False),
        ("PacketLengthStandardDeviation", "Packet Length Std (bytes)", False),
        ("PacketLengthCoefficientofVariation", "Packet Length CoV", False),
        ("Duration", "Flow Duration (s, log1p)", True),
        ("FlowBytesSent", "Flow Bytes Sent (log1p)", True),
    ]
    groups = [
        ("CIRA\nBenign", x_cira_benign, "#2ca02c"),
        ("External\nAliDNS Benign", x_ext_benign, "#17becf"),
        ("CIRA\niodine", x_iodine, "#1f77b4"),
        ("External\nSlow DNScat2", x_ext_dnscat2, "#ff7f0e"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    for ax, (feat, title, use_log) in zip(axes.flat, feats):
        idx = FEATURES.index(feat)
        series = []
        for _, mat, _ in groups:
            vals = mat[:, idx]
            if use_log:
                vals = np.log1p(np.maximum(vals, 0.0))
            series.append(vals)
        bp = ax.boxplot(series, tick_labels=[g[0] for g in groups], showfliers=False, patch_artist=True)
        for patch, (_, _, col) in zip(bp["boxes"], groups):
            patch.set_facecolor(col)
            patch.set_alpha(0.65)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Feature Distribution Check: CIRA vs. External Benign (AliDNS) & External Slow DNScat2", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "external_feature_shift.png", dpi=150, bbox_inches="tight")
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


def build_html_report(out, results, delay_rows, shift_rows):
    lookup = {r["model"]: r for r in results}
    highlights = [
        "dummy/natural/29",
        "logistic/class_source/29",
        "logistic/class_source/5",
        "random_forest/class_source/29",
        "random_forest/class_source/5",
        "random_forest/class/5",
        "random_forest/natural/29",
        "random_forest/natural/5",
        "extra_trees/natural/15",
        "extra_trees/class/10",
    ]
    summary = [lookup[t] for t in highlights]
    rf_cs5 = lookup["random_forest/class_source/5"]
    rf_c5 = lookup["random_forest/class/5"]

    doc = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>Adım 08 — Dış Veri Kümeleriyle Stres Testi</title>
<style>
  body {{ font-family: Segoe UI, Arial, sans-serif; margin: 24px; color: #1a1a1a; line-height: 1.5; }}
  h1, h2 {{ color: #10375c; }}
  .box {{ background: #f4f7fa; border-left: 4px solid #10375c; padding: 14px 18px; margin: 16px 0; }}
  img {{ max-width: 100%; height: auto; border: 1px solid #ddd; margin: 12px 0; }}
  table {{ border-collapse: collapse; font-size: 12.5px; margin: 12px 0 24px 0; width: 100%; }}
  th, td {{ border: 1px solid #ccc; padding: 5px 7px; text-align: left; }}
  th {{ background: #eef3f8; }}
  tr:nth-child(even) {{ background: #fafafa; }}
</style>
</head>
<body>
<h1>DoH Tünelleme Tespiti — Adım 08: Dış Veri Kümeleriyle Stres Testi</h1>
<div class="box">
  <p><b>Amaç:</b> Yalnızca CIRA ile eğitilmiş ve Adım 05 eşikleri kilitlenmiş 46 modeli, eğitimde hiç görülmemiş iki bağımsız dış veri kümesinde test etmek:</p>
  <ul>
    <li><b>Dış Temiz DoH (<code>data/DoH-dataset-main</code>):</b> 2022 Chrome 97 + AliDNS, 1.000 farklı web sitesinden <b>10.000 temiz DoH akışı</b> (siteden 10'ar akış).</li>
    <li><b>Dış Gecikmeli Tünel (<code>data/DNScat2</code>):</b> 2023 Caudron veri kümesi, 500–1000 ms gecikmeli <b>1.008 DNScat2 C2 akışı</b> (birebir 29 CIRA sütunu).</li>
  </ul>
  <p><b>Öne Çıkan Sonuçlar:</b></p>
  <ul>
    <li><code>random_forest/class_source/5</code> (doğrulama seçimi): Dış 10.000 temiz DoH akışında <b>FPR = {rf_cs5['ext_benign_fpr']*100:.2f}%</b> ({rf_cs5['ext_benign_fp']}/10.000 yanlış alarm), dış gecikmeli DNScat2'de <b>Recall = {rf_cs5['ext_dnscat2_recall']*100:.2f}%</b> ({rf_cs5['ext_dnscat2_tp']}/1.008).</li>
    <li><code>random_forest/class/5</code>: Dış 10.000 temiz DoH akışında <b>FPR = {rf_c5['ext_benign_fpr']*100:.2f}%</b> ({rf_c5['ext_benign_fp']}/10.000 yanlış alarm), dış gecikmeli DNScat2'de <b>Recall = {rf_c5['ext_dnscat2_recall']*100:.2f}%</b> ({rf_c5['ext_dnscat2_tp']}/1.008).</li>
  </ul>
  <p><i>Not:</i> 5 özellikli RF modelleri yalnızca kesin matematiksel karşılığı olan <code>PacketLength*</code> ve <code>Duration</code> özelliklerini kullanır; 29 özellikli modellerde <code>ResponseTimeTime*</code> akış içi 0&rarr;1 yön geçişlerinden türetilmiştir.</p>
</div>

<h2>1. Dış Stres Testi Grafikleri</h2>
<img src="external_stress_test.png" alt="External stress test">
<img src="external_feature_shift.png" alt="Feature shift">

<h2>2. Öne Çıkan Modellerin Dış Test Özeti</h2>
{html_table(summary)}

<h2>3. Gecikme Süresine Göre Dış DNScat2 Yakalama Oranı (500–1000 ms)</h2>
{html_table(delay_rows)}

<h2>4. Özellik Dağılımı Karşılaştırması (CIRA vs. Dış Veri)</h2>
{html_table(shift_rows)}

<h2>5. Tüm 46 Koşulun Dış Test Sonuçları</h2>
{html_table(results)}
</body>
</html>
"""
    (out / "dis_test_raporu.html").write_text(doc, encoding="utf-8")


def main():
    manifest = ROOT / "sonuclar/02_capture_split/split_manifest.csv"
    cira_dir = ROOT / "data/CSVs/CSVs"
    step5_dir = ROOT / "sonuclar/05_model_karsilastirma"
    out = ROOT / "sonuclar/08_dis_test"
    out.mkdir(parents=True, exist_ok=True)

    conditions = read_rows(step5_dir / "metrics.csv")
    ranks = read_rows(step5_dir / "shap.csv")

    print("CIRA eğitim verisi yükleniyor...", flush=True)
    data = load_data(cira_dir, manifest)
    x_raw, y, groups = data["train"]
    median = np.nanmedian(x_raw, axis=0)
    x = np.where(np.isfinite(x_raw), x_raw, median)

    cira_test = load_cira_test_subsets(cira_dir, manifest, median)
    x_cira_benign = np.vstack([cira_test["Chrome"], cira_test["Firefox"]])
    x_cira_iodine = cira_test["iodine"]

    x_ext_benign, ext_domains = load_external_benign(
        ROOT / "data/DoH-dataset-main/dataset",
        out / "doh_dataset_main_10k_features.csv",
        median,
    )
    x_ext_dnscat2, ext_delays = load_external_dnscat2(ROOT / "data/DNScat2", median)
    print(f"Dış temiz DoH: {len(x_ext_benign)} akış ({len(set(ext_domains))} domain) | "
          f"Dış gecikmeli DNScat2: {len(x_ext_dnscat2)} akış", flush=True)

    # Feature shift summary table
    shift_rows = []
    for feat in [
        "PacketLengthMode", "PacketLengthMedian", "PacketLengthMean",
        "PacketLengthStandardDeviation", "PacketLengthCoefficientofVariation",
        "Duration", "FlowBytesSent", "FlowBytesReceived",
        "PacketTimeMean", "PacketTimeCoefficientofVariation", "ResponseTimeTimeMedian",
    ]:
        idx = FEATURES.index(feat)
        shift_rows.append(dict(
            feature=feat,
            cira_benign_med=float(np.median(x_cira_benign[:, idx])),
            ext_benign_med=float(np.median(x_ext_benign[:, idx])),
            cira_iodine_med=float(np.median(x_cira_iodine[:, idx])),
            ext_dnscat2_med=float(np.median(x_ext_dnscat2[:, idx])),
        ))
    write_table(out / "external_feature_comparison.csv", shift_rows)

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
    weights = dict(natural=np.ones(len(y)), class_source=weighted)
    weights["class"] = len(y) / (2 * np.bincount(y)[y])

    scaler = StandardScaler().fit(x)
    scaled_x = scaler.transform(x)
    scaled_cira_b = scaler.transform(x_cira_benign)
    scaled_cira_io = scaler.transform(x_cira_iodine)
    scaled_ext_b = scaler.transform(x_ext_benign)
    scaled_ext_dn = scaler.transform(x_ext_dnscat2)

    y_comb_io = np.concatenate([
        np.zeros(len(x_cira_benign) + len(x_ext_benign), dtype=int),
        np.ones(len(x_cira_iodine), dtype=int),
    ])
    y_ext_pair = np.concatenate([
        np.zeros(len(x_ext_benign), dtype=int),
        np.ones(len(x_ext_dnscat2), dtype=int),
    ])

    delay_models = {
        "logistic/class_source/29",
        "logistic/class_source/5",
        "random_forest/class_source/29",
        "random_forest/class_source/5",
        "random_forest/class/5",
        "random_forest/natural/29",
        "random_forest/natural/5",
        "extra_trees/natural/15",
    }

    results = []
    delay_rows = []
    unique_delays = sorted(set(ext_delays), key=int)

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

        if name == "logistic":
            a, cb, cio, eb, edn = scaled_x, scaled_cira_b, scaled_cira_io, scaled_ext_b, scaled_ext_dn
        else:
            a, cb, cio, eb, edn = x, x_cira_benign, x_cira_iodine, x_ext_benign, x_ext_dnscat2

        model = clone(models[name]).fit(a[:, cols], y, sample_weight=weights[mode])
        cutoff = float(row["strict_cutoff"])

        s_cb = model.predict_proba(cb[:, cols])[:, 1]
        s_cio = model.predict_proba(cio[:, cols])[:, 1]
        s_eb = model.predict_proba(eb[:, cols])[:, 1]
        s_edn = model.predict_proba(edn[:, cols])[:, 1]

        a_cb = s_cb > cutoff
        a_cio = s_cio > cutoff
        a_eb = s_eb > cutoff
        a_edn = s_edn > cutoff

        cira_fp = int(a_cb.sum())
        io_tp = int(a_cio.sum())
        ext_fp = int(a_eb.sum())
        ext_dn_tp = int(a_edn.sum())
        ext_fp_domains = len(set(ext_domains[a_eb]))

        # Combined benign (4,239 CIRA + 10,000 external = 14,239) vs iodine (46,580)
        comb_fp = cira_fp + ext_fp
        comb_n_benign = len(x_cira_benign) + len(x_ext_benign)
        comb_io_f1 = 2 * io_tp / (2 * io_tp + comb_fp + (len(x_cira_iodine) - io_tp))
        comb_io_ap = float(average_precision_score(y_comb_io, np.concatenate([s_cb, s_eb, s_cio])))

        # Pure external pair: 10,000 AliDNS benign vs 1,008 delayed DNScat2 (91% benign, realistic!)
        ext_pair_f1 = 2 * ext_dn_tp / (2 * ext_dn_tp + ext_fp + (len(x_ext_dnscat2) - ext_dn_tp)) if (ext_dn_tp + ext_fp) else 0.0
        ext_pair_ap = float(average_precision_score(y_ext_pair, np.concatenate([s_eb, s_edn])))

        results.append(dict(
            model=tag,
            cira_benign_fpr=cira_fp / len(x_cira_benign),
            ext_benign_fp=ext_fp,
            ext_benign_tn=len(x_ext_benign) - ext_fp,
            ext_benign_fpr=ext_fp / len(x_ext_benign),
            ext_benign_fp_domains=ext_fp_domains,
            combined_benign_fpr=comb_fp / comb_n_benign,
            cira_iodine_recall=io_tp / len(x_cira_iodine),
            combined_iodine_f1=comb_io_f1,
            combined_iodine_ap=comb_io_ap,
            ext_dnscat2_tp=ext_dn_tp,
            ext_dnscat2_fn=len(x_ext_dnscat2) - ext_dn_tp,
            ext_dnscat2_recall=ext_dn_tp / len(x_ext_dnscat2),
            ext_realistic_f1=ext_pair_f1,
            ext_realistic_ap=ext_pair_ap,
        ))

        if tag in delay_models:
            for d in unique_delays:
                mask = ext_delays == d
                tp_d = int(a_edn[mask].sum())
                n_d = int(mask.sum())
                delay_rows.append(dict(model=tag, delay_ms=int(d), flows=n_d, detected=tp_d, recall=tp_d / n_d))

        print(f"{tag:30} extBenignFPR={ext_fp/len(x_ext_benign)*100:6.2f}% ({ext_fp:5d}/10000) | "
              f"extDNScat2Rec={ext_dn_tp/len(x_ext_dnscat2)*100:6.2f}% | "
              f"extRealAP={ext_pair_ap:.4f}", flush=True)

    write_table(out / "external_test_metrics.csv", results)
    write_table(out / "ext_dnscat2_by_delay.csv", delay_rows)

    plot_stress_test(out, results)
    plot_feature_shift(out, x_cira_benign, x_ext_benign, x_cira_iodine, x_ext_dnscat2)
    build_html_report(out, results, delay_rows, shift_rows)
    print(f"Tamamlandı: {out}", flush=True)


if __name__ == "__main__":
    main()
