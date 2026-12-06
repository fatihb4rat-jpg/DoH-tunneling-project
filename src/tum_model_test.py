"""Adım 6: kayıtlı özellik sıralamaları ve eşiklerle 46 koşulun son testi."""
import csv
from pathlib import Path
from io import TextIOWrapper
from zipfile import ZipFile

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    root = Path(__file__).resolve().parents[1]
    from train_sklearn import FEATURES, ARCHIVES, load_data, write_table
    manifest = root / "sonuclar/02_capture_split/split_manifest.csv"
    directory = root / "data/CSVs/CSVs"
    previous = root / "sonuclar/05_model_karsilastirma"
    out = root / "sonuclar/06_iodine_test"
    out.mkdir(parents=True, exist_ok=True)
    conditions = read_rows(previous / "metrics.csv")
    ranks = read_rows(previous / "shap.csv")
    if len({r["model"] for r in conditions}) != 46 or len(conditions) != 46:
        raise ValueError("Adım 5 eksik: 46 farklı koşul bekleniyor.")
    data = load_data(directory, manifest)
    x, y, groups = data["train"]
    v, truth, _ = data["validation"]
    median = np.nanmedian(x, axis=0)
    def clean(matrix):
        return np.where(np.isfinite(matrix), matrix, median)
    x, v = clean(x), clean(v)
    entries = read_rows(manifest)
    test = {}
    for filename, (label, sources) in ARCHIVES.items():
        with ZipFile(directory / filename) as archive:
            for source in sources:
                split = "test_unseen" if source == "iodine" else "test_known"
                matrix = []
                for row in entries:
                    if row["source"] != source or row["split"] != split:
                        continue
                    before = len(matrix)
                    with TextIOWrapper(archive.open(row["capture_id"]), encoding="utf-8-sig", newline="") as stream:
                        for flow in csv.DictReader(stream):
                            if flow["DoH"].strip().lower() == "true":
                                matrix.append([float(flow[k].strip() or "nan") for k in FEATURES])
                    if len(matrix)-before != int(row["doh_true"]):
                        raise ValueError(row["capture_id"])
                test[source] = clean(np.asarray(matrix))
    options = dict(n_estimators=150, max_depth=16, min_samples_leaf=5, random_state=42, n_jobs=-1)
    models = dict(dummy=DummyClassifier(strategy="prior"), logistic=LogisticRegression(max_iter=1000),
                  random_forest=RandomForestClassifier(**options), extra_trees=ExtraTreesClassifier(**options))
    weighted = np.empty(len(y))
    for _, source, label, start, stop in groups:
        n_sources = len({g[1] for g in groups if g[2] == label})
        n_source = sum(g[4]-g[3] for g in groups if g[1] == source)
        weighted[start:stop] = len(y)/(2*n_sources*n_source)
    weights = dict(natural=np.ones(len(y)), class_source=weighted)
    weights["class"] = len(y)/(2*np.bincount(y)[y])
    scaler = StandardScaler().fit(x)
    scaled = [scaler.transform(m) for m in (x,v)]
    scaled_test = {s:scaler.transform(m) for s,m in test.items()}
    results, details = [], []
    for row in conditions:
        tag = row["model"]
        name, mode, k = tag.split("/")
        cols = list(range(len(FEATURES)))
        if int(k) < len(cols):
            ordered = sorted((int(r["rank"]), FEATURES.index(r["feature"])) for r in ranks
                             if r["model"] == f"{name}/{mode}/29")
            cols = [index for rank,index in ordered if rank <= int(k)]
            if len(set(cols)) != int(k):
                raise ValueError(tag)
        a,b = scaled if name == "logistic" else (x,v)
        matrices = scaled_test if name == "logistic" else test
        model = clone(models[name]).fit(a[:,cols], y, sample_weight=weights[mode])
        cutoff = float(row["strict_cutoff"])
        def alarms(matrix):
            return model.predict_proba(matrix[:,cols])[:,1] > cutoff
        check = alarms(b)
        # Scores tied at the cutoff can differ by floating-point summation order.
        reproduced = all(int(check[truth==label].sum()) == int(row[key]) for label,key in [(0,"fp"),(1,"tp")])
        counts = {}
        for source,matrix in matrices.items():
            count = int(alarms(matrix).sum())
            counts[source] = count
            details.append(dict(model=tag, source=source, flows=len(matrix), alarms=count,
                                metric="FPR" if source in ("Firefox","Chrome") else "recall", rate=count/len(matrix)))
        tp = counts["iodine"]
        fp = counts["Firefox"] + counts["Chrome"]
        normals = len(test["Firefox"]) + len(test["Chrome"])
        positives = len(test["iodine"])
        results.append(dict(model=tag, cutoff=cutoff, iodine_tp=tp, iodine_fn=positives-tp,
                            iodine_recall=tp/positives, normal_fp=fp, normal_tn=normals-fp,
                            normal_fpr=fp/normals, validation_counts_match=reproduced,
                            validation_tp=int(check[truth==1].sum()), validation_fp=int(check[truth==0].sum())))
        print(f"{tag:30} iodine {tp}/{positives} | normal FP {fp}/{normals} | doğrulama eşleşmesi {reproduced}",flush=True)
    write_table(out/"test_metrics.csv",results)
    write_table(out/"test_sources.csv",details)
    print(out)


if __name__ == "__main__":
    main()
