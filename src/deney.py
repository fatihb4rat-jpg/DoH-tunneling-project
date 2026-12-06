"""Adım 5. Adım 4 modülünü ve doğrulama ayrımını kullanır."""
from pathlib import Path
from time import perf_counter
import html
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from train_sklearn import FEATURES, evaluate, load_data, write_table


def main():
    import shap
    from sklearn.base import clone
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import StandardScaler
    import matplotlib.pyplot as plt

    out = ROOT / "sonuclar" / "05_model_karsilastirma"
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(ROOT / "data" / "CSVs" / "CSVs", ROOT / "sonuclar/02_capture_split/split_manifest.csv")
    x, y, groups = data["train"]
    v, truth, captures = data["validation"]
    median = np.nanmedian(x, axis=0)
    if not np.isfinite(median).all():
        raise ValueError("Eğitimde tamamen eksik özellik var")
    for matrix in (x, v):
        rows, cols = np.where(np.isnan(matrix))
        matrix[rows, cols] = median[cols]
    options = dict(n_estimators=150, max_depth=16, min_samples_leaf=5, random_state=42, n_jobs=-1)
    models = dict(dummy=DummyClassifier(strategy="prior"), logistic=LogisticRegression(max_iter=1000),
                  random_forest=RandomForestClassifier(**options), extra_trees=ExtraTreesClassifier(**options))
    scaler = StandardScaler().fit(x)
    sample = np.random.default_rng(42).choice(len(x), min(256, len(x)), replace=False)
    modes = {"natural": np.ones(len(y)), "class": len(y)/(2*np.bincount(y)[y])}
    source_weights = modes["class"].copy()
    for _, source, label, start, stop in groups:
        sources = {g[1] for g in groups if g[2] == label}
        count = sum(g[4]-g[3] for g in groups if g[1] == source)
        source_weights[start:stop] = len(y)/(2*len(sources)*count)
    modes["class_source"] = source_weights
    results, rankings, details = [], [], []
    for name, template in models.items():
        a, b = (scaler.transform(x), scaler.transform(v)) if name == "logistic" else (x,v)
        for mode, weights in modes.items():
            if name == "dummy" and mode != "natural":
                continue
            order = np.arange(len(FEATURES))
            for k in ([len(order)] if name == "dummy" else [len(order),5,10,15,20]):
                cols = order[:k]
                tag = f"{name}/{mode}/{k}"
                print(tag, flush=True)
                model = clone(template)
                subset = a[:,cols]
                start = perf_counter()
                model.fit(subset, y, sample_weight=weights)
                elapsed = perf_counter()-start
                metrics, records = evaluate(tag, model.predict_proba(b[:,cols])[:,1], truth, captures, 0.01)
                results.append(dict(**metrics, seconds=elapsed))
                for source in sorted({r["source"] for r in records}):
                    group = [r for r in records if r["source"] == source]
                    flows = sum(r["flows"] for r in group)
                    alarms = sum(r["alarms"] for r in group)
                    details.append(dict(model=tag, source=source, flows=flows, alarms=alarms,
                                        metric="recall" if group[0]["label"] else "FPR", rate=alarms/flows))
                if k == len(FEATURES) and name != "dummy":
                    if name == "logistic":
                        values = shap.LinearExplainer(model, a[sample])(a[sample]).values
                    else:
                        values = shap.TreeExplainer(model)(a[sample]).values[:,:,1]
                    importance = np.abs(values).mean(axis=0)
                    order = np.argsort(-importance, kind="stable")
                    rankings.extend(dict(model=tag, rank=i, feature=FEATURES[j], mean_abs_shap=importance[j])
                                    for i,j in enumerate(order,1))
                write_table(out/"metrics.csv", results)
                write_table(out/"sources.csv", details)
                if rankings:
                    write_table(out/"shap.csv", rankings)
    for name in list(models)[1:]:
        fig, ax = plt.subplots()
        for mode in modes:
            rows = sorted((int(r["model"].split("/")[-1]),r["recall"]) for r in results
                          if r["model"].startswith(f"{name}/{mode}/"))
            ax.plot(*zip(*rows), marker="o", label=mode)
        ax.set(xlabel="Özellik sayısı", ylabel="Tünel yakalama oranı", title=name)
        ax.legend()
        fig.savefig(out/f"{name}.png", bbox_inches="tight")
        plt.close(fig)
    def table(rows):
        def cells(values, tag):
            return "<tr>"+"".join(f"<{tag}>{html.escape(format(v,'.6g') if isinstance(v,float) else str(v))}</{tag}>" for v in values)+"</tr>"
        return "<table border=1>"+cells(rows[0],"th")+"".join(cells(r.values(),"td") for r in rows)+"</table>"
    report = "<meta charset=utf-8><h1>CIRA doğrulama sonuçları</h1><p>Eşik her koşulda doğrulamada en fazla %1 yanlış alarm için seçildi. Iodine nihai teste ayrıldı. SHAP sıralaması eğitim örneklerinden hesaplandı.</p>"
    report += "".join(f'<img src="{n}.png">' for n in list(models)[1:])
    for title, rows in [("Model karşılaştırması",results),("Araç ve tarayıcı sonuçları",details),("Model bazında SHAP",rankings)]:
        report += f"<h2>{title}</h2>"+table(rows)
    (out/"rapor.html").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()

