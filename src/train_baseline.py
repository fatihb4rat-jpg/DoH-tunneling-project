"""CIRA Layer 2 baselines, evaluated only on the saved validation captures."""
import argparse
import csv
import hashlib
import json
import time
from io import TextIOWrapper
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from prepare_data import ARCHIVES, write_table

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["Duration", "FlowBytesSent", "FlowSentRate", "FlowBytesReceived", "FlowReceivedRate"]
for family in ("PacketLength", "PacketTime", "ResponseTimeTime"):
    FEATURES.extend(family + stat for stat in ("Variance", "StandardDeviation", "Mean", "Median",
                    "Mode", "SkewFromMedian", "SkewFromMode", "CoefficientofVariation"))


def load_data(directory, manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        entries = list(csv.DictReader(stream))
    if len({e["capture_id"] for e in entries}) != len(entries):
        raise ValueError("Duplicate capture ID")
    data = {}
    for split in ("train", "validation"):
        selected = [e for e in entries if e["split"] == split]
        size = sum(int(e["doh_true"]) for e in selected)
        x = np.empty((size, len(FEATURES)))
        y = np.empty(size, dtype=int)
        meta = []
        offset = 0
        for filename, (label, sources) in ARCHIVES.items():
            with ZipFile(directory / filename) as archive:
                for e in selected:
                    if e["source"] not in sources:
                        continue
                    path = e["capture_id"]
                    if e["source"] == "iodine" or int(e["label"]) != label or PurePosixPath(path).parts[:3] != ("CSVs", e["source"], "Separate"):
                        raise ValueError(f"Invalid development capture: {path}")
                    start = offset
                    with archive.open(path) as member, TextIOWrapper(member, encoding="utf-8-sig", newline="") as stream:
                        reader = csv.reader(stream)
                        header = next(reader)
                        indices = [header.index(name) for name in FEATURES]
                        flag = header.index("DoH")
                        for row in reader:
                            if row and row[flag].strip().lower() == "true":
                                x[offset] = [float(row[i].strip() or "nan") for i in indices]
                                offset += 1
                    if offset - start != int(e["doh_true"]):
                        raise ValueError(f"Manifest count mismatch: {path}")
                    y[start:offset] = label
                    meta.append((path, e["source"], label, start, offset))
        if offset != size or set(y) != {0, 1}:
            raise ValueError(f"Incomplete {split} data")
        x[~np.isfinite(x)] = np.nan
        data[split] = x, y, meta
    return data


def fit_logistic(x, y):
    # Mean binary log loss plus L2 penalty, with unpenalized intercept (C=1).
    n = len(y)
    def objective(params):
        weights = params[:-1]
        logits = x @ weights + params[-1]
        residual = expit(logits) - y
        loss = np.logaddexp(0, (1 - 2*y) * logits).mean() + weights @ weights / (2*n)
        grad = np.r_[(x.T @ residual + weights) / n, residual.mean()]
        return loss, grad
    fit = minimize(objective, np.zeros(x.shape[1]+1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 1000, "ftol": 1e-11})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit


def evaluate(name, scores, y, meta, target_fpr):
    # Strict cutoff handles tied scores without exceeding the empirical FP budget.
    normal = np.sort(scores[y == 0])[::-1]
    budget = int(len(normal) * target_fpr)
    cutoff = float(normal[budget])
    alarm = scores > cutoff
    tp = int(alarm[y == 1].sum())
    fp = int(alarm[y == 0].sum())
    positives = int(y.sum())
    order = np.argsort(-scores)
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(y)-1]
    cum_tp = np.cumsum(y[order])[ends]
    ap = np.sum(np.diff(np.r_[0, cum_tp]) / positives * cum_tp / (ends+1))
    metrics = dict(model=name, strict_cutoff=cutoff, tp=tp, fp=fp, fn=positives-tp,
                   tn=len(normal)-fp, recall=tp/positives, fpr=fp/len(normal),
                   f1=2*tp/(positives+tp+fp), average_precision=float(ap))
    captures = []
    for path, source, label, start, stop in meta:
        captures.append(dict(model=name, capture_id=path, source=source, label=label,
                             flows=stop-start, alarms=int(alarm[start:stop].sum())))
    return metrics, captures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data"/"CSVs"/"CSVs")
    parser.add_argument("--manifest", type=Path, default=ROOT/"sonuclar"/"02_capture_split"/"split_manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"sonuclar"/"03_egitim_hatti")
    parser.add_argument("--target-fpr", type=float, default=0.01)
    args = parser.parse_args()
    if not 0 <= args.target_fpr < 1:
        parser.error("--target-fpr must be in [0, 1)")
    data = load_data(args.data_dir, args.manifest)
    x, y, _ = data["train"]
    v, truth, meta = data["validation"]
    missing = {"train": np.isnan(x).sum(axis=0).tolist(), "validation": np.isnan(v).sum(axis=0).tolist()}
    median = np.nanmedian(x, axis=0)
    if not np.isfinite(median).all():
        raise ValueError("Feature missing throughout training")
    for matrix in (x, v):
        rows, cols = np.where(np.isnan(matrix))
        matrix[rows, cols] = median[cols]
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    x -= mean
    x /= scale
    v -= mean
    v /= scale
    started = time.perf_counter()
    fit = fit_logistic(x, y)
    seconds = time.perf_counter() - started
    results, captures = [], []
    for name, scores in [("dummy_prior", np.full(len(v), y.mean())),
                         ("logistic", expit(v @ fit.x[:-1] + fit.x[-1]))]:
        metrics, details = evaluate(name, scores, truth, meta, args.target_fpr)
        results.append(metrics)
        captures.extend(details)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_table(out/"validation_metrics.csv", results)
    write_table(out/"validation_captures.csv", captures)
    sources = []
    for model in ("dummy_prior", "logistic"):
        for source in sorted({r["source"] for r in captures}):
            group = [r for r in captures if r["source"] == source and r["model"] == model]
            flows = sum(r["flows"] for r in group)
            alarms = sum(r["alarms"] for r in group)
            sources.append(dict(model=model, source=source, flows=flows, alarms=alarms,
                                metric="recall" if group[0]["label"] else "FPR", rate=alarms/flows))
    write_table(out/"validation_sources.csv", sources)
    record = dict(features=FEATURES, train_rows=len(y), validation_rows=len(truth),
                  target_fpr=args.target_fpr, manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  missing=missing, median=median.tolist(), mean=mean.tolist(), scale=scale.tolist(),
                  weights=fit.x[:-1].tolist(), intercept=float(fit.x[-1]), iterations=int(fit.nit),
                  logistic_fit_seconds=seconds, decision_rule="score > strict_cutoff", metrics=results)
    (out/"run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(results)
    print(sources)


if __name__ == "__main__":
    main()
