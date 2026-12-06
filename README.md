# Explainable DoH Tunneling Detection & Feature Reduction

Course project for COMP466 / ISE466 — Introduction to Machine Learning, Fall 2026  
Author: Fatih Berat Bakırtaş, 20230205013

## Overview

This repository contains the code, notebook, slides, and documentation for detecting DNS-over-HTTPS tunneling from encrypted flow statistics, SHAP feature reduction, and external dataset testing.

- Notebook: [`Explainable_DoH_Tunneling_Detection.ipynb`](Explainable_DoH_Tunneling_Detection.ipynb)
- Documentation: [`docs/Documentation.md`](docs/Documentation.md)
- Final Presentation: [`docs/Explainable DoH Tunneling Detection - Final Presentation 1.1.2.pptx`](docs/Explainable%20DoH%20Tunneling%20Detection%20-%20Final%20Presentation%201.1.2.pptx)
- Proposal Presentation: [`docs/Explainable DoH Tunneling Detection & Feature Reduction.pptx`](docs/Explainable%20DoH%20Tunneling%20Detection%20%26%20Feature%20Reduction.pptx)

## Summary of Results

The experiments compare 46 configurations — 1 Dummy baseline plus `LogisticRegression`, `RandomForest`, and `ExtraTrees` across 3 weighting schemes and 5 SHAP feature subset sizes — on capture-grouped splits of `CIRA-CIC-DoHBrw-2020`. All 46,580 `iodine` flows were held out as an unseen tunneling tool, and decision thresholds were locked on validation at `<= 1%` FPR.

During evaluation, SHAP rankings and external tests on `XAKK/DoH-dataset` from 2022 and `Caudron DNScat2` from 2023 exposed a +2-byte packet-length offset in CIRA between benign captures and tunnel captures, including `iodine`, along with `-1` and `-10` error codes. After dropping `PacketLengthMode` and `PacketLengthMedian` to leave 27 features, replacing error codes with `NaN` imputed from training medians, and retraining all 46 configurations, `random_forest/class/27` had the highest validation recall at `99.08%`:

- CIRA known tools `dns2tcp` and `dnscat2`: `99.07%` recall
- CIRA unseen `iodine`: `95.65%` recall, `F1 = 0.9737`, `AP = 0.9989`
- CIRA benign test FPR: `9.04%` overall, `0.14%` on Chrome and `10.82%` on Firefox
- External `XAKK/DoH-dataset`, 10,000 benign flows: `0.00%` FPR
- External `Caudron DNScat2`, 1,008 delayed tunnel flows: `99.80%` recall, `AP = 1.0000`

## Folder Layout

- `Explainable_DoH_Tunneling_Detection.ipynb` — self-contained notebook reproducing the analysis and plots
- `src/` — batch scripts `prepare_data.py`, `make_splits.py`, `train_baseline.py`, `train_sklearn.py`, `deney.py`, `tum_model_test.py`, `hata_analizi.py`, `dis_test.py`, and `temiz_deney.py`
- `sonuclar/` — CSV metrics, figures, and HTML reports from stages `01` through `09`
- `docs/` — final slides, proposal slides, and `Documentation.md`

## Running Locally

Raw datasets in `data/` are excluded via `.gitignore`. Place the CIRA-CIC-DoHBrw-2020 ZIPs in `data/CSVs/CSVs/`, `XAKK/DoH-dataset` in `data/DoH-dataset-main/dataset/`, and `Caudron DNScat2` CSVs in `data/DNScat2/`.

```bash
pip install -r requirements.txt
python src/prepare_data.py --data-dir data/CSVs/CSVs
python src/make_splits.py
python src/train_baseline.py
python src/train_sklearn.py
python src/deney.py
python src/tum_model_test.py
python src/hata_analizi.py
python src/dis_test.py
python src/temiz_deney.py
```
