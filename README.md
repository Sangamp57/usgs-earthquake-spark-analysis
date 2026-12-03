# USGS Earthquake Analysis with Apache Spark

This repository contains the code and main outputs for our Big Data Analytics final project. The project looks at how earthquake counts differ by magnitude band across reporting regions in the USGS earthquake catalog.

The same time window is used for every region: January 2000 to 21 November 2026, with a minimum magnitude of 4.0. Regions come from the last comma-separated part of the USGS `place` field, with a small alias table and a pooled `Other regions` group.

## Main question

How do earthquake event counts differ by magnitude band across geographic regions over the same period?

## Data

- Source: USGS FDSN Event Web Service
- Coverage: global, earthquake events, M >= 4.0
- Period: 2000-01-01 to 2026-11-21
- Raw rows: 373,194
- Cleaned rows: 373,193
- One event was dropped because its revised magnitude was below 4.0

The raw CSV and the analysis-ready Spark CSV are included here. The Parquet files and saved Spark models are not included because they are large; the notebook can regenerate them when Hadoop/winutils is configured.

## What is in the repository

- `Project_Group 02_20243120018_20243120027.ipynb` — executed notebook with code, explanations and figures
- `Project_Group 02_20243120018_20243120027.py` — exported Python source
- `analysis_group2.py` — independent pandas cross-check for the Spark results
- `data/raw/earthquakes_2000_to_present.csv` — source extract used for the run
- `data/processed/earthquakes_analysis_ready_spark.csv` — cleaned event table
- `outputs/figures/spark/` — 20 project figures, including the two animated GIFs
- `outputs/tables/spark/` — descriptive tables, validation checks and metadata
- `outputs/training/tables/` — model comparison, threshold and clustering tables
- `outputs/training/predictions/` — a small random-forest test prediction sample
- `requirements.txt` — Python packages used for the run

The written report and presentation are separate submission files and are not part of this repository.

## Main results

- 15 named regions plus `Other regions` cover all 373,193 cleaned events.
- The top 15 named regions account for 63.72% of events; `Other regions` accounts for 36.28%.
- M6.0+ events: 4,004, or 1.07% of the catalog.
- All 13 validation checks passed, including the pandas comparison and independent CSV recount.
- KMeans selected k = 3 with a silhouette score of 0.616.
- Random forest: ROC-AUC 0.710 and PR-AUC 0.028.
- Logistic regression: ROC-AUC 0.542 and PR-AUC 0.011.

The random forest is the stronger of the two classifiers, but the PR-AUC is still low. The classifier is a workflow demonstration, not an earthquake forecasting tool.

## How to run

1. Use Python 3.14.6 and Java 21.
2. Install the packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Start Jupyter from this repository folder.
4. Open `Project_Group 02_20243120018_20243120027.ipynb`.
5. Run `Kernel > Restart & Run All`.

The notebook writes its outputs to `outputs/figures/spark`, `outputs/tables/spark` and `outputs/training`. Parquet writing and model saving need `HADOOP_HOME` with a compatible `winutils.exe` on Windows. If that is not available, the notebook falls back to CSV for the processed table and skips model persistence.

## Limitations

- Region labels come from free text, not standard political or tectonic polygons.
- Catalog completeness and detection can change over time.
- 36.28% of events are pooled as `Other regions`.
- The catalog mixes 23 magnitude types.
- The classifier uses only latitude, longitude and depth, and it should not be read as a forecasting model.

## Team

Group 02, Yunnan University

- PAUDEL SANGAM — 20243120018
- ISLAM MD JIARUL — 20243120027

Course: Big Data Analytics & Application, Autumn 2026
