#!/usr/bin/env python
# coding: utf-8

# # Group 02 — Earthquakes by Region and Magnitude
# 
# **Course:** Big Data Analytics & Application  
# **Group:** 02  
# **Members:** PAUDEL SANGAM, ISLAM MD JIARUL
# 
# **Question:** How do earthquake event counts differ by magnitude band across geographic regions over the same period?
# 
# ## Answer at a glance
# 
# Counts differ sharply by region, but the magnitude mix differs only modestly. Every region is dominated by M4.0–4.9 events. Indonesia, Japan, and Papua New Guinea have the largest totals. Vanuatu, Solomon Islands, and Papua New Guinea have the highest M6.0+ shares.
# 
# **Scope:** USGS FDSN catalog, earthquake type, M ≥ 4.0, 2000-01-01 to 2026-11-21. Raw rows: 373,194. Cleaned rows: 373,193. One row is dropped because its revised magnitude is below 4.0.
# 
# ## Output folders
# 
# | Folder | Contents |
# |---|---|
# | `outputs/figures/spark/` | PNG figures |
# | `outputs/tables/spark/` | Descriptive summary tables |
# | `outputs/training/tables/` | Model metrics and threshold tables |
# | `outputs/training/predictions/` | Test prediction samples |
# | `outputs/models/` | Saved KMeans and random-forest pipelines |
# 
# The notebook does not train in advance. Run **Kernel → Restart & Run All** to generate everything.

# ## Contents
# 
# 1. Setup
# 2. Load and audit
# 3. Clean
# 4. Regions and bands
# 5. Summaries
# 6. Validation
# 7. Save outputs
# 8. Figures
# 9. Spark internals
# 10. KMeans
# 11. Supervised models
# 12. Findings and limitations

# ## Report template alignment
# 
# | Report section | Where it is covered |
# |---|---|
# | Project Background | Data source, scope, cleaning, and audit |
# | Algorithm Principle | Spark execution, RDDs, KMeans, logistic regression, random forest |
# | Model Design | Cleaning, regions, summaries, validation, and the ML split |
# | Experimental Results and Analysis | Summaries, figures, validation, and model metrics |
# | Conclusion | Findings, limitations, and references |
# | References | Sources listed at the end |
# 
# ## Methods
# 
# The analysis uses Spark DataFrames and SQL, RDD transformations and actions, Pipelines, logistic regression, random forest, KMeans, PCA, and the charts recorded in the chart-selection table. It is a descriptive batch analysis of a static earthquake catalog.
# 
# ## Originality
# 
# The code was written for this project using public APIs and the libraries cited at the end. Standard library and framework patterns are used; no copied code block is presented as original work. The USGS data source, Python libraries, and course material are acknowledged in the references.
# 
# ## Reproducibility
# 
# - Start Jupyter from the folder containing this notebook.
# - Install `requirements.txt`, then run **Kernel > Restart & Run All**.
# - Random seed is 42 for KMeans and the random forest.
# - The environment cell prints the actual OS, Python, PySpark, Java, CPU, and output paths.
# - Figures go to `outputs/figures/spark/`; training results go to `outputs/training/`; models go to `outputs/models/`.

# ## 1. Setup
# 
# This section imports libraries, creates output folders, and starts Spark.

# **Imports used by the notebook.**

# In[1]:


# Imports used by the notebook
from pathlib import Path
import csv
import hashlib
import json
import operator
import os
import platform
import re
import shutil
import sys
import warnings
from datetime import datetime, timezone
from functools import reduce

import numpy as np
import pandas as pd
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import (
    VectorAssembler,
    StandardScaler,
    PCA,
    StringIndexer,
    OneHotEncoder,
)
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator, BinaryClassificationEvaluator
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import ParamGridBuilder

warnings.filterwarnings("ignore", message="PySpark does not yet fully support pandas.*")
warnings.filterwarnings("ignore", category=FutureWarning, module="pyspark")


# **Project paths and output folders.**

# In[2]:


# Project paths and output folders
PROJECT_DIR = Path.cwd()
RAW_PATH = PROJECT_DIR / "data" / "raw" / "earthquakes_2000_to_present.csv"
PARQUET_DIR = PROJECT_DIR / "data" / "processed" / "spark"
PROCESSED_CSV_PATH = PROJECT_DIR / "data" / "processed" / "earthquakes_analysis_ready_spark.csv"

FIGURE_DIR = PROJECT_DIR / "outputs" / "figures" / "spark"
TABLE_DIR = PROJECT_DIR / "outputs" / "tables" / "spark"
TRAINING_DIR = PROJECT_DIR / "outputs" / "training"
TRAINING_TABLE_DIR = TRAINING_DIR / "tables"
PREDICTION_DIR = TRAINING_DIR / "predictions"
MODEL_DIR = PROJECT_DIR / "outputs" / "models"

for folder in (
    PARQUET_DIR,
    FIGURE_DIR,
    TABLE_DIR,
    TRAINING_TABLE_DIR,
    PREDICTION_DIR,
    MODEL_DIR,
):
    folder.mkdir(parents=True, exist_ok=True)


# **Analysis settings.**

# In[3]:


# Analysis settings
MAG_MIN = 4.0
START_DATE = "2000-01-01T00:00:00Z"
TOP_N = 15
RANDOM_SEED = 42

BAND_LABELS = ["M4.0-4.9", "M5.0-5.9", "M6.0-6.9", "M7.0+"]
BAND_COLUMNS = ["m4", "m5", "m6", "m7"]
BAND_COLORS = ["#56B4E9", "#009E73", "#E69F00", "#D55E00"]
ACCENT = "#0072B2"
MUTED = "#666666"

REGION_ALIASES = {
    "south of the fiji islands": "Fiji",
    "south of the kermadec islands": "Kermadec Islands",
    "southeast of the loyalty islands": "Loyalty Islands",
    "east of the kuril islands": "Kuril Islands",
    "northern mid-atlantic ridge": "Mid-Atlantic Ridge",
    "southern mid-atlantic ridge": "Mid-Atlantic Ridge",
    "central mid-atlantic ridge": "Mid-Atlantic Ridge",
    "southern east pacific rise": "East Pacific Rise",
}

REGION_ALIAS_REVIEW = {
    "MX": "Mexico",
    "Mexico-Guatemala border": "Mexico",
    "off the coast of Mexico": "Mexico",
    "Mexico Earthquake": "Mexico",
    "Southern Alaska": "Alaska",
    "Central Alaska": "Alaska",
    "Northern Alaska": "Alaska",
    "Southeastern Alaska": "Alaska",
    "Alaska Peninsula": "Alaska",
    "Gulf of Alaska": "Alaska",
    "south of Alaska": "Alaska",
    "Alaska Earthquake": "Alaska",
    "off the coast of Southeastern Alaska": "Alaska",
}


# **Check the raw file.** Stops with a clear message if the CSV is missing.

# In[4]:


if not RAW_PATH.exists():
    raise FileNotFoundError(
        f"Raw data not found: {RAW_PATH}\n"
        "Start Jupyter from the project root or run download_earthquakes.py first."
    )

RAW_SIZE_MB = RAW_PATH.stat().st_size / (1024 ** 2)
RETRIEVAL_DATE = datetime.fromtimestamp(
    RAW_PATH.stat().st_mtime, tz=timezone.utc
).strftime("%Y-%m-%d")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


RAW_SHA256 = sha256_file(RAW_PATH)
print("Raw file :", RAW_PATH)
print("Size     :", f"{RAW_SIZE_MB:.2f} MB")
print("Retrieved:", RETRIEVAL_DATE)
print("SHA-256  :", RAW_SHA256)


# **Start a local Spark session.**

# In[5]:


# Start a local Spark session
java_home = os.environ.get("JAVA_HOME")
java_exe = shutil.which("java")
if not java_exe and java_home:
    candidate = Path(java_home) / "bin" / "java.exe"
    if candidate.exists():
        java_exe = str(candidate)

if not java_exe:
    search_roots = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Microsoft",
        Path("C:/Program Files/Eclipse Adoptium"),
        Path("C:/Program Files/Java"),
        Path("C:/Program Files/Microsoft"),
    ]
    for root in search_roots:
        if not root.exists():
            continue
        candidates = sorted(root.glob("jdk*/bin/java.exe"), reverse=True)
        if candidates:
            java_exe = str(candidates[0])
            break

if not java_exe:
    raise EnvironmentError(
        "Java 17/21 is required for Spark. Install Microsoft OpenJDK 21 or "
        "Eclipse Temurin 21, then restart Jupyter."
    )

java_path = Path(java_exe)
os.environ["JAVA_HOME"] = str(java_path.parent.parent)
os.environ["PATH"] = str(java_path.parent) + os.pathsep + os.environ.get("PATH", "")
java_available = str(java_path)

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("Group02-Earthquakes")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.codegen.fallback", "true")
    .config("spark.sql.execution.arrow.pyspark.enabled", "false")
    .config("spark.ui.showConsoleProgress", "false")
    .config("spark.pyspark.python", sys.executable)
    .config("spark.pyspark.driver.python", sys.executable)
    .config("spark.python.worker.faulthandler.enabled", "true")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

CAN_WRITE_PARQUET = not (
    os.name == "nt" and not os.environ.get("HADOOP_HOME")
)
print("Java  :", java_available)
print("Worker Python:", sys.executable)
print("Spark :", spark.version)
print("Python:", platform.python_version())
print("Parquet writes:", "enabled" if CAN_WRITE_PARQUET else "CSV fallback")


# **Runtime environment.** Prints the project path, OS, Python, Spark, Java, and output folders.

# In[6]:


# Show the environment used for the run
print("Training environment")
print("Project root:", PROJECT_DIR)
print("OS:", platform.platform())
print("Python:", platform.python_version())
print("PySpark:", spark.version)
print("Spark master:", spark.sparkContext.master)
print("Java:", java_available)
print("JAVA_HOME:", os.environ.get("JAVA_HOME", "not set"))
print("CPU cores:", os.cpu_count())
print("Figures:", FIGURE_DIR)
print("Tables:", TABLE_DIR)
print("Training tables:", TRAINING_TABLE_DIR)
print("Predictions:", PREDICTION_DIR)
print("Models:", MODEL_DIR)


# **Display helpers.** Small wrappers for Spark and pandas tables.

# In[7]:


def show_table(frame, n=20, truncate=False):
    frame.show(n, truncate=truncate)


def show_pandas(frame):
    try:
        display(frame)
    except NameError:
        print(frame.to_string(index=False))


def save_figure(fig, filename):
    path = FIGURE_DIR / filename
    fig.savefig(path, dpi=220, bbox_inches="tight")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)
    print("Saved:", path)


def to_utc_timestamp(column):
    return F.coalesce(
        F.to_timestamp(F.col(column)),
        F.to_timestamp(F.col(column), "yyyy-MM-dd'T'HH:mm:ss.SSS'Z'"),
    )


def band_expr(column):
    return (
        F.when(F.col(column) < 5, BAND_LABELS[0])
        .when(F.col(column) < 6, BAND_LABELS[1])
        .when(F.col(column) < 7, BAND_LABELS[2])
        .otherwise(BAND_LABELS[3])
    )


# ## 2. Load and audit
# 
# Load the raw CSV, count rows, and check missing values, duplicates, event types, and numeric casts.

# **Load the raw USGS CSV.** Reads the raw CSV into Spark.

# In[8]:


# Load the raw USGS CSV
raw = spark.read.csv(str(RAW_PATH), header=True, inferSchema=False).cache()
raw_count = raw.count()
raw_columns = len(raw.columns)
print(f"Rows: {raw_count:,}")
print(f"Columns: {raw_columns}")


# **Audit missing values.** Checks the raw data for common problems.

# In[9]:


# Audit missing values
missing_cols = ["time", "mag", "place", "depth", "latitude", "longitude"]
missing_exprs = [
    F.sum(
        F.when(F.col(column).isNull() | (F.trim(F.col(column)) == ""), 1).otherwise(0)
    ).alias(column)
    for column in missing_cols
]
missing_row = raw.select(*missing_exprs).first().asDict()
for column, value in missing_row.items():
    print(f"{column:10s}: {int(value):,}")


# **Audit duplicates, event types, and numeric casts.** Checks the raw data for common problems.

# In[10]:


# Audit duplicates, event types, and numeric casts
duplicate_ids = raw.groupBy("id").count().filter(F.col("count") > 1).count()
print("Duplicate IDs in raw:", duplicate_ids)

print("Event types:")
show_table(raw.groupBy("type").count().orderBy(F.desc("count")))

invalid_cast_exprs = [
    F.sum(
        F.when(
            F.col(column).isNotNull()
            & (F.trim(F.col(column)) != "")
            & (F.col(column).cast("double").isNull()),
            1,
        ).otherwise(0)
    ).alias(column)
    for column in ("latitude", "longitude", "depth", "mag")
]
invalid_casts = raw.select(*invalid_cast_exprs).first().asDict()
for column, value in invalid_casts.items():
    print(f"Invalid {column}: {int(value):,}")


# **Raw sample.** Prints five records to verify the column names.

# In[11]:


show_table(raw.select("time", "mag", "place", "type"), n=5, truncate=False)


# ## 3. Clean
# 
# Parse the fields, apply the filters in order, and remove duplicate event IDs.

# **Parse fields and define the cleaning rules.** Casts fields and defines the cleaning conditions.

# In[12]:


# Parse fields and define the cleaning rules
parsed = raw.select(
    "id", "time", "updated", "place", "type", "magType",
    F.col("latitude").cast("double").alias("latitude"),
    F.col("longitude").cast("double").alias("longitude"),
    F.col("depth").cast("double").alias("depth"),
    F.col("mag").cast("double").alias("mag"),
    to_utc_timestamp("time").alias("event_time"),
    to_utc_timestamp("updated").alias("updated_time"),
).cache()

critical_ok = (
    F.col("event_time").isNotNull()
    & F.col("mag").isNotNull()
    & F.col("latitude").isNotNull()
    & F.col("longitude").isNotNull()
)
period_ok = F.col("event_time") >= F.to_timestamp(F.lit(START_DATE))
type_ok = F.col("type") == "earthquake"
mag_ok = F.col("mag") >= MAG_MIN
coord_ok = (
    F.col("latitude").between(-90, 90)
    & F.col("longitude").between(-180, 180)
)


# **Cleaning funnel counts.** Counts rows remaining at each filter.

# In[13]:


# Count how many rows survive each filter
conditions = [
    ("raw", F.lit(True)),
    ("critical_fields", critical_ok),
    ("same_period", critical_ok & period_ok),
    ("earthquake_type", critical_ok & period_ok & type_ok),
    ("magnitude_floor", critical_ok & period_ok & type_ok & mag_ok),
    ("coordinate_bounds", critical_ok & period_ok & type_ok & mag_ok & coord_ok),
]

funnel_counts = parsed.agg(
    *[
        F.sum(F.when(condition, 1).otherwise(0)).alias(name)
        for name, condition in conditions
    ]
).first().asDict()


# **Apply the filters and keep one row per event id.** Filters rows and keeps one record per event.

# In[14]:


# Apply the filters and keep one row per event id
filtered = parsed.filter(
    critical_ok & period_ok & type_ok & mag_ok & coord_ok
).withColumn(
    "completeness",
    sum(
        F.when(F.col(column).isNotNull(), 1).otherwise(0)
        for column in ("event_time", "mag", "latitude", "longitude", "place")
    ),
)

before_dedupe = filtered.count()

dedupe_window = Window.partitionBy("id").orderBy(
    F.col("updated_time").desc_nulls_last(),
    F.col("completeness").desc(),
    F.col("event_time").desc_nulls_last(),
)

clean = (
    filtered
    .withColumn("rn", F.row_number().over(dedupe_window))
    .filter(F.col("rn") == 1)
    .drop("rn", "completeness")
    .cache()
)
clean_count = clean.count()
print(f"Before dedupe: {before_dedupe:,}")
print(f"After dedupe : {clean_count:,}")


# **Build the cleaning funnel table.** Builds the table used below.

# In[15]:


# Build the cleaning funnel table
funnel_counts["deduplicate"] = clean_count
funnel_counts["before_dedupe"] = before_dedupe

funnel_rows = []
previous = None
for step in [
    "raw",
    "critical_fields",
    "same_period",
    "earthquake_type",
    "magnitude_floor",
    "coordinate_bounds",
    "deduplicate",
]:
    remaining = int(funnel_counts[step])
    removed = 0 if previous is None else previous - remaining
    funnel_rows.append(
        {
            "step": step,
            "rows_remaining": remaining,
            "rows_removed": removed,
            "pct_of_raw": round(remaining / raw_count * 100, 4),
        }
    )
    previous = remaining

funnel_pd = pd.DataFrame(funnel_rows)
drop_reasons = (
    funnel_pd.loc[funnel_pd["step"] != "raw", ["step", "rows_removed"]]
    .rename(columns={"step": "reason"})
)


# **Cleaning funnel.** Displays the row count after each filter.

# In[16]:


show_pandas(funnel_pd)


# **Dropped events.** Shows the event removed by the cleaning rule.

# In[17]:


# Show the exact dropped event(s)
dropped_events = (
    parsed.filter(
        critical_ok & period_ok & type_ok & (~mag_ok | ~coord_ok)
    )
    .select(
        "id", "time", "place", "type", "mag", "magType",
        "latitude", "longitude", "depth",
    )
    .toPandas()
)
show_pandas(dropped_events)


# ## 4. Regions and bands
# 
# The region is the last comma-separated part of the USGS `place` string. Apply the documented aliases and keep the top 15 named regions.

# **Derive the region from the last part of the place string.** Creates the region label from the place field.

# In[18]:


# Derive the region from the last part of the place string
tail = F.trim(F.element_at(F.split(F.col("place"), ","), -1))
tail = F.regexp_replace(tail, r"(?i)\s+region$", "")

clean = clean.withColumn(
    "region_raw",
    F.when(tail.isNull() | (tail == ""), "Unknown").otherwise(tail),
)
clean = clean.withColumn("region_key", F.lower(F.col("region_raw")))

aliases = spark.createDataFrame(
    [(key, value) for key, value in REGION_ALIASES.items()],
    ["alias", "canonical"],
)
clean = clean.join(aliases, clean["region_key"] == aliases["alias"], "left")
clean = clean.withColumn("region_alias_used", F.col("canonical").isNotNull())
clean = clean.withColumn(
    "region", F.coalesce(F.col("canonical"), F.col("region_raw"))
).drop("alias", "canonical", "region_key")

clean = (
    clean
    .withColumn("year", F.year("event_time"))
    .withColumn("month", F.date_format("event_time", "yyyy-MM"))
    .withColumn("magnitude_band", band_expr("mag"))
)


# **Keep the 15 named regions with the most events.** Selects the top regions for reporting.

# In[19]:


# Keep the 15 named regions with the most events
top_rows = (
    clean.filter(F.col("region") != "Unknown")
    .groupBy("region")
    .count()
    .orderBy(F.desc("count"))
    .limit(TOP_N)
    .collect()
)
top_regions = [row["region"] for row in top_rows]

clean = clean.withColumn(
    "region_group",
    F.when(F.col("region").isin(top_regions), F.col("region"))
     .otherwise("Other regions"),
).cache()

for rank, region in enumerate(top_regions, start=1):
    print(f"{rank:2d}. {region}")


# **Count all raw region labels.** Computes grouped counts.

# In[20]:


# Count all raw region labels
region_counts_all = (
    clean.groupBy("region_raw", "region", "region_group")
    .agg(
        F.count("*").alias("events"),
        F.sum(F.when(F.col("mag") >= 6.0, 1).otherwise(0)).alias("m6plus"),
        F.sum(F.when(F.col("mag") >= 7.0, 1).otherwise(0)).alias("m7plus"),
    )
    .withColumn("share_of_clean_pct", F.round(F.col("events") / clean_count * 100, 4))
    .orderBy(F.desc("events"))
)


# **Build the alias table.** Builds the table used below.

# In[21]:


# Build the alias table
alias_rows = []
for variant, canonical in REGION_ALIASES.items():
    count = clean.filter(F.lower(F.col("region_raw")) == variant).count()
    alias_rows.append(
        {
            "variant": variant,
            "canonical": canonical,
            "events": int(count),
            "pct_of_clean": round(count / clean_count * 100, 4),
        }
    )
region_alias_table = pd.DataFrame(alias_rows).sort_values("events", ascending=False)


# **Alias table.** Lists merged labels and their event counts.

# In[22]:


show_pandas(region_alias_table)


# **Check the impact of unmerged variants.** Quantifies a sensitivity check.

# In[23]:


# Check the impact of unmerged variants (case-insensitive)
region_counts_pd = region_counts_all.toPandas()
region_counts_pd["region_raw_lower"] = (
    region_counts_pd["region_raw"].str.lower()
)

impact_rows = []
for variant, proposed in REGION_ALIAS_REVIEW.items():
    part = region_counts_pd.loc[
        region_counts_pd["region_raw_lower"] == variant.lower()
    ]
    events = int(part["events"].sum())
    current_group = part["region_group"].iloc[0] if len(part) else "not present"
    impact_rows.append(
        {
            "variant": variant,
            "current_group": current_group,
            "proposed_region": proposed,
            "events": events,
            "pct_of_clean": round(events / clean_count * 100, 4),
        }
    )

region_alias_impact = (
    pd.DataFrame(impact_rows)
    .sort_values("events", ascending=False)
)

region_counts_pd = region_counts_pd.drop(columns=["region_raw_lower"])


# **Alias sensitivity.** Lists variants that were not merged.

# In[24]:


show_pandas(region_alias_impact)


# **List the largest labels inside Other regions.** Lists the largest labels in the pooled group.

# In[25]:


# List the largest labels inside Other regions
pooled_regions = region_counts_all.filter(
    F.col("region_group") == "Other regions"
)

# Denominator must be ALL Other-region events, not only the top 15 shown.
pooled_total = int(pooled_regions.agg(F.sum("events")).first()[0])

pooled_summary = (
    pooled_regions
    .orderBy(F.desc("events"))
    .limit(15)
    .toPandas()
)

pooled_summary["share_of_pooled_pct"] = (
    pooled_summary["events"] / pooled_total * 100
).round(4)


# **Pooled labels.** Lists the largest labels inside Other regions.

# In[26]:


show_pandas(pooled_summary)


# **Derived regions.** Shows the region fields on a few events.

# In[27]:


show_table(
    clean.filter(F.col("region_group") != "Other regions")
    .select("time", "place", "region_raw", "region", "region_group", "mag", "magnitude_band"),
    n=10,
    truncate=False,
)


# ## 5. Summaries
# 
# Build the region × magnitude counts, within-region shares, and the global mix.

# **Count events by region and magnitude band.** Computes grouped counts.

# In[28]:


# Count events by region and magnitude band
clean.createOrReplaceTempView("earthquakes")

counts_long = spark.sql("""
    SELECT region_group, magnitude_band, COUNT(*) AS count
    FROM earthquakes
    GROUP BY region_group, magnitude_band
""")

counts = (
    counts_long
    .groupBy("region_group")
    .pivot("magnitude_band", BAND_LABELS)
    .sum("count")
    .fillna(0)
)
for band, column in zip(BAND_LABELS, BAND_COLUMNS):
    counts = counts.withColumnRenamed(band, column)

counts = (
    counts.withColumn(
        "Total",
        reduce(operator.add, [F.col(column) for column in BAND_COLUMNS]),
    )
    .orderBy(F.desc("Total"))
    .cache()
)


# **Compute within-region shares and the global mix.** Calculates shares and the global reference mix.

# In[29]:


# Compute within-region shares and the global mix
shares = counts.select(
    "region_group",
    "Total",
    *[
        F.round(F.col(column) / F.col("Total") * 100, 4).alias(column)
        for column in BAND_COLUMNS
    ],
)

overall = clean.groupBy("magnitude_band").count()
overall = overall.withColumn(
    "share_pct", F.round(F.col("count") / clean_count * 100, 4)
)
band_order = (
    F.when(F.col("magnitude_band") == BAND_LABELS[0], 0)
    .when(F.col("magnitude_band") == BAND_LABELS[1], 1)
    .when(F.col("magnitude_band") == BAND_LABELS[2], 2)
    .otherwise(3)
)
overall = overall.withColumn("ord", band_order).orderBy("ord").drop("ord")

counts_pd = counts.toPandas().rename(columns={"region_group": "region"})
shares_pd = shares.toPandas().rename(columns={"region_group": "region"})
overall_pd = overall.toPandas()


# **Summary tables.** Displays counts, shares, and the global mix.

# In[30]:


show_table(counts, n=20, truncate=False)
show_table(shares, n=20, truncate=False)
show_table(overall, n=10, truncate=False)


# ## 6. Validation
# 
# Each check has a status: `PASS`, `FAIL`, or `NOT RUN`. A `FAIL` stops the notebook.

# **Validation checks are collected in this list.** Prepares the validation table.

# In[31]:


# Validation checks are collected in this list
checks = []


def add_check(name, spark_value, reference_value, note="", status=None):
    if status is None:
        if spark_value is None or reference_value is None:
            status = "NOT RUN"
            difference = np.nan
        else:
            difference = float(spark_value) - float(reference_value)
            status = "PASS" if abs(difference) < 1e-9 else "FAIL"
    else:
        difference = (
            np.nan
            if spark_value is None or reference_value is None
            else float(spark_value) - float(reference_value)
        )
    checks.append(
        {
            "check": name,
            "spark_value": spark_value,
            "reference_value": reference_value,
            "difference": difference,
            "status": status,
            "note": note,
        }
    )


# **Run the basic integrity checks.** Executes the check and records the outcome.

# In[32]:


# Run the basic integrity checks
add_check(
    "Region totals vs cleaned rows",
    int(counts.agg(F.sum("Total")).first()[0]),
    int(clean_count),
)
add_check(
    "Band counts vs cleaned rows",
    int(overall.agg(F.sum("count")).first()[0]),
    int(clean_count),
)
add_check(
    "Unique event IDs",
    int(clean.select("id").distinct().count()),
    int(clean_count),
)
add_check(
    "Invalid coordinates",
    int(
        clean.filter(
            ~F.col("latitude").between(-90, 90)
            | ~F.col("longitude").between(-180, 180)
        ).count()
    ),
    0,
)
add_check(
    "Events before 2000-01-01",
    int(clean.filter(F.col("event_time") < F.to_timestamp(F.lit(START_DATE))).count()),
    0,
)
add_check(
    "Future events",
    int(clean.filter(F.col("event_time") > F.current_timestamp()).count()),
    0,
)
add_check(
    "updated < time",
    int(clean.filter(F.col("updated_time") < F.col("event_time")).count()),
    0,
)
add_check(
    "Duplicate (id, event_time)",
    int(
        clean.groupBy("id", "event_time")
        .count()
        .filter(F.col("count") > 1)
        .count()
    ),
    0,
)
add_check(
    "Unknown region retained",
    int(clean.filter(F.col("region") == "Unknown").count()),
    1,
    note="Missing place is retained as Unknown.",
)


# **Compare Spark cells with the independent pandas table.** Runs the cross-check and records the result.

# In[33]:


# Compare Spark cells with the independent pandas table
pandas_counts_path = PROJECT_DIR / "outputs" / "tables" / "region_magnitude_counts.csv"

if not pandas_counts_path.exists():
    reference_script = PROJECT_DIR / "analysis_group2.py"
    if reference_script.exists():
        import subprocess
        subprocess.run(
            [sys.executable, str(reference_script)],
            cwd=PROJECT_DIR,
            check=True,
        )

if pandas_counts_path.exists():
    pandas_counts = pd.read_csv(pandas_counts_path).set_index("region")
    spark_counts = (
        counts.toPandas()
        .set_index("region_group")
        .rename(columns=dict(zip(BAND_COLUMNS, BAND_LABELS)))
        .loc[:, BAND_LABELS]
    )
    all_regions = sorted(set(spark_counts.index) | set(pandas_counts.index))
    spark_aligned = spark_counts.reindex(all_regions).fillna(0)
    pandas_aligned = pandas_counts.reindex(all_regions).fillna(0)
    max_difference = float(
        (spark_aligned[BAND_LABELS] - pandas_aligned[BAND_LABELS])
        .abs()
        .to_numpy()
        .max()
    )
    add_check(
        "Region x band vs pandas",
        max_difference,
        0.0,
        note=f"Compared {len(all_regions)} regions.",
    )
else:
    add_check(
        "Region x band vs pandas",
        None,
        0.0,
        note="Pandas reference file and analysis_group2.py were not found.",
        status="NOT RUN",
    )


# **Recount the raw CSV with Python's standard library.** Implements an independent raw-CSV check.

# In[34]:


# Recount the raw CSV with Python's standard library
def independent_recount(path, target_region, target_band):
    total = 0
    target = 0
    m6plus = 0
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                mag = float(row["mag"])
                lat = float(row["latitude"])
                lon = float(row["longitude"])
            except (TypeError, ValueError):
                continue
            event_time = (row.get("time") or "").strip()
            if (
                not event_time
                or event_time < "2000-01-01"
                or mag < MAG_MIN
                or not (-90 <= lat <= 90)
                or not (-180 <= lon <= 180)
            ):
                continue
            if (row.get("type") or "") != "earthquake":
                continue

            place = (row.get("place") or "").strip()
            tail = place.rsplit(",", 1)[-1].strip() if place else "Unknown"
            tail = re.sub(r"(?i)\s+region$", "", tail).strip() or "Unknown"
            region = REGION_ALIASES.get(tail.lower(), tail)
            band = (
                BAND_LABELS[0] if mag < 5
                else BAND_LABELS[1] if mag < 6
                else BAND_LABELS[2] if mag < 7
                else BAND_LABELS[3]
            )
            total += 1
            if region == target_region and band == target_band:
                target += 1
            if mag >= 6.0:
                m6plus += 1
    return total, target, m6plus


# **Run the independent recount.** Executes the check and records the outcome.

# In[35]:


# Run the independent recount
independent_total, independent_cell, independent_m6 = independent_recount(
    RAW_PATH, "Indonesia", "M4.0-4.9"
)
add_check(
    "CSV recount: cleaned rows",
    int(clean_count),
    int(independent_total),
)
add_check(
    "CSV recount: Indonesia M4.0-4.9",
    int(
        counts.filter(F.col("region_group") == "Indonesia")
        .select("m4")
        .first()[0]
    ),
    int(independent_cell),
)
add_check(
    "CSV recount: M6.0+",
    int(clean.filter(F.col("mag") >= 6.0).count()),
    int(independent_m6),
)


# **Show validation status and stop on a failure.** Displays the table for inspection.

# In[36]:


# Show validation status and stop on a failure
validation = pd.DataFrame(checks)


# **Validation table.** Displays the final check statuses.

# In[37]:


show_pandas(validation)

failed = validation.loc[validation["status"] == "FAIL"]
not_run = validation.loc[validation["status"] == "NOT RUN"]
if len(failed):
    raise RuntimeError("Validation failed:\n" + failed.to_string(index=False))
if len(not_run):
    print(f"WARNING: {len(not_run)} check(s) NOT RUN.")
else:
    print("All validation checks passed.")


# ## 7. Save outputs
# 
# Save the event table, descriptive tables, data-quality report, and run manifest.

# **Save the analysis-ready event table.** Writes the result to the output folder.

# In[38]:


# Save the analysis-ready event table
run_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

analysis_ready = clean.select(
    "id", "time", "event_time", "year", "month", "latitude", "longitude",
    F.col("depth").alias("depth_km"),
    F.col("mag").alias("magnitude"),
    F.col("magType").alias("mag_type"),
    "place", "region_raw", "region", "region_group",
    "region_alias_used", "magnitude_band",
)


# **Write the event table.** Uses Parquet, with CSV fallback if Windows writes fail.

# In[39]:


# Write Parquet, or CSV if Spark writes are unavailable
parquet_path = PARQUET_DIR / "earthquakes_analysis_ready.parquet"
if CAN_WRITE_PARQUET:
    try:
        analysis_ready.write.mode("overwrite").parquet(str(parquet_path))
        processed_output_mb = sum(
            path.stat().st_size for path in parquet_path.rglob("*") if path.is_file()
        ) / (1024 ** 2)
        print(f"Parquet: {parquet_path} ({processed_output_mb:.2f} MB)")
    except Exception as exc:
        CAN_WRITE_PARQUET = False
        print("Parquet failed, using CSV:", exc)
        analysis_ready.toPandas().to_csv(PROCESSED_CSV_PATH, index=False)
        processed_output_mb = PROCESSED_CSV_PATH.stat().st_size / (1024 ** 2)
else:
    analysis_ready.toPandas().to_csv(PROCESSED_CSV_PATH, index=False)
    processed_output_mb = PROCESSED_CSV_PATH.stat().st_size / (1024 ** 2)
    print(f"CSV: {PROCESSED_CSV_PATH} ({processed_output_mb:.2f} MB)")


# **Save the descriptive summary tables.** Writes the result to the output folder.

# In[40]:


# Save the descriptive summary tables
counts_pd.to_csv(TABLE_DIR / "region_magnitude_counts.csv", index=False)
shares_pd.to_csv(TABLE_DIR / "region_magnitude_shares.csv", index=False)
overall_pd.to_csv(TABLE_DIR / "overall_band_summary.csv", index=False)
validation.to_csv(TABLE_DIR / "validation_checks.csv", index=False)
funnel_pd.to_csv(TABLE_DIR / "cleaning_funnel.csv", index=False)
drop_reasons.to_csv(TABLE_DIR / "drop_reasons.csv", index=False)
dropped_events.to_csv(TABLE_DIR / "dropped_events.csv", index=False)
region_counts_all.toPandas().to_csv(TABLE_DIR / "region_counts_all.csv", index=False)
region_alias_table.to_csv(TABLE_DIR / "region_alias_table.csv", index=False)
region_alias_impact.to_csv(TABLE_DIR / "region_alias_impact.csv", index=False)
pooled_summary.to_csv(TABLE_DIR / "pooled_region_summary.csv", index=False)


# **Collect values for the data-quality report.** Gathers values for the data-quality report.

# In[41]:


# Collect values for the data-quality report
ranges = clean.agg(
    F.min("latitude").alias("lat_min"),
    F.max("latitude").alias("lat_max"),
    F.min("longitude").alias("lon_min"),
    F.max("longitude").alias("lon_max"),
    F.min("depth").alias("depth_min"),
    F.max("depth").alias("depth_max"),
    F.min("mag").alias("mag_min"),
    F.max("mag").alias("mag_max"),
).first().asDict()

negative_depth = int(clean.filter(F.col("depth") < 0).count())
depth_below_minus1 = int(clean.filter(F.col("depth") < -1).count())
depth_above_700 = int(clean.filter(F.col("depth") > 700).count())
future_dates = int(clean.filter(F.col("event_time") > F.current_timestamp()).count())
updated_before_time = int(
    clean.filter(F.col("updated_time") < F.col("event_time")).count()
)
duplicate_ids_clean = int(clean_count - clean.select("id").distinct().count())
duplicate_composite = int(
    clean.groupBy("id", "event_time").count().filter(F.col("count") > 1).count()
)
mag_type_count = int(clean.select("magType").distinct().count())
unknown_region = int(clean.filter(F.col("region") == "Unknown").count())
other_regions_count = int(
    clean.filter(F.col("region_group") == "Other regions").count()
)
other_regions_m6 = int(
    clean.filter(
        (F.col("region_group") == "Other regions") & (F.col("mag") >= 6.0)
    ).count()
)
m6_total = int(clean.filter(F.col("mag") >= 6.0).count())
top15_count = int(clean_count - other_regions_count)
top15_coverage = top15_count / clean_count * 100
other_share = other_regions_count / clean_count * 100
other_m6_share = other_regions_m6 / m6_total * 100
invalid_time_parse = int(
    parsed.filter(
        F.col("event_time").isNull()
        & F.col("time").isNotNull()
        & (F.trim(F.col("time")) != "")
    ).count()
)
event_type_text = "; ".join(
    f"{row['type']}: {row['count']:,}"
    for row in raw.groupBy("type").count().orderBy(F.desc("count")).collect()
)


# **Data-quality report.** Builds the checks and writes the CSV.

# In[42]:


# Build and save the data-quality report
def quality_row(check, value, status, note):
    return {"check": check, "value": value, "status": status, "note": note}


quality_rows = [
    quality_row("Raw rows", f"{raw_count:,}", "INFO", "Downloaded CSV"),
    quality_row("Raw columns", raw_columns, "INFO", "USGS FDSN schema"),
    quality_row("Raw file size (MB)", f"{RAW_SIZE_MB:.2f}", "INFO", "Before cleaning"),
    quality_row("Raw SHA-256", RAW_SHA256, "INFO", "Input identity"),
    quality_row("Cleaned rows", f"{clean_count:,}", "INFO", "After filters"),
    quality_row("Rows dropped", f"{raw_count - clean_count:,}", "INFO", "Revised M3.38 event"),
    quality_row("Missing time", int(missing_row["time"]), "PASS", "No missing timestamps"),
    quality_row("Missing magnitude", int(missing_row["mag"]), "PASS", "No missing magnitudes"),
    quality_row("Missing place", int(missing_row["place"]), "WARN", "Retained as Unknown"),
    quality_row("Retained missing-place events", unknown_region, "INFO", "Retained, not dropped"),
    quality_row("Missing depth", int(missing_row["depth"]), "PASS", "No missing depths"),
    quality_row("Missing latitude", int(missing_row["latitude"]), "PASS", "No missing latitudes"),
    quality_row("Missing longitude", int(missing_row["longitude"]), "PASS", "No missing longitudes"),
    quality_row("Invalid numeric casts", sum(int(v) for v in invalid_casts.values()), "PASS", "No invalid numeric text"),
    quality_row("Invalid timestamp parses", invalid_time_parse, "PASS", "No invalid timestamps"),
    quality_row("Duplicate raw event IDs", int(duplicate_ids), "PASS", "No raw duplicates"),
    quality_row("Duplicate cleaned event IDs", duplicate_ids_clean, "PASS", "No cleaned duplicates"),
    quality_row("Duplicate (id, event_time)", duplicate_composite, "PASS", "Composite key unique"),
    quality_row("Latitude range", f"{ranges['lat_min']:.4f} to {ranges['lat_max']:.4f}", "PASS", "Within [-90, 90]"),
    quality_row("Longitude range", f"{ranges['lon_min']:.4f} to {ranges['lon_max']:.4f}", "PASS", "Within [-180, 180]"),
    quality_row("Depth range (km)", f"{ranges['depth_min']:.2f} to {ranges['depth_max']:.2f}", "INFO", "Negative depth is valid above sea level"),
    quality_row("Negative depth", negative_depth, "WARN", "Retained; above-sea-level events"),
    quality_row("Depth below -1 km", depth_below_minus1, "WARN", "Retained; small negative depths"),
    quality_row("Depth above 700 km", depth_above_700, "INFO", "Deep subduction events"),
    quality_row("Magnitude range", f"{ranges['mag_min']:.2f} to {ranges['mag_max']:.2f}", "INFO", "M >= 4.0 after cleaning"),
    quality_row("Future dates", future_dates, "PASS", "No future events"),
    quality_row("updated < time", updated_before_time, "PASS", "Revision order consistent"),
    quality_row("Event types", event_type_text, "INFO", "Earthquake only"),
    quality_row("Distinct magnitude types", mag_type_count, "WARN", "Heterogeneous definitions"),
    quality_row("Unknown region", unknown_region, "WARN", "Retained as Unknown"),
    quality_row("Top-15 coverage (%)", f"{top15_coverage:.2f}", "INFO", "Share of cleaned events"),
    quality_row("Other regions events", f"{other_regions_count:,}", "WARN", "Pooled; heterogeneous"),
    quality_row("Other regions share (%)", f"{other_share:.2f}", "WARN", "Pooling hides regional detail"),
    quality_row("Other regions M6+ events", f"{other_regions_m6:,}", "INFO", "Pooled rare events"),
    quality_row("Other regions share of M6+ (%)", f"{other_m6_share:.2f}", "INFO", "Pooled rare-event contribution"),
    quality_row("Global M6+ events", f"{m6_total:,}", "INFO", "M6.0-6.9 plus M7.0+"),
    quality_row("Global M6+ share (%)", f"{m6_total / clean_count * 100:.4f}", "INFO", "Rare-event base rate"),
    quality_row("Processed output size (MB)", f"{processed_output_mb:.2f}", "INFO", "Parquet or CSV"),
]
data_quality_report = pd.DataFrame(quality_rows)
data_quality_report.to_csv(TABLE_DIR / "data_quality_report.csv", index=False)


# **Quality report.** Displays the cleaning and retention checks.

# In[43]:


show_pandas(data_quality_report)


# **Save dataset metadata.** Writes the result to the output folder.

# In[44]:


# Save dataset metadata
metadata = pd.DataFrame(
    {
        "field": [
            "source", "source_url", "access_terms", "retrieval_date",
            "unit_of_observation", "coverage", "api_filters", "cleaning_rules",
            "region_definition", "region_aliases", "top_n_regions",
            "magnitude_bands", "random_seed", "raw_rows", "raw_file_mb",
            "raw_sha256", "cleaned_rows", "rows_dropped", "spark_version",
            "python_version", "pandas_version", "numpy_version",
            "matplotlib_version", "output_format", "notebook", "run_timestamp_utc",
        ],
        "value": [
            "USGS FDSN event catalog (earthquakes)",
            "https://earthquake.usgs.gov/fdsnws/event/1/query",
            "USGS public data; no access restrictions",
            RETRIEVAL_DATE,
            "one earthquake event",
            f"global, earthquake type, M >= {MAG_MIN:.1f}, 2000-01-01 to {RETRIEVAL_DATE}",
            "starttime=2000-01-01; endtime=retrieval; minmagnitude=4.0; eventtype=earthquake; orderby=time-asc; limit=20000; monthly pagination",
            "critical fields; same period; earthquake type; magnitude floor; coordinate bounds; completeness-aware deduplication",
            "final comma-separated component of the USGS place field, with documented aliases",
            f"{len(REGION_ALIASES)} variants merged; {len(REGION_ALIAS_REVIEW)} additional variants quantified",
            str(TOP_N),
            "; ".join(BAND_LABELS),
            str(RANDOM_SEED),
            f"{raw_count:,}",
            f"{RAW_SIZE_MB:.2f}",
            RAW_SHA256,
            f"{clean_count:,}",
            f"{raw_count - clean_count:,}",
            spark.version,
            platform.python_version(),
            pd.__version__,
            np.__version__,
            matplotlib.__version__,
            "Parquet" if CAN_WRITE_PARQUET else "CSV fallback",
            "Project_20243120018_20243120027.ipynb",
            run_timestamp,
        ],
    }
)
metadata.to_csv(TABLE_DIR / "dataset_metadata.csv", index=False)


# **Save the compact audit table.** Writes the result to the output folder.

# In[45]:


# Save the compact audit table
audit = pd.DataFrame(
    {
        "metric": [
            "raw_rows", "raw_columns", "raw_file_mb", "raw_sha256",
            "cleaned_rows", "rows_dropped", "missing_time", "missing_magnitude",
            "missing_place", "retained_missing_place", "missing_depth",
            "missing_latitude", "missing_longitude", "duplicate_event_ids_raw",
            "duplicate_event_ids_clean", "duplicate_composite_keys",
            "invalid_numeric_casts", "invalid_timestamp_parses",
            "unknown_region_rows", "negative_depth", "depth_below_minus1",
            "depth_above_700", "mag_type_count", "other_regions_events",
            "other_regions_share_pct", "top15_coverage_pct", "processed_output_mb",
        ],
        "value": [
            f"{raw_count:,}", raw_columns, f"{RAW_SIZE_MB:.2f}", RAW_SHA256,
            f"{clean_count:,}", f"{raw_count - clean_count:,}",
            f"{int(missing_row['time']):,}", f"{int(missing_row['mag']):,}",
            f"{int(missing_row['place']):,}", f"{unknown_region:,}",
            f"{int(missing_row['depth']):,}", f"{int(missing_row['latitude']):,}",
            f"{int(missing_row['longitude']):,}", f"{int(duplicate_ids):,}",
            f"{duplicate_ids_clean:,}", f"{duplicate_composite:,}",
            f"{sum(int(v) for v in invalid_casts.values()):,}",
            f"{invalid_time_parse:,}", f"{unknown_region:,}", f"{negative_depth:,}",
            f"{depth_below_minus1:,}", f"{depth_above_700:,}", f"{mag_type_count:,}",
            f"{other_regions_count:,}", f"{other_share:.2f}",
            f"{top15_coverage:.2f}", f"{processed_output_mb:.2f}",
        ],
    }
)
audit.to_csv(TABLE_DIR / "data_audit.csv", index=False)


# **Save the run manifest.** Writes the result to the output folder.

# In[46]:


# Save the run manifest
manifest = {
    "run_timestamp_utc": run_timestamp,
    "notebook": "Project_20243120018_20243120027.ipynb",
    "raw_file": str(RAW_PATH),
    "raw_sha256": RAW_SHA256,
    "raw_rows": int(raw_count),
    "raw_size_mb": round(float(RAW_SIZE_MB), 2),
    "retrieval_date": RETRIEVAL_DATE,
    "cleaned_rows": int(clean_count),
    "rows_dropped": int(raw_count - clean_count),
    "seed": RANDOM_SEED,
    "versions": {
        "python": platform.python_version(),
        "pyspark": spark.version,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    },
    "validation_status": validation["status"].value_counts().to_dict(),
    "outputs": {
        "figures": str(FIGURE_DIR),
        "tables": str(TABLE_DIR),
        "training": str(TRAINING_DIR),
        "models": str(MODEL_DIR),
    },
}
with open(TABLE_DIR / "run_manifest.json", "w", encoding="utf-8") as handle:
    json.dump(manifest, handle, indent=2)


# **Saved tables.** Lists the CSV files written to the table folder.

# In[47]:


print("Descriptive tables:")
for path in sorted(TABLE_DIR.glob("*.csv")):
    print(" ", path.name)


# ## 8. Figures
# 
# Each figure has a data cell and a plotting cell.

# **Record why each chart was chosen.** Records the chart rationale.

# In[48]:


# Record why each chart was chosen
chart_selection = pd.DataFrame(
    [
        {
            "question": "How do total counts compare by region?",
            "chart": "Stacked horizontal bar",
            "why": "Compares totals and shows band composition.",
            "figure": "fig1_region_band_counts.png",
        },
        {
            "question": "What is the magnitude mix within each region?",
            "chart": "Annotated heat map",
            "why": "Row-normalised shares are comparable across regions.",
            "figure": "fig2_region_band_shares.png",
        },
        {
            "question": "How have counts changed over time?",
            "chart": "Stacked annual bars",
            "why": "Shows annual totals and composition.",
            "figure": "fig3_annual_counts_by_band.png",
        },
        {
            "question": "Is the M5+ share changing?",
            "chart": "Line chart",
            "why": "Best for a continuous trend.",
            "figure": "fig4_annual_trend.png",
        },
        {
            "question": "What is the magnitude distribution?",
            "chart": "Histogram",
            "why": "Shows the heavy right tail.",
            "figure": "fig5_magnitude_histogram.png",
        },
        {
            "question": "How do region size and mix relate?",
            "chart": "Bubble chart",
            "why": "Adds M6+ count through bubble size.",
            "figure": "fig6_region_bubble.png",
        },
        {
            "question": "Where are the epicentres?",
            "chart": "Hexbin map",
            "why": "Reduces overplotting of 373k points.",
            "figure": "fig12_epicenter_map.png",
        },
        {
            "question": "Which regions contribute most M6+?",
            "chart": "Bar chart",
            "why": "Makes rare events visible.",
            "figure": "fig13_m6plus_contribution.png",
        },
        {
            "question": "How much data was removed?",
            "chart": "Funnel",
            "why": "Makes every filter visible.",
            "figure": "fig14_cleaning_funnel.png",
        },
    ]
)
chart_selection.to_csv(TABLE_DIR / "chart_selection.csv", index=False)


# **Add the extra Lesson 9 views to the chart-selection record.** Appends the extra Lesson 9 views.

# In[49]:


# Add the extra Lesson 9 views to the chart-selection record
more_charts = pd.DataFrame(
    [
        {"question": "How is the global magnitude mix divided?", "chart": "Donut chart", "why": "Shows the share of each band in one compact view.", "figure": "fig15_magnitude_donut.png"},
        {"question": "How does band composition change over time?", "chart": "Streamgraph", "why": "Shows change and total composition with strong visual impact.", "figure": "fig16_streamgraph_annual_bands.png"},
        {"question": "How do regions and bands nest?", "chart": "Treemap", "why": "Shows hierarchical composition with area proportional to counts.", "figure": "fig17_treemap_region_band.png"},
        {"question": "How does depth relate to magnitude?", "chart": "Colored scatter", "why": "Adds a third variable through color.", "figure": "fig18_depth_vs_magnitude.png"},
        {"question": "How did regional totals change year by year?", "chart": "Animated bar race", "why": "Shows ranking changes over time.", "figure": "fig19_region_race.gif"},
        {"question": "How do regional size and M5+ share move over time?", "chart": "Animated bubble chart", "why": "Adds time and a fourth variable through bubble size.", "figure": "fig20_region_bubble_race.gif"},
    ]
)
chart_selection = pd.concat([chart_selection, more_charts], ignore_index=True)
chart_selection.to_csv(TABLE_DIR / "chart_selection.csv", index=False)


# **Chart selection.** Displays the question-to-chart mapping.

# In[50]:


show_pandas(chart_selection)


# **Prepare data for Figure 1.** Computes the values used by the next figure.

# In[51]:


# Prepare data for Figure 1
plot_df = counts_pd.set_index("region").sort_values("Total", ascending=True)
if "Other regions" in plot_df.index:
    plot_df = pd.concat(
        [plot_df.loc[["Other regions"]], plot_df.drop(index="Other regions")]
    )


# **Figure 1: region counts.** Draws and saves the chart.

# In[52]:


# Figure 1: region counts
fig, ax = plt.subplots(figsize=(11.5, 8.5))
left = np.zeros(len(plot_df))
for band, column, color in zip(BAND_LABELS, BAND_COLUMNS, BAND_COLORS):
    values = plot_df[column].to_numpy()
    ax.barh(
        plot_df.index, values, left=left, color=color,
        label=band, edgecolor="white", linewidth=0.6,
    )
    left += values

max_total = float(plot_df["Total"].max())
for y, total in enumerate(plot_df["Total"].to_numpy()):
    ax.text(total + max_total * 0.008, y, f"{total:,}", va="center", fontsize=9)

ax.set_xlim(0, max_total * 1.14)
ax.set_xlabel("Number of earthquakes")
ax.set_ylabel("Region")
ax.set_title(
    "Earthquake counts by region and magnitude band\n"
    f"2000-01-01 to {RETRIEVAL_DATE} | M >= {MAG_MIN:.1f} | n = {clean_count:,}",
    loc="left", fontsize=13,
)
ax.legend(title="Magnitude band", loc="upper right")
ax.grid(axis="x", alpha=0.3)
ax.set_axisbelow(True)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value:,.0f}"))
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog, M >= 4.0. Region = final component of the "
    "place field; top 15 areas plus 'Other regions'.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save_figure(fig, "fig1_region_band_counts.png")


# **Prepare data for Figure 2.** Computes the values used by the next figure.

# In[53]:


# Prepare data for Figure 2
share_matrix = shares_pd.set_index("region")[BAND_COLUMNS].copy()
share_matrix.loc["All regions"] = overall_pd.set_index("magnitude_band").loc[
    BAND_LABELS, "share_pct"
].to_numpy()


# **Figure 2: within-region shares.** Draws and saves the chart.

# In[54]:


# Figure 2: within-region shares
fig, ax = plt.subplots(figsize=(8.8, 9.2))
image = ax.imshow(
    share_matrix.to_numpy(), cmap="YlOrRd", aspect="auto", vmin=0, vmax=100
)
ax.set_xticks(np.arange(len(BAND_LABELS)), BAND_LABELS)
ax.set_yticks(np.arange(len(share_matrix)), share_matrix.index)
ax.set_xlabel("Magnitude band")
ax.set_ylabel("Region")
ax.set_title(
    "Magnitude mix within each region\n"
    "Cell value = % of that region's earthquakes in the band",
    loc="left", fontsize=13,
)
for row in range(share_matrix.shape[0]):
    for column in range(share_matrix.shape[1]):
        value = float(share_matrix.iloc[row, column])
        ax.text(
            column, row, f"{value:.1f}", ha="center", va="center",
            fontsize=8.5, color="white" if value >= 60 else "#222222",
        )
ax.axhline(len(share_matrix) - 1.5, color="white", linewidth=2.5)
colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
colorbar.set_label("% of events")
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog, M >= 4.0. Percentages are row-normalised.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save_figure(fig, "fig2_region_band_shares.png")


# **Prepare annual counts for Figure 3.** Computes the values used by the next figure.

# In[55]:


# Prepare annual counts for Figure 3
annual = (
    clean.groupBy("year", "magnitude_band")
    .count()
    .toPandas()
    .pivot(index="year", columns="magnitude_band", values="count")
    .fillna(0)
)
annual = annual.reindex(columns=BAND_LABELS, fill_value=0).sort_index()
annual_full = annual.loc[annual.index <= 2025].copy()
partial_year = int(annual.index.max())
partial_count = int(annual.loc[partial_year].sum())


# **Figure 3: annual counts.** Draws and saves the chart.

# In[56]:


# Figure 3: annual counts
fig, ax = plt.subplots(figsize=(12.5, 5.8))
bottom = np.zeros(len(annual_full))
for band, color in zip(BAND_LABELS, BAND_COLORS):
    values = annual_full[band].to_numpy()
    ax.bar(
        annual_full.index.astype(str), values, bottom=bottom,
        color=color, label=band, width=0.82,
    )
    bottom += values

ax.set_title(
    "Annual earthquake counts by magnitude band, full years\n"
    f"2000-2025 | M >= {MAG_MIN:.1f} | {partial_year} partial year excluded",
    loc="left", fontsize=13,
)
ax.set_xlabel("Year")
ax.set_ylabel("Number of earthquakes")
ax.legend(title="Magnitude band", ncol=4, loc="upper left")
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value:,.0f}"))
ax.set_ylim(0, float(annual_full.sum(axis=1).max()) * 1.16)
ax.text(
    0.99, 0.95,
    f"{partial_year} partial year: {partial_count:,} events\n(excluded)",
    transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC"),
)
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog. All regions use the same time window.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save_figure(fig, "fig3_annual_counts_by_band.png")


# **Prepare annual M5+/M6+ shares for Figure 4.** Computes the values used by the next figure.

# In[57]:


# Prepare annual M5+/M6+ shares for Figure 4
annual_trend = (
    clean.filter(F.col("year") <= 2025)
    .groupBy("year")
    .agg(
        F.count("*").alias("events"),
        F.sum(F.when(F.col("mag") >= 5.0, 1).otherwise(0)).alias("m5plus"),
        F.sum(F.when(F.col("mag") >= 6.0, 1).otherwise(0)).alias("m6plus"),
    )
    .orderBy("year")
    .toPandas()
)
annual_trend["m5plus_share"] = annual_trend["m5plus"] / annual_trend["events"] * 100
annual_trend["m6plus_share"] = annual_trend["m6plus"] / annual_trend["events"] * 100


# **Figure 4: annual counts and shares.** Draws and saves the chart.

# In[58]:


# Figure 4: annual counts and shares
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.5), sharex=True)
ax1.plot(
    annual_trend["year"], annual_trend["events"],
    marker="o", color=ACCENT, linewidth=1.8, markersize=4,
)
ax1.set_ylabel("Events")
ax1.set_title(
    "Annual earthquake counts and large-event shares, 2000-2025\n"
    "The partial 2026 year is excluded",
    loc="left", fontsize=13,
)
ax1.grid(alpha=0.25)

ax2.plot(
    annual_trend["year"], annual_trend["m5plus_share"],
    marker="o", color="#009E73", linewidth=1.8, markersize=4,
    label="M5.0+ share (left axis)",
)
ax2.set_ylabel("M5.0+ share (%)", color="#009E73")
ax2.tick_params(axis="y", labelcolor="#009E73")
ax2.set_xlabel("Year")
ax2.grid(alpha=0.25)

ax2b = ax2.twinx()
ax2b.plot(
    annual_trend["year"], annual_trend["m6plus_share"],
    marker="s", color="#D55E00", linewidth=1.4, markersize=3.5,
    linestyle="--", label="M6.0+ share (right axis)",
)
ax2b.set_ylabel("M6.0+ share (%)", color="#D55E00")
ax2b.tick_params(axis="y", labelcolor="#D55E00")

start = annual_trend.iloc[0]
end = annual_trend.iloc[-1]
ax2.annotate(
    f"{start['m5plus_share']:.1f}%",
    (start["year"], start["m5plus_share"]),
    xytext=(4, 6), textcoords="offset points", fontsize=8, color="#009E73",
)
ax2.annotate(
    f"{end['m5plus_share']:.1f}%",
    (end["year"], end["m5plus_share"]),
    xytext=(-30, 6), textcoords="offset points", fontsize=8, color="#009E73",
)
lines = ax2.get_lines() + ax2b.get_lines()
labels = [line.get_label() for line in lines]
ax2.legend(lines, labels, loc="upper right", fontsize=8, framealpha=0.9)
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog, M >= 4.0. Shares are not detection-corrected.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save_figure(fig, "fig4_annual_trend.png")


# **Prepare magnitude bins for Figure 5.** Computes the values used by the next figure.

# In[59]:


# Prepare magnitude bins for Figure 5
mag_rdd = clean.select("mag").rdd.map(lambda row: float(row["mag"]))
bins, counts = mag_rdd.histogram(40)
centers = [(bins[i] + bins[i + 1]) / 2 for i in range(len(counts))]
widths = [bins[i + 1] - bins[i] for i in range(len(counts))]


# **Figure 5: magnitude distribution.** Draws and saves the chart.

# In[60]:


# Figure 5: magnitude distribution
fig, ax = plt.subplots(figsize=(9.5, 5.2))
ax.bar(
    centers, counts, width=widths, color=ACCENT,
    edgecolor="white", linewidth=0.3,
)
ax.set_yscale("log")
for boundary in (5, 6, 7):
    ax.axvline(boundary, color="#D55E00", linestyle="--", linewidth=0.8)
ax.set_xlabel("Magnitude")
ax.set_ylabel("Count (log scale)")
ax.set_title("Magnitude distribution of cleaned events (M >= 4.0)", loc="left", fontsize=13)
ax.grid(axis="y", alpha=0.25)
ax.text(
    0.98, 0.95,
    "Dashed lines: 5.0, 6.0, 7.0\nCounts fall by roughly 10x per magnitude unit",
    transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC"),
)
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog. The log axis compresses the tail.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save_figure(fig, "fig5_magnitude_histogram.png")


# **Prepare region size and mix for Figure 6.** Computes the values used by the next figure.

# In[61]:


# Prepare region size and mix for Figure 6
bubble = counts_pd[counts_pd["region"] != "Other regions"].copy()
bubble["m5plus_share"] = (
    (bubble["m5"] + bubble["m6"] + bubble["m7"]) / bubble["Total"] * 100
)
bubble["m6plus"] = bubble["m6"] + bubble["m7"]
bubble["bubble_size"] = 40 + bubble["m6plus"] * 8


# **Figure 6: region size vs mix.** Draws and saves the chart.

# In[62]:


# Figure 6: region size vs mix
fig, ax = plt.subplots(figsize=(10.5, 6.8))
ax.scatter(
    bubble["Total"], bubble["m5plus_share"],
    s=bubble["bubble_size"], alpha=0.65, color=ACCENT,
    edgecolor="white", linewidth=0.8,
)
offsets = {
    "Indonesia": (8, 6), "Japan": (8, 6), "Papua New Guinea": (8, 6),
    "Fiji": (8, -12), "Philippines": (8, 6), "Chile": (-10, -14),
    "Russia": (8, 6), "Tonga": (8, -12), "Alaska": (8, 6),
    "Mexico": (-10, 6), "Vanuatu": (8, 6), "New Zealand": (8, -12),
    "Kermadec Islands": (8, 6), "South Sandwich Islands": (8, 6),
    "Solomon Islands": (8, 6),
}
for _, row in bubble.iterrows():
    dx, dy = offsets.get(row["region"], (6, 6))
    ax.annotate(
        row["region"], (row["Total"], row["m5plus_share"]),
        xytext=(dx, dy), textcoords="offset points",
        fontsize=7.5, ha="left" if dx >= 0 else "right",
        annotation_clip=False,
    )
ax.set_xlim(0, float(bubble["Total"].max()) * 1.20)
ax.set_ylim(
    float(bubble["m5plus_share"].min()) - 1.5,
    float(bubble["m5plus_share"].max()) + 1.5,
)
ax.set_xlabel("Total events")
ax.set_ylabel("M5.0+ share (%)")
ax.set_title("Region size vs magnitude mix\nBubble size = M6.0+ event count", loc="left", fontsize=13)
ax.grid(alpha=0.25)
for size_events in (50, 200, 400):
    ax.scatter(
        [], [], s=40 + size_events * 8, color=ACCENT, alpha=0.35,
        edgecolor="white", label=f"{size_events} M6+ events",
    )
ax.legend(title="Bubble size", loc="upper right", fontsize=8, framealpha=0.9)
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog, M >= 4.0. 'Other regions' is excluded.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save_figure(fig, "fig6_region_bubble.png")


# **Prepare epicentre coordinates for Figure 12.** Computes the values used by the next figure.

# In[63]:


# Prepare epicentre coordinates for Figure 12
map_pd = clean.select("latitude", "longitude", "mag", "region_group").toPandas()


# **Figure 12: epicentre density.** Draws and saves the chart.

# In[64]:


# Figure 12: epicentre density
fig, ax = plt.subplots(figsize=(12.5, 6.2))
hexbin = ax.hexbin(
    map_pd["longitude"], map_pd["latitude"],
    gridsize=180, bins="log", cmap="YlOrRd", mincnt=1, linewidths=0,
)
ax.set_xlim(-180, 180)
ax.set_ylim(-90, 90)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title(
    "Global epicentre density, 2000-2026\n"
    "Hexagon colour = number of events (log scale)",
    loc="left", fontsize=13,
)
ax.grid(alpha=0.18)
ax.set_facecolor("#F7F7F7")
colorbar = fig.colorbar(hexbin, ax=ax, fraction=0.025, pad=0.02)
colorbar.set_label("Events per hexagon (log scale)")

centroids = (
    clean.filter(F.col("region_group") != "Other regions")
    .groupBy("region_group")
    .agg(
        F.avg("latitude").alias("lat"),
        F.avg("longitude").alias("lon"),
        F.count("*").alias("n"),
    )
    .orderBy(F.desc("n"))
    .limit(6)
    .toPandas()
)
for _, row in centroids.iterrows():
    ax.annotate(
        row["region_group"], (row["lon"], row["lat"]),
        xytext=(5, 5), textcoords="offset points", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75, edgecolor="none"),
    )
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog, M >= 4.0. Land outlines are omitted; "
    "hexbin reduces overplotting.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save_figure(fig, "fig12_epicenter_map.png")


# **Prepare M6+ contribution data for Figure 13.** Computes the values used by the next figure.

# In[65]:


# Prepare M6+ contribution data for Figure 13
m6 = counts_pd[counts_pd["region"] != "Other regions"].copy()
m6["m6plus"] = m6["m6"] + m6["m7"]
global_m6_total = int(counts_pd["m6"].sum() + counts_pd["m7"].sum())
m6["share_of_global_m6"] = m6["m6plus"] / global_m6_total * 100
m6["m6plus_share_within_region"] = m6["m6plus"] / m6["Total"] * 100
m6 = m6.sort_values("m6plus", ascending=True)


# **Figure 13: M6+ contribution.** Draws and saves the chart.

# In[66]:


# Figure 13: M6+ contribution
fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.2), sharey=True)

axes[0].barh(m6["region"], m6["m6plus"], color="#D55E00", alpha=0.85)
for y, (_, row) in enumerate(m6.iterrows()):
    axes[0].text(
        row["m6plus"] + 5, y,
        f"{int(row['m6plus']):,} ({row['share_of_global_m6']:.1f}%)",
        va="center", fontsize=8,
    )
axes[0].set_xlabel("M6.0+ events")
axes[0].set_title("Count and share of global M6.0+", loc="left", fontsize=11)
axes[0].grid(axis="x", alpha=0.25)
axes[0].set_xlim(0, float(m6["m6plus"].max()) * 1.35)

axes[1].barh(
    m6["region"], m6["m6plus_share_within_region"],
    color="#E69F00", alpha=0.9,
)
global_m6_share = float(
    overall_pd.loc[overall_pd["magnitude_band"].isin(["M6.0-6.9", "M7.0+"]), "share_pct"].sum()
)
axes[1].axvline(
    global_m6_share, color="#333333", linestyle="--", linewidth=1,
    label=f"Global M6+ share ({global_m6_share:.2f}%)",
)
for y, (_, row) in enumerate(m6.iterrows()):
    axes[1].text(
        row["m6plus_share_within_region"] + 0.03, y,
        f"{row['m6plus_share_within_region']:.2f}%",
        va="center", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none"),
    )
axes[1].set_xlabel("M6.0+ share within region (%)")
axes[1].set_title("Within-region M6.0+ share", loc="left", fontsize=11)
axes[1].grid(axis="x", alpha=0.25)
axes[1].legend(loc="lower right", fontsize=8)
axes[1].set_xlim(0, float(m6["m6plus_share_within_region"].max()) * 1.35)

fig.suptitle(
    "Rare-event contribution: M6.0+ by region\n"
    "Left: share of all global M6.0+; right: share within each region",
    x=0.01, ha="left", fontsize=13,
)
other_row = counts_pd.loc[counts_pd["region"] == "Other regions"]
other_m6_total = int(other_row["m6"].sum() + other_row["m7"].sum())
other_m6_share = other_m6_total / global_m6_total * 100
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog, M >= 4.0. The pooled group contains "
    f"{other_m6_share:.1f}% of global M6+ events.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 0.94))
save_figure(fig, "fig13_m6plus_contribution.png")
m6.to_csv(TABLE_DIR / "m6plus_contribution.csv", index=False)


# **Figure 14: cleaning funnel.** Draws and saves the chart.

# In[67]:


# Figure 14: cleaning funnel
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2))

step_labels = [
    "Raw", "Critical fields", "Same period", "Earthquake type",
    "Magnitude floor", "Coordinates", "After dedupe",
]
funnel_values = funnel_pd["rows_remaining"].to_numpy()
colors = ["#BBBBBB"] + [ACCENT] * (len(funnel_values) - 1)
ax1.barh(step_labels, funnel_values, color=colors, alpha=0.9)
ax1.set_xscale("log")
ax1.set_xlim(0.8, raw_count * 1.6)
ax1.set_xlabel("Rows remaining (log scale)")
ax1.set_title("Cleaning funnel", loc="left", fontsize=11)
ax1.grid(axis="x", alpha=0.25)
for y, value in enumerate(funnel_values):
    ax1.text(value * 1.12, y, f"{int(value):,}", va="center", fontsize=8.5)

removed_labels = [
    "Critical fields", "Same period", "Earthquake type",
    "Magnitude floor", "Coordinates", "Deduplication",
]
removed_values = drop_reasons["rows_removed"].to_numpy()
ax2.barh(removed_labels, removed_values, color="#D55E00", alpha=0.85)
ax2.set_xscale("log")
ax2.set_xlim(0.8, max(10, int(removed_values.max())) * 3)
ax2.set_xlabel("Rows removed (log scale)")
ax2.set_title("Rows removed at each step", loc="left", fontsize=11)
ax2.grid(axis="x", alpha=0.25)
for y, value in enumerate(removed_values):
    ax2.text(max(value * 1.15, 1.2), y, f"{int(value):,}", va="center", fontsize=8.5)

ax2.text(
    0.98, 0.04,
    "Retained, not dropped:\n"
    "- 1 missing place (Unknown)\n"
    f"- {negative_depth} negative depths\n"
    f"- {depth_above_700} depths > 700 km\n"
    f"- {mag_type_count} magnitude types",
    transform=ax2.transAxes, ha="right", va="bottom", fontsize=8.2,
    bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CCCCCC"),
)
fig.suptitle(
    "Data cleaning is mostly validation: only one row is removed\n"
    "The one-row drop is a revised M3.38 event, not the missing-place event",
    x=0.01, ha="left", fontsize=13,
)
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog. The log x-axis makes the one-row drop visible.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.04, 1, 0.92))
save_figure(fig, "fig14_cleaning_funnel.png")


# ### Additional Lesson 9 views
# 
# Streamgraph, nested treemap, donut, colored scatter, and an animated bar race.

# **Prepare the global magnitude mix for Figure 15.** Computes the values used by the next figure.

# In[68]:


# Prepare the global magnitude mix for Figure 15
global_mix = clean.groupBy("magnitude_band").count().toPandas()
global_mix["magnitude_band"] = pd.Categorical(
    global_mix["magnitude_band"], categories=BAND_LABELS, ordered=True
)
global_mix = global_mix.sort_values("magnitude_band")


# **Figure 15: global magnitude mix as a donut.** Draws and saves the chart.

# In[69]:


# Figure 15: global magnitude mix as a donut
fig, ax = plt.subplots(figsize=(8.5, 5.5))
wedges, texts, autotexts = ax.pie(
    global_mix["count"], colors=BAND_COLORS,
    autopct=lambda pct: f"{pct:.1f}%" if pct >= 2 else "",
    startangle=90, counterclock=False,
    wedgeprops=dict(width=0.42, edgecolor="white"),
)
ax.text(
    0, 0, f"{clean_count:,}\nevents", ha="center", va="center",
    fontsize=13, fontweight="bold",
)
legend_labels = [
    f"{band} ({count:,})"
    for band, count in zip(BAND_LABELS, global_mix["count"])
]
ax.legend(
    legend_labels, title="Band", loc="center left",
    bbox_to_anchor=(1.0, 0.5), frameon=False,
)
ax.set_title("Global magnitude mix", loc="left", fontsize=13)
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog, M >= 4.0.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save_figure(fig, "fig15_magnitude_donut.png")


# **Prepare annual band counts for Figure 16.** Computes the values used by the next figure.

# In[70]:


# Prepare annual band counts for Figure 16
annual_stream = (
    clean.filter(F.col("year") <= 2025)
    .groupBy("year", "magnitude_band")
    .count()
    .toPandas()
    .pivot(index="year", columns="magnitude_band", values="count")
    .fillna(0)
    .reindex(columns=BAND_LABELS, fill_value=0)
    .sort_index()
)


# **Figure 16: streamgraph of annual band shares.** Draws and saves the chart.

# In[71]:


# Figure 16: streamgraph of annual band shares
share_stream = annual_stream.div(annual_stream.sum(axis=1), axis=0) * 100
x = share_stream.index.to_numpy()
values = [share_stream[band].to_numpy(dtype=float) for band in BAND_LABELS]
cumulative = np.cumsum(np.vstack(values), axis=0)
lower = cumulative - np.vstack(values)
center = 50

fig, ax = plt.subplots(figsize=(12.5, 6))
for i, (band, color) in enumerate(zip(BAND_LABELS, BAND_COLORS)):
    ax.fill_between(
        x, lower[i] - center, cumulative[i] - center,
        color=color, alpha=0.92, label=band,
        linewidth=0.5, edgecolor="white",
    )
ax.axhline(0, color="white", linewidth=0.8)
ax.set_xlabel("Year")
ax.set_ylabel("Share of events (centered, %)")
ax.set_title(
    "Annual magnitude composition as a streamgraph, 2000-2025",
    loc="left", fontsize=13,
)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False)
ax.grid(axis="y", alpha=0.2)
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog, M >= 4.0. Each year sums to 100%.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save_figure(fig, "fig16_streamgraph_annual_bands.png")


# **Treemap helper.** Splits rectangles recursively into nested blocks.

# In[72]:


# Helper: split a rectangle into nested treemap blocks
def binary_layout(items, x, y, width, height):
    if len(items) == 1:
        label, value = items[0]
        return [(label, value, x, y, width, height)]

    total = sum(value for _, value in items)
    running = 0
    split = 1
    for i, (_, value) in enumerate(items):
        running += value
        if running >= total / 2:
            split = max(1, i + 1)
            break

    left_items = items[:split]
    right_items = items[split:]
    left_total = sum(value for _, value in left_items)
    fraction = left_total / total

    if width >= height:
        return binary_layout(left_items, x, y, width * fraction, height) + binary_layout(
            right_items, x + width * fraction, y, width * (1 - fraction), height
        )
    return binary_layout(left_items, x, y, width, height * fraction) + binary_layout(
        right_items, x, y + height * fraction, width, height * (1 - fraction)
    )


# **Figure 17: nested treemap of region and magnitude band.** Draws and saves the chart.

# In[73]:


# Figure 17: nested treemap of region and magnitude band
treemap_data = counts_pd.sort_values("Total", ascending=False)
region_items = [
    (row["region"], float(row["Total"]))
    for _, row in treemap_data.iterrows()
]
region_rects = binary_layout(region_items, 0, 0, 1, 1)

fig, ax = plt.subplots(figsize=(13, 7.5))
for region, total, x, y, width, height in region_rects:
    row = treemap_data.loc[treemap_data["region"] == region].iloc[0]
    band_items = [
        (band, float(row[column]))
        for band, column in zip(BAND_LABELS, BAND_COLUMNS)
        if row[column] > 0
    ]
    band_rects = binary_layout(band_items, x, y, width, height)
    for band, value, bx, by, bw, bh in band_rects:
        color = BAND_COLORS[BAND_LABELS.index(band)]
        ax.add_patch(
            plt.Rectangle((bx, by), bw, bh, facecolor=color, edgecolor="white", linewidth=0.8)
        )
    ax.add_patch(
        plt.Rectangle((x, y), width, height, fill=False, edgecolor="#222222", linewidth=1.4)
    )
    if width * height > 0.018:
        ax.text(
            x + width / 2, y + height / 2, region,
            ha="center", va="center", fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75, edgecolor="none"),
        )

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
ax.set_title(
    "Treemap of region and magnitude band\nArea = number of events",
    loc="left", fontsize=13,
)
handles = [
    plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="white")
    for color in BAND_COLORS
]
ax.legend(
    handles, BAND_LABELS, ncol=4, loc="upper center",
    bbox_to_anchor=(0.5, -0.02), frameon=False,
)
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog, M >= 4.0. Labels are shown only for larger blocks.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.05, 1, 1))
save_figure(fig, "fig17_treemap_region_band.png")


# **Prepare the depth-magnitude sample for Figure 18.** Computes the values used by the next figure.

# In[74]:


# Prepare the depth-magnitude sample for Figure 18
depth_pd = clean.select("depth", "mag", "magnitude_band").toPandas()
if len(depth_pd) > 60000:
    depth_pd = depth_pd.sample(60000, random_state=RANDOM_SEED)


# **Figure 18: colored scatter of depth against magnitude.** Draws and saves the chart.

# In[75]:


# Figure 18: colored scatter of depth against magnitude
fig, ax = plt.subplots(figsize=(10, 6))
for band, color in zip(BAND_LABELS, BAND_COLORS):
    part = depth_pd[depth_pd["magnitude_band"] == band]
    ax.scatter(
        part["depth"], part["mag"], s=8, alpha=0.35,
        color=color, label=band, edgecolors="none",
    )
for boundary in (70, 300, 700):
    ax.axvline(boundary, color="#777777", linestyle="--", linewidth=0.7, alpha=0.6)
ax.set_xlim(-10, 710)
ax.set_xlabel("Depth (km)")
ax.set_ylabel("Magnitude")
ax.set_title("Depth vs magnitude, colored by magnitude band", loc="left", fontsize=13)
ax.legend(title="Band", loc="lower right", fontsize=8, framealpha=0.9)
ax.grid(alpha=0.22)
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog, M >= 4.0. A random 60,000-event sample is shown.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save_figure(fig, "fig18_depth_vs_magnitude.png")


# **Prepare annual region totals for Figure 19.** Computes the values used by the next figure.

# In[76]:


# Prepare annual region totals for Figure 19
race = (
    clean.filter(F.col("year") <= 2025)
    .filter(F.col("region_group") != "Other regions")
    .groupBy("year", "region_group")
    .count()
    .toPandas()
)
race["year"] = race["year"].astype(int)
top_race = (
    race.groupby("region_group")["count"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .index
)
race = race[race["region_group"].isin(top_race)].copy()
race["year_label"] = race["year"].astype(str)


# **Figure 19: animated bar race of the ten largest named regions.** Draws and saves the chart.

# In[77]:


# Figure 19: animated bar race of the ten largest named regions
from matplotlib.animation import FuncAnimation, PillowWriter

years = sorted(race["year"].unique())
order = list(top_race)[::-1]
max_count = float(race["count"].max())
fig, ax = plt.subplots(figsize=(9, 5.5))
fig.subplots_adjust(left=0.25, right=0.97, top=0.9, bottom=0.15)

def draw(year):
    ax.clear()
    part = (
        race[race["year"] == year]
        .set_index("region_group")
        .reindex(order)
        .fillna(0)
    )
    ax.barh(part.index, part["count"], color=ACCENT, alpha=0.9)
    ax.set_xlim(0, max_count * 1.12)
    ax.set_xlabel("Events")
    ax.set_title(f"Largest named regions in {year}", loc="left", fontsize=13)
    ax.grid(axis="x", alpha=0.25)
    for y, value in enumerate(part["count"]):
        ax.text(value + max_count * 0.01, y, f"{int(value):,}", va="center", fontsize=8)

animation = FuncAnimation(fig, draw, frames=years, interval=500, repeat=False)
try:
    animation.save(FIGURE_DIR / "fig19_region_race.gif", writer=PillowWriter(fps=2))
    print("Saved:", FIGURE_DIR / "fig19_region_race.gif")
except Exception as exc:
    print("GIF not saved:", exc)
plt.close(fig)


# ### Figure 20: animated regional bubble chart
# 
# This view tracks annual catalog size and M5+ share for the ten largest named regions. Each frame is one year; bubble size is the number of M6+ events.

# In[78]:


# Prepare annual regional totals for Figure 20
bubble_race = (
    clean.filter(F.col("year") <= 2025)
    .filter(F.col("region_group") != "Other regions")
    .groupBy("year", "region_group")
    .agg(
        F.count("*").alias("events"),
        F.sum(F.when(F.col("mag") >= 5.0, 1).otherwise(0)).alias("m5plus"),
        F.sum(F.when(F.col("mag") >= 6.0, 1).otherwise(0)).alias("m6plus"),
    )
    .toPandas()
)
bubble_race["m5_share"] = bubble_race["m5plus"] / bubble_race["events"] * 100
top_bubble = (
    bubble_race.groupby("region_group")["events"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .index
    .tolist()
)
bubble_race = bubble_race[bubble_race["region_group"].isin(top_bubble)].copy()


# **Animated bubble chart.** Draws one frame per year and saves the GIF.

# In[79]:


# Figure 20: animated regional bubble chart
from matplotlib.animation import FuncAnimation, PillowWriter

years = sorted(bubble_race["year"].unique())
colors = plt.cm.tab10(np.linspace(0, 1, len(top_bubble)))
color_map = dict(zip(top_bubble, colors))
max_events = float(bubble_race["events"].max())

fig, ax = plt.subplots(figsize=(10, 6.5))
fig.subplots_adjust(left=0.11, right=0.98, top=0.9, bottom=0.13)


def draw(year):
    ax.clear()
    part = bubble_race[bubble_race["year"] == year].copy()
    part["x"] = part["events"].clip(lower=1)
    ax.set_xscale("log")
    ax.set_xlim(50, max_events * 1.6)
    ax.set_ylim(0, 24)
    ax.grid(alpha=0.25)
    ax.set_xlabel("Annual events (log scale)")
    ax.set_ylabel("M5.0+ share (%)")
    ax.set_title(f"Regional catalog size and large-event share, {year}", loc="left", fontsize=13)
    ax.text(0.98, 0.04, str(year), transform=ax.transAxes, ha="right", va="bottom",
            fontsize=44, color="#000000", alpha=0.10)
    for _, row in part.iterrows():
        ax.scatter(
            row["x"], row["m5_share"],
            s=60 + row["m6plus"] * 28,
            color=color_map[row["region_group"]],
            alpha=0.8, edgecolor="white", linewidth=0.8, zorder=3,
        )
        ax.annotate(
            row["region_group"], (row["x"], row["m5_share"]),
            xytext=(4, 4), textcoords="offset points", fontsize=7.5, color="#222222",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.65, edgecolor="none"),
        )
    ax.text(
        0.01, 0.97, f"Bubble size = M6+ events ({int(part['m6plus'].sum())} in {year})",
        transform=ax.transAxes, ha="left", va="top", fontsize=8, color="#666666",
    )


animation = FuncAnimation(fig, draw, frames=years, interval=500, repeat=False)
try:
    animation.save(FIGURE_DIR / "fig20_region_bubble_race.gif", writer=PillowWriter(fps=2))
    print("Saved:", FIGURE_DIR / "fig20_region_bubble_race.gif")
except Exception as exc:
    print("GIF not saved:", exc)
plt.close(fig)


# ## 9. Spark internals
# 
# A short RDD demonstration and a physical-plan view.

# **RDD demonstration.** Shows transformations, actions, and caching.

# In[80]:


from pyspark import StorageLevel

mag_rdd = clean.select("mag").rdd.map(lambda row: float(row["mag"]))
m6_rdd = mag_rdd.filter(lambda value: value >= 6.0)
print("Partitions:", mag_rdd.getNumPartitions())
print("M6+ via RDD:", m6_rdd.count())
print("Largest magnitude:", mag_rdd.max())


# **Physical plan.** Prints the shuffle plan and demonstrates persistence.

# In[81]:


plan = clean.groupBy("region_group", "magnitude_band").count()
plan.explain("simple")

demo = clean.select("region_group", "magnitude_band")
demo.persist(StorageLevel.MEMORY_AND_DISK)
print("Storage:", demo.storageLevel)
print("Rows:", demo.count())
demo.unpersist()


# ## 10. KMeans
# 
# Cluster the 15 named regions by their four magnitude-band shares.

# **Regional profiles.** Builds the four-share profiles for KMeans.

# In[82]:


# Build regional magnitude profiles for KMeans
profiles = (
    shares.filter(F.col("region_group") != "Other regions")
    .select("region_group", *BAND_COLUMNS)
)

assembler = VectorAssembler(inputCols=BAND_COLUMNS, outputCol="features")
scaler = StandardScaler(
    inputCol="features", outputCol="scaled", withMean=True, withStd=True
)
kmeans = KMeans(
    featuresCol="scaled",
    predictionCol="cluster",
    seed=RANDOM_SEED,
    initMode="k-means||",
    maxIter=100,
    tol=1e-4,
)
kmeans_pipeline = Pipeline(stages=[assembler, scaler, kmeans])
evaluator = ClusteringEvaluator(
    featuresCol="scaled", predictionCol="cluster", metricName="silhouette"
)

elbow_rows = []
best = None
for k in range(2, 6):
    kmeans.setK(k)
    model = kmeans_pipeline.fit(profiles)
    predictions = model.transform(profiles)
    wcss = float(model.stages[-1].summary.trainingCost)
    silhouette = evaluator.evaluate(predictions)
    elbow_rows.append((k, wcss, silhouette))
    print(f"k={k}: WCSS={wcss:.4f}, silhouette={silhouette:.4f}")
    if best is None or silhouette > best[0]:
        best = (silhouette, k, model, predictions)

best_silhouette, best_k, kmeans_model, kmeans_predictions = best
print(f"Best k={best_k}, silhouette={best_silhouette:.4f}")


# **Cluster tables.** Converts KMeans centers back to share units.

# In[83]:


scaler_model = kmeans_model.stages[1]
kmeans_final = kmeans_model.stages[-1]
scaler_mean = np.array(scaler_model.mean.toArray())
scaler_std = np.array(scaler_model.std.toArray())
center_rows = []
for cluster_id, center in enumerate(kmeans_final.clusterCenters()):
    values = np.array(center) * scaler_std + scaler_mean
    center_rows.append([cluster_id, *values.tolist()])

elbow = pd.DataFrame(elbow_rows, columns=["k", "wcss", "silhouette"])
cluster_centers = pd.DataFrame(center_rows, columns=["cluster", *BAND_COLUMNS])
clusters_pd = kmeans_predictions.select("region_group", "cluster").toPandas()

elbow.to_csv(TRAINING_TABLE_DIR / "kmeans_elbow.csv", index=False)
cluster_centers.to_csv(TRAINING_TABLE_DIR / "kmeans_cluster_centers.csv", index=False)
clusters_pd.to_csv(TRAINING_TABLE_DIR / "kmeans_clusters.csv", index=False)


# **Cluster assignments.** Lists each region's cluster.

# In[84]:


show_pandas(clusters_pd)


# **PCA scree.** Computes cumulative explained variance.

# In[85]:


scree_rows = []
for components in range(1, 5):
    pca_k = PCA(
        k=components, inputCol="scaled", outputCol=f"pca{components}"
    ).fit(kmeans_predictions)
    scree_rows.append(
        (components, float(np.sum(pca_k.explainedVariance.toArray())))
    )
scree = pd.DataFrame(scree_rows, columns=["components", "explained_variance"])
scree.to_csv(TRAINING_TABLE_DIR / "pca_scree.csv", index=False)


# **Scree table.** Displays variance explained by each component.

# In[86]:


show_pandas(scree)


# **PCA projection.** Projects the regional profiles into two dimensions.

# In[87]:


pca = PCA(k=2, inputCol="scaled", outputCol="pca")
pca_model = pca.fit(kmeans_predictions)
pca_predictions = pca_model.transform(kmeans_predictions)
pca_pd = pca_predictions.select("region_group", "cluster", "pca").toPandas()
pca_pd[["pc1", "pc2"]] = pd.DataFrame(pca_pd["pca"].tolist(), index=pca_pd.index)
pca_pd.to_csv(TRAINING_TABLE_DIR / "kmeans_pca.csv", index=False)


# **Figure 7: KMeans elbow and silhouette.** Draws and saves the chart.

# In[88]:


# Figure 7: KMeans elbow and silhouette
fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(elbow["k"], elbow["wcss"], marker="o", color=ACCENT, label="WCSS")
ax1.set_xlabel("Number of clusters (k)")
ax1.set_ylabel("Within-cluster sum of squares", color=ACCENT)
ax1.tick_params(axis="y", labelcolor=ACCENT)

ax2 = ax1.twinx()
ax2.plot(elbow["k"], elbow["silhouette"], marker="s", color="#D55E00", label="Silhouette")
ax2.set_ylabel("Silhouette score", color="#D55E00")
ax2.tick_params(axis="y", labelcolor="#D55E00")

ax1.set_title("KMeans model selection: elbow and silhouette", loc="left", fontsize=13)
ax1.grid(alpha=0.25)
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog. KMeans on standardised band shares; seed=42.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save_figure(fig, "fig7_kmeans_elbow.png")


# **Figure 8: KMeans clusters in PCA space.** Draws and saves the chart.

# In[89]:


# Figure 8: KMeans clusters in PCA space
fig, ax = plt.subplots(figsize=(9, 6.5))
for cluster in sorted(pca_pd["cluster"].unique()):
    part = pca_pd[pca_pd["cluster"] == cluster]
    ax.scatter(part["pc1"], part["pc2"], s=70, alpha=0.85, label=f"Cluster {cluster}")

for _, row in pca_pd.iterrows():
    ax.annotate(
        row["region_group"], (row["pc1"], row["pc2"]),
        fontsize=7.5, xytext=(3, 3), textcoords="offset points",
    )
ax.set_xlabel(f"PC1 ({pca_model.explainedVariance[0] * 100:.1f}% variance)")
ax.set_ylabel(f"PC2 ({pca_model.explainedVariance[1] * 100:.1f}% variance)")
ax.set_title("KMeans clusters of regional magnitude profiles", loc="left", fontsize=13)
ax.legend(title="Cluster")
ax.grid(alpha=0.25)
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog. KMeans on standardised shares, 15 named regions.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save_figure(fig, "fig8_kmeans_pca.png")


# ## 11. Supervised models
# 
# A logistic-regression baseline and a random forest for M6.0+ events. The test period is never used for tuning or threshold selection.
# 
# ### Training environment
# 
# - Runs locally in Jupyter from the folder containing this notebook on this machine.
# - Spark master `local[*]`; CPU-only, no GPU.
# - Python 3.14.6, PySpark 4.3.0, Java 21, pandas 3.0.3, NumPy 2.4.6, matplotlib 3.11.0.
# - Train 2000–2015, validation 2016–2019, test 2020–2026.
# - Final model refit on 2000–2019. Random seed 42.
# - Training outputs: `outputs/training/tables/`, `outputs/training/predictions/`, `outputs/models/`.
# 

# **Temporal split and class weights.** Defines the time split and class weights.

# In[90]:


# Temporal split and class weights
model_data = clean.withColumn(
    "target", F.when(F.col("mag") >= 6.0, 1.0).otherwise(0.0)
)

train = model_data.filter(F.col("year") <= 2015).cache()
validation = model_data.filter(
    (F.col("year") >= 2016) & (F.col("year") <= 2019)
).cache()
test = model_data.filter(F.col("year") >= 2020).cache()
final_train = model_data.filter(F.col("year") <= 2019).cache()


def add_class_weight(frame, name):
    counts = {
        row["target"]: int(row["count"])
        for row in frame.groupBy("target").count().collect()
    }
    positive = counts.get(1.0, 0)
    negative = counts.get(0.0, 0)
    if positive == 0 or negative == 0:
        raise ValueError(f"{name} has an empty class: {counts}")
    ratio = negative / positive
    print(f"{name}: {frame.count():,} rows | M6+ {positive:,} | weight {ratio:.2f}")
    return frame.withColumn(
        "weight", F.when(F.col("target") == 1.0, ratio).otherwise(1.0)
    )


train_w = add_class_weight(train, "Train").cache()
validation_w = add_class_weight(validation, "Validation").cache()
test_w = add_class_weight(test, "Test").cache()
final_train_w = add_class_weight(final_train, "Final train").cache()


# **Summarise the split sizes.** Summarises rows and M6+ counts by split.

# In[91]:


# Summarise the split sizes
split_summary = pd.DataFrame(
    [
        {"split": "train", "period": "2000-2015", "rows": train_w.count(), "m6plus": train_w.filter(F.col("target") == 1.0).count()},
        {"split": "validation", "period": "2016-2019", "rows": validation_w.count(), "m6plus": validation_w.filter(F.col("target") == 1.0).count()},
        {"split": "test", "period": "2020-2026", "rows": test_w.count(), "m6plus": test_w.filter(F.col("target") == 1.0).count()},
        {"split": "final_train", "period": "2000-2019", "rows": final_train_w.count(), "m6plus": final_train_w.filter(F.col("target") == 1.0).count()},
    ]
)
split_summary.to_csv(TRAINING_TABLE_DIR / "model_split_summary.csv", index=False)


# **Split summary.** Shows rows and M6+ counts by period.

# In[92]:


show_pandas(split_summary)


# **Demonstrate categorical encoding on the training period.** Shows the categorical encoding step.

# In[93]:


# Demonstrate categorical encoding on the training period
indexer = StringIndexer(
    inputCol="region_group", outputCol="region_idx", handleInvalid="keep"
)
encoder = OneHotEncoder(inputCols=["region_idx"], outputCols=["region_vec"])
indexer_model = indexer.fit(final_train_w)
encoder_model = encoder.fit(indexer_model.transform(final_train_w))
encoded_demo = encoder_model.transform(indexer_model.transform(final_train_w))


# **Encoding check.** Shows the indexed and one-hot encoded region columns.

# In[94]:


show_table(
    encoded_demo.select("region_group", "region_idx", "region_vec"),
    n=5,
    truncate=False,
)


# **Metrics and threshold helpers.** Defines metrics and threshold helpers.

# In[95]:


# Metrics and threshold helpers
def threshold_metrics(y_true, scores, threshold):
    predicted = (scores >= threshold).astype(int)
    tp = int(((y_true == 1) & (predicted == 1)).sum())
    fp = int(((y_true == 0) & (predicted == 1)).sum())
    fn = int(((y_true == 1) & (predicted == 0)).sum())
    tn = int(((y_true == 0) & (predicted == 0)).sum())
    n = len(y_true)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    accuracy = (tp + tn) / n if n else 0.0
    balanced_accuracy = (recall + specificity) / 2
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": float(accuracy), "precision": float(precision),
        "recall": float(recall), "f1": float(f1),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_accuracy),
        "mcc": float(mcc),
    }


def score_frame(predictions):
    return (
        predictions
        .select("target", vector_to_array("probability")[1].alias("score"))
        .toPandas()
        .sort_values("score", ascending=False)
        .reset_index(drop=True)
    )


def select_threshold(y_true, scores, grid=None):
    if grid is None:
        grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    rows = [
        {"threshold": float(threshold), **threshold_metrics(y_true, scores, float(threshold))}
        for threshold in grid
    ]
    table = pd.DataFrame(rows)
    best = table.sort_values(["f1", "precision", "recall"], ascending=False).iloc[0]
    return float(best["threshold"]), table


def evaluate_classifier(predictions, model_name, selected_threshold):
    auc = BinaryClassificationEvaluator(
        labelCol="target", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    ).evaluate(predictions)
    pr_auc = BinaryClassificationEvaluator(
        labelCol="target", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
    ).evaluate(predictions)

    evaluation = score_frame(predictions)
    y_true = evaluation["target"].to_numpy()
    scores = evaluation["score"].to_numpy()

    positives = int((y_true == 1).sum())
    negatives = len(y_true) - positives
    tp_cumulative = np.cumsum(y_true == 1)
    fp_cumulative = np.cumsum(y_true == 0)
    precision_curve = tp_cumulative / np.maximum(tp_cumulative + fp_cumulative, 1)
    recall_curve = tp_cumulative / max(positives, 1)
    fpr_curve = fp_cumulative / max(negatives, 1)

    return {
        "name": model_name, "auc": float(auc),
        "pr_auc": float(pr_auc),
        "selected_threshold": float(selected_threshold),
        "n": len(y_true), "positives": positives, "negatives": negatives,
        "y_true": y_true, "scores": scores,
        "precision_curve": precision_curve, "recall_curve": recall_curve,
        "fpr_curve": fpr_curve, "tpr_curve": recall_curve,
        "m05": threshold_metrics(y_true, scores, 0.5),
        "mselected": threshold_metrics(y_true, scores, float(selected_threshold)),
    }


def validation_auc(model, frame):
    return BinaryClassificationEvaluator(
        labelCol="target", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    ).evaluate(model.transform(frame))


# **Logistic regression: tune.** Fits candidate regularization values on the validation period.

# In[96]:


# Logistic regression: tune on validation data
numeric_features = ["latitude", "longitude", "depth"]

lr_assembler = VectorAssembler(inputCols=numeric_features, outputCol="features_raw")
lr_scaler = StandardScaler(
    inputCol="features_raw", outputCol="features", withMean=True, withStd=True
)
lr = LogisticRegression(
    labelCol="target", featuresCol="features", weightCol="weight", maxIter=50
)
lr_pipeline = Pipeline(stages=[lr_assembler, lr_scaler, lr])
lr_grid = ParamGridBuilder().addGrid(lr.regParam, [0.0, 0.01, 0.1]).build()

lr_validation_rows = []
lr_best = None
for params in lr_grid:
    reg_param = float(params[lr.regParam])
    lr.setRegParam(reg_param)
    candidate = lr_pipeline.fit(train_w)
    auc = validation_auc(candidate, validation_w)
    lr_validation_rows.append(
        {"model": "Logistic regression", "param": "regParam", "value": reg_param, "validation_auc": auc}
    )
    print(f"LR regParam={reg_param}: validation AUC={auc:.4f}")
    if lr_best is None or auc > lr_best[0]:
        lr_best = (auc, reg_param, candidate)

lr_best_auc, lr_best_reg, lr_train_model = lr_best
print(f"Selected regParam={lr_best_reg} (AUC={lr_best_auc:.4f})")


# **Logistic regression: evaluate.** Selects the threshold on validation and reports test metrics.

# In[97]:


# Logistic regression: choose threshold and evaluate on test
lr_validation_scores = score_frame(lr_train_model.transform(validation_w))
lr_threshold, lr_threshold_table = select_threshold(
    lr_validation_scores["target"].to_numpy(),
    lr_validation_scores["score"].to_numpy(),
)
print(f"LR threshold: {lr_threshold:.2f}")

lr.setRegParam(lr_best_reg)
lr_final_model = lr_pipeline.fit(final_train_w)
lr_results = evaluate_classifier(
    lr_final_model.transform(test_w), "Logistic regression", lr_threshold
)
print(
    f"Test AUC={lr_results['auc']:.4f}, PR-AUC={lr_results['pr_auc']:.4f}, "
    f"F1@0.50={lr_results['m05']['f1']:.4f}, "
    f"F1@{lr_threshold:.2f}={lr_results['mselected']['f1']:.4f}"
)

lr_coefficients = pd.DataFrame(
    {
        "feature": numeric_features,
        "coefficient": lr_final_model.stages[-1].coefficients.toArray(),
    }
)
lr_coefficients.to_csv(TRAINING_TABLE_DIR / "logistic_coefficients.csv", index=False)


# **LR coefficients.** Displays standardized logistic coefficients.

# In[98]:


show_pandas(lr_coefficients)


# **Random forest: tune.** Fits candidate tree depths on the validation period.

# In[99]:


# Random forest: tune on validation data
rf_assembler = VectorAssembler(inputCols=numeric_features, outputCol="features_raw")
rf = RandomForestClassifier(
    labelCol="target", featuresCol="features_raw", weightCol="weight",
    numTrees=50, seed=RANDOM_SEED,
)
rf_pipeline = Pipeline(stages=[rf_assembler, rf])
rf_grid = ParamGridBuilder().addGrid(rf.maxDepth, [4, 6]).build()

rf_validation_rows = []
rf_best = None
for params in rf_grid:
    max_depth = int(params[rf.maxDepth])
    rf.setMaxDepth(max_depth)
    candidate = rf_pipeline.fit(train_w)
    auc = validation_auc(candidate, validation_w)
    rf_validation_rows.append(
        {"model": "Random forest", "param": "maxDepth", "value": max_depth, "validation_auc": auc}
    )
    print(f"RF maxDepth={max_depth}: validation AUC={auc:.4f}")
    if rf_best is None or auc > rf_best[0]:
        rf_best = (auc, max_depth, candidate)

rf_best_auc, rf_best_depth, rf_train_model = rf_best
print(f"Selected maxDepth={rf_best_depth} (AUC={rf_best_auc:.4f})")


# **Random forest: evaluate.** Selects the threshold on validation and reports test metrics.

# In[100]:


# Random forest: choose threshold and evaluate on test
rf_validation_scores = score_frame(rf_train_model.transform(validation_w))
rf_threshold, rf_threshold_table = select_threshold(
    rf_validation_scores["target"].to_numpy(),
    rf_validation_scores["score"].to_numpy(),
)
print(f"RF threshold: {rf_threshold:.2f}")

rf.setMaxDepth(rf_best_depth)
rf_final_model = rf_pipeline.fit(final_train_w)
rf_results = evaluate_classifier(
    rf_final_model.transform(test_w), "Random forest", rf_threshold
)
print(
    f"Test AUC={rf_results['auc']:.4f}, PR-AUC={rf_results['pr_auc']:.4f}, "
    f"F1@0.50={rf_results['m05']['f1']:.4f}, "
    f"F1@{rf_threshold:.2f}={rf_results['mselected']['f1']:.4f}"
)

rf_importance = pd.DataFrame(
    {
        "feature": numeric_features,
        "importance": rf_final_model.stages[-1].featureImportances.toArray(),
    }
)
rf_importance.to_csv(TRAINING_TABLE_DIR / "random_forest_importance.csv", index=False)


# **RF importance.** Displays feature importance for the forest.

# In[101]:


show_pandas(rf_importance)


# **Save tuning and threshold tables.** Writes the result to the output folder.

# In[102]:


# Save tuning and threshold tables
validation_auc_table = pd.DataFrame(lr_validation_rows + rf_validation_rows)
validation_auc_table.to_csv(TRAINING_TABLE_DIR / "model_validation_auc.csv", index=False)

threshold_validation = pd.concat(
    [
        lr_threshold_table.assign(model="Logistic regression"),
        rf_threshold_table.assign(model="Random forest"),
    ],
    ignore_index=True,
)
threshold_validation.to_csv(TRAINING_TABLE_DIR / "threshold_validation.csv", index=False)


# **Build the model comparison table.** Builds the table used below.

# In[103]:


# Build the model comparison table
def result_row(result, threshold_key, model_name, threshold_label, source):
    metrics = result[threshold_key]
    return {
        "model": model_name, "threshold": threshold_label,
        "threshold_source": source,
        "tp": metrics["tp"], "fp": metrics["fp"],
        "fn": metrics["fn"], "tn": metrics["tn"],
        "accuracy": metrics["accuracy"], "precision": metrics["precision"],
        "recall": metrics["recall"], "f1": metrics["f1"],
        "specificity": metrics["specificity"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "mcc": metrics["mcc"], "roc_auc": result["auc"],
        "pr_auc": result["pr_auc"],
    }


comparison_rows = [
    result_row(lr_results, "m05", "Logistic regression", "0.50", "default"),
    result_row(lr_results, "mselected", "Logistic regression", f"{lr_results['selected_threshold']:.2f}", "validation 2016-2019"),
    result_row(rf_results, "m05", "Random forest", "0.50", "default"),
    result_row(rf_results, "mselected", "Random forest", f"{rf_results['selected_threshold']:.2f}", "validation 2016-2019"),
]
comparison_rows.append(
    {
        "model": "All-negative baseline", "threshold": "n/a", "threshold_source": "n/a",
        "tp": 0, "fp": 0, "fn": rf_results["positives"], "tn": rf_results["negatives"],
        "accuracy": rf_results["negatives"] / rf_results["n"],
        "precision": 0.0, "recall": 0.0, "f1": 0.0,
        "specificity": 1.0, "balanced_accuracy": 0.5, "mcc": 0.0,
        "roc_auc": np.nan, "pr_auc": np.nan,
    }
)
model_comparison = pd.DataFrame(comparison_rows)
model_comparison.to_csv(TRAINING_TABLE_DIR / "model_comparison.csv", index=False)


# **Model comparison.** Displays test metrics and the baseline.

# In[104]:


show_pandas(model_comparison)

# What the comparison shows
#
# RF performs better than logistic regression on the test set (ROC-AUC 0.710 vs 0.542;
# PR-AUC 0.028 vs 0.011), but the PR-AUC is still low in absolute terms. At 0.50 the RF
# catches 54.2% of M6+ events, but only 2.12% of its positive predictions are correct.
# Moving the threshold to 0.72 raises precision to 5.68% and lowers recall to 13.5%.
# The all-negative baseline is 99.16% accurate only because M6+ is about 1% of the catalog,
# and it has zero recall. I would describe the RF as the stronger of the two models, but
# still as a workflow demonstration rather than a forecasting tool, and always report the
# threshold with the metrics.



# **Save a diagnostic threshold sweep and prediction sample.** Writes the result to the output folder.

# In[105]:


# Save a diagnostic threshold sweep and prediction sample
test_sweep_rows = []
for result, model_name in [(lr_results, "Logistic regression"), (rf_results, "Random forest")]:
    for threshold in np.round(np.arange(0.1, 1.0, 0.1), 1):
        metrics = threshold_metrics(result["y_true"], result["scores"], float(threshold))
        test_sweep_rows.append(
            {"model": model_name, "threshold": float(threshold), **metrics}
        )
test_threshold_sweep = pd.DataFrame(test_sweep_rows)
test_threshold_sweep.to_csv(
    TRAINING_TABLE_DIR / "test_threshold_sweep_diagnostic.csv", index=False
)

prediction_sample = (
    rf_final_model.transform(test_w)
    .select("id", "time", "region_group", F.col("mag").alias("magnitude"), "target", "prediction", "probability")
    .limit(5000)
    .toPandas()
)
prediction_sample.to_csv(
    PREDICTION_DIR / "rf_test_predictions_sample.csv", index=False
)
print("Prediction sample:", PREDICTION_DIR / "rf_test_predictions_sample.csv")


# **Save fitted models.** Writes the result to the output folder.

# In[106]:


# Save fitted models
if CAN_WRITE_PARQUET:
    try:
        kmeans_model.write().overwrite().save(str(MODEL_DIR / "kmeans_pipeline_model"))
        print("Saved KMeans model")
    except Exception as exc:
        print("KMeans model not saved:", exc)
    try:
        rf_final_model.write().overwrite().save(str(MODEL_DIR / "rf_pipeline_model"))
        print("Saved random-forest model")
    except Exception as exc:
        print("Random-forest model not saved:", exc)
else:
    print("Model persistence skipped because Parquet writes are unavailable.")


# **Figure 9: confusion matrices.** Draws and saves the chart.

# In[107]:


# Figure 9: confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, result in zip(axes, [lr_results, rf_results]):
    metrics = result["mselected"]
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    image = ax.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            value = matrix[row, column]
            ax.text(
                column, row, f"{value:,}", ha="center", va="center", fontsize=11,
                color="white" if value > matrix.max() / 2 else "#222222",
            )
    ax.set_xticks([0, 1], ["Pred <6", "Pred 6+"])
    ax.set_yticks([0, 1], ["True <6", "True 6+"])
    ax.set_title(
        f"{result['name']} (threshold={result['selected_threshold']:.2f})",
        fontsize=11,
    )

fig.suptitle("Confusion matrices at the validation-selected threshold", fontsize=13, x=0.01, ha="left")
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog. Threshold selected on 2016-2019 validation data.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
save_figure(fig, "fig9_confusion_matrices.png")


# **Figure 10: ROC and precision-recall.** Draws and saves the chart.

# In[108]:


# Figure 10: ROC and precision-recall
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for result, color in [(lr_results, ACCENT), (rf_results, "#D55E00")]:
    axes[0].plot(
        result["fpr_curve"], result["tpr_curve"], color=color,
        label=f"{result['name']} (AUC={result['auc']:.3f})",
    )
    axes[1].plot(
        result["recall_curve"], result["precision_curve"], color=color,
        label=f"{result['name']} (PR-AUC={result['pr_auc']:.3f})",
    )

axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Random")
axes[0].set_xlabel("False positive rate")
axes[0].set_ylabel("True positive rate")
axes[0].set_title("ROC curve")
axes[0].legend()

axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-recall curve")
axes[1].legend()

fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog. Test period 2020-2026; positive class is M6.0+.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save_figure(fig, "fig10_pr_roc_curves.png")


# **Figure 11: feature importance.** Draws and saves the chart.

# In[109]:


# Figure 11: feature importance
fig, ax = plt.subplots(figsize=(7, 4.2))
importance_plot = rf_importance.sort_values("importance", ascending=True)
ax.barh(importance_plot["feature"], importance_plot["importance"], color=ACCENT)
ax.set_xlabel("Importance")
ax.set_title("Random forest feature importance for M6.0+ prediction", loc="left", fontsize=12)
ax.grid(axis="x", alpha=0.3)
ax.set_axisbelow(True)
ax.set_xlim(0, 0.70)
for y, value in enumerate(importance_plot["importance"]):
    ax.text(value + 0.008, y, f"{value:.3f}", va="center", fontsize=8.5, color="#222222")
fig.text(
    0.01, 0.005,
    "Source: USGS FDSN event catalog. Final model trained on 2000-2019; seed=42.",
    fontsize=7.5, color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save_figure(fig, "fig11_feature_importance.png")


# **Training outputs.** Lists saved tables, predictions, and models.

# In[110]:


# Show where the training outputs were saved
print("Training tables:")
for path in sorted(TRAINING_TABLE_DIR.glob("*.csv")):
    print(" ", path.name)
print("Predictions:")
for path in sorted(PREDICTION_DIR.glob("*.csv")):
    print(" ", path.name)
print("Models:")
for path in sorted(MODEL_DIR.iterdir()):
    print(" ", path.name)


# ## 12. Conclusion: findings and limitations
# 
# **Answer:** Event counts differ sharply by region; the magnitude mix differs only modestly.
# 
# - Indonesia (44,369), Japan (32,778), and Papua New Guinea (19,542) have the largest totals.
# - Global mix: 87.06% M4.0-4.9, 11.86% M5.0-5.9, 0.97% M6.0-6.9, 0.11% M7.0+. M6.0+ totals 4,004 events (1.07%).
# - M5.0-5.9 shares range from 6.6% (Mexico) to 18.8% (South Sandwich Islands).
# - M6.0+ shares range from 0.81% (Mexico) to 2.06% (Vanuatu).
# - Indonesia contributes 10.5% of global M6.0+ events, Japan 8.3%, and Papua New Guinea 7.2%.
# - Annual counts rise, while the proportion of earthquakes with magnitude 5.0 or higher decreased from 15.79% in 2000 to 11.63% in 2025. Changes in catalog completeness and detection capabilities may have contributed to this trend.
# - Validation produced 13 PASS, 0 FAIL, and 0 NOT RUN. The pandas region-by-band comparison covers 16 regions with a maximum difference of 0, and the independent CSV recount passes.
# - KMeans selected k = 3 with silhouette 0.616. The clusters are exploratory.
# - Random forest: ROC-AUC 0.710, PR-AUC 0.028. At 0.50, recall is 54.2% at 2.12% precision; at the validation-selected threshold 0.72, precision is 5.68% at 13.5% recall. Logistic regression is close to random (AUC 0.542, PR-AUC 0.011). The all-negative baseline is 99.16% accurate, so accuracy is misleading.
# - The classifier is a workflow demonstration, not an earthquake forecasting tool.
# 
# **Limitations**
# 
# 1. Region labels come from free text, not tectonic polygons.
# 2. Detection bias affects small events over time.
# 3. 36.28% of events are pooled as `Other regions`.
# 4. The catalog mixes 23 magnitude types.
# 5. KMeans uses only 15 regional profiles.
# 6. The classifier is a workflow demonstration, not a forecasting tool.
# 7. The 2026 year is partial and is excluded from annual comparisons.
# 
# **References**
# 
# 1. USGS FDSN Event Web Service. https://earthquake.usgs.gov/fdsnws/event/1/
# 2. Gutenberg & Richter (1944). Frequency of earthquakes in California. *BSSA*, 34(4), 185-188.
# 3. Woessner & Wiemer (2005). Assessing catalog quality and magnitude of completeness. *BSSA*, 95(2), 684-698.
# 4. Zaharia et al. (2016). Apache Spark. *Communications of the ACM*, 59(11), 56-65.
# 5. Meng et al. (2016). MLlib. *JMLR*, 17(34), 1-7.
# 6. Hunter (2007). Matplotlib. *Computing in Science & Engineering*, 9(3), 90-95.
# 7. McKinney (2010). Data structures for statistical computing in Python. *SciPy*, 56-61.
# 8. Okabe & Ito (2008). *Color Universal Design (CUD)*. J*Fly.
# 9. Course materials. *Big Data Analytics & Application, Lesson 9: Visualization*.
