r"""Independent pandas cross-check for the Group 02 earthquake analysis.

This script is deliberately separate from Spark. It applies the same documented
cleaning and region rules to the raw USGS CSV and writes the region-by-band
tables used by the notebook's cross-engine validation.

Run from the project root:
    .\.venv\Scripts\python.exe analysis_group2.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent
RAW_PATH = PROJECT / "data" / "raw" / "earthquakes_2000_to_present.csv"
TABLE_DIR = PROJECT / "outputs" / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)

BAND_LABELS = ["M4.0-4.9", "M5.0-5.9", "M6.0-6.9", "M7.0+"]
MAG_MIN = 4.0
TOP_N = 15

# Keep these aliases identical to the notebook.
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


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw data not found: {RAW_PATH}")

    # Read as text first so numeric parsing is explicit and auditable.
    df = pd.read_csv(RAW_PATH, dtype=str, keep_default_na=False)
    required = {"time", "updated", "latitude", "longitude", "depth", "mag", "place", "type", "id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing raw columns: {sorted(missing)}")

    df["event_time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df["updated_time"] = pd.to_datetime(df["updated"], utc=True, errors="coerce")
    for column in ("latitude", "longitude", "depth", "mag"):
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Same period, event type, magnitude floor, and coordinate bounds.
    df = df[
        df["event_time"].notna()
        & (df["event_time"] >= pd.Timestamp("2000-01-01", tz="UTC"))
        & (df["type"] == "earthquake")
        & (df["mag"] >= MAG_MIN)
        & df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
        & df["mag"].notna()
        & df["latitude"].notna()
        & df["longitude"].notna()
    ].copy()

    # Completeness-aware de-duplication, matching the notebook's rule.
    df["_completeness"] = (
        df[["time", "mag", "latitude", "longitude", "place"]]
        .replace("", pd.NA)
        .notna()
        .sum(axis=1)
    )
    df = (
        df.sort_values(
            ["updated_time", "_completeness", "event_time"],
            ascending=[False, False, False],
            na_position="last",
        )
        .drop_duplicates(subset=["id"], keep="first")
        .drop(columns="_completeness")
    )

    # Region = final comma-separated component of the USGS place field.
    tail = df["place"].fillna("").str.rsplit(",", n=1).str[-1].str.strip()
    tail = tail.str.replace(r"(?i)\s+region$", "", regex=True).str.strip()
    tail = tail.replace("", "Unknown").fillna("Unknown")
    df["region_raw"] = tail
    df["region"] = (
        df["region_raw"].str.lower().map(REGION_ALIASES).fillna(df["region_raw"])
    )

    top_regions = df["region"].value_counts().head(TOP_N).index.tolist()
    df["region_group"] = df["region"].where(
        df["region"].isin(top_regions), "Other regions"
    )

    df["magnitude_band"] = pd.cut(
        df["mag"],
        bins=[MAG_MIN - 1e-6, 4.999, 5.999, 6.999, float("inf")],
        labels=BAND_LABELS,
        right=True,
    )

    # Region x band counts.
    counts = (
        df.groupby(["region_group", "magnitude_band"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=BAND_LABELS, fill_value=0)
    )
    order = [region for region in top_regions if region in counts.index]
    if "Other regions" in counts.index:
        order.append("Other regions")
    counts = counts.reindex(order).fillna(0).astype(int)
    counts["Total"] = counts.sum(axis=1)
    counts = counts.sort_values("Total", ascending=False)
    counts.index.name = "region"
    counts.to_csv(TABLE_DIR / "region_magnitude_counts.csv")

    # Within-region shares.
    shares = counts[["Total", *BAND_LABELS]].copy()
    for band in BAND_LABELS:
        shares[band] = (shares[band] / shares["Total"] * 100).round(4)
    shares = shares.rename(columns={"Total": "Total events"})
    shares.index.name = "region"
    shares.to_csv(TABLE_DIR / "region_magnitude_shares.csv")

    # Full label list, for pooling transparency.
    all_counts = (
        df["region"]
        .value_counts()
        .rename_axis("region")
        .reset_index(name="events")
    )
    all_counts["share_pct"] = (
        all_counts["events"] / len(df) * 100
    ).round(4)
    all_counts["in_top_n"] = all_counts["region"].isin(top_regions)
    all_counts.to_csv(TABLE_DIR / "region_counts_all.csv", index=False)

    m6plus = int((df["mag"] >= 6.0).sum())
    print(f"Cleaned rows: {len(df):,}")
    print(f"M6.0+ events: {m6plus:,}")
    print(f"Top {TOP_N}: {', '.join(top_regions)}")
    print("Wrote:")
    for name in (
        "region_magnitude_counts.csv",
        "region_magnitude_shares.csv",
        "region_counts_all.csv",
    ):
        print("  ", TABLE_DIR / name)


if __name__ == "__main__":
    main()
