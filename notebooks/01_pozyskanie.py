import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import polars as pl
    import urllib.request

    return Path, pl, urllib


@app.cell
def _(Path, urllib):
    BASE_URL = "https://d37ci6vzurychx.cloudfront.net"
    RAW = Path("data/raw")
    RAW.mkdir(parents=True, exist_ok=True)

    datasets = [
        ("trip-data", "fhvhv_tripdata_2026-06.parquet"),
        ("trip-data", "fhvhv_tripdata_2026-07.parquet"),
        ("trip-data", "fhvhv_tripdata_2026-08.parquet"),
        ("misc", "taxi_zone_lookup.csv"),
    ]

    for prefix, filename in datasets:
        target = RAW / filename
        if target.exists():
            print(f"Skipping {filename}, already exists.")
            continue
        url = f"{BASE_URL}/{prefix}/{filename}"
        print(f"Downloading {filename}...")
        try:
            urllib.request.urlretrieve(url, target)
            print(f"Successfully saved to {target}")
        except Exception as e:
            print(f"Failed to download {filename}. Error: {e}")
    return (RAW,)


@app.cell
def _(RAW, pl):
    lf = pl.scan_parquet(
        RAW / "fhvhv_tripdata_*.parquet", include_file_paths="file_path"
    )
    counts_per_file = (
        lf.group_by("file_path")
        .agg(pl.len().alias("row_count"))
        .sort("file_path")
        .collect()
    )
    print(counts_per_file)
    print(
        f"Total rows across all files: {counts_per_file['row_count'].sum():,}"
    )
    return


if __name__ == "__main__":
    app.run()
