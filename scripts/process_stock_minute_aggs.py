#!/usr/bin/env python3
"""
Convert Polygon Stocks Minute Aggregates (Flat Files) CSV.gz to EST-normalized parquet.

Inputs
- A date range to process files from the raw download directory.

Outputs
- Parquet files in data/processed/stocks_min/YYYY/MM/YYYY-MM-DD.parquet

Example
  python scripts/process_stock_minute_aggs.py --start-date 2023-01-01 --end-date 2023-02-01
"""
from __future__ import annotations

import argparse
import os
import pathlib
from datetime import datetime, timedelta

import pandas as pd


def process_file(input_gz: str, output_parquet: str) -> None:
    """Reads a stock data CSV.gz, processes it, and saves it as a Parquet file."""
    if not os.path.exists(input_gz):
        print(f"Input file not found, skipping: {input_gz}")
        return

    # Read CSV.gz
    df = pd.read_csv(
        input_gz,
        compression="gzip",
        dtype={
            "ticker": "string",
            "volume": "Int64",
            "open": "float64",
            "close": "float64",
            "high": "float64",
            "low": "float64",
            "window_start": "int64",
            "transactions": "Int64",
        },
    )

    # Time columns
    # window_start is ns since epoch (per Polygon flat files). Convert to UTC then ET.
    dt_utc = pd.to_datetime(df["window_start"], unit="ns", utc=True, errors="coerce")
    df["datetime_utc"] = dt_utc
    try:
        df["datetime_et"] = dt_utc.dt.tz_convert("America/New_York")
    except Exception:
        # Fallback if tz database not available
        df["datetime_et"] = dt_utc

    # Order/select columns
    out_cols = [
        "ticker",
        "datetime_utc",
        "datetime_et",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "transactions",
    ]
    df = df[out_cols].sort_values(["ticker", "datetime_utc"])  # stable order

    # Write parquet
    pathlib.Path(output_parquet).parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(output_parquet, index=False)
    except Exception as exc:
        raise SystemExit(
            "Writing parquet requires pyarrow or fastparquet. Install with: pip install pyarrow"
        ) from exc

    print(f"Wrote parquet: {output_parquet}  rows={len(df)}  cols={len(df.columns)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Process Polygon stocks minute aggregates to parquet (ET)")
    parser.add_argument("--start-date", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end-date", required=True, help="End date YYYY-MM-DD")
    parser.add_argument("--in-root", default="data/polygon/stocks_minute", help="Input root directory for raw gz files")
    parser.add_argument("--out-root", default="data/processed/stocks_min", help="Output root directory for parquet files")
    args = parser.parse_args()

    start_dt = datetime.strptime(args.start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(args.end_date, "%Y-%m-%d")
    
    current_dt = start_dt
    while current_dt <= end_dt:
        date_str = current_dt.strftime("%Y-%m-%d")
        input_path = os.path.join(args.in_root, f"{date_str}.csv.gz")
        
        out_dir = os.path.join(args.out_root, f"{current_dt.year:04d}", f"{current_dt.month:02d}")
        output_path = os.path.join(out_dir, f"{date_str}.parquet")
        
        process_file(input_path, output_path)
        current_dt += timedelta(days=1)


if __name__ == "__main__":
    main()
