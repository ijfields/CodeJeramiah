#!/usr/bin/env python3
"""
Convert Polygon Options Minute Aggregates (Flat Files) CSV.gz to EST-normalized parquet.

Inputs
- Either --input-gz path to a us_options_opra/minute_aggs_v1/YYYY/MM/YYYY-MM-DD.csv.gz
- Or --date YYYY-MM-DD to infer input path under data/raw/polygon_flatfiles

Outputs
- data/processed/options_min/YYYY/MM/YYYY-MM-DD.parquet by default

Example
  conda run -n Jeramiah python scripts/process_options_minute_aggs.py \
    --date 2025-05-21 \
    --underlying SPY

References
- Polygon Flat Files (Options Minute Aggregates):
  https://polygon.io/docs/flat-files/options/minute-aggregates
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
from datetime import datetime
from typing import Optional

import pandas as pd


def parse_occ_symbol(symbol: str) -> tuple[Optional[str], Optional[datetime], Optional[str], Optional[float]]:
    """Parse OCC option ticker like O:SPY250620C00590000

    Returns: (underlying, expiration_date, option_type, strike)
    """
    m = re.match(r"O:(?P<underlying>[A-Z]+)(?P<exp>\d{6})(?P<type>[CP])(?P<strike>\d{8})", symbol)
    if not m:
        return None, None, None, None
    underlying = m.group("underlying")
    exp = datetime.strptime(m.group("exp"), "%y%m%d")
    opt_type = "put" if m.group("type") == "P" else "call"
    strike = int(m.group("strike")) / 1000.0
    return underlying, exp, opt_type, strike


def infer_input_path(date_str: str) -> str:
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    return os.path.join(
        "data",
        "raw",
        "polygon_flatfiles",
        "us_options_opra",
        "minute_aggs_v1",
        f"{dt.year:04d}",
        f"{dt.month:02d}",
        f"{dt.strftime('%Y-%m-%d')}.csv.gz",
    )


def infer_output_path(date_str: str, out_root: str) -> str:
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    return os.path.join(out_root, f"{dt.year:04d}", f"{dt.month:02d}", f"{dt.strftime('%Y-%m-%d')}.parquet")


def ensure_parent(path: str) -> None:
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)


def process_file(input_gz: str, output_parquet: str, underlying_filter: Optional[str]) -> None:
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

    # Parse OCC
    parsed = df["ticker"].apply(parse_occ_symbol)
    df[["underlying", "expiration", "option_type", "strike"]] = pd.DataFrame(parsed.tolist(), index=df.index)

    # Filter optional underlying
    if underlying_filter and underlying_filter.upper() != "ALL":
        df = df[df["underlying"] == underlying_filter.upper()]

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
        "underlying",
        "option_type",
        "strike",
        "expiration",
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
    ensure_parent(output_parquet)
    try:
        df.to_parquet(output_parquet, index=False)
    except Exception as exc:
        raise SystemExit(
            "Writing parquet requires pyarrow or fastparquet. Install with: pip install pyarrow"
        ) from exc

    print(f"Wrote parquet: {output_parquet}  rows={len(df)}  cols={len(df.columns)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Process Polygon options minute aggregates to parquet (ET)")
    parser.add_argument("--input-gz", help="Path to CSV.gz under us_options_opra/minute_aggs_v1/")
    parser.add_argument("--date", help="Date YYYY-MM-DD to infer input path")
    parser.add_argument("--out-root", default="data/processed/options_min", help="Output root directory")
    parser.add_argument("--underlying", default="SPY", help="Underlying filter (e.g., SPY). Use ALL for no filter")
    args = parser.parse_args()

    if not args.input_gz and not args.date:
        raise SystemExit("Provide either --input-gz or --date")

    if args.input_gz:
        # Try to infer date from filename
        name = os.path.basename(args.input_gz)
        m = re.match(r"(\d{4}-\d{2}-\d{2})\.csv\.gz", name)
        date_str = m.group(1) if m else datetime.utcnow().strftime("%Y-%m-%d")
        out_path = infer_output_path(date_str, args.out_root)
        process_file(args.input_gz, out_path, args.underlying)
    else:
        input_path = infer_input_path(args.date)
        out_path = infer_output_path(args.date, args.out_root)
        process_file(input_path, out_path, args.underlying)


if __name__ == "__main__":
    main()

