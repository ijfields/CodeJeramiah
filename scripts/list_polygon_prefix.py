#!/usr/bin/env python3
"""
List Polygon Flat Files keys under one or more prefixes to discover structure.

Usage:
  python scripts/list_polygon_prefix.py --prefix options/
  python scripts/list_polygon_prefix.py --prefix options/aggregates/1min/

Reads credentials from environment (.env supported if python-dotenv is installed):
  POLY_S3_KEY, POLY_S3_SECRET, POLY_S3_ENDPOINT, POLY_S3_BUCKET, POLY_S3_REGION
"""
from __future__ import annotations
import os
import argparse
from typing import List


def maybe_load_env() -> None:
    try:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv()
    except Exception:
        pass


def list_prefix(prefix: str, max_keys: int) -> None:
    try:
        import boto3
        from botocore.config import Config
    except Exception as exc:
        raise SystemExit("boto3 required. Install with: pip install boto3") from exc

    endpoint = os.environ.get("POLY_S3_ENDPOINT", "https://files.polygon.io")
    region = os.environ.get("POLY_S3_REGION", "us-east-1")
    bucket = os.environ.get("POLY_S3_BUCKET", "flatfiles")
    key = os.environ.get("POLY_S3_KEY")
    secret = os.environ.get("POLY_S3_SECRET")
    if not key or not secret:
        print("MISSING_CREDS")
        return

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=key,
        aws_secret_access_key=secret,
        region_name=region,
        config=Config(signature_version="s3v4"),
    )

    print(f"\n=== Listing: {prefix} ===")
    paginator = s3.get_paginator("list_objects_v2")
    pages = paginator.paginate(Bucket=bucket, Prefix=prefix, PaginationConfig={"MaxItems": max_keys})
    count = 0
    for page in pages:
        for obj in page.get("Contents", []):
            print(obj["Key"])
            count += 1
            if count >= max_keys:
                break
        if count >= max_keys:
            break
    print(f"COUNT {count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="List Polygon Flat Files keys under prefixes")
    parser.add_argument("--prefix", action="append", required=True, help="Prefix under flatfiles bucket")
    parser.add_argument("--max-keys", type=int, default=50, help="Max keys to print per prefix")
    args = parser.parse_args()

    maybe_load_env()
    for p in args.prefix:
        list_prefix(p, args.max_keys)


if __name__ == "__main__":
    main()

