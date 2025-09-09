#!/usr/bin/env python3
"""
Polygon Flat Files downloader

Supports two modes:
1) boto3: Download via S3-compatible API using credentials from environment or .env
2) awscli: Shell out to AWS CLI with the Polygon endpoint

Environment variables (see .env.example):
- POLY_S3_KEY
- POLY_S3_SECRET
- POLY_S3_ENDPOINT (default: https://files.polygon.io)
- POLY_S3_BUCKET (default: flatfiles)
- POLY_S3_REGION (default: us-east-1)

Examples
- Boto3, filter by date fragment and prefix:
  python scripts/download_polygon_flatfiles.py --mode boto3 \
    --prefix options/ \
    --contains 2025/05/21 \
    --dest data/raw/polygon_flatfiles

- AWS CLI sync, include glob:
  python scripts/download_polygon_flatfiles.py --mode awscli \
    --prefix options/ \
    --include-glob "*2025/05/21*" \
    --dest data/raw/polygon_flatfiles

Reference: Polygon Flat Files Quickstart — Setting up S3 access
https://polygon.io/docs/flat-files/quickstart#setting-up-s3-access
"""

from __future__ import annotations

import argparse
import os
import sys
import fnmatch
import pathlib
import subprocess
from typing import Iterable, List, Optional

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None  # type: ignore


def load_env_file_if_present() -> None:
    if load_dotenv is None:
        return
    try:
        load_dotenv()  # loads from .env if present
    except Exception:
        pass


def ensure_directory(path: str) -> None:
    pathlib.Path(path).mkdir(parents=True, exist_ok=True)


def should_download_key(
    key: str,
    contains_filters: Iterable[str],
    include_globs: Iterable[str],
) -> bool:
    if contains_filters:
        for fragment in contains_filters:
            if fragment in key:
                break
        else:
            return False
    if include_globs:
        for pattern in include_globs:
            if fnmatch.fnmatch(key, pattern):
                return True
        return False
    return True


def download_with_boto3(
    prefix: str,
    contains_filters: List[str],
    include_globs: List[str],
    dest_root: str,
) -> None:
    try:
        import boto3
        from botocore.config import Config
    except Exception as exc:
        raise SystemExit(
            "boto3 is required for --mode boto3. Install with: pip install boto3"
        ) from exc

    access_key = os.environ.get("POLY_S3_KEY")
    secret_key = os.environ.get("POLY_S3_SECRET")
    endpoint = os.environ.get("POLY_S3_ENDPOINT", "https://files.polygon.io")
    region = os.environ.get("POLY_S3_REGION", "us-east-1")
    bucket = os.environ.get("POLY_S3_BUCKET", "flatfiles")

    if not access_key or not secret_key:
        raise SystemExit("Missing POLY_S3_KEY or POLY_S3_SECRET in environment or .env")

    session = boto3.session.Session()
    s3 = session.client(
        "s3",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        endpoint_url=endpoint,
        region_name=region,
        config=Config(signature_version="s3v4"),
    )

    paginator = s3.get_paginator("list_objects_v2")
    pages = paginator.paginate(Bucket=bucket, Prefix=prefix)

    downloaded = 0
    for page in pages:
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not should_download_key(key, contains_filters, include_globs):
                continue
            out_path = pathlib.Path(dest_root) / key
            ensure_directory(str(out_path.parent))
            s3.download_file(bucket, key, str(out_path))
            downloaded += 1
            print(f"[boto3] downloaded: {key} -> {out_path}")

    print(f"Completed. Files downloaded: {downloaded}")


def download_with_awscli(
    prefix: str,
    include_globs: List[str],
    dest_root: str,
) -> None:
    endpoint = os.environ.get("POLY_S3_ENDPOINT", "https://files.polygon.io")
    bucket = os.environ.get("POLY_S3_BUCKET", "flatfiles")

    src = f"s3://{bucket}/{prefix}".rstrip("/")
    dest = str(pathlib.Path(dest_root) / prefix)
    ensure_directory(dest)

    cmd = [
        "aws",
        "--endpoint-url",
        endpoint,
        "s3",
        "sync",
        src,
        dest,
        "--exclude",
        "*",
    ]
    for pattern in include_globs:
        cmd.extend(["--include", pattern])

    print("[awscli] ", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:
        raise SystemExit("AWS CLI not found. Install awscli or use --mode boto3.") from exc


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Polygon Flat Files")
    parser.add_argument("--mode", choices=["boto3", "awscli"], default="boto3")
    parser.add_argument("--prefix", required=True, help="S3 prefix under flatfiles, e.g. options/")
    parser.add_argument("--dest", default="data/raw/polygon_flatfiles", help="Destination root directory")
    parser.add_argument(
        "--contains",
        action="append",
        default=[],
        help="Substring filter applied to keys (can repeat)",
    )
    parser.add_argument(
        "--include-glob",
        action="append",
        default=[],
        help="Glob pattern(s) for include when using boto3 filter or awscli --include",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    load_env_file_if_present()
    args = parse_args(argv)
    if args.mode == "boto3":
        download_with_boto3(
            prefix=args.prefix,
            contains_filters=list(args.contains),
            include_globs=list(args.include_glob),
            dest_root=args.dest,
        )
    else:
        if not args.include_glob:
            print(
                "[warning] --mode awscli without --include-glob will attempt a full sync of the prefix."
            )
        download_with_awscli(
            prefix=args.prefix,
            include_globs=list(args.include_glob),
            dest_root=args.dest,
        )


if __name__ == "__main__":
    main()

