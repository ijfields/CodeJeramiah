#!/usr/bin/env python3
from __future__ import annotations
import os

def main() -> None:
    try:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv()
    except Exception:
        pass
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

    # List top-level prefixes
    resp = s3.list_objects_v2(Bucket=bucket, Delimiter="/")
    cps = resp.get("CommonPrefixes")
    if not cps:
        print("NO_PREFIXES (check Flat Files subscription and S3 keys)")
        return
    for cp in cps:
        print(cp.get("Prefix"))

if __name__ == "__main__":
    main()

