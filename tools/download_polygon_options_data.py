#!/usr/bin/env python3
"""
Downloads Polygon.io flat files for a given date range using Boto3.
"""
import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path

def maybe_load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

def download_polygon_flat_files(start_date_str: str, end_date_str: str):
    """
    Downloads minute-level stock aggregate files from Polygon's S3 bucket.
    """
    try:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import ClientError
    except ImportError:
        raise SystemExit("boto3 is required. Please run: pip install boto3")

    maybe_load_env()

    # Get S3 credentials from environment (they are now optional)
    endpoint = os.environ.get("POLY_S3_ENDPOINT", "https://files.polygon.io")
    region = os.environ.get("POLY_S3_REGION", "us-east-1")
    bucket_name = os.environ.get("POLY_S3_BUCKET", "flatfiles")
    access_key = os.environ.get("POLY_S3_KEY")
    secret_key = os.environ.get("POLY_S3_SECRET")

    print("Attempting to connect to S3...")
    # Boto3 will attempt its default credential chain if keys are not provided
    s3_client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
        config=Config(signature_version="s3v4"),
    )

    start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
    end_date = datetime.strptime(end_date_str, "%Y-%m-%d")
    current_date = start_date

    # Define the local directory to save files
    local_download_dir = Path("data/polygon/options_minute")
    local_download_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading files to: {local_download_dir}")

    while current_date <= end_date:
        date_str = current_date.strftime("%Y-%m-%d")
        year = current_date.strftime("%Y")
        month = current_date.strftime("%m")

        # Use the correct prefix for minute-level options data
        s3_key = f"us_options_sip/minute_aggs_v1/{year}/{month}/{date_str}.csv.gz"
        local_file_path = local_download_dir / f"{date_str}.csv.gz"

        print(f"Attempting to download: {s3_key}")
        try:
            s3_client.download_file(bucket_name, s3_key, str(local_file_path))
            print(f" -> Successfully downloaded to {local_file_path}")
        except ClientError as e:
            if e.response['Error']['Code'] == '404':
                print(f" -> File not found on S3 (likely a weekend or holiday).")
            else:
                print(f" -> An error occurred: {e}")
        
        current_date += timedelta(days=1)

    print("\nDownload process finished.")

def main():
    parser = argparse.ArgumentParser(description="Download Polygon.io minute-level stock aggregate flat files.")
    parser.add_argument("--start-date", required=True, help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--end-date", required=True, help="End date in YYYY-MM-DD format.")
    args = parser.parse_args()

    download_polygon_flat_files(args.start_date, args.end_date)

if __name__ == "__main__":
    main()

