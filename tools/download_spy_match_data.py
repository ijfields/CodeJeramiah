#!/usr/bin/env python3
"""
Download SPY minute data for March 2024 to test our strategy against the match card examples.
"""

import os
import sys
import pandas as pd
import requests
from datetime import datetime, timedelta
import gzip
import json

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from credentials import POLYGON_CONFIG

def download_spy_minute_data(start_date: str, end_date: str, output_dir: str = "data/polygon/stocks_minute"):
    """
    Download SPY minute data from Polygon API for the specified date range.
    
    Args:
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        output_dir: Directory to save the data
    """
    
    api_key = POLYGON_CONFIG["API_KEY"]
    if not api_key:
        raise ValueError("POLYGON_API_KEY not found in environment variables")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert dates to datetime objects
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    
    print(f"📥 Downloading SPY minute data from {start_date} to {end_date}")
    print(f"📁 Saving to: {output_dir}")
    
    # Download data for each day
    current_dt = start_dt
    while current_dt <= end_dt:
        date_str = current_dt.strftime("%Y-%m-%d")
        filename = f"{date_str}.csv.gz"
        filepath = os.path.join(output_dir, filename)
        
        # Skip if file already exists
        if os.path.exists(filepath):
            print(f"⏭️  Skipping {date_str} - file already exists")
            current_dt += timedelta(days=1)
            continue
        
        # Check if it's a weekend
        if current_dt.weekday() >= 5:  # Saturday = 5, Sunday = 6
            print(f"⏭️  Skipping {date_str} - weekend")
            current_dt += timedelta(days=1)
            continue
        
        print(f"📊 Downloading {date_str}...")
        
        try:
            # Polygon API endpoint for minute aggregates
            url = f"https://api.polygon.io/v2/aggs/ticker/SPY/range/1/minute/{date_str}/{date_str}"
            params = {
                "apiKey": api_key,
                "adjusted": "true",
                "sort": "asc"
            }
            
            response = requests.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            
            if data["resultsCount"] == 0:
                print(f"⚠️  No data for {date_str} (market holiday or no trades)")
                current_dt += timedelta(days=1)
                continue
            
            # Convert to DataFrame
            df = pd.DataFrame(data["results"])
            
            # Rename columns to match our expected format
            df = df.rename(columns={
                "t": "timestamp",
                "o": "open",
                "h": "high", 
                "l": "low",
                "c": "close",
                "v": "volume",
                "vw": "vwap",
                "n": "transactions"
            })
            
            # Convert timestamp from milliseconds to datetime
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            
            # Save as compressed CSV
            df.to_csv(filepath, index=False, compression="gzip")
            
            print(f"✅ Downloaded {len(df)} records for {date_str}")
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Error downloading {date_str}: {e}")
        except Exception as e:
            print(f"❌ Unexpected error for {date_str}: {e}")
        
        current_dt += timedelta(days=1)
    
    print("🎉 Download complete!")

def main():
    """Download SPY data for match card dates from known_setup_dates.csv."""
    
    # Dates from known_setup_dates.csv - July and September 2024
    start_date = "2024-07-03"
    end_date = "2024-09-06"
    
    print("🎯 Downloading SPY data for match card validation")
    print("=" * 60)
    print(f"📅 Date range: {start_date} to {end_date}")
    print(f"📊 Symbol: SPY")
    print(f"⏱️  Timeframe: 1 minute")
    print("=" * 60)
    
    try:
        download_spy_minute_data(start_date, end_date)
        
        print("\n📋 Summary of dates to be downloaded:")
        print("- 2024-07-03: A+ setup (chart_3_1) - Perfect example of high quality trade")
        print("- 2024-07-19: A+, B+ setups (chart_2_1, chart_3_2, chart_4_2, chart_6_1)")
        print("- 2024-07-24: C+, D+ setups (chart_4_1, chart_5_3, chart_5_4)")
        print("- 2024-09-06: D+, B+ setups (chart_4_3, chart_6_2)")
        print("- 2024-03-20: Unknown grades (chart_7_1 through chart_7_4)")
        print("- 2024-03-21: Unknown grades (chart_8_1 through chart_8_5)")
        print("- 2024-03-22: Unknown grades (chart_9_1 through chart_9_3)")
        print("- 2024-03-25: Unknown grades (chart_10_1 through chart_10_3)")
        print("- 2024-03-26: Unknown grades (chart_11_1 through chart_11_4)")
        print("- 2024-03-27: Unknown grades (chart_12_1 through chart_12_4)")
        print("- 2024-03-28: Unknown grades (chart_13_1 through chart_13_5)")
        
        print("\n🎯 Next steps:")
        print("1. Run our strategy on these dates to validate grading logic")
        print("2. Compare our A+ and B+ filtering with instructor's examples")
        print("3. Verify we correctly identify high-quality vs low-quality setups")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
