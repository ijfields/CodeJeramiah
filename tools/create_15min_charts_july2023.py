#!/usr/bin/env python3
"""
Create 15-minute candlestick charts for SPY and SPX for July 3-7, 2025

This script will:
1. Download data for SPY and SPX for the specified date range if not available
2. Resample 1-minute data to 15-minute candles
3. Create candlestick charts using mplfinance
4. Save charts as PNG files
"""

import os
import sys
import pandas as pd
import requests
import gzip
from datetime import datetime, timedelta
import mplfinance as mpf
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from credentials import POLYGON_CONFIG

class ChartGenerator:
    def __init__(self):
        self.api_key = POLYGON_CONFIG.get("API_KEY")
        if not self.api_key:
            raise ValueError("POLYGON_API_KEY not found in credentials.py")
        
        self.data_dir = project_root / "data" / "polygon" / "stocks_minute"
        self.charts_dir = project_root / "logs" / "charts"
        self.charts_dir.mkdir(parents=True, exist_ok=True)
        
    def download_data(self, symbol: str, start_date: str, end_date: str) -> bool:
        """Download minute data for a symbol and date range"""
        print(f"Downloading {symbol} data from {start_date} to {end_date}")
        
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        
        success = True
        current_dt = start_dt
        while current_dt <= end_dt:
            date_str = current_dt.strftime("%Y-%m-%d")
            filename = f"{symbol}_{date_str}.csv.gz"
            filepath = self.data_dir / filename
            
            # Skip if file already exists
            if filepath.exists():
                print(f"Skipping {symbol} {date_str} - file already exists")
                current_dt += timedelta(days=1)
                continue
            
            # Check if it's a weekend
            if current_dt.weekday() >= 5:  # Saturday = 5, Sunday = 6
                print(f"Skipping {symbol} {date_str} - weekend")
                current_dt += timedelta(days=1)
                continue
            
            print(f"Downloading {symbol} {date_str}...")
            
            try:
                # Polygon API endpoint for minute aggregates
                url = f"https://api.polygon.io/v2/aggs/ticker/{symbol}/range/1/minute/{date_str}/{date_str}"
                params = {
                    "apiKey": self.api_key,
                    "adjusted": "true",
                    "sort": "asc"
                }
                
                response = requests.get(url, params=params)
                response.raise_for_status()
                
                data = response.json()
                
                if data["resultsCount"] == 0:
                    print(f"No data for {symbol} {date_str} (market holiday or no trades)")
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
                
                print(f"Downloaded {len(df)} records for {symbol} {date_str}")
                
            except requests.exceptions.RequestException as e:
                print(f"Error downloading {symbol} {date_str}: {e}")
                success = False
            except Exception as e:
                print(f"Unexpected error for {symbol} {date_str}: {e}")
                success = False
            
            current_dt += timedelta(days=1)
        
        return success
    
    def load_and_resample_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Load minute data and resample to 15-minute candles"""
        print(f"Loading and resampling {symbol} data...")
        
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        
        all_data = []
        current_dt = start_dt
        
        while current_dt <= end_dt:
            date_str = current_dt.strftime("%Y-%m-%d")
            filename = f"{symbol}_{date_str}.csv.gz"
            filepath = self.data_dir / filename
            
            if filepath.exists():
                try:
                    df = pd.read_csv(filepath, compression='gzip')
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                    
                    # Filter to trading hours (9:30 AM - 4:00 PM ET)
                    df = df[(df['timestamp'].dt.time >= pd.Timestamp('09:30').time()) & 
                            (df['timestamp'].dt.time <= pd.Timestamp('16:00').time())]
                    
                    if not df.empty:
                        all_data.append(df)
                        print(f"Loaded {len(df)} records for {symbol} {date_str}")
                    else:
                        print(f"No trading hours data for {symbol} {date_str}")
                        
                except Exception as e:
                    print(f"Error loading {symbol} {date_str}: {e}")
            else:
                print(f"No data file found for {symbol} {date_str}")
            
            current_dt += timedelta(days=1)
        
        if not all_data:
            raise ValueError(f"No data found for {symbol} in the specified date range")
        
        # Combine all data
        combined_df = pd.concat(all_data, ignore_index=True)
        combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)
        
        # Set timestamp as index for resampling
        combined_df.set_index('timestamp', inplace=True)
        
        # Resample to 15-minute candles
        resampled = combined_df.resample('15T').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum',
            'vwap': 'mean'
        }).dropna()
        
        print(f"Resampled to {len(resampled)} 15-minute candles for {symbol}")
        return resampled
    
    def create_candlestick_chart(self, df: pd.DataFrame, symbol: str, start_date: str, end_date: str):
        """Create and save a candlestick chart"""
        print(f"Creating candlestick chart for {symbol}...")
        
        # Create chart title
        title = f"{symbol} 15-Minute Chart - {start_date} to {end_date}"
        
        # Set up market colors
        mc = mpf.make_marketcolors(
            up='#00ff88',      # Green for up candles
            down='#ff4444',    # Red for down candles
            edge='inherit',
            wick={'up':'#00ff88', 'down':'#ff4444'},
            volume='in'
        )
        
        # Create style
        style = mpf.make_mpf_style(
            marketcolors=mc,
            gridstyle='-',
            gridcolor='#333333',
            y_on_right=True,
            facecolor='#1e1e1e',
            edgecolor='#333333',
            figcolor='#1e1e1e',
            rc={'axes.labelcolor': 'white', 'text.color': 'white', 'axes.edgecolor': 'white'}
        )
        
        # Create filename
        filename = f"{symbol}_15min_{start_date}_to_{end_date}.png"
        filepath = self.charts_dir / filename
        
        # Create the chart
        fig, axes = mpf.plot(
            df,
            type='candle',
            style=style,
            title=title,
            ylabel='Price ($)',
            volume=True,
            figsize=(20, 12),
            savefig=filepath,
            returnfig=True
        )
        
        print(f"Chart saved to: {filepath}")
        return filepath
    
    def generate_charts(self, start_date: str = "2025-07-03", end_date: str = "2025-07-07"):
        """Generate 15-minute charts for both SPY and SPX"""
        print("Generating 15-minute charts for SPY and SPX")
        print("=" * 60)
        print(f"Date range: {start_date} to {end_date}")
        print(f"Timeframe: 15 minutes")
        print("=" * 60)
        
        symbols = ["SPY", "SPX"]
        chart_paths = []
        
        for symbol in symbols:
            try:
                print(f"\n{'='*40}")
                print(f"Processing {symbol}")
                print(f"{'='*40}")
                
                # Download data if needed
                self.download_data(symbol, start_date, end_date)
                
                # Load and resample data
                df_15min = self.load_and_resample_data(symbol, start_date, end_date)
                
                # Create chart
                chart_path = self.create_candlestick_chart(df_15min, symbol, start_date, end_date)
                chart_paths.append(chart_path)
                
                # Print some basic stats
                print(f"{symbol} Statistics:")
                print(f"   Total 15-min candles: {len(df_15min)}")
                print(f"   Price range: ${df_15min['low'].min():.2f} - ${df_15min['high'].max():.2f}")
                print(f"   Volume range: {df_15min['volume'].min():,} - {df_15min['volume'].max():,}")
                
            except Exception as e:
                print(f"Error processing {symbol}: {e}")
                continue
        
        print(f"\nChart generation complete!")
        print(f"Charts saved to: {self.charts_dir}")
        for path in chart_paths:
            print(f"   - {path.name}")
        
        return chart_paths

def main():
    """Main function to generate the charts"""
    try:
        generator = ChartGenerator()
        chart_paths = generator.generate_charts()
        
        if chart_paths:
            print(f"\nSuccessfully created {len(chart_paths)} charts")
            print("You can now view the 15-minute candlestick charts for SPY and SPX")
        else:
            print("No charts were created")
            
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
