#!/usr/bin/env python3
"""
TTM Squeeze Scanner Debug - Exact TOS Replication

Goal: Match Dr. B's TOS scan results exactly
Expected: Find 51 tickers on 3/31/2021 with daily timeframe

TOS Scan Logic (from video S1B86tuxSyw):
1. All Optionable stocks
2. Intersect with Weeklies  
3. TTM Squeeze: 5+ consecutive squeeze dots
4. ATR >= $2.00
5. Daily timeframe

This scanner should replicate the exact TOS results shown in:
docs/Dr B/S1B86tuxSyw_3_1_21_scan_results.png
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, date
from pathlib import Path
from typing import List, Dict, Optional
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Add credentials
credentials_dir = os.environ.get("CREDENTIALS_DIR")
if credentials_dir:
    sys.path.append(os.path.abspath(credentials_dir))

from credentials import POLYGON_CONFIG

class TTMSqueezeScanner:
    """
    TTM Squeeze Scanner - Exact TOS Logic Replication
    
    Matches Dr. B's TOS scan from video S1B86tuxSyw on 3/31/2021
    Expected to find 51 tickers with 5+ squeeze dots and ATR >= $2
    """
    
    def __init__(self, timeframe="1d"):
        self.timeframe = timeframe
        self.scan_date = None
        self.results = []
        
        # TOS Scan Parameters (from video)
        self.squeeze_dots_required = 5  # Minimum 5 consecutive squeeze dots
        self.min_atr = 2.0  # ATR must be >= $2.00
        self.bb_period = 20  # Bollinger Bands period
        self.bb_std = 2.0    # Bollinger Bands standard deviations
        self.kc_period = 20  # Keltner Channel period  
        self.kc_mult = 1.5   # Keltner Channel multiplier
        
        # Timeframe mapping
        self.timeframe_map = {
            "1d": "1d",    # Daily
            "1wk": "1wk",  # Weekly
            "4h": "1h",    # 4 hour (use 1h and resample)
            "2h": "1h",    # 2 hour (use 1h and resample) 
            "1h": "1h",    # 1 hour
            "15m": "15m"   # 15 minute
        }
        
        print(f"TTM Squeeze Scanner initialized")
        print(f"Timeframe: {timeframe}")
        print(f"Squeeze dots required: {self.squeeze_dots_required}")
        print(f"Minimum ATR: ${self.min_atr}")
    
    def get_optionable_tickers(self) -> List[str]:
        """
        Get list of optionable tickers (approximation of TOS "All Optionable")
        
        Since we can't access TOS directly, we'll use major optionable stocks
        that would have been available in 2021
        """
        # Major optionable tickers that existed in 2021
        # This is an approximation of what TOS would have shown
        tickers = [
            # Mega caps
            "AAPL", "MSFT", "AMZN", "GOOGL", "GOOG", "TSLA", "META", "NFLX", "NVDA", 
            
            # Large caps tech
            "CRM", "ADBE", "ORCL", "IBM", "INTC", "AMD", "QCOM", "TXN", "AVGO", "MU",
            "AMAT", "LRCX", "KLAC", "MRVL", "MCHP", "ADI", "XLNX",
            
            # Finance
            "JPM", "BAC", "WFC", "C", "GS", "MS", "AXP", "V", "MA", "PYPL",
            
            # Healthcare/Biotech  
            "JNJ", "PFE", "UNH", "ABBV", "TMO", "DHR", "BMY", "AMGN", "GILD", "BIIB",
            "MRNA", "BNTX", "REGN", "VRTX", "ILMN",
            
            # Consumer
            "AMZN", "TSLA", "NKE", "SBUX", "MCD", "DIS", "NFLX", "ROKU", "ZOOM", "PTON",
            "BYND", "TDOC", "SQ", "SHOP", "UBER", "LYFT", "ABNB", "DASH",
            
            # Industrial/Materials
            "BA", "CAT", "MMM", "GE", "LMT", "RTX", "HON", "UPS", "FDX", "DE",
            
            # Energy
            "XOM", "CVX", "COP", "EOG", "SLB", "OXY",
            
            # Retail
            "WMT", "TGT", "HD", "LOW", "COST", "AMZN",
            
            # Communication
            "T", "VZ", "TMUS", "CMCSA",
            
            # ETFs (major ones)
            "SPY", "QQQ", "IWM", "DIA", "XLF", "XLE", "XLI", "XLK", "XLV", "XLP",
            
            # From Dr. B screenshot specifically
            "ADSK", "BABA", "BB", "BOX", "BZ", "BRZU", "CCC", "CSIQ", "CFXS", "CNS",
            "EDIT", "EMR", "FNV", "IOVA", "IRBT", "MAXR", "MAR"
        ]
        
        # Remove duplicates and sort
        tickers = sorted(list(set(tickers)))
        print(f"Loaded {len(tickers)} optionable tickers for scanning")
        return tickers
    
    def calculate_ttm_squeeze(self, df: pd.DataFrame) -> pd.Series:
        """
        Calculate TTM Squeeze indicator
        
        TTM Squeeze occurs when Bollinger Bands are inside Keltner Channels
        Returns Series of boolean values (True = squeeze active)
        """
        if len(df) < max(self.bb_period, self.kc_period):
            return pd.Series([False] * len(df), index=df.index)
        
        # Bollinger Bands
        sma = df['Close'].rolling(self.bb_period).mean()
        std = df['Close'].rolling(self.bb_period).std()
        bb_upper = sma + (std * self.bb_std)
        bb_lower = sma - (std * self.bb_std)
        
        # Keltner Channels
        ema = df['Close'].ewm(span=self.kc_period).mean()
        
        # True Range calculation
        tr1 = df['High'] - df['Low']
        tr2 = abs(df['High'] - df['Close'].shift(1))
        tr3 = abs(df['Low'] - df['Close'].shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(self.kc_period).mean()
        
        kc_upper = ema + (atr * self.kc_mult)
        kc_lower = ema - (atr * self.kc_mult)
        
        # Squeeze condition: BB inside KC
        squeeze = (bb_upper <= kc_upper) & (bb_lower >= kc_lower)
        
        return squeeze
    
    def calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range"""
        if len(df) < period:
            return pd.Series([0] * len(df), index=df.index)
        
        # True Range
        tr1 = df['High'] - df['Low']
        tr2 = abs(df['High'] - df['Close'].shift(1))
        tr3 = abs(df['Low'] - df['Close'].shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        # Average True Range
        atr = tr.rolling(period).mean()
        return atr
    
    def analyze_ticker(self, ticker: str, scan_date: str) -> Optional[Dict]:
        """
        Analyze single ticker for TTM Squeeze setup
        
        Returns dict with analysis results or None if no setup found
        """
        try:
            # Download data - need extra days for indicators
            end_date = datetime.strptime(scan_date, "%Y-%m-%d")
            start_date = end_date - pd.Timedelta(days=100)  # 100 days for indicators
            
            yf_timeframe = self.timeframe_map.get(self.timeframe, "1d")
            stock = yf.Ticker(ticker)
            df = stock.history(start=start_date, end=end_date + pd.Timedelta(days=1), interval=yf_timeframe)
            
            if df.empty or len(df) < 50:
                return None
            
            # Resample if needed (for 2h, 4h)
            if self.timeframe == "4h" and yf_timeframe == "1h":
                df = df.resample('4H').agg({
                    'Open': 'first', 'High': 'max', 'Low': 'min', 
                    'Close': 'last', 'Volume': 'sum'
                }).dropna()
            elif self.timeframe == "2h" and yf_timeframe == "1h":
                df = df.resample('2H').agg({
                    'Open': 'first', 'High': 'max', 'Low': 'min',
                    'Close': 'last', 'Volume': 'sum'
                }).dropna()
            
            if len(df) < 50:
                return None
            
            # Calculate TTM Squeeze
            squeeze = self.calculate_ttm_squeeze(df)
            
            # Calculate ATR
            atr = self.calculate_atr(df)
            
            # Get data for scan date - fix timezone handling
            scan_datetime = pd.to_datetime(scan_date)
            
            # Make scan_datetime timezone-aware if df.index is timezone-aware
            if df.index.tz is not None:
                if scan_datetime.tz is None:
                    scan_datetime = scan_datetime.tz_localize('UTC').tz_convert(df.index.tz)
                else:
                    scan_datetime = scan_datetime.tz_convert(df.index.tz)
            
            # Find closest date to scan date
            closest_idx = df.index.get_indexer([scan_datetime], method='nearest')[0]
            if closest_idx == -1:
                return None
            
            scan_idx = df.index[closest_idx]
            
            # Check if we have enough historical data for squeeze count
            historical_squeeze = squeeze.loc[:scan_idx]
            if len(historical_squeeze) < self.squeeze_dots_required:
                return None
            
            # Count consecutive squeeze bars leading up to scan date
            recent_squeeze = historical_squeeze.tail(self.squeeze_dots_required)
            consecutive_squeeze_count = 0
            
            # Count backwards from scan date
            for i in range(len(recent_squeeze)):
                if recent_squeeze.iloc[-(i+1)]:  # Working backwards
                    consecutive_squeeze_count += 1
                else:
                    break
            
            # Get current values
            current_atr = atr.loc[scan_idx] if scan_idx in atr.index else 0
            current_price = df.loc[scan_idx, 'Close'] if scan_idx in df.index else 0
            current_volume = df.loc[scan_idx, 'Volume'] if scan_idx in df.index else 0
            is_squeezed = squeeze.loc[scan_idx] if scan_idx in squeeze.index else False
            
            # TOS scan criteria:
            # 1. Must have >= 5 consecutive squeeze bars
            # 2. ATR must be >= $2.00
            meets_squeeze_criteria = consecutive_squeeze_count >= self.squeeze_dots_required
            meets_atr_criteria = current_atr >= self.min_atr
            
            if meets_squeeze_criteria and meets_atr_criteria:
                return {
                    'ticker': ticker,
                    'scan_date': scan_date,
                    'price': round(current_price, 2),
                    'atr': round(current_atr, 2),
                    'volume': int(current_volume),
                    'consecutive_squeeze_days': consecutive_squeeze_count,
                    'currently_squeezed': is_squeezed,
                    'meets_criteria': True,
                    'timeframe': self.timeframe
                }
            
            return None
            
        except Exception as e:
            print(f"Error analyzing {ticker}: {e}")
            return None
    
    def scan_for_date(self, scan_date: str, max_workers: int = 10) -> pd.DataFrame:
        """
        Scan all tickers for TTM Squeeze setups on specific date
        
        Args:
            scan_date: Date string in YYYY-MM-DD format (e.g., "2021-03-31")
            max_workers: Number of concurrent threads
            
        Returns:
            DataFrame with scan results
        """
        print(f"\nScanning for TTM Squeeze setups on {scan_date}")
        print(f"Timeframe: {self.timeframe}")
        print("=" * 60)
        
        self.scan_date = scan_date
        tickers = self.get_optionable_tickers()
        results = []
        
        # Parallel processing for speed
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_ticker = {
                executor.submit(self.analyze_ticker, ticker, scan_date): ticker 
                for ticker in tickers
            }
            
            # Collect results
            completed = 0
            for future in as_completed(future_to_ticker):
                ticker = future_to_ticker[future]
                completed += 1
                
                if completed % 10 == 0:
                    print(f"Analyzed {completed}/{len(tickers)} tickers...")
                
                try:
                    result = future.result()
                    if result:
                        results.append(result)
                        print(f"✓ {result['ticker']}: ${result['price']:.2f}, ATR: ${result['atr']:.2f}, "
                              f"Squeeze: {result['consecutive_squeeze_days']} days")
                except Exception as e:
                    print(f"Error processing {ticker}: {e}")
        
        # Convert to DataFrame
        if results:
            df_results = pd.DataFrame(results)
            df_results = df_results.sort_values('atr', ascending=False)
        else:
            df_results = pd.DataFrame()
        
        self.results = results
        
        print(f"\n" + "=" * 60)
        print(f"SCAN RESULTS for {scan_date}")
        print(f"Found {len(results)} tickers meeting TTM Squeeze criteria")
        print(f"Expected: 51 tickers (from Dr. B's TOS scan)")
        
        if not df_results.empty:
            print(f"\nTop 10 results by ATR:")
            print(df_results.head(10)[['ticker', 'price', 'atr', 'consecutive_squeeze_days', 'volume']])
        
        return df_results
    
    def save_results(self, df_results: pd.DataFrame, filename: str = None):
        """Save scan results to CSV"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M")
            filename = f"ttm_squeeze_scan_{self.scan_date}_{self.timeframe}_{timestamp}.csv"
        
        results_dir = project_root / "backtest_results" / "ttm_squeeze_scans"
        results_dir.mkdir(parents=True, exist_ok=True)
        
        filepath = results_dir / filename
        df_results.to_csv(filepath, index=False)
        
        print(f"Results saved to: {filepath}")
        return filepath
    
    def compare_to_tos_results(self, df_results: pd.DataFrame):
        """
        Compare our results to Dr. B's TOS scan results
        
        Expected tickers from screenshot: AAPL, AMZN, GOOGL, etc.
        """
        expected_tickers = [
            "AAPL", "ADI", "ADSK", "AMZN", "BABA", "BB", "BOX", "BZ", "BRZU", "CCC",
            "CSIQ", "CFXS", "CNS", "CRM", "EDIT", "EMR", "FNV", "GOOGL", "GOOGL",
            "IOVA", "IRBT", "JPM", "KLAC", "LRCX", "MAXR", "MAR"
            # Add more from screenshot as needed
        ]
        
        found_tickers = df_results['ticker'].tolist() if not df_results.empty else []
        
        print(f"\n" + "=" * 60)
        print(f"COMPARISON TO TOS RESULTS")
        print(f"Expected tickers (from screenshot): {len(expected_tickers)}")
        print(f"Found tickers: {len(found_tickers)}")
        
        if expected_tickers:
            matches = set(found_tickers).intersection(set(expected_tickers))
            missing = set(expected_tickers) - set(found_tickers)
            
            print(f"Matches: {len(matches)} / {len(expected_tickers)} ({len(matches)/len(expected_tickers)*100:.1f}%)")
            
            if matches:
                print(f"Found expected tickers: {sorted(matches)}")
            
            if missing:
                print(f"Missing expected tickers: {sorted(missing)}")

def main():
    """Main function to test the scanner"""
    print("TTM Squeeze Scanner Debug - Dr. B Video Replication")
    print("=" * 60)
    
    # Test on Dr. B's exact scan date
    scanner = TTMSqueezeScanner(timeframe="1d")  # Daily timeframe like in video
    
    # Scan 3/31/2021 (Dr. B's scan date)
    results_df = scanner.scan_for_date("2021-03-31")
    
    # Compare to TOS results
    scanner.compare_to_tos_results(results_df)
    
    # Save results
    if not results_df.empty:
        scanner.save_results(results_df)
    
    # Test other timeframes (for future use)
    print(f"\n" + "=" * 60)
    print("TESTING OTHER TIMEFRAMES (for future strategies)")
    
    timeframes = ["1wk", "4h", "2h", "1h", "15m"]
    for tf in timeframes:
        print(f"\nTesting {tf} timeframe...")
        tf_scanner = TTMSqueezeScanner(timeframe=tf)
        tf_results = tf_scanner.scan_for_date("2021-03-31", max_workers=5)  # Fewer workers for speed
        print(f"Found {len(tf_results)} tickers on {tf} timeframe")

if __name__ == "__main__":
    main()