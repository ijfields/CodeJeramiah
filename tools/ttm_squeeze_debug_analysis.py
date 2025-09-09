#!/usr/bin/env python3
"""
TTM Squeeze Debug Analysis - Compare with Dr. B's actual results

Based on transcript analysis and screenshot comparison:
1. Expand ticker universe to match "All Optionable intersect Weeklies"
2. Debug ATR filter - screenshot shows some tickers with ATR < 2.00
3. Check if intraday timing affected results
"""

import os
import sys
from pathlib import Path
import pandas as pd
import gzip
from datetime import datetime, timedelta

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from tools.ttm_squeeze_scanner_polygon import PolygonTTMScanner

class DebugTTMAnalysis:
    def __init__(self):
        self.scanner = PolygonTTMScanner(timeframe="1d", include_premarket=True)
        
        # Dr. B's actual results from screenshot (showing ~51 tickers)
        self.drb_screenshot_tickers = [
            # From the visible part of screenshot
            "AAPL", "ADI", "ADSK", "AMZN", "BABA", "BB", "BOX", "BRZU", "CCC",
            "CSIQ", "CFXS", "CNS", "EDIT", "EMR", "FNV", "GOOG", "GOOGL", 
            "IRBT", "JMIA", "KLAC", "LRCX", "MAR"
            # Plus many more not visible in the screenshot
        ]
        
        # Expand universe significantly to match TOS "All Optionable"
        self.expanded_universe = self.get_expanded_optionable_universe()
    
    def get_expanded_optionable_universe(self):
        """
        Expanded optionable universe to better match TOS "All Optionable intersect Weeklies"
        Based on 2021 market conditions and what would have had weekly options
        """
        # Original universe
        base_universe = [
            # Mega caps
            "AAPL", "MSFT", "AMZN", "GOOGL", "GOOG", "TSLA", "META", "NFLX", "NVDA", 
            
            # Large caps tech
            "CRM", "ADBE", "ORCL", "IBM", "INTC", "AMD", "QCOM", "TXN", "AVGO", "MU",
            "AMAT", "LRCX", "KLAC", "MRVL", "MCHP", "ADI", "XLNX", "ADSK",
            
            # Finance
            "JPM", "BAC", "WFC", "C", "GS", "MS", "AXP", "V", "MA", "PYPL",
            
            # Healthcare/Biotech  
            "JNJ", "PFE", "UNH", "ABBV", "TMO", "DHR", "BMY", "AMGN", "GILD", "BIIB",
            "MRNA", "BNTX", "REGN", "VRTX", "ILMN",
            
            # Consumer
            "NKE", "SBUX", "MCD", "DIS", "ROKU", "ZM", "PTON",
            "BYND", "TDOC", "SQ", "SHOP", "UBER", "LYFT", "ABNB", "DASH",
            
            # Industrial/Materials
            "BA", "CAT", "MMM", "GE", "LMT", "RTX", "HON", "UPS", "FDX", "DE",
            
            # Energy
            "XOM", "CVX", "COP", "EOG", "SLB", "OXY",
            
            # Retail
            "WMT", "TGT", "HD", "LOW", "COST",
            
            # Communication
            "T", "VZ", "TMUS", "CMCSA",
            
            # ETFs (major ones)
            "SPY", "QQQ", "IWM", "DIA", "XLF", "XLE", "XLI", "XLK", "XLV", "XLP",
            
            # From Dr. B screenshot specifically
            "BB", "BOX", "BZ", "BRZU", "CCC", "CSIQ", "CFXS", "CNS", "EDIT", "EMR", 
            "FNV", "IOVA", "IRBT", "MAXR", "MAR", "JMIA"
        ]
        
        # Add more optionable stocks that existed in 2021
        additional_2021_optionable = [
            # More tech
            "PLTR", "SNOW", "CRWD", "ZS", "OKTA", "DDOG", "NET", "FSLY",
            "TWLO", "WORK", "DOCU", "ZM", "PTON", "PELOTON",
            
            # More biotech/pharma
            "MODERNA", "PFE", "BNTX", "NVAX", "MRNA", "JNJ",
            
            # More retail/consumer
            "AMZN", "ETSY", "W", "CHGG", "NFLX", "DIS",
            
            # More finance
            "SQ", "PYPL", "V", "MA", "COIN",
            
            # More energy/commodities
            "PLUG", "FCEL", "BE", "ICLN",
            
            # Popular meme/retail stocks from 2021
            "GME", "AMC", "BBBY", "KOSS", "EXPR",
            
            # China/International
            "BABA", "JD", "PDD", "BIDU", "NIO", "XPEV", "LI",
            
            # More industrials
            "SPCE", "RKT", "OPEN",
            
            # Additional from various sectors that had options in 2021
            "PINS", "SNAP", "TWTR", "SPOT", "RBLX", "U", "RKT"
        ]
        
        # Combine and remove duplicates
        expanded = list(set(base_universe + additional_2021_optionable))
        expanded.sort()
        
        print(f"Expanded universe: {len(expanded)} tickers (vs original 93)")
        return expanded
    
    def debug_atr_analysis(self, scan_date="2021-03-31"):
        """
        Debug why our ATR filter might be too restrictive
        Check actual ATR values vs screenshot
        """
        print(f"\n{'='*60}")
        print(f"DEBUG ATR ANALYSIS for {scan_date}")
        print(f"{'='*60}")
        
        # Test specific tickers from screenshot with low ATR
        debug_tickers = ["AAPL", "BB", "CCC", "CSIQ", "GOOGL", "IRBT"]
        
        results = []
        for ticker in debug_tickers:
            print(f"\nAnalyzing {ticker}...")
            try:
                result = self.scanner.analyze_ticker_polygon(ticker, scan_date)
                if result:
                    results.append(result)
                    print(f"  ✓ Found: ATR=${result['atr']:.2f}, Squeeze={result['consecutive_squeeze_days']} days")
                else:
                    # Try to get data anyway to see ATR
                    df = self.scanner.load_polygon_stock_data(ticker, "2021-01-01", scan_date)
                    if not df.empty:
                        atr = self.scanner.calculate_atr(df)
                        scan_dt = pd.to_datetime(scan_date)
                        if scan_dt in atr.index:
                            current_atr = atr.loc[scan_dt]
                            print(f"  ✗ Failed criteria: ATR=${current_atr:.2f} (threshold: ${self.scanner.min_atr})")
                        else:
                            print(f"  ✗ No ATR data for scan date")
                    else:
                        print(f"  ✗ No data found")
            except Exception as e:
                print(f"  ✗ Error: {e}")
        
        return results
    
    def run_expanded_scan(self, scan_date="2021-03-31"):
        """
        Run scan with expanded universe to see if we get closer to 51 results
        """
        print(f"\n{'='*60}")
        print(f"EXPANDED UNIVERSE SCAN for {scan_date}")
        print(f"{'='*60}")
        
        # Temporarily replace the universe method
        original_method = self.scanner.get_tos_optionable_universe
        self.scanner.get_tos_optionable_universe = lambda date: self.expanded_universe
        
        try:
            # Run the scan
            results_df = self.scanner.scan_date_polygon(scan_date)
            
            print(f"\nEXPANDED RESULTS:")
            print(f"Found {len(results_df)} tickers (target: 51)")
            print(f"Match rate: {len(results_df)/51*100:.1f}%")
            
            if not results_df.empty:
                print(f"\nAll results:")
                for _, row in results_df.iterrows():
                    in_screenshot = "📸" if row['ticker'] in self.drb_screenshot_tickers else "  "
                    print(f"{in_screenshot} {row['ticker']:6} ${row['price']:7.2f} ATR:${row['atr']:5.2f} Squeeze:{row['consecutive_squeeze_days']} days")
            
            return results_df
            
        finally:
            # Restore original method
            self.scanner.get_tos_optionable_universe = original_method
    
    def test_lower_atr_threshold(self, scan_date="2021-03-31", min_atr=1.5):
        """
        Test with lower ATR threshold to see if we get more matches
        Based on screenshot showing some results with ATR < 2.00
        """
        print(f"\n{'='*60}")
        print(f"TESTING LOWER ATR THRESHOLD: ${min_atr} for {scan_date}")
        print(f"{'='*60}")
        
        # Temporarily adjust ATR threshold
        original_atr = self.scanner.min_atr
        self.scanner.min_atr = min_atr
        
        try:
            results_df = self.run_expanded_scan(scan_date)
            return results_df
        finally:
            # Restore original threshold
            self.scanner.min_atr = original_atr

def main():
    """Run debug analysis to match Dr. B's results"""
    debug = DebugTTMAnalysis()
    
    print("TTM Squeeze Debug Analysis - Dr. B Comparison")
    print("=" * 60)
    print("Goal: Match Dr. B's 51 results from 3/31/2021 screenshot")
    
    # 1. Debug specific tickers from screenshot
    debug.debug_atr_analysis()
    
    # 2. Test expanded universe
    expanded_results = debug.run_expanded_scan()
    
    # 3. Test lower ATR threshold
    lower_atr_results = debug.test_lower_atr_threshold(min_atr=1.5)
    
    print(f"\n{'='*60}")
    print("FINAL COMPARISON")
    print(f"{'='*60}")
    print(f"Dr. B's TOS results: 51 tickers")
    print(f"Our original scan: 7 tickers")
    print(f"Expanded universe: {len(expanded_results) if not expanded_results.empty else 0} tickers")
    print(f"Lower ATR (1.5): {len(lower_atr_results) if not lower_atr_results.empty else 0} tickers")

if __name__ == "__main__":
    main()