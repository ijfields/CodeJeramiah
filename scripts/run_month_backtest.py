#!/usr/bin/env python3
"""
Run full month backtest for ZRCE strategy validation
"""

import os
import sys
import argparse
from datetime import datetime, timedelta

# --- Path Hack ---
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
# --- End Path Hack ---

from strategies.zrce_gemini.lumibot_strategy import ZrceGemini
from lumibot.backtesting import PolygonDataBacktesting
from lumibot.strategies import Strategy

def run_full_month_backtest(start_date_str=None, end_date_str=None):
    """Run ZrceGemini strategy for specified month"""
    
    # Parse dates from command line or use defaults
    if start_date_str and end_date_str:
        start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
        end_date = datetime.strptime(end_date_str, "%Y-%m-%d")
    else:
        # Default to May 2025
        start_date = datetime(2025, 5, 1)
        end_date = datetime(2025, 5, 31)
    
    print(f"🚀 STARTING FULL MONTH BACKTEST - {start_date.strftime('%B %Y').upper()}")
    print("=" * 60)
    print(f"Strategy: ZrceGemini v0.7.0")
    print(f"Position Size: 100 contracts (instructor scale)")
    print(f"Period: {start_date.strftime('%B %d')} - {end_date.strftime('%B %d, %Y')}")
    print(f"Expected: Multiple profitable trades with zone-based exits")
    print()
    
    print(f"📅 Backtest Period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
    print()
    
    try:
        # Run the backtest
        ZrceGemini.run_backtest(
            PolygonDataBacktesting,
            start_date,
            end_date,
            benchmark_asset="SPY",
            show_plot=True,
            show_tearsheet=False,  # Disable to avoid statistical issues
        )
        
        print("✅ MONTH BACKTEST COMPLETED SUCCESSFULLY!")
        print("📊 Check logs/ directory for detailed results")
        
    except Exception as e:
        print(f"❌ BACKTEST ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ZRCE strategy backtest for specified month")
    parser.add_argument("--start-date", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", help="End date (YYYY-MM-DD)")
    parser.add_argument("--strategy", default="zrce_gemini", help="Strategy to run")
    
    args = parser.parse_args()
    
    run_full_month_backtest(args.start_date, args.end_date)
