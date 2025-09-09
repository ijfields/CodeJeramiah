#!/usr/bin/env python3
"""
Verify Chart Date from Historical Price Levels (Robust Version)

This script runs a series of lightweight, single-day backtests to find the
correct date for a given chart image. The temporary strategy fetches data
for its specific day and checks if the price action matches key levels.
"""

import os
import sys
import argparse
from datetime import datetime, timedelta

# --- Path Hack ---
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
# --- End Path Hack ---

from lumibot.strategies import Strategy
from lumibot.backtesting import PolygonDataBacktesting
from credentials import POLYGON_CONFIG

# Global list to store candidate dates found by the strategies
CANDIDATE_DATES = []

# Define the key price levels identified from chart images
CHART_DATA = {
    "chart_3_1": {
        "description": "A+ PUT Setup from Match Cards Video",
        "supply_zone": 544.65,
        "tp1": 544.11,
        "tp2": 543.85,
        "tolerance": 0.10,
    }
}

class DateVerificationStrategy(Strategy):
    """A strategy that checks a single day's data against target price levels."""

    def initialize(self, target_chart=None, date_to_check=None, symbol=None):
        self.target_chart = target_chart
        self.date_to_check = date_to_check
        self.symbol = symbol
        self.sleeptime = "1D" # Run only once

    def on_trading_iteration(self):
        print(f"\nChecking {self.date_to_check}...")
        try:
            df = self.get_historical_prices(self.symbol, 390, "minute").df
            if df is None or df.empty:
                print("  No data found.")
                return

            day_high = df['high'].max()
            day_low = df['low'].min()
            tolerance = self.target_chart['tolerance']
            target_high = self.target_chart['supply_zone']

            if abs(day_high - target_high) <= tolerance:
                print(f"  ✅ High of Day Match! (HOD: ${day_high:.2f})")
                tp1_crossed = any(day_low <= self.target_chart['tp1'] <= day_high)
                tp2_crossed = any(day_low <= self.target_chart['tp2'] <= day_high)
                if tp1_crossed and tp2_crossed:
                    print(f"  ✅ Take Profit Levels Matched!")
                    print(f"  ==> STRONG CANDIDATE FOUND: {self.date_to_check}")
                    CANDIDATE_DATES.append(self.date_to_check)
                else:
                    print(f"  ❌ Mismatch: Take profit levels not in daily range.")
            else:
                print(f"  No match. (HOD: ${day_high:.2f})")

        except Exception as e:
            print(f"  An error occurred: {e}")
        finally:
            self.stop_backtest = True

def run_date_verification(args):
    """Iterates through a date range, running a backtest for each day."""
    target_chart = CHART_DATA.get(args.chart_name)
    if not target_chart:
        print(f"Error: Chart '{args.chart_name}' not defined.")
        return

    print(f"--- Verifying Date for: {args.chart_name} ---")
    
    start_date = datetime.strptime(args.start_date, "%Y-%m-%d")
    end_date = datetime.strptime(args.end_date, "%Y-%m-%d")
    current_date = start_date

    while current_date <= end_date:
        if current_date.weekday() < 5: # Run only on weekdays
            DateVerificationStrategy.run_backtest(
                PolygonDataBacktesting,
                backtesting_start=current_date,
                backtesting_end=current_date.replace(hour=23, minute=59),
                symbol="SPY",
                target_chart=target_chart,
                date_to_check=current_date.strftime('%Y-%m-%d'),
                show_tearsheet=False # Prevent crash when no trades are made
            )
        current_date += timedelta(days=1)

    print("\n--- Verification Complete ---")
    if CANDIDATE_DATES:
        print("Found the following potential match(es):")
        for date in CANDIDATE_DATES:
            print(f"  - {date}")
    else:
        print("No matching dates found in the specified range.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Verify chart dates using historical data.")
    parser.add_argument('--chart_name', default="chart_3_1", type=str)
    parser.add_argument('--start_date', default="2024-01-01", type=str)
    parser.add_argument('--end_date', default="2024-07-31", type=str)
    main_args = parser.parse_args()
    
    run_date_verification(main_args)
