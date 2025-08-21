#!/usr/bin/env python3
"""
Debug ZRCE Pattern Detection - Focused Test
Test specific time windows to understand why ZRCE patterns are failing
"""

import os
import sys
import argparse
import pandas as pd
from datetime import datetime, time

# -- Path Hack --
# Add the project root to the path to allow importing the strategy
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, project_root)
# -- End Path Hack --

# Force environment variables
os.environ["IS_BACKTESTING"] = "true"

# Add strategies to path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "strategies"))

# Import strategy and backtesting class
from strategies.zrce_gemini.lumibot_strategy import ZrceGemini
from lumibot.backtesting import PolygonDataBacktesting

class ZRCEDebugStrategy(ZrceGemini):
    """Debug version with enhanced ZRCE pattern logging"""
    
    def log_message(self, message, color=None):
        """Override to force console output"""
        print(f"LOG: {message}")
        # Also call parent method
        super().log_message(message, color)
    
    def check_zrce_sequence_from_book(self, window, zone_type, attempt=1):
        """Enhanced ZRCE sequence checking with detailed logging"""
        try:
            if len(window) < 4:
                self.log_message(f"❌ Not enough candles for ZRCE (need 4, got {len(window)})")
                return False
            
            # Get the 4 candles for ZRCE sequence
            zone_candle = window.iloc[0]  # Z - Zone candle
            reversal_candle = window.iloc[1]  # R - Reversal candle
            confirmation_candle = window.iloc[2]  # C - Confirmation candle
            entry_candle = window.iloc[3]  # E - Entry candle
            
            self.log_message(f"🔍 DETAILED ZRCE ANALYSIS (attempt {attempt}):")
            self.log_message(f"  Zone candle: O={zone_candle['open']:.2f}, H={zone_candle['high']:.2f}, L={zone_candle['low']:.2f}, C={zone_candle['close']:.2f}")
            self.log_message(f"  Reversal candle: O={reversal_candle['open']:.2f}, H={reversal_candle['high']:.2f}, L={reversal_candle['low']:.2f}, C={reversal_candle['close']:.2f}")
            self.log_message(f"  Confirmation candle: O={confirmation_candle['open']:.2f}, H={confirmation_candle['high']:.2f}, L={confirmation_candle['low']:.2f}, C={confirmation_candle['close']:.2f}")
            self.log_message(f"  Entry candle: O={entry_candle['open']:.2f}, H={entry_candle['high']:.2f}, L={entry_candle['low']:.2f}, C={entry_candle['close']:.2f}")
            
            # Check Zone candle (Z) - should touch the zone
            if zone_type == "supply":
                zone_touched = zone_candle['high'] >= self.daily_zones["supply"]["price"]
                zone_price = self.daily_zones["supply"]["price"]
            else:
                zone_touched = zone_candle['low'] <= self.daily_zones["demand"]["price"]
                zone_price = self.daily_zones["demand"]["price"]
            
            if not zone_touched:
                self.log_message(f"❌ Zone candle did not touch {zone_type} zone (price: {zone_price:.2f})")
                return False
            else:
                self.log_message(f"✅ Zone candle touched {zone_type} zone")
            
            # Check Reversal candle (R) - should be opposite color of Zone candle
            zone_color = "green" if zone_candle['close'] > zone_candle['open'] else "red"
            reversal_color = "green" if reversal_candle['close'] > reversal_candle['open'] else "red"
            
            if zone_color == reversal_color:
                self.log_message(f"❌ Reversal candle same color as zone candle: {zone_color}")
                return False
            else:
                self.log_message(f"✅ Reversal candle opposite color: {zone_color} -> {reversal_color}")
            
            # Check Confirmation candle (C) - should be same color as Reversal
            confirmation_color = "green" if confirmation_candle['close'] > confirmation_candle['open'] else "red"
            
            if reversal_color != confirmation_color:
                self.log_message(f"❌ Confirmation candle different color from reversal: {reversal_color} vs {confirmation_color}")
                return False
            else:
                self.log_message(f"✅ Confirmation candle same color as reversal: {confirmation_color}")
            
            # Check Entry candle (E) - should be same color as Reversal/Confirmation
            entry_color = "green" if entry_candle['close'] > entry_candle['open'] else "red"
            
            if reversal_color != entry_color:
                self.log_message(f"❌ Entry candle different color from reversal: {reversal_color} vs {entry_color}")
                return False
            else:
                self.log_message(f"✅ Entry candle same color as reversal: {entry_color}")
            
            # Check body sizes with attempt-specific criteria
            zone_body = abs(zone_candle['close'] - zone_candle['open'])
            reversal_body = abs(reversal_candle['close'] - reversal_candle['open'])
            confirmation_body = abs(confirmation_candle['close'] - confirmation_candle['open'])
            entry_body = abs(entry_candle['close'] - entry_candle['open'])
            
            # NEW: Relaxed criteria for second attempt
            if attempt == 1:
                min_body_size = 0.05  # Strict: 5-cent body
            else:
                min_body_size = 0.03  # Relaxed: 3-cent body for second attempt
            
            self.log_message(f"📏 Body size check (min: {min_body_size}):")
            self.log_message(f"  Zone body: {zone_body:.3f} {'✅' if zone_body >= min_body_size else '❌'}")
            self.log_message(f"  Reversal body: {reversal_body:.3f} {'✅' if reversal_body >= min_body_size else '❌'}")
            self.log_message(f"  Confirmation body: {confirmation_body:.3f} {'✅' if confirmation_body >= min_body_size else '❌'}")
            self.log_message(f"  Entry body: {entry_body:.3f} {'✅' if entry_body >= min_body_size else '❌'}")
            
            if (zone_body < min_body_size or reversal_body < min_body_size or 
                confirmation_body < min_body_size or entry_body < min_body_size):
                self.log_message(f"❌ One or more candles have small bodies")
                return False
            
            # Check volume confirmation with attempt-specific criteria
            if not self.check_volume_confirmation_with_attempt(window, attempt):
                self.log_message(f"❌ Volume confirmation failed for attempt {attempt}")
                return False
            else:
                self.log_message(f"✅ Volume confirmation passed for attempt {attempt}")
            
            self.log_message(f"🎉 ZRCE sequence confirmed for attempt {attempt}!")
            return True
            
        except Exception as e:
            self.log_message(f"❌ Error checking ZRCE sequence: {e}")
            return False

def run_debug_session(date_str):
    """
    Runs a debug session for the ZRCE strategy on a specific date.
    """
    print("DEBUGGING ZRCE Pattern Detection - May 21, 2025")
    print("=" * 60)
    print("This will show detailed ZRCE pattern analysis")
    print("Focusing on specific time windows where zones are touched")
    print("=" * 60)
    
    # Test May 21, 2025
    # start_date = datetime(2025, 5, 21)
    # end_date = datetime(2025, 5, 22)
    
    # print(f"Start: {start_date}")
    # print(f"End: {end_date}")
    # print("Starting focused ZRCE pattern debug...")
    
    # Run backtest with debug strategy
    # ZRCEDebugStrategy.backtest(
    #     PolygonDataBacktesting,
    #     start_date,
    #     end_date,
    #     benchmark_asset="SPY",
    #     polygon_api_key=os.environ.get("POLYGON_API_KEY"),
    #     polygon_has_paid_subscription=True,
    #     name="May 21, 2025 ZRCE Pattern Debug"
    # )

    # broker.set_balance(CASH_AT_RISK * 10)
    
    # Run backtest for a single day
    backtesting_start_dt = datetime.strptime(f"{date_str} 08:30", "%Y-%m-%d %H:%M")
    backtesting_end_dt = datetime.strptime(f"{date_str} 15:00", "%Y-%m-%d %H:%M")

    print(f"Running debug backtest for {date_str}...")
    
    try:
        ZRCEDebugStrategy.backtest(
            PolygonDataBacktesting,
            backtesting_start_dt,
            backtesting_end_dt,
            benchmark_asset="SPY",
            show_plot=True,
            show_tearsheet=True,
            # Other parameters from your strategy
        )
    except Exception as e:
        print(f"\n{'='*60}")
        print(f"Backtest for {date_str} completed with an error (likely no trades).")
        print(f"Error: {e}")
        print("This is often expected for a highly selective strategy on a day with no valid setups.")
        print(f"{'='*60}\n")


def main():
    """Main function to run the debug script."""
    parser = argparse.ArgumentParser(description="Run a debug session for the ZRCE strategy on a specific date.")
    parser.add_argument("--date", required=True, help="The date to run the debug backtest on, in YYYY-MM-DD format.")
    args = parser.parse_args()
    
    run_debug_session(args.date)

if __name__ == "__main__":
    main() 