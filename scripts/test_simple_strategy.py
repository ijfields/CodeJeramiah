#!/usr/bin/env python3
"""
Test script for the simplified ZRCE strategy.
"""

import sys
import os
from datetime import datetime, date

# Add the project root to the Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from lumibot.backtesting import PolygonDataBacktesting
from strategies.zrce_gemini.lumibot_strategy_simple import ZrceGeminiSimple

def main():
    """Run a simple test of the ZRCE strategy."""
    
    # Strategy parameters
    strategy_params = {
        "version": "0.6.0",
        "symbol": "SPY",
        "position_size": 1,
        "trade_grades": ["A+", "B+"],
    }
    
    # Test dates - use a proper range
    start_date = datetime(2025, 5, 21, 9, 30)  # Market open
    end_date = datetime(2025, 5, 21, 16, 0)    # Market close
    
    print(f"🚀 Testing Simplified ZRCE Strategy")
    print(f"==================================")
    print(f"Strategy: ZrceGeminiSimple v{strategy_params['version']}")
    print(f"Period: {start_date.strftime('%Y-%m-%d %H:%M')} to {end_date.strftime('%Y-%m-%d %H:%M')}")
    print(f"Position Size: {strategy_params['position_size']} contract")
    print(f"Trade Grades: {strategy_params['trade_grades']}")
    print()
    
    # Run backtest
    try:
        ZrceGeminiSimple.run_backtest(
            PolygonDataBacktesting,
            start_date,
            end_date,
            benchmark_asset="SPY",
            show_plot=True,
            show_tearsheet=False,
        )
        
        print("✅ Backtest completed successfully!")
        
    except Exception as e:
        print(f"❌ Backtest failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
