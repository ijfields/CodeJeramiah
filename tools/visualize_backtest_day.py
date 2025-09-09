#!/usr/bin/env python3
"""
Visualize Backtest Day

This script runs a lightweight, single-iteration backtest for a specific day.
The strategy's sole purpose is to fetch the day's price data, calculate the
ZRCE zones, and plot a candlestick chart with the zones overlaid for analysis.
"""

import os
import sys
import argparse
from datetime import datetime
import pandas as pd
import mplfinance as mpf

# --- Path Hack ---
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
# --- End Path Hack ---

from lumibot.strategies import Strategy
from lumibot.backtesting import PolygonDataBacktesting
from lumibot.entities import Asset
from credentials import POLYGON_CONFIG

class VisualizationStrategy(Strategy):
    """A strategy that generates a chart on its first iteration and then shuts down."""
    
    def initialize(self, date_to_chart=None):
        """Initialize with the date we want to chart."""
        self.date_to_chart = date_to_chart
        self.chart_generated = False
        self.sleeptime = "1D" # We only need to run once

    def on_trading_iteration(self):
        """On the first run, generate the chart."""
        if self.chart_generated:
            return

        print("--- Generating chart from within the strategy ---")
        
        try:
            # --- Fetch Data ---
            print("Fetching 1-minute and 5-minute data...")
            symbol = "SPY"
            spy_asset = Asset(symbol=symbol, asset_type="stock")
            
            bars_1m = self.get_historical_prices(spy_asset, 390, "minute")
            df_1m = bars_1m.df if hasattr(bars_1m, 'df') else bars_1m
            
            bars_5m = self.get_historical_prices(spy_asset, 78, "5minute")
            df_5m = bars_5m.df if hasattr(bars_5m, 'df') else bars_5m

            if df_1m is None or df_1m.empty or df_5m is None or df_5m.empty:
                print("Error: Could not fetch data for the specified date.")
                return

            print(f"Fetched {len(df_1m)} 1m candles and {len(df_5m)} 5m candles.")

            # --- Calculate Zones ---
            print("Calculating Supply and Demand zones...")
            max_height = 0.10  # Hardcoding from ZrceGemini for simplicity

            # Supply Zone
            new_supply_top = None
            for i in range(len(df_5m) - 1):
                if df_5m.iloc[i]['close'] > df_5m.iloc[i]['open'] and df_5m.iloc[i+1]['close'] < df_5m.iloc[i+1]['open']:
                    body_top = max(df_5m.iloc[i]['open'], df_5m.iloc[i]['close'])
                    if new_supply_top is None or body_top > new_supply_top:
                        new_supply_top = body_top
            if new_supply_top is None: new_supply_top = float(df_5m['high'].max())
            supply_zone = {"top": new_supply_top, "bottom": new_supply_top - max_height}

            # Demand Zone
            lod_candle = df_5m.loc[df_5m['low'].idxmin()]
            support_line = min(lod_candle['open'], lod_candle['close'])
            demand_zone = {"bottom": support_line, "top": support_line + max_height}
            
            print(f"  Supply Zone: Top={supply_zone['top']:.2f}, Bottom={supply_zone['bottom']:.2f}")
            print(f"  Demand Zone: Bottom={demand_zone['bottom']:.2f}, Top={demand_zone['top']:.2f}")

            # --- Plot Chart ---
            print("Generating plot...")
            df_1m.index.name = 'Date'
            
            hlines = dict(hlines=[supply_zone['bottom'], demand_zone['top']], colors=['r', 'g'], linestyle='--')
            
            mc = mpf.make_marketcolors(up='g', down='r', inherit=True)
            style = mpf.make_mpf_style(marketcolors=mc)
            
            chart_dir = os.path.join(project_root, "logs", "charts")
            os.makedirs(chart_dir, exist_ok=True)
            save_path = os.path.join(chart_dir, f"chart_{self.date_to_chart}.png")

            mpf.plot(
                df_1m, type='candle', style=style,
                title=f'SPY 1-Min Chart for {self.date_to_chart}',
                ylabel='Price ($)',
                hlines=hlines,
                fill_between=[
                    dict(y1=supply_zone['bottom'], y2=supply_zone['top'], alpha=0.2, color='r'),
                    dict(y1=demand_zone['bottom'], y2=demand_zone['top'], alpha=0.2, color='g')
                ],
                figsize=(20, 10), savefig=save_path
            )
            
            print(f"Chart saved successfully to: {save_path}")

        except Exception as e:
            print(f"An error occurred during chart generation: {e}")
        
        finally:
            self.chart_generated = True
            print("--- Chart generation complete. Shutting down. ---")
            self.stop_backtest = True # Use the correct flag to stop the backtest


def run_visualization_backtest(args):
    """Configures and runs the backtest for the visualization strategy."""
    api_key = POLYGON_CONFIG.get("API_KEY")
    if not api_key:
        print("Error: POLYGON_API_KEY not found in credentials.py.")
        return

    start_dt = datetime.strptime(args.date, "%Y-%m-%d")
    end_dt = start_dt.replace(hour=23, minute=59)

    VisualizationStrategy.run_backtest(
        PolygonDataBacktesting,
        backtesting_start=start_dt,
        backtesting_end=end_dt,
        has_paid_subscription=True,
        date_to_chart=args.date  # Pass the date to the strategy
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Visualize a specific day of backtest data for the ZRCE strategy.")
    parser.add_argument('--date', required=True, type=str, help="The date to visualize in YYYY-MM-DD format.")
    main_args = parser.parse_args()
    
    run_visualization_backtest(main_args)
