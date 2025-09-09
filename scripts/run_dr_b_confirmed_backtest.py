#!/usr/bin/env python3
"""
Dr. B Confirmed Trades Backtest Runner

Runs the Dr. B TTM Squeeze strategies against the actual confirmed trade dates
and tickers from his YouTube videos to validate strategy performance.

Confirmed trades from:
- l6TgyJDziw4: TSLA put 2/22/21 (actual trade with P&L)
- sbX2Li3SS6E: THC, IBB, SQ, TNDM, TEAM on 7/21/21 (scan results)  
- S1B86tuxSyw: Full scan results from 3/31/21 (32 tickers)
"""

import os
import sys
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from lumibot.backtesting import PolygonDataBacktesting
from lumibot.entities import TradingFee

# Import our Dr. B strategies
sys.path.append(str(project_root / "examples" / "dr b" / "scanners"))
from drb_scanner_S1B86tuxSyw import DrBOptionsStrategy as TTMSqueezeStrategy

# Import new TOS converted strategy  
tos_strategy_path = project_root / "strategies" / "tos_squeeze_ema"
sys.path.append(str(tos_strategy_path))
# Also add libs path for the indicator import
libs_path = project_root / "libs"
sys.path.append(str(libs_path))

from lumibot_strategy import TOSSqueezeEMAStrategy

# Import credentials
from credentials import POLYGON_CONFIG

class DrBConfirmedTradesBacktester:
    """
    Backtests Dr. B strategies against his actual confirmed trade dates and tickers
    """
    
    def __init__(self):
        self.confirmed_trades_file = project_root / "docs" / "dr_b_confirmed_trades.csv"
        self.results_dir = project_root / "backtest_results" / "dr_b_confirmed"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Strategy mappings
        self.strategies = {
            "TTM_Squeeze_Options": TTMSqueezeStrategy,
            "TOS_Squeeze_EMA": TOSSqueezeEMAStrategy,
        }
        
    def load_confirmed_trades(self):
        """Load Dr. B's confirmed trade data"""
        try:
            trades_df = pd.read_csv(self.confirmed_trades_file)
            trades_df['trade_date'] = pd.to_datetime(trades_df['trade_date'])
            
            print(f"Loaded {len(trades_df)} confirmed trades from Dr. B videos")
            print(f"Date range: {trades_df['trade_date'].min()} to {trades_df['trade_date'].max()}")
            
            # Group by video for analysis
            by_video = trades_df.groupby(['video_id', 'video_name']).size()
            print("\nTrades by video:")
            for (video_id, video_name), count in by_video.items():
                print(f"   {video_name}: {count} trades")
            
            return trades_df
            
        except Exception as e:
            print(f"ERROR loading confirmed trades: {e}")
            return pd.DataFrame()
    
    def create_backtest_scenarios(self, trades_df):
        """Create backtest scenarios for each confirmed trade period"""
        scenarios = []
        
        # Group trades by date for batched backtesting
        for trade_date, day_trades in trades_df.groupby('trade_date'):
            # Create 5-day window around the trade date
            start_date = trade_date - timedelta(days=2)
            end_date = trade_date + timedelta(days=3)
            
            # Get unique tickers for this date
            tickers = day_trades['ticker'].dropna().unique().tolist()
            
            if tickers:
                scenarios.append({
                    'trade_date': trade_date,
                    'start_date': start_date,
                    'end_date': end_date,
                    'tickers': tickers,
                    'video_info': day_trades[['video_id', 'video_name', 'notes']].iloc[0].to_dict(),
                    'trade_count': len(day_trades)
                })
        
        return scenarios
    
    def run_strategy_backtest(self, strategy_class, strategy_name, scenario):
        """Run a single strategy backtest for a specific scenario"""
        try:
            print(f"\nRunning {strategy_name} for {scenario['trade_date'].strftime('%Y-%m-%d')}")
            print(f"   Video: {scenario['video_info']['video_name']}")
            print(f"   Tickers: {scenario['tickers']}")
            
            # Customize strategy parameters for the confirmed trades
            original_watchlist = strategy_class.parameters.get("watchlist", [])
            strategy_class.parameters.update({
                "watchlist": scenario['tickers'],  # Use Dr. B's exact tickers
                "risk_per_trade": 0.10,  # Higher risk for confirmed setups
                "max_positions": len(scenario['tickers']),  # Allow all tickers
            })
            
            # For options strategies, adjust parameters
            if "Options" in strategy_name:
                strategy_class.parameters.update({
                    "squeeze_dots_required": 3,  # Lower threshold
                    "days_to_expiry": 5,  # Short expiry like Dr. B
                })
            
            # Trading fees
            trading_fee = TradingFee(percent_fee=0.001)
            
            # Run backtest
            results = strategy_class.backtest(
                PolygonDataBacktesting,
                scenario['start_date'],
                scenario['end_date'],
                benchmark_asset="SPY",
                buy_trading_fees=[trading_fee],
                sell_trading_fees=[trading_fee],
                polygon_api_key=POLYGON_CONFIG["API_KEY"],
                polygon_has_paid_subscription=POLYGON_CONFIG["IS_PAID_SUBSCRIPTION"],
                show_plot=False,
                save_tearsheet=str(self.results_dir / f"{strategy_name}_{scenario['trade_date'].strftime('%Y%m%d')}_tearsheet.html")
            )
            
            # Restore original watchlist
            strategy_class.parameters["watchlist"] = original_watchlist
            
            # Extract key metrics
            portfolio_stats = results.get_portfolio_stats()
            
            result_summary = {
                'strategy': strategy_name,
                'trade_date': scenario['trade_date'],
                'video_id': scenario['video_info']['video_id'],
                'video_name': scenario['video_info']['video_name'],
                'tickers': ','.join(scenario['tickers']),
                'ticker_count': len(scenario['tickers']),
                'start_date': scenario['start_date'],
                'end_date': scenario['end_date'],
                'total_return_pct': portfolio_stats.get('total_return_pct', 0),
                'total_trades': portfolio_stats.get('total_trades', 0),
                'win_rate': portfolio_stats.get('win_rate', 0),
                'avg_win': portfolio_stats.get('avg_win', 0),
                'avg_loss': portfolio_stats.get('avg_loss', 0),
                'max_drawdown': portfolio_stats.get('max_drawdown', 0),
                'sharpe_ratio': portfolio_stats.get('sharpe_ratio', 0),
                'status': 'success'
            }
            
            total_return = result_summary['total_return_pct']
            print(f"SUCCESS {strategy_name}: {total_return:.2f}% return, {result_summary['total_trades']} trades")
            return result_summary
            
        except Exception as e:
            print(f"ERROR running {strategy_name}: {e}")
            return {
                'strategy': strategy_name,
                'trade_date': scenario['trade_date'],
                'video_id': scenario['video_info']['video_id'],
                'video_name': scenario['video_info']['video_name'],
                'tickers': ','.join(scenario['tickers']),
                'status': 'failed',
                'error': str(e)
            }
    
    def run_all_confirmed_trades(self):
        """Run all strategies against all confirmed trade scenarios"""
        print("Starting Dr. B Confirmed Trades Backtest")
        print("=" * 60)
        
        # Load confirmed trades
        trades_df = self.load_confirmed_trades()
        if trades_df.empty:
            print("ERROR No confirmed trades found!")
            return
        
        # Create backtest scenarios
        scenarios = self.create_backtest_scenarios(trades_df)
        print(f"\nCreated {len(scenarios)} backtest scenarios")
        
        # Run backtests
        all_results = []
        
        for scenario in scenarios:
            print(f"\n" + "="*50)
            print(f"Testing scenario: {scenario['trade_date'].strftime('%Y-%m-%d')}")
            print(f"Video: {scenario['video_info']['video_name']}")
            
            for strategy_name, strategy_class in self.strategies.items():
                result = self.run_strategy_backtest(strategy_class, strategy_name, scenario)
                all_results.append(result)
        
        # Save comprehensive results
        results_df = pd.DataFrame(all_results)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')
        results_file = self.results_dir / f"dr_b_confirmed_results_{timestamp}.csv"
        results_df.to_csv(results_file, index=False)
        
        # Generate summary report
        self.generate_summary_report(results_df, trades_df)
        
        print(f"\nBacktest completed! Results saved to: {results_file}")
    
    def generate_summary_report(self, results_df, trades_df):
        """Generate summary report comparing strategy performance to Dr. B's actual results"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')
        summary_file = self.results_dir / f"dr_b_summary_{timestamp}.txt"
        
        successful_results = results_df[results_df['status'] == 'success'].copy()
        
        with open(summary_file, 'w') as f:
            f.write("DR. B CONFIRMED TRADES BACKTEST SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            
            # Overall statistics
            f.write(f"Total Tests Run: {len(results_df)}\n")
            f.write(f"Successful Tests: {len(successful_results)}\n")
            f.write(f"Failed Tests: {len(results_df) - len(successful_results)}\n\n")
            
            if not successful_results.empty:
                # Performance by strategy
                f.write("PERFORMANCE BY STRATEGY:\n")
                f.write("-" * 40 + "\n")
                for strategy in successful_results['strategy'].unique():
                    strategy_results = successful_results[successful_results['strategy'] == strategy]
                    avg_return = strategy_results['total_return_pct'].mean()
                    win_rate = strategy_results['win_rate'].mean()
                    total_trades = strategy_results['total_trades'].sum()
                    
                    f.write(f"{strategy}:\n")
                    f.write(f"  Average Return: {avg_return:.2f}%\n")
                    f.write(f"  Average Win Rate: {win_rate:.1f}%\n")
                    f.write(f"  Total Trades: {total_trades}\n")
                    f.write(f"  Scenarios: {len(strategy_results)}\n\n")
                
                # Performance by video/date
                f.write("PERFORMANCE BY DR. B VIDEO:\n")
                f.write("-" * 35 + "\n")
                for video_name in successful_results['video_name'].unique():
                    video_results = successful_results[successful_results['video_name'] == video_name]
                    avg_return = video_results['total_return_pct'].mean()
                    
                    f.write(f"{video_name}:\n")
                    f.write(f"  Average Return: {avg_return:.2f}%\n")
                    f.write(f"  Strategies Tested: {len(video_results)}\n\n")
                
                # Comparison to Dr. B's actual TSLA trade
                tesla_trade = trades_df[(trades_df['ticker'] == 'TSLA') & 
                                       (trades_df['profit_loss'].notna())]
                if not tesla_trade.empty:
                    actual_profit = tesla_trade.iloc[0]['profit_loss']
                    entry_price = tesla_trade.iloc[0]['entry_price']
                    actual_return_pct = (actual_profit / entry_price) * 100
                    
                    f.write("DR. B'S ACTUAL TSLA TRADE COMPARISON:\n")
                    f.write("-" * 45 + "\n")
                    f.write(f"Dr. B's Actual TSLA Put Trade (2/22/21):\n")
                    f.write(f"  Entry: ${entry_price}\n")
                    f.write(f"  Exit: ${tesla_trade.iloc[0]['exit_price']}\n")
                    f.write(f"  Profit: ${actual_profit} ({actual_return_pct:.1f}%)\n\n")
                    
                    # Find our strategy results for TSLA date
                    tesla_date_results = successful_results[
                        (successful_results['trade_date'] == '2021-02-22') &
                        (successful_results['tickers'].str.contains('TSLA'))
                    ]
                    
                    if not tesla_date_results.empty:
                        f.write("Our Strategy Results for Same Date/Ticker:\n")
                        for _, result in tesla_date_results.iterrows():
                            f.write(f"  {result['strategy']}: {result['total_return_pct']:.1f}%\n")
                
                # Best performing scenarios
                f.write("\nTOP 5 BEST PERFORMING SCENARIOS:\n")
                f.write("-" * 40 + "\n")
                top_scenarios = successful_results.nlargest(5, 'total_return_pct')
                for _, scenario in top_scenarios.iterrows():
                    f.write(f"{scenario['video_name']} - {scenario['strategy']}: "
                           f"{scenario['total_return_pct']:.2f}% "
                           f"({scenario['ticker_count']} tickers)\n")
        
        print(f"Summary report saved to: {summary_file}")

def main():
    """Main entry point"""
    backtester = DrBConfirmedTradesBacktester()
    backtester.run_all_confirmed_trades()

if __name__ == "__main__":
    main()