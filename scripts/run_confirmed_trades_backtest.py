#!/usr/bin/env python3
"""
Confirmed Trades Backtest Runner

Runs the Dr. B TTM Squeeze strategies against confirmed trade dates from the matrix
to validate strategy performance on known A+ and B+ setups.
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
from drb_scanner_l6TgyJDziw4 import DrBOptionsStrategy as Strategy1H
from drb_scanner_sbX2Li3SS6E import DrBOptionsStrategy as CustomScanStrategy

# Import credentials
from credentials import POLYGON_CONFIG

class ConfirmedTradesBacktester:
    """
    Backtests Dr. B strategies against confirmed trade dates from the matrix
    """
    
    def __init__(self):
        self.confirmed_dates_file = project_root / "docs" / "mk university" / "zrce_strategy" / "known_setup_dates.csv"
        self.chart_matches_file = project_root / "comprehensive_chart_matches.csv"
        self.results_dir = project_root / "backtest_results" / "confirmed_trades"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Strategy mappings
        self.strategies = {
            "TTM_Squeeze_Scanner": TTMSqueezeStrategy,
            "1H_Trading_Strategy": Strategy1H,
            "Custom_Scan_Strategy": CustomScanStrategy
        }
        
    def load_confirmed_dates(self):
        """Load confirmed trade dates from the matrix"""
        try:
            # Load known setup dates
            setup_dates = pd.read_csv(self.confirmed_dates_file)
            setup_dates['date'] = pd.to_datetime(setup_dates['date'])
            
            # Load chart matches with OHLC data
            chart_matches = pd.read_csv(self.chart_matches_file)
            chart_matches['date'] = pd.to_datetime(chart_matches['date'])
            
            print(f"Loaded {len(setup_dates)} setup dates and {len(chart_matches)} chart matches")
            
            return setup_dates, chart_matches
            
        except Exception as e:
            print(f"Error loading confirmed dates: {e}")
            return pd.DataFrame(), pd.DataFrame()
    
    def filter_high_grade_setups(self, setup_dates, chart_matches):
        """Filter for A+ and B+ grade setups only"""
        # Filter setup dates for A+ and B+ grades
        high_grade_setups = setup_dates[
            setup_dates['grade'].isin(['A+', 'B+'])
        ].copy()
        
        # Filter chart matches for A+ and B+ grades
        high_grade_matches = chart_matches[
            chart_matches['type'].str.contains('A+|B+', na=False)
        ].copy()
        
        print(f"Found {len(high_grade_setups)} A+/B+ setups and {len(high_grade_matches)} A+/B+ matches")
        
        return high_grade_setups, high_grade_matches
    
    def create_backtest_periods(self, confirmed_dates):
        """Create backtest periods around confirmed trade dates"""
        backtest_periods = []
        
        for _, row in confirmed_dates.iterrows():
            trade_date = row['date']
            
            # Create 3-day window around the trade date
            start_date = trade_date - timedelta(days=1)  # 1 day before
            end_date = trade_date + timedelta(days=2)    # 2 days after
            
            backtest_periods.append({
                'chart_name': row.get('chart_name', 'unknown'),
                'grade': row.get('grade', row.get('type', 'Unknown')),
                'trade_date': trade_date,
                'start_date': start_date,
                'end_date': end_date,
                'description': row.get('description', row.get('type', ''))
            })
        
        return backtest_periods
    
    def run_strategy_backtest(self, strategy_class, strategy_name, period):
        """Run a single strategy backtest for a specific period"""
        try:
            print(f"\n🔄 Running {strategy_name} for {period['chart_name']} ({period['grade']}) on {period['trade_date'].strftime('%Y-%m-%d')}")
            
            # Customize strategy parameters for confirmed trades
            strategy_class.parameters.update({
                "watchlist": ["SPY", "QQQ", "AAPL", "TSLA", "MSFT", "NVDA", "AMD", "META"],
                "squeeze_dots_required": 3,  # Lower threshold for confirmed setups
                "min_volume_multiplier": 1.2,  # More lenient volume requirements
                "risk_per_trade": 0.05,  # Higher risk for confirmed A+/B+ trades
                "days_to_expiry": 7,  # Shorter expiry for precise timing
            })
            
            # Trading fees for options
            trading_fee = TradingFee(percent_fee=0.001)
            
            # Run backtest
            results = strategy_class.backtest(
                PolygonDataBacktesting,
                period['start_date'],
                period['end_date'],
                benchmark_asset="SPY",
                buy_trading_fees=[trading_fee],
                sell_trading_fees=[trading_fee],
                polygon_api_key=POLYGON_CONFIG["API_KEY"],
                polygon_has_paid_subscription=POLYGON_CONFIG["IS_PAID_SUBSCRIPTION"],
                show_plot=False,
                save_tearsheet=str(self.results_dir / f"{strategy_name}_{period['chart_name']}_tearsheet.html"),
                save_logfile=str(self.results_dir / f"{strategy_name}_{period['chart_name']}_log.txt")
            )
            
            # Extract key metrics
            final_value = results.portfolio_value
            total_return = (final_value - 100000) / 100000 * 100  # Assuming $100k starting capital
            
            result_summary = {
                'strategy': strategy_name,
                'chart_name': period['chart_name'],
                'grade': period['grade'],
                'trade_date': period['trade_date'],
                'start_date': period['start_date'],
                'end_date': period['end_date'],
                'final_value': final_value,
                'total_return_pct': total_return,
                'description': period['description'],
                'status': 'success'
            }
            
            print(f"✅ {strategy_name} - {period['chart_name']}: {total_return:.2f}% return")
            return result_summary
            
        except Exception as e:
            print(f"❌ Error running {strategy_name} for {period['chart_name']}: {e}")
            return {
                'strategy': strategy_name,
                'chart_name': period['chart_name'],
                'grade': period['grade'],
                'trade_date': period['trade_date'],
                'start_date': period['start_date'],
                'end_date': period['end_date'],
                'final_value': None,
                'total_return_pct': None,
                'description': period['description'],
                'status': 'failed',
                'error': str(e)
            }
    
    def run_all_confirmed_trades(self):
        """Run all strategies against all confirmed trade dates"""
        print("🚀 Starting Confirmed Trades Backtest Runner")
        print("=" * 60)
        
        # Load confirmed dates
        setup_dates, chart_matches = self.load_confirmed_dates()
        if setup_dates.empty and chart_matches.empty:
            print("❌ No confirmed dates found!")
            return
        
        # Filter for high-grade setups only (A+ and B+)
        high_grade_setups, high_grade_matches = self.filter_high_grade_setups(setup_dates, chart_matches)
        
        # Combine both datasets
        all_confirmed = pd.concat([
            high_grade_setups[['chart_name', 'date', 'grade', 'description']],
            high_grade_matches[['chart', 'date', 'type', 'type']].rename(columns={
                'chart': 'chart_name', 
                'type': 'grade',
                'type': 'description'  # Use type as description for matches
            })
        ], ignore_index=True)
        
        # Remove duplicates and sort by date
        all_confirmed = all_confirmed.drop_duplicates(['chart_name', 'date'])
        all_confirmed = all_confirmed.sort_values('date')
        
        print(f"📊 Total confirmed A+/B+ setups to test: {len(all_confirmed)}")
        
        # Create backtest periods
        backtest_periods = self.create_backtest_periods(all_confirmed)
        
        # Run backtests
        all_results = []
        
        for period in backtest_periods:
            print(f"\n📅 Testing period: {period['trade_date'].strftime('%Y-%m-%d')} ({period['grade']})")
            
            for strategy_name, strategy_class in self.strategies.items():
                result = self.run_strategy_backtest(strategy_class, strategy_name, period)
                all_results.append(result)
        
        # Save comprehensive results
        results_df = pd.DataFrame(all_results)
        results_file = self.results_dir / f"confirmed_trades_results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        results_df.to_csv(results_file, index=False)
        
        # Generate summary report
        self.generate_summary_report(results_df)
        
        print(f"\n✅ Backtest completed! Results saved to: {results_file}")
    
    def generate_summary_report(self, results_df):
        """Generate summary report of backtest results"""
        summary_file = self.results_dir / f"summary_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt"
        
        with open(summary_file, 'w') as f:
            f.write("CONFIRMED TRADES BACKTEST SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            
            # Overall statistics
            successful_tests = results_df[results_df['status'] == 'success']
            f.write(f"Total Tests Run: {len(results_df)}\n")
            f.write(f"Successful Tests: {len(successful_tests)}\n")
            f.write(f"Failed Tests: {len(results_df) - len(successful_tests)}\n\n")
            
            if not successful_tests.empty:
                # Performance by strategy
                f.write("PERFORMANCE BY STRATEGY:\n")
                f.write("-" * 30 + "\n")
                for strategy in successful_tests['strategy'].unique():
                    strategy_results = successful_tests[successful_tests['strategy'] == strategy]
                    avg_return = strategy_results['total_return_pct'].mean()
                    win_rate = (strategy_results['total_return_pct'] > 0).sum() / len(strategy_results) * 100
                    f.write(f"{strategy}:\n")
                    f.write(f"  Average Return: {avg_return:.2f}%\n")
                    f.write(f"  Win Rate: {win_rate:.1f}%\n")
                    f.write(f"  Tests: {len(strategy_results)}\n\n")
                
                # Performance by grade
                f.write("PERFORMANCE BY GRADE:\n")
                f.write("-" * 25 + "\n")
                for grade in successful_tests['grade'].unique():
                    grade_results = successful_tests[successful_tests['grade'] == grade]
                    avg_return = grade_results['total_return_pct'].mean()
                    win_rate = (grade_results['total_return_pct'] > 0).sum() / len(grade_results) * 100
                    f.write(f"{grade} Setups:\n")
                    f.write(f"  Average Return: {avg_return:.2f}%\n")
                    f.write(f"  Win Rate: {win_rate:.1f}%\n")
                    f.write(f"  Tests: {len(grade_results)}\n\n")
                
                # Best performing trades
                f.write("TOP 10 BEST PERFORMING TRADES:\n")
                f.write("-" * 35 + "\n")
                top_trades = successful_tests.nlargest(10, 'total_return_pct')
                for _, trade in top_trades.iterrows():
                    f.write(f"{trade['chart_name']} ({trade['grade']}) - {trade['strategy']}: {trade['total_return_pct']:.2f}%\n")
        
        print(f"📊 Summary report saved to: {summary_file}")

def main():
    """Main entry point"""
    backtester = ConfirmedTradesBacktester()
    backtester.run_all_confirmed_trades()

if __name__ == "__main__":
    main()