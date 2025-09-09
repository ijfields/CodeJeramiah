#!/usr/bin/env python3
"""
Scalable Backtesting Framework for ZRCE Strategy
Handles multiple dates, parameter optimization, and batch processing
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import logging
from pathlib import Path

# Add the root directory to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from strategies.mk_university.zrce_strategy.ZRCE_Strategy_Second_Chance import ZRCEStrategySecondChance
from lumibot.backtesting import PolygonDataBacktesting
from docs.mk university.zrce_strategy.tradier_fees import get_trading_fees

class ScalableBacktestFramework:
    """
    Framework for scaling backtests across multiple dates and parameters
    """
    
    def __init__(self, config_path=None):
        self.config = self.load_config(config_path)
        self.results_dir = Path("logs/scalable_backtests")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.results_dir / 'scalable_backtest.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def load_config(self, config_path=None):
        """Load configuration for scalable backtesting"""
        if config_path is None:
            config_path = "config/mk_university/zrce_strategy_config.json"
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Add scalable testing parameters
        config.update({
            "scalable_testing": {
                "date_ranges": [
                    {"start": "2024-01-01", "end": "2024-12-31", "name": "2024_full_year"},
                    {"start": "2025-01-01", "end": "2025-05-31", "name": "2025_q1_q2"},
                    {"start": "2024-06-01", "end": "2024-08-31", "name": "2024_summer"},
                    {"start": "2024-09-01", "end": "2024-12-31", "name": "2024_fall"}
                ],
                "parameter_sets": [
                    {
                        "name": "conservative",
                        "zone_buffer": 0.15,
                        "position_size": 0.05,
                        "max_trades_per_day": 1,
                        "min_volume_threshold": 2.0
                    },
                    {
                        "name": "moderate",
                        "zone_buffer": 0.10,
                        "position_size": 0.1,
                        "max_trades_per_day": 2,
                        "min_volume_threshold": 1.5
                    },
                    {
                        "name": "aggressive",
                        "zone_buffer": 0.05,
                        "position_size": 0.15,
                        "max_trades_per_day": 3,
                        "min_volume_threshold": 1.2
                    }
                ],
                "time_windows": [
                    {"start": "09:30", "end": "11:00", "name": "morning_session"},
                    {"start": "09:30", "end": "12:00", "name": "morning_extended"},
                    {"start": "09:30", "end": "15:45", "name": "full_day"}
                ]
            }
        })
        
        return config
    
    def generate_test_dates(self, start_date, end_date, volatility_threshold=0.02):
        """
        Generate test dates based on volatility criteria
        """
        # This would integrate with your volatility detection logic
        # For now, using a simple approach
        dates = []
        current_date = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        
        while current_date <= end_dt:
            # Skip weekends
            if current_date.weekday() < 5:  # Monday = 0, Friday = 4
                dates.append(current_date.strftime("%Y-%m-%d"))
            current_date += timedelta(days=1)
        
        return dates
    
    def run_single_backtest(self, test_config):
        """
        Run a single backtest with given configuration
        """
        try:
            # Create strategy instance with custom parameters
            strategy_class = self.create_strategy_with_params(test_config)
            
            # Get trading fees
            buy_fees, sell_fees = get_trading_fees(plan=test_config.get("fee_plan", "pro"))
            
            # Run backtest
            start_date = datetime.strptime(test_config['start_date'], "%Y-%m-%d")
            end_date = datetime.strptime(test_config['end_date'], "%Y-%m-%d")
            
            result = strategy_class.backtest(
                PolygonDataBacktesting,
                start_date,
                end_date,
                benchmark_asset="SPY",
                buy_trading_fees=buy_fees,
                sell_trading_fees=sell_fees,
                slippage=test_config.get("slippage", 0.0005),
                polygon_api_key=os.environ.get("POLYGON_API_KEY"),
                polygon_has_paid_subscription=True,
                name=test_config['test_name']
            )
            
            # Extract key metrics
            metrics = self.extract_backtest_metrics(result)
            metrics.update(test_config)
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Backtest failed for {test_config['test_name']}: {str(e)}")
            return {"error": str(e), **test_config}
    
    def create_strategy_with_params(self, test_config):
        """
        Create a strategy class with custom parameters
        """
        class CustomZRCEStrategy(ZRCEStrategySecondChance):
            def __init__(self, *args, **kwargs):
                # Override parameters with test config
                custom_params = {
                    "symbol": "SPY",
                    "zone_buffer": test_config.get('zone_buffer', 0.10),
                    "position_size": test_config.get('position_size', 0.1),
                    "max_trades_per_day": test_config.get('max_trades_per_day', 1),
                    "min_volume_threshold": test_config.get('min_volume_threshold', 1.5),
                    "trading_hours": {
                        "start": test_config.get('trading_start', "09:30"),
                        "end": test_config.get('trading_end', "15:45")
                    }
                }
                super().__init__(*args, **kwargs)
                self.parameters.update(custom_params)
        
        return CustomZRCEStrategy
    
    def extract_backtest_metrics(self, result):
        """
        Extract key performance metrics from backtest result
        """
        try:
            # Extract metrics from the backtest result
            # This will depend on the actual structure of your backtest results
            return {
                "total_return": getattr(result, 'total_return', 0),
                "sharpe_ratio": getattr(result, 'sharpe_ratio', 0),
                "max_drawdown": getattr(result, 'max_drawdown', 0),
                "win_rate": getattr(result, 'win_rate', 0),
                "total_trades": getattr(result, 'total_trades', 0),
                "profit_factor": getattr(result, 'profit_factor', 0)
            }
        except Exception as e:
            self.logger.error(f"Error extracting metrics: {str(e)}")
            return {}
    
    def run_parameter_optimization(self, date_range, parameter_sets):
        """
        Run optimization across different parameter sets
        """
        self.logger.info(f"Starting parameter optimization for {date_range['name']}")
        
        test_configs = []
        for param_set in parameter_sets:
            test_config = {
                "start_date": date_range["start"],
                "end_date": date_range["end"],
                "test_name": f"{date_range['name']}_{param_set['name']}",
                **param_set
            }
            test_configs.append(test_config)
        
        # Run tests in parallel
        results = self.run_parallel_backtests(test_configs)
        
        # Analyze results
        optimization_results = self.analyze_optimization_results(results)
        
        return optimization_results
    
    def run_parallel_backtests(self, test_configs, max_workers=4):
        """
        Run multiple backtests in parallel
        """
        results = []
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # Submit all backtests
            future_to_config = {
                executor.submit(self.run_single_backtest, config): config 
                for config in test_configs
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_config):
                config = future_to_config[future]
                try:
                    result = future.result()
                    results.append(result)
                    self.logger.info(f"Completed: {config['test_name']}")
                except Exception as e:
                    self.logger.error(f"Backtest failed for {config['test_name']}: {str(e)}")
        
        return results
    
    def analyze_optimization_results(self, results):
        """
        Analyze and rank optimization results
        """
        # Filter out failed tests
        valid_results = [r for r in results if 'error' not in r]
        
        if not valid_results:
            return {"error": "No valid results to analyze"}
        
        # Create DataFrame for analysis
        df = pd.DataFrame(valid_results)
        
        # Calculate composite score (customize based on your preferences)
        df['composite_score'] = (
            df['total_return'] * 0.4 +
            df['sharpe_ratio'] * 0.3 +
            (1 - abs(df['max_drawdown'])) * 0.2 +
            df['win_rate'] * 0.1
        )
        
        # Sort by composite score
        df = df.sort_values('composite_score', ascending=False)
        
        analysis = {
            "top_performers": df.head(5).to_dict('records'),
            "summary_stats": {
                "total_tests": len(valid_results),
                "avg_return": df['total_return'].mean(),
                "avg_sharpe": df['sharpe_ratio'].mean(),
                "best_return": df['total_return'].max(),
                "best_sharpe": df['sharpe_ratio'].max()
            },
            "parameter_insights": self.extract_parameter_insights(df)
        }
        
        return analysis
    
    def extract_parameter_insights(self, df):
        """
        Extract insights about parameter performance
        """
        insights = {}
        
        # Analyze zone_buffer performance
        zone_buffer_analysis = df.groupby('zone_buffer')['total_return'].agg(['mean', 'std', 'count'])
        insights['zone_buffer'] = zone_buffer_analysis.to_dict()
        
        # Analyze position_size performance
        position_size_analysis = df.groupby('position_size')['total_return'].agg(['mean', 'std', 'count'])
        insights['position_size'] = position_size_analysis.to_dict()
        
        return insights
    
    def run_comprehensive_scaling_test(self):
        """
        Run comprehensive scaling test across all configurations
        """
        self.logger.info("Starting comprehensive scaling test")
        
        config = self.config['scalable_testing']
        all_results = []
        
        # Test each date range with each parameter set
        for date_range in config['date_ranges']:
            self.logger.info(f"Testing date range: {date_range['name']}")
            
            # Run parameter optimization for this date range
            optimization_results = self.run_parameter_optimization(
                date_range, 
                config['parameter_sets']
            )
            
            optimization_results['date_range'] = date_range['name']
            all_results.append(optimization_results)
        
        # Save comprehensive results
        self.save_comprehensive_results(all_results)
        
        return all_results
    
    def save_comprehensive_results(self, results):
        """
        Save comprehensive results to files
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save detailed results
        with open(self.results_dir / f"comprehensive_results_{timestamp}.json", 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Create summary report
        self.create_summary_report(results, timestamp)
    
    def create_summary_report(self, results, timestamp):
        """
        Create a human-readable summary report
        """
        report_path = self.results_dir / f"summary_report_{timestamp}.md"
        
        with open(report_path, 'w') as f:
            f.write("# ZRCE Strategy Scaling Test Results\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            for result in results:
                if 'error' in result:
                    f.write(f"## {result['date_range']} - ERROR\n")
                    f.write(f"Error: {result['error']}\n\n")
                    continue
                
                f.write(f"## {result['date_range']}\n\n")
                
                # Top performers
                f.write("### Top Performers\n")
                for i, performer in enumerate(result['top_performers'][:3], 1):
                    f.write(f"{i}. **{performer['test_name']}**\n")
                    f.write(f"   - Return: {performer.get('total_return', 'N/A'):.2%}\n")
                    f.write(f"   - Sharpe: {performer.get('sharpe_ratio', 'N/A'):.2f}\n")
                    f.write(f"   - Max DD: {performer.get('max_drawdown', 'N/A'):.2%}\n\n")
                
                # Summary stats
                stats = result['summary_stats']
                f.write("### Summary Statistics\n")
                f.write(f"- Total Tests: {stats['total_tests']}\n")
                f.write(f"- Average Return: {stats['avg_return']:.2%}\n")
                f.write(f"- Average Sharpe: {stats['avg_sharpe']:.2f}\n")
                f.write(f"- Best Return: {stats['best_return']:.2%}\n")
                f.write(f"- Best Sharpe: {stats['best_sharpe']:.2f}\n\n")
        
        self.logger.info(f"Summary report saved to: {report_path}")

def main():
    """Main function to run scalable backtesting"""
    print("ZRCE Strategy Scalable Backtesting Framework")
    print("=" * 60)
    
    # Initialize framework
    framework = ScalableBacktestFramework()
    
    # Run comprehensive test
    results = framework.run_comprehensive_scaling_test()
    
    print("Scaling test complete!")
    print(f"Results saved to: {framework.results_dir}")

if __name__ == "__main__":
    main() 