#!/usr/bin/env python3
"""
Batch Backtest Runner for ZRCE Strategy
Runs multiple backtests with different configurations efficiently
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# Add the root directory to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from strategies.mk_university.zrce_strategy.ZRCE_Strategy_Second_Chance import ZRCEStrategySecondChance
from lumibot.backtesting import PolygonDataBacktesting

class BatchBacktestRunner:
    """
    Runs multiple backtests in batch with different configurations
    """
    
    def __init__(self, config_path=None):
        self.config = self.load_config(config_path)
        self.results_dir = Path("logs/batch_backtests")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.results_dir / 'batch_backtest.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        # Track batch progress
        self.batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.completed_tests = 0
        self.failed_tests = 0
    
    def load_config(self, config_path=None):
        """Load batch testing configuration"""
        if config_path is None:
            config_path = "config/mk_university/zrce_strategy_config.json"
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Add batch testing parameters
        config.update({
            "batch_testing": {
                "test_scenarios": [
                    {
                        "name": "conservative_morning",
                        "description": "Conservative parameters, morning session only",
                        "parameters": {
                            "zone_buffer": 0.15,
                            "position_size": 0.05,
                            "max_trades_per_day": 1,
                            "min_volume_threshold": 2.0,
                            "trading_hours": {"start": "09:30", "end": "11:00"}
                        }
                    },
                    {
                        "name": "moderate_morning",
                        "description": "Moderate parameters, morning session only",
                        "parameters": {
                            "zone_buffer": 0.10,
                            "position_size": 0.1,
                            "max_trades_per_day": 2,
                            "min_volume_threshold": 1.5,
                            "trading_hours": {"start": "09:30", "end": "11:00"}
                        }
                    },
                    {
                        "name": "aggressive_morning",
                        "description": "Aggressive parameters, morning session only",
                        "parameters": {
                            "zone_buffer": 0.05,
                            "position_size": 0.15,
                            "max_trades_per_day": 3,
                            "min_volume_threshold": 1.2,
                            "trading_hours": {"start": "09:30", "end": "11:00"}
                        },
                        "fee_plan": "pro",
                        "slippage": 0.001
                    },
                    {
                        "name": "moderate_full_day",
                        "description": "Moderate parameters, full trading day",
                        "parameters": {
                            "zone_buffer": 0.10,
                            "position_size": 0.1,
                            "max_trades_per_day": 2,
                            "min_volume_threshold": 1.5,
                            "trading_hours": {"start": "09:30", "end": "15:45"}
                        },
                        "fee_plan": "pro",
                        "slippage": 0.0005
                    }
                ],
                "test_dates": [
                    {"start": "2023-01-01", "end": "2024-12-31", "name": "2_year_comprehensive"}
                ],
                "parallel_workers": 2,
                "max_retries": 3
            }
        })
        
        return config
    
    def create_strategy_with_parameters(self, scenario_params):
        """
        Create a strategy class with custom parameters
        """
        class CustomZRCEStrategy(ZRCEStrategySecondChance):
            def __init__(self, *args, **kwargs):
                # Override parameters with scenario config
                custom_params = {
                    "symbol": "SPY",
                    **scenario_params
                }
                super().__init__(*args, **kwargs)
                self.parameters.update(custom_params)
        
        return CustomZRCEStrategy
    
    def run_single_backtest(self, test_config):
        """
        Run a single backtest with given configuration
        """
        try:
            self.logger.info(f"Starting backtest: {test_config['test_name']}")
            
            # Create strategy with custom parameters
            strategy_class = self.create_strategy_with_parameters(test_config['parameters'])
            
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
            
            # Extract metrics
            metrics = self.extract_backtest_metrics(result)
            metrics.update(test_config)
            
            self.completed_tests += 1
            self.logger.info(f"Completed backtest: {test_config['test_name']}")
            
            return metrics
            
        except Exception as e:
            self.failed_tests += 1
            self.logger.error(f"Backtest failed for {test_config['test_name']}: {str(e)}")
            return {"error": str(e), **test_config}
    
    def extract_backtest_metrics(self, result):
        """
        Extract key performance metrics from backtest result
        """
        try:
            # This will need to be adapted based on your actual backtest result structure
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
    
    def generate_test_configs(self):
        """
        Generate all test configurations
        """
        config = self.config['batch_testing']
        test_configs = []
        
        for scenario in config['test_scenarios']:
            for date_range in config['test_dates']:
                test_config = {
                    "test_name": f"{scenario['name']}_{date_range['name']}",
                    "scenario_name": scenario['name'],
                    "date_range_name": date_range['name'],
                    "start_date": date_range['start'],
                    "end_date": date_range['end'],
                    "parameters": scenario['parameters'],
                    "fee_plan": scenario.get("fee_plan", "pro"),
                    "slippage": scenario.get("slippage", 0.0005),
                    "description": scenario['description']
                }
                test_configs.append(test_config)
        
        return test_configs
    
    def run_batch_backtests(self, max_workers=None):
        """
        Run all batch backtests
        """
        if max_workers is None:
            max_workers = self.config['batch_testing']['parallel_workers']
        
        test_configs = self.generate_test_configs()
        total_tests = len(test_configs)
        
        self.logger.info(f"Starting batch backtest with {total_tests} tests using {max_workers} workers")
        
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
                    
                    # Progress update
                    completed = len(results)
                    progress = (completed / total_tests) * 100
                    self.logger.info(f"Progress: {completed}/{total_tests} ({progress:.1f}%)")
                    
                except Exception as e:
                    self.logger.error(f"Backtest failed for {config['test_name']}: {str(e)}")
                    results.append({"error": str(e), **config})
        
        return results
    
    def analyze_batch_results(self, results):
        """
        Analyze batch backtest results
        """
        # Filter out failed tests
        valid_results = [r for r in results if 'error' not in r]
        failed_results = [r for r in results if 'error' in r]
        
        if not valid_results:
            return {"error": "No valid results to analyze"}
        
        # Create DataFrame for analysis
        df = pd.DataFrame(valid_results)
        
        # Calculate composite score
        df['composite_score'] = (
            df['total_return'] * 0.4 +
            df['sharpe_ratio'] * 0.3 +
            (1 - abs(df['max_drawdown'])) * 0.2 +
            df['win_rate'] * 0.1
        )
        
        # Sort by composite score
        df = df.sort_values('composite_score', ascending=False)
        
        analysis = {
            "summary": {
                "total_tests": len(results),
                "successful_tests": len(valid_results),
                "failed_tests": len(failed_results),
                "success_rate": len(valid_results) / len(results) * 100
            },
            "top_performers": df.head(10).to_dict('records'),
            "scenario_analysis": self.analyze_scenarios(df),
            "date_analysis": self.analyze_dates(df),
            "parameter_insights": self.extract_parameter_insights(df)
        }
        
        return analysis
    
    def analyze_scenarios(self, df):
        """
        Analyze performance by scenario
        """
        scenario_analysis = {}
        
        for scenario in df['scenario_name'].unique():
            scenario_data = df[df['scenario_name'] == scenario]
            scenario_analysis[scenario] = {
                "count": len(scenario_data),
                "avg_return": scenario_data['total_return'].mean(),
                "avg_sharpe": scenario_data['sharpe_ratio'].mean(),
                "avg_drawdown": scenario_data['max_drawdown'].mean(),
                "best_return": scenario_data['total_return'].max(),
                "worst_return": scenario_data['total_return'].min()
            }
        
        return scenario_analysis
    
    def analyze_dates(self, df):
        """
        Analyze performance by date range
        """
        date_analysis = {}
        
        for date_range in df['date_range_name'].unique():
            date_data = df[df['date_range_name'] == date_range]
            date_analysis[date_range] = {
                "count": len(date_data),
                "avg_return": date_data['total_return'].mean(),
                "avg_sharpe": date_data['sharpe_ratio'].mean(),
                "avg_drawdown": date_data['max_drawdown'].mean(),
                "best_return": date_data['total_return'].max(),
                "worst_return": date_data['total_return'].min()
            }
        
        return date_analysis
    
    def extract_parameter_insights(self, df):
        """
        Extract insights about parameter performance
        """
        insights = {}
        
        # Analyze zone_buffer performance
        if 'zone_buffer' in df.columns:
            zone_buffer_analysis = df.groupby('zone_buffer')['total_return'].agg(['mean', 'std', 'count'])
            insights['zone_buffer'] = zone_buffer_analysis.to_dict()
        
        # Analyze position_size performance
        if 'position_size' in df.columns:
            position_size_analysis = df.groupby('position_size')['total_return'].agg(['mean', 'std', 'count'])
            insights['position_size'] = position_size_analysis.to_dict()
        
        return insights
    
    def save_batch_results(self, results, analysis):
        """
        Save batch results to files
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save detailed results
        results_df = pd.DataFrame(results)
        results_df.to_csv(self.results_dir / f"batch_results_{timestamp}.csv", index=False)
        
        # Save analysis
        with open(self.results_dir / f"batch_analysis_{timestamp}.json", 'w') as f:
            json.dump(analysis, f, indent=2, default=str)
        
        # Create summary report
        self.create_batch_summary_report(results, analysis, timestamp)
        
        self.logger.info(f"Batch results saved to: {self.results_dir}")
    
    def create_batch_summary_report(self, results, analysis, timestamp):
        """
        Create a human-readable summary report
        """
        report_path = self.results_dir / f"batch_summary_{timestamp}.md"
        
        with open(report_path, 'w') as f:
            f.write("# ZRCE Strategy Batch Backtest Results\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Batch ID: {self.batch_id}\n\n")
            
            # Summary statistics
            summary = analysis['summary']
            f.write("## Summary Statistics\n\n")
            f.write(f"- Total Tests: {summary['total_tests']}\n")
            f.write(f"- Successful Tests: {summary['successful_tests']}\n")
            f.write(f"- Failed Tests: {summary['failed_tests']}\n")
            f.write(f"- Success Rate: {summary['success_rate']:.1f}%\n\n")
            
            # Top performers
            f.write("## Top 10 Performers\n\n")
            for i, performer in enumerate(analysis['top_performers'][:10], 1):
                f.write(f"{i}. **{performer['test_name']}**\n")
                f.write(f"   - Return: {performer.get('total_return', 'N/A'):.2%}\n")
                f.write(f"   - Sharpe: {performer.get('sharpe_ratio', 'N/A'):.2f}\n")
                f.write(f"   - Max DD: {performer.get('max_drawdown', 'N/A'):.2%}\n")
                f.write(f"   - Scenario: {performer.get('scenario_name', 'N/A')}\n")
                f.write(f"   - Date Range: {performer.get('date_range_name', 'N/A')}\n\n")
            
            # Scenario analysis
            f.write("## Scenario Analysis\n\n")
            for scenario, stats in analysis['scenario_analysis'].items():
                f.write(f"### {scenario.replace('_', ' ').title()}\n")
                f.write(f"- Count: {stats['count']}\n")
                f.write(f"- Average Return: {stats['avg_return']:.2%}\n")
                f.write(f"- Average Sharpe: {stats['avg_sharpe']:.2f}\n")
                f.write(f"- Best Return: {stats['best_return']:.2%}\n")
                f.write(f"- Worst Return: {stats['worst_return']:.2%}\n\n")
            
            # Date analysis
            f.write("## Date Range Analysis\n\n")
            for date_range, stats in analysis['date_analysis'].items():
                f.write(f"### {date_range.replace('_', ' ').title()}\n")
                f.write(f"- Count: {stats['count']}\n")
                f.write(f"- Average Return: {stats['avg_return']:.2%}\n")
                f.write(f"- Average Sharpe: {stats['avg_sharpe']:.2f}\n")
                f.write(f"- Best Return: {stats['best_return']:.2%}\n")
                f.write(f"- Worst Return: {stats['worst_return']:.2%}\n\n")
        
        self.logger.info(f"Summary report saved to: {report_path}")
    
    def run_comprehensive_batch_test(self):
        """
        Run comprehensive batch testing
        """
        self.logger.info("Starting comprehensive batch backtest")
        
        # Run batch backtests
        results = self.run_batch_backtests()
        
        # Analyze results
        analysis = self.analyze_batch_results(results)
        
        # Save results
        self.save_batch_results(results, analysis)
        
        self.logger.info("Batch backtest complete!")
        self.logger.info(f"Completed: {self.completed_tests}, Failed: {self.failed_tests}")
        
        return results, analysis

def main():
    """Main function to run batch backtesting"""
    print("ZRCE Strategy Batch Backtest Runner")
    print("=" * 60)
    
    # Initialize runner
    runner = BatchBacktestRunner()
    
    # Run comprehensive batch test
    results, analysis = runner.run_comprehensive_batch_test()
    
    print("Batch backtest complete!")
    print(f"Results saved to: {runner.results_dir}")

if __name__ == "__main__":
    main() 