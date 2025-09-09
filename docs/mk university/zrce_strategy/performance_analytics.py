#!/usr/bin/env python3
"""
Performance Analytics for ZRCE Strategy
Analyzes and visualizes backtest results across multiple runs
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import json
import glob
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Add the root directory to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

class PerformanceAnalytics:
    """
    Analyzes and visualizes ZRCE strategy performance
    """
    
    def __init__(self, logs_dir="logs"):
        self.logs_dir = Path(logs_dir)
        self.results_dir = Path("results/analytics")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Set plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def load_backtest_results(self, pattern="*.csv"):
        """
        Load all backtest results from logs directory
        """
        results = []
        
        # Find all CSV files in logs directory
        csv_files = glob.glob(str(self.logs_dir / "**/*.csv"), recursive=True)
        
        for file_path in csv_files:
            try:
                # Check if it's a stats file
                if "stats.csv" in file_path:
                    df = pd.read_csv(file_path)
                    
                    # Extract test name from file path
                    test_name = Path(file_path).parent.name
                    
                    # Add metadata
                    df['test_name'] = test_name
                    df['file_path'] = file_path
                    
                    results.append(df)
                    
            except Exception as e:
                print(f"Error loading {file_path}: {str(e)}")
        
        if results:
            return pd.concat(results, ignore_index=True)
        else:
            return pd.DataFrame()
    
    def load_trade_results(self, pattern="*.csv"):
        """
        Load all trade results from logs directory
        """
        results = []
        
        # Find all CSV files in logs directory
        csv_files = glob.glob(str(self.logs_dir / "**/*.csv"), recursive=True)
        
        for file_path in csv_files:
            try:
                # Check if it's a trades file
                if "trades.csv" in file_path:
                    df = pd.read_csv(file_path)
                    
                    # Extract test name from file path
                    test_name = Path(file_path).parent.name
                    
                    # Add metadata
                    df['test_name'] = test_name
                    df['file_path'] = file_path
                    
                    results.append(df)
                    
            except Exception as e:
                print(f"Error loading {file_path}: {str(e)}")
        
        if results:
            return pd.concat(results, ignore_index=True)
        else:
            return pd.DataFrame()
    
    def calculate_performance_metrics(self, stats_df):
        """
        Calculate comprehensive performance metrics
        """
        if stats_df.empty:
            return pd.DataFrame()
        
        metrics = []
        
        for test_name in stats_df['test_name'].unique():
            test_data = stats_df[stats_df['test_name'] == test_name].copy()
            
            if test_data.empty:
                continue
            
            # Calculate basic metrics
            total_return = (test_data['portfolio_value'].iloc[-1] - test_data['portfolio_value'].iloc[0]) / test_data['portfolio_value'].iloc[0]
            
            # Calculate returns
            test_data['returns'] = test_data['portfolio_value'].pct_change()
            
            # Calculate Sharpe ratio (assuming risk-free rate of 0)
            sharpe_ratio = test_data['returns'].mean() / test_data['returns'].std() * np.sqrt(252) if test_data['returns'].std() > 0 else 0
            
            # Calculate maximum drawdown
            test_data['cumulative_max'] = test_data['portfolio_value'].cummax()
            test_data['drawdown'] = (test_data['portfolio_value'] - test_data['cumulative_max']) / test_data['cumulative_max']
            max_drawdown = test_data['drawdown'].min()
            
            # Calculate volatility
            volatility = test_data['returns'].std() * np.sqrt(252)
            
            # Calculate win rate (if we have trade data)
            win_rate = 0.5  # Default assumption
            
            # Calculate profit factor (if we have trade data)
            profit_factor = 1.0  # Default assumption
            
            metrics.append({
                'test_name': test_name,
                'total_return': total_return,
                'sharpe_ratio': sharpe_ratio,
                'max_drawdown': max_drawdown,
                'volatility': volatility,
                'win_rate': win_rate,
                'profit_factor': profit_factor,
                'start_value': test_data['portfolio_value'].iloc[0],
                'end_value': test_data['portfolio_value'].iloc[-1],
                'trading_days': len(test_data),
                'final_return': test_data['return'].iloc[-1] if 'return' in test_data.columns else 0
            })
        
        return pd.DataFrame(metrics)
    
    def analyze_trade_performance(self, trades_df):
        """
        Analyze individual trade performance
        """
        if trades_df.empty:
            return pd.DataFrame()
        
        trade_metrics = []
        
        for test_name in trades_df['test_name'].unique():
            test_trades = trades_df[trades_df['test_name'] == test_name].copy()
            
            if test_trades.empty:
                continue
            
            # Filter for completed trades
            completed_trades = test_trades[test_trades['status'] == 'fill']
            
            if completed_trades.empty:
                continue
            
            # Calculate trade metrics
            total_trades = len(completed_trades)
            winning_trades = len(completed_trades[completed_trades['price'] > 0])  # Simplified logic
            
            win_rate = winning_trades / total_trades if total_trades > 0 else 0
            
            # Calculate average trade metrics
            avg_trade_cost = completed_trades['trade_cost'].mean() if 'trade_cost' in completed_trades.columns else 0
            
            trade_metrics.append({
                'test_name': test_name,
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'win_rate': win_rate,
                'avg_trade_cost': avg_trade_cost
            })
        
        return pd.DataFrame(trade_metrics)
    
    def create_performance_dashboard(self, stats_df, trades_df=None):
        """
        Create comprehensive performance dashboard
        """
        # Calculate performance metrics
        performance_metrics = self.calculate_performance_metrics(stats_df)
        
        if performance_metrics.empty:
            print("No performance data available")
            return
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                'Total Returns by Test',
                'Sharpe Ratio Distribution',
                'Maximum Drawdown by Test',
                'Return vs Risk Scatter',
                'Performance Timeline',
                'Win Rate Analysis'
            ),
            specs=[[{"type": "bar"}, {"type": "histogram"}],
                   [{"type": "bar"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "bar"}]]
        )
        
        # 1. Total Returns by Test
        fig.add_trace(
            go.Bar(
                x=performance_metrics['test_name'],
                y=performance_metrics['total_return'] * 100,
                name='Total Return (%)',
                marker_color='lightblue'
            ),
            row=1, col=1
        )
        
        # 2. Sharpe Ratio Distribution (safe histogram only; avoid KDE to prevent LinAlgError)
        sharpe_vals = performance_metrics['sharpe_ratio'].fillna(0).astype(float)
        fig.add_trace(
            go.Histogram(
                x=sharpe_vals,
                name='Sharpe Ratio (hist)',
                nbinsx=10,
                marker_color='lightgreen'
            ),
            row=1, col=2
        )
        
        # 3. Maximum Drawdown by Test
        fig.add_trace(
            go.Bar(
                x=performance_metrics['test_name'],
                y=performance_metrics['max_drawdown'] * 100,
                name='Max Drawdown (%)',
                marker_color='lightcoral'
            ),
            row=2, col=1
        )
        
        # 4. Return vs Risk Scatter
        fig.add_trace(
            go.Scatter(
                x=performance_metrics['volatility'] * 100,
                y=performance_metrics['total_return'] * 100,
                mode='markers+text',
                text=performance_metrics['test_name'],
                textposition="top center",
                name='Return vs Risk',
                marker=dict(size=10, color='purple')
            ),
            row=2, col=2
        )
        
        # 5. Performance Timeline (simplified)
        if not stats_df.empty:
            sample_test = stats_df['test_name'].iloc[0]
            sample_data = stats_df[stats_df['test_name'] == sample_test]
            
            fig.add_trace(
                go.Scatter(
                    x=pd.to_datetime(sample_data['datetime']),
                    y=sample_data['portfolio_value'],
                    mode='lines',
                    name=f'Portfolio Value - {sample_test}',
                    line=dict(color='blue')
                ),
                row=3, col=1
            )
        
        # 6. Win Rate Analysis
        if trades_df is not None:
            trade_metrics = self.analyze_trade_performance(trades_df)
            if not trade_metrics.empty:
                fig.add_trace(
                    go.Bar(
                        x=trade_metrics['test_name'],
                        y=trade_metrics['win_rate'] * 100,
                        name='Win Rate (%)',
                        marker_color='gold'
                    ),
                    row=3, col=2
                )
        
        # Update layout
        fig.update_layout(
            title="ZRCE Strategy Performance Dashboard",
            height=1200,
            showlegend=False
        )
        
        # Save dashboard
        dashboard_path = self.results_dir / "performance_dashboard.html"
        fig.write_html(str(dashboard_path))
        
        print(f"Performance dashboard saved to: {dashboard_path}")
        
        return fig
    
    def create_comparison_report(self, performance_metrics):
        """
        Create a comparison report of different test configurations
        """
        if performance_metrics.empty:
            return
        
        # Create comparison table
        comparison_data = []
        
        for _, row in performance_metrics.iterrows():
            comparison_data.append({
                'Test Name': row['test_name'],
                'Total Return (%)': f"{row['total_return']:.2%}",
                'Sharpe Ratio': f"{row['sharpe_ratio']:.2f}",
                'Max Drawdown (%)': f"{row['max_drawdown']:.2%}",
                'Volatility (%)': f"{row['volatility']:.2%}",
                'Win Rate (%)': f"{row['win_rate']:.1%}",
                'Trading Days': row['trading_days']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Save comparison table
        comparison_path = self.results_dir / "performance_comparison.csv"
        comparison_df.to_csv(comparison_path, index=False)
        
        # Create summary statistics
        summary_stats = {
            'Best Return': performance_metrics['total_return'].max(),
            'Worst Return': performance_metrics['total_return'].min(),
            'Average Return': performance_metrics['total_return'].mean(),
            'Best Sharpe': performance_metrics['sharpe_ratio'].max(),
            'Average Sharpe': performance_metrics['sharpe_ratio'].mean(),
            'Average Max Drawdown': performance_metrics['max_drawdown'].mean(),
            'Total Tests': len(performance_metrics)
        }
        
        # Save summary
        summary_path = self.results_dir / "performance_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary_stats, f, indent=2, default=str)
        
        print(f"Comparison report saved to: {self.results_dir}")
        
        return comparison_df, summary_stats
    
    def identify_best_performers(self, performance_metrics, top_n=5):
        """
        Identify the best performing configurations
        """
        if performance_metrics.empty:
            return pd.DataFrame()
        
        # Calculate composite score
        performance_metrics['composite_score'] = (
            performance_metrics['total_return'] * 0.4 +
            performance_metrics['sharpe_ratio'] * 0.3 +
            (1 - abs(performance_metrics['max_drawdown'])) * 0.2 +
            performance_metrics['win_rate'] * 0.1
        )
        
        # Sort by composite score
        best_performers = performance_metrics.nlargest(top_n, 'composite_score')
        
        return best_performers
    
    def generate_insights_report(self, performance_metrics, trades_df=None):
        """
        Generate insights and recommendations
        """
        insights = []
        
        if performance_metrics.empty:
            insights.append("No performance data available for analysis")
            return insights
        
        # Overall performance insights
        avg_return = performance_metrics['total_return'].mean()
        best_return = performance_metrics['total_return'].max()
        worst_return = performance_metrics['total_return'].min()
        
        insights.append(f"Average return across all tests: {avg_return:.2%}")
        insights.append(f"Best performing test: {best_return:.2%}")
        insights.append(f"Worst performing test: {worst_return:.2%}")
        
        # Risk analysis
        avg_drawdown = performance_metrics['max_drawdown'].mean()
        insights.append(f"Average maximum drawdown: {avg_drawdown:.2%}")
        
        # Consistency analysis
        return_std = performance_metrics['total_return'].std()
        insights.append(f"Return consistency (std dev): {return_std:.2%}")
        
        # Sharpe ratio analysis
        avg_sharpe = performance_metrics['sharpe_ratio'].mean()
        insights.append(f"Average Sharpe ratio: {avg_sharpe:.2f}")
        
        # Identify patterns in test names
        test_names = performance_metrics['test_name'].tolist()
        
        # Look for patterns in test configurations
        conservative_tests = [name for name in test_names if 'conservative' in name.lower()]
        aggressive_tests = [name for name in test_names if 'aggressive' in name.lower()]
        morning_tests = [name for name in test_names if 'morning' in name.lower()]
        
        if conservative_tests:
            conservative_performance = performance_metrics[
                performance_metrics['test_name'].isin(conservative_tests)
            ]['total_return'].mean()
            insights.append(f"Conservative strategy average return: {conservative_performance:.2%}")
        
        if aggressive_tests:
            aggressive_performance = performance_metrics[
                performance_metrics['test_name'].isin(aggressive_tests)
            ]['total_return'].mean()
            insights.append(f"Aggressive strategy average return: {aggressive_performance:.2%}")
        
        if morning_tests:
            morning_performance = performance_metrics[
                performance_metrics['test_name'].isin(morning_tests)
            ]['total_return'].mean()
            insights.append(f"Morning session average return: {morning_performance:.2%}")
        
        # Save insights
        insights_path = self.results_dir / "performance_insights.txt"
        with open(insights_path, 'w') as f:
            f.write("ZRCE Strategy Performance Insights\n")
            f.write("=" * 50 + "\n\n")
            for insight in insights:
                f.write(f"• {insight}\n")
        
        return insights
    
    def run_comprehensive_analysis(self):
        """
        Run comprehensive performance analysis
        """
        print("Starting comprehensive performance analysis...")
        
        # Load data
        stats_df = self.load_backtest_results()
        trades_df = self.load_trade_results()
        
        if stats_df.empty:
            print("No backtest data found")
            return
        
        print(f"Loaded {len(stats_df)} backtest records")
        
        # Calculate performance metrics
        performance_metrics = self.calculate_performance_metrics(stats_df)
        
        # Create dashboard
        dashboard = self.create_performance_dashboard(stats_df, trades_df)
        
        # Create comparison report
        comparison_df, summary_stats = self.create_comparison_report(performance_metrics)
        
        # Identify best performers
        best_performers = self.identify_best_performers(performance_metrics)
        
        # Generate insights
        insights = self.generate_insights_report(performance_metrics, trades_df)
        
        print("Analysis complete!")
        print(f"Results saved to: {self.results_dir}")
        
        # Print summary
        print("\nPerformance Summary:")
        print(f"Total tests analyzed: {summary_stats['Total Tests']}")
        print(f"Best return: {summary_stats['Best Return']:.2%}")
        print(f"Average return: {summary_stats['Average Return']:.2%}")
        print(f"Average Sharpe: {summary_stats['Average Sharpe']:.2f}")
        
        return {
            'performance_metrics': performance_metrics,
            'best_performers': best_performers,
            'insights': insights,
            'summary_stats': summary_stats
        }

def main():
    """Main function to run performance analysis"""
    print("ZRCE Strategy Performance Analytics")
    print("=" * 50)
    
    # Initialize analytics
    analytics = PerformanceAnalytics()
    
    # Run comprehensive analysis
    results = analytics.run_comprehensive_analysis()
    
    if results:
        print("\nTop 3 Performers:")
        top_3 = results['best_performers'].head(3)
        for i, (_, row) in enumerate(top_3.iterrows(), 1):
            print(f"{i}. {row['test_name']} - Return: {row['total_return']:.2%}, Sharpe: {row['sharpe_ratio']:.2f}")

if __name__ == "__main__":
    main() 