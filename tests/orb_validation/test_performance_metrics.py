"""
Performance Metrics Validation Tests

This module validates that the strategy's performance metrics align with
the claims made in the video transcript (92% win rate, profit targets, etc.).
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import statistics


class PerformanceMetricsValidator:
    """Validates trading performance metrics against transcript benchmarks"""
    
    def __init__(self):
        """Initialize performance validator with transcript benchmarks"""
        self.transcript_benchmarks = {
            'win_rate': 0.92,  # "almost 92% win rate"
            'trades_ytd': 60,   # "60+ trades" 
            'typical_monthly_trades': 9,  # "9 or 10 trades the whole month"
            'trading_days_per_month': 22,
            'avg_time_in_trade_hours': 2.0,  # Estimated from transcript
            'profit_target_15min': 35.0,    # $35 per contract
            'profit_target_60min': 55.0,    # Based on 55¢ exit
            'follow_through_requirement': 10.0,  # "10 points of follow through"
            'max_trades_per_day': 3,
            'risk_per_trade': 0.02,  # 2% risk per trade
            'expected_roi_annual': 0.50,  # 50% annual return estimate
        }
    
    def calculate_win_rate(self, trades_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate win rate from trade results"""
        if trades_df.empty:
            return {'error': 'No trade data provided'}
        
        total_trades = len(trades_df)
        winning_trades = len(trades_df[trades_df['pnl'] > 0])
        losing_trades = total_trades - winning_trades
        
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        return {
            'win_rate': win_rate,
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'meets_benchmark': abs(win_rate - self.transcript_benchmarks['win_rate']) <= 0.05
        }
    
    def calculate_profit_statistics(self, trades_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate profit-related statistics"""
        if trades_df.empty:
            return {'error': 'No trade data provided'}
        
        profits = trades_df['pnl'].values
        winning_trades = profits[profits > 0]
        losing_trades = profits[profits < 0]
        
        stats = {
            'total_pnl': profits.sum(),
            'avg_profit_per_trade': profits.mean(),
            'median_profit_per_trade': np.median(profits),
            'max_profit': profits.max() if len(profits) > 0 else 0,
            'max_loss': profits.min() if len(profits) > 0 else 0,
            'profit_factor': abs(winning_trades.sum() / losing_trades.sum()) if len(losing_trades) > 0 else float('inf'),
            'avg_winner': winning_trades.mean() if len(winning_trades) > 0 else 0,
            'avg_loser': losing_trades.mean() if len(losing_trades) > 0 else 0,
            'largest_winner': winning_trades.max() if len(winning_trades) > 0 else 0,
            'largest_loser': losing_trades.min() if len(losing_trades) > 0 else 0,
        }
        
        # Validate against transcript profit targets
        stats['meets_15min_target'] = stats['avg_winner'] >= self.transcript_benchmarks['profit_target_15min'] * 0.8
        stats['meets_profit_expectations'] = stats['profit_factor'] >= 2.0
        
        return stats
    
    def calculate_time_metrics(self, trades_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate time-in-trade metrics"""
        if trades_df.empty or 'entry_time' not in trades_df.columns or 'exit_time' not in trades_df.columns:
            return {'error': 'Missing time data'}
        
        # Calculate time in trade for each position
        entry_times = pd.to_datetime(trades_df['entry_time'])
        exit_times = pd.to_datetime(trades_df['exit_time'])
        time_in_trade_hours = (exit_times - entry_times).dt.total_seconds() / 3600
        
        return {
            'avg_time_in_trade_hours': time_in_trade_hours.mean(),
            'median_time_in_trade_hours': time_in_trade_hours.median(),
            'min_time_hours': time_in_trade_hours.min(),
            'max_time_hours': time_in_trade_hours.max(),
            'meets_time_benchmark': abs(time_in_trade_hours.mean() - self.transcript_benchmarks['avg_time_in_trade_hours']) <= 1.0
        }
    
    def calculate_frequency_metrics(self, trades_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate trading frequency metrics"""
        if trades_df.empty or 'timestamp' not in trades_df.columns:
            return {'error': 'Missing timestamp data'}
        
        # Convert timestamps and group by date
        timestamps = pd.to_datetime(trades_df['timestamp'])
        trades_df_copy = trades_df.copy()
        trades_df_copy['date'] = timestamps.dt.date
        
        # Daily trade counts
        daily_counts = trades_df_copy.groupby('date').size()
        
        # Monthly trade counts
        trades_df_copy['year_month'] = timestamps.dt.to_period('M')
        monthly_counts = trades_df_copy.groupby('year_month').size()
        
        return {
            'avg_trades_per_day': daily_counts.mean(),
            'max_trades_per_day': daily_counts.max(),
            'avg_trades_per_month': monthly_counts.mean(),
            'total_trading_days': len(daily_counts),
            'days_with_trades': len(daily_counts[daily_counts > 0]),
            'trade_frequency_pct': len(daily_counts[daily_counts > 0]) / len(daily_counts) if len(daily_counts) > 0 else 0,
            'meets_daily_limit': daily_counts.max() <= self.transcript_benchmarks['max_trades_per_day'],
            'meets_monthly_target': abs(monthly_counts.mean() - self.transcript_benchmarks['typical_monthly_trades']) <= 3
        }
    
    def calculate_risk_metrics(self, trades_df: pd.DataFrame, account_size: float = 10000) -> Dict[str, Any]:
        """Calculate risk management metrics"""
        if trades_df.empty:
            return {'error': 'No trade data provided'}
        
        profits = trades_df['pnl'].values
        
        # Drawdown calculation
        cumulative_pnl = np.cumsum(profits)
        running_max = np.maximum.accumulate(cumulative_pnl)
        drawdown = cumulative_pnl - running_max
        max_drawdown = drawdown.min()
        max_drawdown_pct = max_drawdown / account_size if account_size > 0 else 0
        
        # Risk per trade
        losses = profits[profits < 0]
        max_loss = abs(losses.min()) if len(losses) > 0 else 0
        risk_per_trade_actual = max_loss / account_size if account_size > 0 else 0
        
        # Sharpe ratio estimate (assuming daily trading)
        if len(profits) > 1:
            daily_returns = profits / account_size
            sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() > 0 else 0
        else:
            sharpe_ratio = 0
        
        return {
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown_pct,
            'max_loss': max_loss,
            'risk_per_trade_actual': risk_per_trade_actual,
            'sharpe_ratio': sharpe_ratio,
            'total_return_pct': profits.sum() / account_size,
            'meets_risk_target': risk_per_trade_actual <= self.transcript_benchmarks['risk_per_trade'],
            'acceptable_drawdown': max_drawdown_pct >= -0.20  # Max 20% drawdown
        }
    
    def validate_transcript_consistency(self, trades_df: pd.DataFrame) -> Dict[str, Any]:
        """Validate overall consistency with transcript claims"""
        
        # Run all metric calculations
        win_rate_metrics = self.calculate_win_rate(trades_df)
        profit_metrics = self.calculate_profit_statistics(trades_df)
        time_metrics = self.calculate_time_metrics(trades_df)
        frequency_metrics = self.calculate_frequency_metrics(trades_df)
        risk_metrics = self.calculate_risk_metrics(trades_df)
        
        # Overall validation scores
        validations = []
        
        if 'meets_benchmark' in win_rate_metrics:
            validations.append(win_rate_metrics['meets_benchmark'])
        
        if 'meets_15min_target' in profit_metrics:
            validations.append(profit_metrics['meets_15min_target'])
            validations.append(profit_metrics['meets_profit_expectations'])
        
        if 'meets_time_benchmark' in time_metrics:
            validations.append(time_metrics['meets_time_benchmark'])
        
        if 'meets_daily_limit' in frequency_metrics:
            validations.append(frequency_metrics['meets_daily_limit'])
            validations.append(frequency_metrics['meets_monthly_target'])
        
        if 'meets_risk_target' in risk_metrics:
            validations.append(risk_metrics['meets_risk_target'])
            validations.append(risk_metrics['acceptable_drawdown'])
        
        # Calculate overall score
        validation_score = sum(validations) / len(validations) if validations else 0
        
        return {
            'validation_score': validation_score,
            'total_validations': len(validations),
            'passed_validations': sum(validations),
            'win_rate_metrics': win_rate_metrics,
            'profit_metrics': profit_metrics,
            'time_metrics': time_metrics,
            'frequency_metrics': frequency_metrics,
            'risk_metrics': risk_metrics,
            'meets_transcript_standards': validation_score >= 0.80  # 80% of validations pass
        }
    
    def generate_performance_report(self, trades_df: pd.DataFrame) -> str:
        """Generate human-readable performance report"""
        validation_results = self.validate_transcript_consistency(trades_df)
        
        report = []
        report.append("=" * 60)
        report.append("STRATEGY PERFORMANCE VALIDATION REPORT")
        report.append("=" * 60)
        report.append(f"Overall Validation Score: {validation_results['validation_score']:.1%}")
        report.append(f"Passed Validations: {validation_results['passed_validations']}/{validation_results['total_validations']}")
        report.append(f"Meets Transcript Standards: {'✓' if validation_results['meets_transcript_standards'] else '✗'}")
        
        # Win Rate Section
        if 'win_rate_metrics' in validation_results:
            wr = validation_results['win_rate_metrics']
            if 'win_rate' in wr:
                report.append("\nWIN RATE ANALYSIS:")
                report.append(f"  Actual Win Rate: {wr['win_rate']:.1%}")
                report.append(f"  Transcript Benchmark: {self.transcript_benchmarks['win_rate']:.1%}")
                report.append(f"  Total Trades: {wr['total_trades']}")
                report.append(f"  Winning Trades: {wr['winning_trades']}")
                report.append(f"  Meets Benchmark: {'✓' if wr.get('meets_benchmark', False) else '✗'}")
        
        # Profit Analysis
        if 'profit_metrics' in validation_results:
            pm = validation_results['profit_metrics']
            if 'total_pnl' in pm:
                report.append("\nPROFIT ANALYSIS:")
                report.append(f"  Total P&L: ${pm['total_pnl']:.2f}")
                report.append(f"  Avg Profit/Trade: ${pm['avg_profit_per_trade']:.2f}")
                report.append(f"  Avg Winner: ${pm['avg_winner']:.2f}")
                report.append(f"  Avg Loser: ${pm['avg_loser']:.2f}")
                report.append(f"  Profit Factor: {pm['profit_factor']:.2f}")
                report.append(f"  Meets 15min Target: {'✓' if pm.get('meets_15min_target', False) else '✗'}")
        
        # Time Analysis
        if 'time_metrics' in validation_results:
            tm = validation_results['time_metrics']
            if 'avg_time_in_trade_hours' in tm:
                report.append("\nTIME ANALYSIS:")
                report.append(f"  Avg Time in Trade: {tm['avg_time_in_trade_hours']:.1f} hours")
                report.append(f"  Transcript Benchmark: {self.transcript_benchmarks['avg_time_in_trade_hours']:.1f} hours")
                report.append(f"  Range: {tm['min_time_hours']:.1f} - {tm['max_time_hours']:.1f} hours")
                report.append(f"  Meets Time Benchmark: {'✓' if tm.get('meets_time_benchmark', False) else '✗'}")
        
        # Frequency Analysis
        if 'frequency_metrics' in validation_results:
            fm = validation_results['frequency_metrics']
            if 'avg_trades_per_month' in fm:
                report.append("\nFREQUENCY ANALYSIS:")
                report.append(f"  Avg Trades/Month: {fm['avg_trades_per_month']:.1f}")
                report.append(f"  Transcript Benchmark: {self.transcript_benchmarks['typical_monthly_trades']}")
                report.append(f"  Max Trades/Day: {fm['max_trades_per_day']}")
                report.append(f"  Trade Frequency: {fm['trade_frequency_pct']:.1%}")
                report.append(f"  Meets Daily Limit: {'✓' if fm.get('meets_daily_limit', False) else '✗'}")
        
        # Risk Analysis
        if 'risk_metrics' in validation_results:
            rm = validation_results['risk_metrics']
            if 'max_drawdown_pct' in rm:
                report.append("\nRISK ANALYSIS:")
                report.append(f"  Max Drawdown: {rm['max_drawdown_pct']:.1%}")
                report.append(f"  Total Return: {rm['total_return_pct']:.1%}")
                report.append(f"  Sharpe Ratio: {rm['sharpe_ratio']:.2f}")
                report.append(f"  Risk/Trade: {rm['risk_per_trade_actual']:.1%}")
                report.append(f"  Meets Risk Target: {'✓' if rm.get('meets_risk_target', False) else '✗'}")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)


class TestPerformanceMetrics:
    """Test suite for performance metrics validation"""
    
    @pytest.fixture
    def validator(self):
        """Create performance validator"""
        return PerformanceMetricsValidator()
    
    @pytest.fixture
    def sample_trades_high_winrate(self):
        """Create sample trades with high win rate matching transcript"""
        np.random.seed(42)  # Reproducible results
        
        trades = []
        start_date = datetime(2025, 7, 1)
        
        for i in range(60):  # 60 trades as mentioned in transcript
            trade_date = start_date + timedelta(days=i)
            
            # Skip weekends
            if trade_date.weekday() >= 5:
                continue
            
            # 92% win rate
            is_winner = np.random.random() < 0.92
            
            if is_winner:
                # Winning trade: $30-50 profit
                pnl = np.random.uniform(30, 50)
                exit_time_offset = np.random.uniform(1, 3)  # 1-3 hours
            else:
                # Losing trade: larger losses
                pnl = np.random.uniform(-200, -50)
                exit_time_offset = np.random.uniform(0.5, 4)  # Quick or held too long
            
            entry_time = trade_date + timedelta(hours=9.5 + np.random.uniform(0, 2))
            exit_time = entry_time + timedelta(hours=exit_time_offset)
            
            trades.append({
                'timestamp': entry_time,
                'entry_time': entry_time,
                'exit_time': exit_time,
                'pnl': pnl,
                'timeframe': np.random.choice(['15min', '60min'], p=[0.7, 0.3]),
                'spread_type': 'call_credit_spread'
            })
        
        return pd.DataFrame(trades)
    
    @pytest.fixture 
    def sample_trades_poor_performance(self):
        """Create sample trades with poor performance for testing"""
        trades = []
        start_date = datetime(2025, 7, 1)
        
        for i in range(20):
            trade_date = start_date + timedelta(days=i)
            if trade_date.weekday() >= 5:
                continue
                
            # Poor win rate (50%)
            is_winner = np.random.random() < 0.50
            pnl = np.random.uniform(10, 25) if is_winner else np.random.uniform(-100, -200)
            
            entry_time = trade_date + timedelta(hours=9.5)
            exit_time = entry_time + timedelta(hours=np.random.uniform(0.5, 6))
            
            trades.append({
                'timestamp': entry_time,
                'entry_time': entry_time,
                'exit_time': exit_time,
                'pnl': pnl,
                'timeframe': '15min',
                'spread_type': 'call_credit_spread'
            })
        
        return pd.DataFrame(trades)
    
    def test_win_rate_calculation(self, validator, sample_trades_high_winrate):
        """Test win rate calculation accuracy"""
        results = validator.calculate_win_rate(sample_trades_high_winrate)
        
        assert 'win_rate' in results
        assert 0.85 <= results['win_rate'] <= 0.95, f"Win rate should be around 92%, got {results['win_rate']:.1%}"
        assert results['total_trades'] > 0, "Should have trades to analyze"
        assert results['winning_trades'] + results['losing_trades'] == results['total_trades']
    
    def test_profit_statistics(self, validator, sample_trades_high_winrate):
        """Test profit statistics calculation"""
        results = validator.calculate_profit_statistics(sample_trades_high_winrate)
        
        assert 'total_pnl' in results
        assert 'avg_profit_per_trade' in results
        assert 'profit_factor' in results
        
        # High win rate should result in positive total P&L
        assert results['total_pnl'] > 0, "High win rate should result in positive total P&L"
        assert results['avg_profit_per_trade'] > 0, "Average profit per trade should be positive"
        assert results['profit_factor'] > 2.0, "Profit factor should be good with high win rate"
    
    def test_time_metrics_calculation(self, validator, sample_trades_high_winrate):
        """Test time in trade calculations"""
        results = validator.calculate_time_metrics(sample_trades_high_winrate)
        
        assert 'avg_time_in_trade_hours' in results
        assert 'meets_time_benchmark' in results
        
        # Average time should be reasonable (1-4 hours typical for day trading)
        avg_time = results['avg_time_in_trade_hours']
        assert 0.5 <= avg_time <= 6.0, f"Average time in trade should be reasonable: {avg_time:.1f} hours"
    
    def test_frequency_metrics(self, validator, sample_trades_high_winrate):
        """Test trading frequency calculations"""
        results = validator.calculate_frequency_metrics(sample_trades_high_winrate)
        
        assert 'avg_trades_per_month' in results
        assert 'max_trades_per_day' in results
        assert 'meets_daily_limit' in results
        
        # Should respect daily trade limits
        assert results['max_trades_per_day'] <= 3, "Should respect max 3 trades per day limit"
        
        # Monthly average should be reasonable
        monthly_avg = results['avg_trades_per_month']
        assert 5 <= monthly_avg <= 15, f"Monthly trade average should be reasonable: {monthly_avg:.1f}"
    
    def test_risk_metrics_calculation(self, validator, sample_trades_high_winrate):
        """Test risk management metrics"""
        account_size = 10000
        results = validator.calculate_risk_metrics(sample_trades_high_winrate, account_size)
        
        assert 'max_drawdown_pct' in results
        assert 'risk_per_trade_actual' in results
        assert 'sharpe_ratio' in results
        
        # Risk per trade should be reasonable
        assert results['risk_per_trade_actual'] <= 0.05, "Risk per trade should be <= 5%"
        
        # Sharpe ratio should be positive with good performance
        assert results['sharpe_ratio'] > 0, "Sharpe ratio should be positive with good performance"
    
    def test_transcript_consistency_validation(self, validator, sample_trades_high_winrate):
        """Test overall transcript consistency validation"""
        results = validator.validate_transcript_consistency(sample_trades_high_winrate)
        
        assert 'validation_score' in results
        assert 'meets_transcript_standards' in results
        
        # With high win rate sample, should meet most standards
        assert results['validation_score'] >= 0.70, "Should meet most transcript standards"
        assert results['total_validations'] > 0, "Should have validations to check"
    
    def test_poor_performance_detection(self, validator, sample_trades_poor_performance):
        """Test that validator detects poor performance"""
        results = validator.validate_transcript_consistency(sample_trades_poor_performance)
        
        # Poor performance should result in low validation score
        assert results['validation_score'] < 0.80, "Poor performance should fail validation"
        assert not results['meets_transcript_standards'], "Should not meet transcript standards"
    
    def test_empty_data_handling(self, validator):
        """Test handling of empty data"""
        empty_df = pd.DataFrame()
        
        win_rate_results = validator.calculate_win_rate(empty_df)
        profit_results = validator.calculate_profit_statistics(empty_df)
        
        assert 'error' in win_rate_results, "Should handle empty win rate data"
        assert 'error' in profit_results, "Should handle empty profit data"
    
    def test_performance_report_generation(self, validator, sample_trades_high_winrate):
        """Test performance report generation"""
        report = validator.generate_performance_report(sample_trades_high_winrate)
        
        assert isinstance(report, str), "Should return string report"
        assert "PERFORMANCE VALIDATION REPORT" in report, "Should include report header"
        assert "WIN RATE ANALYSIS" in report, "Should include win rate section"
        assert "PROFIT ANALYSIS" in report, "Should include profit section"
        assert len(report) > 500, "Report should be comprehensive"
    
    def test_specific_transcript_metrics(self, validator):
        """Test specific metrics mentioned in transcript"""
        # Create data matching transcript exactly
        trades_data = []
        
        # July 7th trades from transcript
        july_7 = datetime(2025, 7, 7)
        
        # Trade 1: 15-min ORB - $35 profit
        trades_data.append({
            'timestamp': july_7 + timedelta(hours=9, minutes=45),
            'entry_time': july_7 + timedelta(hours=9, minutes=45),
            'exit_time': july_7 + timedelta(hours=10, minutes=30),
            'pnl': 35.0,
            'timeframe': '15min',
            'spread_type': 'call_credit_spread'
        })
        
        # Trade 2: Magic 8-ball - $45 profit
        trades_data.append({
            'timestamp': july_7 + timedelta(hours=10, minutes=30),
            'entry_time': july_7 + timedelta(hours=10, minutes=30),
            'exit_time': july_7 + timedelta(hours=11, minutes=15),
            'pnl': 45.0,
            'timeframe': '15min',
            'spread_type': 'call_credit_spread'
        })
        
        # Trade 3: 60-min ORB - $65 profit (estimated)
        trades_data.append({
            'timestamp': july_7 + timedelta(hours=11, minutes=0),
            'entry_time': july_7 + timedelta(hours=11, minutes=0),
            'exit_time': july_7 + timedelta(hours=12, minutes=30),
            'pnl': 65.0,
            'timeframe': '60min',
            'spread_type': 'call_credit_spread'
        })
        
        df = pd.DataFrame(trades_data)
        profit_results = validator.calculate_profit_statistics(df)
        
        # Validate specific profit targets
        assert profit_results['avg_winner'] >= 35.0, "Should meet minimum profit target from transcript"
        assert profit_results['total_pnl'] == 145.0, "Should match July 7th total profits"
    
    def test_benchmark_thresholds(self, validator):
        """Test that benchmark thresholds are reasonable"""
        benchmarks = validator.transcript_benchmarks
        
        # Validate benchmark reasonableness
        assert 0.85 <= benchmarks['win_rate'] <= 0.98, "Win rate benchmark should be reasonable"
        assert 5 <= benchmarks['typical_monthly_trades'] <= 20, "Monthly trade frequency should be reasonable"
        assert 0.5 <= benchmarks['avg_time_in_trade_hours'] <= 8.0, "Time in trade should be reasonable"
        assert benchmarks['profit_target_15min'] >= 20.0, "Profit target should be meaningful"
        assert benchmarks['max_trades_per_day'] <= 5, "Daily trade limit should be conservative"


if __name__ == "__main__":
    # Example usage
    validator = PerformanceMetricsValidator()
    
    # Create sample data for demonstration
    sample_data = []
    for i in range(30):
        is_winner = np.random.random() < 0.92  # 92% win rate
        pnl = np.random.uniform(30, 50) if is_winner else np.random.uniform(-150, -50)
        
        entry_time = datetime(2025, 7, 1) + timedelta(days=i, hours=9.5)
        exit_time = entry_time + timedelta(hours=np.random.uniform(1, 3))
        
        sample_data.append({
            'timestamp': entry_time,
            'entry_time': entry_time,
            'exit_time': exit_time,
            'pnl': pnl,
            'timeframe': '15min'
        })
    
    df = pd.DataFrame(sample_data)
    
    # Generate report
    report = validator.generate_performance_report(df)
    print(report)
    
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])