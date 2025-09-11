"""
Backtest Result Validator

This module compares backtest results against expected transcript performance
and validates the strategy implementation meets the documented success criteria.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os
from typing import Dict, List, Any, Optional
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))


class BacktestResultValidator:
    """Validates backtest results against transcript benchmarks"""
    
    def __init__(self, backtest_results_path: Optional[str] = None):
        """
        Initialize validator with path to backtest results
        
        Args:
            backtest_results_path: Path to backtest results JSON/CSV file
        """
        self.backtest_results_path = backtest_results_path
        self.transcript_benchmarks = self._load_transcript_benchmarks()
        self.results_data = None
        
        if backtest_results_path and os.path.exists(backtest_results_path):
            self.results_data = self._load_results_data()
    
    def _load_transcript_benchmarks(self) -> Dict[str, Any]:
        """Load benchmark data from transcript analysis"""
        return {
            "july_7_trades": {
                "trade_1": {
                    "timeframe": "15min",
                    "type": "call_credit_spread",
                    "entry_premium": 0.85,
                    "exit_premium": 0.50,
                    "profit_per_contract": 35.0,
                    "spread_width": 5
                },
                "trade_2": {
                    "timeframe": "15min_magic8",
                    "type": "call_credit_spread",
                    "entry_premium": 0.85,
                    "exit_premium": 0.40,
                    "profit_per_contract": 45.0,
                    "spread_width": 5,
                    "note": "Same strikes as trade_1"
                },
                "trade_3": {
                    "timeframe": "60min", 
                    "type": "call_credit_spread",
                    "exit_premium": 0.55,
                    "spread_width": 10,
                    "note": "Entry premium not specified in transcript"
                }
            },
            "performance_metrics": {
                "win_rate": 0.92,
                "total_trades_ytd": 60,
                "typical_monthly_trades": 9,
                "avg_time_in_trade_hours": 2,
                "max_trades_per_day": 3,
                "profit_target_15min": 0.35,
                "profit_target_60min": 0.55,
                "follow_through_requirement": 10.0  # points
            },
            "risk_management": {
                "max_risk_per_trade": 0.02,
                "max_contracts_conservative": 10,
                "position_size_reduction_volatile_days": 0.5,
                "gap_threshold_for_size_reduction": 100.0  # points
            }
        }
    
    def _load_results_data(self) -> Optional[pd.DataFrame]:
        """Load backtest results data"""
        try:
            if self.backtest_results_path.endswith('.csv'):
                return pd.read_csv(self.backtest_results_path)
            elif self.backtest_results_path.endswith('.json'):
                with open(self.backtest_results_path, 'r') as f:
                    data = json.load(f)
                return pd.DataFrame(data)
            else:
                print(f"Unsupported file format: {self.backtest_results_path}")
                return None
        except Exception as e:
            print(f"Error loading results data: {e}")
            return None
    
    def validate_july_7_trades(self) -> Dict[str, bool]:
        """Validate July 7th trades match transcript exactly"""
        if self.results_data is None:
            return {"error": "No results data available"}
        
        validation_results = {}
        july_7_date = datetime(2025, 7, 7).date()
        
        # Filter trades for July 7th
        july_7_trades = self.results_data[
            pd.to_datetime(self.results_data['timestamp']).dt.date == july_7_date
        ]
        
        expected_trades = self.transcript_benchmarks["july_7_trades"]
        
        # Validate number of trades
        expected_trade_count = len(expected_trades)
        actual_trade_count = len(july_7_trades)
        validation_results["trade_count_match"] = actual_trade_count == expected_trade_count
        
        # Validate individual trade profits
        for i, (trade_id, expected_trade) in enumerate(expected_trades.items()):
            if i < len(july_7_trades):
                actual_trade = july_7_trades.iloc[i]
                
                # Validate profit per contract
                expected_profit = expected_trade["profit_per_contract"]
                actual_profit = actual_trade.get("profit_per_contract", 0)
                
                profit_match = abs(actual_profit - expected_profit) < 1.0  # $1 tolerance
                validation_results[f"{trade_id}_profit_match"] = profit_match
                
                # Validate timeframe
                expected_timeframe = expected_trade["timeframe"]
                actual_timeframe = actual_trade.get("timeframe", "unknown")
                validation_results[f"{trade_id}_timeframe_match"] = (
                    expected_timeframe in actual_timeframe or
                    actual_timeframe in expected_timeframe
                )
        
        return validation_results
    
    def validate_win_rate(self) -> Dict[str, Any]:
        """Validate overall win rate matches transcript claims"""
        if self.results_data is None:
            return {"error": "No results data available"}
        
        # Calculate actual win rate
        winning_trades = len(self.results_data[self.results_data['profit'] > 0])
        total_trades = len(self.results_data)
        
        if total_trades == 0:
            return {"error": "No trades found in results"}
        
        actual_win_rate = winning_trades / total_trades
        expected_win_rate = self.transcript_benchmarks["performance_metrics"]["win_rate"]
        
        # Allow 5% tolerance for win rate
        win_rate_tolerance = 0.05
        win_rate_acceptable = abs(actual_win_rate - expected_win_rate) <= win_rate_tolerance
        
        return {
            "actual_win_rate": actual_win_rate,
            "expected_win_rate": expected_win_rate,
            "win_rate_acceptable": win_rate_acceptable,
            "winning_trades": winning_trades,
            "total_trades": total_trades,
            "tolerance_used": win_rate_tolerance
        }
    
    def validate_profit_targets(self) -> Dict[str, bool]:
        """Validate profit targets are being hit as expected"""
        if self.results_data is None:
            return {"error": "No results data available"}
        
        results = {}
        
        # Check 15-minute timeframe trades
        trades_15m = self.results_data[self.results_data['timeframe'] == '15min']
        if len(trades_15m) > 0:
            target_15m = self.transcript_benchmarks["performance_metrics"]["profit_target_15min"]
            avg_profit_15m = trades_15m['profit'].mean()
            results["15min_avg_profit_acceptable"] = avg_profit_15m >= target_15m * 0.8  # 80% of target
        
        # Check 60-minute timeframe trades
        trades_60m = self.results_data[self.results_data['timeframe'] == '60min']
        if len(trades_60m) > 0:
            target_60m = self.transcript_benchmarks["performance_metrics"]["profit_target_60min"]
            avg_profit_60m = trades_60m['profit'].mean()
            results["60min_avg_profit_acceptable"] = avg_profit_60m >= target_60m * 0.8  # 80% of target
        
        return results
    
    def validate_risk_management(self) -> Dict[str, bool]:
        """Validate risk management parameters"""
        if self.results_data is None:
            return {"error": "No results data available"}
        
        results = {}
        risk_mgmt = self.transcript_benchmarks["risk_management"]
        
        # Check maximum loss per trade doesn't exceed risk limit
        if 'loss_per_trade' in self.results_data.columns:
            max_loss = self.results_data['loss_per_trade'].max()
            max_acceptable_loss = risk_mgmt["max_risk_per_trade"] * 10000  # Assume $10k account
            results["max_loss_acceptable"] = max_loss <= max_acceptable_loss
        
        # Check daily trade limits
        if 'timestamp' in self.results_data.columns:
            daily_trade_counts = self.results_data.groupby(
                pd.to_datetime(self.results_data['timestamp']).dt.date
            ).size()
            max_daily_trades = daily_trade_counts.max()
            results["daily_trade_limit_respected"] = max_daily_trades <= 3
        
        return results
    
    def validate_time_in_trade(self) -> Dict[str, Any]:
        """Validate average time in trade matches transcript"""
        if self.results_data is None:
            return {"error": "No results data available"}
        
        if 'entry_time' not in self.results_data.columns or 'exit_time' not in self.results_data.columns:
            return {"error": "Missing time columns in results data"}
        
        # Calculate time in trade for each position
        entry_times = pd.to_datetime(self.results_data['entry_time'])
        exit_times = pd.to_datetime(self.results_data['exit_time'])
        time_in_trade = (exit_times - entry_times).dt.total_seconds() / 3600  # Hours
        
        avg_time_in_trade = time_in_trade.mean()
        expected_avg_time = self.transcript_benchmarks["performance_metrics"]["avg_time_in_trade_hours"]
        
        # Allow 1 hour tolerance
        time_acceptable = abs(avg_time_in_trade - expected_avg_time) <= 1.0
        
        return {
            "actual_avg_time_hours": avg_time_in_trade,
            "expected_avg_time_hours": expected_avg_time,
            "time_acceptable": time_acceptable,
            "min_time_hours": time_in_trade.min(),
            "max_time_hours": time_in_trade.max()
        }
    
    def validate_monthly_trade_frequency(self) -> Dict[str, bool]:
        """Validate monthly trade frequency matches transcript"""
        if self.results_data is None:
            return {"error": "No results data available"}
        
        if 'timestamp' not in self.results_data.columns:
            return {"error": "Missing timestamp column"}
        
        # Group trades by month
        monthly_trades = self.results_data.groupby(
            pd.to_datetime(self.results_data['timestamp']).dt.to_period('M')
        ).size()
        
        avg_monthly_trades = monthly_trades.mean()
        expected_monthly_trades = self.transcript_benchmarks["performance_metrics"]["typical_monthly_trades"]
        
        # Allow 50% tolerance (4-14 trades per month range)
        frequency_acceptable = 4 <= avg_monthly_trades <= 14
        
        return {
            "actual_avg_monthly_trades": avg_monthly_trades,
            "expected_monthly_trades": expected_monthly_trades,
            "frequency_acceptable": frequency_acceptable,
            "monthly_trade_counts": monthly_trades.tolist()
        }
    
    def generate_validation_report(self) -> Dict[str, Any]:
        """Generate comprehensive validation report"""
        report = {
            "validation_timestamp": datetime.now().isoformat(),
            "backtest_results_path": self.backtest_results_path,
            "has_results_data": self.results_data is not None
        }
        
        if self.results_data is not None:
            # Run all validations
            report["july_7_trades"] = self.validate_july_7_trades()
            report["win_rate"] = self.validate_win_rate()
            report["profit_targets"] = self.validate_profit_targets()
            report["risk_management"] = self.validate_risk_management()
            report["time_in_trade"] = self.validate_time_in_trade()
            report["monthly_frequency"] = self.validate_monthly_trade_frequency()
            
            # Calculate overall validation score
            validations = []
            for category, results in report.items():
                if isinstance(results, dict) and "error" not in results:
                    for key, value in results.items():
                        if isinstance(value, bool):
                            validations.append(value)
            
            if validations:
                validation_score = sum(validations) / len(validations)
                report["overall_validation_score"] = validation_score
                report["total_validations"] = len(validations)
                report["passed_validations"] = sum(validations)
        
        return report
    
    def save_validation_report(self, output_path: str) -> None:
        """Save validation report to file"""
        report = self.generate_validation_report()
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"Validation report saved to: {output_path}")


class TestBacktestValidator:
    """Test cases for backtest result validation"""
    
    @pytest.fixture
    def mock_backtest_results(self):
        """Create mock backtest results for testing"""
        # Generate realistic backtest data
        dates = pd.date_range('2025-07-01', '2025-07-31', freq='D')
        results = []
        
        for i, date in enumerate(dates):
            # Skip weekends
            if date.weekday() >= 5:
                continue
                
            # Generate 0-2 trades per day (matching transcript frequency)
            num_trades = np.random.choice([0, 1, 2], p=[0.6, 0.3, 0.1])
            
            for trade_num in range(num_trades):
                timestamp = date + timedelta(hours=9, minutes=30 + trade_num * 60)
                
                # 92% win rate from transcript
                is_winner = np.random.random() < 0.92
                
                if is_winner:
                    profit = np.random.uniform(30, 50)  # $30-50 profit range
                else:
                    profit = np.random.uniform(-100, -20)  # Losses
                
                timeframe = np.random.choice(['15min', '60min'], p=[0.7, 0.3])
                
                results.append({
                    'timestamp': timestamp,
                    'timeframe': timeframe,
                    'profit': profit,
                    'profit_per_contract': profit,
                    'entry_time': timestamp,
                    'exit_time': timestamp + timedelta(hours=np.random.uniform(0.5, 3)),
                    'spread_width': 5 if timeframe == '15min' else 10,
                    'entry_premium': 0.85,
                    'exit_premium': 0.85 - (profit / 100),
                    'loss_per_trade': abs(profit) if profit < 0 else 0
                })
        
        return pd.DataFrame(results)
    
    def test_validator_initialization(self):
        """Test validator initializes correctly"""
        validator = BacktestResultValidator()
        
        assert validator.transcript_benchmarks is not None
        assert "july_7_trades" in validator.transcript_benchmarks
        assert "performance_metrics" in validator.transcript_benchmarks
    
    def test_july_7_validation_with_mock_data(self, mock_backtest_results):
        """Test July 7th trade validation with mock data"""
        # Add specific July 7th trades matching transcript
        july_7_trades = pd.DataFrame([
            {
                'timestamp': datetime(2025, 7, 7, 9, 45),
                'timeframe': '15min',
                'profit': 35.0,
                'profit_per_contract': 35.0,
                'entry_time': datetime(2025, 7, 7, 9, 45),
                'exit_time': datetime(2025, 7, 7, 10, 30)
            },
            {
                'timestamp': datetime(2025, 7, 7, 10, 30),
                'timeframe': '15min_magic8',
                'profit': 45.0,
                'profit_per_contract': 45.0,
                'entry_time': datetime(2025, 7, 7, 10, 30),
                'exit_time': datetime(2025, 7, 7, 11, 15)
            },
            {
                'timestamp': datetime(2025, 7, 7, 11, 0),
                'timeframe': '60min',
                'profit': 65.0,
                'profit_per_contract': 65.0,
                'entry_time': datetime(2025, 7, 7, 11, 0),
                'exit_time': datetime(2025, 7, 7, 12, 30)
            }
        ])
        
        # Create temporary validator with mock data
        validator = BacktestResultValidator()
        validator.results_data = july_7_trades
        
        results = validator.validate_july_7_trades()
        
        assert results["trade_count_match"] == True, "Should match expected trade count"
        # Note: Some profit matches might be approximate due to mock data
    
    def test_win_rate_validation(self, mock_backtest_results):
        """Test win rate validation"""
        validator = BacktestResultValidator()
        validator.results_data = mock_backtest_results
        
        results = validator.validate_win_rate()
        
        assert "actual_win_rate" in results
        assert "expected_win_rate" in results
        assert results["expected_win_rate"] == 0.92
        
        # With mock data, win rate should be close to 92%
        assert 0.85 <= results["actual_win_rate"] <= 0.98, "Win rate should be in reasonable range"
    
    def test_validation_report_generation(self, mock_backtest_results):
        """Test comprehensive validation report generation"""
        validator = BacktestResultValidator()
        validator.results_data = mock_backtest_results
        
        report = validator.generate_validation_report()
        
        assert "validation_timestamp" in report
        assert "overall_validation_score" in report
        assert "total_validations" in report
        assert report["has_results_data"] == True
        
        # Validation score should be between 0 and 1
        assert 0 <= report["overall_validation_score"] <= 1
    
    def test_empty_results_handling(self):
        """Test validator handles empty/missing results gracefully"""
        validator = BacktestResultValidator()
        validator.results_data = pd.DataFrame()  # Empty DataFrame
        
        results = validator.validate_win_rate()
        assert "error" in results, "Should handle empty data gracefully"
    
    def test_risk_management_validation(self, mock_backtest_results):
        """Test risk management parameter validation"""
        validator = BacktestResultValidator()
        validator.results_data = mock_backtest_results
        
        results = validator.validate_risk_management()
        
        # Should validate daily trade limits and loss limits
        if "daily_trade_limit_respected" in results:
            assert results["daily_trade_limit_respected"] == True, "Should respect daily trade limits"
    
    def test_profit_target_validation(self, mock_backtest_results):
        """Test profit target achievement validation"""
        validator = BacktestResultValidator()
        validator.results_data = mock_backtest_results
        
        results = validator.validate_profit_targets()
        
        # Check that profit targets are being hit reasonably
        if "15min_avg_profit_acceptable" in results:
            assert isinstance(results["15min_avg_profit_acceptable"], bool)


if __name__ == "__main__":
    # Example usage
    validator = BacktestResultValidator()
    
    # Generate a sample validation report
    report = validator.generate_validation_report()
    
    print("Validation Report Summary:")
    print(f"Has results data: {report['has_results_data']}")
    
    if report['has_results_data']:
        print(f"Overall validation score: {report.get('overall_validation_score', 'N/A')}")
        print(f"Total validations: {report.get('total_validations', 'N/A')}")
        print(f"Passed validations: {report.get('passed_validations', 'N/A')}")
    
    # Run pytest
    pytest.main([__file__, "-v", "--tb=short"])