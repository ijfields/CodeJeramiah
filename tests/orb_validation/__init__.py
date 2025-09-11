"""
ORB Validation Test Suite

This package contains comprehensive tests for validating the Opening Range Breakout (ORB) 
credit spread strategy against the performance claims and trade examples from the 
YouTube video transcript.

Test Modules:
- test_transcript_validation: Validates specific trades from July 7th, 2025 transcript
- test_backtest_validator: Compares backtest results against transcript benchmarks  
- test_orb_detector: Tests ORB breakout detection algorithm accuracy
- test_credit_spread_pnl: Validates P&L calculations for credit spreads
- test_performance_metrics: Validates win rate, profit targets, and risk metrics
- test_multi_timeframe: Tests 15-minute and 60-minute ORB functionality
- test_runner: Comprehensive test runner and reporting framework

Usage:
    # Run all validation tests
    python -m tests.orb_validation.test_runner
    
    # Run specific test module
    pytest tests/orb_validation/test_transcript_validation.py -v
    
    # Generate validation report
    from tests.orb_validation.test_runner import ORBTestRunner
    runner = ORBTestRunner()
    results = runner.run_all_tests()
"""

__version__ = "1.0.0"
__author__ = "ORB Strategy Validation Team"

# Import main classes for easy access
try:
    from .test_runner import ORBTestRunner
    from .test_backtest_validator import BacktestResultValidator
    from .test_orb_detector import ORBDetector
    from .test_credit_spread_pnl import CreditSpreadCalculator
    from .test_performance_metrics import PerformanceMetricsValidator
    from .test_multi_timeframe import MultiTimeframeORBValidator
    
    __all__ = [
        'ORBTestRunner',
        'BacktestResultValidator', 
        'ORBDetector',
        'CreditSpreadCalculator',
        'PerformanceMetricsValidator',
        'MultiTimeframeORBValidator'
    ]
    
except ImportError:
    # Handle missing dependencies gracefully
    __all__ = []