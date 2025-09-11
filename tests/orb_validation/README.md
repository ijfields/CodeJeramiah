# ORB Strategy Validation Test Framework

This comprehensive test framework validates the Opening Range Breakout (ORB) credit spread strategy against the actual performance and trades documented in the YouTube video transcript.

## 🎯 Purpose

Validate that the implemented strategy matches the documented performance from the video transcript, specifically:

- **July 7th, 2025 Trades**: Verify the three specific trades with exact P&L figures
- **92% Win Rate**: Validate the claimed win rate is achievable
- **Profit Targets**: Confirm 35¢ (15-min) and 55¢ (60-min) profit targets
- **Risk Management**: Validate position sizing and risk controls
- **Multi-timeframe**: Test both 15-minute and 60-minute ORB functionality

## 📊 Test Modules

### 1. `test_transcript_validation.py`
**Validates July 7th, 2025 trades from transcript**

Key validations:
- 15-min ORB: 85¢ entry → 50¢ exit = $35 profit per contract
- Magic 8-ball: Same strikes → 40¢ exit = $45 profit per contract  
- 60-min ORB: 10-wide spread → 55¢ exit
- Doji candle filter application
- Opening range breakout detection

### 2. `test_backtest_validator.py`
**Compares backtest results against transcript benchmarks**

Features:
- Automated backtest result comparison
- Win rate validation (92% target)
- Monthly trade frequency analysis (9-10 trades/month)
- Time-in-trade validation
- Risk management metrics

### 3. `test_orb_detector.py`
**Tests ORB breakout detection algorithm**

Validations:
- Opening range calculation accuracy
- Breakout magnitude thresholds
- Doji filter implementation
- Edge case handling
- Multi-timeframe range relationships

### 4. `test_credit_spread_pnl.py`
**Validates credit spread P&L calculations**

Tests:
- Black-Scholes option pricing
- Credit spread profit/loss calculation
- Time decay impact
- Volatility impact
- Maximum profit/loss scenarios
- Risk/reward ratios

### 5. `test_performance_metrics.py`
**Validates performance metrics against transcript claims**

Metrics validated:
- Win rate (92% target)
- Average profit per trade
- Profit factor
- Maximum drawdown
- Sharpe ratio
- Risk per trade

### 6. `test_multi_timeframe.py`
**Tests 15-minute and 60-minute ORB functionality**

Validations:
- Multiple timeframe range calculation
- Range size relationships (60min ≥ 15min)
- Simultaneous breakout detection
- Profit target differences
- Timeframe-specific parameters

### 7. `test_runner.py`
**Comprehensive test runner and reporting framework**

Features:
- Automated test execution
- HTML and JSON report generation
- Overall validation scoring
- Critical failure identification
- Performance benchmarking

## 🚀 Usage

### Run All Tests
```bash
# From project root
python -m tests.orb_validation.test_runner

# With backtest results
python -m tests.orb_validation.test_runner --backtest-results path/to/results.csv

# Generate reports
python -m tests.orb_validation.test_runner \
    --output-json validation_report.json \
    --output-html validation_report.html \
    --verbose
```

### Run Specific Test Modules
```bash
# Transcript validation
pytest tests/orb_validation/test_transcript_validation.py -v

# ORB detection tests
pytest tests/orb_validation/test_orb_detector.py -v

# P&L calculation tests
pytest tests/orb_validation/test_credit_spread_pnl.py -v

# Performance metrics
pytest tests/orb_validation/test_performance_metrics.py -v

# Multi-timeframe tests
pytest tests/orb_validation/test_multi_timeframe.py -v
```

### Programmatic Usage
```python
from tests.orb_validation import ORBTestRunner, BacktestResultValidator

# Run comprehensive validation
runner = ORBTestRunner(backtest_results_path="results.csv")
results = runner.run_all_tests(verbose=True)

# Check if strategy meets transcript standards
meets_standards = results['validation_report']['meets_standards']
overall_score = results['validation_report']['overall_score']

print(f"Validation Score: {overall_score:.1%}")
print(f"Meets Standards: {'✅' if meets_standards else '❌'}")

# Generate detailed reports
runner.save_report("detailed_report.json")
runner.save_html_report("validation_report.html")
```

## 📈 Validation Criteria

### Transcript Benchmarks
The tests validate against these specific transcript claims:

| Metric | Transcript Claim | Test Tolerance |
|--------|------------------|----------------|
| Win Rate | 92% | ±5% |
| Monthly Trades | 9-10 trades | ±3 trades |
| 15-min Profit Target | 35¢ ($35) | ±$2 |
| 60-min Profit Target | 55¢ ($55) | ±$5 |
| Follow-through Required | 10 points | Validated |
| Max Trades/Day | 3 | Strict |
| Risk per Trade | ≤2% | Validated |

### July 7th Trade Validation
Specific trade validations:
- **Trade 1**: Call credit spread, 85¢ → 50¢, $35 profit
- **Trade 2**: Same strikes (magic 8-ball), 85¢ → 40¢, $45 profit
- **Trade 3**: 10-wide spread, exit at 55¢

### Scoring System
- **Overall Score**: Percentage of validations passed
- **Meets Standards**: ≥80% of validations pass
- **Critical Failures**: Any validation that fails core transcript claims

## 🔧 Requirements

### Dependencies
```bash
pip install pytest pandas numpy scipy matplotlib
```

### Optional Dependencies
```bash
# For enhanced reporting
pip install pytest-json-report pytest-html

# For options pricing
pip install scipy
```

### Data Requirements
- Historical market data (1-minute bars recommended)
- Backtest results file (CSV/JSON format)
- Valid timestamp and OHLC columns

## 📋 Report Formats

### JSON Report Structure
```json
{
  "test_results": {
    "transcript_validation": {"passed": true, "summary": "..."},
    "orb_detection": {"passed": true, "summary": "..."},
    "credit_spread_pnl": {"passed": true, "summary": "..."},
    ...
  },
  "validation_report": {
    "overall_score": 0.92,
    "meets_standards": true,
    "categories_passed": 5,
    "total_categories": 6,
    "key_findings": [...],
    "critical_failures": [...]
  }
}
```

### HTML Report Features
- Visual dashboard with pass/fail indicators
- Detailed test results table
- Critical failure highlights
- Performance metrics charts
- Responsive design for mobile viewing

## ⚠️ Important Notes

1. **Test Data Quality**: Ensure historical data matches the transcript's timeframe and includes proper OHLC values.

2. **Tolerance Levels**: Tests include reasonable tolerance levels to account for market data variations and calculation differences.

3. **Mock Data**: Some tests use generated mock data when real market data isn't available. This is clearly indicated in test names.

4. **Backtest Integration**: The framework can validate against actual backtest results or run standalone with mock data.

5. **Continuous Validation**: Run tests regularly to ensure strategy implementation remains consistent with transcript benchmarks.

## 🎉 Success Criteria

The strategy passes validation if:
- ✅ Overall score ≥ 80%
- ✅ July 7th trades match within tolerance
- ✅ Win rate achieves ~92% 
- ✅ Profit targets are realistic and achievable
- ✅ Risk management parameters are respected
- ✅ Multi-timeframe functionality works correctly

## 📞 Support

For questions or issues:
1. Check test output logs for specific failure details
2. Review HTML report for comprehensive analysis
3. Verify input data format and quality
4. Ensure all dependencies are installed correctly

The test framework provides detailed error messages and suggestions for resolving common issues.