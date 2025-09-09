# Production-Ready RBI Workflow Guide

## Overview

This document describes the **production-ready** RBI (Research → Backtest → Implement) workflow that runs **actual Lumibot backtests**, not simulations. The system includes comprehensive error fixing, source tracking, and multi-year backtesting capabilities.

## Key Differences from Previous Implementation

### ❌ What Was Wrong Before
- **Simulated backtests only** - No actual Lumibot execution
- **Placeholder runner** - Only ran simple SMA crossover demos
- **No error fixing** - Strategies could fail silently
- **No production validation** - No verification of strategy code
- **Limited backtest scope** - No multi-year data testing

### ✅ What's Production-Ready Now
- **Actual Lumibot backtests** - Real strategy execution with years of data
- **Comprehensive error fixing** - Automatic detection and correction of issues
- **Source tracking integration** - Complete metadata capture and search
- **Production validation** - Multi-step verification process
- **Scalable architecture** - Supports thousands of strategies

## Production Workflow Architecture

```
YouTube Video → Researcher Agent → Architect Agent → Lumibot Coder → Error Fixer → Backtest Runner → Database
     ↓              ↓                ↓                ↓              ↓              ↓              ↓
Source Info → Strategy Spec → Trading Code → Validated Code → Actual Results → Searchable Data
```

### 1. Researcher Agent (`agents/researcher.py`)
- **Captures comprehensive source information** from YouTube videos
- **Classifies strategies** using options taxonomy (Bull Call Spread, Iron Condor, etc.)
- **Extracts market data** (Options, Stocks, Futures, Forex)
- **Validates source quality** with confidence scoring

### 2. Architect Agent (`agents/architect.py`)
- **Creates strategy specs** with embedded source tracking
- **Manages SQLite database** for strategy storage
- **Provides search capabilities** by multiple criteria

### 3. Lumibot Coder (`agents/lumibot_coder.py`)
- **Generates actual Lumibot strategy code** from descriptions
- **Uses AI to create production-ready** trading strategies
- **Implements proper risk management** and position sizing

### 4. Error Fixer (`agents/error_fixer.py`)
- **Detects compilation errors** in strategy code
- **Fixes runtime issues** automatically using AI
- **Validates strategy execution** before backtesting
- **Ensures production readiness** with multiple validation passes

### 5. Enhanced Backtest Runner (`agents/runner.py`)
- **Runs actual Lumibot backtests** with real data
- **Executes multi-year backtests** (e.g., 2022-2024)
- **Generates comprehensive results** (trades, equity curves, statistics)
- **Integrates with source tracking** for database storage

## Production Workflow Steps

### Step 1: Source Capture and Classification
```python
# Capture source information from YouTube video
research_inputs = propose_strategy_inputs(
    topic="TSLA Bull Call Spread Strategy",
    source_url="https://www.youtube.com/watch?v=l6TgyJDziw4",
    description="TSLA options strategy using bull call spreads..."
)

# Validate source information
source_info = SourceInfo(**research_inputs['source_info'])
validation = validate_source_info(source_info)
```

### Step 2: Strategy Specification Creation
```python
# Create strategy spec with source tracking
spec = build_spec_skeleton(
    name="TSLA Bull Call Spread Strategy",
    slug="tsla-bull-call-spread-production",
    source_info=research_inputs['source_info']
)

# Add comprehensive backtest parameters
spec["backtest"] = {
    "start": "2022-01-01",
    "end": "2024-01-01",
    "cash": 100000,
    "fees": {"percent_fee": 0.001},
    "benchmark": "SPY"
}
```

### Step 3: Lumibot Code Generation
```python
# Generate actual Lumibot strategy code
coder = LumibotCoder()
lumibot_code = coder.generate_lumibot_strategy(
    strategy_description=strategy_description,
    spec_data=spec
)
```

### Step 4: Error Fixing and Validation
```bash
# Run error fixer to validate and fix any issues
python agents/error_fixer.py --slug tsla-bull-call-spread-production --max-iterations 3
```

### Step 5: Actual Backtest Execution
```bash
# Run actual Lumibot backtest with years of data
python agents/runner.py --spec strategies/tsla-bull-call-spread-production/strategy_spec.json --lumibot
```

### Step 6: Database Integration
```python
# Save results to database with source tracking
success = save_strategy_to_database(spec, "strategies.db")
```

### Step 7: Strategy Discovery
```bash
# Search strategies by various criteria
python tools/strategy_search.py --category "Bull Call Spread"
python tools/strategy_search.py --market-type "Options"
python tools/strategy_search.py --asset "TSLA"
```

## Production Features

### 🔧 Error Fixing and Validation
The Error Fixer agent performs multiple validation passes:

1. **Syntax Validation** - Ensures code compiles correctly
2. **Import Validation** - Checks all dependencies are available
3. **Execution Validation** - Verifies strategy can run without errors
4. **AI-Powered Fixing** - Automatically corrects common issues

```bash
# Test strategy without fixing
python agents/error_fixer.py --slug my-strategy --test-only

# Fix strategy automatically
python agents/error_fixer.py --slug my-strategy --max-iterations 3
```

### 📊 Multi-Year Backtesting
The enhanced runner supports comprehensive backtesting:

- **Extended time periods** (e.g., 2+ years of data)
- **Multiple data sources** (Polygon, Yahoo Finance, custom data)
- **Realistic trading conditions** (fees, slippage, market hours)
- **Comprehensive metrics** (Sharpe ratio, max drawdown, win rate)

### 🔍 Source Tracking and Search
Complete metadata capture enables powerful search:

```python
# Search by strategy category
results = search_tool.search_by_strategy_category("Bull Call Spread")

# Search by market type
results = search_tool.search_by_market_type("Options")

# Search by underlying asset
results = search_tool.search_by_underlying_asset("TSLA")

# Search by YouTube channel
results = search_tool.search_by_youtube_channel("Trading Channel Name")

# Search by confidence score
results = search_tool.search_strategies({"min_confidence": 0.8})
```

### 📈 Database Integration
All strategies and results are stored with comprehensive metadata:

- **Strategy specifications** with source tracking
- **Backtest results** with performance metrics
- **Trade history** with detailed P&L analysis
- **Searchable tags** for easy discovery

## Production Usage Examples

### Example 1: Complete RBI Workflow
```bash
# Run complete production workflow
python tools/rbi.py --slug tsla-bull-call-spread-production --symbol TSLA
```

This command:
1. Creates strategy spec with source tracking
2. Generates Lumibot strategy code
3. Fixes any errors automatically
4. Runs actual backtest with 2 years of data
5. Saves results to database
6. Makes strategy searchable

### Example 2: Production Workflow Demo
```bash
# Run complete production demonstration
python examples/production_workflow.py
```

This demonstrates the entire production workflow with actual backtesting.

### Example 3: Strategy Search and Discovery
```bash
# Interactive search
python tools/strategy_search.py --interactive

# Search by specific criteria
python tools/strategy_search.py --category "Iron Condor" --market-type "Options"

# Show database statistics
python tools/strategy_search.py --statistics
```

## Production Requirements

### System Requirements
- **Python 3.8+** with required packages
- **Lumibot library** for actual backtesting
- **API keys** for data providers (Polygon, Yahoo Finance)
- **Sufficient disk space** for multi-year data storage

### Data Requirements
- **Historical data** for backtesting period
- **Options data** for options strategies
- **Market data** for technical indicators

### Performance Considerations
- **Backtest execution time** scales with data period
- **Memory usage** increases with strategy complexity
- **Database size** grows with number of strategies

## Quality Assurance

### Validation Process
1. **Source validation** - Verify YouTube video information
2. **Strategy validation** - Ensure proper options legs and logic
3. **Code validation** - Fix compilation and runtime errors
4. **Backtest validation** - Verify results are reasonable
5. **Database validation** - Ensure proper storage and retrieval

### Error Handling
- **Graceful degradation** when components fail
- **Detailed error logging** for debugging
- **Automatic retry** for transient failures
- **Fallback modes** for missing data

### Monitoring and Observability
- **Backtest progress tracking** with detailed logs
- **Performance metrics** for system optimization
- **Error rate monitoring** for quality assurance
- **Database statistics** for capacity planning

## Future Enhancements

### Planned Features
1. **Advanced Analytics** - Performance comparison across strategies
2. **Real-time Monitoring** - Live strategy performance tracking
3. **Automated Deployment** - Direct to paper/live trading
4. **Machine Learning** - Automated strategy optimization
5. **API Integration** - REST API for external tools

### Scalability Improvements
1. **Distributed Backtesting** - Parallel execution across multiple machines
2. **Cloud Integration** - AWS/GCP deployment options
3. **Database Optimization** - Improved query performance
4. **Caching Layer** - Faster data access for repeated queries

## Conclusion

The production-ready RBI workflow provides a comprehensive solution for:

- ✅ **Actual Lumibot backtesting** with real data
- ✅ **Automatic error fixing** and validation
- ✅ **Complete source tracking** and search capabilities
- ✅ **Multi-year backtesting** with comprehensive metrics
- ✅ **Database integration** for strategy management
- ✅ **Scalable architecture** for production use

This system is now ready for production use and can handle thousands of strategies with comprehensive source tracking and search capabilities.
