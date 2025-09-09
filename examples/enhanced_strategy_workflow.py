#!/usr/bin/env python3
"""
Enhanced Strategy Workflow Example

Demonstrates the complete workflow with source tracking:
1. Researcher agent captures source information from YouTube video
2. Architect agent creates strategy spec with source tracking
3. Lumibot Coder generates actual trading strategy code
4. Backtest Runner executes the strategy
5. Strategy is saved to database with comprehensive metadata
6. Search capabilities demonstrate finding strategies by various criteria
"""

import sys
from pathlib import Path
import json
import os

# Add the current directory to the path to fix imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.researcher import propose_strategy_inputs, SourceInfo, validate_source_info
from agents.architect import build_spec_skeleton, save_strategy_to_database
from tools.strategy_search import StrategySearch


def demonstrate_enhanced_workflow():
    """Demonstrate the complete enhanced workflow with source tracking."""
    
    print("=" * 80)
    print("ENHANCED STRATEGY WORKFLOW WITH SOURCE TRACKING")
    print("=" * 80)
    
    # Step 1: Researcher Agent - Capture Source Information
    print("\n1. RESEARCHER AGENT - Capturing Source Information")
    print("-" * 50)
    
    # Example YouTube video data
    video_url = "https://www.youtube.com/watch?v=l6TgyJDziw4"
    video_description = """
    TSLA Options Strategy: Bull Call Spread
    This video demonstrates a profitable TSLA options strategy using bull call spreads.
    We analyze the chart on 1H timeframe and show entry/exit conditions.
    The strategy involves buying calls at lower strike and selling calls at higher strike.
    """
    
    # Use enhanced researcher agent to capture source information
    research_inputs = propose_strategy_inputs(
        topic="TSLA Bull Call Spread Strategy",
        source_url=video_url,
        description=video_description
    )
    
    print("Research Inputs Captured:")
    print(f"  Topic: {research_inputs['topic']}")
    print(f"  YouTube Video ID: {research_inputs['source_info']['youtube_video_id']}")
    print(f"  Strategy Category: {research_inputs['source_info']['strategy_category']}")
    print(f"  Market Type: {research_inputs['source_info']['market_type']}")
    print(f"  Underlying Asset: {research_inputs['source_info']['underlying_asset']}")
    
    # Validate source information
    source_info = SourceInfo(**research_inputs['source_info'])
    validation = validate_source_info(source_info)
    
    print(f"\nSource Information Validation:")
    print(f"  Valid: {validation['valid']}")
    print(f"  Confidence Score: {validation['confidence_score']:.2f}")
    if validation['issues']:
        print(f"  Issues: {', '.join(validation['issues'])}")
    if validation['recommendations']:
        print(f"  Recommendations: {', '.join(validation['recommendations'])}")
    
    # Step 2: Architect Agent - Create Strategy Spec with Source Tracking
    print("\n2. ARCHITECT AGENT - Creating Strategy Spec with Source Tracking")
    print("-" * 50)
    
    # Create strategy spec with source tracking
    spec = build_spec_skeleton(
        name="TSLA Bull Call Spread Strategy",
        slug="tsla-bull-call-spread",
        source_info=research_inputs['source_info']
    )
    
    # Add some strategy-specific details
    spec["universe"] = ["TSLA"]
    spec["timeframe"] = "1min"
    spec["entry"]["signal_logic"] = [
        "TSLA price above 20 SMA",
        "RSI above 50",
        "Volume increasing"
    ]
    spec["entry"]["enter_time"] = "09:45:00"
    
    # Add options legs for bull call spread
    spec["legs"] = [
        {
            "type": "call",
            "action": "buy",
            "strike": 200,
            "expiration": "2024-03-15",
            "quantity": 1
        },
        {
            "type": "call",
            "action": "sell",
            "strike": 210,
            "expiration": "2024-03-15",
            "quantity": 1
        }
    ]
    
    print("Strategy Spec Created:")
    print(f"  Name: {spec['name']}")
    print(f"  Slug: {spec['slug']}")
    print(f"  Universe: {spec['universe']}")
    print(f"  Legs: {len(spec['legs'])} options legs")
    print(f"  Source Tracking: {'Yes' if 'source_tracking' in spec else 'No'}")
    
    # Step 3: Lumibot Coder - Generate Trading Strategy Code
    print("\n3. LUMIBOT CODER - Generating Trading Strategy Code")
    print("-" * 50)
    
    # Create strategy directory
    strategy_dir = Path("strategies") / spec["slug"]
    strategy_dir.mkdir(parents=True, exist_ok=True)
    
    # Save strategy spec
    spec_file = strategy_dir / "strategy_spec.json"
    with open(spec_file, 'w') as f:
        json.dump(spec, f, indent=2)
    
    print(f"Strategy spec saved to: {spec_file}")
    
    # Generate Lumibot strategy code (simplified example)
    lumibot_code = generate_lumibot_strategy(spec)
    lumibot_file = strategy_dir / "lumibot_strategy.py"
    with open(lumibot_file, 'w') as f:
        f.write(lumibot_code)
    
    print(f"Lumibot strategy code generated: {lumibot_file}")
    
    # Step 4: Backtest Runner - Execute Strategy
    print("\n4. BACKTEST RUNNER - Executing Strategy Backtest")
    print("-" * 50)
    
    # Create results directory
    results_dir = strategy_dir / "results" / "demo_run_001"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Simulate backtest results
    backtest_results = simulate_backtest_results(spec)
    
    # Save backtest results
    results_file = results_dir / "stats.csv"
    with open(results_file, 'w') as f:
        f.write("metric,value\n")
        f.write("total_return,0.15\n")
        f.write("max_drawdown,0.08\n")
        f.write("sharpe_ratio,1.2\n")
        f.write("win_rate,0.65\n")
        f.write("total_trades,45\n")
    
    print(f"Backtest results saved to: {results_file}")
    print("Backtest Results:")
    print(f"  Total Return: {backtest_results['total_return']:.2%}")
    print(f"  Max Drawdown: {backtest_results['max_drawdown']:.2%}")
    print(f"  Sharpe Ratio: {backtest_results['sharpe_ratio']:.2f}")
    print(f"  Win Rate: {backtest_results['win_rate']:.2%}")
    print(f"  Total Trades: {backtest_results['total_trades']}")
    
    # Step 5: Save to Database with Results
    print("\n5. DATABASE INTEGRATION - Saving Strategy with Source Tracking and Results")
    print("-" * 50)
    
    # Add backtest results to spec
    spec["latest_results"] = backtest_results
    spec["results_path"] = str(results_dir)
    
    success = save_strategy_to_database(spec, "strategies.db")
    if success:
        print("✅ Strategy saved to database successfully")
    else:
        print("❌ Failed to save strategy to database")
    
    # Step 6: Demonstrate Search Capabilities
    print("\n6. SEARCH CAPABILITIES - Finding Strategies by Various Criteria")
    print("-" * 50)
    
    search_tool = StrategySearch("strategies.db")
    
    # Search by strategy category
    print("\nSearching by Strategy Category (Bull Call Spread):")
    results = search_tool.search_by_strategy_category("Bull Call Spread")
    search_tool.display_search_results(results)
    
    # Search by market type
    print("\nSearching by Market Type (Options):")
    results = search_tool.search_by_market_type("Options")
    search_tool.display_search_results(results)
    
    # Search by underlying asset
    print("\nSearching by Underlying Asset (TSLA):")
    results = search_tool.search_by_underlying_asset("TSLA")
    search_tool.display_search_results(results)
    
    # Search by text
    print("\nSearching by Text (TSLA):")
    results = search_tool.search_by_text("TSLA")
    search_tool.display_search_results(results)
    
    # Step 7: Show Database Statistics
    print("\n7. DATABASE STATISTICS")
    print("-" * 50)
    search_tool.display_statistics()
    
    # Step 8: Demonstrate Available Categories and Types
    print("\n8. AVAILABLE CATEGORIES AND TYPES")
    print("-" * 50)
    
    print("\nAvailable Strategy Categories:")
    categories = search_tool.get_available_categories()
    for category in categories:
        print(f"  - {category}")
    
    print("\nAvailable Market Types:")
    market_types = search_tool.get_available_market_types()
    for market_type in market_types:
        print(f"  - {market_type}")
    
    print("\nAvailable Underlying Assets:")
    assets = search_tool.get_available_underlying_assets()
    for asset in assets:
        print(f"  - {asset}")
    
    print("\nAvailable YouTube Channels:")
    channels = search_tool.get_available_youtube_channels()
    for channel in channels:
        print(f"  - {channel}")


def generate_lumibot_strategy(spec):
    """Generate Lumibot strategy code from spec."""
    
    strategy_class_name = spec['slug'].replace('-', '_').title()
    symbol = spec['universe'][0]
    timeframe = spec['timeframe']
    entry_time = spec['entry']['enter_time']
    youtube_video_id = spec.get('source_tracking', {}).get('youtube_video_id', 'N/A')
    strategy_category = spec.get('source_tracking', {}).get('strategy_category', 'N/A')
    market_type = spec.get('source_tracking', {}).get('market_type', 'N/A')
    underlying_asset = spec.get('source_tracking', {}).get('underlying_asset', 'N/A')
    legs = spec['legs']
    signal_logic = spec['entry']['signal_logic']
    
    code = f'''#!/usr/bin/env python3
"""
{spec['name']}
Generated from strategy spec with source tracking.
"""

from lumibot.strategies import Strategy
from lumibot.brokers import Tradier
from lumibot.data import PolygonData
from datetime import datetime, timedelta
import pandas as pd


class {strategy_class_name}Strategy(Strategy):
    """
    {spec['name']}
    
    Source Information:
    - YouTube Video ID: {youtube_video_id}
    - Strategy Category: {strategy_category}
    - Market Type: {market_type}
    - Underlying Asset: {underlying_asset}
    """
    
    def initialize(self):
        """Initialize strategy parameters."""
        self.symbol = "{symbol}"
        self.timeframe = "{timeframe}"
        self.entry_time = "{entry_time}"
        
        # Strategy parameters
        self.sma_period = 20
        self.rsi_period = 14
        self.rsi_overbought = 70
        self.rsi_oversold = 30
        
        # Options parameters
        self.legs = {legs}
        
    def on_trading_iteration(self):
        """Main trading logic."""
        # Get current data
        current_price = self.get_last_price(self.symbol)
        
        # Calculate indicators
        sma = self.get_sma(self.symbol, self.sma_period)
        rsi = self.get_rsi(self.symbol, self.rsi_period)
        volume = self.get_volume(self.symbol)
        
        # Entry conditions
        if self.should_enter(sma, rsi, volume):
            self.enter_position()
            
        # Exit conditions
        if self.should_exit():
            self.exit_position()
    
    def should_enter(self, sma, rsi, volume):
        """Check if we should enter a position."""
        current_price = self.get_last_price(self.symbol)
        
        # Entry logic from spec
        conditions = {signal_logic}
        
        # Simplified logic for demo
        return (current_price > sma and 
                rsi > 50 and 
                volume > 1000000)
    
    def should_exit(self):
        """Check if we should exit a position."""
        # Simplified exit logic
        return False
    
    def enter_position(self):
        """Enter the options position."""
        # Simplified options entry for demo
        print(f"Entering {{self.symbol}} options position")
        
    def exit_position(self):
        """Exit the options position."""
        # Simplified options exit for demo
        print(f"Exiting {{self.symbol}} options position")


if __name__ == "__main__":
    # Strategy execution
    strategy = {strategy_class_name}Strategy()
    strategy.run()
'''
    
    return code


def simulate_backtest_results(spec):
    """Simulate backtest results for demonstration."""
    return {
        "total_return": 0.15,
        "max_drawdown": 0.08,
        "sharpe_ratio": 1.2,
        "win_rate": 0.65,
        "total_trades": 45,
        "profitable_trades": 29,
        "avg_trade_return": 0.003,
        "avg_holding_period": 2.5
    }


def demonstrate_multiple_strategies():
    """Demonstrate adding multiple strategies to show search capabilities."""
    
    print("\n" + "=" * 80)
    print("ADDING MULTIPLE STRATEGIES FOR SEARCH DEMONSTRATION")
    print("=" * 80)
    
    # Strategy 1: Iron Condor
    research_inputs_1 = propose_strategy_inputs(
        topic="SPY Iron Condor Strategy",
        source_url="https://www.youtube.com/watch?v=example1",
        description="SPY Iron Condor options strategy for consistent income"
    )
    
    spec_1 = build_spec_skeleton(
        name="SPY Iron Condor Strategy",
        slug="spy-iron-condor",
        source_info=research_inputs_1['source_info']
    )
    spec_1["universe"] = ["SPY"]
    spec_1["latest_results"] = simulate_backtest_results(spec_1)
    
    # Strategy 2: Covered Call
    research_inputs_2 = propose_strategy_inputs(
        topic="AAPL Covered Call Strategy",
        source_url="https://www.youtube.com/watch?v=example2",
        description="AAPL covered call strategy for income generation"
    )
    
    spec_2 = build_spec_skeleton(
        name="AAPL Covered Call Strategy",
        slug="aapl-covered-call",
        source_info=research_inputs_2['source_info']
    )
    spec_2["universe"] = ["AAPL"]
    spec_2["latest_results"] = simulate_backtest_results(spec_2)
    
    # Strategy 3: Forex Strategy
    research_inputs_3 = propose_strategy_inputs(
        topic="EUR/USD Breakout Strategy",
        source_url="https://www.youtube.com/watch?v=example3",
        description="EUR/USD forex breakout strategy using technical analysis"
    )
    
    spec_3 = build_spec_skeleton(
        name="EUR/USD Breakout Strategy",
        slug="eur-usd-breakout",
        source_info=research_inputs_3['source_info']
    )
    spec_3["universe"] = ["EUR/USD"]
    spec_3["latest_results"] = simulate_backtest_results(spec_3)
    
    # Save all strategies
    strategies = [spec_1, spec_2, spec_3]
    for spec in strategies:
        success = save_strategy_to_database(spec, "strategies.db")
        if success:
            print(f"✅ Saved {spec['name']}")
        else:
            print(f"❌ Failed to save {spec['name']}")
    
    # Demonstrate advanced search
    print("\nDemonstrating Advanced Search Capabilities:")
    search_tool = StrategySearch("strategies.db")
    
    # Search by multiple criteria
    print("\nSearching for Options strategies with high confidence:")
    results = search_tool.search_strategies({
        "market_type": "Options",
        "min_confidence": 0.5
    })
    search_tool.display_search_results(results)
    
    # Show final statistics
    print("\nFinal Database Statistics:")
    search_tool.display_statistics()


def main():
    """Main function to run the enhanced workflow demonstration."""
    
    print("Enhanced Strategy Workflow with Source Tracking")
    print("This example demonstrates the complete workflow from YouTube video analysis")
    print("to strategy database management with comprehensive search capabilities.")
    print("\nWorkflow includes:")
    print("1. Researcher Agent - Source tracking and classification")
    print("2. Architect Agent - Strategy spec creation")
    print("3. Lumibot Coder - Trading strategy code generation")
    print("4. Backtest Runner - Strategy execution and results")
    print("5. Database Integration - Comprehensive metadata storage")
    print("6. Search Capabilities - Multi-criteria strategy discovery")
    
    # Run the main demonstration
    demonstrate_enhanced_workflow()
    
    # Add multiple strategies for search demonstration
    demonstrate_multiple_strategies()
    
    print("\n" + "=" * 80)
    print("WORKFLOW COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("\nYou can now use the strategy search tool to find strategies by:")
    print("  - YouTube channel")
    print("  - Strategy category (Bull Call Spread, Iron Condor, etc.)")
    print("  - Market type (Options, Stocks, Futures, Forex)")
    print("  - Underlying asset (TSLA, SPY, EUR/USD, etc.)")
    print("  - Strategy name or description")
    print("  - Confidence score")
    print("\nTry running: python tools/strategy_search.py --interactive")
    print("\nOr run a complete RBI workflow:")
    print("  python tools/rbi.py --slug tsla-bull-call-spread --demo --symbol TSLA")


if __name__ == "__main__":
    main()
