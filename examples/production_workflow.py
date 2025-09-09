#!/usr/bin/env python3
"""
Production-Ready RBI Workflow Example

This demonstrates the complete production workflow:
1. Researcher agent captures source information from YouTube video
2. Architect agent creates strategy spec with source tracking
3. Lumibot Coder generates actual trading strategy code
4. Error Fixer validates and fixes any issues
5. Backtest Runner executes actual Lumibot backtest with years of data
6. Results are saved to database with comprehensive metadata
7. Strategy can be searched and discovered by various criteria

This is NOT a simulation - it runs actual backtests!
"""

import sys
from pathlib import Path
import json
import os
import subprocess

# Add the current directory to the path to fix imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.researcher import propose_strategy_inputs, SourceInfo, validate_source_info
from agents.architect import build_spec_skeleton, save_strategy_to_database
from agents.lumibot_coder import LumibotCoder
from tools.strategy_search import StrategySearch


def demonstrate_production_workflow():
    """Demonstrate the complete production-ready workflow with actual backtesting."""
    
    print("=" * 80)
    print("PRODUCTION-READY RBI WORKFLOW WITH ACTUAL BACKTESTING")
    print("=" * 80)
    print("This workflow runs ACTUAL Lumibot backtests, not simulations!")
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
    Entry conditions: TSLA above 20 SMA, RSI above 50, volume increasing
    Exit conditions: 50% profit target or 25% stop loss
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
        slug="tsla-bull-call-spread-production",
        source_info=research_inputs['source_info']
    )
    
    # Add comprehensive strategy details for production backtesting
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
    
    # Add comprehensive backtest parameters for years of data
    spec["backtest"] = {
        "start": "2022-01-01",
        "end": "2024-01-01",
        "cash": 100000,
        "fees": {"percent_fee": 0.001},
        "benchmark": "SPY"
    }
    
    print("Strategy Spec Created:")
    print(f"  Name: {spec['name']}")
    print(f"  Slug: {spec['slug']}")
    print(f"  Universe: {spec['universe']}")
    print(f"  Legs: {len(spec['legs'])} options legs")
    print(f"  Backtest Period: {spec['backtest']['start']} to {spec['backtest']['end']}")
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
    
    # Generate Lumibot strategy code using the actual coder agent
    try:
        coder = LumibotCoder()
        strategy_description = f"""
        {spec['name']}
        
        Entry Conditions:
        - {', '.join(spec['entry']['signal_logic'])}
        - Entry time: {spec['entry']['enter_time']}
        
        Options Strategy:
        - {spec['legs'][0]['action'].title()} {spec['legs'][0]['quantity']} {spec['legs'][0]['strike']} call
        - {spec['legs'][1]['action'].title()} {spec['legs'][1]['quantity']} {spec['legs'][1]['strike']} call
        
        Risk Management:
        - 50% profit target
        - 25% stop loss
        - Position sizing: 5% of portfolio per trade
        """
        
        lumibot_code = coder.generate_lumibot_strategy(
            strategy_description=strategy_description,
            spec_data=spec
        )
        
        if lumibot_code:
            lumibot_file = strategy_dir / "lumibot_strategy.py"
            with open(lumibot_file, 'w') as f:
                f.write(lumibot_code)
            
            print(f"Lumibot strategy code generated: {lumibot_file}")
        else:
            print("❌ Failed to generate Lumibot strategy code")
            return False
            
    except Exception as e:
        print(f"❌ Lumibot coder failed: {e}")
        return False
    
    # Step 4: Error Fixer - Validate and Fix Strategy Code
    print("\n4. ERROR FIXER - Validating and Fixing Strategy Code")
    print("-" * 50)
    
    try:
        # Run error fixer to validate and fix any issues
        cmd = [
            sys.executable, "agents/error_fixer.py", 
            "--slug", spec["slug"],
            "--max-iterations", "3"
        ]
        
        print(f"Running error fixer: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Strategy code validated and fixed successfully")
            if result.stdout:
                print(f"Fixer output: {result.stdout}")
        else:
            print(f"❌ Error fixer failed: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ Error fixer failed: {e}")
        return False
    
    # Step 5: Backtest Runner - Execute Actual Lumibot Backtest
    print("\n5. BACKTEST RUNNER - Executing Actual Lumibot Backtest")
    print("-" * 50)
    print("This will run an ACTUAL backtest with 2 years of data!")
    
    try:
        # Run the enhanced backtest runner with Lumibot
        cmd = [
            sys.executable, "agents/runner.py",
            "--spec", str(spec_file),
            "--lumibot"  # Use actual Lumibot backtesting
        ]
        
        print(f"Running backtest: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Lumibot backtest completed successfully")
            if result.stdout:
                print(f"Backtest output: {result.stdout}")
        else:
            print(f"❌ Backtest failed: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ Backtest failed: {e}")
        return False
    
    # Step 6: Database Integration - Save Results with Source Tracking
    print("\n6. DATABASE INTEGRATION - Saving Results with Source Tracking")
    print("-" * 50)
    
    try:
        # Save strategy to database with source tracking
        success = save_strategy_to_database(spec, "strategies.db")
        if success:
            print("✅ Strategy saved to database with source tracking")
        else:
            print("❌ Failed to save strategy to database")
            return False
    except Exception as e:
        print(f"❌ Database save failed: {e}")
        return False
    
    # Step 7: Demonstrate Search Capabilities
    print("\n7. SEARCH CAPABILITIES - Finding Strategies by Various Criteria")
    print("-" * 50)
    
    try:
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
        
        # Show database statistics
        print("\nDatabase Statistics:")
        search_tool.display_statistics()
        
    except Exception as e:
        print(f"❌ Search demonstration failed: {e}")
    
    # Step 8: Show Production Results
    print("\n8. PRODUCTION RESULTS")
    print("-" * 50)
    
    # Look for actual backtest results
    results_dir = strategy_dir / "results"
    if results_dir.exists():
        run_dirs = sorted([p for p in results_dir.iterdir() if p.is_dir()])
        if run_dirs:
            latest_run = run_dirs[-1]
            print(f"Latest backtest run: {latest_run.name}")
            
            # Check for evaluation results
            eval_file = latest_run / "evaluation.json"
            if eval_file.exists():
                with open(eval_file, 'r') as f:
                    evaluation = json.load(f)
                print(f"Evaluation: {evaluation}")
            
            # Check for stats
            stats_file = latest_run / "stats.csv"
            if stats_file.exists():
                import pandas as pd
                stats_df = pd.read_csv(stats_file)
                print(f"Backtest Statistics:")
                print(stats_df.to_string(index=False))
    
    print("\n" + "=" * 80)
    print("PRODUCTION WORKFLOW COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("\nThis workflow demonstrated:")
    print("✅ Source tracking from YouTube video")
    print("✅ Strategy spec creation with metadata")
    print("✅ Actual Lumibot code generation")
    print("✅ Error fixing and validation")
    print("✅ Real backtest execution with 2 years of data")
    print("✅ Database storage with source tracking")
    print("✅ Search capabilities by multiple criteria")
    print("\nThe strategy is now production-ready and searchable!")
    
    return True


def main():
    """Main function to run the production workflow demonstration."""
    
    print("Production-Ready RBI Workflow with Actual Backtesting")
    print("This example demonstrates the complete production workflow")
    print("with REAL Lumibot backtesting, not simulations.")
    print("\nWorkflow includes:")
    print("1. Researcher Agent - Source tracking and classification")
    print("2. Architect Agent - Strategy spec creation")
    print("3. Lumibot Coder - Trading strategy code generation")
    print("4. Error Fixer - Code validation and fixing")
    print("5. Backtest Runner - Actual Lumibot backtest execution")
    print("6. Database Integration - Comprehensive metadata storage")
    print("7. Search Capabilities - Multi-criteria strategy discovery")
    
    # Run the production demonstration
    success = demonstrate_production_workflow()
    
    if success:
        print("\n" + "=" * 80)
        print("PRODUCTION WORKFLOW SUCCESSFUL!")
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
        print("  python tools/rbi.py --slug tsla-bull-call-spread-production --symbol TSLA")
    else:
        print("\n" + "=" * 80)
        print("PRODUCTION WORKFLOW FAILED!")
        print("=" * 80)
        print("Check the error messages above for details.")


if __name__ == "__main__":
    main()
