#!/usr/bin/env python3
"""
AI15 + RBI Workflow - Complete pipeline from input to deployed strategy
Combines the ai15 assistant approach with RBI workflow
"""

import argparse
import sys
from pathlib import Path
import subprocess
import os

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # dotenv not available, try manual .env loading
    env_path = Path(__file__).parent.parent / '.env'
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                if '=' in line and not line.startswith('#'):
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.strategy_generator import StrategyGenerator


def run_command(cmd: list, description: str) -> bool:
    """Run a command and return success status"""
    print(f"\n🚀 {description}")
    print(f"Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed")
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed")
        print(f"Error: {e.stderr}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Complete AI15+RBI workflow from input to strategy")
    parser.add_argument("input", help="Input source: text, file path, PDF URL/path, or YouTube URL")
    parser.add_argument("--slug", required=True, help="Strategy slug/name")
    parser.add_argument("--symbol", default="SPY", help="Symbol to backtest (default: SPY)")
    parser.add_argument("--demo", action="store_true", help="Use demo data")
    parser.add_argument("--skip-generation", action="store_true", help="Skip strategy generation, use existing spec")
    
    args = parser.parse_args()
    
    print("🎯 AI15 + RBI Workflow Starting...")
    print(f"Input: {args.input}")
    print(f"Strategy: {args.slug}")
    print(f"Symbol: {args.symbol}")
    
    # Step 1: Generate strategy (unless skipped)
    if not args.skip_generation:
        print("\n📊 Step 1: Generating strategy from input...")
        
        generator = StrategyGenerator()
        result = generator.process_input(args.input, args.slug)
        
        if not result:
            print("❌ Failed to generate strategy")
            return 1
            
        strategy_description, spec = result
        
        # Save files
        output_dir = Path("strategies") / args.slug
        output_dir.mkdir(parents=True, exist_ok=True)
        
        strategy_file = output_dir / "strategy_description.txt"
        with open(strategy_file, 'w', encoding='utf-8') as f:
            f.write(strategy_description)
        
        spec_file = output_dir / "strategy_spec.json"
        with open(spec_file, 'w', encoding='utf-8') as f:
            import json
            json.dump(spec, f, indent=2)
        
        print(f"✅ Strategy generated: {spec_file}")
    else:
        print("\n⏭️  Step 1: Skipped - using existing strategy spec")
    
    # Step 2: Run RBI workflow
    print("\n⚡ Step 2: Running RBI workflow...")
    
    rbi_cmd = [
        "python", "tools/rbi.py",
        "--slug", args.slug,
        "--symbol", args.symbol
    ]
    
    if args.demo:
        rbi_cmd.append("--demo")
    
    success = run_command(rbi_cmd, "RBI workflow execution")
    
    if not success:
        print("❌ RBI workflow failed")
        return 1
    
    # Step 3: Index results
    print("\n📈 Step 3: Indexing results...")
    
    index_cmd = ["python", "tools/index_runs.py"]
    run_command(index_cmd, "Results indexing")
    
    print("\n🎉 AI15 + RBI Workflow Complete!")
    print(f"Strategy '{args.slug}' generated and backtested successfully")
    print(f"Check results in: strategies/{args.slug}/results/")
    print(f"View dashboard: http://localhost:8501")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
