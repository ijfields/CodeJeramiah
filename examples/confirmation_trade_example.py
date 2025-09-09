#!/usr/bin/env python3
"""
Confirmation Trade Setup Example
Based on YouTube video: https://www.youtube.com/watch?v=l6TgyJDziw4

This example demonstrates how to set up confirmation trades when dates
aren't explicitly stated in video transcripts.
"""

import sys
from pathlib import Path

# Add the tools directory to the path
sys.path.append(str(Path(__file__).parent.parent / "tools"))

from confirmation_trade_setup import ConfirmationTradeSetup

def main():
    """Example of setting up confirmation trades from YouTube video content"""
    
    # Initialize the confirmation trade setup
    setup = ConfirmationTradeSetup()
    
    # Video information
    video_id = "l6TgyJDziw4"
    strategy_name = "TSLA Options Strategy"
    
    # Image descriptions from the YouTube video
    # Based on the actual images shared by the user
    images = [
        # Image 1: TSLA Chart
        "TSLA chart showing date D: 2/22/21 9:30 PM with price levels Open 721.1, High 723.5, Low 710.2, Close 714.71, Volume 4,163,373. Specific marker at 3/19/21",
        
        # Image 2: UBER Options
        "UBER options chain showing 26 FEB 21 57 P 100 (Weeklys) with strike prices and expiration dates",
        
        # Image 3: JD Options  
        "JD options chain with 26 FEB 21 expiration dates and various strike prices",
        
        # Additional context from video
        "Video demonstrates options trading strategies on TSLA, UBER, and JD with specific entry and exit points"
    ]
    
    print("🎬 YouTube Video Analysis")
    print(f"📺 Video ID: {video_id}")
    print(f"📈 Strategy: {strategy_name}")
    print(f"🖼️  Images analyzed: {len(images)}")
    print()
    
    # Extract data from video content
    print("🔍 Extracting dates and information from video content...")
    video_data = setup.extract_dates_from_video_content(video_id, images)
    
    # Display extraction results
    print("\n📊 Extraction Results:")
    print(f"   📅 Extracted dates: {video_data['extracted_dates']}")
    print(f"   📈 Chart dates: {video_data.get('chart_dates', [])}")
    print(f"   ⏰ Options expirations: {video_data['options_expirations']}")
    print(f"   💰 Price levels: {list(video_data['price_levels'].keys())}")
    print(f"   📊 Confidence score: {video_data['confidence_score']:.2f}")
    
    # Check for manual intervention needs
    intervention = video_data.get("requires_manual_intervention", {})
    if intervention.get("needs_intervention", False):
        print("\n⚠️  Manual intervention may be needed:")
        for issue in intervention.get("issues", []):
            print(f"   - {issue}")
        
        for rec in intervention.get("recommendations", []):
            print(f"   💡 {rec}")
    
    # Example 1: Automatic extraction
    print("\n" + "="*60)
    print("EXAMPLE 1: Automatic Date Extraction")
    print("="*60)
    
    spec_auto = setup.create_confirmation_strategy_spec(video_data, strategy_name)
    
    print(f"🎯 Backtest range: {spec_auto['backtest']['start']} to {spec_auto['backtest']['end']}")
    print(f"📋 Tickers: {spec_auto['universe']}")
    print(f"📊 Data source: {spec_auto['confirmation_metadata']['backtest_range_source']}")
    
    # Example 2: Manual date override
    print("\n" + "="*60)
    print("EXAMPLE 2: Manual Date Override")
    print("="*60)
    
    # Add manual dates based on video analysis
    manual_dates = ["2021-02-22", "2021-03-19"]  # Converted from MM/DD/YY format
    manual_backtest_range = ("2021-01-15", "2021-04-15")  # Wider range for context
    
    # Re-extract with manual dates
    video_data_manual = setup.extract_dates_from_video_content(
        video_id, 
        images, 
        manual_dates
    )
    
    spec_manual = setup.create_confirmation_strategy_spec(
        video_data_manual, 
        strategy_name, 
        manual_backtest_range
    )
    
    print(f"🎯 Manual backtest range: {spec_manual['backtest']['start']} to {spec_manual['backtest']['end']}")
    print(f"📅 Manual dates added: {video_data_manual['manual_dates_added']}")
    print(f"📊 Updated confidence: {video_data_manual['confidence_score']:.2f}")
    
    # Example 3: Interactive mode simulation
    print("\n" + "="*60)
    print("EXAMPLE 3: Interactive Mode Simulation")
    print("="*60)
    
    # Simulate what would happen in interactive mode
    print("🔧 Interactive mode would prompt for:")
    print("   - Additional dates from video timeline")
    print("   - Specific trade entry/exit dates")
    print("   - Custom backtest range preferences")
    print("   - Strategy-specific parameters")
    
    # Example 4: Strategy validation
    print("\n" + "="*60)
    print("EXAMPLE 4: Strategy Validation")
    print("="*60)
    
    # Validate extracted information
    print("✅ Validation Checklist:")
    print(f"   ✓ Dates extracted: {len(video_data['extracted_dates']) > 0}")
    print(f"   ✓ Tickers identified: {len(spec_auto['universe']) > 0}")
    print(f"   ✓ Price levels found: {len(video_data['price_levels']) > 0}")
    print(f"   ✓ Options data available: {len(video_data['options_expirations']) > 0}")
    print(f"   ✓ Confidence score acceptable: {video_data['confidence_score'] >= 0.5}")
    
    # Save strategy specifications
    output_dir = Path("strategies")
    
    # Save automatic version
    auto_path = output_dir / f"{spec_auto['slug']}_auto" / "strategy_spec.json"
    auto_path.parent.mkdir(parents=True, exist_ok=True)
    
    import json
    with open(auto_path, 'w') as f:
        json.dump(spec_auto, f, indent=2)
    
    # Save manual version
    manual_path = output_dir / f"{spec_manual['slug']}_manual" / "strategy_spec.json"
    manual_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(manual_path, 'w') as f:
        json.dump(spec_manual, f, indent=2)
    
    print(f"\n💾 Strategy specs saved:")
    print(f"   📁 Automatic: {auto_path}")
    print(f"   📁 Manual: {manual_path}")
    
    # Summary and recommendations
    print("\n" + "="*60)
    print("SUMMARY & RECOMMENDATIONS")
    print("="*60)
    
    print("🎯 For this specific video:")
    print(f"   • Primary dates: {video_data['extracted_dates']}")
    print(f"   • Key tickers: {spec_auto['universe']}")
    print(f"   • Recommended backtest: {spec_manual['backtest']['start']} to {spec_manual['backtest']['end']}")
    
    print("\n📋 Next steps:")
    print("   1. Review extracted data for accuracy")
    print("   2. Validate against historical data availability")
    print("   3. Implement strategy logic based on video content")
    print("   4. Run backtest with extracted parameters")
    print("   5. Compare results with video demonstration")
    
    print("\n🔧 Manual intervention needed:")
    if intervention.get("needs_intervention", False):
        print("   • Yes - review issues above")
    else:
        print("   • No - automatic extraction sufficient")
    
    print(f"\n📊 Overall confidence: {video_data['confidence_score']:.1%}")
    
    if video_data['confidence_score'] >= 0.8:
        print("   ✅ High confidence - ready for backtesting")
    elif video_data['confidence_score'] >= 0.6:
        print("   ⚠️  Medium confidence - review and validate")
    else:
        print("   ❌ Low confidence - manual intervention required")

if __name__ == "__main__":
    main()
