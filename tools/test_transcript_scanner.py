#!/usr/bin/env python3
"""
Test script for the TTM Squeeze Transcript Scanner

This script demonstrates how to use the transcript scanner to generate
a TTM Squeeze scanner strategy from Dr. B's YouTube video.
"""

import sys
from pathlib import Path

# Add the parent directory to the path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.transcript_scanner import TranscriptScanner, display_results

def test_dr_b_video():
    """Test the transcript scanner with Dr. B's TTM Squeeze video"""
    
    # Dr. B's TTM Squeeze video URL
    youtube_url = "https://www.youtube.com/watch?v=S1B86tuxSyw"
    
    print("🔍 TTM Squeeze Transcript Scanner Test")
    print("=" * 50)
    print(f"Processing video: {youtube_url}")
    print()
    
    try:
        # Create scanner instance
        scanner = TranscriptScanner()
        
        # Run the scanner flow
        result = scanner.run_scanner_flow(youtube_url)
        
        # Display results
        display_results(result)
        
        print("\n✅ Scanner generation completed successfully!")
        print(f"📁 Strategy created at: {result.strategy_path}")
        print(f"📄 Transcript saved at: {result.transcript_path}")
        
        return result
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def test_with_mock_transcript():
    """Test with a mock transcript for demonstration"""
    
    print("🔍 TTM Squeeze Transcript Scanner Test (Mock)")
    print("=" * 50)
    
    # Mock transcript content based on typical TTM Squeeze videos
    mock_transcript = """
    Welcome to my TTM Squeeze scanner setup tutorial. Today I'm going to show you 
    how to set up a scanner in ThinkOrSwim to find TTM Squeeze opportunities.
    
    First, let's talk about the indicators we need. We'll be using Bollinger Bands 
    with a 20-period setting and 2 standard deviations. For the Keltner Channels, 
    we'll use a 20-period EMA with a 1.5 multiplier.
    
    For momentum confirmation, we'll add RSI with a 14-period setting. We want to 
    look for RSI above 50 for bullish setups and below 50 for bearish setups.
    
    Now for the scanner filters. We want stocks with at least 1 million in daily 
    volume for liquidity. Price should be above $10 to avoid penny stocks.
    
    The key signal we're looking for is the squeeze release. This happens when 
    Bollinger Bands were inside the Keltner Channels (squeeze condition) and then 
    break outside (release condition).
    
    For risk management, we'll use a 2% stop loss and look for 4% profit targets. 
    We'll also use trailing stops to protect our profits.
    
    Let's set up the scanner to look at major ETFs like SPY, QQQ, and IWM, plus 
    some liquid stocks like AAPL, MSFT, GOOGL, TSLA, and NVDA.
    
    We'll scan on the 1-hour timeframe to catch intraday opportunities. The scanner 
    will run in real-time and alert us when it finds squeeze release setups.
    """
    
    try:
        # Create scanner instance
        scanner = TranscriptScanner()
        
        # Save mock transcript
        transcript_dir = Path("transcripts")
        transcript_dir.mkdir(exist_ok=True)
        transcript_path = transcript_dir / "mock_transcript.txt"
        transcript_path.write_text(mock_transcript, encoding='utf-8')
        
        # Analyze transcript
        scanner_config = scanner.analyze_transcript_for_scanner(mock_transcript)
        
        # Generate spec
        spec = scanner.generate_scanner_spec("mock_video", scanner_config)
        
        # Create strategy
        slug = "ttm_squeeze_scanner_mock"
        strategy_path = scanner.create_scanner_strategy(slug, spec)
        
        # Create result object
        from tools.transcript_scanner import ScannerResult
        result = ScannerResult(
            video_id="mock_video",
            transcript_path=transcript_path,
            spec_path=Path("strategies") / slug / "strategy_spec.json",
            strategy_path=strategy_path,
            scanner_config=scanner_config,
            opportunities=[]
        )
        
        # Display results
        display_results(result)
        
        print("\n✅ Mock scanner generation completed successfully!")
        print(f"📁 Strategy created at: {result.strategy_path}")
        print(f"📄 Mock transcript saved at: {result.transcript_path}")
        
        return result
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def main():
    """Main test function"""
    
    print("🚀 TTM Squeeze Transcript Scanner Test Suite")
    print("=" * 60)
    print()
    
    # Test with mock transcript first (safer)
    print("1. Testing with mock transcript...")
    mock_result = test_with_mock_transcript()
    
    print("\n" + "=" * 60 + "\n")
    
    # Ask user if they want to test with real video
    response = input("2. Do you want to test with the real Dr. B video? (y/n): ")
    
    if response.lower() in ['y', 'yes']:
        print("\nTesting with real YouTube video...")
        real_result = test_dr_b_video()
    else:
        print("Skipping real video test.")
        real_result = None
    
    print("\n" + "=" * 60)
    print("🎉 Test suite completed!")
    
    if mock_result:
        print("✅ Mock test: PASSED")
    else:
        print("❌ Mock test: FAILED")
    
    if real_result:
        print("✅ Real video test: PASSED")
    else:
        print("❌ Real video test: FAILED")
    
    print("\n📋 Next steps:")
    print("1. Review the generated strategy files")
    print("2. Run backtest using: python tools/rbi.py --slug ttm_squeeze_scanner_mock")
    print("3. Customize the scanner parameters as needed")
    print("4. Deploy to live trading if satisfied with results")

if __name__ == "__main__":
    main()
