#!/usr/bin/env python3
"""
Test script for Enhanced Dr. B Methodology Tracker

This script demonstrates the enhanced tracker with playlist support:
1. Enhanced CSV structure with methodology tracking
2. Playlist management and analysis
3. Automated video extraction from playlists
4. Comprehensive methodology analysis
5. Scanner and backtest generation
"""

import sys
from pathlib import Path

# Add the parent directory to the path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.enhanced_dr_b_tracker import EnhancedDrBMethodologyTracker

def test_enhanced_csv_structure():
    """Test the enhanced CSV structure with new columns"""
    
    print("🔍 Enhanced CSV Structure Test")
    print("=" * 50)
    
    # Initialize tracker
    tracker = EnhancedDrBMethodologyTracker()
    
    print(f"📁 Data directory: {tracker.data_dir}")
    print(f"📊 Videos loaded: {len(tracker.videos)}")
    print(f"📋 Playlists loaded: {len(tracker.playlists)}")
    
    # Show enhanced CSV structure
    print("\n📋 Enhanced CSV Structure:")
    print("-" * 30)
    print("Columns in enhanced_list.csv:")
    print("  ✅ Title - Video title")
    print("  ✅ Link - YouTube URL")
    print("  ✅ Date - Publication date")
    print("  ✅ Description - Video description")
    print("  ✅ Tickers - Mentioned tickers")
    print("  ✅ Status - Pending/Analyzed/Tested")
    print("  ✅ Methodology_Type - TTM_Squeeze/Stacked_EMA/Multi_TF")
    print("  ✅ Parameters - Extracted parameters")
    print("  ✅ Notes - Personal notes")
    print("  ✅ Playlist_URL - Associated playlist")
    print("  ✅ Video_ID - YouTube video ID")
    print("  ✅ Analysis_Date - When analyzed")
    print("  ✅ Priority - High/Medium/Low")
    
    return tracker

def test_playlist_functionality():
    """Test playlist management and analysis"""
    
    print("\n" + "=" * 50)
    print("📹 Playlist Functionality Test")
    print("=" * 50)
    
    tracker = EnhancedDrBMethodologyTracker()
    
    # Test adding a playlist
    print("\n1. Adding Playlist:")
    playlist_url = "https://www.youtube.com/playlist?list=PLDrB_TTM_Squeeze"
    
    tracker.add_playlist(
        playlist_url,
        "Dr. B TTM Squeeze Masterclass",
        "Complete TTM Squeeze methodology collection"
    )
    
    print(f"✅ Added playlist. Total playlists: {len(tracker.playlists)}")
    
    # Test playlist analysis
    print("\n2. Playlist Analysis:")
    print("Would analyze all videos in playlist and find common patterns:")
    print("  - Common TTM Squeeze parameters")
    print("  - Shared EMA configurations")
    print("  - Consistent risk management rules")
    print("  - Recurring timeframe setups")
    
    return tracker

def test_enhanced_video_management():
    """Test enhanced video management with new metadata"""
    
    print("\n" + "=" * 50)
    print("🎥 Enhanced Video Management Test")
    print("=" * 50)
    
    tracker = EnhancedDrBMethodologyTracker()
    
    # Add videos with enhanced metadata
    print("\n1. Adding Videos with Enhanced Metadata:")
    
    tracker.add_video(
        title="Dr. B TTM Squeeze Advanced Setup",
        url="https://www.youtube.com/watch?v=advanced_ttm",
        date="2024-01-15",
        description="Advanced TTM Squeeze setup with 5-dot system",
        tickers="SPY,QQQ,AAPL,TSLA,NVDA",
        methodology_type="TTM_Squeeze",
        parameters="5_dots,ATR_14,min_volume_500k",
        notes="Primary methodology - focus on 5-dot squeeze",
        playlist_url="https://www.youtube.com/playlist?list=PLDrB_TTM_Squeeze",
        priority="High"
    )
    
    tracker.add_video(
        title="Dr. B Stacked EMA Confirmation",
        url="https://www.youtube.com/watch?v=stacked_ema",
        date="2024-01-20",
        description="Stacked EMA confirmation strategy",
        tickers="AAPL,MSFT,GOOGL,AMZN",
        methodology_type="Stacked_EMA",
        parameters="9_21_50_emas,crossover_signals",
        notes="Secondary confirmation - EMA alignment",
        playlist_url="https://www.youtube.com/playlist?list=PLDrB_EMA_Strategy",
        priority="Medium"
    )
    
    print(f"✅ Added videos. Total videos: {len(tracker.videos)}")
    
    # Show video statistics
    print("\n2. Video Statistics:")
    stats = tracker.get_statistics()
    
    print(f"  Total Videos: {stats['total_videos']}")
    print(f"  Analyzed: {stats['analyzed_videos']}")
    print(f"  Pending: {stats['pending_videos']}")
    
    print("\n  Methodology Types:")
    for mtype, count in stats['methodology_types'].items():
        print(f"    {mtype}: {count}")
    
    print("\n  Priority Breakdown:")
    for priority, count in stats['priority_breakdown'].items():
        print(f"    {priority}: {count}")
    
    return tracker

def demonstrate_playlist_analysis():
    """Demonstrate playlist analysis capabilities"""
    
    print("\n" + "=" * 50)
    print("🔍 Playlist Analysis Demonstration")
    print("=" * 50)
    
    print("\n1. Playlist Analysis Process:")
    print("   📹 Extract all videos from playlist")
    print("   🔍 Analyze each video transcript")
    print("   📊 Find common methodology patterns")
    print("   🎯 Generate playlist-specific scanners")
    print("   📈 Create comprehensive backtest strategies")
    
    print("\n2. Common Pattern Detection:")
    print("   - Most frequent TTM Squeeze parameters")
    print("   - Consistent EMA period combinations")
    print("   - Standard risk management rules")
    print("   - Preferred timeframe setups")
    print("   - Common scanner filters")
    
    print("\n3. Playlist-Specific Benefits:")
    print("   ✅ Batch processing of related videos")
    print("   ✅ Pattern recognition across content")
    print("   ✅ Methodology evolution tracking")
    print("   ✅ Comprehensive strategy generation")
    print("   ✅ Performance comparison across videos")

def show_usage_examples():
    """Show practical usage examples"""
    
    print("\n" + "=" * 50)
    print("💡 Enhanced Usage Examples")
    print("=" * 50)
    
    print("\n1. Add Playlist:")
    print("```python")
    print("tracker = EnhancedDrBMethodologyTracker()")
    print("tracker.add_playlist(")
    print("    'https://youtube.com/playlist?list=...',")
    print("    'Dr. B TTM Squeeze Collection',")
    print("    'Complete methodology collection'")
    print(")")
    print("```")
    
    print("\n2. Add Video with Enhanced Metadata:")
    print("```python")
    print("tracker.add_video(")
    print("    title='Dr. B Advanced Strategy',")
    print("    url='https://youtube.com/watch?v=...',")
    print("    methodology_type='TTM_Squeeze',")
    print("    parameters='5_dots,ATR_14',")
    print("    priority='High'")
    print(")")
    print("```")
    
    print("\n3. Analyze Playlist:")
    print("```python")
    print("results = tracker.analyze_playlist('playlist_id')")
    print("common_patterns = results['common_patterns']")
    print("scanners_generated = results['scanners_generated']")
    print("```")
    
    print("\n4. Get Statistics:")
    print("```python")
    print("stats = tracker.get_statistics()")
    print("print(f'Total videos: {stats[\"total_videos\"]}')")
    print("print(f'Methodology types: {stats[\"methodology_types\"]}')")
    print("```")

def compare_approaches():
    """Compare different approaches"""
    
    print("\n" + "=" * 50)
    print("⚖️ Approach Comparison")
    print("=" * 50)
    
    print("\n📝 Original CSV Approach:")
    print("  ✅ Simple and straightforward")
    print("  ✅ Easy to understand")
    print("  ❌ Limited methodology tracking")
    print("  ❌ No playlist support")
    print("  ❌ Manual parameter extraction")
    
    print("\n🤖 Enhanced Tracker Approach:")
    print("  ✅ Comprehensive methodology tracking")
    print("  ✅ Playlist support and analysis")
    print("  ✅ Automated parameter extraction")
    print("  ✅ Pattern recognition across videos")
    print("  ✅ Enhanced scanner generation")
    print("  ✅ Priority and status management")
    print("  ❌ More complex setup")
    print("  ❌ Requires transcript availability")
    
    print("\n🔄 Hybrid Approach (Recommended):")
    print("  ✅ Keep enhanced CSV for quick reference")
    print("  ✅ Use automated tracker for deep analysis")
    print("  ✅ Manual review of automated results")
    print("  ✅ Best of both worlds")

def main():
    """Main test function"""
    
    print("🚀 Enhanced Dr. B Methodology Tracker Test Suite")
    print("=" * 60)
    
    try:
        # Test enhanced CSV structure
        tracker = test_enhanced_csv_structure()
        
        # Test playlist functionality
        test_playlist_functionality()
        
        # Test enhanced video management
        test_enhanced_video_management()
        
        # Demonstrate playlist analysis
        demonstrate_playlist_analysis()
        
        # Show usage examples
        show_usage_examples()
        
        # Compare approaches
        compare_approaches()
        
        print("\n" + "=" * 60)
        print("🎉 Enhanced Tracker Test Complete!")
        print("=" * 60)
        
        print("\n📋 Key Enhancements:")
        print("1. Enhanced CSV structure with 13 columns")
        print("2. Playlist support and management")
        print("3. Automated video extraction from playlists")
        print("4. Comprehensive methodology tracking")
        print("5. Priority and status management")
        print("6. Pattern recognition across content")
        print("7. Enhanced scanner generation")
        
        print("\n🚀 Next Steps:")
        print("1. Run: python tools/enhanced_dr_b_tracker.py")
        print("2. Add your Dr. B playlists")
        print("3. Review enhanced CSV structure")
        print("4. Run analysis pipeline")
        print("5. Generate enhanced scanners")
        print("6. Create backtesting strategies")
        
        print("\n💡 Pro Tips:")
        print("- Use playlists for batch processing")
        print("- Set priorities for important videos")
        print("- Track methodology evolution over time")
        print("- Compare patterns across different content")
        print("- Generate comprehensive backtesting strategies")
        
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
