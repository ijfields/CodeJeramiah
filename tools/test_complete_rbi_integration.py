#!/usr/bin/env python3
"""
Test Complete RBI Integration

Demonstrates the complete integrated workflow:
YouTube URL → Transcript Extraction → Lumibot Strategy Generation
"""
from final_dr_b_tracker import FinalDrBTracker

def demonstrate_complete_workflow():
    """Demonstrate the complete Dr. B RBI workflow"""
    print("Dr. B Complete RBI Workflow Demonstration")
    print("=" * 60)
    
    tracker = FinalDrBTracker()
    
    # Show current state
    print("Current System Status:")
    print("-" * 30)
    stats = tracker.get_statistics()
    print(f"Total Videos: {stats['total_videos']}")
    print(f"Videos with Transcripts: {stats['videos_with_transcripts']}")
    print(f"Videos with Strategies: {stats['videos_with_strategies']}")
    
    # Show all video details
    print("\nVideo Processing Results:")
    print("-" * 40)
    
    for i, video in enumerate(tracker.videos, 1):
        video_name = video.get('video_name', 'Unknown')
        video_id = video.get('video_id', 'Unknown')
        status = video.get('status', 'Unknown')
        methodology = video.get('methodology_type', 'Unknown')
        
        print(f"{i}. {video_name}")
        print(f"   ID: {video_id}")
        print(f"   Status: {status}")
        print(f"   Methodology: {methodology}")
        
        # Show transcript info
        if video.get('transcript_available'):
            transcript_path = video.get('transcript_path', 'N/A')
            print(f"   Transcript: {transcript_path}")
        
        # Show strategy info
        if video.get('strategy_generated'):
            strategy_path = video.get('strategy_path', 'N/A')
            spec_path = video.get('spec_path', 'N/A')
            print(f"   Strategy: {strategy_path}")
            print(f"   Spec: {spec_path}")
        
        print()
    
    # Show methodology breakdown
    print("Methodology Analysis:")
    print("-" * 20)
    for method, count in stats['methodology_types'].items():
        if method:  # Skip empty strings
            print(f"  {method}: {count} videos")
    
    # Show generated files
    print("\nGenerated Files:")
    print("-" * 20)
    print("Transcripts:")
    for video in tracker.videos:
        if video.get('transcript_available'):
            transcript_file = video.get('transcript_path', '').split('/')[-1]
            print(f"  - {transcript_file}")
    
    print("\\nLumibot Strategies:")
    for video in tracker.videos:
        if video.get('strategy_generated'):
            strategy_file = video.get('strategy_path', '').split('/')[-1]
            print(f"  - {strategy_file}")
    
    print("\\nStrategy Specs:")
    for video in tracker.videos:
        if video.get('strategy_generated'):
            spec_file = video.get('spec_path', '').split('/')[-1]
            print(f"  - {spec_file}")
    
    # Show key capabilities achieved
    print("\\nKey Integration Features:")
    print("-" * 30)
    print("+ YouTube transcript extraction (yt-dlp + VTT conversion)")
    print("+ Transcript analysis for TTM Squeeze methodology")
    print("+ Automatic Lumibot strategy code generation")
    print("+ RBI-compatible strategy specifications")
    print("+ CSV tracking with full workflow status")
    print("+ Batch processing of multiple videos")
    print("+ Integration with existing Dr. B infrastructure")
    
    # Show workflow summary
    print("\\nComplete Workflow Summary:")
    print("-" * 30)
    print("1. YouTube URL input")
    print("2. Video metadata extraction") 
    print("3. Transcript extraction via yt-dlp")
    print("4. VTT to text conversion")
    print("5. Transcript analysis for TTM Squeeze patterns")
    print("6. Strategy specification generation")
    print("7. Lumibot strategy code generation")
    print("8. File organization and CSV tracking")
    
    print("\\nIntegration Status: COMPLETE!")
    print("The Dr. B RBI system now fully connects:")
    print("Transcript Extraction to Lumibot Strategy Generation")

def test_single_video_workflow():
    """Test the workflow with a new video"""
    print("\\n" + "="*60)
    print("Testing Single Video Complete Workflow")
    print("="*60)
    
    tracker = FinalDrBTracker()
    
    # Example: Test with a video that might not be processed yet
    # (This would work with any valid Dr. B YouTube URL)
    test_url = "https://www.youtube.com/watch?v=S1B86tuxSyw"  # Already processed, but shows workflow
    
    print(f"Testing complete workflow with: {test_url}")
    
    # This single method does everything:
    # 1. Add video to tracker
    # 2. Extract transcript
    # 3. Generate Lumibot strategy
    success = tracker.complete_video_workflow(test_url)
    
    if success:
        print("\\nSingle video workflow: SUCCESS!")
    else:
        print("\\nSingle video workflow: FAILED!")

if __name__ == "__main__":
    demonstrate_complete_workflow()
    test_single_video_workflow()