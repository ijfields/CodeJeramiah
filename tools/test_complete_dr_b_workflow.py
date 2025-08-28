#!/usr/bin/env python3
"""
Test Complete Dr. B Workflow

Demonstrates the complete workflow from video list to transcript extraction.
"""
from final_dr_b_tracker import FinalDrBTracker

def test_complete_workflow():
    """Test the complete Dr. B video processing workflow"""
    print("Dr. B Video Processing - Complete Workflow Test")
    print("=" * 60)
    
    # Initialize tracker
    tracker = FinalDrBTracker()
    
    # Show current statistics
    stats = tracker.get_statistics()
    print(f"\nCurrent Status:")
    print(f"Total Videos: {stats['total_videos']}")
    print(f"Videos with Transcripts: {stats['videos_with_transcripts']}")
    print(f"Pending Videos: {stats['pending_videos']}")
    
    # List current videos
    print(f"\nCurrent Videos:")
    print("-" * 40)
    for i, video in enumerate(tracker.videos, 1):
        name = video.get('video_name', 'Unknown')[:50]
        status = video.get('status', 'Unknown')
        has_transcript = "Yes" if video.get('transcript_available') else "No"
        print(f"{i:2d}. {name}")
        print(f"    Status: {status} | Transcript: {has_transcript}")
    
    # Show methodology breakdown
    print(f"\nMethodology Types:")
    print("-" * 20)
    for method, count in stats['methodology_types'].items():
        print(f"{method}: {count}")
    
    # Show transcript examples
    print(f"\nTranscript Examples:")
    print("-" * 20)
    
    for video in tracker.videos:
        if video.get('transcript_available'):
            video_name = video.get('video_name', 'Unknown')
            transcript_path = video.get('transcript_path', '')
            
            if transcript_path:
                try:
                    from pathlib import Path
                    transcript_file = Path(transcript_path)
                    if transcript_file.exists():
                        transcript = transcript_file.read_text(encoding='utf-8')
                        print(f"\n{video_name}:")
                        print(f"Length: {len(transcript)} chars")
                        print(f"Preview: {transcript[:150]}...")
                        print("-" * 30)
                        break  # Show just first example
                except Exception as e:
                    print(f"Error reading {video_name}: {e}")
    
    # Show key capabilities
    print(f"\nKey Capabilities:")
    print("-" * 20)
    print("+ Video metadata extraction from YouTube URLs")
    print("+ Automatic transcript extraction using yt-dlp")
    print("+ VTT to text conversion")
    print("+ CSV tracking with full video details")
    print("+ Batch processing of multiple videos")
    print("+ Integration with existing Dr. B methodology")
    
    print(f"\nFiles:")
    print(f"- Input: examples/dr b/video_list.csv")
    print(f"- Output: examples/dr b/final_videos.csv") 
    print(f"- Transcripts: examples/dr b/transcripts/")
    
    print(f"\nWorkflow Complete!")

if __name__ == "__main__":
    test_complete_workflow()