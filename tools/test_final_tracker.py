#!/usr/bin/env python3
"""
Test Final Dr. B Tracker

A flexible test script for the final Dr. B tracker that allows testing different scenarios.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.final_dr_b_tracker import FinalDrBTracker

def test_add_video():
    """Test adding a video with user input"""
    print("🧪 Testing Video Addition")
    print("=" * 50)
    
    tracker = FinalDrBTracker()
    
    # Get video URL from user
    url = input("Enter YouTube URL: ").strip()
    if not url:
        print("❌ No URL provided")
        return
    
    # Get optional details
    description = input("Description (optional): ").strip()
    tickers = input("Tickers (optional): ").strip()
    methodology = input("Methodology type (optional): ").strip()
    notes = input("Notes (optional): ").strip()
    priority = input("Priority (High/Medium/Low, default: Medium): ").strip() or "Medium"
    
    # Add the video
    tracker.add_video(
        url=url,
        description=description,
        tickers=tickers,
        methodology_type=methodology or "Unknown",
        notes=notes,
        priority=priority
    )
    
    # Show results
    stats = tracker.get_statistics()
    print(f"\n📊 Updated Statistics:")
    print(f"Total Videos: {stats['total_videos']}")
    print(f"Videos with Transcripts: {stats['videos_with_transcripts']}")
    print(f"Pending Videos: {stats['pending_videos']}")
    
    tracker.list_videos()

def test_add_manual_transcript():
    """Test adding a manual transcript"""
    print("🧪 Testing Manual Transcript Addition")
    print("=" * 50)
    
    tracker = FinalDrBTracker()
    
    if not tracker.videos:
        print("❌ No videos in tracker. Add a video first.")
        return
    
    # List available videos
    print("Available videos:")
    for i, video in enumerate(tracker.videos, 1):
        print(f"{i}. {video.get('video_name', 'Unknown')} ({video.get('video_id', 'Unknown')})")
    
    # Get video selection
    try:
        selection = int(input("\nSelect video number: ")) - 1
        if 0 <= selection < len(tracker.videos):
            video = tracker.videos[selection]
            video_id = video.get('video_id')
            
            # Get transcript text
            print(f"\nEnter transcript for: {video.get('video_name')}")
            print("(Type 'END' on a new line when finished)")
            transcript_lines = []
            while True:
                line = input()
                if line.strip().upper() == 'END':
                    break
                transcript_lines.append(line)
            
            transcript_text = '\n'.join(transcript_lines)
            
            if transcript_text.strip():
                tracker.add_manual_transcript(video_id, transcript_text)
                print("✅ Transcript added successfully!")
            else:
                print("❌ No transcript text provided")
        else:
            print("❌ Invalid selection")
    except ValueError:
        print("❌ Invalid input")

def test_list_videos():
    """Test listing videos with filters"""
    print("🧪 Testing Video Listing")
    print("=" * 50)
    
    tracker = FinalDrBTracker()
    
    print("Filter options:")
    print("1. All videos")
    print("2. Pending videos")
    print("3. Videos with transcripts")
    print("4. High priority videos")
    
    choice = input("Select filter (1-4): ").strip()
    
    if choice == "1":
        tracker.list_videos()
    elif choice == "2":
        tracker.list_videos("Pending")
    elif choice == "3":
        videos_with_transcripts = [v for v in tracker.videos if v.get("transcript_available")]
        print(f"\n📋 Videos with Transcripts ({len(videos_with_transcripts)} total):")
        print("-" * 80)
        for i, video in enumerate(videos_with_transcripts, 1):
            print(f"{i:2d}. {video.get('video_name', 'Unknown')}")
            print(f"    ID: {video.get('video_id', 'Unknown')}")
            print(f"    Transcript: {video.get('transcript_path', 'Unknown')}")
            print()
    elif choice == "4":
        high_priority = [v for v in tracker.videos if v.get("priority") == "High"]
        print(f"\n📋 High Priority Videos ({len(high_priority)} total):")
        print("-" * 80)
        for i, video in enumerate(high_priority, 1):
            print(f"{i:2d}. {video.get('video_name', 'Unknown')}")
            print(f"    ID: {video.get('video_id', 'Unknown')}")
            print(f"    Date: {video.get('date', 'Unknown')}")
            print()
    else:
        print("❌ Invalid choice")

def show_statistics():
    """Show detailed statistics"""
    print("📊 Detailed Statistics")
    print("=" * 50)
    
    tracker = FinalDrBTracker()
    stats = tracker.get_statistics()
    
    print(f"Total Videos: {stats['total_videos']}")
    print(f"Videos with Transcripts: {stats['videos_with_transcripts']}")
    print(f"Pending Videos: {stats['pending_videos']}")
    
    print("\nMethodology Types:")
    for mtype, count in stats['methodology_types'].items():
        print(f"  {mtype}: {count}")
    
    print("\nPriority Breakdown:")
    for priority, count in stats['priority_breakdown'].items():
        print(f"  {priority}: {count}")

def main():
    """Main menu for testing different features"""
    while True:
        print("\n🎯 Final Dr. B Tracker Test Menu")
        print("=" * 50)
        print("1. Add a new video")
        print("2. Add manual transcript")
        print("3. List videos (with filters)")
        print("4. Show statistics")
        print("5. Exit")
        
        choice = input("\nSelect option (1-5): ").strip()
        
        if choice == "1":
            test_add_video()
        elif choice == "2":
            test_add_manual_transcript()
        elif choice == "3":
            test_list_videos()
        elif choice == "4":
            show_statistics()
        elif choice == "5":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please select 1-5.")

if __name__ == "__main__":
    main()
