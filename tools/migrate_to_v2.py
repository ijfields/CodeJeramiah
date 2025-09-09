#!/usr/bin/env python3
"""
Migration Script: Enhanced Dr. B Tracker V1 to V2

This script migrates the existing enhanced_list.csv to the new v2 format
that includes video names and dates for better backtesting.
"""

import csv
import sys
from pathlib import Path
from typing import Dict, List, Any

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.youtube_transcript_library import YouTubeTranscriptLibrary

def migrate_csv_to_v2():
    """Migrate the existing enhanced_list.csv to v2 format"""
    
    # File paths
    old_csv = Path("examples/dr b/enhanced_list.csv")
    new_csv = Path("examples/dr b/enhanced_list_v2.csv")
    
    if not old_csv.exists():
        print("❌ Old CSV file not found. Nothing to migrate.")
        return
    
    print("🔄 Migrating CSV to V2 format...")
    
    # Initialize transcript library
    transcript_library = YouTubeTranscriptLibrary()
    
    # Read old CSV
    old_videos = []
    with open(old_csv, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            old_videos.append(row)
    
    print(f"📊 Found {len(old_videos)} videos to migrate")
    
    # New CSV structure
    new_fieldnames = [
        "title", "video_name", "link", "date", "description", "tickers", "status",
        "methodology_type", "parameters", "notes", "playlist_url",
        "video_id", "analysis_date", "priority", "episode_number", 
        "transcript_available", "date_from_transcript"
    ]
    
    # Migrate videos
    new_videos = []
    for i, old_video in enumerate(old_videos, 1):
        print(f"[{i}/{len(old_videos)}] Migrating: {old_video.get('title', 'Unknown')}")
        
        # Extract video ID
        video_id = old_video.get("video_id", "")
        if not video_id:
            print(f"  ⚠️  No video ID found, skipping")
            continue
        
        # Get video metadata
        metadata = transcript_library.extract_video_metadata(video_id)
        
        # Create new video entry
        new_video = {
            "title": old_video.get("title", "Unknown"),
            "video_name": metadata.get("title", old_video.get("title", "Unknown")),
            "link": old_video.get("link", ""),
            "date": old_video.get("date", "") or metadata.get("upload_date", ""),
            "description": old_video.get("description", ""),
            "tickers": old_video.get("tickers", ""),
            "status": old_video.get("status", "Pending"),
            "methodology_type": old_video.get("methodology_type", "Unknown"),
            "parameters": old_video.get("parameters", ""),
            "notes": old_video.get("notes", ""),
            "playlist_url": old_video.get("playlist_url", ""),
            "video_id": video_id,
            "analysis_date": old_video.get("analysis_date", ""),
            "priority": old_video.get("priority", "Medium"),
            "episode_number": old_video.get("episode_number", 0),
            "transcript_available": old_video.get("transcript_available", False),
            "date_from_transcript": old_video.get("date_from_transcript", "")
        }
        
        # Try to extract date from transcript if available
        if not new_video["date_from_transcript"] and new_video["transcript_available"]:
            transcript_path = Path(f"examples/dr b/transcripts/{video_id}.txt")
            if transcript_path.exists():
                transcript = transcript_path.read_text(encoding='utf-8')
                date_from_transcript = transcript_library.extract_date_from_transcript(transcript)
                if date_from_transcript:
                    new_video["date_from_transcript"] = date_from_transcript
                    print(f"  📅 Found date in transcript: {date_from_transcript}")
        
        new_videos.append(new_video)
        
        # Show progress
        if metadata.get("title"):
            print(f"  ✅ Migrated: {metadata['title']}")
        else:
            print(f"  ✅ Migrated: {old_video.get('title', 'Unknown')}")
    
    # Write new CSV
    with open(new_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=new_fieldnames)
        writer.writeheader()
        writer.writerows(new_videos)
    
    print(f"\n✅ Migration complete!")
    print(f"📁 New file: {new_csv}")
    print(f"📊 Migrated {len(new_videos)} videos")
    
    # Show sample of new data
    print(f"\n📋 Sample of new data structure:")
    if new_videos:
        sample = new_videos[0]
        print(f"  Title: {sample['title']}")
        print(f"  Video Name: {sample['video_name']}")
        print(f"  Date: {sample['date']}")
        print(f"  Date from Transcript: {sample['date_from_transcript']}")
        print(f"  Episode Number: {sample['episode_number']}")
        print(f"  Transcript Available: {sample['transcript_available']}")

def test_real_transcript_extraction():
    """Test real transcript extraction with a few videos"""
    
    print("\n🧪 Testing Real Transcript Extraction")
    print("=" * 50)
    
    # Test with the original Dr. B video
    test_video_id = "S1B86tuxSyw"
    
    transcript_library = YouTubeTranscriptLibrary()
    
    print(f"📹 Testing with video ID: {test_video_id}")
    
    # Get transcript
    transcript = transcript_library.get_transcript(test_video_id, "Dr. B TTM Squeeze Setup")
    
    if transcript:
        print(f"✅ Successfully extracted transcript ({len(transcript)} characters)")
        
        # Extract date
        date = transcript_library.extract_date_from_transcript(transcript)
        if date:
            print(f"📅 Date found in transcript: {date}")
        
        # Get metadata
        metadata = transcript_library.extract_video_metadata(test_video_id)
        if metadata.get("title"):
            print(f"📺 Video title: {metadata['title']}")
        if metadata.get("upload_date"):
            print(f"📅 Upload date: {metadata['upload_date']}")
        
        # Save transcript for testing
        transcript_path = Path("examples/dr b/transcripts/test_transcript.txt")
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text(transcript, encoding='utf-8')
        print(f"💾 Saved transcript to: {transcript_path}")
        
    else:
        print("❌ Failed to extract transcript")

def main():
    """Main migration function"""
    print("🚀 Dr. B Methodology Tracker V1 to V2 Migration")
    print("=" * 60)
    
    # Test transcript extraction first
    test_real_transcript_extraction()
    
    # Migrate CSV
    migrate_csv_to_v2()
    
    print("\n🎉 Migration process complete!")
    print("\nNext steps:")
    print("1. Review the new enhanced_list_v2.csv file")
    print("2. Run the new tracker: python tools/enhanced_dr_b_tracker_v2.py")
    print("3. The new tracker will use real transcript extraction")

if __name__ == "__main__":
    main()
