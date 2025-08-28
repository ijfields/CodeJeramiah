#!/usr/bin/env python3
"""
Batch Video Adder

Add multiple videos to the Dr. B tracker from a list or file.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.final_dr_b_tracker import FinalDrBTracker

def add_videos_from_list():
    """Add videos from a predefined list"""
    print("📹 Batch Video Addition")
    print("=" * 50)
    
    tracker = FinalDrBTracker()
    
    # Example Dr. B videos (you can modify this list)
    videos_to_add = [
        {
            "url": "https://www.youtube.com/watch?v=S1B86tuxSyw",
            "description": "TTM Squeeze scanner setup and methodology",
            "tickers": "SPY,QQQ,AAPL,TSLA",
            "methodology_type": "TTM_Squeeze",
            "notes": "Primary Dr. B methodology video",
            "priority": "High"
        },
        {
            "url": "https://www.youtube.com/watch?v=sbX2Li3SS6E",
            "description": "20k Profits Using Custom Scan",
            "tickers": "TEAM,SQ",
            "methodology_type": "Custom_Scan",
            "notes": "Custom scan methodology with examples",
            "priority": "Medium"
        }
        # Add more videos here as needed
    ]
    
    print(f"Found {len(videos_to_add)} videos to add")
    
    for i, video_data in enumerate(videos_to_add, 1):
        print(f"\n[{i}/{len(videos_to_add)}] Adding: {video_data['url']}")
        
        tracker.add_video(
            url=video_data["url"],
            description=video_data.get("description", ""),
            tickers=video_data.get("tickers", ""),
            methodology_type=video_data.get("methodology_type", "Unknown"),
            notes=video_data.get("notes", ""),
            priority=video_data.get("priority", "Medium")
        )
    
    print(f"\n✅ Batch addition complete!")
    stats = tracker.get_statistics()
    print(f"Total videos: {stats['total_videos']}")

def add_videos_from_file():
    """Add videos from a CSV file"""
    print("📹 Add Videos from File")
    print("=" * 50)
    
    file_path = input("Enter CSV file path (or press Enter for default): ").strip()
    if not file_path:
        file_path = "examples/dr b/video_list.csv"
    
    if not Path(file_path).exists():
        print(f"❌ File not found: {file_path}")
        print("Create a CSV file with columns: url,description,tickers,methodology_type,notes,priority")
        return
    
    tracker = FinalDrBTracker()
    
    import csv
    with open(file_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        videos = list(reader)
    
    print(f"Found {len(videos)} videos in file")
    
    for i, video_data in enumerate(videos, 1):
        print(f"\n[{i}/{len(videos)}] Adding: {video_data.get('url', 'Unknown URL')}")
        
        tracker.add_video(
            url=video_data.get("url", ""),
            description=video_data.get("description", ""),
            tickers=video_data.get("tickers", ""),
            methodology_type=video_data.get("methodology_type", "Unknown"),
            notes=video_data.get("notes", ""),
            priority=video_data.get("priority", "Medium")
        )
    
    print(f"\n✅ File import complete!")
    stats = tracker.get_statistics()
    print(f"Total videos: {stats['total_videos']}")

def create_sample_csv():
    """Create a sample CSV file for batch import"""
    sample_data = [
        {
            "url": "https://www.youtube.com/watch?v=S1B86tuxSyw",
            "description": "TTM Squeeze scanner setup and methodology",
            "tickers": "SPY,QQQ,AAPL,TSLA",
            "methodology_type": "TTM_Squeeze",
            "notes": "Primary Dr. B methodology video",
            "priority": "High"
        },
        {
            "url": "https://www.youtube.com/watch?v=sbX2Li3SS6E",
            "description": "20k Profits Using Custom Scan",
            "tickers": "TEAM,SQ",
            "methodology_type": "Custom_Scan",
            "notes": "Custom scan methodology with examples",
            "priority": "Medium"
        }
    ]
    
    file_path = "examples/dr b/video_list.csv"
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    
    import csv
    with open(file_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ["url", "description", "tickers", "methodology_type", "notes", "priority"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sample_data)
    
    print(f"✅ Sample CSV created: {file_path}")
    print("Edit this file to add your own videos, then use option 2 to import them.")

def main():
    """Main menu for batch operations"""
    while True:
        print("\n📹 Batch Video Operations")
        print("=" * 50)
        print("1. Add videos from predefined list")
        print("2. Add videos from CSV file")
        print("3. Create sample CSV file")
        print("4. Show current statistics")
        print("5. Exit")
        
        choice = input("\nSelect option (1-5): ").strip()
        
        if choice == "1":
            add_videos_from_list()
        elif choice == "2":
            add_videos_from_file()
        elif choice == "3":
            create_sample_csv()
        elif choice == "4":
            tracker = FinalDrBTracker()
            stats = tracker.get_statistics()
            print(f"\n📊 Current Statistics:")
            print(f"Total Videos: {stats['total_videos']}")
            print(f"Videos with Transcripts: {stats['videos_with_transcripts']}")
            print(f"Pending Videos: {stats['pending_videos']}")
        elif choice == "5":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please select 1-5.")

if __name__ == "__main__":
    main()
