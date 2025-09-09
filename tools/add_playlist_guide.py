#!/usr/bin/env python3
"""
Guide: How to Add Playlist Links to Your Enhanced CSV

This script shows you exactly where and how to add playlist links
to your Dr. B methodology tracking system.
"""

import csv
from pathlib import Path

def show_playlist_addition_methods():
    """Show different ways to add playlist links"""
    
    print("🎯 How to Add Playlist Links to Your Dr. B Tracker")
    print("=" * 60)
    
    print("\n📋 **Method 1: Direct CSV Entry (Manual)**")
    print("-" * 40)
    print("You can add playlist links directly to your CSV file:")
    print("File: examples/dr b/enhanced_list.csv")
    print()
    print("Add a new row with your playlist link in the 'playlist_url' column:")
    print()
    print("Example row to add:")
    print("title,link,date,description,tickers,status,methodology_type,parameters,notes,playlist_url,video_id,analysis_date,priority")
    print('"Your Playlist Name","https://youtube.com/watch?v=VIDEO_ID","2024-01-01","Your description","","Pending","Unknown","","Your notes","https://www.youtube.com/playlist?list=YOUR_PLAYLIST_ID","","","Medium"')
    
    print("\n📋 **Method 2: Using the Enhanced Tracker (Recommended)**")
    print("-" * 40)
    print("Use the automated tracker to add playlists:")
    print()
    print("```python")
    print("from tools.enhanced_dr_b_tracker import EnhancedDrBMethodologyTracker")
    print()
    print("# Initialize tracker")
    print("tracker = EnhancedDrBMethodologyTracker()")
    print()
    print("# Add your playlist")
    print('tracker.add_playlist(')
    print('    "https://www.youtube.com/watch?v=4nuk14X9PxE&list=PLZ4Dt2t2aBMdH6DSu_5_GyKaat7eNGmf3",')
    print('    "Dr. B Trading Strategy Collection",')
    print('    "Collection of Dr. B\'s trading strategies and methodologies"')
    print(')')
    print("```")
    
    print("\n📋 **Method 3: Quick Script (Easiest)**")
    print("-" * 40)
    print("Run this command to add your playlist:")
    print()
    print("```bash")
    print("python tools/test_playlist_addition.py")
    print("```")
    
    print("\n📋 **Method 4: Batch Add Multiple Playlists**")
    print("-" * 40)
    print("Create a text file with multiple playlist URLs and add them all at once:")
    print()
    print("File: examples/dr b/playlists_to_add.txt")
    print("https://www.youtube.com/playlist?list=PLAYLIST_ID_1")
    print("https://www.youtube.com/playlist?list=PLAYLIST_ID_2")
    print("https://www.youtube.com/playlist?list=PLAYLIST_ID_3")
    
    print("\n🎯 **Your Current Playlist Status**")
    print("-" * 40)
    
    # Check current CSV
    csv_path = Path("examples/dr b/enhanced_list.csv")
    if csv_path.exists():
        with open(csv_path, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            playlists = set()
            videos = 0
            
            for row in reader:
                videos += 1
                if row.get('playlist_url'):
                    playlists.add(row['playlist_url'])
            
            print(f"✅ Current videos in tracker: {videos}")
            print(f"✅ Current playlists tracked: {len(playlists)}")
            
            if playlists:
                print("\n📋 Your current playlists:")
                for i, playlist in enumerate(playlists, 1):
                    print(f"  {i}. {playlist}")
    
    print("\n🚀 **Next Steps**")
    print("-" * 40)
    print("1. Choose your preferred method above")
    print("2. Add your playlist link")
    print("3. Run analysis: python tools/enhanced_dr_b_tracker.py")
    print("4. Review generated scanners and backtests")

def create_playlist_template():
    """Create a template for adding playlists"""
    
    print("\n📝 **Playlist Addition Template**")
    print("-" * 40)
    
    template = """# Dr. B Playlist Addition Template

## Add your playlist URLs here:

# Method 1: Single playlist
PLAYLIST_URL="https://www.youtube.com/watch?v=4nuk14X9PxE&list=PLZ4Dt2t2aBMdH6DSu_5_GyKaat7eNGmf3"
PLAYLIST_NAME="Dr. B Trading Strategy Collection"
PLAYLIST_DESCRIPTION="Collection of Dr. B's trading strategies and methodologies"

# Method 2: Multiple playlists (one per line)
PLAYLISTS_TO_ADD=(
    "https://www.youtube.com/playlist?list=PLAYLIST_ID_1"
    "https://www.youtube.com/playlist?list=PLAYLIST_ID_2"
    "https://www.youtube.com/playlist?list=PLAYLIST_ID_3"
)

## Instructions:
# 1. Replace the URLs above with your actual playlist URLs
# 2. Run: python tools/add_playlists.py
# 3. Check: examples/dr b/enhanced_list.csv
"""
    
    # Save template
    template_path = Path("examples/dr b/playlist_template.txt")
    template_path.write_text(template, encoding='utf-8')
    print(f"✅ Template created: {template_path}")
    print("📝 Edit this file with your playlist URLs")

if __name__ == "__main__":
    show_playlist_addition_methods()
    create_playlist_template()
    
    print("\n" + "=" * 60)
    print("🎉 Ready to add your playlists!")
    print("=" * 60)
