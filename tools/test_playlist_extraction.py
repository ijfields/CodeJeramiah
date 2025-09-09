#!/usr/bin/env python3
"""
Test playlist ID extraction with the user's specific URL
"""

import sys
from pathlib import Path

# Add the parent directory to the path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.enhanced_dr_b_tracker import EnhancedDrBMethodologyTracker

def test_playlist_extraction():
    """Test extracting playlist ID from the user's URL"""
    
    print("🔍 Testing Playlist ID Extraction")
    print("=" * 40)
    
    # Initialize tracker
    tracker = EnhancedDrBMethodologyTracker()
    
    # The user's playlist URL
    playlist_url = "https://www.youtube.com/watch?v=4nuk14X9PxE&list=PLZ4Dt2t2aBMdH6DSu_5_GyKaat7eNGmf3"
    
    print(f"📹 URL: {playlist_url}")
    
    # Extract playlist ID
    playlist_id = tracker.extract_playlist_id(playlist_url)
    print(f"🔍 Extracted Playlist ID: {playlist_id}")
    
    # Extract video ID
    video_id = tracker.extract_video_id(playlist_url)
    print(f"🎥 Extracted Video ID: {video_id}")
    
    if playlist_id:
        print("✅ Playlist ID extraction successful!")
    else:
        print("❌ Playlist ID extraction failed!")
    
    return playlist_id, video_id

if __name__ == "__main__":
    test_playlist_extraction()
