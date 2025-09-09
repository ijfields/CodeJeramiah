#!/usr/bin/env python3
"""
Update Dr. B Playlist with All 20 Videos

This script updates the enhanced CSV to include all 20 videos from the Dr. B playlist
instead of just the placeholder videos.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.enhanced_dr_b_tracker import EnhancedDrBMethodologyTracker
from tools.youtube_playlist_extractor import YouTubePlaylistExtractor

def update_dr_b_playlist():
    """Update the Dr. B playlist with all 20 videos"""
    
    print("🎯 Updating Dr. B Playlist with All 20 Videos")
    print("=" * 60)
    
    # Initialize tracker
    tracker = EnhancedDrBMethodologyTracker()
    
    # The Dr. B playlist URL
    playlist_url = "https://www.youtube.com/watch?v=Y97GBPT94yI&list=PLZ4Dt2t2aBMdcT91tGlMw_VKZMahsrg5l"
    playlist_id = "PLZ4Dt2t2aBMdcT91tGlMw_VKZMahsrg5l"
    
    print(f"📹 Playlist URL: {playlist_url}")
    print(f"🔍 Playlist ID: {playlist_id}")
    
    # Get all 20 videos from the playlist
    print("\n📹 Extracting all videos from playlist...")
    extractor = YouTubePlaylistExtractor()
    videos = extractor.get_playlist_videos_with_api(playlist_id)
    
    print(f"✅ Found {len(videos)} videos in playlist")
    
    # Remove existing placeholder videos for this playlist
    print("\n🧹 Removing existing placeholder videos...")
    existing_videos = [v for v in tracker.videos if v.get("playlist_url", "").endswith(playlist_id)]
    for video in existing_videos:
        tracker.videos.remove(video)
        print(f"  Removed: {video.get('title', 'Unknown')}")
    
    # Add all 20 videos to the tracker
    print(f"\n📝 Adding all {len(videos)} videos to tracker...")
    for video in videos:
        tracker.add_video_from_playlist(video, playlist_id)
    
    # Save the updated CSV
    tracker.save_videos()
    
    # Show updated statistics
    print("\n📊 Updated Tracker Statistics:")
    stats = tracker.get_statistics()
    print(f"  Total Videos: {stats['total_videos']}")
    print(f"  Total Playlists: {stats['total_playlists']}")
    print(f"  Pending Videos: {stats['pending_videos']}")
    
    # Show videos from this specific playlist
    playlist_videos = [v for v in tracker.videos if v.get("playlist_url", "").endswith(playlist_id)]
    print(f"\n📋 Videos from Dr. B Playlist ({len(playlist_videos)} videos):")
    
    for i, video in enumerate(playlist_videos[:10], 1):
        print(f"  {i:2d}. {video.get('title', 'Unknown')}")
    
    if len(playlist_videos) > 10:
        print(f"  ... and {len(playlist_videos) - 10} more videos")
    
    print(f"\n✅ Successfully updated Dr. B playlist with all {len(videos)} videos!")
    print(f"📁 Updated CSV: {tracker.videos_csv}")
    
    return tracker

def show_next_steps():
    """Show next steps for the user"""
    
    print("\n🚀 Next Steps:")
    print("=" * 40)
    print("1. 📊 Review the updated CSV:")
    print("   cat examples/dr\ b/enhanced_list.csv")
    print()
    print("2. 🔍 Run analysis on all videos:")
    print("   python tools/enhanced_dr_b_tracker.py")
    print()
    print("3. 📈 Generate scanners for all 20 videos:")
    print("   python tools/analyze_playlist.py")
    print()
    print("4. 🧪 Test generated strategies:")
    print("   ls examples/dr\ b/scanners/")
    print()
    print("5. 📋 Monitor progress:")
    print("   python tools/add_playlist_guide.py")

def main():
    """Main function"""
    
    print("🎯 Dr. B Playlist Update Tool")
    print("=" * 60)
    
    try:
        # Update the playlist
        tracker = update_dr_b_playlist()
        
        # Show next steps
        show_next_steps()
        
        print("\n" + "=" * 60)
        print("🎉 Dr. B Playlist Successfully Updated!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error updating playlist: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
