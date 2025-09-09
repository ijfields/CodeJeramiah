#!/usr/bin/env python3
"""
Simple Playlist Addition Tool

This script makes it easy to add playlist links to your Dr. B methodology tracker.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.enhanced_dr_b_tracker import EnhancedDrBMethodologyTracker

def add_playlist_interactive():
    """Interactive playlist addition"""
    
    print("🎯 Add Playlist to Dr. B Tracker")
    print("=" * 40)
    
    # Initialize tracker
    tracker = EnhancedDrBMethodologyTracker()
    
    # Get playlist URL from user
    print("\n📹 Enter your playlist URL:")
    print("Example: https://www.youtube.com/watch?v=4nuk14X9PxE&list=PLZ4Dt2t2aBMdH6DSu_5_GyKaat7eNGmf3")
    playlist_url = input("Playlist URL: ").strip()
    
    if not playlist_url:
        print("❌ No URL provided. Exiting.")
        return
    
    # Get playlist name
    print("\n📝 Enter a name for this playlist:")
    print("Example: Dr. B TTM Squeeze Collection")
    playlist_name = input("Playlist Name: ").strip()
    
    if not playlist_name:
        playlist_name = "Dr. B Playlist"
    
    # Get description
    print("\n📄 Enter a description (optional):")
    print("Example: Collection of Dr. B's TTM Squeeze strategies")
    description = input("Description: ").strip()
    
    if not description:
        description = "Dr. B trading methodology collection"
    
    # Add the playlist
    print(f"\n🔄 Adding playlist: {playlist_name}")
    tracker.add_playlist(playlist_url, playlist_name, description)
    
    # Show results
    print("\n✅ Playlist added successfully!")
    
    # Show current status
    stats = tracker.get_statistics()
    print(f"\n📊 Current Tracker Status:")
    print(f"  Total Videos: {stats['total_videos']}")
    print(f"  Total Playlists: {stats['total_playlists']}")
    print(f"  Pending Videos: {stats['pending_videos']}")

def add_playlist_from_template():
    """Add playlist using the template file"""
    
    template_path = Path("examples/dr b/playlist_template.txt")
    
    if not template_path.exists():
        print("❌ Template file not found. Run the guide first:")
        print("python tools/add_playlist_guide.py")
        return
    
    print("📝 Reading playlist template...")
    print(f"Template file: {template_path}")
    print("\nPlease edit the template file with your playlist URLs, then run this script again.")
    print("Or use the interactive mode: python tools/add_playlists.py --interactive")

def main():
    """Main function"""
    
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        add_playlist_interactive()
    else:
        print("🎯 Dr. B Playlist Addition Tool")
        print("=" * 40)
        print("\nChoose an option:")
        print("1. Interactive mode (recommended)")
        print("2. Use template file")
        print()
        
        choice = input("Enter choice (1 or 2): ").strip()
        
        if choice == "1":
            add_playlist_interactive()
        elif choice == "2":
            add_playlist_from_template()
        else:
            print("❌ Invalid choice. Using interactive mode.")
            add_playlist_interactive()

if __name__ == "__main__":
    main()
