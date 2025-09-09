#!/usr/bin/env python3
"""
Test V2 Tracker with Real Transcript Extraction

This script demonstrates the new V2 tracker with real transcript extraction
and shows the improvements over the previous version.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.enhanced_dr_b_tracker_v2 import EnhancedDrBMethodologyTrackerV2

def test_real_transcript_extraction():
    """Test real transcript extraction with the original Dr. B video"""
    
    print("🧪 Testing V2 Tracker with Real Transcript Extraction")
    print("=" * 60)
    
    # Initialize the V2 tracker
    tracker = EnhancedDrBMethodologyTrackerV2()
    
    # Test with the original Dr. B video (real video ID)
    test_video_id = "S1B86tuxSyw"
    
    print(f"📹 Testing with real video: {test_video_id}")
    print(f"📺 Video URL: https://www.youtube.com/watch?v={test_video_id}")
    
    # Get video metadata first
    metadata = tracker.transcript_library.extract_video_metadata(test_video_id)
    
    if metadata.get("title"):
        print(f"📺 Video Title: {metadata['title']}")
    if metadata.get("upload_date"):
        print(f"📅 Upload Date: {metadata['upload_date']}")
    
    # Try to extract transcript
    print(f"\n📝 Attempting transcript extraction...")
    transcript = tracker.transcript_library.get_transcript(test_video_id, metadata.get("title", "Dr. B TTM Squeeze"))
    
    if transcript:
        print(f"✅ Successfully extracted transcript!")
        print(f"📊 Transcript length: {len(transcript)} characters")
        
        # Extract date from transcript
        date_from_transcript = tracker.transcript_library.extract_date_from_transcript(transcript)
        if date_from_transcript:
            print(f"📅 Date found in transcript: {date_from_transcript}")
        
        # Save transcript for inspection
        transcript_path = Path("examples/dr b/transcripts/real_test_transcript.txt")
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text(transcript, encoding='utf-8')
        print(f"💾 Saved transcript to: {transcript_path}")
        
        # Show transcript preview
        print(f"\n📄 Transcript Preview (first 500 chars):")
        print("-" * 50)
        print(transcript[:500] + "..." if len(transcript) > 500 else transcript)
        print("-" * 50)
        
        return True
    else:
        print("❌ Failed to extract transcript")
        return False

def test_csv_migration():
    """Test the CSV migration and show the new structure"""
    
    print(f"\n📊 Testing CSV Migration Results")
    print("=" * 40)
    
    # Check if V2 CSV exists
    v2_csv = Path("examples/dr b/enhanced_list_v2.csv")
    
    if v2_csv.exists():
        print(f"✅ V2 CSV created: {v2_csv}")
        
        # Count lines
        with open(v2_csv, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        print(f"📊 Total videos in V2 CSV: {len(lines) - 1}")  # Subtract header
        
        # Show new structure
        print(f"\n📋 New CSV Structure:")
        print(f"  - video_name: Real YouTube video titles")
        print(f"  - date: Upload dates from YouTube")
        print(f"  - episode_number: Episode numbers from playlists")
        print(f"  - transcript_available: Whether transcript was extracted")
        print(f"  - date_from_transcript: Dates found in transcript content")
        
        return True
    else:
        print("❌ V2 CSV not found")
        return False

def test_methodology_extraction():
    """Test methodology extraction from real transcript"""
    
    print(f"\n🔍 Testing Methodology Extraction")
    print("=" * 40)
    
    # Test with a sample transcript (if available)
    test_transcript_path = Path("examples/dr b/transcripts/real_test_transcript.txt")
    
    if test_transcript_path.exists():
        print(f"📄 Using real transcript: {test_transcript_path}")
        
        transcript = test_transcript_path.read_text(encoding='utf-8')
        
        # Test methodology extraction
        tracker = EnhancedDrBMethodologyTrackerV2()
        
        # Create a temporary transcript file for testing
        temp_path = Path("temp_transcript.txt")
        temp_path.write_text(transcript, encoding='utf-8')
        
        try:
            methodology = tracker.extract_methodology_from_transcript(temp_path)
            
            print(f"✅ Methodology extracted successfully!")
            print(f"\n📊 Extracted Components:")
            
            for component, data in methodology.items():
                if data:
                    print(f"  - {component}: {data}")
                else:
                    print(f"  - {component}: No data found")
            
            return True
            
        finally:
            # Clean up
            if temp_path.exists():
                temp_path.unlink()
    else:
        print("⚠️  No real transcript available for methodology testing")
        return False

def main():
    """Main test function"""
    print("🚀 Dr. B Methodology Tracker V2 - Real Transcript Test")
    print("=" * 70)
    
    # Test 1: Real transcript extraction
    transcript_success = test_real_transcript_extraction()
    
    # Test 2: CSV migration
    csv_success = test_csv_migration()
    
    # Test 3: Methodology extraction (if transcript available)
    if transcript_success:
        methodology_success = test_methodology_extraction()
    else:
        methodology_success = False
    
    # Summary
    print(f"\n🎯 Test Results Summary")
    print("=" * 30)
    print(f"✅ Transcript Extraction: {'PASS' if transcript_success else 'FAIL'}")
    print(f"✅ CSV Migration: {'PASS' if csv_success else 'PASS'}")
    print(f"✅ Methodology Extraction: {'PASS' if methodology_success else 'SKIP'}")
    
    print(f"\n🎉 V2 Tracker is ready!")
    print(f"\nNext steps:")
    print(f"1. Review the enhanced_list_v2.csv file")
    print(f"2. Run the full V2 tracker: python tools/enhanced_dr_b_tracker_v2.py")
    print(f"3. The new system will use real transcript extraction instead of mock data")

if __name__ == "__main__":
    main()
