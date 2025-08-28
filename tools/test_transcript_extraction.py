#!/usr/bin/env python3
"""
Test Transcript Extraction

This script tests the transcript extraction functionality with a real YouTube video.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.transcript_scanner import TranscriptScanner

def test_transcript_extraction():
    """Test transcript extraction with a real YouTube video"""
    
    print("🧪 Testing Transcript Extraction")
    print("=" * 50)
    
    # Initialize scanner
    scanner = TranscriptScanner()
    
    # Test with a real Dr. B video (the original one from the user)
    test_video_id = "S1B86tuxSyw"  # Dr. B TTM Squeeze video
    test_url = f"https://www.youtube.com/watch?v={test_video_id}"
    
    print(f"📹 Testing with video: {test_url}")
    print(f"🔍 Video ID: {test_video_id}")
    
    try:
        # Extract transcript
        print("\n📝 Extracting transcript...")
        transcript = scanner.get_transcript(test_video_id)
        
        if transcript:
            print(f"✅ Successfully extracted transcript!")
            print(f"📏 Transcript length: {len(transcript)} characters")
            print(f"📄 First 200 characters:")
            print("-" * 40)
            print(transcript[:200] + "..." if len(transcript) > 200 else transcript)
            print("-" * 40)
            
            # Test analysis
            print("\n🔍 Analyzing transcript for scanner setup...")
            scanner_config = scanner.analyze_transcript_for_scanner(transcript)
            
            print("📊 Scanner Configuration:")
            for key, value in scanner_config.items():
                print(f"  {key}: {value}")
            
            return True
            
        else:
            print("❌ Failed to extract transcript")
            return False
            
    except Exception as e:
        print(f"❌ Error during transcript extraction: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_placeholder_video():
    """Test with one of our placeholder videos to see what happens"""
    
    print("\n🧪 Testing with Placeholder Video")
    print("=" * 50)
    
    scanner = TranscriptScanner()
    
    # Test with a placeholder video ID
    placeholder_id = "drb_ttm_squeeze_episode_01"
    
    print(f"📹 Testing with placeholder: {placeholder_id}")
    
    try:
        transcript = scanner.get_transcript(placeholder_id)
        
        if transcript:
            print("✅ Got transcript for placeholder (unexpected)")
            return True
        else:
            print("❌ No transcript for placeholder (expected)")
            return False
            
    except Exception as e:
        print(f"❌ Error with placeholder: {e}")
        return False

def main():
    """Main test function"""
    
    print("🎯 Transcript Extraction Test Suite")
    print("=" * 60)
    
    # Test real video
    real_success = test_transcript_extraction()
    
    # Test placeholder
    placeholder_success = test_placeholder_video()
    
    print("\n📊 Test Results:")
    print(f"  Real Video: {'✅ PASS' if real_success else '❌ FAIL'}")
    print(f"  Placeholder: {'✅ PASS' if placeholder_success else '❌ FAIL'}")
    
    if real_success:
        print("\n🎉 Transcript extraction is working!")
        print("You can now run the analysis pipeline on real videos.")
    else:
        print("\n⚠️  Transcript extraction needs fixing.")
        print("Check yt-dlp installation and YouTube video availability.")

if __name__ == "__main__":
    main()
