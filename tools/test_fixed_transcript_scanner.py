#!/usr/bin/env python3
"""
Test script for the fixed transcript scanner
"""
from transcript_scanner import TranscriptScanner

def test_dr_b_video():
    """Test with Dr. B's TTM Squeeze scanner video"""
    scanner = TranscriptScanner()
    
    print("Testing Dr. B TTM Squeeze Scanner")
    print("=" * 50)
    
    video_url = "https://www.youtube.com/watch?v=S1B86tuxSyw"
    
    try:
        # Extract transcript
        print("Extracting transcript...")
        transcript = scanner.extract_transcript(video_url)
        print(f"Transcript extracted: {len(transcript)} characters")
        
        # Analyze for scanner setup
        print("\nAnalyzing transcript for scanner setup...")
        scanner_config = scanner.analyze_transcript_for_scanner(transcript)
        
        print("\nScanner Configuration:")
        print("-" * 30)
        for key, value in scanner_config.items():
            print(f"{key:18}: {value}")
        
        # Show transcript preview
        print(f"\nTranscript Preview (first 300 chars):")
        print("-" * 50)
        print(transcript[:300] + "..." if len(transcript) > 300 else transcript)
        
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    test_dr_b_video()