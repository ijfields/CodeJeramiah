#!/usr/bin/env python3
"""
Working Transcript Extractor

A reliable YouTube transcript extractor using yt-dlp.
"""

import re
import sys
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any
import json

class WorkingTranscriptExtractor:
    """
    Working YouTube transcript extractor using yt-dlp
    """
    
    def __init__(self):
        self.transcripts_dir = Path("examples/dr b/transcripts")
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)
    
    def extract_video_id(self, url: str) -> str:
        """Extract video ID from YouTube URL"""
        patterns = [
            r'(?:youtube\.com\/watch\?v=|youtu\.be\/)([^&\n?#]+)',
            r'youtube\.com\/embed\/([^&\n?#]+)',
            r'youtube\.com\/v\/([^&\n?#]+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        
        raise ValueError(f"Could not extract video ID from URL: {url}")
    
    def get_transcript_with_ytdlp(self, video_id: str) -> Optional[str]:
        """Get transcript using yt-dlp (most reliable method)"""
        try:
            print(f"📝 Getting transcript for video: {video_id}")
            
            # Use yt-dlp to extract transcript
            cmd = [
                "yt-dlp",
                "--write-auto-sub",
                "--skip-download",
                "--sub-format", "txt",
                "--output", f"{self.transcripts_dir}/%(id)s.%(ext)s",
                f"https://www.youtube.com/watch?v={video_id}"
            ]
            
            print(f"🔧 Running: {' '.join(cmd)}")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode != 0:
                print(f"❌ yt-dlp failed: {result.stderr}")
                return None
            
            # Look for the generated transcript file
            transcript_file = self.transcripts_dir / f"{video_id}.en.txt"
            if not transcript_file.exists():
                # Try without language code
                transcript_file = self.transcripts_dir / f"{video_id}.txt"
            
            if transcript_file.exists():
                transcript = transcript_file.read_text(encoding='utf-8')
                print(f"✅ Successfully extracted transcript ({len(transcript)} chars)")
                return transcript
            else:
                print(f"❌ Transcript file not found: {transcript_file}")
                return None
                
        except subprocess.TimeoutExpired:
            print("❌ yt-dlp timed out")
            return None
        except Exception as e:
            print(f"❌ Error with yt-dlp: {e}")
            return None
    
    def get_video_metadata_with_ytdlp(self, video_id: str) -> Dict[str, Any]:
        """Get video metadata using yt-dlp"""
        try:
            cmd = [
                "yt-dlp",
                "--dump-json",
                "--no-download",
                f"https://www.youtube.com/watch?v={video_id}"
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode == 0:
                data = json.loads(result.stdout)
                return {
                    "title": data.get("title", ""),
                    "upload_date": data.get("upload_date", ""),
                    "description": data.get("description", ""),
                    "duration": data.get("duration", 0),
                    "view_count": data.get("view_count", 0),
                    "video_id": video_id
                }
            else:
                print(f"❌ Failed to get metadata: {result.stderr}")
                return {}
                
        except Exception as e:
            print(f"❌ Error getting metadata: {e}")
            return {}
    
    def extract_date_from_transcript(self, transcript: str) -> Optional[str]:
        """Extract date information from transcript"""
        date_patterns = [
            r'(\d{1,2}/\d{1,2}/\d{4})',  # MM/DD/YYYY
            r'(\d{1,2}-\d{1,2}-\d{4})',  # MM-DD-YYYY
            r'(\w+ \d{1,2},? \d{4})',    # Month DD, YYYY
            r'(\d{4}-\d{1,2}-\d{1,2})',  # YYYY-MM-DD
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, transcript, re.IGNORECASE)
            if match:
                return match.group(1)
        
        return None
    
    def save_transcript(self, video_id: str, transcript: str, video_name: str = ""):
        """Save transcript to our organized directory"""
        filename = f"{video_id}_{video_name[:30].replace(' ', '_')}.txt"
        filepath = self.transcripts_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(transcript)
        
        print(f"💾 Saved transcript to: {filepath}")
        return filepath

def main():
    """Test the working transcript extractor"""
    print("🎯 Working Transcript Extractor Test")
    print("=" * 50)
    
    extractor = WorkingTranscriptExtractor()
    
    # Test with the original Dr. B video
    test_video_id = "S1B86tuxSyw"
    
    print(f"📹 Testing with video: {test_video_id}")
    
    # Get metadata first
    metadata = extractor.get_video_metadata_with_ytdlp(test_video_id)
    if metadata.get("title"):
        print(f"📺 Video Title: {metadata['title']}")
    if metadata.get("upload_date"):
        print(f"📅 Upload Date: {metadata['upload_date']}")
    
    # Get transcript
    transcript = extractor.get_transcript_with_ytdlp(test_video_id)
    
    if transcript:
        print(f"✅ Successfully extracted transcript!")
        print(f"📊 Transcript length: {len(transcript)} characters")
        
        # Extract date from transcript
        date = extractor.extract_date_from_transcript(transcript)
        if date:
            print(f"📅 Date found in transcript: {date}")
        
        # Save transcript with proper naming
        extractor.save_transcript(test_video_id, transcript, metadata.get("title", ""))
        
        # Show preview
        print(f"\n📄 Transcript Preview (first 500 chars):")
        print("-" * 50)
        print(transcript[:500] + "..." if len(transcript) > 500 else transcript)
        print("-" * 50)
        
    else:
        print("❌ Failed to extract transcript")

if __name__ == "__main__":
    main()
