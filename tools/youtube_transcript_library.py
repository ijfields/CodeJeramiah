#!/usr/bin/env python3
"""
YouTube Transcript Extraction Library

A comprehensive library for extracting YouTube transcripts using multiple methods.
Based on our existing working code from the codebase.
"""

import re
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List
import requests
from urllib.parse import urlparse, parse_qs

# Try to import YouTubeTranscriptApi
try:
    from youtube_transcript_api import YouTubeTranscriptApi
    YOUTUBE_API_AVAILABLE = True
except ImportError:
    YOUTUBE_API_AVAILABLE = False
    print("⚠️  youtube_transcript_api not available. Install with: pip install youtube-transcript-api")

# Try to import yt-dlp
try:
    import subprocess
    YT_DLP_AVAILABLE = True
except ImportError:
    YT_DLP_AVAILABLE = False

class YouTubeTranscriptLibrary:
    """
    Comprehensive YouTube transcript extraction library
    """
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def extract_video_id(self, url: str) -> str:
        """Extract video ID from YouTube URL"""
        # Handle various YouTube URL formats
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
    
    def get_transcript_youtube_api(self, video_id: str) -> Optional[str]:
        """Get transcript using YouTubeTranscriptApi (most reliable)"""
        if not YOUTUBE_API_AVAILABLE:
            return None
            
        try:
            print(f"  🔧 Trying YouTubeTranscriptApi...")
            
            # Use the correct API method - try different approaches
            try:
                # Method 1: Direct get_transcript
                transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=['en'])
            except:
                try:
                    # Method 2: List transcripts and find English
                    transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
                    transcript = transcript_list.find_generated_transcript(['en'])
                    transcript_list = transcript.fetch()
                except:
                    # Method 3: Get any available transcript
                    transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
            
            transcript_text = ' '.join([t['text'] for t in transcript_list])
            print(f"    ✅ Successfully extracted transcript ({len(transcript_text)} chars)")
            return transcript_text
            
        except Exception as e:
            print(f"    ❌ YouTubeTranscriptApi failed: {e}")
            return None
    
    def get_transcript_yt_dlp(self, video_id: str) -> Optional[str]:
        """Get transcript using yt-dlp"""
        if not YT_DLP_AVAILABLE:
            return None
            
        try:
            print(f"  🔧 Trying yt-dlp...")
            
            cmd = [
                "yt-dlp", 
                "--write-auto-sub",
                "--sub-format", "txt",
                "--skip-download",
                "--no-warnings",
                f"https://www.youtube.com/watch?v={video_id}"
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=Path.cwd(), timeout=30)
            
            if result.returncode != 0:
                print(f"    ❌ yt-dlp failed: {result.stderr[:100]}...")
                return None
            
            # Look for the transcript file
            transcript_files = list(Path.cwd().glob(f"*{video_id}*.txt"))
            if not transcript_files:
                print(f"    ❌ No transcript file found")
                return None
            
            transcript_path = transcript_files[0]
            transcript = transcript_path.read_text(encoding='utf-8')
            
            # Clean up the file
            transcript_path.unlink()
            
            print(f"    ✅ Successfully extracted transcript ({len(transcript)} chars)")
            return transcript
            
        except Exception as e:
            print(f"    ❌ yt-dlp error: {e}")
            return None
    
    def get_transcript_web_scraping(self, video_id: str) -> Optional[str]:
        """Get transcript using web scraping (fallback method)"""
        try:
            print(f"  🔧 Trying web scraping...")
            
            url = f"https://www.youtube.com/watch?v={video_id}"
            response = self.session.get(url, timeout=10)
            
            if response.status_code != 200:
                print(f"    ❌ Failed to fetch video page")
                return None
            
            # Look for transcript data in the page
            content = response.text
            
            # Try to find transcript data in various formats
            transcript_patterns = [
                r'"transcriptRenderer":\s*\{[^}]*"text":\s*"([^"]*)"',
                r'"transcript":\s*"([^"]*)"',
                r'captionTracks":\s*\[([^\]]*)\]'
            ]
            
            for pattern in transcript_patterns:
                matches = re.findall(pattern, content)
                if matches:
                    print(f"    ✅ Found transcript data")
                    return matches[0]
            
            print(f"    ❌ No transcript data found in page")
            return None
            
        except Exception as e:
            print(f"    ❌ Web scraping error: {e}")
            return None
    
    def get_transcript(self, video_id: str, title: str = "") -> Optional[str]:
        """
        Get transcript using multiple methods with fallbacks
        
        Args:
            video_id: YouTube video ID
            title: Video title (for logging)
        """
        
        print(f"📝 Extracting transcript for video: {video_id}")
        if title:
            print(f"📹 Title: {title}")
        
        # Method 1: YouTubeTranscriptApi (most reliable)
        transcript = self.get_transcript_youtube_api(video_id)
        if transcript:
            return transcript
        
        # Method 2: yt-dlp
        transcript = self.get_transcript_yt_dlp(video_id)
        if transcript:
            return transcript
        
        # Method 3: Web scraping
        transcript = self.get_transcript_web_scraping(video_id)
        if transcript:
            return transcript
        
        print(f"❌ All transcript extraction methods failed for {video_id}")
        return None
    
    def get_transcript_from_url(self, url: str) -> Optional[str]:
        """Get transcript from YouTube URL"""
        try:
            video_id = self.extract_video_id(url)
            return self.get_transcript(video_id)
        except Exception as e:
            print(f"❌ Error extracting transcript from URL: {e}")
            return None
    
    def extract_date_from_transcript(self, transcript: str) -> Optional[str]:
        """Extract date information from transcript"""
        # Look for various date patterns
        date_patterns = [
            r'(\d{1,2}/\d{1,2}/\d{4})',  # MM/DD/YYYY
            r'(\d{1,2}-\d{1,2}-\d{4})',  # MM-DD-YYYY
            r'(\w+ \d{1,2},? \d{4})',    # Month DD, YYYY
            r'(\d{4}-\d{1,2}-\d{1,2})',  # YYYY-MM-DD
            r'(\d{1,2}/\d{1,2}/\d{2})',  # MM/DD/YY
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, transcript, re.IGNORECASE)
            if match:
                return match.group(1)
        
        return None
    
    def extract_video_metadata(self, video_id: str) -> Dict[str, Any]:
        """Extract basic video metadata"""
        try:
            url = f"https://www.youtube.com/watch?v={video_id}"
            response = self.session.get(url, timeout=10)
            
            if response.status_code != 200:
                return {}
            
            content = response.text
            
            # Extract title
            title_match = re.search(r'"title":"([^"]+)"', content)
            title = title_match.group(1) if title_match else ""
            
            # Extract description
            desc_match = re.search(r'"description":"([^"]+)"', content)
            description = desc_match.group(1) if desc_match else ""
            
            # Extract upload date
            date_match = re.search(r'"uploadDate":"([^"]+)"', content)
            upload_date = date_match.group(1) if date_match else ""
            
            return {
                "title": title,
                "description": description,
                "upload_date": upload_date,
                "video_id": video_id,
                "url": url
            }
            
        except Exception as e:
            print(f"❌ Error extracting metadata: {e}")
            return {}

def main():
    """Test the transcript library"""
    print("🎯 YouTube Transcript Library Test")
    print("=" * 50)
    
    library = YouTubeTranscriptLibrary()
    
    # Test with real video
    test_video_id = "S1B86tuxSyw"  # Dr. B TTM Squeeze video
    test_url = f"https://www.youtube.com/watch?v={test_video_id}"
    
    print(f"📹 Testing with: {test_url}")
    
    # Get transcript
    transcript = library.get_transcript(test_video_id, "Dr. B TTM Squeeze Setup")
    
    if transcript:
        print(f"\n📄 Transcript Preview:")
        print("-" * 40)
        print(transcript[:300] + "..." if len(transcript) > 300 else transcript)
        print("-" * 40)
        
        # Extract date
        date = library.extract_date_from_transcript(transcript)
        if date:
            print(f"📅 Date found in transcript: {date}")
        
        # Get metadata
        metadata = library.extract_video_metadata(test_video_id)
        if metadata.get("title"):
            print(f"📺 Video title: {metadata['title']}")
        if metadata.get("upload_date"):
            print(f"📅 Upload date: {metadata['upload_date']}")
    
    else:
        print("❌ Failed to get transcript")

if __name__ == "__main__":
    main()
