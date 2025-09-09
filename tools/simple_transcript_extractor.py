#!/usr/bin/env python3
"""
Simple Transcript Extractor

A focused tool that only extracts YouTube transcripts without any trading dependencies.
"""

import re
import sys
from pathlib import Path
from typing import Optional, Dict, Any
import requests
import json

class SimpleTranscriptExtractor:
    """
    Simple YouTube transcript extractor focused only on getting transcript text
    """
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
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
    
    def get_transcript_text(self, video_id: str) -> Optional[str]:
        """Get actual transcript text (not metadata)"""
        try:
            print(f"📝 Getting transcript for video: {video_id}")
            
            # Method 1: Try to get transcript using YouTube's API
            url = f"https://www.youtube.com/watch?v={video_id}"
            response = self.session.get(url, timeout=10)
            
            if response.status_code != 200:
                print(f"❌ Failed to fetch video page")
                return None
            
            content = response.text
            
            # Look for actual transcript text in the page
            # YouTube sometimes embeds transcript data directly
            transcript_patterns = [
                r'"transcriptText":"([^"]+)"',
                r'"text":"([^"]+)"',
                r'captionTracks":\s*\[([^\]]*)\]',
                r'playerCaptionsTracklistRenderer":\s*\{[^}]*"captionTracks":\s*\[([^\]]*)\]'
            ]
            
            for pattern in transcript_patterns:
                matches = re.findall(pattern, content, re.DOTALL)
                if matches:
                    print(f"✅ Found transcript data")
                    # Clean up the transcript text
                    transcript = matches[0]
                    transcript = transcript.replace('\\n', ' ').replace('\\"', '"')
                    transcript = re.sub(r'\\u[0-9a-fA-F]{4}', '', transcript)  # Remove unicode escapes
                    return transcript
            
            # Method 2: Try to extract from caption tracks
            caption_match = re.search(r'captionTracks":\s*\[([^\]]*)\]', content)
            if caption_match:
                caption_data = caption_match.group(1)
                # Look for baseUrl in caption data
                base_url_match = re.search(r'"baseUrl":"([^"]+)"', caption_data)
                if base_url_match:
                    base_url = base_url_match.group(1)
                    base_url = base_url.replace('\\u0026', '&')
                    
                    # Fetch the actual transcript from the baseUrl
                    transcript_response = self.session.get(base_url, timeout=10)
                    if transcript_response.status_code == 200:
                        transcript_xml = transcript_response.text
                        # Extract text from XML
                        text_matches = re.findall(r'<text[^>]*>([^<]+)</text>', transcript_xml)
                        if text_matches:
                            transcript = ' '.join(text_matches)
                            print(f"✅ Successfully extracted transcript ({len(transcript)} chars)")
                            return transcript
            
            print(f"❌ No transcript text found")
            return None
            
        except Exception as e:
            print(f"❌ Error extracting transcript: {e}")
            return None
    
    def get_video_metadata(self, video_id: str) -> Dict[str, Any]:
        """Get basic video metadata"""
        try:
            url = f"https://www.youtube.com/watch?v={video_id}"
            response = self.session.get(url, timeout=10)
            
            if response.status_code != 200:
                return {}
            
            content = response.text
            
            # Extract title
            title_match = re.search(r'"title":"([^"]+)"', content)
            title = title_match.group(1) if title_match else ""
            
            # Extract upload date
            date_match = re.search(r'"uploadDate":"([^"]+)"', content)
            upload_date = date_match.group(1) if date_match else ""
            
            return {
                "title": title,
                "upload_date": upload_date,
                "video_id": video_id,
                "url": url
            }
            
        except Exception as e:
            print(f"❌ Error extracting metadata: {e}")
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

def main():
    """Test the simple transcript extractor"""
    print("🎯 Simple Transcript Extractor Test")
    print("=" * 50)
    
    extractor = SimpleTranscriptExtractor()
    
    # Test with the original Dr. B video
    test_video_id = "S1B86tuxSyw"
    
    print(f"📹 Testing with video: {test_video_id}")
    
    # Get metadata first
    metadata = extractor.get_video_metadata(test_video_id)
    if metadata.get("title"):
        print(f"📺 Video Title: {metadata['title']}")
    if metadata.get("upload_date"):
        print(f"📅 Upload Date: {metadata['upload_date']}")
    
    # Get transcript
    transcript = extractor.get_transcript_text(test_video_id)
    
    if transcript:
        print(f"✅ Successfully extracted transcript!")
        print(f"📊 Transcript length: {len(transcript)} characters")
        
        # Extract date from transcript
        date = extractor.extract_date_from_transcript(transcript)
        if date:
            print(f"📅 Date found in transcript: {date}")
        
        # Save transcript
        transcript_path = Path("examples/dr b/transcripts/real_transcript.txt")
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text(transcript, encoding='utf-8')
        print(f"💾 Saved transcript to: {transcript_path}")
        
        # Show preview
        print(f"\n📄 Transcript Preview (first 300 chars):")
        print("-" * 50)
        print(transcript[:300] + "..." if len(transcript) > 300 else transcript)
        print("-" * 50)
        
    else:
        print("❌ Failed to extract transcript")

if __name__ == "__main__":
    main()
