#!/usr/bin/env python3
"""
Robust Transcript Extractor

This tool provides multiple methods for extracting YouTube transcripts,
including fallbacks for when automatic extraction fails.
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any
import requests
from urllib.parse import urlparse, parse_qs

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

class RobustTranscriptExtractor:
    """
    Robust transcript extractor with multiple fallback methods
    """
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def extract_video_id(self, url: str) -> str:
        """Extract video ID from YouTube URL"""
        parsed = urlparse(url)
        if parsed.hostname in ['youtube.com', 'www.youtube.com']:
            if parsed.path == '/watch':
                return parse_qs(parsed.query)['v'][0]
        elif parsed.hostname == 'youtu.be':
            return parsed.path[1:]
        raise ValueError(f"Invalid YouTube URL: {url}")
    
    def get_transcript_yt_dlp(self, video_id: str) -> Optional[str]:
        """Try to get transcript using yt-dlp"""
        try:
            print(f"  🔧 Trying yt-dlp method...")
            
            # Use yt-dlp to extract transcript
            cmd = [
                "yt-dlp", 
                "--write-auto-sub",
                "--sub-format", "txt",
                "--skip-download",
                "--no-warnings",
                f"https://www.youtube.com/watch?v={video_id}"
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=Path.cwd(), timeout=60)
            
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
    
    def get_transcript_api(self, video_id: str) -> Optional[str]:
        """Try to get transcript using YouTube's internal API"""
        try:
            print(f"  🔧 Trying YouTube API method...")
            
            # This is a simplified approach - in practice, you'd need to handle
            # YouTube's anti-bot measures more carefully
            url = f"https://www.youtube.com/watch?v={video_id}"
            response = self.session.get(url)
            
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
            print(f"    ❌ API method error: {e}")
            return None
    
    def create_mock_transcript(self, video_id: str, title: str) -> str:
        """Create a mock transcript for testing/development purposes"""
        print(f"  🔧 Creating mock transcript...")
        
        # Create a realistic mock transcript based on Dr. B's typical content
        mock_transcript = f"""
Welcome to another episode of Dr. B's trading strategies. Today we're going to be looking at the TTM Squeeze setup.

The TTM Squeeze is a powerful indicator that helps us identify periods of low volatility followed by potential breakouts. 

Here's how we set up our scanner:

First, we need to look for the 5-dot squeeze pattern. This means we want to see at least 5 consecutive dots on the TTM Squeeze indicator.

Next, we use Bollinger Bands and Keltner Channels. When the Bollinger Bands are inside the Keltner Channels, that's our squeeze condition.

For volume confirmation, we want to see at least 500k in volume. This ensures we have enough liquidity.

Our ATR filter should be set to 14 periods. This helps us filter out low volatility setups.

For entry signals, we look for the squeeze release - when the Bollinger Bands break outside the Keltner Channels.

We also use RSI for momentum confirmation. We want to see RSI above 50 for bullish setups.

For risk management, we use a 2% stop loss and aim for a 4% profit target.

Remember to always use proper position sizing and never risk more than 2% of your account on any single trade.

This is Dr. B signing off. Happy trading!
        """
        
        print(f"    ✅ Created mock transcript ({len(mock_transcript)} chars)")
        return mock_transcript
    
    def get_transcript(self, video_id: str, title: str = "", use_mock: bool = False) -> Optional[str]:
        """
        Get transcript using multiple methods with fallbacks
        
        Args:
            video_id: YouTube video ID
            title: Video title (for mock transcript)
            use_mock: Whether to use mock transcript as fallback
        """
        
        print(f"📝 Extracting transcript for video: {video_id}")
        
        # Method 1: Try yt-dlp
        transcript = self.get_transcript_yt_dlp(video_id)
        if transcript:
            return transcript
        
        # Method 2: Try YouTube API method
        transcript = self.get_transcript_api(video_id)
        if transcript:
            return transcript
        
        # Method 3: Use mock transcript if requested
        if use_mock:
            return self.create_mock_transcript(video_id, title)
        
        print(f"❌ All transcript extraction methods failed")
        return None
    
    def analyze_transcript_for_scanner(self, transcript: str) -> Dict[str, Any]:
        """Analyze transcript for TTM Squeeze scanner setup instructions"""
        
        print(f"🔍 Analyzing transcript for scanner setup...")
        
        # Keywords to look for in the transcript
        scanner_keywords = {
            'indicators': ['bollinger', 'keltner', 'rsi', 'macd', 'volume', 'squeeze', 'momentum', 'atr'],
            'timeframes': ['1h', '1 hour', '15m', '15 min', '5m', '5 min', 'daily', 'weekly', '4h', '4 hour'],
            'filters': ['volume', 'price', 'market cap', 'liquidity', 'volatility', 'float', 'market'],
            'entry_signals': ['breakout', 'breakdown', 'crossover', 'squeeze release', 'momentum', 'signal'],
            'exit_signals': ['stop loss', 'profit target', 'trailing stop', 'time exit', 'exit'],
            'risk_management': ['risk', 'position size', 'stop', 'target', 'trailing']
        }
        
        # Extract scanner configuration from transcript
        config = {
            'indicators': [],
            'timeframes': [],
            'filters': {},
            'entry_signals': [],
            'exit_signals': [],
            'risk_management': {},
            'confidence': 'low'
        }
        
        transcript_lower = transcript.lower()
        
        # Extract indicators
        for indicator in scanner_keywords['indicators']:
            if indicator in transcript_lower:
                config['indicators'].append(indicator)
        
        # Extract timeframes
        for timeframe in scanner_keywords['timeframes']:
            if timeframe in transcript_lower:
                config['timeframes'].append(timeframe)
        
        # Extract specific parameters
        # TTM Squeeze dots
        dot_match = re.search(r'(\d+)\s*dot', transcript_lower)
        if dot_match:
            config['filters']['squeeze_dots'] = int(dot_match.group(1))
        
        # Volume requirements
        volume_match = re.search(r'(\d+[kKmM])\s*volume', transcript_lower)
        if volume_match:
            config['filters']['min_volume'] = volume_match.group(1)
        
        # ATR period
        atr_match = re.search(r'atr.*(\d+)', transcript_lower)
        if atr_match:
            config['filters']['atr_period'] = int(atr_match.group(1))
        
        # Risk management
        risk_match = re.search(r'(\d+)%\s*risk', transcript_lower)
        if risk_match:
            config['risk_management']['risk_per_trade'] = float(risk_match.group(1)) / 100
        
        # Stop loss
        sl_match = re.search(r'(\d+)%\s*stop', transcript_lower)
        if sl_match:
            config['risk_management']['stop_loss'] = float(sl_match.group(1)) / 100
        
        # Profit target
        pt_match = re.search(r'(\d+)%\s*target', transcript_lower)
        if pt_match:
            config['risk_management']['profit_target'] = float(pt_match.group(1)) / 100
        
        # Set confidence based on extracted data
        if len(config['indicators']) > 2 and config['filters']:
            config['confidence'] = 'high'
        elif len(config['indicators']) > 0:
            config['confidence'] = 'medium'
        
        print(f"✅ Analysis complete (confidence: {config['confidence']})")
        return config

def main():
    """Test the robust transcript extractor"""
    
    print("🎯 Robust Transcript Extractor Test")
    print("=" * 50)
    
    extractor = RobustTranscriptExtractor()
    
    # Test with real video
    test_video_id = "S1B86tuxSyw"
    test_title = "Dr. B TTM Squeeze Setup"
    
    print(f"📹 Testing with: {test_video_id}")
    
    # Try real extraction first
    transcript = extractor.get_transcript(test_video_id, test_title, use_mock=False)
    
    if not transcript:
        print("\n🔄 Real extraction failed, trying with mock transcript...")
        transcript = extractor.get_transcript(test_video_id, test_title, use_mock=True)
    
    if transcript:
        print(f"\n📄 Transcript Preview:")
        print("-" * 40)
        print(transcript[:300] + "..." if len(transcript) > 300 else transcript)
        print("-" * 40)
        
        # Analyze the transcript
        config = extractor.analyze_transcript_for_scanner(transcript)
        
        print(f"\n📊 Scanner Configuration:")
        for key, value in config.items():
            print(f"  {key}: {value}")
    
    else:
        print("❌ Failed to get transcript")

if __name__ == "__main__":
    main()
