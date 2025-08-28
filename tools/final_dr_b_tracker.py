#!/usr/bin/env python3
"""
Final Dr. B Methodology Tracker

A simple, working system that focuses on:
1. Video metadata extraction (titles, dates)
2. Enhanced CSV management with video names and dates
3. Manual transcript entry when needed
4. No unnecessary dependencies
"""

import csv
import json
import re
import sys
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import requests

# Import existing components for strategy generation
sys.path.append(str(Path(__file__).resolve().parents[1]))
from tools.transcript_scanner import TranscriptScanner
from tools.strategy_generator import StrategyGenerator

class FinalDrBTracker:
    """
    Simple, working Dr. B methodology tracker
    """
    
    def __init__(self, data_dir: str = "examples/dr b"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # File paths
        self.videos_csv = self.data_dir / "final_videos.csv"
        self.transcripts_dir = self.data_dir / "transcripts"
        self.transcripts_dir.mkdir(exist_ok=True)
        
        # Strategy generation directories
        self.scanners_dir = self.data_dir / "scanners"
        self.backtests_dir = self.data_dir / "backtests" 
        self.scanners_dir.mkdir(exist_ok=True)
        self.backtests_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.videos = self.load_videos()
        self.transcript_scanner = TranscriptScanner()
        self.strategy_generator = StrategyGenerator()
        
    def load_videos(self) -> List[Dict[str, Any]]:
        """Load existing videos from CSV"""
        if not self.videos_csv.exists():
            return []
        
        videos = []
        with open(self.videos_csv, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                videos.append(row)
        return videos
    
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
    
    def get_video_metadata(self, video_id: str) -> Dict[str, Any]:
        """Get video metadata using simple web scraping"""
        try:
            url = f"https://www.youtube.com/watch?v={video_id}"
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            response = requests.get(url, headers=headers, timeout=10)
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
            print(f"Error getting metadata: {e}")
            return {}
    
    def add_video(self, url: str, description: str = "", tickers: str = "", 
                  methodology_type: str = "Unknown", notes: str = "", 
                  priority: str = "Medium", manual_date: str = ""):
        """Add a new video with enhanced metadata"""
        try:
            video_id = self.extract_video_id(url)
            
            # Check if video already exists
            existing = [v for v in self.videos if v.get("video_id") == video_id]
            if existing:
                print(f"Video already exists: {existing[0].get('video_name', 'Unknown')}")
                return
            
            # Get video metadata
            metadata = self.get_video_metadata(video_id)
            
            # Create video entry with enhanced structure
            video_entry = {
                "video_id": video_id,
                "video_name": metadata.get("title", "Unknown"),
                "link": url,
                "date": manual_date or metadata.get("upload_date", ""),
                "description": description,
                "tickers": tickers,
                "status": "Pending",
                "methodology_type": methodology_type,
                "parameters": "",
                "notes": notes,
                "priority": priority,
                "transcript_available": False,
                "transcript_path": "",
                "analysis_date": "",
                "episode_number": 0
            }
            
            self.videos.append(video_entry)
            self.save_videos()
            print(f"Added video: {video_entry['video_name']}")
            
        except Exception as e:
            print(f"Error adding video: {e}")
    
    def _vtt_to_text(self, vtt_content: str) -> str:
        """Convert VTT subtitle format to plain text"""
        lines = vtt_content.split('\n')
        text_lines = []
        
        for line in lines:
            line = line.strip()
            # Skip VTT headers, timestamps, and empty lines
            if (line and 
                not line.startswith('WEBVTT') and
                not line.startswith('Kind:') and
                not line.startswith('Language:') and
                not '-->' in line and
                not line.isdigit()):
                
                # Remove HTML tags
                line = re.sub(r'<[^>]+>', '', line)
                text_lines.append(line)
        
        return ' '.join(text_lines)
    
    def get_transcript(self, video_id: str) -> str:
        """Get transcript using yt-dlp (automatic extraction)"""
        try:
            print(f"Getting transcript for video: {video_id}")
            
            # Use yt-dlp to extract transcript (VTT format)
            cmd = [
                "yt-dlp",
                "--write-auto-sub",
                "--skip-download", 
                "--sub-format", "vtt",
                "--output", f"{self.transcripts_dir}/%(id)s.%(ext)s",
                f"https://www.youtube.com/watch?v={video_id}"
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            
            if result.returncode != 0:
                raise Exception(f"yt-dlp failed: {result.stderr}")
            
            # Look for the generated VTT file
            transcript_file = self.transcripts_dir / f"{video_id}.en.vtt"
            if not transcript_file.exists():
                # Try without language code
                transcript_file = self.transcripts_dir / f"{video_id}.vtt"
            
            if transcript_file.exists():
                vtt_content = transcript_file.read_text(encoding='utf-8')
                # Convert VTT to plain text
                transcript = self._vtt_to_text(vtt_content)
                print(f"Successfully extracted transcript ({len(transcript)} chars)")
                return transcript
            else:
                raise Exception(f"Transcript file not found: {transcript_file}")
                
        except subprocess.TimeoutExpired:
            raise Exception("yt-dlp timed out")
        except Exception as e:
            raise Exception(f"Error extracting transcript: {e}")
    
    def extract_transcript_for_video(self, video_id: str) -> bool:
        """Extract transcript for a specific video and update tracking"""
        video = next((v for v in self.videos if v.get("video_id") == video_id), None)
        if not video:
            print(f"Video not found: {video_id}")
            return False
        
        try:
            # Extract transcript
            transcript = self.get_transcript(video_id)
            
            # Save transcript as text file
            transcript_path = self.transcripts_dir / f"{video_id}.txt"
            transcript_path.write_text(transcript, encoding='utf-8')
            
            # Update video entry
            video["transcript_available"] = True
            video["transcript_path"] = str(transcript_path)
            video["status"] = "Has Transcript"
            video["analysis_date"] = datetime.now().isoformat()
            
            self.save_videos()
            print(f"Extracted transcript for: {video['video_name']}")
            return True
            
        except Exception as e:
            print(f"Failed to extract transcript for {video['video_name']}: {e}")
            return False
    
    def extract_all_pending_transcripts(self):
        """Extract transcripts for all pending videos"""
        pending_videos = [v for v in self.videos 
                         if v.get("status") == "Pending" and not v.get("transcript_available")]
        
        if not pending_videos:
            print("No pending videos need transcript extraction")
            return
        
        print(f"Found {len(pending_videos)} videos needing transcript extraction")
        
        for i, video in enumerate(pending_videos, 1):
            video_id = video.get("video_id")
            video_name = video.get("video_name", "Unknown")
            
            print(f"\n[{i}/{len(pending_videos)}] Processing: {video_name}")
            
            success = self.extract_transcript_for_video(video_id)
            if success:
                print(f"Success: {video_name}")
            else:
                print(f"Failed: {video_name}")
    
    def add_manual_transcript(self, video_id: str, transcript_text: str):
        """Add transcript manually when automatic extraction fails"""
        video = next((v for v in self.videos if v.get("video_id") == video_id), None)
        if not video:
            print(f"Video not found: {video_id}")
            return
        
        # Save transcript
        transcript_path = self.transcripts_dir / f"{video_id}_manual.txt"
        transcript_path.write_text(transcript_text, encoding='utf-8')
        
        # Update video entry
        video["transcript_available"] = True
        video["transcript_path"] = str(transcript_path)
        video["status"] = "Has Transcript"
        
        self.save_videos()
        print(f"Added manual transcript for: {video['video_name']}")
    
    def transcript_to_strategy_spec(self, transcript: str, video_id: str, video_name: str) -> Dict[str, Any]:
        """Convert transcript analysis to RBI-compatible strategy spec"""
        
        # Analyze transcript for scanner configuration
        scanner_config = self.transcript_scanner.analyze_transcript_for_scanner(transcript)
        
        # Convert to strategy spec format
        slug = f"drb_{video_id}_strategy"
        
        # Map scanner config to strategy parameters
        strategy_spec = {
            "name": f"Dr B {video_name}",
            "slug": slug,
            "description": f"Strategy based on Dr. B video: {video_name[:100]}",
            "strategy_description": f"TTM Squeeze strategy extracted from Dr. B video analysis",
            "parameters": {
                "timeframe": scanner_config.get('timeframe', '1h'),
                "risk_per_trade": 0.02,
                "max_positions": 3,
                "indicators": scanner_config.get('indicators', ['squeeze', 'volume']),
                "entry_conditions": scanner_config.get('entry_conditions', []),
                "exit_conditions": scanner_config.get('exit_conditions', []),
                "min_volume": scanner_config.get('filters', {}).get('min_volume', 1000000),
                "methodology_type": scanner_config.get('methodology_type', 'TTM_Squeeze')
            },
            "entry_conditions": "TTM Squeeze release with momentum confirmation",
            "exit_conditions": "Profit target or stop loss based on ATR",
            "backtest": {
                "start": "2023-01-01", 
                "end": "2024-12-31",
                "initial_cash": 100000,
                "commission": 0.001
            },
            "generated_from": "Dr B Video Transcript",
            "generated_at": datetime.now().isoformat(),
            "video_id": video_id,
            "video_name": video_name,
            "scanner_config": scanner_config
        }
        
        return strategy_spec
    
    def generate_lumibot_strategy(self, strategy_spec: Dict[str, Any]) -> str:
        """Generate Lumibot strategy code from strategy spec"""
        
        slug = strategy_spec['slug']
        video_id = strategy_spec.get('video_id', 'unknown')
        video_name = strategy_spec.get('video_name', 'Unknown Video')
        scanner_config = strategy_spec.get('scanner_config', {})
        
        # Create Lumibot strategy code
        strategy_code = f'''#!/usr/bin/env python3
"""
Dr. B Enhanced Scanner - {slug}

Scanner based on Dr. B {video_name}

Generated from video transcript analysis:
- Video ID: {video_id}
- Methodology: {scanner_config.get('methodology_type', 'TTM_Squeeze')}
- Indicators: {scanner_config.get('indicators', [])}
- Timeframe: {scanner_config.get('timeframe', '1h')}
- Entry Conditions: {scanner_config.get('entry_conditions', [])}
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

from tools.improved_ttm_squeeze_scanner import ImprovedTtmSqueezeScannerStrategy

class DrBEnhancedScanner(ImprovedTtmSqueezeScannerStrategy):
    """
    Enhanced scanner based on Dr. B's methodology
    Generated from video: {video_name}
    """
    
    parameters = {{
        "timeframe": "{scanner_config.get('timeframe', '1h')}",
        "squeeze_dots_required": {scanner_config.get('squeeze_dots_required', 5)},
        "min_volume": {scanner_config.get('filters', {}).get('min_volume', 1000000)},
        "stop_loss_pct": 0.04,
        "risk_per_trade": 0.02,
        "profit_target_pct": 0.08,
        "methodology_type": "{scanner_config.get('methodology_type', 'TTM_Squeeze')}",
        
        # Dr. B specific parameters
        "use_stacked_emas": {"true" if 'stacked' in str(scanner_config.get('indicators', [])).lower() else "false"},
        "use_momentum_histogram": {"true" if 'momentum' in str(scanner_config.get('indicators', [])).lower() else "false"},
        "entry_conditions": {scanner_config.get('entry_conditions', [])},
        "exit_conditions": {scanner_config.get('exit_conditions', [])},
        
        # Source tracking
        "generated_from_video": "{video_id}",
        "video_name": "{video_name}",
        "analysis_date": "{datetime.now().isoformat()}"
    }}
    
    def initialize(self):
        super().initialize()
        self.sleeptime = 1
        
        # Override with Dr. B specific settings
        self.log_message(f"Dr. B Strategy initialized from video: {video_name}")
        self.log_message(f"Methodology: {{self.parameters['methodology_type']}}")
        self.log_message(f"Timeframe: {{self.parameters['timeframe']}}")
        
    def on_trading_iteration(self):
        """
        Main trading logic based on Dr. B's methodology
        """
        # Use parent class TTM Squeeze logic with Dr. B enhancements
        return super().on_trading_iteration()

if __name__ == "__main__":
    from lumibot.brokers import Alpaca
    from lumibot.backtesting import YahooDataBacktesting
    from datetime import datetime
    
    # Backtest the strategy
    backtesting_start = datetime(2023, 1, 1)
    backtesting_end = datetime(2024, 1, 1)
    
    strategy = DrBEnhancedScanner()
    strategy.backtest(
        YahooDataBacktesting,
        backtesting_start,
        backtesting_end
    )
'''
        
        return strategy_code
    
    def generate_strategy_for_video(self, video_id: str) -> bool:
        """Generate complete strategy (spec + Lumibot code) for a video with transcript"""
        
        video = next((v for v in self.videos if v.get("video_id") == video_id), None)
        if not video:
            print(f"Video not found: {video_id}")
            return False
        
        # Check if transcript exists
        if not video.get("transcript_available"):
            print(f"No transcript available for video: {video.get('video_name')}")
            return False
        
        try:
            # Load transcript
            transcript_path = Path(video.get("transcript_path", ""))
            if not transcript_path.exists():
                print(f"Transcript file not found: {transcript_path}")
                return False
                
            transcript = transcript_path.read_text(encoding='utf-8')
            video_name = video.get('video_name', 'Unknown')
            
            print(f"Generating strategy for: {video_name}")
            
            # Generate strategy spec
            strategy_spec = self.transcript_to_strategy_spec(transcript, video_id, video_name)
            
            # Generate Lumibot code
            strategy_code = self.generate_lumibot_strategy(strategy_spec)
            
            # Save strategy files
            slug = strategy_spec['slug']
            
            # Save scanner strategy
            scanner_file = self.scanners_dir / f"drb_scanner_{video_id}.py"
            scanner_file.write_text(strategy_code, encoding='utf-8')
            
            # Save strategy spec as JSON
            spec_file = self.data_dir / f"{slug}_spec.json"
            spec_file.write_text(json.dumps(strategy_spec, indent=2), encoding='utf-8')
            
            # Update video entry
            video["strategy_generated"] = True
            video["strategy_path"] = str(scanner_file)
            video["spec_path"] = str(spec_file)
            video["status"] = "Has Strategy"
            
            self.save_videos()
            
            print(f"Generated strategy for: {video_name}")
            print(f"Scanner: {scanner_file}")
            print(f"Spec: {spec_file}")
            
            return True
            
        except Exception as e:
            print(f"Failed to generate strategy for {video.get('video_name')}: {e}")
            return False
    
    def generate_all_strategies(self):
        """Generate strategies for all videos with transcripts"""
        
        videos_with_transcripts = [v for v in self.videos 
                                 if v.get("transcript_available") and not v.get("strategy_generated")]
        
        if not videos_with_transcripts:
            print("No videos need strategy generation")
            return
        
        print(f"Generating strategies for {len(videos_with_transcripts)} videos")
        
        for i, video in enumerate(videos_with_transcripts, 1):
            video_id = video.get("video_id")
            video_name = video.get("video_name", "Unknown")
            
            print(f"\n[{i}/{len(videos_with_transcripts)}] Processing: {video_name}")
            
            success = self.generate_strategy_for_video(video_id)
            if success:
                print(f"Success: {video_name}")
            else:
                print(f"Failed: {video_name}")
    
    def complete_video_workflow(self, youtube_url: str) -> bool:
        """Complete workflow: URL → transcript → strategy generation"""
        try:
            print(f"Starting complete workflow for: {youtube_url}")
            
            # Step 1: Add video
            video_id = self.extract_video_id(youtube_url)
            
            # Check if already exists
            existing = [v for v in self.videos if v.get("video_id") == video_id]
            if not existing:
                self.add_video(url=youtube_url, methodology_type="TTM_Squeeze", priority="High")
                print("Video added to tracker")
            else:
                print("Video already in tracker")
            
            # Step 2: Extract transcript if not available
            video = next((v for v in self.videos if v.get("video_id") == video_id), None)
            if not video.get("transcript_available"):
                print("Extracting transcript...")
                transcript_success = self.extract_transcript_for_video(video_id)
                if not transcript_success:
                    print("Failed to extract transcript")
                    return False
            else:
                print("Transcript already available")
            
            # Step 3: Generate strategy if not available  
            if not video.get("strategy_generated"):
                print("Generating Lumibot strategy...")
                strategy_success = self.generate_strategy_for_video(video_id)
                if not strategy_success:
                    print("Failed to generate strategy")
                    return False
            else:
                print("Strategy already generated")
            
            # Show final results
            final_video = next((v for v in self.videos if v.get("video_id") == video_id), None)
            if final_video:
                print(f"\\nComplete workflow finished!")
                print(f"Video: {final_video.get('video_name')}")
                print(f"Status: {final_video.get('status')}")
                print(f"Transcript: {final_video.get('transcript_path')}")
                print(f"Strategy: {final_video.get('strategy_path')}")
                print(f"Spec: {final_video.get('spec_path')}")
            
            return True
            
        except Exception as e:
            print(f"Complete workflow failed: {e}")
            return False
    
    def save_videos(self):
        """Save videos to CSV"""
        if not self.videos:
            return
        
        fieldnames = [
            "video_id", "video_name", "link", "date", "description", "tickers", 
            "status", "methodology_type", "parameters", "notes", "priority",
            "transcript_available", "transcript_path", "analysis_date", "episode_number",
            "strategy_generated", "strategy_path", "spec_path"
        ]
        
        with open(self.videos_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.videos)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the tracker"""
        stats = {
            "total_videos": len(self.videos),
            "videos_with_transcripts": len([v for v in self.videos if v.get("transcript_available")]),
            "videos_with_strategies": len([v for v in self.videos if v.get("strategy_generated")]),
            "pending_videos": len([v for v in self.videos if v.get("status") == "Pending"]),
            "methodology_types": {},
            "priority_breakdown": {}
        }
        
        # Count methodology types
        for video in self.videos:
            mtype = video.get("methodology_type", "Unknown")
            stats["methodology_types"][mtype] = stats["methodology_types"].get(mtype, 0) + 1
        
        # Count priorities
        for video in self.videos:
            priority = video.get("priority", "Medium")
            stats["priority_breakdown"][priority] = stats["priority_breakdown"].get(priority, 0) + 1
        
        return stats
    
    def list_videos(self, status_filter: str = None):
        """List videos with optional status filter"""
        filtered_videos = self.videos
        if status_filter:
            filtered_videos = [v for v in self.videos if v.get("status") == status_filter]
        
        print(f"\n📋 Videos ({len(filtered_videos)} total):")
        print("-" * 80)
        
        for i, video in enumerate(filtered_videos, 1):
            print(f"{i:2d}. {video.get('video_name', 'Unknown')}")
            print(f"    ID: {video.get('video_id', 'Unknown')}")
            print(f"    Date: {video.get('date', 'Unknown')}")
            print(f"    Status: {video.get('status', 'Unknown')}")
            print(f"    Transcript: {'Yes' if video.get('transcript_available') else 'No'}")
            print()

def main():
    """Main function to demonstrate usage"""
    tracker = FinalDrBTracker()
    
    # Show statistics
    stats = tracker.get_statistics()
    print("📊 Final Dr. B Tracker Statistics")
    print("=" * 50)
    print(f"Total Videos: {stats['total_videos']}")
    print(f"Videos with Transcripts: {stats['videos_with_transcripts']}")
    print(f"Pending Videos: {stats['pending_videos']}")
    
    print("\nMethodology Types:")
    for mtype, count in stats['methodology_types'].items():
        print(f"  {mtype}: {count}")
    
    print("\nPriority Breakdown:")
    for priority, count in stats['priority_breakdown'].items():
        print(f"  {priority}: {count}")
    
    # List videos
    tracker.list_videos()

if __name__ == "__main__":
    main()
