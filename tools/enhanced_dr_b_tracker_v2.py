#!/usr/bin/env python3
"""
Enhanced Dr. B Methodology Tracker V2

This tool automatically extracts, analyzes, and enhances Dr. B's trading methodology
from YouTube videos and playlists, including:
- Real transcript extraction using our library
- Enhanced CSV structure with video names and dates
- Automatic date extraction from transcripts
- Improved video metadata handling
"""

import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import requests
from urllib.parse import urlparse, parse_qs

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.youtube_transcript_library import YouTubeTranscriptLibrary

class EnhancedDrBMethodologyTrackerV2:
    """
    Enhanced automated tracker for Dr. B's trading methodology with real transcript extraction
    """
    
    def __init__(self, data_dir: str = "examples/dr b"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # File paths
        self.videos_csv = self.data_dir / "enhanced_list_v2.csv"
        self.playlists_csv = self.data_dir / "playlists.csv"
        self.methodology_json = self.data_dir / "methodology.json"
        self.scanners_dir = self.data_dir / "scanners"
        self.backtests_dir = self.data_dir / "backtests"
        self.transcripts_dir = self.data_dir / "transcripts"
        
        # Create directories
        self.scanners_dir.mkdir(exist_ok=True)
        self.backtests_dir.mkdir(exist_ok=True)
        self.transcripts_dir.mkdir(exist_ok=True)
        
        # Initialize transcript library
        self.transcript_library = YouTubeTranscriptLibrary()
        
        # Initialize data structures
        self.videos = self.load_videos()
        self.playlists = self.load_playlists()
        self.methodology = self.load_methodology()
        
    def load_videos(self) -> List[Dict[str, Any]]:
        """Load existing videos from enhanced CSV"""
        if not self.videos_csv.exists():
            return []
        
        videos = []
        with open(self.videos_csv, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                videos.append(row)
        return videos
    
    def load_playlists(self) -> List[Dict[str, Any]]:
        """Load existing playlists from CSV"""
        if not self.playlists_csv.exists():
            return []
        
        playlists = []
        with open(self.playlists_csv, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                playlists.append(row)
        return playlists
    
    def load_methodology(self) -> Dict[str, Any]:
        """Load existing methodology from JSON"""
        if not self.methodology_json.exists():
            return {
                "last_updated": datetime.now().isoformat(),
                "videos_analyzed": 0,
                "playlists_analyzed": 0,
                "scanners_generated": 0,
                "key_components": {
                    "ttm_squeeze": {},
                    "stacked_emas": {},
                    "multi_timeframes": {},
                    "scanner_configs": {},
                    "risk_management": {}
                },
                "examples": [],
                "performance_metrics": [],
                "playlist_insights": {}
            }
        
        with open(self.methodology_json, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def extract_playlist_id(self, playlist_url: str) -> str:
        """Extract YouTube playlist ID from URL"""
        patterns = [
            r'(?:youtube\.com\/playlist\?list=|youtu\.be\/playlist\?list=)([^&\n?#]+)',
            r'list=([^&\n?#]+)',
            r'playlist\?list=([^&\n?#]+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, playlist_url)
            if match:
                return match.group(1)
        return ""
    
    def extract_video_id(self, url: str) -> str:
        """Extract YouTube video ID from URL"""
        return self.transcript_library.extract_video_id(url)
    
    def get_playlist_videos(self, playlist_url: str) -> List[Dict[str, Any]]:
        """Get all videos from a YouTube playlist"""
        playlist_id = self.extract_playlist_id(playlist_url)
        if not playlist_id:
            print(f"Could not extract playlist ID from: {playlist_url}")
            return []
        
        # Use the proper playlist extractor
        try:
            from tools.youtube_playlist_extractor import YouTubePlaylistExtractor
            extractor = YouTubePlaylistExtractor()
            videos = extractor.get_playlist_videos_with_api(playlist_id)
            
            # Convert to our format
            formatted_videos = []
            for video in videos:
                formatted_video = {
                    "title": video.get("title", "Unknown"),
                    "video_id": video.get("video_id", ""),
                    "url": video.get("url", ""),
                    "playlist_id": playlist_id,
                    "description": video.get("description", ""),
                    "position": video.get("position", 0)
                }
                formatted_videos.append(formatted_video)
            
            print(f"✅ Extracted {len(formatted_videos)} videos from playlist: {playlist_id}")
            return formatted_videos
            
        except ImportError:
            print("⚠️  YouTube playlist extractor not available, using fallback")
            return []
    
    def add_video_from_playlist(self, video_data: Dict[str, Any], playlist_id: str):
        """Add a video from a playlist with enhanced metadata"""
        video_id = video_data.get("video_id", "")
        
        # Check if video already exists
        existing = [v for v in self.videos if v.get("video_id") == video_id]
        if existing:
            print(f"Video already exists: {video_data.get('title', 'Unknown')}")
            return
        
        # Get video metadata
        metadata = self.transcript_library.extract_video_metadata(video_id)
        
        # Create enhanced video entry with new structure
        video_entry = {
            "title": video_data.get("title", "Unknown"),
            "video_name": metadata.get("title", video_data.get("title", "Unknown")),
            "link": video_data.get("url", ""),
            "date": metadata.get("upload_date", ""),
            "description": f"From playlist: {playlist_id}",
            "tickers": "",
            "status": "Pending",
            "methodology_type": "Unknown",
            "parameters": "",
            "notes": f"Added from playlist {playlist_id}",
            "playlist_url": f"https://www.youtube.com/playlist?list={playlist_id}",
            "video_id": video_id,
            "analysis_date": "",
            "priority": "Medium",
            "episode_number": video_data.get("position", 0),
            "transcript_available": False,
            "date_from_transcript": ""
        }
        
        self.videos.append(video_entry)
        self.save_videos()
        print(f"Added video from playlist: {video_entry['video_name']}")
    
    def add_video(self, title: str, url: str, date: str = "", description: str = "", 
                  tickers: str = "", methodology_type: str = "Unknown", 
                  parameters: str = "", notes: str = "", playlist_url: str = "",
                  priority: str = "Medium"):
        """Add a new video with enhanced metadata"""
        video_id = self.extract_video_id(url)
        
        # Get video metadata
        metadata = self.transcript_library.extract_video_metadata(video_id)
        
        # Create video data with new structure
        video_data = {
            "title": title,
            "video_name": metadata.get("title", title),
            "link": url,
            "date": date or metadata.get("upload_date", ""),
            "description": description,
            "tickers": tickers,
            "status": "Pending",
            "methodology_type": methodology_type,
            "parameters": parameters,
            "notes": notes,
            "playlist_url": playlist_url,
            "video_id": video_id,
            "analysis_date": "",
            "priority": priority,
            "episode_number": 0,
            "transcript_available": False,
            "date_from_transcript": ""
        }
        
        # Check if video already exists
        existing = [v for v in self.videos if v.get("video_id") == video_id]
        if existing:
            print(f"Video already exists: {title}")
            return
        
        self.videos.append(video_data)
        self.save_videos()
        print(f"Added video: {video_data['video_name']}")
    
    def save_videos(self):
        """Save videos to enhanced CSV with new structure"""
        if not self.videos:
            return
        
        fieldnames = [
            "title", "video_name", "link", "date", "description", "tickers", "status",
            "methodology_type", "parameters", "notes", "playlist_url",
            "video_id", "analysis_date", "priority", "episode_number", 
            "transcript_available", "date_from_transcript"
        ]
        
        # Ensure all videos have the correct field names
        normalized_videos = []
        for video in self.videos:
            normalized_video = {}
            for field in fieldnames:
                normalized_video[field] = video.get(field, "")
            normalized_videos.append(normalized_video)
        
        with open(self.videos_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(normalized_videos)
    
    def save_playlists(self):
        """Save playlists to CSV"""
        if not self.playlists:
            return
        
        fieldnames = ["name", "url", "playlist_id", "description", "added_date", "videos_count", "analyzed"]
        
        with open(self.playlists_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.playlists)
    
    def analyze_video(self, video_id: str) -> Dict[str, Any]:
        """Analyze a video and extract methodology using real transcript"""
        video = next((v for v in self.videos if v.get("video_id") == video_id), None)
        if not video:
            print(f"Video not found: {video_id}")
            return {}
        
        print(f"Analyzing video: {video['video_name']}")
        
        try:
            # Extract real transcript
            transcript = self.transcript_library.get_transcript(video_id, video['video_name'])
            
            if not transcript:
                print(f"Could not extract transcript for {video['video_name']}")
                return {}
            
            # Save transcript to our directory
            our_transcript_path = self.transcripts_dir / f"{video_id}.txt"
            our_transcript_path.write_text(transcript, encoding='utf-8')
            
            # Extract date from transcript
            date_from_transcript = self.transcript_library.extract_date_from_transcript(transcript)
            
            # Analyze transcript for methodology
            methodology = self.extract_methodology_from_transcript(our_transcript_path)
            
            # Update video status
            video["status"] = "Analyzed"
            video["analysis_date"] = datetime.now().isoformat()
            video["transcript_available"] = True
            video["date_from_transcript"] = date_from_transcript or ""
            
            # Update methodology type based on analysis
            if methodology.get("ttm_squeeze"):
                video["methodology_type"] = "TTM_Squeeze"
            elif methodology.get("stacked_emas"):
                video["methodology_type"] = "Stacked_EMA"
            elif methodology.get("multi_timeframes"):
                video["methodology_type"] = "Multi_TF"
            
            # Update parameters
            param_list = []
            if methodology.get("ttm_squeeze"):
                ttm = methodology["ttm_squeeze"]
                if ttm.get("squeeze_dots_required"):
                    param_list.append(f"{ttm['squeeze_dots_required']}_dots")
                if ttm.get("atr_period"):
                    param_list.append(f"ATR_{ttm['atr_period']}")
            
            video["parameters"] = ",".join(param_list)
            
            self.save_videos()
            
            # Update methodology summary
            self.update_methodology_summary(methodology, video)
            
            return {
                "video": video,
                "methodology": methodology,
                "transcript": transcript
            }
            
        except Exception as e:
            print(f"Error analyzing video {video_id}: {e}")
            return {}
    
    def extract_methodology_from_transcript(self, transcript_path: Path) -> Dict[str, Any]:
        """Extract Dr. B's methodology from transcript"""
        transcript = transcript_path.read_text(encoding='utf-8')
        
        methodology = {
            "ttm_squeeze": self.extract_ttm_squeeze_params(transcript),
            "stacked_emas": self.extract_stacked_ema_params(transcript),
            "multi_timeframes": self.extract_timeframe_params(transcript),
            "scanner_filters": self.extract_scanner_filters(transcript),
            "risk_management": self.extract_risk_params(transcript),
            "examples": self.extract_examples(transcript)
        }
        
        return methodology
    
    def extract_ttm_squeeze_params(self, transcript: str) -> Dict[str, Any]:
        """Extract TTM Squeeze parameters from transcript"""
        params = {}
        
        # Look for squeeze dot requirements
        dot_patterns = [
            r"(\d+)\s*dot.*squeeze",
            r"squeeze.*(\d+)\s*dot",
            r"(\d+)\s*consecutive.*squeeze"
        ]
        
        for pattern in dot_patterns:
            match = re.search(pattern, transcript, re.IGNORECASE)
            if match:
                params["squeeze_dots_required"] = int(match.group(1))
                break
        
        # Look for ATR parameters
        atr_patterns = [
            r"ATR.*(\d+)",
            r"(\d+).*ATR",
            r"minimum.*ATR.*(\d+)"
        ]
        
        for pattern in atr_patterns:
            match = re.search(pattern, transcript, re.IGNORECASE)
            if match:
                params["atr_period"] = int(match.group(1))
                break
        
        # Look for volume requirements
        volume_patterns = [
            r"(\d+[kKmM])\s*volume",
            r"volume.*(\d+[kKmM])",
            r"minimum.*volume.*(\d+)"
        ]
        
        for pattern in volume_patterns:
            match = re.search(pattern, transcript, re.IGNORECASE)
            if match:
                params["min_volume"] = self.parse_volume(match.group(1))
                break
        
        return params
    
    def extract_stacked_ema_params(self, transcript: str) -> Dict[str, Any]:
        """Extract stacked EMA parameters from transcript"""
        params = {}
        
        # Look for EMA periods
        ema_patterns = [
            r"(\d+)\s*EMA",
            r"EMA\s*(\d+)",
            r"(\d+)\s*period.*EMA"
        ]
        
        ema_periods = []
        for pattern in ema_patterns:
            matches = re.findall(pattern, transcript, re.IGNORECASE)
            for match in matches:
                period = int(match)
                if period not in ema_periods:
                    ema_periods.append(period)
        
        if ema_periods:
            params["ema_periods"] = sorted(ema_periods)
        
        # Look for EMA alignment conditions
        if re.search(r"stacked.*EMA", transcript, re.IGNORECASE):
            params["stacked_alignment"] = True
        
        if re.search(r"EMA.*crossover", transcript, re.IGNORECASE):
            params["crossover_signals"] = True
        
        return params
    
    def extract_timeframe_params(self, transcript: str) -> Dict[str, Any]:
        """Extract multi-timeframe parameters"""
        params = {}
        
        # Look for timeframes
        timeframe_patterns = [
            r"(\d+[mh])\s*timeframe",
            r"(\d+)\s*minute",
            r"(\d+)\s*hour",
            r"daily.*timeframe",
            r"weekly.*timeframe"
        ]
        
        timeframes = []
        for pattern in timeframe_patterns:
            matches = re.findall(pattern, transcript, re.IGNORECASE)
            for match in matches:
                if match not in timeframes:
                    timeframes.append(match)
        
        if timeframes:
            params["timeframes"] = timeframes
        
        # Look for confirmation patterns
        if re.search(r"higher.*timeframe.*confirmation", transcript, re.IGNORECASE):
            params["htf_confirmation"] = True
        
        if re.search(r"lower.*timeframe.*entry", transcript, re.IGNORECASE):
            params["ltf_entry"] = True
        
        return params
    
    def extract_scanner_filters(self, transcript: str) -> Dict[str, Any]:
        """Extract scanner filter parameters"""
        filters = {}
        
        # Price filters
        price_match = re.search(r"price.*(\d+)", transcript, re.IGNORECASE)
        if price_match:
            filters["min_price"] = float(price_match.group(1))
        
        # Market cap filters
        cap_match = re.search(r"market.*cap.*(\d+[kKmMbB])", transcript, re.IGNORECASE)
        if cap_match:
            filters["min_market_cap"] = self.parse_volume(cap_match.group(1))
        
        # Sector filters
        sectors = ["tech", "healthcare", "financial", "energy", "consumer"]
        for sector in sectors:
            if re.search(sector, transcript, re.IGNORECASE):
                filters["sectors"] = filters.get("sectors", []) + [sector]
        
        return filters
    
    def extract_risk_params(self, transcript: str) -> Dict[str, Any]:
        """Extract risk management parameters"""
        risk = {}
        
        # Stop loss
        sl_match = re.search(r"stop.*loss.*(\d+)%", transcript, re.IGNORECASE)
        if sl_match:
            risk["stop_loss_pct"] = float(sl_match.group(1)) / 100
        
        # Position sizing
        size_match = re.search(r"(\d+)%.*risk", transcript, re.IGNORECASE)
        if size_match:
            risk["risk_per_trade"] = float(size_match.group(1)) / 100
        
        # Profit targets
        pt_match = re.search(r"profit.*target.*(\d+)%", transcript, re.IGNORECASE)
        if pt_match:
            risk["profit_target_pct"] = float(pt_match.group(1)) / 100
        
        return risk
    
    def extract_examples(self, transcript: str) -> List[Dict[str, Any]]:
        """Extract trading examples from transcript"""
        examples = []
        
        # Look for ticker mentions
        ticker_pattern = r'\b[A-Z]{1,5}\b'
        tickers = re.findall(ticker_pattern, transcript)
        
        # Filter out common words that aren't tickers
        common_words = ['THE', 'AND', 'FOR', 'ARE', 'BUT', 'NOT', 'YOU', 'ALL', 'CAN', 'HAD', 'HER', 'WAS', 'ONE', 'OUR', 'OUT', 'DAY', 'GET', 'HAS', 'HIM', 'HIS', 'HOW', 'MAN', 'NEW', 'NOW', 'OLD', 'SEE', 'TWO', 'WAY', 'WHO', 'BOY', 'DID', 'ITS', 'LET', 'PUT', 'SAY', 'SHE', 'TOO', 'USE']
        
        tickers = [t for t in tickers if t not in common_words and len(t) >= 2]
        
        for ticker in tickers[:10]:  # Limit to first 10
            examples.append({
                "ticker": ticker,
                "context": "Mentioned in transcript"
            })
        
        return examples
    
    def parse_volume(self, volume_str: str) -> int:
        """Parse volume string to number"""
        volume_str = volume_str.upper()
        if 'K' in volume_str:
            return int(volume_str.replace('K', '')) * 1000
        elif 'M' in volume_str:
            return int(volume_str.replace('M', '')) * 1000000
        elif 'B' in volume_str:
            return int(volume_str.replace('B', '')) * 1000000000
        else:
            return int(volume_str)
    
    def update_methodology_summary(self, methodology: Dict[str, Any], video: Dict[str, Any]):
        """Update the overall methodology summary"""
        self.methodology["videos_analyzed"] += 1
        self.methodology["last_updated"] = datetime.now().isoformat()
        
        # Merge key components
        for component, data in methodology.items():
            if component in self.methodology["key_components"]:
                self.methodology["key_components"][component].update(data)
        
        # Add examples
        if methodology.get("examples"):
            self.methodology["examples"].extend(methodology["examples"])
        
        # Save updated methodology
        with open(self.methodology_json, 'w', encoding='utf-8') as f:
            json.dump(self.methodology, f, indent=2)
    
    def run_analysis_pipeline(self):
        """Run the complete analysis pipeline on all unanalyzed videos"""
        unanalyzed = [v for v in self.videos if v.get("status") == "Pending"]
        
        print(f"Found {len(unanalyzed)} unanalyzed videos")
        
        for i, video in enumerate(unanalyzed, 1):
            print(f"\n[{i}/{len(unanalyzed)}] Analyzing: {video['video_name']}")
            result = self.analyze_video(video['video_id'])
            
            if result:
                print(f"✅ Successfully analyzed: {video['video_name']}")
            else:
                print(f"❌ Failed to analyze: {video['video_name']}")
        
        print(f"\nAnalysis complete! Check {self.data_dir} for results.")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the tracker"""
        stats = {
            "total_videos": len(self.videos),
            "total_playlists": len(self.playlists),
            "analyzed_videos": len([v for v in self.videos if v.get("status") == "Analyzed"]),
            "pending_videos": len([v for v in self.videos if v.get("status") == "Pending"]),
            "videos_with_transcripts": len([v for v in self.videos if v.get("transcript_available")]),
            "methodology_types": {},
            "priority_breakdown": {},
            "playlist_breakdown": {}
        }
        
        # Count methodology types
        for video in self.videos:
            mtype = video.get("methodology_type", "Unknown")
            stats["methodology_types"][mtype] = stats["methodology_types"].get(mtype, 0) + 1
        
        # Count priorities
        for video in self.videos:
            priority = video.get("priority", "Medium")
            stats["priority_breakdown"][priority] = stats["priority_breakdown"].get(priority, 0) + 1
        
        # Count playlists
        for video in self.videos:
            playlist_url = video.get("playlist_url", "")
            if playlist_url:
                stats["playlist_breakdown"][playlist_url] = stats["playlist_breakdown"].get(playlist_url, 0) + 1
        
        return stats

def main():
    """Main function to demonstrate usage"""
    tracker = EnhancedDrBMethodologyTrackerV2()
    
    # Show statistics
    stats = tracker.get_statistics()
    print("📊 Dr. B Methodology Tracker V2 Statistics")
    print("=" * 50)
    print(f"Total Videos: {stats['total_videos']}")
    print(f"Total Playlists: {stats['total_playlists']}")
    print(f"Analyzed Videos: {stats['analyzed_videos']}")
    print(f"Pending Videos: {stats['pending_videos']}")
    print(f"Videos with Transcripts: {stats['videos_with_transcripts']}")
    
    print("\nMethodology Types:")
    for mtype, count in stats['methodology_types'].items():
        print(f"  {mtype}: {count}")
    
    print("\nPriority Breakdown:")
    for priority, count in stats['priority_breakdown'].items():
        print(f"  {priority}: {count}")
    
    # Run analysis pipeline
    print("\n🚀 Running analysis pipeline...")
    tracker.run_analysis_pipeline()

if __name__ == "__main__":
    main()
