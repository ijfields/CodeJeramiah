#!/usr/bin/env python3
"""
Enhanced Dr. B Methodology Tracker

This tool automatically extracts, analyzes, and enhances Dr. B's trading methodology
from YouTube videos and playlists, including:
- Playlist extraction and management
- Enhanced CSV structure support
- Transcript extraction and analysis
- Scanner configuration generation
- Multi-timeframe strategy creation
- Stacked EMA parameter extraction
- Backtesting strategy generation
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

from tools.robust_transcript_extractor import RobustTranscriptExtractor
from tools.improved_ttm_squeeze_scanner import ImprovedTtmSqueezeScannerStrategy

class EnhancedDrBMethodologyTracker:
    """
    Enhanced automated tracker for Dr. B's trading methodology with playlist support
    """
    
    def __init__(self, data_dir: str = "examples/dr b"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # File paths
        self.videos_csv = self.data_dir / "enhanced_list.csv"
        self.playlists_csv = self.data_dir / "playlists.csv"
        self.methodology_json = self.data_dir / "methodology.json"
        self.scanners_dir = self.data_dir / "scanners"
        self.backtests_dir = self.data_dir / "backtests"
        self.transcripts_dir = self.data_dir / "transcripts"
        
        # Create directories
        self.scanners_dir.mkdir(exist_ok=True)
        self.backtests_dir.mkdir(exist_ok=True)
        self.transcripts_dir.mkdir(exist_ok=True)
        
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
        # Handle both playlist URLs and video URLs with playlist parameter
        patterns = [
            r'(?:youtube\.com\/playlist\?list=|youtu\.be\/playlist\?list=)([^&\n?#]+)',
            r'list=([^&\n?#]+)',  # Extract list parameter from any URL
            r'playlist\?list=([^&\n?#]+)'  # Alternative pattern
        ]
        
        for pattern in patterns:
            match = re.search(pattern, playlist_url)
            if match:
                return match.group(1)
        return ""
    
    def extract_video_id(self, url: str) -> str:
        """Extract YouTube video ID from URL"""
        pattern = r'(?:youtube\.com\/watch\?v=|youtu\.be\/)([^&\n?#]+)'
        match = re.search(pattern, url)
        return match.group(1) if match else ""
    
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
            # Fallback to placeholder structure
            return [
                {
                    "title": "Dr. B TTM Squeeze Video 1",
                    "video_id": "video1_id",
                    "url": f"https://www.youtube.com/watch?v=video1_id",
                    "playlist_id": playlist_id
                },
                {
                    "title": "Dr. B EMA Strategy Video 2", 
                    "video_id": "video2_id",
                    "url": f"https://www.youtube.com/watch?v=video2_id",
                    "playlist_id": playlist_id
                }
            ]
    
    def add_playlist(self, playlist_url: str, name: str = "", description: str = ""):
        """Add a new playlist to track"""
        playlist_id = self.extract_playlist_id(playlist_url)
        
        playlist_data = {
            "name": name or f"Dr. B Playlist {len(self.playlists) + 1}",
            "url": playlist_url,
            "playlist_id": playlist_id,
            "description": description,
            "added_date": datetime.now().isoformat(),
            "videos_count": 0,
            "analyzed": False
        }
        
        # Check if playlist already exists
        existing = [p for p in self.playlists if p.get("playlist_id") == playlist_id]
        if existing:
            print(f"Playlist already exists: {playlist_data['name']}")
            return
        
        self.playlists.append(playlist_data)
        self.save_playlists()
        print(f"Added playlist: {playlist_data['name']}")
        
        # Optionally fetch and add videos from playlist
        videos = self.get_playlist_videos(playlist_url)
        for video in videos:
            self.add_video_from_playlist(video, playlist_id)
    
    def add_video_from_playlist(self, video_data: Dict[str, Any], playlist_id: str):
        """Add a video from a playlist with enhanced metadata"""
        video_id = video_data.get("video_id", "")
        
        # Check if video already exists
        existing = [v for v in self.videos if v.get("video_id") == video_id]
        if existing:
            print(f"Video already exists: {video_data.get('title', 'Unknown')}")
            return
        
        # Create enhanced video entry with lowercase field names
        video_entry = {
            "title": video_data.get("title", "Unknown"),
            "link": video_data.get("url", ""),
            "date": "",
            "description": f"From playlist: {playlist_id}",
            "tickers": "",
            "status": "Pending",
            "methodology_type": "Unknown",
            "parameters": "",
            "notes": f"Added from playlist {playlist_id}",
            "playlist_url": f"https://www.youtube.com/playlist?list={playlist_id}",
            "video_id": video_id,
            "analysis_date": "",
            "priority": "Medium"
        }
        
        self.videos.append(video_entry)
        self.save_videos()
        print(f"Added video from playlist: {video_entry['title']}")
    
    def add_video(self, title: str, url: str, date: str = "", description: str = "", 
                  tickers: str = "", methodology_type: str = "Unknown", 
                  parameters: str = "", notes: str = "", playlist_url: str = "",
                  priority: str = "Medium"):
        """Add a new video with enhanced metadata"""
        video_id = self.extract_video_id(url)
        
        # Create video data with lowercase field names to match CSV
        video_data = {
            "title": title,
            "link": url,
            "date": date,
            "description": description,
            "tickers": tickers,
            "status": "Pending",
            "methodology_type": methodology_type,
            "parameters": parameters,
            "notes": notes,
            "playlist_url": playlist_url,
            "video_id": video_id,
            "analysis_date": "",
            "priority": priority
        }
        
        # Check if video already exists
        existing = [v for v in self.videos if v.get("video_id") == video_id]
        if existing:
            print(f"Video already exists: {title}")
            return
        
        self.videos.append(video_data)
        self.save_videos()
        print(f"Added video: {title}")
    
    def save_videos(self):
        """Save videos to enhanced CSV"""
        if not self.videos:
            return
        
        fieldnames = [
            "title", "link", "date", "description", "tickers", "status",
            "methodology_type", "parameters", "notes", "playlist_url",
            "video_id", "analysis_date", "priority"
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
    
    def analyze_playlist(self, playlist_id: str) -> Dict[str, Any]:
        """Analyze all videos in a playlist"""
        playlist = next((p for p in self.playlists if p["playlist_id"] == playlist_id), None)
        if not playlist:
            print(f"Playlist not found: {playlist_id}")
            return {}
        
        print(f"Analyzing playlist: {playlist['name']}")
        
        # Get videos from this playlist
        playlist_videos = [v for v in self.videos if v.get("playlist_url", "").endswith(playlist_id)]
        
        results = {
            "playlist": playlist,
            "videos_analyzed": 0,
            "methodologies_found": [],
            "common_patterns": {},
            "scanners_generated": 0
        }
        
        for video in playlist_videos:
            print(f"  Analyzing video: {video['title']}")
            analysis = self.analyze_video(video["video_id"])
            if analysis:
                results["videos_analyzed"] += 1
                results["methodologies_found"].append(analysis["methodology"])
                
                # Generate scanner for this video
                scanner_path = self.generate_enhanced_scanner(video["video_id"])
                if scanner_path:
                    results["scanners_generated"] += 1
        
        # Update playlist status
        playlist["analyzed"] = True
        playlist["videos_count"] = len(playlist_videos)
        playlist["analysis_date"] = datetime.now().isoformat()
        
        self.save_playlists()
        
        # Find common patterns across playlist
        results["common_patterns"] = self.find_common_patterns(results["methodologies_found"])
        
        return results
    
    def find_common_patterns(self, methodologies: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Find common patterns across multiple methodologies"""
        patterns = {
            "ttm_squeeze": {},
            "stacked_emas": {},
            "multi_timeframes": {},
            "risk_management": {}
        }
        
        # Aggregate parameters across all methodologies
        for methodology in methodologies:
            for component, data in methodology.items():
                if component in patterns:
                    for key, value in data.items():
                        if key not in patterns[component]:
                            patterns[component][key] = []
                        if value not in patterns[component][key]:
                            patterns[component][key].append(value)
        
        # Find most common values
        for component in patterns:
            for key, values in patterns[component].items():
                if len(values) == 1:
                    patterns[component][key] = values[0]  # Single value
                elif len(values) > 1:
                    # Keep as list for multiple values
                    patterns[component][key] = values
        
        return patterns
    
    def analyze_video(self, video_id: str) -> Dict[str, Any]:
        """Analyze a video and extract methodology"""
        video = next((v for v in self.videos if v.get("video_id") == video_id), None)
        if not video:
            print(f"Video not found: {video_id}")
            return {}
        
        print(f"Analyzing video: {video['title']}")
        
        # Use robust transcript extractor to extract methodology
        extractor = RobustTranscriptExtractor()
        
        try:
            # Extract transcript
            video_id = video.get("video_id", "")
            if not video_id:
                print(f"No video ID found for {video['title']}")
                return {}
            
            transcript = extractor.get_transcript(video_id, video['title'], use_mock=True)
            if not transcript:
                print(f"Could not extract transcript for {video['title']}")
                return {}
            
            # Save transcript to our directory
            our_transcript_path = self.transcripts_dir / f"{video_id}.txt"
            our_transcript_path.write_text(transcript, encoding='utf-8')
            
            # Analyze transcript for methodology
            methodology = self.extract_methodology_from_transcript(our_transcript_path)
            
            # Also get scanner configuration from transcript
            scanner_config = extractor.analyze_transcript_for_scanner(transcript)
            
            # Generate enhanced scanner configuration
            enhanced_scanner_config = self.generate_scanner_config(methodology, video)
            # Merge with transcript-based config
            enhanced_scanner_config['parameters'].update(scanner_config.get('filters', {}))
            enhanced_scanner_config['parameters'].update(scanner_config.get('risk_management', {}))
            scanner_config = enhanced_scanner_config
            
            # Update video status
            video["status"] = "Analyzed"
            video["analysis_date"] = datetime.now().isoformat()
            video["methodology"] = methodology
            video["scanner_config"] = scanner_config
            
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
                "scanner_config": scanner_config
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
    
    def generate_scanner_config(self, methodology: Dict[str, Any], video: Dict[str, Any]) -> Dict[str, Any]:
        """Generate scanner configuration from methodology"""
        config = {
            "name": f"DrB_{video['video_id']}",
            "description": f"Scanner based on {video['title']}",
            "parameters": {}
        }
        
        # TTM Squeeze parameters
        if methodology.get("ttm_squeeze"):
            ttm = methodology["ttm_squeeze"]
            config["parameters"].update({
                "squeeze_dots_required": ttm.get("squeeze_dots_required", 5),
                "atr_period": ttm.get("atr_period", 14),
                "min_volume": ttm.get("min_volume", 500000)
            })
        
        # Risk management
        if methodology.get("risk_management"):
            risk = methodology["risk_management"]
            config["parameters"].update({
                "stop_loss_pct": risk.get("stop_loss_pct", 0.02),
                "risk_per_trade": risk.get("risk_per_trade", 0.02),
                "profit_target_pct": risk.get("profit_target_pct", 0.04)
            })
        
        # Scanner filters
        if methodology.get("scanner_filters"):
            filters = methodology["scanner_filters"]
            config["parameters"].update({
                "min_price": filters.get("min_price", 10.0),
                "sectors": filters.get("sectors", [])
            })
        
        return config
    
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
    
    def generate_enhanced_scanner(self, video_id: str) -> Path:
        """Generate an enhanced scanner based on video analysis"""
        analysis = self.analyze_video(video_id)
        if not analysis:
            return None
        
        video = analysis["video"]
        scanner_config = analysis["scanner_config"]
        
        # Create enhanced scanner strategy
        scanner_path = self.scanners_dir / f"drb_scanner_{video_id}.py"
        
        # Generate scanner code
        scanner_code = self.generate_scanner_code(scanner_config, analysis["methodology"])
        
        with open(scanner_path, 'w', encoding='utf-8') as f:
            f.write(scanner_code)
        
        print(f"Generated enhanced scanner: {scanner_path}")
        return scanner_path
    
    def generate_scanner_code(self, config: Dict[str, Any], methodology: Dict[str, Any]) -> str:
        """Generate scanner code based on configuration and methodology"""
        
        # Extract parameters
        params = config.get("parameters", {})
        
        # Generate parameter string
        param_str = ",\n        ".join([f'"{k}": {repr(v)}' for k, v in params.items()])
        
        code = f'''#!/usr/bin/env python3
"""
Dr. B Enhanced Scanner - {config['name']}

{config['description']}

Generated from methodology analysis:
- TTM Squeeze: {methodology.get('ttm_squeeze', {})}
- Stacked EMAs: {methodology.get('stacked_emas', {})}
- Multi-timeframes: {methodology.get('multi_timeframes', {})}
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

from tools.improved_ttm_squeeze_scanner import ImprovedTtmSqueezeScannerStrategy

class DrBEnhancedScanner(ImprovedTtmSqueezeScannerStrategy):
    """
    Enhanced scanner based on Dr. B's methodology
    """
    
    parameters = {{
        {param_str}
    }}
    
    def initialize(self, parameters=None):
        super().initialize(parameters)
        print(f"[green]Dr. B Enhanced Scanner initialized[/green]")
        print(f"[blue]Based on methodology analysis[/blue]")
    
    def on_trading_iteration(self):
        """Enhanced trading logic with Dr. B's methodology"""
        # Run standard scanner
        super().on_trading_iteration()
        
        # Add Dr. B specific enhancements
        self.apply_dr_b_enhancements()
    
    def apply_dr_b_enhancements(self):
        """Apply Dr. B specific enhancements"""
        # Add stacked EMA analysis
        if self.methodology.get('stacked_emas'):
            self.analyze_stacked_emas()
        
        # Add multi-timeframe confirmation
        if self.methodology.get('multi_timeframes'):
            self.check_multi_timeframe_confirmation()
    
    def analyze_stacked_emas(self):
        """Analyze stacked EMA alignment"""
        # Implementation for stacked EMA analysis
        pass
    
    def check_multi_timeframe_confirmation(self):
        """Check multi-timeframe confirmation"""
        # Implementation for multi-timeframe analysis
        pass

if __name__ == "__main__":
    # Run the enhanced scanner
    scanner = DrBEnhancedScanner()
    scanner.run()
'''
        
        return code
    
    def create_backtest_strategy(self, video_id: str) -> Path:
        """Create a backtesting strategy based on video analysis"""
        analysis = self.analyze_video(video_id)
        if not analysis:
            return None
        
        video = analysis["video"]
        methodology = analysis["methodology"]
        
        # Create backtest strategy
        strategy_path = self.backtests_dir / f"drb_backtest_{video_id}.py"
        
        # Generate backtest code
        backtest_code = self.generate_backtest_code(video, methodology)
        
        with open(strategy_path, 'w', encoding='utf-8') as f:
            f.write(backtest_code)
        
        print(f"Generated backtest strategy: {strategy_path}")
        return strategy_path
    
    def generate_backtest_code(self, video: Dict[str, Any], methodology: Dict[str, Any]) -> str:
        """Generate backtest code based on video and methodology"""
        
        code = f'''#!/usr/bin/env python3
"""
Dr. B Backtest Strategy - {video['title']}

Backtesting strategy based on Dr. B's methodology from:
{video['link']}

Methodology Components:
- TTM Squeeze: {methodology.get('ttm_squeeze', {})}
- Stacked EMAs: {methodology.get('stacked_emas', {})}
- Multi-timeframes: {methodology.get('multi_timeframes', {})}
- Risk Management: {methodology.get('risk_management', {})}
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

from tools.improved_ttm_squeeze_scanner import ImprovedTtmSqueezeScannerStrategy
from datetime import datetime, timedelta

class DrBBacktestStrategy(ImprovedTtmSqueezeScannerStrategy):
    """
    Backtesting strategy based on Dr. B's methodology
    """
    
    def initialize(self, parameters=None):
        super().initialize(parameters)
        print(f"[green]Dr. B Backtest Strategy initialized[/green]")
        print(f"[blue]Testing methodology from: {video['title']}[/blue]")
    
    def on_trading_iteration(self):
        """Backtesting logic with Dr. B's methodology"""
        # Run standard scanner logic
        super().on_trading_iteration()
        
        # Add methodology-specific enhancements
        self.apply_methodology_enhancements()
    
    def apply_methodology_enhancements(self):
        """Apply Dr. B methodology enhancements"""
        # Add your methodology-specific logic here
        pass

if __name__ == "__main__":
    from lumibot.backtesting import PolygonDataBacktesting
    from lumibot.entities import TradingFee
    
    # Backtest parameters
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2023, 12, 31)
    trading_fee = TradingFee(percent_fee=0.001)
    
    # Run backtest
    DrBBacktestStrategy.backtest(
        PolygonDataBacktesting,
        start_date,
        end_date,
        benchmark_asset="SPY",
        buy_trading_fees=[trading_fee],
        sell_trading_fees=[trading_fee],
        name=f"DrB_{video['video_id']}_Backtest"
    )
'''
        
        return code
    
    def run_analysis_pipeline(self):
        """Run the complete analysis pipeline on all unanalyzed videos"""
        unanalyzed = [v for v in self.videos if v.get("status") == "Pending"]
        
        print(f"Found {len(unanalyzed)} unanalyzed videos")
        
        for video in unanalyzed:
            print(f"\nAnalyzing: {video['title']}")
            self.analyze_video(video['video_id'])
            
            # Generate enhanced scanner
            self.generate_enhanced_scanner(video['video_id'])
            
            # Generate backtest strategy
            self.create_backtest_strategy(video['video_id'])
        
        print(f"\nAnalysis complete! Check {self.data_dir} for results.")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the tracker"""
        stats = {
            "total_videos": len(self.videos),
            "total_playlists": len(self.playlists),
            "analyzed_videos": len([v for v in self.videos if v.get("status") == "Analyzed"]),
            "pending_videos": len([v for v in self.videos if v.get("status") == "Pending"]),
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
    tracker = EnhancedDrBMethodologyTracker()
    
    # Show statistics
    stats = tracker.get_statistics()
    print("📊 Dr. B Methodology Tracker Statistics")
    print("=" * 50)
    print(f"Total Videos: {stats['total_videos']}")
    print(f"Total Playlists: {stats['total_playlists']}")
    print(f"Analyzed Videos: {stats['analyzed_videos']}")
    print(f"Pending Videos: {stats['pending_videos']}")
    
    print("\nMethodology Types:")
    for mtype, count in stats['methodology_types'].items():
        print(f"  {mtype}: {count}")
    
    print("\nPriority Breakdown:")
    for priority, count in stats['priority_breakdown'].items():
        print(f"  {priority}: {count}")
    
    # Add example playlist
    print("\n📹 Adding example playlist...")
    tracker.add_playlist(
        "https://www.youtube.com/playlist?list=PLDrB_Playlist",
        "Dr. B TTM Squeeze Collection",
        "Complete collection of Dr. B's TTM Squeeze videos"
    )
    
    # Run analysis pipeline
    print("\n🚀 Running analysis pipeline...")
    tracker.run_analysis_pipeline()

if __name__ == "__main__":
    main()
