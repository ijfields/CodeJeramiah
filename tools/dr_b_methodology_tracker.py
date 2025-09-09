#!/usr/bin/env python3
"""
Dr. B Methodology Tracker

This tool automatically extracts, analyzes, and enhances Dr. B's trading methodology
from YouTube videos, including:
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
from typing import Dict, List, Optional, Any
import pandas as pd

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from tools.transcript_scanner import TranscriptScanner
from tools.improved_ttm_squeeze_scanner import ImprovedTtmSqueezeScannerStrategy

class DrBMethodologyTracker:
    """
    Automated tracker for Dr. B's trading methodology
    """
    
    def __init__(self, data_dir: str = "examples/dr b"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # File paths
        self.videos_csv = self.data_dir / "videos.csv"
        self.methodology_json = self.data_dir / "methodology.json"
        self.scanners_dir = self.data_dir / "scanners"
        self.backtests_dir = self.data_dir / "backtests"
        
        # Create directories
        self.scanners_dir.mkdir(exist_ok=True)
        self.backtests_dir.mkdir(exist_ok=True)
        
        # Initialize data structures
        self.videos = self.load_videos()
        self.methodology = self.load_methodology()
        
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
    
    def load_methodology(self) -> Dict[str, Any]:
        """Load existing methodology from JSON"""
        if not self.methodology_json.exists():
            return {
                "last_updated": datetime.now().isoformat(),
                "videos_analyzed": 0,
                "scanners_generated": 0,
                "key_components": {
                    "ttm_squeeze": {},
                    "stacked_emas": {},
                    "multi_timeframes": {},
                    "scanner_configs": {},
                    "risk_management": {}
                },
                "examples": [],
                "performance_metrics": []
            }
        
        with open(self.methodology_json, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def add_video(self, title: str, url: str, date: str = "", description: str = "", tickers: str = ""):
        """Add a new video to track"""
        video_id = self.extract_video_id(url)
        
        video_data = {
            "title": title,
            "url": url,
            "video_id": video_id,
            "date": date,
            "description": description,
            "tickers": tickers,
            "analyzed": False,
            "added_date": datetime.now().isoformat()
        }
        
        # Check if video already exists
        existing = [v for v in self.videos if v.get("video_id") == video_id]
        if existing:
            print(f"Video already exists: {title}")
            return
        
        self.videos.append(video_data)
        self.save_videos()
        print(f"Added video: {title}")
    
    def extract_video_id(self, url: str) -> str:
        """Extract YouTube video ID from URL"""
        import re
        pattern = r'(?:youtube\.com\/watch\?v=|youtu\.be\/)([^&\n?#]+)'
        match = re.search(pattern, url)
        return match.group(1) if match else ""
    
    def save_videos(self):
        """Save videos to CSV"""
        if not self.videos:
            return
        
        fieldnames = ["title", "url", "video_id", "date", "description", "tickers", "analyzed", "added_date"]
        
        with open(self.videos_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.videos)
    
    def analyze_video(self, video_id: str) -> Dict[str, Any]:
        """Analyze a video and extract methodology"""
        video = next((v for v in self.videos if v["video_id"] == video_id), None)
        if not video:
            print(f"Video not found: {video_id}")
            return {}
        
        print(f"Analyzing video: {video['title']}")
        
        # Use transcript scanner to extract methodology
        scanner = TranscriptScanner()
        
        try:
            # Extract transcript
            transcript_path = scanner.extract_transcript(video["url"])
            if not transcript_path.exists():
                print(f"Could not extract transcript for {video['title']}")
                return {}
            
            # Analyze transcript for methodology
            methodology = self.extract_methodology_from_transcript(transcript_path)
            
            # Generate scanner configuration
            scanner_config = self.generate_scanner_config(methodology, video)
            
            # Update video status
            video["analyzed"] = True
            video["analysis_date"] = datetime.now().isoformat()
            video["methodology"] = methodology
            video["scanner_config"] = scanner_config
            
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
{video['url']}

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
        unanalyzed = [v for v in self.videos if not v.get("analyzed", False)]
        
        print(f"Found {len(unanalyzed)} unanalyzed videos")
        
        for video in unanalyzed:
            print(f"\nAnalyzing: {video['title']}")
            self.analyze_video(video['video_id'])
            
            # Generate enhanced scanner
            self.generate_enhanced_scanner(video['video_id'])
            
            # Generate backtest strategy
            self.create_backtest_strategy(video['video_id'])
        
        print(f"\nAnalysis complete! Check {self.data_dir} for results.")

def main():
    """Main function to demonstrate usage"""
    tracker = DrBMethodologyTracker()
    
    # Add your existing videos
    tracker.add_video(
        "Dr B TTM",
        "https://www.youtube.com/watch?v=S1B86tuxSyw",
        description="TTM Squeeze methodology"
    )
    
    tracker.add_video(
        "20k Profits Using this Custom Scan",
        "https://www.youtube.com/watch?v=sbX2Li3SS6E",
        "july,21,2021",
        "Custom scan methodology",
        "TEAM,SQ"
    )
    
    # Run analysis pipeline
    tracker.run_analysis_pipeline()

if __name__ == "__main__":
    main()
