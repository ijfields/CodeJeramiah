from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, parse_qs

import requests
from rich import print as rprint
from rich.console import Console
from rich.table import Table

# Local imports
sys.path.append(str(Path(__file__).resolve().parents[1]))
from agents import researcher, architect, coder_lumibot, evaluator, fixer, deployer, error_fixer  # type: ignore


@dataclass
class ScannerResult:
    video_id: str
    transcript_path: Path
    spec_path: Path
    strategy_path: Path
    scanner_config: Dict[str, Any]
    opportunities: List[Dict[str, Any]]


class TranscriptScanner:
    """Extract YouTube transcripts and generate TTM Squeeze scanner strategies"""
    
    def __init__(self):
        self.console = Console()
        
    def extract_video_id(self, url: str) -> str:
        """Extract video ID from YouTube URL"""
        parsed = urlparse(url)
        if parsed.hostname in ['youtube.com', 'www.youtube.com']:
            if parsed.path == '/watch':
                return parse_qs(parsed.query)['v'][0]
        elif parsed.hostname == 'youtu.be':
            return parsed.path[1:]
        raise ValueError(f"Invalid YouTube URL: {url}")
    
    def get_transcript(self, video_id: str) -> str:
        """Get transcript using yt-dlp"""
        try:
            # Create transcripts directory
            transcripts_dir = Path("transcripts")
            transcripts_dir.mkdir(exist_ok=True)
            
            self.console.print(f"Getting transcript for video: {video_id}")
            
            # Use yt-dlp to extract transcript (VTT format)
            cmd = [
                "yt-dlp",
                "--write-auto-sub",
                "--skip-download",
                "--sub-format", "vtt",
                "--output", f"{transcripts_dir}/%(id)s.%(ext)s",
                f"https://www.youtube.com/watch?v={video_id}"
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            
            if result.returncode != 0:
                raise Exception(f"yt-dlp failed: {result.stderr}")
            
            # Look for the generated VTT file
            transcript_file = transcripts_dir / f"{video_id}.en.vtt"
            if not transcript_file.exists():
                # Try without language code
                transcript_file = transcripts_dir / f"{video_id}.vtt"
            
            if transcript_file.exists():
                vtt_content = transcript_file.read_text(encoding='utf-8')
                # Convert VTT to plain text
                transcript = self._vtt_to_text(vtt_content)
                self.console.print(f"Successfully extracted transcript ({len(transcript)} chars)")
                return transcript
            else:
                raise Exception(f"Transcript file not found: {transcript_file}")
                
        except subprocess.TimeoutExpired:
            raise Exception("yt-dlp timed out")
        except Exception as e:
            raise Exception(f"Error extracting transcript: {e}")
    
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
                import re
                line = re.sub(r'<[^>]+>', '', line)
                text_lines.append(line)
        
        return ' '.join(text_lines)
    
    def extract_transcript(self, url: str) -> str:
        """Extract transcript from YouTube URL - alias for compatibility"""
        video_id = self.extract_video_id(url)
        return self.get_transcript(video_id)
    
    def analyze_transcript_for_scanner(self, transcript: str) -> Dict[str, Any]:
        """Analyze transcript for TTM Squeeze scanner setup instructions"""
        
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
            'timeframe': '1h',  # Default
            'filters': {},
            'entry_conditions': [],
            'exit_conditions': [],
            'universe': [],
            'risk_management': {},
            'scanner_settings': {},
            'source': 'youtube_transcript'
        }
        
        transcript_lower = transcript.lower()
        
        # Extract indicators
        for indicator in scanner_keywords['indicators']:
            if indicator in transcript_lower:
                config['indicators'].append(indicator)
        
        # Extract timeframe with more sophisticated detection
        timeframe_patterns = [
            (r'(\d+)\s*hour', lambda m: f"{m.group(1)}h"),
            (r'(\d+)\s*min', lambda m: f"{m.group(1)}m"),
            (r'(\d+)\s*minute', lambda m: f"{m.group(1)}m"),
            (r'daily', lambda m: "1d"),
            (r'weekly', lambda m: "1w"),
            (r'4\s*h', lambda m: "4h"),
            (r'1\s*h', lambda m: "1h"),
            (r'15\s*m', lambda m: "15m"),
            (r'5\s*m', lambda m: "5m"),
        ]
        
        for pattern, formatter in timeframe_patterns:
            match = re.search(pattern, transcript_lower)
            if match:
                config['timeframe'] = formatter(match)
                break
        
        # Extract volume filters
        volume_patterns = [
            (r'volume.*?(\d+)\s*million', lambda m: int(m.group(1)) * 1000000),
            (r'volume.*?(\d+)\s*k', lambda m: int(m.group(1)) * 1000),
            (r'volume.*?(\d+)', lambda m: int(m.group(1))),
            (r'(\d+)\s*million.*?volume', lambda m: int(m.group(1)) * 1000000),
        ]
        
        for pattern, formatter in volume_patterns:
            match = re.search(pattern, transcript_lower)
            if match:
                config['filters']['min_volume'] = formatter(match)
                break
        
        # Extract price filters
        price_patterns = [
            (r'price.*?(\d+)', lambda m: float(m.group(1))),
            (r'(\d+).*?dollar', lambda m: float(m.group(1))),
            (r'above.*?(\d+)', lambda m: float(m.group(1))),
            (r'below.*?(\d+)', lambda m: float(m.group(1))),
        ]
        
        for pattern, formatter in price_patterns:
            match = re.search(pattern, transcript_lower)
            if match:
                config['filters']['min_price'] = formatter(match)
                break
        
        # Extract RSI settings
        rsi_patterns = [
            (r'rsi.*?(\d+)', lambda m: int(m.group(1))),
            (r'(\d+).*?rsi', lambda m: int(m.group(1))),
        ]
        
        for pattern, formatter in rsi_patterns:
            match = re.search(pattern, transcript_lower)
            if match:
                config['scanner_settings']['rsi_period'] = formatter(match)
                break
        
        # Extract Bollinger Band settings
        bb_patterns = [
            (r'bollinger.*?(\d+)', lambda m: int(m.group(1))),
            (r'(\d+).*?bollinger', lambda m: int(m.group(1))),
        ]
        
        for pattern, formatter in bb_patterns:
            match = re.search(pattern, transcript_lower)
            if match:
                config['scanner_settings']['bollinger_period'] = formatter(match)
                break
        
        # Extract Keltner Channel settings
        kc_patterns = [
            (r'keltner.*?(\d+)', lambda m: int(m.group(1))),
            (r'(\d+).*?keltner', lambda m: int(m.group(1))),
        ]
        
        for pattern, formatter in kc_patterns:
            match = re.search(pattern, transcript_lower)
            if match:
                config['scanner_settings']['keltner_period'] = formatter(match)
                break
        
        # Extract entry conditions
        if 'squeeze release' in transcript_lower or 'squeeze' in transcript_lower:
            config['entry_conditions'].append('squeeze_release')
        
        if 'breakout' in transcript_lower:
            config['entry_conditions'].append('breakout')
        
        if 'momentum' in transcript_lower:
            config['entry_conditions'].append('momentum')
        
        if 'crossover' in transcript_lower:
            config['entry_conditions'].append('crossover')
        
        # Extract exit conditions
        if 'stop loss' in transcript_lower or 'stop' in transcript_lower:
            config['exit_conditions'].append('stop_loss')
        
        if 'profit target' in transcript_lower or 'target' in transcript_lower:
            config['exit_conditions'].append('profit_target')
        
        if 'trailing stop' in transcript_lower or 'trailing' in transcript_lower:
            config['exit_conditions'].append('trailing_stop')
        
        # Extract risk management
        risk_patterns = [
            (r'(\d+)%\s*risk', lambda m: float(m.group(1)) / 100),
            (r'risk.*?(\d+)%', lambda m: float(m.group(1)) / 100),
            (r'(\d+)%\s*stop', lambda m: float(m.group(1)) / 100),
            (r'stop.*?(\d+)%', lambda m: float(m.group(1)) / 100),
        ]
        
        for pattern, formatter in risk_patterns:
            match = re.search(pattern, transcript_lower)
            if match:
                config['risk_management']['stop_loss_pct'] = formatter(match)
                break
        
        # Extract universe suggestions
        universe_keywords = {
            'spy': 'SPY', 'qqq': 'QQQ', 'iwm': 'IWM', 'dia': 'DIA',
            'apple': 'AAPL', 'aapl': 'AAPL', 'microsoft': 'MSFT', 'msft': 'MSFT',
            'google': 'GOOGL', 'googl': 'GOOGL', 'amazon': 'AMZN', 'amzn': 'AMZN',
            'tesla': 'TSLA', 'tsla': 'TSLA', 'nvidia': 'NVDA', 'nvda': 'NVDA',
            'amd': 'AMD', 'intel': 'INTC', 'intc': 'INTC', 'netflix': 'NFLX', 'nflx': 'NFLX',
            'meta': 'META', 'facebook': 'META', 'jpmorgan': 'JPM', 'jpm': 'JPM',
            'bank of america': 'BAC', 'bac': 'BAC', 'wells fargo': 'WFC', 'wfc': 'WFC'
        }
        
        for keyword, symbol in universe_keywords.items():
            if keyword in transcript_lower:
                config['universe'].append(symbol)
        
        # Remove duplicates and limit to top symbols
        config['universe'] = list(set(config['universe']))[:10]
        
        # Default universe if none found
        if not config['universe']:
            config['universe'] = ['SPY', 'QQQ', 'IWM', 'AAPL', 'MSFT', 'GOOGL', 'TSLA', 'NVDA']
        
        # Extract scanner-specific settings
        if 'scanner' in transcript_lower:
            config['scanner_settings']['use_scanner'] = True
        
        if 'real time' in transcript_lower or 'live' in transcript_lower:
            config['scanner_settings']['real_time'] = True
        
        return config
    
    def generate_scanner_spec(self, video_id: str, scanner_config: Dict[str, Any]) -> Dict[str, Any]:
        """Generate strategy spec based on scanner configuration"""
        
        spec = {
            "version": "1.0",
            "name": f"TTM Squeeze Scanner - {video_id}",
            "slug": f"ttm_squeeze_scanner_{video_id}",
            "description": f"TTM Squeeze scanner generated from YouTube video {video_id}",
            "universe": scanner_config['universe'],
            "timeframe": scanner_config['timeframe'],
            "entry": {
                "signal_logic": [
                    "Bollinger Bands inside Keltner Channels (squeeze)",
                    "Bollinger Bands break outside Keltner Channels (release)",
                    "RSI momentum confirmation"
                ],
                "enter_time": "09:45:00"
            },
            "legs": [],
            "risk_exits": {
                "stop_loss": "2% from entry",
                "profit_target": "4% from entry (2:1 risk/reward)",
                "time_exit": "4 hours maximum hold time"
            },
            "sizing": {
                "risk_per_trade": 0.02,
                "max_positions": 3,
                "max_symbols": 5
            },
            "data": {
                "source": "polygon",
                "tz": "America/New_York"
            },
            "broker": {
                "name": "tradier",
                "account_type": "paper"
            },
            "backtest": {
                "start": "2023-01-01",
                "end": "2023-12-31",
                "cash": 100000,
                "fees": {
                    "percent_fee": 0.001
                }
            },
            "outputs": ["settings.json", "tearsheet.csv", "tearsheet.html", "trades.csv", "trades.html", "stats.csv"],
            "parameters": {
                "bollinger_period": 20,
                "bollinger_stddev": 2,
                "keltner_period": 20,
                "keltner_multiplier": 1.5,
                "rsi_period": 14,
                "rsi_threshold": 50,
                "min_volume": 1000000,
                "min_price": 10.0,
                "max_price": 500.0
            },
            "scanner_config": scanner_config
        }
        
        return spec
    
    def create_scanner_strategy(self, slug: str, spec: Dict[str, Any]) -> Path:
        """Create scanner strategy file"""
        
        strat_dir = Path("strategies") / slug
        strat_dir.mkdir(parents=True, exist_ok=True)
        
        # Save spec
        spec_path = strat_dir / "strategy_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        
        # Generate strategy file
        strategy_path = strat_dir / "lumibot_strategy.py"
        
        # Use the improved template
        template_path = Path("tools/ttm_squeeze_scanner_template.py")
        if template_path.exists():
            # Copy and customize the template
            template_content = template_path.read_text(encoding='utf-8')
            
            # Customize the template based on scanner config
            scanner_config = spec.get('scanner_config', {})
            
            # Update parameters based on transcript analysis
            if scanner_config.get('scanner_settings', {}).get('rsi_period'):
                template_content = template_content.replace(
                    '"rsi_period": 14,',
                    f'"rsi_period": {scanner_config["scanner_settings"]["rsi_period"]},'
                )
            
            if scanner_config.get('scanner_settings', {}).get('bollinger_period'):
                template_content = template_content.replace(
                    '"bollinger_period": 20,',
                    f'"bollinger_period": {scanner_config["scanner_settings"]["bollinger_period"]},'
                )
            
            if scanner_config.get('scanner_settings', {}).get('keltner_period'):
                template_content = template_content.replace(
                    '"keltner_period": 20,',
                    f'"keltner_period": {scanner_config["scanner_settings"]["keltner_period"]},'
                )
            
            if scanner_config.get('risk_management', {}).get('stop_loss_pct'):
                template_content = template_content.replace(
                    '"stop_loss_pct": 0.02,',
                    f'"stop_loss_pct": {scanner_config["risk_management"]["stop_loss_pct"]},'
                )
            
            # Update timeframe
            if scanner_config.get('timeframe'):
                template_content = template_content.replace(
                    '"scan_timeframe": "1h",',
                    f'"scan_timeframe": "{scanner_config["timeframe"]}",'
                )
            
            # Update universe
            if scanner_config.get('universe'):
                universe_str = '", "'.join(scanner_config['universe'])
                template_content = re.sub(
                    r'self\.scan_universe = \[.*?\]',
                    f'self.scan_universe = ["{universe_str}"]',
                    template_content,
                    flags=re.DOTALL
                )
            
            # Write the customized strategy
            strategy_path.write_text(template_content, encoding='utf-8')
            rprint(f"[green]Created customized scanner strategy:[/green] {strategy_path}")
            
        else:
            # Fallback to AI generation
            class_name = "TtmSqueezeScannerStrategy"
            strategy_description = f"TTM Squeeze scanner based on YouTube video analysis"
            
            enhanced = coder_lumibot.generate_strategy_file(
                strategy_path, 
                class_name, 
                strategy_description, 
                str(spec_path)
            )
            
            if enhanced:
                rprint(f"[green]Created enhanced scanner strategy:[/green] {strategy_path}")
            else:
                rprint(f"[cyan]Created scanner strategy stub:[/cyan] {strategy_path}")
        
        return strategy_path
    
    def scan_for_opportunities(self, scanner_config: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Simulate scanning for opportunities based on config"""
        
        # This would normally connect to a data source and scan
        # For now, return mock opportunities
        opportunities = []
        
        for symbol in scanner_config['universe'][:3]:  # Top 3 symbols
            opportunities.append({
                'symbol': symbol,
                'direction': 'LONG' if symbol in ['SPY', 'QQQ'] else 'SHORT',
                'signal_strength': 0.75,
                'squeeze_intensity': 0.8,
                'price': 100.0,
                'rsi': 65.0,
                'volume': 5000000
            })
        
        return opportunities
    
    def run_scanner_flow(self, youtube_url: str) -> ScannerResult:
        """Main flow: extract transcript, analyze, generate scanner"""
        
        # Extract video ID
        video_id = self.extract_video_id(youtube_url)
        rprint(f"[blue]Processing video:[/blue] {video_id}")
        
        # Get transcript
        transcript = self.get_transcript(video_id)
        if not transcript:
            raise ValueError("Failed to extract transcript")
        
        # Save transcript
        transcript_dir = Path("transcripts")
        transcript_dir.mkdir(exist_ok=True)
        transcript_path = transcript_dir / f"{video_id}_transcript.txt"
        transcript_path.write_text(transcript, encoding='utf-8')
        rprint(f"[green]Saved transcript:[/green] {transcript_path}")
        
        # Analyze transcript for scanner config
        scanner_config = self.analyze_transcript_for_scanner(transcript)
        rprint(f"[blue]Scanner configuration:[/blue] {json.dumps(scanner_config, indent=2)}")
        
        # Generate spec
        spec = self.generate_scanner_spec(video_id, scanner_config)
        
        # Create strategy
        slug = f"ttm_squeeze_scanner_{video_id}"
        strategy_path = self.create_scanner_strategy(slug, spec)
        
        # Save spec
        spec_path = Path("strategies") / slug / "strategy_spec.json"
        
        # Scan for opportunities
        opportunities = self.scan_for_opportunities(scanner_config)
        
        return ScannerResult(
            video_id=video_id,
            transcript_path=transcript_path,
            spec_path=spec_path,
            strategy_path=strategy_path,
            scanner_config=scanner_config,
            opportunities=opportunities
        )


def display_results(result: ScannerResult):
    """Display scanner results in a nice format"""
    
    console = Console()
    
    # Display scanner configuration
    table = Table(title=f"Scanner Configuration - Video {result.video_id}")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Timeframe", result.scanner_config.get('timeframe', '1h'))
    table.add_row("Indicators", ", ".join(result.scanner_config.get('indicators', [])))
    table.add_row("Universe", ", ".join(result.scanner_config.get('universe', [])))
    table.add_row("Entry Conditions", ", ".join(result.scanner_config.get('entry_conditions', [])))
    table.add_row("Exit Conditions", ", ".join(result.scanner_config.get('exit_conditions', [])))
    
    console.print(table)
    
    # Display opportunities
    if result.opportunities:
        opp_table = Table(title="Scan Results")
        opp_table.add_column("Symbol", style="cyan")
        opp_table.add_column("Direction", style="green")
        opp_table.add_column("Signal Strength", style="yellow")
        opp_table.add_column("Price", style="magenta")
        opp_table.add_column("RSI", style="blue")
        
        for opp in result.opportunities:
            opp_table.add_row(
                opp['symbol'],
                opp['direction'],
                f"{opp['signal_strength']:.2f}",
                f"${opp['price']:.2f}",
                f"{opp['rsi']:.1f}"
            )
        
        console.print(opp_table)
    
    # Display file locations
    console.print(f"\n[bold]Generated Files:[/bold]")
    console.print(f"Transcript: {result.transcript_path}")
    console.print(f"Strategy Spec: {result.spec_path}")
    console.print(f"Strategy File: {result.strategy_path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate TTM Squeeze scanner from YouTube transcript")
    ap.add_argument("youtube_url", help="YouTube URL to extract transcript from")
    ap.add_argument("--run-backtest", action="store_true", help="Run backtest after generating scanner")
    args = ap.parse_args(argv)
    
    try:
        scanner = TranscriptScanner()
        result = scanner.run_scanner_flow(args.youtube_url)
        
        display_results(result)
        
        if args.run_backtest:
            rprint("\n[blue]Running backtest...[/blue]")
            # Run the RBI flow for the generated scanner
            from tools.rbi import rbi_flow
            rbi_result = rbi_flow(
                slug=result.spec_path.parent.name,
                demo=True,
                symbol=None,
                topic=None
            )
            
            if rbi_result.passed:
                rprint(f"[green]Backtest completed successfully![/green]")
            else:
                rprint(f"[yellow]Backtest completed with issues[/yellow]")
        
        return 0
        
    except Exception as e:
        rprint(f"[red]Error: {e}[/red]")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
