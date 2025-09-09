# TTM Squeeze Transcript Scanner Guide

This guide explains how to use the TTM Squeeze Transcript Scanner to automatically generate trading strategies from YouTube videos.

## Overview

The TTM Squeeze Transcript Scanner is a modified version of your RBI (Research→Build→Implement) system that can:

1. **Extract transcripts** from YouTube videos
2. **Analyze transcripts** for TTM Squeeze scanner setup instructions
3. **Generate scanner strategies** based on the analysis
4. **Create backtest-ready** Lumibot strategies

## Features

### 🔍 Intelligent Transcript Analysis
- Extracts technical indicators (Bollinger Bands, Keltner Channels, RSI, etc.)
- Identifies timeframes (1h, 15m, 5m, daily, etc.)
- Detects risk management parameters (stop loss, profit targets)
- Recognizes universe suggestions (SPY, QQQ, AAPL, etc.)
- Parses volume and price filters

### 🎯 TTM Squeeze Focus
- Detects squeeze conditions and release signals
- Identifies momentum confirmation requirements
- Extracts entry and exit conditions
- Recognizes scanner-specific settings

### 🚀 Automated Strategy Generation
- Creates customized Lumibot strategies
- Generates strategy specifications
- Saves transcripts for reference
- Provides scan results and opportunities

## Installation

### Prerequisites
1. **yt-dlp**: Required for YouTube transcript extraction
   ```bash
   pip install yt-dlp
   ```

2. **Dependencies**: Ensure all project dependencies are installed
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Quick Start

1. **Test with mock transcript** (recommended first):
   ```bash
   python tools/test_transcript_scanner.py
   ```

2. **Generate scanner from YouTube video**:
   ```bash
   python tools/transcript_scanner.py "https://www.youtube.com/watch?v=S1B86tuxSyw"
   ```

3. **Generate scanner and run backtest**:
   ```bash
   python tools/transcript_scanner.py "https://www.youtube.com/watch?v=S1B86tuxSyw" --run-backtest
   ```

### Command Line Options

```bash
python tools/transcript_scanner.py [youtube_url] [options]

Options:
  --run-backtest    Run backtest after generating scanner
  --help           Show help message
```

## How It Works

### 1. Transcript Extraction
The scanner uses `yt-dlp` to extract transcripts from YouTube videos:

```python
from tools.transcript_scanner import TranscriptScanner

scanner = TranscriptScanner()
transcript = scanner.get_transcript("S1B86tuxSyw")
```

### 2. Transcript Analysis
The system analyzes the transcript for key trading parameters:

```python
scanner_config = scanner.analyze_transcript_for_scanner(transcript)
```

**Extracted Parameters:**
- **Indicators**: Bollinger Bands, Keltner Channels, RSI, MACD
- **Timeframes**: 1h, 15m, 5m, daily, weekly
- **Filters**: Volume thresholds, price ranges, market cap
- **Risk Management**: Stop loss percentages, profit targets
- **Universe**: Stock/ETF symbols mentioned
- **Entry/Exit Conditions**: Squeeze release, breakouts, momentum

### 3. Strategy Generation
Creates a customized TTM Squeeze scanner strategy:

```python
spec = scanner.generate_scanner_spec(video_id, scanner_config)
strategy_path = scanner.create_scanner_strategy(slug, spec)
```

### 4. Backtesting Integration
Integrates with your existing RBI system for backtesting:

```python
from tools.rbi import rbi_flow

rbi_result = rbi_flow(
    slug="ttm_squeeze_scanner_S1B86tuxSyw",
    demo=True,
    symbol=None,
    topic=None
)
```

## Example Output

### Scanner Configuration
```
Scanner Configuration - Video S1B86tuxSyw
┌─────────────────┬─────────────────────────────────────────┐
│ Setting         │ Value                                   │
├─────────────────┼─────────────────────────────────────────┤
│ Timeframe       │ 1h                                      │
│ Indicators      │ bollinger, keltner, rsi, squeeze       │
│ Universe        │ SPY, QQQ, IWM, AAPL, MSFT, GOOGL       │
│ Entry Conditions│ squeeze_release, momentum               │
│ Exit Conditions │ stop_loss, profit_target, trailing_stop│
└─────────────────┴─────────────────────────────────────────┘
```

### Generated Files
```
Generated Files:
Transcript: transcripts/S1B86tuxSyw_transcript.txt
Strategy Spec: strategies/ttm_squeeze_scanner_S1B86tuxSyw/strategy_spec.json
Strategy File: strategies/ttm_squeeze_scanner_S1B86tuxSyw/lumibot_strategy.py
```

## Strategy Features

### TTM Squeeze Detection
- **Squeeze Condition**: Bollinger Bands inside Keltner Channels
- **Squeeze Release**: Bollinger Bands break outside Keltner Channels
- **Direction Detection**: Bullish/bearish based on price position

### Risk Management
- **Position Sizing**: Based on account risk percentage
- **Stop Loss**: Configurable percentage from entry
- **Profit Targets**: Configurable percentage from entry
- **Trailing Stops**: Dynamic stop loss adjustment
- **Time Exits**: Maximum hold time limits

### Scanner Capabilities
- **Multi-Symbol Scanning**: Scans entire universe of symbols
- **Real-Time Updates**: Hourly scanning for new opportunities
- **Signal Strength**: Ranks opportunities by strength
- **Volume Confirmation**: Requires above-average volume
- **Liquidity Filters**: Minimum volume and price requirements

## Customization

### Modifying Scanner Parameters
Edit the generated strategy file to customize parameters:

```python
# In strategies/ttm_squeeze_scanner_*/lumibot_strategy.py
parameters = {
    "risk_per_trade": 0.02,        # 2% risk per trade
    "max_positions": 3,            # Maximum concurrent positions
    "bollinger_period": 20,        # Bollinger Band period
    "keltner_period": 20,          # Keltner Channel period
    "rsi_period": 14,              # RSI period
    "min_volume": 1000000,         # Minimum daily volume
    "stop_loss_pct": 0.02,         # 2% stop loss
    "profit_target_pct": 0.04,     # 4% profit target
}
```

### Adding New Indicators
Extend the scanner to include additional indicators:

```python
def calculate_additional_indicator(self, data):
    """Add your custom indicator here"""
    # Your indicator calculation
    return indicator_values

def scan_symbol(self, symbol):
    # Add your indicator to the scan logic
    additional_signal = self.calculate_additional_indicator(df)
    # Include in opportunity detection
```

## Troubleshooting

### Common Issues

1. **Transcript Extraction Fails**
   - Ensure `yt-dlp` is installed: `pip install yt-dlp`
   - Check if video has available transcripts
   - Try with a different video

2. **Strategy Generation Errors**
   - Check that all dependencies are installed
   - Verify the template file exists: `tools/ttm_squeeze_scanner_template.py`
   - Review the generated transcript for clarity

3. **Backtest Failures**
   - Ensure Polygon API key is configured
   - Check strategy parameters for validity
   - Review error logs in strategy results

### Debug Mode
Enable debug output by modifying the scanner:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Integration with RBI System

The transcript scanner integrates seamlessly with your existing RBI workflow:

1. **Research**: Transcript analysis provides research insights
2. **Build**: Automated strategy generation
3. **Implement**: Backtesting and validation

### Workflow Integration
```python
# Full RBI workflow with transcript scanner
from tools.transcript_scanner import TranscriptScanner
from tools.rbi import rbi_flow

# Generate scanner from video
scanner = TranscriptScanner()
result = scanner.run_scanner_flow(youtube_url)

# Run RBI workflow
rbi_result = rbi_flow(
    slug=result.spec_path.parent.name,
    demo=True,
    symbol=None,
    topic=None
)
```

## Best Practices

### Video Selection
- Choose videos with clear, detailed explanations
- Prefer videos that mention specific parameters
- Avoid videos with poor audio quality or unclear speech

### Parameter Validation
- Always review extracted parameters
- Test with small position sizes first
- Validate strategy logic before live trading

### Continuous Improvement
- Save successful transcript analyses
- Build a library of proven configurations
- Share effective parameter combinations

## Examples

### Dr. B TTM Squeeze Video
```bash
# Generate scanner from Dr. B's video
python tools/transcript_scanner.py "https://www.youtube.com/watch?v=S1B86tuxSyw"

# Run backtest
python tools/rbi.py --slug ttm_squeeze_scanner_S1B86tuxSyw --demo
```

### Custom Video Analysis
```python
# Analyze any TTM Squeeze video
scanner = TranscriptScanner()
result = scanner.run_scanner_flow("https://youtube.com/watch?v=YOUR_VIDEO_ID")
display_results(result)
```

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review generated logs and error messages
3. Test with mock transcript first
4. Verify all dependencies are installed

## Future Enhancements

Planned improvements:
- Support for multiple video analysis
- Enhanced parameter extraction
- Integration with more data sources
- Advanced signal filtering
- Real-time scanner deployment
