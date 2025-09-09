# Source Tracking Implementation: Complete Solution

## Overview

This document describes the comprehensive source tracking implementation that enables searching strategies by YouTube channel, market type, strategy category, and other criteria. The solution integrates seamlessly with the Claude Flow framework and enhances the existing RBI (Research → Backtest → Implement) workflow.

## Architecture

### Enhanced Agent Workflow

The source tracking is integrated into the existing agent architecture:

```
Researcher Agent → Architect Agent → Lumibot Coder → Backtest Runner → Database
     ↓                ↓                ↓                ↓              ↓
Source Tracking → Strategy Spec → Trading Code → Results → Search & Discovery
```

### Key Components

1. **Enhanced Researcher Agent** (`agents/researcher.py`)
   - Captures comprehensive source information from YouTube videos
   - Classifies strategies using options taxonomy
   - Extracts market type and underlying assets
   - Validates source information quality

2. **Enhanced Architect Agent** (`agents/architect.py`)
   - Creates strategy specs with source tracking metadata
   - Manages SQLite database for strategy storage
   - Provides search and statistics capabilities

3. **Strategy Search Tool** (`tools/strategy_search.py`)
   - Interactive search interface
   - Multi-criteria filtering
   - Database statistics and reporting

4. **Enhanced Strategy Spec Schema** (`strategies/spec.schema.json`)
   - Extended with comprehensive source tracking fields
   - Supports all major options strategies
   - Includes confidence scoring and validation

## Source Tracking Data Model

### Source Information Fields

```python
@dataclass
class SourceInfo:
    # YouTube/Video Information
    youtube_channel: Optional[str] = None
    youtube_video_id: Optional[str] = None
    youtube_video_title: Optional[str] = None
    youtube_video_url: Optional[str] = None
    video_publish_date: Optional[str] = None
    
    # Strategy Classification
    strategy_category: Optional[str] = None  # e.g., "Bull Call Spread", "Iron Condor"
    strategy_subcategory: Optional[str] = None  # e.g., "Credit Spread", "Debit Spread"
    market_type: Optional[str] = None  # e.g., "Options", "Stocks", "Futures", "Forex"
    underlying_asset: Optional[str] = None  # e.g., "TSLA", "SPY", "EUR/USD"
    
    # Analysis Context
    analysis_date: Optional[str] = None  # Date when strategy was demonstrated
    chart_timeframe: Optional[str] = None  # e.g., "1H", "4H", "Daily"
    entry_conditions: Optional[List[str]] = None
    exit_conditions: Optional[List[str]] = None
    
    # Manual Overrides
    manual_dates: Optional[Dict[str, str]] = None  # For dates extracted from video
    confidence_score: Optional[float] = None  # 0.0 to 1.0
    notes: Optional[str] = None
```

### Supported Strategy Categories

Based on the options strategies taxonomy, the system supports:

- **Bull Call Spread** - Bullish directional strategy
- **Bear Put Spread** - Bearish directional strategy
- **Iron Condor** - Neutral income strategy
- **Butterfly Spread** - Neutral directional strategy
- **Straddle** - Volatility strategy
- **Strangle** - Volatility strategy
- **Covered Call** - Income strategy
- **Cash Secured Put** - Income strategy
- **Calendar Spread** - Time decay strategy
- **Diagonal Spread** - Time and directional strategy
- **Iron Butterfly** - Neutral income strategy
- **Jade Lizard** - Income strategy
- **Poor Man's Covered Call** - Leveraged income strategy
- **Wheel Strategy** - Income strategy
- **Naked Call/Put** - Directional strategies

### Market Types

- **Options** - Options-based strategies
- **Stocks** - Stock trading strategies
- **Futures** - Futures trading strategies
- **Forex** - Foreign exchange strategies
- **Crypto** - Cryptocurrency strategies

## Database Schema

### Core Tables

```sql
-- Strategies table
CREATE TABLE strategies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    version TEXT DEFAULT '1.0',
    status TEXT DEFAULT 'active',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Source tracking information
CREATE TABLE strategy_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy_id INTEGER NOT NULL,
    youtube_channel TEXT,
    youtube_video_id TEXT,
    youtube_video_title TEXT,
    youtube_video_url TEXT,
    video_publish_date TEXT,
    strategy_category TEXT,
    strategy_subcategory TEXT,
    market_type TEXT,
    underlying_asset TEXT,
    analysis_date TEXT,
    chart_timeframe TEXT,
    entry_conditions TEXT,  -- JSON array
    exit_conditions TEXT,   -- JSON array
    manual_dates TEXT,      -- JSON object
    confidence_score REAL,
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (strategy_id) REFERENCES strategies(id) ON DELETE CASCADE
);

-- Strategy runs and results
CREATE TABLE strategy_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy_id INTEGER NOT NULL,
    run_date TEXT NOT NULL,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    cash REAL NOT NULL,
    final_value REAL,
    total_return REAL,
    max_drawdown REAL,
    sharpe_ratio REAL,
    win_rate REAL,
    total_trades INTEGER,
    profitable_trades INTEGER,
    status TEXT DEFAULT 'completed',
    results_path TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (strategy_id) REFERENCES strategies(id) ON DELETE CASCADE
);

-- Tags for easy searching
CREATE TABLE strategy_tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy_id INTEGER NOT NULL,
    tag_name TEXT NOT NULL,
    tag_value TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (strategy_id) REFERENCES strategies(id) ON DELETE CASCADE,
    UNIQUE(strategy_id, tag_name)
);
```

## Usage Examples

### 1. Enhanced Workflow Example

```python
# Complete workflow with source tracking
from agents.researcher import propose_strategy_inputs
from agents.architect import build_spec_skeleton, save_strategy_to_database
from tools.strategy_search import StrategySearch

# Step 1: Capture source information
research_inputs = propose_strategy_inputs(
    topic="TSLA Bull Call Spread Strategy",
    source_url="https://www.youtube.com/watch?v=l6TgyJDziw4",
    description="TSLA options strategy using bull call spreads"
)

# Step 2: Create strategy spec with source tracking
spec = build_spec_skeleton(
    name="TSLA Bull Call Spread Strategy",
    slug="tsla-bull-call-spread",
    source_info=research_inputs['source_info']
)

# Step 3: Save to database
success = save_strategy_to_database(spec, "strategies.db")

# Step 4: Search strategies
search_tool = StrategySearch("strategies.db")
results = search_tool.search_by_strategy_category("Bull Call Spread")
```

### 2. Command Line Search

```bash
# Interactive search
python tools/strategy_search.py --interactive

# Search by specific criteria
python tools/strategy_search.py --category "Bull Call Spread" --market-type "Options"

# Show statistics
python tools/strategy_search.py --statistics

# List available categories
python tools/strategy_search.py --list-categories
```

### 3. Complete RBI Workflow

```bash
# Run complete workflow with source tracking
python tools/rbi.py --slug tsla-bull-call-spread --demo --symbol TSLA

# Generate strategy from YouTube video
python tools/strategy_generator.py "https://youtube.com/watch?v=l6TgyJDziw4" --slug tsla-strategy
```

## Search Capabilities

### Search Criteria

1. **YouTube Channel** - Find all strategies from a specific channel
2. **Strategy Category** - Filter by options strategy type
3. **Market Type** - Filter by market (Options, Stocks, Futures, Forex)
4. **Underlying Asset** - Find strategies for specific symbols
5. **Text Search** - Search in strategy names, descriptions, and video titles
6. **Confidence Score** - Filter by source information quality
7. **Performance Metrics** - Filter by backtest results

### Search Examples

```python
# Search by multiple criteria
results = search_tool.search_strategies({
    "market_type": "Options",
    "strategy_category": "Iron Condor",
    "min_confidence": 0.8
})

# Search by YouTube channel
results = search_tool.search_by_youtube_channel("Trading Channel Name")

# Search by underlying asset
results = search_tool.search_by_underlying_asset("TSLA")
```

## Integration with Existing Workflow

### Enhanced RBI Process

The source tracking seamlessly integrates with the existing RBI workflow:

1. **Research (R)** - Enhanced researcher captures source information
2. **Backtest (B)** - Results are stored with source metadata
3. **Implement (I)** - Strategies are searchable and discoverable

### File Structure

```
strategies/
├── tsla-bull-call-spread/
│   ├── strategy_spec.json          # Enhanced with source tracking
│   ├── lumibot_strategy.py         # Generated trading code
│   └── results/
│       └── demo_run_001/
│           ├── stats.csv           # Backtest results
│           ├── trades.csv          # Trade history
│           └── tearsheet.html      # Performance report
```

### Database Integration

- All strategies are automatically saved to SQLite database
- Source tracking information is preserved and searchable
- Backtest results are linked to strategies
- Tags are automatically created for easy filtering

## Benefits

### For Strategy Discovery

1. **Find Similar Strategies** - Search by strategy category to find variations
2. **Channel Analysis** - Analyze strategies from specific YouTube channels
3. **Market Focus** - Filter strategies by market type or underlying asset
4. **Performance Comparison** - Compare strategies with similar characteristics

### For Strategy Development

1. **Source Attribution** - Track where strategies originated
2. **Quality Assessment** - Use confidence scores to assess source reliability
3. **Historical Context** - Understand when strategies were developed
4. **Collaboration** - Share strategies with proper attribution

### For System Management

1. **Organized Database** - Structured storage of strategy metadata
2. **Search Efficiency** - Fast queries with indexed fields
3. **Scalability** - Supports thousands of strategies
4. **Integration** - Works with existing tools and workflows

## Future Enhancements

### Planned Features

1. **Advanced Analytics** - Performance comparison across strategy categories
2. **Source Validation** - Automated verification of YouTube video information
3. **Collaborative Features** - Team-based strategy sharing and annotation
4. **API Integration** - REST API for external tool integration
5. **Machine Learning** - Automated strategy classification and recommendation

### Integration Opportunities

1. **Dashboard Enhancement** - Add source tracking to Streamlit dashboard
2. **Notification System** - Alert when new strategies from favorite channels
3. **Export Capabilities** - Export strategies with source information
4. **Version Control** - Track changes to strategies over time

## Conclusion

The source tracking implementation provides a comprehensive solution for organizing and discovering trading strategies. By integrating with the existing Claude Flow framework and RBI workflow, it enhances the development process while maintaining backward compatibility.

The system supports the full range of options strategies and provides powerful search capabilities that make it easy to find, compare, and manage strategies across different sources and markets.
