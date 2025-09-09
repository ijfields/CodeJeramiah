# Polygon.io MCP Server Integration Guide

## Overview

This guide explains how to integrate the Polygon.io MCP (Model Context Protocol) server into your CodeJeramiah trading project. The integration provides real-time market data access, news sentiment analysis, and enhanced data validation capabilities.

## Table of Contents

1. [Installation & Setup](#installation--setup)
2. [Configuration](#configuration)
3. [Usage Examples](#usage-examples)
4. [Integration Patterns](#integration-patterns)
5. [Best Practices](#best-practices)
6. [Troubleshooting](#troubleshooting)
7. [Performance Considerations](#performance-considerations)

## Installation & Setup

### Step 1: Install Prerequisites

The Polygon MCP server uses UV (Astral's Python package manager) and is installed automatically from GitHub:

```bash
# Install UV (Python package manager)
pip install uv

# Verify UV installation
uv --version

# No manual MCP server installation needed - uvx handles it automatically
```

### Step 2: Configure Environment Variables

Add your Polygon API key to your environment:

```bash
# In your .env file
POLYGON_API_KEY=your_polygon_api_key_here
POLYGON_USE_MCP_SERVER=true
```

### Step 3: Update MCP Configuration

The integration has already added Polygon MCP server configuration to:
- `.cursor/mcp.json`
- `.windsurf/mcp.json`

Verify the configuration includes:

```json
{
  "mcpServers": {
    "polygon-io": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/polygon-io/mcp_polygon@v0.4.0", "mcp_polygon"],
      "env": {
        "POLYGON_API_KEY": "YOUR_POLYGON_API_KEY_HERE"
      }
    }
  }
}
```

## Configuration

### Hybrid Client Configuration

The `PolygonHybridClient` automatically detects and uses available data sources:

```python
from libs.data_sources.polygon_hybrid_client import create_polygon_client

# Create client with MCP preference
client = create_polygon_client(prefer_mcp=True)

# Check available sources
print(f"API Key available: {client.has_api_key}")
print(f"MCP Server available: {client.has_mcp_server}")
```

### Strategy Integration

For Lumibot strategies, use the MCP enhancement mixin:

```python
from lumibot.strategies.strategy import Strategy
from libs.lumibot_helpers.polygon_mcp_integration import MCPEnhancedStrategy

class MyStrategy(Strategy, MCPEnhancedStrategy):
    def initialize(self):
        super().initialize()
        self.init_mcp_integration(enable_mcp=True)
    
    def on_trading_iteration(self):
        # Use MCP-enhanced signals
        symbol = "AAPL"
        base_signal = True  # Your base trading logic
        
        enhanced_signal = self.mcp_enhanced_entry_signal(symbol, base_signal)
        market_context = self.get_mcp_market_context(symbol)
```

## Usage Examples

### 1. Real-Time Market Data

```python
from libs.data_sources.polygon_hybrid_client import create_polygon_client

client = create_polygon_client(prefer_mcp=True)

# Get real-time quote
quote = client.get_real_time_quote("AAPL")
print(f"Current AAPL price: ${quote['price']}")

# Check market status
status = client.get_market_status()
print(f"Market is: {status['market']}")
```

### 2. News Sentiment Analysis

```python
# Get news sentiment score (-1 to 1)
sentiment = client.get_news_sentiment_score("TSLA", limit=10)
print(f"TSLA news sentiment: {sentiment:.2f}")

# Get raw news articles
news = client.get_ticker_news("TSLA", limit=5)
for article in news:
    print(f"- {article['title']}")
```

### 3. Enhanced TTM Squeeze Scanning

```python
from tools.ttm_squeeze_mcp_enhanced import MCPEnhancedTTMScanner

# Create scanner with MCP integration
scanner = MCPEnhancedTTMScanner(
    timeframe="1d",
    include_premarket=True,
    use_mcp=True
)

# Run enhanced scan
results = scanner.scan_date_mcp_enhanced("2024-01-15")

# Results include MCP validation and sentiment data
for _, result in results.head().iterrows():
    print(f"{result['ticker']}: Score {result['enhanced_score']:.1f}, "
          f"Sentiment: {result.get('news_sentiment', {}).get('sentiment_score', 0):.2f}")
```

### 4. Data Validation

```python
# Validate data consistency between sources
validation = client.validate_data_consistency("AAPL", "2024-01-15")

print(f"Data consistent: {validation['consistent']}")
print(f"Sources checked: {validation['sources_checked']}")

if validation['differences']:
    print("Found differences:")
    for diff in validation['differences']:
        print(f"  {diff['field']}: API={diff['api_value']}, File={diff['flatfile_value']}")
```

## Integration Patterns

### 1. Hybrid Data Approach

Use flat files for historical data and MCP for real-time:

```python
def get_market_data(symbol, start_date, end_date):
    client = create_polygon_client(prefer_mcp=True)
    
    # Determine data source based on date range
    cutoff_date = datetime.now() - timedelta(days=7)
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    
    if end_dt < cutoff_date:
        # Use flat files for historical data
        return client._get_aggregates_from_flat_files(symbol, start_date, end_date, "day")
    else:
        # Use MCP/API for recent data
        return client.get_historical_aggregates(symbol, start_date, end_date)
```

### 2. Sentiment-Enhanced Trading

Integrate news sentiment into trading decisions:

```python
def should_enter_trade(symbol, technical_signal):
    if not technical_signal:
        return False
    
    # Get news sentiment
    sentiment = client.get_news_sentiment_score(symbol)
    
    # Block trades on very negative sentiment
    if sentiment < -0.3:
        print(f"Blocking {symbol} trade due to negative sentiment: {sentiment:.2f}")
        return False
    
    # Boost confidence on positive sentiment
    if sentiment > 0.2:
        print(f"Enhanced {symbol} signal with positive sentiment: {sentiment:.2f}")
    
    return True
```

### 3. Market Timing Integration

Check market status before placing trades:

```python
def execute_trade_if_market_open(symbol, action):
    if not client.is_market_open():
        print("Market is closed - deferring trade")
        return False
    
    # Market is open - proceed with trade
    return execute_trade(symbol, action)
```

## Best Practices

### 1. Error Handling and Fallbacks

Always implement graceful degradation:

```python
def get_enhanced_data(symbol):
    try:
        # Try MCP first
        if client.has_mcp_server:
            return client.get_real_time_quote(symbol)
    except Exception as e:
        print(f"MCP failed, trying API: {e}")
    
    try:
        # Fallback to direct API
        if client.has_api_key:
            return client._get_quote_via_api(symbol)
    except Exception as e:
        print(f"API also failed: {e}")
    
    # Final fallback
    return {"symbol": symbol, "error": "no_data_source"}
```

### 2. Caching Strategy

Implement intelligent caching to reduce API calls:

```python
class CachedMCPClient:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 300  # 5 minutes
    
    def get_cached_quote(self, symbol):
        cache_key = f"quote_{symbol}"
        
        if self._is_cache_valid(cache_key):
            return self.cache[cache_key]["data"]
        
        # Fetch new data
        quote = client.get_real_time_quote(symbol)
        self.cache[cache_key] = {
            "data": quote,
            "timestamp": datetime.now()
        }
        
        return quote
```

### 3. Configuration Management

Use environment variables for flexible configuration:

```python
# Environment-based configuration
MCP_CONFIG = {
    "enabled": os.getenv("POLYGON_USE_MCP_SERVER", "false").lower() == "true",
    "sentiment_threshold": float(os.getenv("MCP_SENTIMENT_THRESHOLD", "-0.3")),
    "cache_duration": int(os.getenv("MCP_CACHE_DURATION", "300")),
    "validate_data": os.getenv("MCP_VALIDATE_DATA", "true").lower() == "true"
}
```

## Troubleshooting

### Common Issues

#### 1. MCP Server Not Starting

**Symptoms:**
- `has_mcp_server` returns `False`
- Connection errors in logs

**Solutions:**
```bash
# Check if UV is installed
uv --version

# Verify API key is set
echo $POLYGON_API_KEY

# Test MCP configuration syntax
cat .cursor/mcp.json | python -m json.tool

# Check if uvx can access the repository
uvx --help

# Test manual installation (optional)
uvx --from git+https://github.com/polygon-io/mcp_polygon@v0.4.0 mcp_polygon --help
```

#### 2. API Key Authentication Errors

**Symptoms:**
- 401 Unauthorized errors
- "Invalid API key" messages

**Solutions:**
```bash
# Test API key directly
curl "https://api.polygon.io/v1/marketstatus/now?apikey=$POLYGON_API_KEY"

# Check API key permissions
# Verify you have subscriptions for stocks, options, etc.

# Ensure environment variable is set correctly
python -c "import os; print(f'API Key: {os.getenv(\"POLYGON_API_KEY\", \"NOT SET\")[:10]}...')"
```

#### 3. Rate Limiting Issues

**Symptoms:**
- 429 Too Many Requests errors
- Slow response times

**Solutions:**
```python
# Enable caching
client = create_polygon_client(prefer_mcp=True)
client.cache_duration_minutes = 10  # Increase cache time

# Implement request throttling
import time
from functools import wraps

def rate_limit(calls_per_second=5):
    def decorator(func):
        last_called = [0.0]
        
        @wraps(func)
        def wrapper(*args, **kwargs):
            elapsed = time.time() - last_called[0]
            left_to_wait = 1.0 / calls_per_second - elapsed
            if left_to_wait > 0:
                time.sleep(left_to_wait)
            ret = func(*args, **kwargs)
            last_called[0] = time.time()
            return ret
        return wrapper
    return decorator
```

#### 4. Data Inconsistency

**Symptoms:**
- Large differences between flat file and API data
- Validation warnings

**Solutions:**
```python
# Run data validation
validation = client.validate_data_consistency("AAPL", "2024-01-15")

if not validation['consistent']:
    print("Data inconsistency detected:")
    for diff in validation['differences']:
        print(f"  {diff['field']}: {diff['difference']:.4f} difference")
    
    # Investigate further
    # Check data timestamps, corporate actions, etc.
```

## Performance Considerations

### 1. API Usage Optimization

Monitor and optimize API usage:

```python
class APIUsageTracker:
    def __init__(self):
        self.calls_made = 0
        self.cache_hits = 0
    
    def track_api_call(self):
        self.calls_made += 1
    
    def track_cache_hit(self):
        self.cache_hits += 1
    
    def get_efficiency(self):
        total = self.calls_made + self.cache_hits
        return self.cache_hits / total if total > 0 else 0
```

### 2. Memory Management

For large datasets, implement memory-efficient processing:

```python
def process_large_universe(symbols, batch_size=50):
    for i in range(0, len(symbols), batch_size):
        batch = symbols[i:i + batch_size]
        
        # Process batch
        results = []
        for symbol in batch:
            result = analyze_symbol_with_mcp(symbol)
            if result:
                results.append(result)
        
        # Yield results to avoid memory buildup
        yield results
        
        # Clear cache periodically
        if i % (batch_size * 4) == 0:
            client.clear_cache()
```

### 3. Concurrent Processing

Use threading for improved performance:

```python
from concurrent.futures import ThreadPoolExecutor
import threading

class ThreadSafeMCPClient:
    def __init__(self):
        self.client = create_polygon_client(prefer_mcp=True)
        self.lock = threading.Lock()
    
    def get_quotes_concurrent(self, symbols, max_workers=5):
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.client.get_real_time_quote, symbol): symbol 
                for symbol in symbols
            }
            
            results = {}
            for future in futures:
                symbol = futures[future]
                try:
                    results[symbol] = future.result(timeout=10)
                except Exception as e:
                    print(f"Error getting quote for {symbol}: {e}")
                    results[symbol] = None
            
            return results
```

## Advanced Usage

### Custom MCP Tools Integration

When MCP tools become available in your execution context:

```python
def use_mcp_tools_directly():
    """
    Example of using MCP tools directly when available
    This would be used in contexts where MCP tools are loaded
    """
    
    # This is pseudo-code for when MCP tools are available
    # The actual implementation would use the specific MCP tool functions
    
    try:
        # Example: get_last_trade tool from Polygon MCP server
        result = mcp_polygon_get_last_trade(symbol="AAPL")
        return {
            "price": result["price"],
            "timestamp": result["timestamp"],
            "source": "mcp_tool_direct"
        }
    except Exception as e:
        print(f"Direct MCP tool usage failed: {e}")
        # Fallback to hybrid client
        return client.get_real_time_quote("AAPL")
```

## Conclusion

The Polygon.io MCP server integration provides powerful real-time capabilities while maintaining compatibility with existing flat file workflows. Key benefits include:

1. **Real-time market intelligence** - Current prices, market status, news sentiment
2. **Enhanced decision making** - Sentiment-based trade filtering and market timing
3. **Data validation** - Cross-source consistency checking
4. **Graceful degradation** - Automatic fallback when MCP unavailable
5. **Scalable architecture** - Caching and concurrent processing support

For additional support:
- Check the configuration templates in `config/mcp_polygon_templates.json`
- Review example implementations in `strategies/ttm_squeeze_mcp_enhanced/`
- Test integration using `tools/ttm_squeeze_mcp_enhanced.py`

## Related Files

- **Hybrid Client**: `libs/data_sources/polygon_hybrid_client.py`
- **Lumibot Integration**: `libs/lumibot_helpers/polygon_mcp_integration.py`
- **Enhanced Scanner**: `tools/ttm_squeeze_mcp_enhanced.py`
- **Example Strategy**: `strategies/ttm_squeeze_mcp_enhanced/lumibot_strategy.py`
- **Configuration Templates**: `config/mcp_polygon_templates.json`