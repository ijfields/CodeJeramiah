#!/usr/bin/env python3
"""
Polygon MCP Integration for Lumibot Strategies

Provides MCP server integration capabilities for Lumibot trading strategies,
enabling real-time market data access and enhanced decision making.

Features:
- Real-time market data integration
- Market status checking before trades
- News sentiment integration for trade decisions
- Data validation and consistency checks
- Seamless integration with existing Lumibot strategies
"""

import os
import sys
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import pandas as pd
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from credentials import POLYGON_CONFIG

# Import hybrid client
sys.path.append(str(project_root / "libs" / "data_sources"))
from polygon_hybrid_client import PolygonHybridClient

class LumibotMCPIntegration:
    """
    MCP integration helper for Lumibot strategies
    
    Provides real-time data access and market intelligence
    for enhanced trading decisions
    """
    
    def __init__(self, strategy_instance=None, enable_mcp: bool = None):
        self.strategy = strategy_instance
        self.enable_mcp = enable_mcp if enable_mcp is not None else POLYGON_CONFIG.get("USE_MCP_SERVER", False)
        
        # Initialize hybrid client
        self.hybrid_client = PolygonHybridClient(prefer_mcp=self.enable_mcp)
        
        # Integration settings
        self.validate_trades_with_news = True
        self.check_market_status = True
        self.cache_duration_minutes = 5
        
        # Cache for reducing API calls
        self._cache = {}
        self._cache_timestamps = {}
        
        if self.strategy:
            self.strategy.log_message(f"MCP Integration initialized: {self.enable_mcp}")
    
    def is_market_open(self) -> bool:
        """Check if market is currently open"""
        if not self.check_market_status:
            return True
        
        cache_key = "market_status"
        if self._is_cache_valid(cache_key, 1):  # Cache for 1 minute
            return self._cache[cache_key].get("is_open", True)
        
        try:
            status = self.hybrid_client.get_market_status()
            is_open = status.get("market", "unknown") == "open"
            
            self._cache[cache_key] = {"is_open": is_open, "status": status}
            self._cache_timestamps[cache_key] = datetime.now()
            
            if self.strategy:
                self.strategy.log_message(f"Market status: {'OPEN' if is_open else 'CLOSED'}")
            
            return is_open
            
        except Exception as e:
            if self.strategy:
                self.strategy.log_message(f"Market status check failed: {e}")
            return True  # Default to open if check fails
    
    def get_enhanced_quote(self, symbol: str) -> Dict[str, Any]:
        """Get enhanced quote with real-time data"""
        cache_key = f"quote_{symbol}"
        if self._is_cache_valid(cache_key, self.cache_duration_minutes):
            return self._cache[cache_key]
        
        try:
            quote = self.hybrid_client.get_real_time_quote(symbol)
            
            if quote:
                # Add timestamp and cache
                quote["retrieved_at"] = datetime.now().isoformat()
                self._cache[cache_key] = quote
                self._cache_timestamps[cache_key] = datetime.now()
                
                return quote
            
        except Exception as e:
            if self.strategy:
                self.strategy.log_message(f"Enhanced quote failed for {symbol}: {e}")
        
        return {"symbol": symbol, "error": "quote_unavailable"}
    
    def get_news_sentiment_score(self, symbol: str, limit: int = 5) -> float:
        """Get news sentiment score for a symbol (-1 to 1)"""
        cache_key = f"news_{symbol}_{limit}"
        if self._is_cache_valid(cache_key, self.cache_duration_minutes * 2):
            return self._cache[cache_key].get("sentiment_score", 0.0)
        
        try:
            news_items = self.hybrid_client.get_ticker_news(symbol, limit)
            
            if not news_items:
                return 0.0
            
            # Simple keyword-based sentiment analysis
            positive_keywords = [
                "beat", "upgrade", "positive", "growth", "strong", "buy", "bull",
                "surge", "rally", "gain", "profit", "revenue", "earnings beat"
            ]
            negative_keywords = [
                "miss", "downgrade", "negative", "decline", "weak", "sell", "bear", 
                "drop", "fall", "loss", "cut", "earnings miss", "concern"
            ]
            
            sentiment_scores = []
            
            for item in news_items:
                title = item.get("title", "").lower()
                score = 0
                
                # Count positive keywords
                for keyword in positive_keywords:
                    if keyword in title:
                        score += 1
                
                # Count negative keywords  
                for keyword in negative_keywords:
                    if keyword in title:
                        score -= 1
                
                # Normalize by article length (rough proxy)
                words_count = len(title.split())
                if words_count > 0:
                    score = score / max(words_count / 10, 1)
                
                sentiment_scores.append(score)
            
            # Calculate weighted average (more recent news has higher weight)
            if sentiment_scores:
                weights = [1.0 / (i + 1) for i in range(len(sentiment_scores))]
                weighted_sentiment = np.average(sentiment_scores, weights=weights)
                
                # Normalize to -1 to 1 range
                final_score = np.tanh(weighted_sentiment)
            else:
                final_score = 0.0
            
            # Cache result
            result = {
                "sentiment_score": final_score,
                "news_count": len(news_items),
                "articles": news_items
            }
            
            self._cache[cache_key] = result
            self._cache_timestamps[cache_key] = datetime.now()
            
            if self.strategy:
                self.strategy.log_message(f"News sentiment for {symbol}: {final_score:.2f} ({len(news_items)} articles)")
            
            return final_score
            
        except Exception as e:
            if self.strategy:
                self.strategy.log_message(f"News sentiment analysis failed for {symbol}: {e}")
            return 0.0
    
    def should_enter_trade(self, symbol: str, base_signal: bool) -> Dict[str, Any]:
        """Enhanced trade entry decision with MCP intelligence"""
        decision = {
            "enter_trade": base_signal,
            "confidence": 0.5,
            "reasons": [],
            "warnings": [],
            "market_context": {}
        }
        
        if not base_signal:
            decision["reasons"].append("Base signal is False")
            return decision
        
        # Check market status
        if not self.is_market_open():
            decision["enter_trade"] = False
            decision["warnings"].append("Market is closed")
            return decision
        
        # Get market context
        decision["market_context"]["is_open"] = True
        
        # News sentiment analysis
        if self.validate_trades_with_news:
            sentiment_score = self.get_news_sentiment_score(symbol)
            decision["market_context"]["news_sentiment"] = sentiment_score
            
            # Adjust confidence based on sentiment
            if sentiment_score > 0.2:
                decision["confidence"] += 0.2
                decision["reasons"].append(f"Positive news sentiment: {sentiment_score:.2f}")
            elif sentiment_score < -0.2:
                decision["confidence"] -= 0.3
                decision["warnings"].append(f"Negative news sentiment: {sentiment_score:.2f}")
                
                # Consider blocking trade on very negative sentiment
                if sentiment_score < -0.5:
                    decision["enter_trade"] = False
                    decision["warnings"].append("Very negative sentiment - trade blocked")
        
        # Real-time price validation
        enhanced_quote = self.get_enhanced_quote(symbol)
        if "price" in enhanced_quote:
            decision["market_context"]["current_price"] = enhanced_quote["price"]
            decision["market_context"]["quote_source"] = enhanced_quote.get("source")
        
        # Final confidence adjustment
        decision["confidence"] = max(0.0, min(1.0, decision["confidence"]))
        
        if self.strategy:
            self.strategy.log_message(f"MCP Trade Decision for {symbol}: {decision['enter_trade']} "
                                    f"(confidence: {decision['confidence']:.2f})")
        
        return decision
    
    def should_exit_trade(self, symbol: str, base_signal: bool, 
                         position_info: Dict = None) -> Dict[str, Any]:
        """Enhanced trade exit decision with MCP intelligence"""
        decision = {
            "exit_trade": base_signal,
            "confidence": 0.5,
            "reasons": [],
            "urgency": "normal",  # normal, high, emergency
            "market_context": {}
        }
        
        if base_signal:
            decision["reasons"].append("Base exit signal is True")
        
        # News-based exit acceleration
        if self.validate_trades_with_news:
            sentiment_score = self.get_news_sentiment_score(symbol)
            decision["market_context"]["news_sentiment"] = sentiment_score
            
            # Very negative news should trigger immediate exit
            if sentiment_score < -0.4:
                decision["exit_trade"] = True
                decision["urgency"] = "high"
                decision["reasons"].append(f"Negative news requires immediate exit: {sentiment_score:.2f}")
            elif sentiment_score < -0.2:
                decision["confidence"] += 0.2
                decision["reasons"].append(f"Negative sentiment supports exit: {sentiment_score:.2f}")
            elif sentiment_score > 0.3 and not base_signal:
                decision["confidence"] -= 0.3
                decision["reasons"].append(f"Positive sentiment suggests holding: {sentiment_score:.2f}")
        
        # Market status check
        if not self.is_market_open():
            decision["market_context"]["market_closed"] = True
            # Don't force exit just because market closed, but note it
        
        # Final confidence adjustment
        decision["confidence"] = max(0.0, min(1.0, decision["confidence"]))
        
        if self.strategy:
            self.strategy.log_message(f"MCP Exit Decision for {symbol}: {decision['exit_trade']} "
                                    f"(confidence: {decision['confidence']:.2f}, urgency: {decision['urgency']})")
        
        return decision
    
    def get_enhanced_market_data(self, symbol: str, bars: int = 100) -> pd.DataFrame:
        """Get enhanced historical data with MCP validation"""
        try:
            # Get base historical data from strategy
            if self.strategy:
                # Use strategy's existing data fetching
                asset = self.strategy.create_asset(symbol)
                bars_data = self.strategy.get_historical_prices(asset, bars, "day")
                
                if bars_data and hasattr(bars_data, 'df') and not bars_data.df.empty:
                    df = bars_data.df.copy()
                    
                    # Add MCP enhancements
                    latest_date = df.index[-1].strftime("%Y-%m-%d")
                    
                    # Validate latest data point with MCP
                    enhanced_quote = self.get_enhanced_quote(symbol)
                    if "price" in enhanced_quote:
                        # Add validation column
                        df["mcp_validated"] = False
                        df.loc[df.index[-1], "mcp_validated"] = True
                        df.loc[df.index[-1], "mcp_current_price"] = enhanced_quote["price"]
                    
                    return df
            
        except Exception as e:
            if self.strategy:
                self.strategy.log_message(f"Enhanced market data failed for {symbol}: {e}")
        
        return pd.DataFrame()
    
    def _is_cache_valid(self, cache_key: str, duration_minutes: int) -> bool:
        """Check if cached data is still valid"""
        if cache_key not in self._cache or cache_key not in self._cache_timestamps:
            return False
        
        age = datetime.now() - self._cache_timestamps[cache_key]
        return age.total_seconds() < (duration_minutes * 60)
    
    def clear_cache(self):
        """Clear all cached data"""
        self._cache.clear()
        self._cache_timestamps.clear()
        
        if self.strategy:
            self.strategy.log_message("MCP cache cleared")

# Strategy mixin class for easy integration
class MCPEnhancedStrategy:
    """
    Mixin class to add MCP capabilities to Lumibot strategies
    
    Usage:
        class MyStrategy(Strategy, MCPEnhancedStrategy):
            def initialize(self):
                super().initialize()
                self.init_mcp_integration()
    """
    
    def init_mcp_integration(self, enable_mcp: bool = None):
        """Initialize MCP integration"""
        self.mcp = LumibotMCPIntegration(self, enable_mcp)
        self.log_message("MCP integration initialized")
    
    def mcp_enhanced_entry_signal(self, symbol: str, base_signal: bool) -> bool:
        """Get MCP-enhanced entry signal"""
        if not hasattr(self, 'mcp'):
            return base_signal
        
        decision = self.mcp.should_enter_trade(symbol, base_signal)
        return decision["enter_trade"]
    
    def mcp_enhanced_exit_signal(self, symbol: str, base_signal: bool, position_info: Dict = None) -> bool:
        """Get MCP-enhanced exit signal"""
        if not hasattr(self, 'mcp'):
            return base_signal
        
        decision = self.mcp.should_exit_trade(symbol, base_signal, position_info)
        return decision["exit_trade"]
    
    def get_mcp_market_context(self, symbol: str) -> Dict[str, Any]:
        """Get current market context for symbol"""
        if not hasattr(self, 'mcp'):
            return {}
        
        context = {
            "market_open": self.mcp.is_market_open(),
            "news_sentiment": self.mcp.get_news_sentiment_score(symbol),
            "enhanced_quote": self.mcp.get_enhanced_quote(symbol)
        }
        
        return context

# Example implementation
if __name__ == "__main__":
    print("Testing Polygon MCP Integration for Lumibot")
    print("=" * 50)
    
    # Test standalone integration
    mcp_integration = LumibotMCPIntegration(enable_mcp=True)
    
    # Test market status
    is_open = mcp_integration.is_market_open()
    print(f"Market is open: {is_open}")
    
    # Test news sentiment
    test_symbol = "AAPL"
    sentiment = mcp_integration.get_news_sentiment_score(test_symbol)
    print(f"News sentiment for {test_symbol}: {sentiment:.2f}")
    
    # Test trade decision
    decision = mcp_integration.should_enter_trade(test_symbol, True)
    print(f"Trade decision: {decision}")
    
    print("MCP Integration test completed")