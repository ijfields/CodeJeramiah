#!/usr/bin/env python3
"""
TTM Squeeze Scanner - MCP Enhanced Version

Combines the existing Polygon flat file approach with MCP server integration
for real-time validation and enhanced market data.

Features:
- Hybrid data sourcing (flat files + MCP server)
- Real-time market status integration
- News sentiment analysis for filtered results
- Data validation between sources
- Enhanced reporting with market context
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import List, Dict, Optional, Any
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Add credentials and helpers
credentials_dir = os.environ.get("CREDENTIALS_DIR")
if credentials_dir:
    sys.path.append(os.path.abspath(credentials_dir))

from credentials import POLYGON_CONFIG

# Import existing scanner and hybrid client
sys.path.append(str(project_root / "tools"))
from ttm_squeeze_scanner_polygon import PolygonTTMScanner

sys.path.append(str(project_root / "libs" / "data_sources"))
from polygon_hybrid_client import PolygonHybridClient

class MCPEnhancedTTMScanner(PolygonTTMScanner):
    """
    Enhanced TTM Squeeze Scanner with MCP server integration
    
    Extends the original scanner with:
    - Real-time data validation via MCP
    - Market status checking
    - News sentiment integration
    - Cross-source data validation
    """
    
    def __init__(self, timeframe="1d", include_premarket=True, use_mcp=None):
        super().__init__(timeframe, include_premarket)
        
        # Initialize hybrid client
        self.hybrid_client = PolygonHybridClient(prefer_mcp=use_mcp)
        self.use_mcp_validation = use_mcp if use_mcp is not None else POLYGON_CONFIG.get("USE_MCP_SERVER", False)
        
        # MCP enhancement settings
        self.validate_with_mcp = True
        self.include_news_sentiment = True
        self.check_market_status = True
        
        print(f"MCP Enhanced TTM Scanner initialized:")
        print(f"  MCP validation: {self.use_mcp_validation}")
        print(f"  News sentiment: {self.include_news_sentiment}")
        print(f"  Market status checking: {self.check_market_status}")
    
    def get_market_context(self) -> Dict[str, Any]:
        """Get current market context via MCP"""
        context = {
            "timestamp": datetime.now().isoformat(),
            "market_status": "unknown",
            "trading_day": True,
            "session": "regular"
        }
        
        if self.hybrid_client.has_mcp_server and self.check_market_status:
            try:
                status = self.hybrid_client.get_market_status()
                context.update(status)
                print(f"Market context: {status.get('market', 'unknown')} via {status.get('source', 'unknown')}")
            except Exception as e:
                print(f"Error getting market context: {e}")
        
        return context
    
    def validate_result_with_mcp(self, ticker: str, scan_date: str, 
                               flat_file_result: Dict[str, Any]) -> Dict[str, Any]:
        """Validate flat file scan result with MCP real-time data"""
        if not self.use_mcp_validation or not self.hybrid_client.has_mcp_server:
            return flat_file_result
        
        try:
            # Get current quote for validation
            quote = self.hybrid_client.get_real_time_quote(ticker)
            
            if quote and "price" in quote:
                flat_file_result["mcp_validation"] = {
                    "current_price": quote["price"],
                    "historical_price": flat_file_result["price"],
                    "price_change_pct": ((quote["price"] - flat_file_result["price"]) / flat_file_result["price"]) * 100,
                    "validation_timestamp": datetime.now().isoformat(),
                    "source": quote.get("source", "mcp")
                }
                
                # Flag significant price movements
                if abs(flat_file_result["mcp_validation"]["price_change_pct"]) > 5:
                    flat_file_result["mcp_validation"]["significant_move"] = True
                    print(f"ALERT: {ticker} significant price movement detected: {flat_file_result['mcp_validation']['price_change_pct']:.1f}%")
        
        except Exception as e:
            print(f"MCP validation failed for {ticker}: {e}")
            flat_file_result["mcp_validation"] = {"error": str(e)}
        
        return flat_file_result
    
    def get_news_sentiment(self, ticker: str, limit: int = 5) -> Dict[str, Any]:
        """Get recent news and basic sentiment analysis"""
        sentiment = {
            "news_count": 0,
            "recent_news": [],
            "sentiment_score": 0,  # Placeholder for sentiment analysis
            "has_significant_news": False
        }
        
        if not self.include_news_sentiment or not self.hybrid_client.has_mcp_server:
            return sentiment
        
        try:
            news_items = self.hybrid_client.get_ticker_news(ticker, limit)
            
            if news_items:
                sentiment["news_count"] = len(news_items)
                sentiment["recent_news"] = news_items
                
                # Simple keyword-based sentiment (placeholder for more sophisticated analysis)
                positive_keywords = ["beat", "upgrade", "positive", "growth", "strong", "buy"]
                negative_keywords = ["miss", "downgrade", "negative", "decline", "weak", "sell"]
                
                sentiment_scores = []
                for item in news_items:
                    title = item.get("title", "").lower()
                    score = 0
                    
                    for keyword in positive_keywords:
                        if keyword in title:
                            score += 1
                    
                    for keyword in negative_keywords:
                        if keyword in title:
                            score -= 1
                    
                    sentiment_scores.append(score)
                
                sentiment["sentiment_score"] = np.mean(sentiment_scores) if sentiment_scores else 0
                sentiment["has_significant_news"] = len([s for s in sentiment_scores if abs(s) > 0]) > 0
                
                if sentiment["has_significant_news"]:
                    print(f"NEWS: {ticker} has {sentiment['news_count']} recent articles, sentiment: {sentiment['sentiment_score']:.1f}")
        
        except Exception as e:
            print(f"News sentiment analysis failed for {ticker}: {e}")
            sentiment["error"] = str(e)
        
        return sentiment
    
    def analyze_ticker_enhanced(self, ticker: str, scan_date: str) -> Optional[Dict]:
        """
        Enhanced ticker analysis with MCP integration
        
        Combines flat file analysis with real-time validation and sentiment
        """
        # Get base analysis from flat files
        base_result = self.analyze_ticker_polygon(ticker, scan_date)
        
        if not base_result:
            return None
        
        # Enhance with MCP data
        enhanced_result = base_result.copy()
        
        # Add MCP validation
        enhanced_result = self.validate_result_with_mcp(ticker, scan_date, enhanced_result)
        
        # Add news sentiment
        news_sentiment = self.get_news_sentiment(ticker)
        enhanced_result["news_sentiment"] = news_sentiment
        
        # Add data source information
        enhanced_result["data_sources"] = {
            "primary": "polygon_flat_files",
            "validation": "mcp_server" if self.use_mcp_validation else None,
            "news": "mcp_server" if self.include_news_sentiment else None
        }
        
        # Calculate enhanced scoring
        enhanced_result["enhanced_score"] = self._calculate_enhanced_score(enhanced_result)
        
        return enhanced_result
    
    def _calculate_enhanced_score(self, result: Dict[str, Any]) -> float:
        """Calculate enhanced scoring based on multiple factors"""
        base_score = result.get("atr", 0) * 10  # Base score from ATR
        
        # Adjust for squeeze duration (longer squeeze = higher score)
        squeeze_bonus = result.get("consecutive_squeeze_days", 0) * 2
        
        # News sentiment adjustment
        news_sentiment = result.get("news_sentiment", {})
        sentiment_adjustment = news_sentiment.get("sentiment_score", 0) * 5
        
        # Recent price movement adjustment (from MCP validation)
        mcp_validation = result.get("mcp_validation", {})
        price_change = abs(mcp_validation.get("price_change_pct", 0))
        momentum_bonus = min(price_change, 10) * 2  # Cap at 10% for bonus calculation
        
        enhanced_score = base_score + squeeze_bonus + sentiment_adjustment + momentum_bonus
        
        return round(enhanced_score, 2)
    
    def scan_date_mcp_enhanced(self, scan_date: str) -> pd.DataFrame:
        """
        Enhanced scan with MCP integration
        
        Provides comprehensive results with market context and validation
        """
        print(f"\n{'='*70}")
        print(f"MCP ENHANCED TTM SQUEEZE SCAN - {scan_date}")
        print(f"Timeframe: {self.timeframe}")
        print(f"MCP Integration: {self.use_mcp_validation}")
        print(f"{'='*70}")
        
        # Get market context
        market_context = self.get_market_context()
        print(f"Market Context: {market_context.get('market_status', 'unknown')}")
        
        # Download required data first
        scan_dt = datetime.strptime(scan_date, "%Y-%m-%d")
        start_download = (scan_dt - timedelta(days=100)).strftime("%Y-%m-%d")
        self.download_polygon_data(start_download, scan_date)
        
        # Get universe
        tickers = self.get_tos_optionable_universe(scan_date)
        
        results = []
        processed = 0
        validation_stats = {"success": 0, "failed": 0, "unavailable": 0}
        
        print(f"Analyzing {len(tickers)} tickers with MCP enhancement...")
        
        for ticker in tickers:
            processed += 1
            
            if processed % 10 == 0:
                print(f"Processed {processed}/{len(tickers)} tickers... (MCP validations: {validation_stats})")
            
            # Use enhanced analysis
            result = self.analyze_ticker_enhanced(ticker, scan_date)
            
            if result:
                results.append(result)
                
                # Track validation stats
                if "mcp_validation" in result:
                    if "error" in result["mcp_validation"]:
                        validation_stats["failed"] += 1
                    else:
                        validation_stats["success"] += 1
                else:
                    validation_stats["unavailable"] += 1
                
                print(f"SUCCESS {result['ticker']}: ${result['price']:.2f}, ATR: ${result['atr']:.2f}, "
                      f"Enhanced Score: {result['enhanced_score']:.1f}, "
                      f"Squeeze: {result['consecutive_squeeze_days']} days")
        
        # Results summary
        if results:
            df_results = pd.DataFrame(results)
            df_results = df_results.sort_values('enhanced_score', ascending=False)
        else:
            df_results = pd.DataFrame()
        
        self._print_enhanced_summary(scan_date, results, validation_stats, market_context)
        
        return df_results
    
    def _print_enhanced_summary(self, scan_date: str, results: List[Dict], 
                              validation_stats: Dict, market_context: Dict):
        """Print enhanced summary with MCP statistics"""
        print(f"\n{'='*70}")
        print(f"MCP ENHANCED SCAN RESULTS for {scan_date}")
        print(f"Found {len(results)} tickers meeting TTM Squeeze criteria")
        print(f"Expected: 51 tickers (from Dr. B's TOS scan)")
        print(f"Match rate: {len(results)/51*100:.1f}%" if len(results) <= 51 else f"Exceeded by {len(results)-51}")
        
        # MCP Statistics
        print(f"\nMCP INTEGRATION STATISTICS:")
        print(f"  Validation success: {validation_stats['success']}")
        print(f"  Validation failed: {validation_stats['failed']}")
        print(f"  MCP unavailable: {validation_stats['unavailable']}")
        
        # Market Context
        print(f"\nMARKET CONTEXT:")
        print(f"  Status: {market_context.get('market_status', 'unknown')}")
        print(f"  Source: {market_context.get('source', 'unknown')}")
        
        # News Analysis Summary
        news_counts = [r.get("news_sentiment", {}).get("news_count", 0) for r in results]
        if news_counts:
            avg_news = np.mean(news_counts)
            print(f"  Average news articles per ticker: {avg_news:.1f}")
        
        # Top results
        if results:
            print(f"\nTop 10 results by Enhanced Score:")
            sorted_results = sorted(results, key=lambda x: x.get("enhanced_score", 0), reverse=True)
            for i, result in enumerate(sorted_results[:10]):
                mcp_status = "✓" if "mcp_validation" in result and "error" not in result["mcp_validation"] else "✗"
                news_count = result.get("news_sentiment", {}).get("news_count", 0)
                
                print(f"  {i+1:2d}. {result['ticker']:5s} - Score: {result['enhanced_score']:6.1f}, "
                      f"Price: ${result['price']:7.2f}, ATR: ${result['atr']:5.2f}, "
                      f"MCP: {mcp_status}, News: {news_count}")
    
    def save_enhanced_results(self, df_results: pd.DataFrame, scan_date: str):
        """Save enhanced results with additional MCP data"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        premarket_suffix = "_premarket" if self.include_premarket else ""
        mcp_suffix = "_mcp_enhanced" if self.use_mcp_validation else ""
        filename = f"ttm_scan_{scan_date}_{self.timeframe}{premarket_suffix}{mcp_suffix}_{timestamp}.csv"
        
        results_dir = project_root / "backtest_results" / "mcp_enhanced_scans"
        results_dir.mkdir(parents=True, exist_ok=True)
        
        filepath = results_dir / filename
        
        # Flatten complex columns for CSV export
        df_export = df_results.copy()
        
        # Extract key MCP validation data to separate columns
        if "mcp_validation" in df_export.columns:
            df_export["mcp_current_price"] = df_export["mcp_validation"].apply(
                lambda x: x.get("current_price") if isinstance(x, dict) else None
            )
            df_export["mcp_price_change_pct"] = df_export["mcp_validation"].apply(
                lambda x: x.get("price_change_pct") if isinstance(x, dict) else None
            )
        
        # Extract news sentiment data
        if "news_sentiment" in df_export.columns:
            df_export["news_count"] = df_export["news_sentiment"].apply(
                lambda x: x.get("news_count", 0) if isinstance(x, dict) else 0
            )
            df_export["sentiment_score"] = df_export["news_sentiment"].apply(
                lambda x: x.get("sentiment_score", 0) if isinstance(x, dict) else 0
            )
        
        # Remove complex nested columns
        columns_to_remove = ["mcp_validation", "news_sentiment", "data_sources"]
        for col in columns_to_remove:
            if col in df_export.columns:
                df_export = df_export.drop(columns=[col])
        
        df_export.to_csv(filepath, index=False)
        
        print(f"\nEnhanced results saved to: {filepath}")
        return filepath

def test_mcp_enhanced_scanner():
    """Test the MCP enhanced scanner"""
    print("TTM Squeeze Scanner - MCP Enhanced Edition")
    print("Testing with hybrid flat file + MCP server integration")
    print("=" * 80)
    
    # Test with MCP enhancement enabled
    scanner = MCPEnhancedTTMScanner(timeframe="1d", include_premarket=True, use_mcp=True)
    
    # Scan Dr B's exact date with enhancements
    results_df = scanner.scan_date_mcp_enhanced("2021-03-31")
    
    # Save enhanced results
    if not results_df.empty:
        scanner.save_enhanced_results(results_df, "2021-03-31")
    
    # Test data validation
    print(f"\n{'='*80}")
    print("DATA VALIDATION TEST")
    
    if not results_df.empty:
        test_ticker = results_df.iloc[0]["ticker"]
        validation_result = scanner.hybrid_client.validate_data_consistency(test_ticker, "2021-03-31")
        print(f"Data validation for {test_ticker}: {validation_result}")

if __name__ == "__main__":
    test_mcp_enhanced_scanner()