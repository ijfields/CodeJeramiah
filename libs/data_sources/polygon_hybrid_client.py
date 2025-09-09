#!/usr/bin/env python3
"""
Polygon.io Hybrid Data Client

Provides unified access to Polygon.io data through multiple sources:
- Direct API access (existing)
- MCP Server integration (new)
- Flat file processing (existing)

Automatically selects best data source based on configuration and availability.
"""

import os
import sys
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import pandas as pd
import numpy as np
import requests
import json

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from credentials import POLYGON_CONFIG

class PolygonHybridClient:
    """
    Hybrid client for Polygon.io data access
    
    Features:
    - Direct API access for real-time data
    - MCP server integration for natural language queries
    - Flat file processing for historical bulk data
    - Automatic source selection and fallback
    """
    
    def __init__(self, prefer_mcp: bool = None):
        self.api_key = POLYGON_CONFIG.get("API_KEY")
        self.use_mcp = prefer_mcp if prefer_mcp is not None else POLYGON_CONFIG.get("USE_MCP_SERVER", False)
        self.mcp_server_name = POLYGON_CONFIG.get("MCP_SERVER_NAME", "polygon-io")
        
        # Data source availability
        self.has_api_key = bool(self.api_key)
        self.has_mcp_server = self._check_mcp_server_availability()
        self.flat_file_dir = project_root / "data" / "raw" / "polygon_flatfiles"
        
        # Base URLs
        self.base_url = "https://api.polygon.io"
        
        print(f"Polygon Hybrid Client initialized:")
        print(f"  API Key available: {self.has_api_key}")
        print(f"  MCP Server available: {self.has_mcp_server}")
        print(f"  Prefer MCP: {self.use_mcp}")
        print(f"  Flat file directory: {self.flat_file_dir}")
    
    def _check_mcp_server_availability(self) -> bool:
        """Check if MCP server is configured and available"""
        try:
            # Check if MCP configuration exists
            mcp_configs = [
                project_root / ".cursor" / "mcp.json",
                project_root / ".windsurf" / "mcp.json"
            ]
            
            for config_path in mcp_configs:
                if config_path.exists():
                    with open(config_path, 'r') as f:
                        config = json.load(f)
                    
                    if self.mcp_server_name in config.get("mcpServers", {}):
                        return True
            
            return False
        except Exception as e:
            print(f"Error checking MCP server availability: {e}")
            return False
    
    def get_real_time_quote(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get real-time quote data for a symbol"""
        if self.use_mcp and self.has_mcp_server:
            return self._get_quote_via_mcp(symbol)
        elif self.has_api_key:
            return self._get_quote_via_api(symbol)
        else:
            print("No real-time data source available")
            return None
    
    def _get_quote_via_api(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get quote via direct API"""
        try:
            # Try the previous close endpoint first (more likely to work with free tier)
            url = f"{self.base_url}/v1/open-close/{symbol}/prev"
            params = {"apikey": self.api_key}
            
            response = requests.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            if data.get("status") == "OK":
                return {
                    "symbol": symbol,
                    "price": data.get("close"),
                    "open": data.get("open"),
                    "high": data.get("high"),
                    "low": data.get("low"),
                    "volume": data.get("volume"),
                    "timestamp": data.get("from"),
                    "source": "direct_api"
                }
        except Exception as e:
            print(f"Error getting quote via API for {symbol}: {e}")
            # Try alternative endpoint
            try:
                url = f"{self.base_url}/v2/aggs/ticker/{symbol}/prev"
                params = {"apikey": self.api_key}
                
                response = requests.get(url, params=params)
                response.raise_for_status()
                
                data = response.json()
                if data.get("status") == "OK" and data.get("results"):
                    result = data["results"][0]
                    return {
                        "symbol": symbol,
                        "price": result.get("c"),  # close
                        "open": result.get("o"),
                        "high": result.get("h"),
                        "low": result.get("l"),
                        "volume": result.get("v"),
                        "timestamp": result.get("t"),
                        "source": "direct_api"
                    }
            except Exception as e2:
                print(f"Error with alternative API endpoint for {symbol}: {e2}")
                return None
    
    def _get_quote_via_mcp(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get quote via MCP server (would be implemented when MCP tools are available)"""
        # This would use MCP tools when they're available in the execution context
        # For now, return a placeholder that indicates MCP would be used
        print(f"MCP server quote request for {symbol} (not implemented in this context)")
        return {
            "symbol": symbol,
            "source": "mcp_server",
            "note": "MCP integration ready - requires MCP tools in execution context"
        }
    
    def get_historical_aggregates(self, symbol: str, start_date: str, end_date: str, 
                                timespan: str = "day", multiplier: int = 1) -> pd.DataFrame:
        """
        Get historical aggregate data
        
        Uses flat files for historical data, API for recent data
        """
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        
        # For dates older than 7 days, prefer flat files
        cutoff_date = datetime.now() - timedelta(days=7)
        
        if end_dt < cutoff_date:
            # Use flat files for historical data
            return self._get_aggregates_from_flat_files(symbol, start_date, end_date, timespan)
        else:
            # Use API for recent data
            if self.has_api_key:
                return self._get_aggregates_via_api(symbol, start_date, end_date, timespan, multiplier)
            else:
                # Fallback to flat files
                return self._get_aggregates_from_flat_files(symbol, start_date, end_date, timespan)
    
    def _get_aggregates_via_api(self, symbol: str, start_date: str, end_date: str, 
                              timespan: str, multiplier: int) -> pd.DataFrame:
        """Get aggregates via direct API"""
        try:
            url = f"{self.base_url}/v2/aggs/ticker/{symbol}/range/{multiplier}/{timespan}/{start_date}/{end_date}"
            params = {
                "apikey": self.api_key,
                "adjusted": "true",
                "sort": "asc",
                "limit": 50000
            }
            
            response = requests.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            if data.get("status") == "OK" and data.get("results"):
                records = []
                for result in data["results"]:
                    records.append({
                        "Date": pd.to_datetime(result["t"], unit="ms"),
                        "Open": result["o"],
                        "High": result["h"], 
                        "Low": result["l"],
                        "Close": result["c"],
                        "Volume": result["v"]
                    })
                
                df = pd.DataFrame(records)
                df.set_index("Date", inplace=True)
                df = df.sort_index()
                
                print(f"Retrieved {len(df)} records via API for {symbol}")
                return df
            else:
                print(f"No data returned from API for {symbol}")
                return pd.DataFrame()
                
        except Exception as e:
            print(f"Error getting aggregates via API for {symbol}: {e}")
            return pd.DataFrame()
    
    def _get_aggregates_from_flat_files(self, symbol: str, start_date: str, end_date: str, 
                                      timespan: str) -> pd.DataFrame:
        """Get aggregates from flat files (existing implementation)"""
        # Import the existing flat file loader
        try:
            sys.path.append(str(project_root / "tools"))
            from ttm_squeeze_scanner_polygon import PolygonTTMScanner
            
            scanner = PolygonTTMScanner()
            df = scanner.load_polygon_stock_data(symbol, start_date, end_date)
            
            if not df.empty:
                print(f"Retrieved {len(df)} records from flat files for {symbol}")
            else:
                print(f"No flat file data found for {symbol}")
            
            return df
        except Exception as e:
            print(f"Error loading from flat files for {symbol}: {e}")
            return pd.DataFrame()
    
    def get_market_status(self) -> Dict[str, Any]:
        """Get current market status"""
        if self.use_mcp and self.has_mcp_server:
            return self._get_market_status_via_mcp()
        elif self.has_api_key:
            return self._get_market_status_via_api()
        else:
            return {"status": "unknown", "source": "none"}
    
    def _get_market_status_via_api(self) -> Dict[str, Any]:
        """Get market status via direct API"""
        try:
            url = f"{self.base_url}/v1/marketstatus/now"
            params = {"apikey": self.api_key}
            
            response = requests.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            if data.get("status") == "OK":
                return {
                    "market": data.get("market", "unknown"),
                    "serverTime": data.get("serverTime"),
                    "exchanges": data.get("exchanges", {}),
                    "source": "direct_api"
                }
        except Exception as e:
            print(f"Error getting market status via API: {e}")
            
        return {"status": "error", "source": "direct_api"}
    
    def _get_market_status_via_mcp(self) -> Dict[str, Any]:
        """Get market status via MCP server"""
        # Placeholder for MCP implementation
        return {
            "status": "mcp_ready", 
            "source": "mcp_server",
            "note": "MCP market status integration ready"
        }
    
    def get_ticker_news(self, symbol: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent news for a ticker"""
        if self.use_mcp and self.has_mcp_server:
            return self._get_news_via_mcp(symbol, limit)
        elif self.has_api_key:
            return self._get_news_via_api(symbol, limit)
        else:
            return []
    
    def _get_news_via_api(self, symbol: str, limit: int) -> List[Dict[str, Any]]:
        """Get news via direct API"""
        try:
            url = f"{self.base_url}/v2/reference/news"
            params = {
                "apikey": self.api_key,
                "ticker": symbol,
                "limit": limit,
                "sort": "published_utc"
            }
            
            response = requests.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            if data.get("status") == "OK" and data.get("results"):
                return [
                    {
                        "title": article.get("title"),
                        "published_utc": article.get("published_utc"),
                        "article_url": article.get("article_url"),
                        "publisher": article.get("publisher", {}).get("name"),
                        "source": "direct_api"
                    }
                    for article in data["results"]
                ]
        except Exception as e:
            print(f"Error getting news via API for {symbol}: {e}")
            
        return []
    
    def _get_news_via_mcp(self, symbol: str, limit: int) -> List[Dict[str, Any]]:
        """Get news via MCP server"""
        # Placeholder for MCP implementation
        return [{
            "title": f"MCP news integration ready for {symbol}",
            "source": "mcp_server",
            "note": "MCP news integration ready"
        }]
    
    def validate_data_consistency(self, symbol: str, date: str) -> Dict[str, Any]:
        """Validate data consistency between sources"""
        results = {
            "symbol": symbol,
            "date": date,
            "sources_checked": [],
            "consistent": True,
            "differences": []
        }
        
        # Get data from multiple sources if available
        api_data = None
        flatfile_data = None
        
        if self.has_api_key:
            try:
                api_df = self._get_aggregates_via_api(symbol, date, date, "day", 1)
                if not api_df.empty:
                    api_data = api_df.iloc[0].to_dict()
                    results["sources_checked"].append("direct_api")
            except Exception as e:
                print(f"API validation failed: {e}")
        
        try:
            flatfile_df = self._get_aggregates_from_flat_files(symbol, date, date, "day")
            if not flatfile_df.empty:
                flatfile_data = flatfile_df.iloc[0].to_dict()
                results["sources_checked"].append("flat_files")
        except Exception as e:
            print(f"Flat file validation failed: {e}")
        
        # Compare data if both sources available
        if api_data and flatfile_data:
            for key in ["Open", "High", "Low", "Close", "Volume"]:
                if key in api_data and key in flatfile_data:
                    api_val = float(api_data[key])
                    flat_val = float(flatfile_data[key])
                    
                    # Allow small differences for price data (rounding)
                    tolerance = 0.01 if key != "Volume" else 1
                    
                    if abs(api_val - flat_val) > tolerance:
                        results["consistent"] = False
                        results["differences"].append({
                            "field": key,
                            "api_value": api_val,
                            "flatfile_value": flat_val,
                            "difference": abs(api_val - flat_val)
                        })
        
        return results

def create_polygon_client(prefer_mcp: bool = None) -> PolygonHybridClient:
    """Factory function to create a configured Polygon client"""
    return PolygonHybridClient(prefer_mcp=prefer_mcp)

# Example usage and testing
if __name__ == "__main__":
    print("Testing Polygon Hybrid Client")
    print("=" * 50)
    
    # Test with both configurations
    for use_mcp in [False, True]:
        print(f"\nTesting with MCP preference: {use_mcp}")
        client = create_polygon_client(prefer_mcp=use_mcp)
        
        # Test market status
        status = client.get_market_status()
        print(f"Market status: {status}")
        
        # Test historical data
        test_symbol = "AAPL"
        test_date = "2024-01-15"
        
        df = client.get_historical_aggregates(test_symbol, test_date, test_date)
        print(f"Historical data for {test_symbol}: {len(df)} records")
        
        # Test validation
        validation = client.validate_data_consistency(test_symbol, test_date)
        print(f"Data validation: {validation['consistent']}, sources: {validation['sources_checked']}")
        
        print("-" * 30)