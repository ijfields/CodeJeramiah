#!/usr/bin/env python3
"""
Strategy Search and Management Tool

Provides comprehensive search capabilities for strategies by:
- YouTube channel
- Strategy category (Bull Call Spread, Iron Condor, etc.)
- Market type (Options, Stocks, Futures, Forex)
- Underlying asset (TSLA, SPY, EUR/USD, etc.)
- Strategy name or description
- Confidence score
"""

import argparse
import json
import sqlite3
from typing import Dict, Any, List, Optional
from pathlib import Path
import sys

# Add the agents directory to the path
sys.path.append(str(Path(__file__).parent.parent / "agents"))

from architect import search_strategies_by_criteria, get_strategy_statistics, create_strategy_database_schema


class StrategySearch:
    """Comprehensive strategy search and management system."""
    
    def __init__(self, db_path: str = "strategies.db"):
        self.db_path = db_path
        self._ensure_database_exists()
    
    def _ensure_database_exists(self):
        """Ensure the database and tables exist."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create tables if they don't exist
            schema = create_strategy_database_schema()
            cursor.executescript(schema)
            
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"Error ensuring database exists: {e}")
    
    def search_strategies(self, criteria: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Search strategies by various criteria."""
        return search_strategies_by_criteria(criteria, self.db_path)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics about strategies."""
        return get_strategy_statistics(self.db_path)
    
    def search_by_youtube_channel(self, channel: str) -> List[Dict[str, Any]]:
        """Search strategies by YouTube channel."""
        return self.search_strategies({"youtube_channel": channel})
    
    def search_by_strategy_category(self, category: str) -> List[Dict[str, Any]]:
        """Search strategies by strategy category."""
        return self.search_strategies({"strategy_category": category})
    
    def search_by_market_type(self, market_type: str) -> List[Dict[str, Any]]:
        """Search strategies by market type."""
        return self.search_strategies({"market_type": market_type})
    
    def search_by_underlying_asset(self, asset: str) -> List[Dict[str, Any]]:
        """Search strategies by underlying asset."""
        return self.search_strategies({"underlying_asset": asset})
    
    def search_by_text(self, search_term: str) -> List[Dict[str, Any]]:
        """Search strategies by text in name, slug, or video title."""
        return self.search_strategies({"search_term": search_term})
    
    def get_available_categories(self) -> List[str]:
        """Get list of available strategy categories."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT DISTINCT strategy_category 
                FROM strategy_sources 
                WHERE strategy_category IS NOT NULL 
                ORDER BY strategy_category
            """)
            
            categories = [row[0] for row in cursor.fetchall()]
            conn.close()
            return categories
        except Exception as e:
            print(f"Error getting categories: {e}")
            return []
    
    def get_available_market_types(self) -> List[str]:
        """Get list of available market types."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT DISTINCT market_type 
                FROM strategy_sources 
                WHERE market_type IS NOT NULL 
                ORDER BY market_type
            """)
            
            market_types = [row[0] for row in cursor.fetchall()]
            conn.close()
            return market_types
        except Exception as e:
            print(f"Error getting market types: {e}")
            return []
    
    def get_available_youtube_channels(self) -> List[str]:
        """Get list of available YouTube channels."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT DISTINCT youtube_channel 
                FROM strategy_sources 
                WHERE youtube_channel IS NOT NULL 
                ORDER BY youtube_channel
            """)
            
            channels = [row[0] for row in cursor.fetchall()]
            conn.close()
            return channels
        except Exception as e:
            print(f"Error getting YouTube channels: {e}")
            return []
    
    def get_available_underlying_assets(self) -> List[str]:
        """Get list of available underlying assets."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT DISTINCT underlying_asset 
                FROM strategy_sources 
                WHERE underlying_asset IS NOT NULL 
                ORDER BY underlying_asset
            """)
            
            assets = [row[0] for row in cursor.fetchall()]
            conn.close()
            return assets
        except Exception as e:
            print(f"Error getting underlying assets: {e}")
            return []
    
    def display_search_results(self, results: List[Dict[str, Any]], show_details: bool = False):
        """Display search results in a formatted way."""
        if not results:
            print("No strategies found matching the criteria.")
            return
        
        print(f"\nFound {len(results)} strategies:")
        print("=" * 80)
        
        for i, strategy in enumerate(results, 1):
            print(f"\n{i}. {strategy['name']} ({strategy['slug']})")
            print(f"   Market: {strategy.get('market_type', 'N/A')}")
            print(f"   Category: {strategy.get('strategy_category', 'N/A')}")
            print(f"   Asset: {strategy.get('underlying_asset', 'N/A')}")
            print(f"   YouTube: {strategy.get('youtube_channel', 'N/A')}")
            print(f"   Confidence: {strategy.get('confidence_score', 'N/A')}")
            print(f"   Runs: {strategy.get('total_runs', 0)}")
            print(f"   Avg Return: {strategy.get('avg_return', 'N/A')}")
            
            if show_details:
                print(f"   Video ID: {strategy.get('youtube_video_id', 'N/A')}")
                print(f"   Video Title: {strategy.get('youtube_video_title', 'N/A')}")
                print(f"   Notes: {strategy.get('notes', 'N/A')}")
                print(f"   Status: {strategy.get('status', 'N/A')}")
    
    def display_statistics(self):
        """Display comprehensive statistics about the strategy database."""
        stats = self.get_statistics()
        
        print("\n" + "=" * 50)
        print("STRATEGY DATABASE STATISTICS")
        print("=" * 50)
        
        print(f"\nTotal Strategies: {stats.get('total_strategies', 0)}")
        print(f"Total Runs: {stats.get('total_runs', 0)}")
        print(f"Average Confidence Score: {stats.get('avg_confidence_score', 0.0):.2f}")
        print(f"Average Total Return: {stats.get('avg_total_return', 0.0):.2%}")
        
        if stats.get('by_market_type'):
            print(f"\nStrategies by Market Type:")
            for market_type, count in stats['by_market_type'].items():
                print(f"  {market_type}: {count}")
        
        if stats.get('by_strategy_category'):
            print(f"\nStrategies by Category:")
            for category, count in stats['by_strategy_category'].items():
                print(f"  {category}: {count}")
        
        if stats.get('top_youtube_channels'):
            print(f"\nTop YouTube Channels:")
            for channel, count in stats['top_youtube_channels'].items():
                print(f"  {channel}: {count}")
    
    def interactive_search(self):
        """Interactive search interface."""
        print("\n" + "=" * 50)
        print("INTERACTIVE STRATEGY SEARCH")
        print("=" * 50)
        
        while True:
            print("\nSearch Options:")
            print("1. Search by YouTube channel")
            print("2. Search by strategy category")
            print("3. Search by market type")
            print("4. Search by underlying asset")
            print("5. Search by text")
            print("6. Show available categories")
            print("7. Show available market types")
            print("8. Show available YouTube channels")
            print("9. Show available underlying assets")
            print("10. Show statistics")
            print("0. Exit")
            
            choice = input("\nEnter your choice (0-10): ").strip()
            
            if choice == "0":
                break
            elif choice == "1":
                channels = self.get_available_youtube_channels()
                if channels:
                    print("\nAvailable channels:")
                    for i, channel in enumerate(channels, 1):
                        print(f"{i}. {channel}")
                    channel_idx = input("Enter channel number: ").strip()
                    try:
                        channel = channels[int(channel_idx) - 1]
                        results = self.search_by_youtube_channel(channel)
                        self.display_search_results(results)
                    except (ValueError, IndexError):
                        print("Invalid selection.")
                else:
                    print("No YouTube channels found in database.")
            
            elif choice == "2":
                categories = self.get_available_categories()
                if categories:
                    print("\nAvailable categories:")
                    for i, category in enumerate(categories, 1):
                        print(f"{i}. {category}")
                    category_idx = input("Enter category number: ").strip()
                    try:
                        category = categories[int(category_idx) - 1]
                        results = self.search_by_strategy_category(category)
                        self.display_search_results(results)
                    except (ValueError, IndexError):
                        print("Invalid selection.")
                else:
                    print("No strategy categories found in database.")
            
            elif choice == "3":
                market_types = self.get_available_market_types()
                if market_types:
                    print("\nAvailable market types:")
                    for i, market_type in enumerate(market_types, 1):
                        print(f"{i}. {market_type}")
                    market_idx = input("Enter market type number: ").strip()
                    try:
                        market_type = market_types[int(market_idx) - 1]
                        results = self.search_by_market_type(market_type)
                        self.display_search_results(results)
                    except (ValueError, IndexError):
                        print("Invalid selection.")
                else:
                    print("No market types found in database.")
            
            elif choice == "4":
                assets = self.get_available_underlying_assets()
                if assets:
                    print("\nAvailable underlying assets:")
                    for i, asset in enumerate(assets, 1):
                        print(f"{i}. {asset}")
                    asset_idx = input("Enter asset number: ").strip()
                    try:
                        asset = assets[int(asset_idx) - 1]
                        results = self.search_by_underlying_asset(asset)
                        self.display_search_results(results)
                    except (ValueError, IndexError):
                        print("Invalid selection.")
                else:
                    print("No underlying assets found in database.")
            
            elif choice == "5":
                search_term = input("Enter search term: ").strip()
                if search_term:
                    results = self.search_by_text(search_term)
                    self.display_search_results(results)
            
            elif choice == "6":
                categories = self.get_available_categories()
                print("\nAvailable strategy categories:")
                for category in categories:
                    print(f"  - {category}")
            
            elif choice == "7":
                market_types = self.get_available_market_types()
                print("\nAvailable market types:")
                for market_type in market_types:
                    print(f"  - {market_type}")
            
            elif choice == "8":
                channels = self.get_available_youtube_channels()
                print("\nAvailable YouTube channels:")
                for channel in channels:
                    print(f"  - {channel}")
            
            elif choice == "9":
                assets = self.get_available_underlying_assets()
                print("\nAvailable underlying assets:")
                for asset in assets:
                    print(f"  - {asset}")
            
            elif choice == "10":
                self.display_statistics()
            
            else:
                print("Invalid choice. Please try again.")


def main():
    """Main function for command-line interface."""
    parser = argparse.ArgumentParser(description="Strategy Search and Management Tool")
    parser.add_argument("--db", default="strategies.db", help="Database file path")
    parser.add_argument("--interactive", "-i", action="store_true", help="Start interactive mode")
    parser.add_argument("--search", "-s", help="Search term")
    parser.add_argument("--youtube-channel", help="Search by YouTube channel")
    parser.add_argument("--category", help="Search by strategy category")
    parser.add_argument("--market-type", help="Search by market type")
    parser.add_argument("--asset", help="Search by underlying asset")
    parser.add_argument("--min-confidence", type=float, help="Minimum confidence score")
    parser.add_argument("--details", "-d", action="store_true", help="Show detailed results")
    parser.add_argument("--statistics", action="store_true", help="Show database statistics")
    parser.add_argument("--list-categories", action="store_true", help="List available categories")
    parser.add_argument("--list-market-types", action="store_true", help="List available market types")
    parser.add_argument("--list-channels", action="store_true", help="List available YouTube channels")
    parser.add_argument("--list-assets", action="store_true", help="List available underlying assets")
    
    args = parser.parse_args()
    
    # Initialize search tool
    search_tool = StrategySearch(args.db)
    
    if args.interactive:
        search_tool.interactive_search()
    elif args.statistics:
        search_tool.display_statistics()
    elif args.list_categories:
        categories = search_tool.get_available_categories()
        print("Available strategy categories:")
        for category in categories:
            print(f"  - {category}")
    elif args.list_market_types:
        market_types = search_tool.get_available_market_types()
        print("Available market types:")
        for market_type in market_types:
            print(f"  - {market_type}")
    elif args.list_channels:
        channels = search_tool.get_available_youtube_channels()
        print("Available YouTube channels:")
        for channel in channels:
            print(f"  - {channel}")
    elif args.list_assets:
        assets = search_tool.get_available_underlying_assets()
        print("Available underlying assets:")
        for asset in assets:
            print(f"  - {asset}")
    else:
        # Build search criteria
        criteria = {}
        if args.search:
            criteria["search_term"] = args.search
        if args.youtube_channel:
            criteria["youtube_channel"] = args.youtube_channel
        if args.category:
            criteria["strategy_category"] = args.category
        if args.market_type:
            criteria["market_type"] = args.market_type
        if args.asset:
            criteria["underlying_asset"] = args.asset
        if args.min_confidence:
            criteria["min_confidence"] = args.min_confidence
        
        if criteria:
            results = search_tool.search_strategies(criteria)
            search_tool.display_search_results(results, args.details)
        else:
            print("No search criteria specified. Use --help for usage information.")


if __name__ == "__main__":
    main()
