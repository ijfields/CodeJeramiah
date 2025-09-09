from __future__ import annotations

"""Enhanced Strategy Architect agent.

Converts research notes into a concrete Strategy Spec v1 structure with comprehensive
source tracking and database integration.
"""

from typing import Dict, Any, Optional, List
from datetime import datetime
import json
from pathlib import Path


def build_spec_skeleton(name: str, slug: str, source_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build enhanced strategy spec with source tracking."""
    
    # Base spec structure
    spec = {
        "version": "1.0",
        "name": name,
        "slug": slug,
        "universe": ["SPY"],
        "timeframe": "1min",
        "entry": {"signal_logic": [], "enter_time": "09:45:00"},
        "legs": [],
        "risk_exits": {},
        "sizing": {},
        "data": {
            "source": "polygon_flat",
            "paths": {
                "equities_min": "data/processed/equities_min/{YYYY}/{MM}/{YYYY}-{MM}-{DD}.parquet",
                "equities_5min": "data/processed/equities_5min/{YYYY}/{MM}/{YYYY}-{MM}-{DD}.parquet",
                "options_min": "data/processed/options_min/{YYYY}/{MM}/{YYYY}-{MM}-{DD}.parquet",
            },
            "tz": "America/New_York",
        },
        "broker": {"name": "tradier", "account_type": "paper"},
        "backtest": {
            "start": "2023-01-01",
            "end": "2024-01-01",
            "cash": 100000,
            "fees": {"percent_fee": 0.001},
        },
        "outputs": [
            "settings.json",
            "tearsheet.csv",
            "tearsheet.html",
            "trades.csv",
            "trades.html",
            "stats.csv",
        ],
    }
    
    # Add source tracking information
    if source_info:
        spec["source_tracking"] = {
            "youtube_channel": source_info.get("youtube_channel"),
            "youtube_video_id": source_info.get("youtube_video_id"),
            "youtube_video_title": source_info.get("youtube_video_title"),
            "youtube_video_url": source_info.get("youtube_video_url"),
            "video_publish_date": source_info.get("video_publish_date"),
            "strategy_category": source_info.get("strategy_category"),
            "strategy_subcategory": source_info.get("strategy_subcategory"),
            "market_type": source_info.get("market_type"),
            "underlying_asset": source_info.get("underlying_asset"),
            "analysis_date": source_info.get("analysis_date"),
            "chart_timeframe": source_info.get("chart_timeframe"),
            "entry_conditions": source_info.get("entry_conditions", []),
            "exit_conditions": source_info.get("exit_conditions", []),
            "manual_dates": source_info.get("manual_dates", {}),
            "confidence_score": source_info.get("confidence_score"),
            "notes": source_info.get("notes"),
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
        }
    
    return spec


def create_strategy_database_schema() -> str:
    """Create SQLite database schema for strategy management."""
    
    schema = """
    -- Strategy Database Schema
    -- Supports comprehensive source tracking and search capabilities
    
    CREATE TABLE IF NOT EXISTS strategies (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        slug TEXT UNIQUE NOT NULL,
        name TEXT NOT NULL,
        version TEXT DEFAULT '1.0',
        status TEXT DEFAULT 'active',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    
    CREATE TABLE IF NOT EXISTS strategy_sources (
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
    
    CREATE TABLE IF NOT EXISTS strategy_runs (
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
    
    CREATE TABLE IF NOT EXISTS strategy_tags (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        strategy_id INTEGER NOT NULL,
        tag_name TEXT NOT NULL,
        tag_value TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (strategy_id) REFERENCES strategies(id) ON DELETE CASCADE,
        UNIQUE(strategy_id, tag_name)
    );
    
    -- Indexes for efficient searching
    CREATE INDEX IF NOT EXISTS idx_strategies_slug ON strategies(slug);
    CREATE INDEX IF NOT EXISTS idx_strategies_status ON strategies(status);
    CREATE INDEX IF NOT EXISTS idx_sources_youtube_channel ON strategy_sources(youtube_channel);
    CREATE INDEX IF NOT EXISTS idx_sources_strategy_category ON strategy_sources(strategy_category);
    CREATE INDEX IF NOT EXISTS idx_sources_market_type ON strategy_sources(market_type);
    CREATE INDEX IF NOT EXISTS idx_sources_underlying_asset ON strategy_sources(underlying_asset);
    CREATE INDEX IF NOT EXISTS idx_runs_strategy_id ON strategy_runs(strategy_id);
    CREATE INDEX IF NOT EXISTS idx_runs_run_date ON strategy_runs(run_date);
    CREATE INDEX IF NOT EXISTS idx_tags_strategy_id ON strategy_tags(strategy_id);
    CREATE INDEX IF NOT EXISTS idx_tags_name ON strategy_tags(tag_name);
    """
    
    return schema


def create_strategy_search_functions() -> str:
    """Create SQL functions for advanced strategy searching."""
    
    functions = """
    -- Search strategies by multiple criteria
    CREATE OR REPLACE FUNCTION search_strategies(
        search_term TEXT DEFAULT NULL,
        youtube_channel TEXT DEFAULT NULL,
        strategy_category TEXT DEFAULT NULL,
        market_type TEXT DEFAULT NULL,
        underlying_asset TEXT DEFAULT NULL,
        min_confidence REAL DEFAULT 0.0
    ) RETURNS TABLE (
        strategy_id INTEGER,
        slug TEXT,
        name TEXT,
        youtube_channel TEXT,
        strategy_category TEXT,
        market_type TEXT,
        underlying_asset TEXT,
        confidence_score REAL,
        total_runs INTEGER,
        avg_return REAL
    ) AS $$
    BEGIN
        RETURN QUERY
        SELECT 
            s.id as strategy_id,
            s.slug,
            s.name,
            src.youtube_channel,
            src.strategy_category,
            src.market_type,
            src.underlying_asset,
            src.confidence_score,
            COUNT(r.id) as total_runs,
            AVG(r.total_return) as avg_return
        FROM strategies s
        LEFT JOIN strategy_sources src ON s.id = src.strategy_id
        LEFT JOIN strategy_runs r ON s.id = r.strategy_id
        WHERE s.status = 'active'
            AND (search_term IS NULL OR 
                 s.name LIKE '%' || search_term || '%' OR 
                 s.slug LIKE '%' || search_term || '%' OR
                 src.youtube_video_title LIKE '%' || search_term || '%')
            AND (youtube_channel IS NULL OR src.youtube_channel = youtube_channel)
            AND (strategy_category IS NULL OR src.strategy_category = strategy_category)
            AND (market_type IS NULL OR src.market_type = market_type)
            AND (underlying_asset IS NULL OR src.underlying_asset = underlying_asset)
            AND (src.confidence_score IS NULL OR src.confidence_score >= min_confidence)
        GROUP BY s.id, s.slug, s.name, src.youtube_channel, src.strategy_category, 
                 src.market_type, src.underlying_asset, src.confidence_score
        ORDER BY src.confidence_score DESC NULLS LAST, s.name;
    END;
    $$ LANGUAGE plpgsql;
    """
    
    return functions


def save_strategy_to_database(spec: Dict[str, Any], db_path: str = "strategies.db") -> bool:
    """Save strategy spec to database with source tracking."""
    try:
        import sqlite3
        
        # Create database if it doesn't exist
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Create tables if they don't exist
        schema = create_strategy_database_schema()
        cursor.executescript(schema)
        
        # Insert strategy
        cursor.execute("""
            INSERT OR REPLACE INTO strategies (slug, name, version, status)
            VALUES (?, ?, ?, ?)
        """, (spec["slug"], spec["name"], spec["version"], "active"))
        
        strategy_id = cursor.lastrowid
        
        # Insert source information if available
        if "source_tracking" in spec:
            source = spec["source_tracking"]
            cursor.execute("""
                INSERT OR REPLACE INTO strategy_sources (
                    strategy_id, youtube_channel, youtube_video_id, youtube_video_title,
                    youtube_video_url, video_publish_date, strategy_category, strategy_subcategory,
                    market_type, underlying_asset, analysis_date, chart_timeframe,
                    entry_conditions, exit_conditions, manual_dates, confidence_score, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                strategy_id,
                source.get("youtube_channel"),
                source.get("youtube_video_id"),
                source.get("youtube_video_title"),
                source.get("youtube_video_url"),
                source.get("video_publish_date"),
                source.get("strategy_category"),
                source.get("strategy_subcategory"),
                source.get("market_type"),
                source.get("underlying_asset"),
                source.get("analysis_date"),
                source.get("chart_timeframe"),
                json.dumps(source.get("entry_conditions", [])),
                json.dumps(source.get("exit_conditions", [])),
                json.dumps(source.get("manual_dates", {})),
                source.get("confidence_score"),
                source.get("notes")
            ))
        
        # Add tags for easy searching
        if "source_tracking" in spec:
            source = spec["source_tracking"]
            tags = [
                ("market_type", source.get("market_type")),
                ("strategy_category", source.get("strategy_category")),
                ("underlying_asset", source.get("underlying_asset")),
                ("youtube_channel", source.get("youtube_channel")),
            ]
            
            for tag_name, tag_value in tags:
                if tag_value:
                    cursor.execute("""
                        INSERT OR REPLACE INTO strategy_tags (strategy_id, tag_name, tag_value)
                        VALUES (?, ?, ?)
                    """, (strategy_id, tag_name, tag_value))
        
        conn.commit()
        conn.close()
        return True
        
    except Exception as e:
        print(f"Error saving strategy to database: {e}")
        return False


def search_strategies_by_criteria(criteria: Dict[str, Any], db_path: str = "strategies.db") -> List[Dict[str, Any]]:
    """Search strategies by various criteria."""
    try:
        import sqlite3
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Build query based on criteria
        query = """
            SELECT 
                s.id, s.slug, s.name, s.version, s.status,
                src.youtube_channel, src.youtube_video_id, src.youtube_video_title,
                src.strategy_category, src.market_type, src.underlying_asset,
                src.confidence_score, src.notes,
                COUNT(r.id) as total_runs,
                AVG(r.total_return) as avg_return
            FROM strategies s
            LEFT JOIN strategy_sources src ON s.id = src.strategy_id
            LEFT JOIN strategy_runs r ON s.id = r.strategy_id
            WHERE s.status = 'active'
        """
        
        params = []
        
        if criteria.get("search_term"):
            query += " AND (s.name LIKE ? OR s.slug LIKE ? OR src.youtube_video_title LIKE ?)"
            search_term = f"%{criteria['search_term']}%"
            params.extend([search_term, search_term, search_term])
        
        if criteria.get("youtube_channel"):
            query += " AND src.youtube_channel = ?"
            params.append(criteria["youtube_channel"])
        
        if criteria.get("strategy_category"):
            query += " AND src.strategy_category = ?"
            params.append(criteria["strategy_category"])
        
        if criteria.get("market_type"):
            query += " AND src.market_type = ?"
            params.append(criteria["market_type"])
        
        if criteria.get("underlying_asset"):
            query += " AND src.underlying_asset = ?"
            params.append(criteria["underlying_asset"])
        
        if criteria.get("min_confidence"):
            query += " AND src.confidence_score >= ?"
            params.append(criteria["min_confidence"])
        
        query += " GROUP BY s.id, s.slug, s.name, s.version, s.status, src.youtube_channel, src.youtube_video_id, src.youtube_video_title, src.strategy_category, src.market_type, src.underlying_asset, src.confidence_score, src.notes"
        query += " ORDER BY src.confidence_score DESC NULLS LAST, s.name"
        
        cursor.execute(query, params)
        rows = cursor.fetchall()
        
        # Convert to list of dictionaries
        columns = [description[0] for description in cursor.description]
        results = []
        for row in rows:
            results.append(dict(zip(columns, row)))
        
        conn.close()
        return results
        
    except Exception as e:
        print(f"Error searching strategies: {e}")
        return []


def get_strategy_statistics(db_path: str = "strategies.db") -> Dict[str, Any]:
    """Get comprehensive statistics about strategies in the database."""
    try:
        import sqlite3
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        stats = {}
        
        # Total strategies
        cursor.execute("SELECT COUNT(*) FROM strategies WHERE status = 'active'")
        stats["total_strategies"] = cursor.fetchone()[0]
        
        # Strategies by market type
        cursor.execute("""
            SELECT market_type, COUNT(*) 
            FROM strategy_sources 
            WHERE market_type IS NOT NULL 
            GROUP BY market_type
        """)
        stats["by_market_type"] = dict(cursor.fetchall())
        
        # Strategies by category
        cursor.execute("""
            SELECT strategy_category, COUNT(*) 
            FROM strategy_sources 
            WHERE strategy_category IS NOT NULL 
            GROUP BY strategy_category
        """)
        stats["by_strategy_category"] = dict(cursor.fetchall())
        
        # Top YouTube channels
        cursor.execute("""
            SELECT youtube_channel, COUNT(*) 
            FROM strategy_sources 
            WHERE youtube_channel IS NOT NULL 
            GROUP BY youtube_channel 
            ORDER BY COUNT(*) DESC 
            LIMIT 10
        """)
        stats["top_youtube_channels"] = dict(cursor.fetchall())
        
        # Average confidence score
        cursor.execute("SELECT AVG(confidence_score) FROM strategy_sources WHERE confidence_score IS NOT NULL")
        result = cursor.fetchone()[0]
        stats["avg_confidence_score"] = result if result else 0.0
        
        # Total runs
        cursor.execute("SELECT COUNT(*) FROM strategy_runs")
        stats["total_runs"] = cursor.fetchone()[0]
        
        # Average return across all runs
        cursor.execute("SELECT AVG(total_return) FROM strategy_runs WHERE total_return IS NOT NULL")
        result = cursor.fetchone()[0]
        stats["avg_total_return"] = result if result else 0.0
        
        conn.close()
        return stats
        
    except Exception as e:
        print(f"Error getting statistics: {e}")
        return {}


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Create a Strategy Spec v1 JSON file.")
    parser.add_argument("--name", required=True, help="The full name of the strategy (e.g., 'TTM Squeeze 1 Hour')")
    parser.add_argument("--slug", required=True, help="The slug for the strategy (e.g., 'ttm_squeeze_1h')")
    args = parser.parse_args()

    # Generate the spec using the function from the architect agent
    print(f"Generating spec for '{args.name}'...")
    spec_data = build_spec_skeleton(name=args.name, slug=args.slug)

    # Define the output path and create the directory
    strategy_dir = Path("strategies") / args.slug
    strategy_dir.mkdir(parents=True, exist_ok=True)
    spec_path = strategy_dir / "strategy_spec.json"

    # Save the spec file
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec_data, f, indent=2)

    print(f"Successfully created spec file at: {spec_path}")


