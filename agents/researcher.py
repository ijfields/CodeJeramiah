from __future__ import annotations

"""Enhanced Researcher agent.

Responsible for collecting market hypotheses, signals, constraints, and comprehensive
source tracking information to inform a concrete strategy spec.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime
import re
from dataclasses import dataclass, asdict


@dataclass
class SourceInfo:
    """Comprehensive source tracking information."""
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


@dataclass
class ResearchInputs:
    """Enhanced research inputs with source tracking."""
    topic: str
    source_info: SourceInfo
    market_hypotheses: List[str]
    signals: List[str]
    constraints: List[str]
    notes: str
    timestamp: str


def extract_youtube_info(url: str) -> Dict[str, str]:
    """Extract YouTube information from URL."""
    video_id_match = re.search(r'(?:youtube\.com/watch\?v=|youtu\.be/)([a-zA-Z0-9_-]+)', url)
    if video_id_match:
        return {"youtube_video_id": video_id_match.group(1)}
    return {}


def classify_strategy_by_keywords(description: str) -> Dict[str, str]:
    """Classify strategy based on keywords in description."""
    description_lower = description.lower()
    
    # Strategy categories based on options taxonomy
    categories = {
        "Bull Call Spread": ["bull call", "call spread", "bullish call"],
        "Bear Put Spread": ["bear put", "put spread", "bearish put"],
        "Iron Condor": ["iron condor", "condor"],
        "Butterfly Spread": ["butterfly", "fly spread"],
        "Straddle": ["straddle"],
        "Strangle": ["strangle"],
        "Covered Call": ["covered call"],
        "Cash Secured Put": ["cash secured put", "csp"],
        "Calendar Spread": ["calendar", "time spread"],
        "Diagonal Spread": ["diagonal"],
        "Iron Butterfly": ["iron butterfly"],
        "Jade Lizard": ["jade lizard"],
        "Poor Man's Covered Call": ["poor man", "pmcc"],
        "Wheel Strategy": ["wheel"],
        "Naked Call": ["naked call"],
        "Naked Put": ["naked put"],
    }
    
    for category, keywords in categories.items():
        if any(keyword in description_lower for keyword in keywords):
            return {"strategy_category": category}
    
    return {}


def extract_market_info(description: str) -> Dict[str, str]:
    """Extract market type and underlying asset information."""
    description_lower = description.lower()
    
    # Market types
    market_types = {
        "Options": ["option", "call", "put", "strike", "expiration"],
        "Stocks": ["stock", "share", "equity"],
        "Futures": ["future", "contract"],
        "Forex": ["forex", "currency", "fx", "eur/usd", "gbp/usd"],
        "Crypto": ["crypto", "bitcoin", "btc", "ethereum", "eth"],
    }
    
    market_type = None
    for mt, keywords in market_types.items():
        if any(keyword in description_lower for keyword in keywords):
            market_type = mt
            break
    
    # Extract underlying asset (ticker symbols)
    ticker_pattern = r'\b[A-Z]{1,5}\b'
    tickers = re.findall(ticker_pattern, description.upper())
    
    # Filter out common words that might be mistaken for tickers
    common_words = {'THE', 'AND', 'FOR', 'WITH', 'FROM', 'THIS', 'THAT', 'WILL', 'CAN', 'ARE', 'WAS', 'HAS', 'HAD'}
    tickers = [t for t in tickers if t not in common_words]
    
    underlying_asset = tickers[0] if tickers else None
    
    result = {}
    if market_type:
        result["market_type"] = market_type
    if underlying_asset:
        result["underlying_asset"] = underlying_asset
    
    return result


def propose_strategy_inputs(topic: str, source_url: Optional[str] = None, 
                          description: Optional[str] = None) -> Dict[str, Any]:
    """Enhanced strategy inputs with comprehensive source tracking."""
    
    # Initialize source info
    source_info = SourceInfo()
    
    # Extract YouTube information if URL provided
    if source_url:
        youtube_info = extract_youtube_info(source_url)
        source_info.youtube_video_url = source_url
        if "youtube_video_id" in youtube_info:
            source_info.youtube_video_id = youtube_info["youtube_video_id"]
    
    # Classify strategy and extract market info if description provided
    if description:
        strategy_info = classify_strategy_by_keywords(description)
        market_info = extract_market_info(description)
        
        # Update source info
        for key, value in strategy_info.items():
            setattr(source_info, key, value)
        for key, value in market_info.items():
            setattr(source_info, key, value)
    
    # Set timestamp
    timestamp = datetime.now().isoformat()
    
    # Create research inputs
    research_inputs = ResearchInputs(
        topic=topic,
        source_info=source_info,
        market_hypotheses=[
            "Strategy demonstrates profitable opportunities in current market conditions",
            "Risk management principles are clearly defined",
            "Entry and exit criteria are well-established"
        ],
        signals=[
            "Technical analysis signals",
            "Options chain analysis",
            "Market sentiment indicators"
        ],
        constraints=[
            "Capital requirements",
            "Risk tolerance",
            "Time horizon"
        ],
        notes="Enhanced research with comprehensive source tracking",
        timestamp=timestamp
    )
    
    return asdict(research_inputs)


def update_source_info(source_info: SourceInfo, **kwargs) -> SourceInfo:
    """Update source information with new data."""
    for key, value in kwargs.items():
        if hasattr(source_info, key):
            setattr(source_info, key, value)
    return source_info


def validate_source_info(source_info: SourceInfo) -> Dict[str, Any]:
    """Validate source information and provide recommendations."""
    issues = []
    recommendations = []
    
    # Check required fields
    if not source_info.youtube_channel and not source_info.youtube_video_id:
        issues.append("Missing YouTube source information")
        recommendations.append("Provide YouTube channel name or video ID")
    
    if not source_info.strategy_category:
        issues.append("Strategy category not identified")
        recommendations.append("Review strategy description for classification keywords")
    
    if not source_info.market_type:
        issues.append("Market type not identified")
        recommendations.append("Specify if this is Options, Stocks, Futures, or Forex strategy")
    
    if not source_info.underlying_asset:
        issues.append("Underlying asset not identified")
        recommendations.append("Specify the primary trading instrument (e.g., TSLA, SPY)")
    
    # Calculate confidence score
    confidence_score = 1.0
    if issues:
        confidence_score = max(0.0, 1.0 - (len(issues) * 0.2))
    
    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "recommendations": recommendations,
        "confidence_score": confidence_score
    }


