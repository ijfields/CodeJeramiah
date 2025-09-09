#!/usr/bin/env python3
"""
Extract exit strategies and profit-taking rules from the transcript
"""

import re

def extract_exit_strategies():
    """Extract profit-taking and exit strategy information from transcript"""
    
    print("🔍 EXTRACTING EXIT STRATEGIES FROM TRANSCRIPT")
    print("=" * 60)
    
    # Read the transcript
    with open("docs/mk university/zrce_strategy/transcripts/match transcript.txt", "r") as f:
        content = f.read().lower()
    
    # Key terms to search for
    exit_terms = [
        "take profit", "takeprofit", "tp1", "tp2", "tp 1", "tp 2",
        "exit", "sell", "close", "profit", "target", "take",
        "first target", "second target", "partial", "runner",
        "hold", "swing", "same day", "end of day"
    ]
    
    print("🎯 SEARCHING FOR EXIT-RELATED MENTIONS:")
    print()
    
    exit_mentions = []
    
    for term in exit_terms:
        # Find all mentions with context
        pattern = re.compile(f".{{0,150}}{re.escape(term)}.{{0,150}}", re.IGNORECASE)
        matches = pattern.findall(content)
        
        for match in matches:
            # Clean up the match
            clean_match = ' '.join(match.split())
            if len(clean_match) > 50:  # Only include substantial mentions
                exit_mentions.append({
                    'term': term,
                    'context': clean_match,
                    'length': len(clean_match)
                })
    
    # Remove duplicates and sort by relevance
    unique_mentions = []
    seen_contexts = set()
    
    for mention in exit_mentions:
        # Use first 100 characters as unique identifier
        context_key = mention['context'][:100]
        if context_key not in seen_contexts:
            seen_contexts.add(context_key)
            unique_mentions.append(mention)
    
    # Sort by length (longer contexts usually more informative)
    unique_mentions.sort(key=lambda x: x['length'], reverse=True)
    
    print(f"Found {len(unique_mentions)} unique exit-related mentions:\n")
    
    for i, mention in enumerate(unique_mentions[:10], 1):  # Show top 10
        print(f"📋 {i}. Term: '{mention['term']}'")
        print(f"   Context: {mention['context']}")
        print()
    
    # Look for specific timing patterns
    timing_patterns = [
        r"(\d+)\s*(?:minute|min|hour|hr)s?",
        r"same\s+day",
        r"end\s+of\s+day",
        r"(\d+)%\s*(?:profit|gain)",
        r"first\s+(?:target|tp)",
        r"second\s+(?:target|tp)"
    ]
    
    print("⏰ TIMING AND TARGET PATTERNS:")
    for pattern in timing_patterns:
        matches = re.findall(pattern, content, re.IGNORECASE)
        if matches:
            print(f"   Pattern '{pattern}': {matches[:5]}")  # Show first 5 matches
    
    # Look for specific price levels mentioned as targets
    price_patterns = [
        r"54[0-9]\.[0-9]{1,2}",  # 540-549 price range
        r"(\d+)\s*(?:cent|cents|\$)",  # Profit amounts
        r"(\d+)\s*(?:point|points|tick|ticks)"  # Point movements
    ]
    
    print("\n💰 PRICE AND PROFIT PATTERNS:")
    for pattern in price_patterns:
        matches = re.findall(pattern, content, re.IGNORECASE)
        if matches:
            print(f"   Pattern '{pattern}': {matches[:5]}")
    
    return unique_mentions

if __name__ == "__main__":
    mentions = extract_exit_strategies()
