#!/usr/bin/env python3
"""
Extract all price levels mentioned in the match transcript
"""

import re
import json

def extract_price_levels():
    """Extract price levels and their context from the transcript"""
    
    print("🔍 EXTRACTING PRICE LEVELS FROM TRANSCRIPT")
    print("=" * 60)
    
    # Read the transcript
    with open("docs/mk university/zrce_strategy/transcripts/match transcript.txt", "r") as f:
        content = f.read()
    
    # Find all price-like patterns with context
    patterns = [
        # Patterns like "544.65", "543.85", etc.
        r'\b(\d{3}\.\d{1,2})\b',
        # Patterns like "54465" (without decimal)
        r'\b(5[0-9]{4})\b',
        # Patterns like "533 57" (space separated)
        r'\b(5[0-9]{2})\s+([0-9]{1,2})\b'
    ]
    
    price_mentions = []
    
    for pattern in patterns:
        matches = re.finditer(pattern, content)
        for match in matches:
            start = max(0, match.start() - 100)
            end = min(len(content), match.end() + 100)
            context = content[start:end]
            
            if pattern == patterns[2]:  # Space separated pattern
                price = f"{match.group(1)}.{match.group(2)}"
            elif pattern == patterns[1]:  # No decimal pattern
                price_str = match.group(1)
                if len(price_str) == 5:
                    price = f"{price_str[:3]}.{price_str[3:]}"
                else:
                    price = price_str
            else:
                price = match.group(1)
            
            try:
                price_float = float(price)
                # Only include reasonable SPY prices (400-600 range)
                if 400 <= price_float <= 600:
                    price_mentions.append({
                        'price': price_float,
                        'price_str': price,
                        'context': context.strip(),
                        'pattern': pattern
                    })
            except ValueError:
                continue
    
    # Remove duplicates and sort
    unique_prices = {}
    for mention in price_mentions:
        key = mention['price']
        if key not in unique_prices:
            unique_prices[key] = mention
    
    sorted_prices = sorted(unique_prices.values(), key=lambda x: x['price'])
    
    print(f"Found {len(sorted_prices)} unique price levels:\n")
    
    for mention in sorted_prices:
        print(f"💰 ${mention['price']:.2f}")
        # Show key context words around the price
        context_words = mention['context'].replace('\n', ' ').split()
        price_index = -1
        for i, word in enumerate(context_words):
            if mention['price_str'] in word:
                price_index = i
                break
        
        if price_index >= 0:
            start_idx = max(0, price_index - 10)
            end_idx = min(len(context_words), price_index + 10)
            relevant_context = ' '.join(context_words[start_idx:end_idx])
            print(f"   Context: ...{relevant_context}...")
        print()
    
    # Save to file for analysis
    with open('transcript_price_levels.json', 'w') as f:
        json.dump(sorted_prices, f, indent=2)
    
    print(f"📁 Detailed results saved to: transcript_price_levels.json")
    
    # Extract potential chart assignments
    key_levels = {
        533.57: "C+ setup major zone",
        542.40: "A+ setup area", 
        543.85: "A+ PUT TP2",
        544.11: "A+ PUT TP1", 
        544.65: "A+ PUT supply zone",
        547.26: "A+ CALL TP"
    }
    
    print("\n🎯 KEY LEVELS FOR CHART MATCHING:")
    for price, desc in key_levels.items():
        print(f"   ${price:.2f}: {desc}")
    
    return sorted_prices, key_levels

if __name__ == "__main__":
    prices, key_levels = extract_price_levels()
