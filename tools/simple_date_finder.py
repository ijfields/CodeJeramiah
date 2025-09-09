#!/usr/bin/env python3
"""
Simple Date Finder using Yahoo Finance
Find the date when SPY hit specific price levels from chart_3_1/chart_4_2
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

def find_chart_date():
    """Find the date when SPY hit the price levels from the chart"""
    
    # Key price levels from the chart screenshots
    target_levels = {
        "supply_zone_top": 544.65,
        "tp1": 544.11, 
        "tp2": 543.85,
        "tolerance": 0.15  # Allow 15 cents tolerance
    }
    
    print("🔍 Searching for SPY date matching chart price levels...")
    print(f"Target levels: Supply Zone ~${target_levels['supply_zone_top']}")
    print(f"TP1: ${target_levels['tp1']}, TP2: ${target_levels['tp2']}")
    print("=" * 60)
    
    # Download SPY data for 2023-2024 (expanded range)
    spy = yf.Ticker("SPY")
    data = spy.history(start="2023-01-01", end="2024-12-31", interval="1d")
    
    # Also show the highest prices to help debug
    print(f"📊 SPY Data Summary:")
    print(f"   Highest price in range: ${data['High'].max():.2f}")
    print(f"   Date of highest price: {data.loc[data['High'].idxmax()].name.strftime('%Y-%m-%d')}")
    print(f"   Price range: ${data['Low'].min():.2f} - ${data['High'].max():.2f}")
    print()
    
    candidates = []
    
    for date, row in data.iterrows():
        high = row['High']
        low = row['Low']
        
        # Check if this day's high matches our supply zone
        supply_match = abs(high - target_levels['supply_zone_top']) <= target_levels['tolerance']
        
        # Check if the day's range includes our take profit levels
        tp1_in_range = low <= target_levels['tp1'] <= high
        tp2_in_range = low <= target_levels['tp2'] <= high
        
        if supply_match and tp1_in_range and tp2_in_range:
            candidates.append({
                'date': date.strftime('%Y-%m-%d'),
                'high': high,
                'low': low,
                'open': row['Open'],
                'close': row['Close'],
                'supply_diff': abs(high - target_levels['supply_zone_top']),
                'score': 'PERFECT MATCH'
            })
            print(f"🎯 PERFECT MATCH: {date.strftime('%Y-%m-%d')}")
            print(f"   High: ${high:.2f} (target: ${target_levels['supply_zone_top']:.2f})")
            print(f"   Range: ${low:.2f} - ${high:.2f}")
            print(f"   TP1 ({target_levels['tp1']}) ✅, TP2 ({target_levels['tp2']}) ✅")
            
        elif supply_match:
            candidates.append({
                'date': date.strftime('%Y-%m-%d'),
                'high': high,
                'low': low,
                'open': row['Open'],
                'close': row['Close'],
                'supply_diff': abs(high - target_levels['supply_zone_top']),
                'score': 'HIGH MATCH (supply zone only)'
            })
            print(f"📈 High Match: {date.strftime('%Y-%m-%d')} - High: ${high:.2f}")
    
    print("\n" + "=" * 60)
    print("SUMMARY OF CANDIDATES:")
    
    if candidates:
        df = pd.DataFrame(candidates)
        df = df.sort_values('supply_diff')  # Sort by closest match
        
        print(f"\nFound {len(candidates)} potential dates:")
        for _, row in df.iterrows():
            print(f"  {row['date']}: {row['score']}")
            print(f"    High: ${row['high']:.2f}, Low: ${row['low']:.2f}")
            print(f"    Open: ${row['open']:.2f}, Close: ${row['close']:.2f}")
            print()
        
        # Save results
        df.to_csv('chart_date_candidates.csv', index=False)
        print("📁 Results saved to: chart_date_candidates.csv")
        
    else:
        print("❌ No matching dates found in 2024 data.")
        print("Consider expanding the search range or adjusting tolerance.")
    
    return candidates

if __name__ == "__main__":
    try:
        candidates = find_chart_date()
        
        if candidates:
            best_match = candidates[0]  # First one after sorting by closest match
            print(f"\n🏆 BEST CANDIDATE: {best_match['date']}")
            print("This is likely the correct date for chart_3_1/chart_4_2")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure yfinance is installed: pip install yfinance")
