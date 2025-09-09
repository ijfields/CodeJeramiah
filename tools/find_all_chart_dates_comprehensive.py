#!/usr/bin/env python3
"""
Comprehensive chart date finder using transcript levels + additional analysis
"""

import yfinance as yf
import pandas as pd
from datetime import datetime
import os

def find_all_chart_dates():
    """Find dates for all chart images using transcript levels and pattern analysis"""
    
    print("🔍 COMPREHENSIVE CHART DATE FINDER")
    print("=" * 60)
    
    # Price levels from transcript
    transcript_levels = {
        533.57: "C+ setup major zone",
        542.40: "A+ setup area", 
        543.85: "A+ PUT TP2 (inferred)",  # This was mentioned but not extracted
        544.11: "A+ PUT TP1",
        544.65: "A+ PUT supply zone", 
        547.26: "A+ CALL TP"
    }
    
    # Chart patterns from transcript and day_trading_match_cards.md
    chart_assignments = {
        # Already confirmed
        "chart_3_1": {"levels": [544.65, 544.11, 543.85], "type": "A+ PUT", "confirmed_date": "2024-07-03"},
        "chart_4_2": {"levels": [547.26], "type": "A+ CALL", "confirmed_date": "2024-07-19"},
        
        # To find
        "chart_2_1": {"levels": [544.65, 544.11, 543.85], "type": "A+ PUT variant", "confirmed_date": None},
        "chart_3_2": {"levels": [544.65, 544.11], "type": "B+ PUT (missing small RC)", "confirmed_date": None},
        "chart_4_1": {"levels": [533.57], "type": "C+ uptrending", "confirmed_date": None},
        "chart_4_3": {"levels": [544.65], "type": "D+ risky", "confirmed_date": None},
        "chart_5_1": {"levels": [], "type": "F+ downtrend chase", "confirmed_date": None},
        "chart_5_2": {"levels": [], "type": "S+ no trade", "confirmed_date": None},
        "chart_5_3": {"levels": [533.57], "type": "C+ grading example", "confirmed_date": None},
        "chart_5_4": {"levels": [533.57], "type": "D+ grading example", "confirmed_date": None},
        "chart_6_1": {"levels": [547.26], "type": "B+ don't let wins trick you", "confirmed_date": None},
        "chart_6_2": {"levels": [544.65], "type": "B+ fails example", "confirmed_date": None}
    }
    
    # Get SPY data
    spy = yf.Ticker("SPY")
    data = spy.history(start="2020-01-01", end="2025-01-31", interval="1d")
    
    print(f"📊 Analyzing {len(data)} trading days from 2020-2025")
    print()
    
    results = []
    
    for chart_name, chart_info in chart_assignments.items():
        if chart_info["confirmed_date"]:
            print(f"✅ {chart_name}: Already confirmed as {chart_info['confirmed_date']}")
            continue
            
        print(f"\n🎯 {chart_name}: {chart_info['type']}")
        
        if not chart_info["levels"]:
            print(f"   ⏭️  Skipping - no specific price levels to match")
            continue
            
        print(f"   Looking for levels: {chart_info['levels']}")
        
        matches = []
        tolerance = 0.15  # 15 cent tolerance
        
        for date, row in data.iterrows():
            high = row['High']
            low = row['Low']
            
            # Check if this day hit the required levels
            level_hits = 0
            total_score = 0
            
            for level in chart_info["levels"]:
                hit_level = abs(high - level) <= tolerance or abs(low - level) <= tolerance or (low <= level <= high)
                if hit_level:
                    level_hits += 1
                    # Score based on closest price to level
                    score = min(abs(high - level), abs(low - level), abs((high + low)/2 - level))
                    total_score += score
            
            # Require hitting most levels (at least 2/3 for multi-level, or 1/1 for single level)
            required_hits = max(1, len(chart_info["levels"]) * 2 // 3)
            
            if level_hits >= required_hits:
                avg_score = total_score / level_hits if level_hits > 0 else 999
                
                matches.append({
                    'date': date.strftime('%Y-%m-%d'),
                    'high': high,
                    'low': low,
                    'open': row['Open'],
                    'close': row['Close'],
                    'level_hits': level_hits,
                    'avg_score': avg_score,
                    'chart': chart_name,
                    'type': chart_info['type'],
                    'levels': chart_info['levels']
                })
        
        if matches:
            # Sort by level hits (more is better) then by score (lower is better)
            matches.sort(key=lambda x: (-x['level_hits'], x['avg_score']))
            
            print(f"   🎯 Found {len(matches)} potential matches:")
            for i, match in enumerate(matches[:5]):  # Show top 5
                print(f"      {i+1}. {match['date']}: OHLC ${match['open']:.2f}/${match['high']:.2f}/${match['low']:.2f}/${match['close']:.2f}")
                print(f"         Hits: {match['level_hits']}/{len(chart_info['levels'])}, Score: {match['avg_score']:.3f}")
            
            results.extend(matches)
        else:
            print(f"   ❌ No matches found")
    
    # Save all results
    if results:
        df = pd.DataFrame(results)
        df.to_csv('comprehensive_chart_matches.csv', index=False)
        
        print(f"\n📁 Results saved to: comprehensive_chart_matches.csv")
        print(f"📊 Found matches for {len(df['chart'].unique())} charts")
        
        # Show best match for each chart
        print(f"\n🏆 BEST MATCHES BY CHART:")
        print(f"{'Chart':<12} {'Date':<12} {'Type':<25} {'Score':<8}")
        print("-" * 65)
        
        for chart_name in sorted(df['chart'].unique()):
            chart_matches = df[df['chart'] == chart_name]
            best_match = chart_matches.iloc[0]
            print(f"{chart_name:<12} {best_match['date']:<12} {best_match['type']:<25} {best_match['avg_score']:.3f}")
    
    return results

if __name__ == "__main__":
    results = find_all_chart_dates()
