#!/usr/bin/env python3
"""
Find chart dates using the exact price levels from the transcript
"""

import yfinance as yf
import pandas as pd
from datetime import datetime

def find_dates_by_price_levels():
    """Find dates where SPY traded at the specific levels mentioned in transcript"""
    
    print("🔍 FINDING DATES USING TRANSCRIPT PRICE LEVELS")
    print("=" * 60)
    
    # From transcript - exact levels mentioned by instructor
    chart_levels = {
        "chart_3_1_put": {
            "supply_zone": 544.65,
            "tp1": 544.11, 
            "tp2": 543.85,
            "description": "A+ PUT setup from transcript"
        },
        "chart_4_2_call": {
            "tp_level": 547.26,
            "description": "A+ CALL setup from transcript" 
        },
        "c_plus_setup": {
            "major_zone": 533.57,
            "description": "C+ setup from transcript"
        }
    }
    
    # Get SPY data for wider range
    spy = yf.Ticker("SPY")
    data = spy.history(start="2020-01-01", end="2025-01-31", interval="1d")
    
    print(f"📊 Searching SPY data from 2020-2025")
    print(f"   Total trading days: {len(data)}")
    print(f"   Price range: ${data['Low'].min():.2f} - ${data['High'].max():.2f}")
    print()
    
    results = []
    
    for chart_name, levels in chart_levels.items():
        print(f"\n🎯 {chart_name}: {levels['description']}")
        
        if chart_name == "chart_3_1_put":
            # For PUT setup: look for days that hit supply zone AND both take profits
            supply = levels['supply_zone']
            tp1 = levels['tp1']
            tp2 = levels['tp2']
            
            print(f"   Looking for: Supply {supply}, TP1 {tp1}, TP2 {tp2}")
            
            tolerance = 0.05  # 5 cent tolerance
            matches = []
            
            for date, row in data.iterrows():
                high = row['High']
                low = row['Low']
                
                # Check if the day hit all three levels
                hit_supply = abs(high - supply) <= tolerance or (low <= supply <= high)
                hit_tp1 = abs(low - tp1) <= tolerance or abs(high - tp1) <= tolerance or (low <= tp1 <= high)
                hit_tp2 = abs(low - tp2) <= tolerance or abs(high - tp2) <= tolerance or (low <= tp2 <= high)
                
                if hit_supply and hit_tp1 and hit_tp2:
                    score = abs(high - supply) + abs(min(abs(low - tp1), abs(high - tp1), abs((high + low)/2 - tp1))) + abs(min(abs(low - tp2), abs(high - tp2), abs((high + low)/2 - tp2)))
                    
                    matches.append({
                        'date': date.strftime('%Y-%m-%d'),
                        'high': high,
                        'low': low,
                        'open': row['Open'],
                        'close': row['Close'],
                        'score': score,
                        'chart': chart_name,
                        'description': levels['description']
                    })
                    
            if matches:
                matches.sort(key=lambda x: x['score'])
                print(f"   🎯 Found {len(matches)} potential matches:")
                for i, match in enumerate(matches[:5]):  # Show top 5
                    print(f"      {i+1}. {match['date']}: OHLC ${match['open']:.2f}/${match['high']:.2f}/${match['low']:.2f}/${match['close']:.2f} (score: {match['score']:.3f})")
                results.extend(matches)
            else:
                print(f"   ❌ No matches found")
        
        elif chart_name == "chart_4_2_call":
            # For CALL setup: look for days that hit the TP level
            tp = levels['tp_level']
            print(f"   Looking for: TP level {tp}")
            
            tolerance = 0.10
            matches = []
            
            for date, row in data.iterrows():
                high = row['High']
                low = row['Low']
                
                hit_tp = abs(high - tp) <= tolerance or abs(low - tp) <= tolerance or (low <= tp <= high)
                
                if hit_tp:
                    score = min(abs(high - tp), abs(low - tp))
                    matches.append({
                        'date': date.strftime('%Y-%m-%d'),
                        'high': high,
                        'low': low,
                        'open': row['Open'], 
                        'close': row['Close'],
                        'score': score,
                        'chart': chart_name,
                        'description': levels['description']
                    })
                    
            if matches:
                matches.sort(key=lambda x: x['score'])
                print(f"   🎯 Found {len(matches)} potential matches:")
                for i, match in enumerate(matches[:5]):
                    print(f"      {i+1}. {match['date']}: OHLC ${match['open']:.2f}/${match['high']:.2f}/${match['low']:.2f}/${match['close']:.2f} (score: {match['score']:.3f})")
                results.extend(matches)
            else:
                print(f"   ❌ No matches found")
    
    # Save all results
    if results:
        df = pd.DataFrame(results)
        df = df.sort_values(['chart', 'score'])
        df.to_csv('transcript_level_matches.csv', index=False)
        
        print(f"\n📁 Results saved to: transcript_level_matches.csv")
        print(f"📊 Found {len(results)} total matches")
        
        # Show best match for each chart
        print(f"\n🏆 BEST MATCHES BY CHART:")
        for chart_name in df['chart'].unique():
            chart_matches = df[df['chart'] == chart_name]
            best_match = chart_matches.iloc[0]
            print(f"   {chart_name}: {best_match['date']} (score: {best_match['score']:.3f})")
            print(f"      OHLC: ${best_match['open']:.2f}/${best_match['high']:.2f}/${best_match['low']:.2f}/${best_match['close']:.2f}")
    
    return results

if __name__ == "__main__":
    results = find_dates_by_price_levels()
