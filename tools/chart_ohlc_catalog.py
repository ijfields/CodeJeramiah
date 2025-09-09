#!/usr/bin/env python3
"""
Manually catalog Open/High/Low/Close from each chart image
Then find matching dates in historical data
"""

import yfinance as yf
import pandas as pd
from datetime import datetime

def get_chart_ohlc_catalog():
    """
    Manually catalog OHLC values from visual inspection of chart images
    Based on reading the candlestick patterns and price axis
    """
    
    catalog = {
        # Chart 3_1: From transcript - A+ PUT setup
        "chart_3_1": {
            "supply_zone": 544.65,  # Transcript: "we draw this little line at 54465"
            "tp1": 544.11,          # Transcript: "in this scenario it's 54411"  
            "tp2": 543.85,          # Transcript: "we have this Zone which is the next Zone at 5 43.8"
            "grade": "A+",
            "notes": "A+ PUT setup from transcript - Supply zone 544.65, TP1 544.11, TP2 543.85"
        },
        
        # Chart 4_2: From the screenshots you shared
        "chart_4_2": {
            "open": 544.0,   # You mentioned "open around 544"
            "close": 544.1,  # From visual inspection
            "high": 544.7,   # Supply zone level
            "low": 543.8,    # Demand zone level  
            "grade": "A+",
            "notes": "Supply zone at 544.65, entry around 544"
        },
        
        # We'll add more as we inspect each chart
        "chart_2_1": {
            "open": None,    # To be filled
            "close": None,
            "high": None,
            "low": None,
            "grade": "A+",
            "notes": "Need to inspect chart"
        },
        
        "chart_4_1": {
            "open": None,
            "close": None, 
            "high": None,
            "low": None,
            "grade": "C+",
            "notes": "Need to inspect chart"
        },
        
        "chart_4_3": {
            "open": None,
            "close": None,
            "high": None, 
            "low": None,
            "grade": "D+",
            "notes": "Need to inspect chart"
        }
    }
    
    return catalog

def find_exact_matching_dates():
    """
    Find dates that exactly match the OHLC from each chart
    """
    
    print("🔍 FINDING EXACT MATCHES FOR CHART OHLC VALUES")
    print("=" * 60)
    
    # Get historical data (expanded range)
    spy = yf.Ticker("SPY")
    data = spy.history(start="2021-01-01", end="2025-01-31", interval="1d")
    
    print(f"📊 SPY Data Summary:")
    print(f"   Date range: 2022-2025")
    print(f"   Highest price: ${data['High'].max():.2f} on {data.loc[data['High'].idxmax()].name.strftime('%Y-%m-%d')}")
    print(f"   Lowest price: ${data['Low'].min():.2f} on {data.loc[data['Low'].idxmin()].name.strftime('%Y-%m-%d')}")
    print()
    
    catalog = get_chart_ohlc_catalog()
    results = []
    
    for chart_name, chart_data in catalog.items():
        if chart_data['open'] is None:
            print(f"⏸️  {chart_name}: Skipping - OHLC values not cataloged yet")
            continue
            
        print(f"\n📊 {chart_name} ({chart_data['grade']}):")
        print(f"   Looking for: O=${chart_data['open']:.1f} H=${chart_data['high']:.1f} L=${chart_data['low']:.1f} C=${chart_data['close']:.1f}")
        
        # Find matching dates with tolerance
        tolerance = 0.30  # 30 cents tolerance to account for reading precision
        
        matches = []
        for date, row in data.iterrows():
            open_match = abs(row['Open'] - chart_data['open']) <= tolerance
            high_match = abs(row['High'] - chart_data['high']) <= tolerance  
            low_match = abs(row['Low'] - chart_data['low']) <= tolerance
            close_match = abs(row['Close'] - chart_data['close']) <= tolerance
            
            if open_match and high_match and low_match and close_match:
                score = (abs(row['Open'] - chart_data['open']) + 
                        abs(row['High'] - chart_data['high']) + 
                        abs(row['Low'] - chart_data['low']) + 
                        abs(row['Close'] - chart_data['close']))
                
                matches.append({
                    'date': date.strftime('%Y-%m-%d'),
                    'open': row['Open'],
                    'high': row['High'],
                    'low': row['Low'],
                    'close': row['Close'],
                    'score': score,
                    'chart': chart_name,
                    'grade': chart_data['grade']
                })
        
        if matches:
            # Sort by best score (lowest difference)
            matches.sort(key=lambda x: x['score'])
            
            print(f"   🎯 Found {len(matches)} potential matches:")
            for i, match in enumerate(matches[:3]):  # Show top 3
                print(f"      {i+1}. {match['date']}: O=${match['open']:.2f} H=${match['high']:.2f} L=${match['low']:.2f} C=${match['close']:.2f} (score: {match['score']:.2f})")
                
            results.extend(matches)
        else:
            print(f"   ❌ No matches found within {tolerance} tolerance")
    
    # Save all results
    if results:
        df = pd.DataFrame(results)
        df = df.sort_values(['chart', 'score'])
        df.to_csv('chart_ohlc_matches.csv', index=False)
        
        print(f"\n📁 Results saved to: chart_ohlc_matches.csv")
        
        # Show best match for each chart
        print(f"\n🏆 BEST MATCHES:")
        for chart_name in df['chart'].unique():
            chart_matches = df[df['chart'] == chart_name]
            best_match = chart_matches.iloc[0]
            print(f"   {chart_name}: {best_match['date']} (score: {best_match['score']:.2f})")
    
    return results

def print_chart_inspection_guide():
    """
    Print a guide for inspecting chart images to extract OHLC
    """
    
    print("\n📋 CHART INSPECTION GUIDE")
    print("=" * 60)
    print("For each chart image, identify:")
    print("1. 📈 OPEN: First candle's open price (left side of chart)")
    print("2. 📊 HIGH: Highest point reached during the day")  
    print("3. 📉 LOW: Lowest point reached during the day")
    print("4. 🎯 CLOSE: Last candle's close price (right side of chart)")
    print()
    print("Current catalog status:")
    
    catalog = get_chart_ohlc_catalog()
    for chart_name, data in catalog.items():
        status = "✅ Complete" if data['open'] is not None else "⏸️  Needs inspection"
        print(f"   {chart_name}: {status}")

if __name__ == "__main__":
    print("📊 CHART OHLC CATALOG & MATCHER")
    print("=" * 60)
    
    # Show inspection guide
    print_chart_inspection_guide()
    
    # Find matches for charts we have data for
    results = find_exact_matching_dates()
    
    print("\n📋 NEXT STEPS:")
    print("1. Inspect remaining chart images to fill in OHLC values")
    print("2. Update the catalog in this script")
    print("3. Re-run to find matches for all charts")
    print("4. Verify matches by comparing chart images to historical data")
