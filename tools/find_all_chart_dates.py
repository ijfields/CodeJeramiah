#!/usr/bin/env python3
"""
Find dates for ALL chart images using Yahoo Finance
Match each chart's price range to specific trading days
"""

import yfinance as yf
import pandas as pd
import os
from datetime import datetime

def get_price_ranges_from_charts():
    """Define expected price ranges for each chart based on visual inspection"""
    
    # These are approximate ranges based on visual inspection of the charts
    # We'll refine these as we get results
    chart_ranges = {
        # Charts showing ~$544 range (like chart_4_2)
        "chart_4_2": {"high_around": 544.7, "low_around": 543.8, "grade": "A+"},
        "chart_4_1": {"high_around": 544.5, "low_around": 543.5, "grade": "C+"},
        "chart_4_3": {"high_around": 544.8, "low_around": 544.0, "grade": "D+"},
        
        # Charts showing lower ranges (March timeframe)
        "chart_3_1": {"high_around": 544.7, "low_around": 543.8, "grade": "A+"},
        "chart_3_2": {"high_around": 544.5, "low_around": 543.5, "grade": "B+"},
        
        "chart_2_1": {"high_around": 544.6, "low_around": 543.9, "grade": "A+"},
        
        # We'll add more as we identify patterns
    }
    
    return chart_ranges

def find_matching_dates():
    """Find dates that match each chart's price action"""
    
    print("🔍 Finding dates for all chart images...")
    print("=" * 60)
    
    # Get SPY data for expanded timeframe
    spy = yf.Ticker("SPY")
    data = spy.history(start="2023-01-01", end="2024-12-31", interval="1d")
    
    print(f"📊 SPY Data Summary (2023-2024):")
    print(f"   Highest price: ${data['High'].max():.2f}")
    print(f"   Lowest price: ${data['Low'].min():.2f}")
    print(f"   Date of highest: {data.loc[data['High'].idxmax()].name.strftime('%Y-%m-%d')}")
    print()
    
    chart_ranges = get_price_ranges_from_charts()
    results = []
    
    # Find days in the $543-545 range (where most charts seem to be)
    target_range = data[(data['High'] >= 543.5) & (data['High'] <= 545.0)]
    
    print(f"📅 Found {len(target_range)} days with highs between $543.50-$545.00:")
    print()
    
    for date, row in target_range.iterrows():
        date_str = date.strftime('%Y-%m-%d')
        high = row['High']
        low = row['Low']
        open_price = row['Open']
        close = row['Close']
        
        print(f"📈 {date_str}")
        print(f"   OHLC: ${open_price:.2f} / ${high:.2f} / ${low:.2f} / ${close:.2f}")
        print(f"   Range: ${high - low:.2f}")
        
        # Check which charts might match this day
        potential_matches = []
        for chart_name, chart_info in chart_ranges.items():
            high_diff = abs(high - chart_info["high_around"])
            low_diff = abs(low - chart_info["low_around"])
            
            if high_diff <= 0.15 and low_diff <= 0.15:  # Within 15 cents
                potential_matches.append(f"{chart_name} ({chart_info['grade']})")
        
        if potential_matches:
            print(f"   🎯 Potential matches: {', '.join(potential_matches)}")
        
        results.append({
            'date': date_str,
            'open': open_price,
            'high': high,
            'low': low,
            'close': close,
            'range': high - low,
            'potential_charts': '; '.join(potential_matches) if potential_matches else ''
        })
        print()
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv('all_chart_date_candidates.csv', index=False)
    
    print("=" * 60)
    print(f"📁 Results saved to: all_chart_date_candidates.csv")
    print(f"📊 Found {len(results)} trading days in target range")
    
    # Show summary of dates with potential matches
    matches = df[df['potential_charts'] != '']
    if len(matches) > 0:
        print(f"\n🎯 {len(matches)} dates with potential chart matches:")
        for _, row in matches.iterrows():
            print(f"   {row['date']}: {row['potential_charts']}")
    
    return results

def list_all_chart_files():
    """List all chart files we need to find dates for"""
    
    images_dir = "docs/mk university/zrce_strategy/match/images"
    
    if not os.path.exists(images_dir):
        print(f"❌ Directory not found: {images_dir}")
        return []
    
    chart_files = [f for f in os.listdir(images_dir) if f.endswith('.png')]
    chart_files.sort()
    
    print(f"📂 Found {len(chart_files)} chart images to process:")
    for i, filename in enumerate(chart_files, 1):
        chart_name = filename.replace('.png', '')
        print(f"   {i:2d}. {chart_name}")
    
    return chart_files

if __name__ == "__main__":
    print("🗂️  CHART DATE FINDER")
    print("=" * 60)
    
    # First, list all chart files
    chart_files = list_all_chart_files()
    print()
    
    # Then find matching dates
    if chart_files:
        results = find_matching_dates()
        
        print("\n📋 NEXT STEPS:")
        print("1. Review all_chart_date_candidates.csv")
        print("2. Manually verify chart images against candidate dates")
        print("3. Create final mapping of chart_name -> date")
    else:
        print("❌ No chart files found to process")
