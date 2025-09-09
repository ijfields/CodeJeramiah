#!/usr/bin/env python3
"""
Volatility-Based Date Selector for ZRCE Strategy
Identifies high-volatility dates that are more likely to produce ZRCE setups
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
import json
from pathlib import Path

# Add the root directory to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

class VolatilityDateSelector:
    """
    Identifies high-volatility dates for ZRCE strategy testing
    """
    
    def __init__(self, polygon_api_key=None):
        self.polygon_api_key = polygon_api_key or os.environ.get("POLYGON_API_KEY")
        self.results_dir = Path("data/volatility_analysis")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
    def calculate_daily_volatility(self, symbol="SPY", start_date="2024-01-01", end_date="2024-12-31"):
        """
        Calculate daily volatility for SPY using Polygon API
        """
        print(f"Calculating volatility for {symbol} from {start_date} to {end_date}")
        
        # Get daily data from Polygon
        url = f"https://api.polygon.io/v2/aggs/ticker/{symbol}/range/1/day/{start_date}/{end_date}"
        params = {
            "apiKey": self.polygon_api_key,
            "adjusted": "true",
            "sort": "asc"
        }
        
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            if data['status'] != 'OK':
                raise Exception(f"Polygon API error: {data['status']}")
            
            # Convert to DataFrame
            df = pd.DataFrame(data['results'])
            df['date'] = pd.to_datetime(df['t'], unit='ms')
            df = df.set_index('date')
            
            # Calculate daily volatility (standard deviation of returns)
            df['returns'] = df['c'].pct_change()
            df['volatility'] = df['returns'].rolling(window=20).std() * np.sqrt(252)  # Annualized
            
            # Calculate additional volatility metrics
            df['high_low_range'] = (df['h'] - df['l']) / df['c']  # Daily range as % of close
            df['volume_volatility'] = df['v'].rolling(window=20).std() / df['v'].rolling(window=20).mean()
            
            return df
            
        except Exception as e:
            print(f"Error fetching data: {str(e)}")
            return None
    
    def identify_high_volatility_dates(self, df, volatility_percentile=80, min_volume=1000000):
        """
        Identify dates with high volatility that are good for ZRCE testing
        """
        if df is None or df.empty:
            return []
        
        # Filter for trading days with sufficient volume
        df_filtered = df[df['v'] >= min_volume].copy()
        
        # Calculate volatility thresholds
        volatility_threshold = df_filtered['volatility'].quantile(volatility_percentile / 100)
        range_threshold = df_filtered['high_low_range'].quantile(volatility_percentile / 100)
        
        # Identify high volatility dates
        high_vol_dates = df_filtered[
            (df_filtered['volatility'] >= volatility_threshold) |
            (df_filtered['high_low_range'] >= range_threshold)
        ].copy()
        
        # Add volatility score
        high_vol_dates['volatility_score'] = (
            high_vol_dates['volatility'] / volatility_threshold * 0.6 +
            high_vol_dates['high_low_range'] / range_threshold * 0.4
        )
        
        # Sort by volatility score
        high_vol_dates = high_vol_dates.sort_values('volatility_score', ascending=False)
        
        return high_vol_dates
    
    def analyze_market_conditions(self, df, target_date):
        """
        Analyze market conditions around a specific date
        """
        if df is None or target_date not in df.index:
            return None
        
        # Get data for the target date and surrounding days
        target_idx = df.index.get_loc(target_date)
        start_idx = max(0, target_idx - 10)
        end_idx = min(len(df), target_idx + 10)
        
        window_data = df.iloc[start_idx:end_idx]
        target_data = df.loc[target_date]
        
        analysis = {
            'target_date': target_date,
            'target_volatility': target_data['volatility'],
            'target_range': target_data['high_low_range'],
            'target_volume': target_data['v'],
            'volatility_score': target_data.get('volatility_score', 0),
            
            # Pre-market conditions (10 days before)
            'pre_volatility_avg': window_data.iloc[:10]['volatility'].mean(),
            'pre_range_avg': window_data.iloc[:10]['high_low_range'].mean(),
            
            # Market context
            'volatility_rank': (df['volatility'] > target_data['volatility']).sum() / len(df),
            'range_rank': (df['high_low_range'] > target_data['high_low_range']).sum() / len(df),
            
            # Volume analysis
            'volume_rank': (df['v'] > target_data['v']).sum() / len(df),
            'volume_volatility': target_data.get('volume_volatility', 0)
        }
        
        return analysis
    
    def generate_test_date_sets(self, high_vol_dates, num_sets=5, dates_per_set=10):
        """
        Generate different test date sets for comprehensive testing
        """
        if high_vol_dates.empty:
            return []
        
        date_sets = []
        
        # Set 1: Top volatility dates
        top_vol_dates = high_vol_dates.head(dates_per_set)
        date_sets.append({
            'name': 'top_volatility',
            'description': f'Top {dates_per_set} highest volatility dates',
            'dates': top_vol_dates.index.tolist(),
            'avg_volatility': top_vol_dates['volatility'].mean(),
            'avg_range': top_vol_dates['high_low_range'].mean()
        })
        
        # Set 2: High range dates
        high_range_dates = high_vol_dates.nlargest(dates_per_set, 'high_low_range')
        date_sets.append({
            'name': 'high_range',
            'description': f'Top {dates_per_set} highest daily range dates',
            'dates': high_range_dates.index.tolist(),
            'avg_volatility': high_range_dates['volatility'].mean(),
            'avg_range': high_range_dates['high_low_range'].mean()
        })
        
        # Set 3: Balanced high volatility and range
        balanced_dates = high_vol_dates.nlargest(dates_per_set, 'volatility_score')
        date_sets.append({
            'name': 'balanced',
            'description': f'Top {dates_per_set} balanced volatility and range dates',
            'dates': balanced_dates.index.tolist(),
            'avg_volatility': balanced_dates['volatility'].mean(),
            'avg_range': balanced_dates['high_low_range'].mean()
        })
        
        # Set 4: High volume volatility dates
        if 'volume_volatility' in high_vol_dates.columns:
            high_vol_vol_dates = high_vol_dates.nlargest(dates_per_set, 'volume_volatility')
            date_sets.append({
                'name': 'high_volume_volatility',
                'description': f'Top {dates_per_set} highest volume volatility dates',
                'dates': high_vol_vol_dates.index.tolist(),
                'avg_volatility': high_vol_vol_dates['volatility'].mean(),
                'avg_range': high_vol_vol_dates['high_low_range'].mean()
            })
        
        # Set 5: Random sample from high volatility dates
        if len(high_vol_dates) >= dates_per_set:
            random_dates = high_vol_dates.sample(n=dates_per_set, random_state=42)
            date_sets.append({
                'name': 'random_sample',
                'description': f'Random sample of {dates_per_set} high volatility dates',
                'dates': random_dates.index.tolist(),
                'avg_volatility': random_dates['volatility'].mean(),
                'avg_range': random_dates['high_low_range'].mean()
            })
        
        return date_sets
    
    def save_volatility_analysis(self, df, high_vol_dates, date_sets, filename=None):
        """
        Save volatility analysis results
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"volatility_analysis_{timestamp}"
        
        # Save full volatility data
        df.to_csv(self.results_dir / f"{filename}_full_data.csv")
        
        # Save high volatility dates
        high_vol_dates.to_csv(self.results_dir / f"{filename}_high_vol_dates.csv")
        
        # Save date sets
        with open(self.results_dir / f"{filename}_date_sets.json", 'w') as f:
            json.dump(date_sets, f, indent=2, default=str)
        
        # Create summary report
        self.create_volatility_summary(df, high_vol_dates, date_sets, filename)
        
        print(f"Volatility analysis saved to: {self.results_dir}")
    
    def create_volatility_summary(self, df, high_vol_dates, date_sets, filename):
        """
        Create a summary report of volatility analysis
        """
        report_path = self.results_dir / f"{filename}_summary.md"
        
        with open(report_path, 'w') as f:
            f.write("# Volatility Analysis Summary\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Overall statistics
            f.write("## Overall Statistics\n\n")
            f.write(f"- Total trading days analyzed: {len(df)}\n")
            f.write(f"- High volatility days identified: {len(high_vol_dates)}\n")
            f.write(f"- Average daily volatility: {df['volatility'].mean():.2%}\n")
            f.write(f"- Average daily range: {df['high_low_range'].mean():.2%}\n")
            f.write(f"- Volatility threshold (80th percentile): {df['volatility'].quantile(0.8):.2%}\n\n")
            
            # Top 10 highest volatility dates
            f.write("## Top 10 Highest Volatility Dates\n\n")
            top_10 = high_vol_dates.head(10)
            for i, (date, row) in enumerate(top_10.iterrows(), 1):
                f.write(f"{i}. **{date.strftime('%Y-%m-%d')}**\n")
                f.write(f"   - Volatility: {row['volatility']:.2%}\n")
                f.write(f"   - Daily Range: {row['high_low_range']:.2%}\n")
                f.write(f"   - Volume: {row['v']:,.0f}\n")
                f.write(f"   - Volatility Score: {row.get('volatility_score', 'N/A'):.2f}\n\n")
            
            # Date sets summary
            f.write("## Test Date Sets\n\n")
            for date_set in date_sets:
                f.write(f"### {date_set['name'].replace('_', ' ').title()}\n")
                f.write(f"{date_set['description']}\n")
                f.write(f"- Average Volatility: {date_set['avg_volatility']:.2%}\n")
                f.write(f"- Average Range: {date_set['avg_range']:.2%}\n")
                f.write(f"- Number of dates: {len(date_set['dates'])}\n\n")
    
    def run_comprehensive_volatility_analysis(self, start_date="2024-01-01", end_date="2024-12-31"):
        """
        Run comprehensive volatility analysis
        """
        print("Starting comprehensive volatility analysis...")
        
        # Calculate daily volatility
        df = self.calculate_daily_volatility("SPY", start_date, end_date)
        
        if df is None:
            print("Failed to fetch volatility data")
            return None
        
        # Identify high volatility dates
        high_vol_dates = self.identify_high_volatility_dates(df)
        
        # Generate test date sets
        date_sets = self.generate_test_date_sets(high_vol_dates)
        
        # Save results
        self.save_volatility_analysis(df, high_vol_dates, date_sets)
        
        print(f"Analysis complete! Found {len(high_vol_dates)} high volatility dates")
        print(f"Generated {len(date_sets)} test date sets")
        
        return {
            'full_data': df,
            'high_vol_dates': high_vol_dates,
            'date_sets': date_sets
        }

def main():
    """Main function to run volatility analysis"""
    print("Volatility-Based Date Selector for ZRCE Strategy")
    print("=" * 60)
    
    # Initialize selector
    selector = VolatilityDateSelector()
    
    # Run comprehensive analysis
    results = selector.run_comprehensive_volatility_analysis()
    
    if results:
        print("\nTop 5 highest volatility dates:")
        top_5 = results['high_vol_dates'].head(5)
        for i, (date, row) in enumerate(top_5.iterrows(), 1):
            print(f"{i}. {date.strftime('%Y-%m-%d')} - Vol: {row['volatility']:.2%}, Range: {row['high_low_range']:.2%}")

if __name__ == "__main__":
    main() 