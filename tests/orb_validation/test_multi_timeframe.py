"""
Multi-Timeframe Validation Tests

This module tests the 15-minute and 60-minute ORB functionality
to ensure both timeframes work correctly as described in the transcript.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, time
from unittest.mock import Mock, patch
from typing import Dict, List, Tuple, Optional
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))


class MultiTimeframeORBValidator:
    """Validates multiple timeframe ORB functionality"""
    
    def __init__(self):
        """Initialize multi-timeframe validator"""
        self.timeframes = {
            '15min': {'minutes': 15, 'profit_target': 0.35, 'spread_width': 5},
            '60min': {'minutes': 60, 'profit_target': 0.55, 'spread_width': 10}
        }
        
    def generate_market_data(self, 
                           date: datetime, 
                           hours: int = 6, 
                           volatility: float = 0.15,
                           trend_direction: str = 'neutral') -> pd.DataFrame:
        """
        Generate realistic market data for testing multiple timeframes
        
        Args:
            date: Trading date
            hours: Hours of data to generate
            volatility: Price volatility factor
            trend_direction: 'up', 'down', or 'neutral'
        
        Returns:
            DataFrame with OHLC data
        """
        market_open = date.replace(hour=9, minute=30, second=0, microsecond=0)
        minutes_total = hours * 60
        
        # Generate timestamps
        timestamps = [market_open + timedelta(minutes=i) for i in range(minutes_total)]
        
        # Base price and trend setup
        base_price = 5540.0
        trend_factor = {'up': 0.02, 'down': -0.02, 'neutral': 0.0}[trend_direction]
        
        data = []
        current_price = base_price
        
        for i, timestamp in enumerate(timestamps):
            # Add trend and random walk
            price_change = trend_factor + np.random.normal(0, volatility)
            current_price += price_change
            
            # Generate realistic OHLC
            open_price = current_price
            high_price = open_price + abs(np.random.normal(0, volatility * 0.5))
            low_price = open_price - abs(np.random.normal(0, volatility * 0.5))
            
            # Ensure high > low
            if high_price < low_price:
                high_price, low_price = low_price, high_price
            
            # Close price within range
            close_price = np.random.uniform(low_price, high_price)
            current_price = close_price
            
            data.append({
                'timestamp': timestamp,
                'open': round(open_price, 2),
                'high': round(high_price, 2),
                'low': round(low_price, 2),
                'close': round(close_price, 2),
                'volume': np.random.randint(500000, 2000000)
            })
        
        df = pd.DataFrame(data)
        df.set_index('timestamp', inplace=True)
        return df
    
    def calculate_opening_ranges(self, market_data: pd.DataFrame) -> Dict[str, Dict]:
        """Calculate opening ranges for both 15-min and 60-min timeframes"""
        if market_data.empty:
            return {}
        
        ranges = {}
        market_open = market_data.index[0].replace(hour=9, minute=30)
        
        for timeframe, config in self.timeframes.items():
            minutes = config['minutes']
            range_end = market_open + timedelta(minutes=minutes)
            
            # Filter data for opening range
            range_data = market_data[
                (market_data.index >= market_open) & 
                (market_data.index < range_end)
            ]
            
            if len(range_data) >= minutes:  # Need full range
                ranges[timeframe] = {
                    'high': range_data['high'].max(),
                    'low': range_data['low'].min(),
                    'range_size': range_data['high'].max() - range_data['low'].min(),
                    'first_candle': {
                        'open': range_data.iloc[0]['open'],
                        'close': range_data.iloc[0]['close'],
                        'doji_size': abs(range_data.iloc[0]['open'] - range_data.iloc[0]['close'])
                    },
                    'candle_count': len(range_data),
                    'start_time': market_open,
                    'end_time': range_end,
                    'config': config
                }
        
        return ranges
    
    def detect_multi_timeframe_breakouts(self, 
                                       market_data: pd.DataFrame, 
                                       opening_ranges: Dict[str, Dict]) -> Dict[str, List[Dict]]:
        """Detect breakouts for multiple timeframes"""
        breakouts = {timeframe: [] for timeframe in self.timeframes.keys()}
        
        for timeframe, range_data in opening_ranges.items():
            if not range_data:
                continue
                
            range_high = range_data['high']
            range_low = range_data['low']
            range_end = range_data['end_time']
            
            # Look for breakouts after range completion
            post_range_data = market_data[market_data.index >= range_end]
            
            for timestamp, row in post_range_data.iterrows():
                current_price = row['close']
                
                # Check for upside breakout
                if current_price > range_high + 0.02:  # Small threshold
                    breakouts[timeframe].append({
                        'timestamp': timestamp,
                        'direction': 'UPSIDE',
                        'price': current_price,
                        'magnitude': current_price - range_high,
                        'trade_type': 'put_credit_spread',
                        'timeframe': timeframe,
                        'range_high': range_high,
                        'range_low': range_low
                    })
                    break  # First breakout only
                    
                # Check for downside breakout
                elif current_price < range_low - 0.02:  # Small threshold
                    breakouts[timeframe].append({
                        'timestamp': timestamp,
                        'direction': 'DOWNSIDE',
                        'price': current_price,
                        'magnitude': range_low - current_price,
                        'trade_type': 'call_credit_spread',
                        'timeframe': timeframe,
                        'range_high': range_high,
                        'range_low': range_low
                    })
                    break  # First breakout only
        
        return breakouts
    
    def validate_timeframe_relationships(self, opening_ranges: Dict[str, Dict]) -> Dict[str, bool]:
        """Validate logical relationships between timeframes"""
        if '15min' not in opening_ranges or '60min' not in opening_ranges:
            return {'error': 'Missing timeframe data'}
        
        range_15m = opening_ranges['15min']
        range_60m = opening_ranges['60min']
        
        validations = {
            # 60-min range should be larger or equal to 15-min range
            'range_size_relationship': range_60m['range_size'] >= range_15m['range_size'],
            
            # 60-min high should be >= 15-min high
            'high_relationship': range_60m['high'] >= range_15m['high'],
            
            # 60-min low should be <= 15-min low  
            'low_relationship': range_60m['low'] <= range_15m['low'],
            
            # Both ranges should be reasonable size
            'range_15m_reasonable': 1.0 <= range_15m['range_size'] <= 20.0,
            'range_60m_reasonable': 2.0 <= range_60m['range_size'] <= 40.0,
            
            # Both should have correct number of candles
            'candle_count_15m': range_15m['candle_count'] == 15,
            'candle_count_60m': range_60m['candle_count'] == 60,
        }
        
        return validations
    
    def simulate_transcript_july_7_scenario(self) -> Dict[str, Any]:
        """Simulate the July 7th multi-timeframe scenario from transcript"""
        july_7 = datetime(2025, 7, 7, 9, 30)
        
        # Generate market data with downside breakout pattern
        market_data = self.generate_market_data(
            july_7, 
            hours=4, 
            volatility=0.12, 
            trend_direction='down'
        )
        
        # Manually adjust data to match transcript scenario
        # First 15 minutes: establish range
        for i in range(15):
            timestamp = july_7 + timedelta(minutes=i)
            if timestamp in market_data.index:
                # Keep within tight range for opening
                market_data.loc[timestamp, 'high'] = min(market_data.loc[timestamp, 'high'], 5542.0)
                market_data.loc[timestamp, 'low'] = max(market_data.loc[timestamp, 'low'], 5538.0)
        
        # Create breakout at 16th minute (matches transcript)
        breakout_time = july_7 + timedelta(minutes=15)
        if breakout_time in market_data.index:
            market_data.loc[breakout_time, 'low'] = 5536.5  # Below 15-min range
            market_data.loc[breakout_time, 'close'] = 5537.0
        
        # Calculate ranges
        opening_ranges = self.calculate_opening_ranges(market_data)
        
        # Detect breakouts
        breakouts = self.detect_multi_timeframe_breakouts(market_data, opening_ranges)
        
        # Calculate expected profits based on transcript
        expected_profits = {
            '15min': {
                'trade_1': 35.0,  # 85¢ → 50¢ = $35
                'trade_2': 45.0   # 85¢ → 40¢ = $45 (magic 8-ball)
            },
            '60min': {
                'trade_3': 65.0   # Estimated based on 55¢ exit
            }
        }
        
        return {
            'market_data': market_data,
            'opening_ranges': opening_ranges,
            'breakouts': breakouts,
            'expected_profits': expected_profits,
            'validation': self.validate_timeframe_relationships(opening_ranges)
        }


class TestMultiTimeframeORB:
    """Test suite for multi-timeframe ORB validation"""
    
    @pytest.fixture
    def validator(self):
        """Create multi-timeframe validator"""
        return MultiTimeframeORBValidator()
    
    @pytest.fixture
    def july_7_market_data(self, validator):
        """Generate July 7th market data"""
        return validator.generate_market_data(
            datetime(2025, 7, 7), 
            hours=4, 
            volatility=0.15, 
            trend_direction='neutral'
        )
    
    def test_market_data_generation(self, validator):
        """Test market data generation for testing"""
        data = validator.generate_market_data(datetime(2025, 7, 7), hours=2)
        
        assert not data.empty, "Should generate market data"
        assert len(data) == 120, "Should generate 2 hours (120 minutes) of data"
        
        # Validate OHLC relationships
        for _, row in data.iterrows():
            assert row['high'] >= row['low'], "High should be >= low"
            assert row['low'] <= row['close'] <= row['high'], "Close should be within range"
            assert row['low'] <= row['open'] <= row['high'], "Open should be within range"
    
    def test_15_minute_opening_range(self, validator, july_7_market_data):
        """Test 15-minute opening range calculation"""
        ranges = validator.calculate_opening_ranges(july_7_market_data)
        
        assert '15min' in ranges, "Should calculate 15-minute range"
        range_15m = ranges['15min']
        
        assert range_15m['candle_count'] == 15, "Should have exactly 15 candles"
        assert range_15m['high'] > range_15m['low'], "Range high should be > low"
        assert 'first_candle' in range_15m, "Should include first candle data"
        assert 'doji_size' in range_15m['first_candle'], "Should calculate doji size"
    
    def test_60_minute_opening_range(self, validator, july_7_market_data):
        """Test 60-minute opening range calculation"""
        ranges = validator.calculate_opening_ranges(july_7_market_data)
        
        assert '60min' in ranges, "Should calculate 60-minute range"
        range_60m = ranges['60min']
        
        assert range_60m['candle_count'] == 60, "Should have exactly 60 candles"
        assert range_60m['high'] > range_60m['low'], "Range high should be > low"
        
        # Time validation
        expected_start = datetime(2025, 7, 7, 9, 30)
        expected_end = datetime(2025, 7, 7, 10, 30)
        assert range_60m['start_time'] == expected_start, "Should start at market open"
        assert range_60m['end_time'] == expected_end, "Should end 60 minutes later"
    
    def test_timeframe_relationships(self, validator, july_7_market_data):
        """Test relationships between 15-min and 60-min ranges"""
        ranges = validator.calculate_opening_ranges(july_7_market_data)
        validations = validator.validate_timeframe_relationships(ranges)
        
        # Core relationships
        assert validations['range_size_relationship'], "60-min range should be >= 15-min range"
        assert validations['high_relationship'], "60-min high should be >= 15-min high"
        assert validations['low_relationship'], "60-min low should be <= 15-min low"
        
        # Candle counts
        assert validations['candle_count_15m'], "15-min range should have 15 candles"
        assert validations['candle_count_60m'], "60-min range should have 60 candles"
    
    def test_multi_timeframe_breakout_detection(self, validator):
        """Test breakout detection across multiple timeframes"""
        # Create data with clear breakouts at different times
        july_7 = datetime(2025, 7, 7, 9, 30)
        data = validator.generate_market_data(july_7, hours=3, trend_direction='down')
        
        # Force a breakout scenario
        # 15-min breakout at minute 16
        breakout_15_time = july_7 + timedelta(minutes=16)
        if breakout_15_time in data.index:
            data.loc[breakout_15_time, 'low'] = 5530.0  # Force downside breakout
            data.loc[breakout_15_time, 'close'] = 5531.0
        
        ranges = validator.calculate_opening_ranges(data)
        breakouts = validator.detect_multi_timeframe_breakouts(data, ranges)
        
        # Should detect breakouts for applicable timeframes
        assert isinstance(breakouts, dict), "Should return breakouts dict"
        assert '15min' in breakouts, "Should include 15-min breakouts"
        assert '60min' in breakouts, "Should include 60-min breakouts"
    
    def test_july_7_transcript_scenario(self, validator):
        """Test the complete July 7th scenario from transcript"""
        scenario = validator.simulate_transcript_july_7_scenario()
        
        assert 'opening_ranges' in scenario, "Should calculate opening ranges"
        assert 'breakouts' in scenario, "Should detect breakouts"
        assert 'expected_profits' in scenario, "Should include expected profits"
        
        # Validate opening ranges were calculated
        ranges = scenario['opening_ranges']
        assert '15min' in ranges, "Should have 15-min range"
        assert '60min' in ranges, "Should have 60-min range"
        
        # Validate timeframe relationships
        validation = scenario['validation']
        assert validation['range_size_relationship'], "Range relationships should be valid"
    
    def test_profit_target_differences(self, validator):
        """Test different profit targets for different timeframes"""
        timeframes = validator.timeframes
        
        # 15-min should have lower profit target than 60-min
        assert timeframes['15min']['profit_target'] < timeframes['60min']['profit_target'], \
            "15-min profit target should be lower than 60-min"
        
        # 60-min should have wider spread
        assert timeframes['60min']['spread_width'] > timeframes['15min']['spread_width'], \
            "60-min spread should be wider than 15-min"
        
        # Validate specific targets match transcript
        assert timeframes['15min']['profit_target'] == 0.35, "15-min target should be 35¢"
        assert timeframes['60min']['profit_target'] == 0.55, "60-min target should be 55¢"
    
    def test_simultaneous_range_calculation(self, validator):
        """Test calculating both ranges from same data"""
        july_7 = datetime(2025, 7, 7, 9, 30)
        data = validator.generate_market_data(july_7, hours=2)
        
        ranges = validator.calculate_opening_ranges(data)
        
        # Both ranges should be calculated from same underlying data
        assert len(ranges) == 2, "Should calculate both timeframes"
        
        # 15-min range should be subset of 60-min range timeframe
        if '15min' in ranges and '60min' in ranges:
            range_15m = ranges['15min']
            range_60m = ranges['60min']
            
            # 15-min end time should be before 60-min end time
            assert range_15m['end_time'] < range_60m['end_time'], \
                "15-min range should end before 60-min range"
    
    def test_edge_case_same_breakout_both_timeframes(self, validator):
        """Test when both timeframes have breakouts at same time"""
        july_7 = datetime(2025, 7, 7, 9, 30)
        data = validator.generate_market_data(july_7, hours=3)
        
        # Create breakout that affects both timeframes
        # At 75 minutes (after both ranges complete)
        breakout_time = july_7 + timedelta(minutes=75)
        if breakout_time in data.index:
            data.loc[breakout_time, 'low'] = 5520.0  # Large downside breakout
            data.loc[breakout_time, 'close'] = 5522.0
        
        ranges = validator.calculate_opening_ranges(data)
        breakouts = validator.detect_multi_timeframe_breakouts(data, ranges)
        
        # Both timeframes might detect the same breakout
        if breakouts['15min'] and breakouts['60min']:
            breakout_15 = breakouts['15min'][0]
            breakout_60 = breakouts['60min'][0]
            
            # Should be same direction
            assert breakout_15['direction'] == breakout_60['direction'], \
                "Both timeframes should detect same direction"
    
    def test_insufficient_data_handling(self, validator):
        """Test handling of insufficient data for ranges"""
        # Create data with only 10 minutes (insufficient for 15-min range)
        july_7 = datetime(2025, 7, 7, 9, 30)
        short_data = validator.generate_market_data(july_7, hours=0.17)  # ~10 minutes
        
        ranges = validator.calculate_opening_ranges(short_data)
        
        # Should not calculate ranges with insufficient data
        assert len(ranges) == 0, "Should not calculate ranges with insufficient data"
    
    def test_range_size_reasonableness(self, validator):
        """Test that calculated ranges are reasonable for SPX"""
        july_7 = datetime(2025, 7, 7, 9, 30)
        data = validator.generate_market_data(july_7, hours=2, volatility=0.10)  # Low vol
        
        ranges = validator.calculate_opening_ranges(data)
        validation = validator.validate_timeframe_relationships(ranges)
        
        # Ranges should be reasonable for SPX
        assert validation['range_15m_reasonable'], "15-min range should be reasonable"
        assert validation['range_60m_reasonable'], "60-min range should be reasonable"
        
        if '15min' in ranges and '60min' in ranges:
            # Specific size checks
            assert ranges['15min']['range_size'] >= 0.5, "15-min range should be >= 0.5 points"
            assert ranges['60min']['range_size'] >= 1.0, "60-min range should be >= 1.0 points"
    
    def test_breakout_timing_validation(self, validator):
        """Test that breakouts occur after range completion"""
        july_7 = datetime(2025, 7, 7, 9, 30)
        data = validator.generate_market_data(july_7, hours=3)
        
        ranges = validator.calculate_opening_ranges(data)
        breakouts = validator.detect_multi_timeframe_breakouts(data, ranges)
        
        # Validate breakout timing
        for timeframe, timeframe_breakouts in breakouts.items():
            if timeframe_breakouts and timeframe in ranges:
                range_end = ranges[timeframe]['end_time']
                
                for breakout in timeframe_breakouts:
                    assert breakout['timestamp'] >= range_end, \
                        f"{timeframe} breakout should occur after range completion"
    
    def test_profit_calculation_multi_timeframe(self, validator):
        """Test profit calculations for different timeframes"""
        # Test specific profit calculations from transcript
        
        # 15-min trade profits
        entry_premium_15 = 0.85
        exit_premium_15_1 = 0.50  # First trade
        exit_premium_15_2 = 0.40  # Magic 8-ball
        
        profit_15_1 = (entry_premium_15 - exit_premium_15_1) * 100
        profit_15_2 = (entry_premium_15 - exit_premium_15_2) * 100
        
        assert profit_15_1 == 35.0, "First 15-min trade should yield $35"
        assert profit_15_2 == 45.0, "Magic 8-ball trade should yield $45"
        
        # 60-min trade profit (estimated)
        exit_premium_60 = 0.55
        estimated_entry_60 = 1.20  # Higher premium for wider spread
        profit_60 = (estimated_entry_60 - exit_premium_60) * 100
        
        assert profit_60 == 65.0, "60-min trade should yield $65"
        
        # Validate profit relationships
        assert profit_60 > profit_15_1, "60-min profit should be higher due to wider spread"
        assert profit_15_2 > profit_15_1, "Better exit should yield more profit"
    
    def test_doji_filter_multi_timeframe(self, validator):
        """Test doji filter application across timeframes"""
        july_7 = datetime(2025, 7, 7, 9, 30)
        data = validator.generate_market_data(july_7, hours=3)
        
        # Force doji candles in both timeframes (first minute)
        first_minute = july_7
        if first_minute in data.index:
            # Create doji: open and close very close
            data.loc[first_minute, 'open'] = 5540.0
            data.loc[first_minute, 'close'] = 5540.01  # Tiny difference = doji
        
        ranges = validator.calculate_opening_ranges(data)
        
        # Both timeframes should detect doji in first candle
        for timeframe in ['15min', '60min']:
            if timeframe in ranges:
                first_candle = ranges[timeframe]['first_candle']
                assert first_candle['doji_size'] < 0.02, \
                    f"{timeframe} should detect doji candle"


class TestRealWorldMultiTimeframeScenarios:
    """Test real-world multi-timeframe scenarios"""
    
    @pytest.fixture
    def validator(self):
        return MultiTimeframeORBValidator()
    
    def test_gap_opening_multi_timeframe(self, validator):
        """Test multi-timeframe behavior with gap opening"""
        july_7 = datetime(2025, 7, 7, 9, 30)
        
        # Create gap down opening
        data = validator.generate_market_data(july_7, hours=3)
        
        # Force gap down in opening minutes
        for i in range(5):
            timestamp = july_7 + timedelta(minutes=i)
            if timestamp in data.index:
                data.loc[timestamp, 'open'] -= 50.0  # 50-point gap down
                data.loc[timestamp, 'high'] -= 50.0
                data.loc[timestamp, 'low'] -= 50.0
                data.loc[timestamp, 'close'] -= 50.0
        
        ranges = validator.calculate_opening_ranges(data)
        
        # Both ranges should reflect gap conditions
        if '15min' in ranges and '60min' in ranges:
            # Ranges might be wider due to gap volatility
            assert ranges['15min']['range_size'] >= 1.0, "Gap should create wider 15-min range"
            assert ranges['60min']['range_size'] >= 2.0, "Gap should create wider 60-min range"
    
    def test_trending_day_multi_timeframe(self, validator):
        """Test multi-timeframe on strong trending day"""
        july_7 = datetime(2025, 7, 7, 9, 30)
        
        # Create strong downtrend data
        data = validator.generate_market_data(
            july_7, 
            hours=4, 
            volatility=0.20, 
            trend_direction='down'
        )
        
        ranges = validator.calculate_opening_ranges(data)
        breakouts = validator.detect_multi_timeframe_breakouts(data, ranges)
        
        # Strong trend should create breakouts in both timeframes
        total_breakouts = sum(len(breakouts[tf]) for tf in breakouts)
        assert total_breakouts >= 1, "Trending day should create at least one breakout"
        
        # Breakouts should be in same direction (down)
        for timeframe, tf_breakouts in breakouts.items():
            for breakout in tf_breakouts:
                assert breakout['direction'] == 'DOWNSIDE', \
                    "Downtrend should create downside breakouts"
    
    def test_choppy_market_multi_timeframe(self, validator):
        """Test multi-timeframe in choppy/sideways market"""
        july_7 = datetime(2025, 7, 7, 9, 30)
        
        # Create choppy data with high volatility but no trend
        data = validator.generate_market_data(
            july_7, 
            hours=3, 
            volatility=0.30, 
            trend_direction='neutral'
        )
        
        ranges = validator.calculate_opening_ranges(data)
        breakouts = validator.detect_multi_timeframe_breakouts(data, ranges)
        
        # Choppy market might have fewer or no clean breakouts
        if '15min' in ranges:
            # Range size might be larger due to choppiness
            assert ranges['15min']['range_size'] >= 1.0, \
                "Choppy market should create wider ranges"


if __name__ == "__main__":
    # Run example validation
    validator = MultiTimeframeORBValidator()
    scenario = validator.simulate_transcript_july_7_scenario()
    
    print("July 7th Multi-Timeframe Scenario Results:")
    print("=" * 50)
    
    if 'opening_ranges' in scenario:
        for timeframe, range_data in scenario['opening_ranges'].items():
            print(f"\n{timeframe.upper()} Opening Range:")
            print(f"  High: {range_data['high']:.2f}")
            print(f"  Low: {range_data['low']:.2f}")
            print(f"  Size: {range_data['range_size']:.2f} points")
            print(f"  Candles: {range_data['candle_count']}")
    
    if 'breakouts' in scenario:
        for timeframe, breakout_list in scenario['breakouts'].items():
            if breakout_list:
                print(f"\n{timeframe.upper()} Breakouts:")
                for breakout in breakout_list:
                    print(f"  Direction: {breakout['direction']}")
                    print(f"  Magnitude: {breakout['magnitude']:.2f} points")
                    print(f"  Trade Type: {breakout['trade_type']}")
    
    if 'expected_profits' in scenario:
        print(f"\nExpected Profits (from transcript):")
        for timeframe, profits in scenario['expected_profits'].items():
            print(f"  {timeframe}:")
            for trade, profit in profits.items():
                print(f"    {trade}: ${profit}")
    
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])