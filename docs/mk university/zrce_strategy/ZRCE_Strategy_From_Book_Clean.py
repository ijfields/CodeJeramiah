#!/usr/bin/env python3
"""
ZRCE Strategy Based on Maurice Kenny's eBook - CLEAN VERSION (No Emojis)
Implements the exact 5 criteria with proper zone detection and ZRCE sequence
"""

import os
import sys
import pandas as pd
from datetime import datetime, time
from lumibot.strategies import Strategy
from lumibot.entities import Asset

# Add the root directory to the path to import credentials
# Go up 4 levels: zrce_strategy -> mk_university -> strategies -> root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from credentials import IS_BACKTESTING

class ZRCEStrategyFromBookClean(Strategy):
    """
    ZRCE Strategy Based on Maurice Kenny's eBook - CLEAN VERSION
    Implements the exact 5 criteria with proper zone detection and ZRCE sequence
    """
    
    parameters = {
        "symbol": "SPY",
        "zone_buffer": 0.10,  # 10-cent buffer as per eBook
        "position_size": 0.1,
        "trading_hours": {
            "start": time(9, 30),
            "end": time(15, 45)
        },
        "zone_drawing_time": time(10, 30),  # Draw zones after 10:30 AM
        "max_trades_per_day": 1,  # Quality over quantity
        "min_volume_threshold": 1.5  # Volume should be 1.5x average
    }
    
    def initialize(self, parameters=None):
        """Initialize the strategy following eBook principles"""
        super().initialize(parameters)
        
        # Strategy state
        self.daily_zones = {"supply": None, "demand": None}
        self.last_trade_date = None
        self.trades_today = 0
        self.zones_drawn = False
        self.zone_touched_today = False  # NEW: Track if zone was touched
        
        # Mental discipline tracking
        self.mental_state = "clear"
        self.energy_level = "high"
        
        # Performance tracking
        self.zrce_patterns_found = 0
        self.a_plus_setups = 0
        self.b_plus_setups = 0
        self.c_plus_setups = 0
        
        self.log_message(f"ZRCE Strategy from eBook Initialized")
        self.log_message(f"Symbol: {self.parameters['symbol']}")
        self.log_message(f"Zone buffer: ${self.parameters['zone_buffer']:.2f}")
        self.log_message(f"Zone drawing time: {self.parameters['zone_drawing_time']}")
        self.log_message(f"Max trades per day: {self.parameters['max_trades_per_day']}")
    
    def on_trading_iteration(self):
        """Main strategy logic following eBook principles"""
        
        current_time = self.get_datetime()
        
        # Enhanced logging header
        self.log_message(f"\n{'='*60}")
        self.log_message(f"TRADING ITERATION - {current_time}")
        self.log_message(f"{'='*60}")
        
        # Step 1: Mental Discipline Check (Chapter 9)
        if not self.check_mental_discipline():
            self.log_message(f"Mental discipline check failed - skipping trade")
            return
        
        # Step 2: Check trading time
        if not self.is_trading_time():
            self.log_message(f"Not trading time - current: {current_time.time()}")
            return
        
        # Step 3: Reset daily state if new day
        self.reset_daily_state()
        
        # Step 4: Check trade limit (Quality over Quantity)
        if self.trades_today >= self.parameters['max_trades_per_day']:
            self.log_message(f"Daily trade limit reached ({self.trades_today})")
            return
        
        # Step 5: Draw zones after 10:30 AM (Chapter 4)
        if not self.zones_drawn and current_time.time() >= self.parameters['zone_drawing_time']:
            self.log_message(f"Drawing major zones at {current_time.time()}")
            self.draw_major_zones_from_book()
        
        # Step 6: Monitor 5-minute chart for zone touches (NEW!)
        if self.zones_drawn and not self.zone_touched_today:
            self.log_message(f"Monitoring 5-minute chart for zone touches...")
            if self.monitor_5min_for_zone_touch():
                self.log_message(f"Zone touched! Switching to 1-minute ZRCE analysis...")
                self.zone_touched_today = True
        
        # Step 7: Look for ZRCE patterns on 1-minute (only after zone touch)
        if self.zones_drawn and self.zone_touched_today:
            self.log_message(f"Looking for ZRCE patterns on 1-minute chart...")
            self.look_for_zrce_patterns_from_book()
        
    def check_mental_discipline(self):
        """Check mental discipline as per Chapter 9"""
        try:
            # Check if we're in the right mental state
            if self.mental_state != "clear":
                self.log_message(f"Mental state not clear: {self.mental_state}")
                return False
            
            # Check energy level
            if self.energy_level != "high":
                self.log_message(f"Energy level low: {self.energy_level}")
                return False
            
            # Check if we're not in Power Hour (last hour - too volatile)
            current_time = self.get_datetime().time()
            if current_time >= time(14, 45):  # Last hour
                self.log_message(f"Power Hour - too volatile, skipping")
                return False
            
            self.log_message(f"Mental discipline check passed")
            return True
            
        except Exception as e:
            self.log_message(f"Error in mental discipline check: {e}")
            return False
    
    def draw_major_zones_from_book(self):
        """Draw major zones following eBook Chapter 4 principles"""
        try:
            self.log_message(f"Drawing major zones following eBook principles...")
            
            # Get 5-minute data for the first hour (9:30-10:30)
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            
            # Get data from 9:30 to 10:30 AM
            morning_data = self.get_historical_prices(
                spy_asset,
                100,
                "5minute"
            )
            
            # ADD DEBUG LOGGING
            self.log_message(f"Morning data type: {type(morning_data)}")
            self.log_message(f"Morning data length: {len(morning_data) if morning_data else 'None'}")
            
            if morning_data is None or len(morning_data) == 0:
                self.log_message(f"No morning data available")
                return
            
            # FIX: Use the correct way to access Lumibot Bars data
            if hasattr(morning_data, 'df'):
                # It's a Lumibot Bars object, access the DataFrame directly
                self.log_message(f"Accessing Bars.df DataFrame")
                df = morning_data.df
                self.log_message(f"DataFrame shape: {df.shape}")
            else:
                # Fallback for other data types
                self.log_message(f"Data is not a Bars object: {type(morning_data)}")
                df = morning_data
            
            # Filter for first hour data (9:30-10:30 AM) using proper DataFrame methods
            # The index should already be a DatetimeIndex according to the docs
            morning_mask = (df.index.time >= time(9, 30)) & (df.index.time <= time(10, 30))
            first_hour_data = df[morning_mask]
            
            self.log_message(f"First hour data filtered: {len(first_hour_data)} bars")
            
            if len(first_hour_data) == 0:
                self.log_message(f"No first hour data available")
                return
            
            # Find highest and lowest points (Major Zones)
            high_point = first_hour_data['high'].max()
            low_point = first_hour_data['low'].min()
            
            # Apply 10-cent buffer as per eBook
            # MSZ = highest point MINUS 10 cents
            # MDZ = lowest point PLUS 10 cents
            major_supply_zone = high_point - self.parameters['zone_buffer']
            major_demand_zone = low_point + self.parameters['zone_buffer']
            
            self.log_message(f"Price analysis:")
            self.log_message(f"  High point: {high_point:.2f}")
            self.log_message(f"  Low point: {low_point:.2f}")
            self.log_message(f"  Range: {high_point - low_point:.2f}")
            
            # Set major zones
            self.daily_zones["supply"] = {
                "price": major_supply_zone,
                "original_high": high_point,
                "type": "supply"
            }
            
            self.daily_zones["demand"] = {
                "price": major_demand_zone,
                "original_low": low_point,
                "type": "demand"
            }
            
            self.zones_drawn = True
            
            self.log_message(f"Major zones drawn:")
            self.log_message(f"  Supply Zone: {major_supply_zone:.2f} (from {high_point:.2f})")
            self.log_message(f"  Demand Zone: {major_demand_zone:.2f} (from {low_point:.2f})")
            
        except Exception as e:
            self.log_message(f"Error drawing major zones: {e}")
            import traceback
            self.log_message(f"Traceback: {traceback.format_exc()}")
    
    def look_for_zrce_patterns_from_book(self):
        """Look for ZRCE patterns following eBook Chapter 5"""
        try:
            self.log_message(f"Looking for ZRCE patterns following eBook...")
            
            # Get 1-minute data for ZRCE analysis
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            one_min_data = self.get_historical_prices(
                spy_asset,
                200,
                "minute"
            )
            
            if one_min_data is None or len(one_min_data) == 0:
                self.log_message(f"No 1-minute data available")
                return
            
            # FIX: Use the same approach that worked for 5-minute data
            if hasattr(one_min_data, 'df'):
                # It's a Lumibot Bars object, access the DataFrame directly
                self.log_message(f"Accessing Bars.df DataFrame for 1-minute data")
                df = one_min_data.df
                self.log_message(f"1-minute DataFrame shape: {df.shape}")
            else:
                # Fallback for other data types
                self.log_message(f"1-minute data is not a Bars object: {type(one_min_data)}")
                df = one_min_data
            
            self.log_message(f"1-minute data: {len(df)} bars")
            
            # Look for ZRCE patterns in recent candles
            for i in range(len(df) - 4):  # Need 4 candles for ZRCE
                window = df.iloc[i:i+4]
                
                # Check if any candle touches a major zone
                zone_touched = False
                zone_type = None
                
                for j, (timestamp, candle) in enumerate(window.iterrows()):
                    if self.daily_zones["supply"] and candle['high'] >= self.daily_zones["supply"]["price"]:
                        zone_touched = True
                        zone_type = "supply"
                        self.log_message(f"Supply zone touched at candle {i+j}: {candle['high']:.2f} >= {self.daily_zones['supply']['price']:.2f}")
                        break
                    elif self.daily_zones["demand"] and candle['low'] <= self.daily_zones["demand"]["price"]:
                        zone_touched = True
                        zone_type = "demand"
                        self.log_message(f"Demand zone touched at candle {i+j}: {candle['low']:.2f} <= {self.daily_zones['demand']['price']:.2f}")
                        break
                
                if zone_touched:
                    self.log_message(f"Checking ZRCE sequence for {zone_type} zone")
                    
                    # Check ZRCE sequence following eBook exactly
                    if self.check_zrce_sequence_from_book(window, zone_type):
                        self.log_message(f"ZRCE pattern found! Grading setup...")
                        
                        # Grade the setup
                        grade = self.grade_setup_from_book(window)
                        self.log_message(f"Setup grade: {grade}")
                        
                        if grade in ["A+", "B+"]:
                            self.log_message(f"Executing trade for {grade} setup...")
                            self.execute_trade_from_book(window, zone_type)
                        else:
                            self.log_message(f"Skipping {grade} setup - not high enough quality")
            
        except Exception as e:
            self.log_message(f"Error looking for ZRCE patterns: {e}")
            import traceback
            self.log_message(f"Traceback: {traceback.format_exc()}")
    
    def check_zrce_sequence_from_book(self, window, zone_type):
        """Check ZRCE sequence following eBook Chapter 5 exactly"""
        try:
            if len(window) < 4:
                return False
            
            # Get the 4 candles for ZRCE sequence
            zone_candle = window.iloc[0]  # Z - Zone candle
            reversal_candle = window.iloc[1]  # R - Reversal candle
            confirmation_candle = window.iloc[2]  # C - Confirmation candle
            entry_candle = window.iloc[3]  # E - Entry candle
            
            self.log_message(f"Checking ZRCE sequence:")
            self.log_message(f"  Zone candle: O={zone_candle['open']:.2f}, H={zone_candle['high']:.2f}, L={zone_candle['low']:.2f}, C={zone_candle['close']:.2f}")
            self.log_message(f"  Reversal candle: O={reversal_candle['open']:.2f}, H={reversal_candle['high']:.2f}, L={reversal_candle['low']:.2f}, C={reversal_candle['close']:.2f}")
            self.log_message(f"  Confirmation candle: O={confirmation_candle['open']:.2f}, H={confirmation_candle['high']:.2f}, L={confirmation_candle['low']:.2f}, C={confirmation_candle['close']:.2f}")
            self.log_message(f"  Entry candle: O={entry_candle['open']:.2f}, H={entry_candle['high']:.2f}, L={entry_candle['low']:.2f}, C={entry_candle['close']:.2f}")
            
            # Check Zone candle (Z) - should touch the zone
            if zone_type == "supply":
                zone_touched = zone_candle['high'] >= self.daily_zones["supply"]["price"]
            else:
                zone_touched = zone_candle['low'] <= self.daily_zones["demand"]["price"]
            
            if not zone_touched:
                self.log_message(f"Zone candle did not touch {zone_type} zone")
                return False
            
            # Check Reversal candle (R) - should be opposite color of Zone candle
            zone_color = "green" if zone_candle['close'] > zone_candle['open'] else "red"
            reversal_color = "green" if reversal_candle['close'] > reversal_candle['open'] else "red"
            
            if zone_color == reversal_color:
                self.log_message(f"Reversal candle same color as zone candle: {zone_color}")
                return False
            
            # Check Confirmation candle (C) - should be same color as Reversal
            confirmation_color = "green" if confirmation_candle['close'] > confirmation_candle['open'] else "red"
            
            if reversal_color != confirmation_color:
                self.log_message(f"Confirmation candle different color from reversal: {reversal_color} vs {confirmation_color}")
                return False
            
            # Check Entry candle (E) - should be same color as Reversal/Confirmation
            entry_color = "green" if entry_candle['close'] > entry_candle['open'] else "red"
            
            if reversal_color != entry_color:
                self.log_message(f"Entry candle different color from reversal: {reversal_color} vs {entry_color}")
                return False
            
            # Check body sizes (should be substantial)
            zone_body = abs(zone_candle['close'] - zone_candle['open'])
            reversal_body = abs(reversal_candle['close'] - reversal_candle['open'])
            confirmation_body = abs(confirmation_candle['close'] - confirmation_candle['open'])
            entry_body = abs(entry_candle['close'] - entry_candle['open'])
            
            min_body_size = 0.05  # Minimum 5-cent body
            
            if (zone_body < min_body_size or reversal_body < min_body_size or 
                confirmation_body < min_body_size or entry_body < min_body_size):
                self.log_message(f"One or more candles have small bodies")
                return False
            
            # Check volume confirmation
            if not self.check_volume_confirmation(window):
                self.log_message(f"Volume confirmation failed")
                return False
            
            self.log_message(f"ZRCE sequence confirmed!")
            return True
            
        except Exception as e:
            self.log_message(f"Error checking ZRCE sequence: {e}")
            return False
    
    def check_volume_confirmation(self, window):
        """Check volume confirmation as per eBook"""
        try:
            # Calculate average volume
            avg_volume = window['volume'].mean()
            
            # Check if recent candles have above-average volume
            recent_volume = window.iloc[-2:]['volume'].mean()  # Last 2 candles
            
            volume_ratio = recent_volume / avg_volume
            
            self.log_message(f"Volume ratio: {volume_ratio:.2f}")
            
            return volume_ratio >= self.parameters['min_volume_threshold']
            
        except Exception as e:
            self.log_message(f"Error checking volume: {e}")
            return False
    
    def grade_setup_from_book(self, data):
        """Grade setup following eBook 5 criteria"""
        try:
            score = 0
            total_criteria = 5
            
            # Criterion 1: Major Zone (already confirmed)
            score += 1
            self.log_message(f"Criterion 1 (Major Zone): PASS")
            
            # Criterion 2: ZRCE Candles (already confirmed)
            score += 1
            self.log_message(f"Criterion 2 (ZRCE Candles): PASS")
            
            # Criterion 3: Sideways Trend
            if self.check_sideways_trend_from_book(data):
                score += 1
                self.log_message(f"Criterion 3 (Sideways Trend): PASS")
            else:
                self.log_message(f"Criterion 3 (Sideways Trend): FAIL")
            
            # Criterion 4: Small RC Candles
            if self.check_small_rc_candles_from_book(data):
                score += 1
                self.log_message(f"Criterion 4 (Small RC Candles): PASS")
            else:
                self.log_message(f"Criterion 4 (Small RC Candles): FAIL")
            
            # Criterion 5: Clear Same Day TP Exit
            if self.check_same_day_tp_from_book(data):
                score += 1
                self.log_message(f"Criterion 5 (Same Day TP): PASS")
            else:
                self.log_message(f"Criterion 5 (Same Day TP): FAIL")
            
            # Calculate grade
            percentage = (score / total_criteria) * 100
            
            if percentage >= 90:
                grade = "A+"
                self.a_plus_setups += 1
            elif percentage >= 80:
                grade = "B+"
                self.b_plus_setups += 1
            elif percentage >= 70:
                grade = "C+"
                self.c_plus_setups += 1
            else:
                grade = "D"
            
            self.log_message(f"Setup grade: {grade} ({score}/{total_criteria} = {percentage:.0f}%)")
            return grade
            
        except Exception as e:
            self.log_message(f"Error grading setup: {e}")
            return "F"
    
    def check_sideways_trend_from_book(self, data):
        """Check for sideways trend as per eBook"""
        try:
            # Calculate price range over last 20 minutes
            price_range = data['high'].max() - data['low'].min()
            avg_price = data['close'].mean()
            
            # Trend is sideways if range is less than 0.5% of average price
            sideways_threshold = avg_price * 0.005
            
            is_sideways = price_range <= sideways_threshold
            
            self.log_message(f"Sideways trend check: range={price_range:.2f}, threshold={sideways_threshold:.2f}, sideways={is_sideways}")
            
            return is_sideways
            
        except Exception as e:
            self.log_message(f"Error checking sideways trend: {e}")
            return False
    
    def check_small_rc_candles_from_book(self, data):
        """Check for small RC candles as per eBook"""
        try:
            # Check if Reversal and Confirmation candles are relatively small
            reversal_candle = data.iloc[1]
            confirmation_candle = data.iloc[2]
            
            reversal_body = abs(reversal_candle['close'] - reversal_candle['open'])
            confirmation_body = abs(confirmation_candle['close'] - confirmation_candle['open'])
            
            # Small if body is less than 0.10
            small_threshold = 0.10
            
            reversal_small = reversal_body <= small_threshold
            confirmation_small = confirmation_body <= small_threshold
            
            self.log_message(f"RC candles check: R={reversal_body:.2f}, C={confirmation_body:.2f}, small={reversal_small and confirmation_small}")
            
            return reversal_small and confirmation_small
            
        except Exception as e:
            self.log_message(f"Error checking RC candles: {e}")
            return False
    
    def check_same_day_tp_from_book(self, data):
        """Check for clear same-day TP exit as per eBook"""
        try:
            # For now, assume we can always find a same-day TP
            # This would need more sophisticated analysis in practice
            return True
            
        except Exception as e:
            self.log_message(f"Error checking same-day TP: {e}")
            return False
    
    def execute_trade_from_book(self, window, zone_type):
        """Execute trade following eBook principles"""
        try:
            entry_price = window.iloc[-1]['close']  # Entry at close of Entry candle
            
            self.log_message(f"Executing {zone_type} trade at {entry_price:.2f}")
            
            if zone_type == "supply":
                self.execute_put_trade_from_book(entry_price)
            else:
                self.execute_call_trade_from_book(entry_price)
                
        except Exception as e:
            self.log_message(f"Error executing trade: {e}")
    
    def execute_put_trade_from_book(self, price):
        """Execute put trade following eBook"""
        try:
            # Calculate position size
            cash = self.get_cash()
            position_value = cash * self.parameters['position_size']
            shares = int(position_value / price)
            
            if shares > 0:
                # Execute short position (put equivalent)
                self.sell(
                    Asset(symbol=self.parameters['symbol'], asset_type="stock"),
                    shares,
                    price=price
                )
                
                self.trades_today += 1
                self.zrce_patterns_found += 1
                
                self.log_message(f"PUT trade executed: {shares} shares at {price:.2f}")
            else:
                self.log_message(f"Insufficient cash for PUT trade")
                
        except Exception as e:
            self.log_message(f"Error executing PUT trade: {e}")
    
    def execute_call_trade_from_book(self, price):
        """Execute call trade following eBook"""
        try:
            # Calculate position size
            cash = self.get_cash()
            position_value = cash * self.parameters['position_size']
            shares = int(position_value / price)
            
            if shares > 0:
                # Execute long position (call equivalent)
                self.buy(
                    Asset(symbol=self.parameters['symbol'], asset_type="stock"),
                    shares,
                    price=price
                )
                
                self.trades_today += 1
                self.zrce_patterns_found += 1
                
                self.log_message(f"CALL trade executed: {shares} shares at {price:.2f}")
            else:
                self.log_message(f"Insufficient cash for CALL trade")
                
        except Exception as e:
            self.log_message(f"Error executing CALL trade: {e}")
    
    def is_trading_time(self):
        """Check if it's trading time"""
        current_time = self.get_datetime().time()
        return (self.parameters['trading_hours']['start'] <= current_time <= 
                self.parameters['trading_hours']['end'])
    
    def reset_daily_state(self):
        """Reset daily state variables"""
        current_date = self.get_datetime().date()
        
        if self.last_trade_date != current_date:
            self.last_trade_date = current_date
            self.trades_today = 0
            self.daily_zones = {"supply": None, "demand": None}
            self.zones_drawn = False
            self.zone_touched_today = False  # NEW: Reset zone touch flag
            self.log_message(f"Daily state reset for {current_date}")
    
    def before_market_opens(self):
        """Called before market opens"""
        self.log_message("Market opening - preparing for ZRCE strategy from eBook")
    
    def after_market_closes(self):
        """Called after market closes"""
        self.log_message(f"Market closed - Summary:")
        self.log_message(f"  ZRCE patterns found: {self.zrce_patterns_found}")
        self.log_message(f"  A+ setups: {self.a_plus_setups}")
        self.log_message(f"  B+ setups: {self.b_plus_setups}")
        self.log_message(f"  C+ setups: {self.c_plus_setups}")
        self.log_message(f"  Trades today: {self.trades_today}")

    def monitor_5min_for_zone_touch(self):
        """Monitor 5-minute chart for zone touches as per manual process"""
        try:
            # Get recent 5-minute data
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            five_min_data = self.get_historical_prices(
                spy_asset,
                20,  # Last 20 bars (100 minutes)
                "5minute"
            )
            
            if five_min_data is None or len(five_min_data) == 0:
                return False
            
            # FIX: Use the correct way to access Lumibot Bars data
            if hasattr(five_min_data, 'df'):
                # It's a Lumibot Bars object, access the DataFrame directly
                df = five_min_data.df
            else:
                # Fallback for other data types
                df = five_min_data
            
            # Check the most recent candle for zone touches
            latest_candle = df.iloc[-1]
            
            # Check supply zone touch
            if self.daily_zones["supply"] and latest_candle['high'] >= self.daily_zones["supply"]["price"]:
                self.log_message(f"5-min Supply zone touched: {latest_candle['high']:.2f} >= {self.daily_zones['supply']['price']:.2f}")
                return True
            
            # Check demand zone touch
            if self.daily_zones["demand"] and latest_candle['low'] <= self.daily_zones["demand"]["price"]:
                self.log_message(f"5-min Demand zone touched: {latest_candle['low']:.2f} <= {self.daily_zones['demand']['price']:.2f}")
                return True
            
            return False
            
        except Exception as e:
            self.log_message(f"Error monitoring 5-min chart: {e}")
            return False


if __name__ == "__main__":
    if not IS_BACKTESTING:
        ####
        # Run the strategy live
        ####
        from lumibot.traders import Trader
        trader = Trader()
        
        from lumibot.brokers import Tradier
        from credentials import TRADIER_CONFIG
        
        broker = Tradier(
            TRADIER_CONFIG["ACCESS_TOKEN"],
            TRADIER_CONFIG["ACCOUNT_ID"],
            paper=True
        )
        
        strategy = ZRCEStrategyFromBookClean()
        trader.add_strategy(strategy)
        trader.run_all() 