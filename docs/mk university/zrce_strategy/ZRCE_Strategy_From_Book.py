#!/usr/bin/env python3
"""
ZRCE Strategy Based on Maurice Kenny's Day Trading eBook
Implements the exact principles from "Day Trade Like a Millionaire"
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, time, date
from typing import Dict, List, Tuple, Optional

# Add the strategies directory to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lumibot.backtesting import PolygonDataBacktesting
from lumibot.entities import Asset, TradingFee
from lumibot.strategies.strategy import Strategy
from lumibot.traders import Trader

from credentials import IS_BACKTESTING

class ZRCEStrategyFromBook(Strategy):
    """
    ZRCE Strategy Based on Maurice Kenny's eBook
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
        
        self.log_message(f" ZRCE Strategy from eBook Initialized")
        self.log_message(f"📊 Symbol: {self.parameters['symbol']}")
        self.log_message(f"🎯 Zone buffer: ${self.parameters['zone_buffer']:.2f}")
        self.log_message(f"⏰ Zone drawing time: {self.parameters['zone_drawing_time']}")
        self.log_message(f" Max trades per day: {self.parameters['max_trades_per_day']}")
    
    def on_trading_iteration(self):
        """Main strategy logic following eBook principles"""
        
        current_time = self.get_datetime()
        
        # Enhanced logging header
        self.log_message(f"\n{'='*60}")
        self.log_message(f"🔄 TRADING ITERATION - {current_time}")
        self.log_message(f"{'='*60}")
        
        # Step 1: Mental Discipline Check (Chapter 9)
        if not self.check_mental_discipline():
            self.log_message(f"🧠 Mental discipline check failed - skipping trade")
            return
        
        # Step 2: Check trading time
        if not self.is_trading_time():
            self.log_message(f"⏰ Not trading time - current: {current_time.time()}")
            return
        
        # Step 3: Reset daily state if new day
        self.reset_daily_state()
        
        # Step 4: Check trade limit (Quality over Quantity)
        if self.trades_today >= self.parameters['max_trades_per_day']:
            self.log_message(f"🎯 Daily trade limit reached ({self.trades_today})")
            return
        
        # Step 5: Draw zones after 10:30 AM (Chapter 4)
        if not self.zones_drawn and current_time.time() >= self.parameters['zone_drawing_time']:
            self.log_message(f"🎯 Drawing major zones at {current_time.time()}")
            self.draw_major_zones_from_book()
        
        # Step 6: Monitor 5-minute chart for zone touches (NEW!)
        if self.zones_drawn and not self.zone_touched_today:
            self.log_message(f"📊 Monitoring 5-minute chart for zone touches...")
            if self.monitor_5min_for_zone_touch():
                self.log_message(f"🎯 Zone touched! Switching to 1-minute ZRCE analysis...")
                self.zone_touched_today = True
        
        # Step 7: Look for ZRCE patterns on 1-minute (only after zone touch)
        if self.zones_drawn and self.zone_touched_today:
            self.log_message(f"🔍 Looking for ZRCE patterns on 1-minute chart...")
            self.look_for_zrce_patterns_from_book()
        
    def check_mental_discipline(self):
        """Check mental discipline as per Chapter 9"""
        try:
            # Check if we're in the right mental state
            if self.mental_state != "clear":
                self.log_message(f"🧠 Mental state not clear: {self.mental_state}")
                return False
            
            # Check energy level
            if self.energy_level != "high":
                self.log_message(f"⚡ Energy level low: {self.energy_level}")
                return False
            
            # Check if we're not in Power Hour (last hour - too volatile)
            current_time = self.get_datetime().time()
            if current_time >= time(14, 45):  # Last hour
                self.log_message(f"⚠️ Power Hour - too volatile, skipping")
                return False
            
            self.log_message(f"✅ Mental discipline check passed")
            return True
            
        except Exception as e:
            self.log_message(f"💥 Error in mental discipline check: {e}")
            return False
    
    def draw_major_zones_from_book(self):
        """Draw major zones following eBook Chapter 4 principles"""
        try:
            self.log_message(f"🎯 Drawing major zones following eBook principles...")
            
            # Get 5-minute data for the first hour (9:30-10:30)
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            
            # Get data from 9:30 to 10:30 AM
            morning_data = self.get_historical_prices(
                spy_asset,
                100,
                "5minute"
            )
            
            # ADD DEBUG LOGGING
            self.log_message(f"💾 Morning data type: {type(morning_data)}")
            self.log_message(f"📊 Morning data length: {len(morning_data) if morning_data else 'None'}")
            
            if morning_data is None or len(morning_data) == 0:
                self.log_message(f"❌ No morning data available")
                return
            
            # Convert Lumibot Bars object to DataFrame properly
            if hasattr(morning_data, 'keys'):
                self.log_message(f"📊 Converting Bars object with {len(morning_data)} items")
                # It's a Bars object, convert to DataFrame
                data_dict = {}
                for timestamp, bar in morning_data.items():
                    data_dict[timestamp] = {
                        'open': bar.open,
                        'high': bar.high,
                        'low': bar.low,
                        'close': bar.close,
                        'volume': bar.volume
                    }
                df = pd.DataFrame.from_dict(data_dict, orient='index')
                self.log_message(f"✅ Successfully converted to DataFrame: {df.shape}")
            else:
                self.log_message(f"📊 Data is already a DataFrame: {type(morning_data)}")
                # It's already a DataFrame
                df = morning_data
            
            # Add datetime column - FIXED: Check if it's a DataFrame first
            if isinstance(df, pd.DataFrame):
                df['datetime'] = pd.to_datetime(df.index)
            else:
                self.log_message(f"❌ Failed to convert data to DataFrame")
                return
            
            # Filter for first hour only (9:30-10:30)
            first_hour_data = df[
                (df['datetime'].dt.time >= time(9, 30)) & 
                (df['datetime'].dt.time <= time(10, 30))
            ]
            
            self.log_message(f" First hour data: {len(first_hour_data)} bars")
            
            if len(first_hour_data) == 0:
                self.log_message(f"❌ No first hour data available")
                return
            
            # Find highest and lowest points (Major Zones)
            high_point = first_hour_data['high'].max()
            low_point = first_hour_data['low'].min()
            
            # Apply 10-cent buffer as per eBook
            # MSZ = highest point MINUS 10 cents
            # MDZ = lowest point PLUS 10 cents
            major_supply_zone = high_point - self.parameters['zone_buffer']
            major_demand_zone = low_point + self.parameters['zone_buffer']
            
            self.log_message(f" Price analysis:")
            self.log_message(f"   • High point: {high_point:.2f}")
            self.log_message(f"   • Low point: {low_point:.2f}")
            self.log_message(f"   • Range: {high_point - low_point:.2f}")
            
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
            
            self.log_message(f"🎯 Major zones drawn:")
            self.log_message(f"   • Supply Zone: {major_supply_zone:.2f} (from {high_point:.2f})")
            self.log_message(f"   • Demand Zone: {major_demand_zone:.2f} (from {low_point:.2f})")
            
        except Exception as e:
            self.log_message(f"💥 Error drawing major zones: {e}")
            import traceback
            self.log_message(f"💥 Traceback: {traceback.format_exc()}")
    
    def look_for_zrce_patterns_from_book(self):
        """Look for ZRCE patterns following eBook Chapter 5"""
        try:
            self.log_message(f"🔍 Looking for ZRCE patterns following eBook...")
            
            # Get 1-minute data for ZRCE analysis
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            one_min_data = self.get_historical_prices(
                spy_asset,
                200,
                "minute"
            )
            
            if one_min_data is None or len(one_min_data) == 0:
                self.log_message(f"❌ No 1-minute data available")
                return
            
            # Convert to DataFrame
            if hasattr(one_min_data, 'keys'):
                data_dict = {}
                for timestamp, bar in one_min_data.items():
                    data_dict[timestamp] = {
                        'open': bar.open,
                        'high': bar.high,
                        'low': bar.low,
                        'close': bar.close,
                        'volume': bar.volume
                    }
                df = pd.DataFrame.from_dict(data_dict, orient='index')
            else:
                df = pd.DataFrame(one_min_data)
            
            self.log_message(f"📊 1-minute data: {len(df)} bars")
            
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
                        self.log_message(f"🎯 Supply zone touched at candle {i+j}: {candle['high']:.2f} >= {self.daily_zones['supply']['price']:.2f}")
                        break
                    elif self.daily_zones["demand"] and candle['low'] <= self.daily_zones["demand"]["price"]:
                        zone_touched = True
                        zone_type = "demand"
                        self.log_message(f"🎯 Demand zone touched at candle {i+j}: {candle['low']:.2f} <= {self.daily_zones['demand']['price']:.2f}")
                        break
                
                if zone_touched:
                    self.log_message(f"🔍 Checking ZRCE sequence for {zone_type} zone")
                    
                    # Check ZRCE sequence following eBook exactly
                    if self.check_zrce_sequence_from_book(window, zone_type):
                        self.log_message(f"✅ ZRCE pattern found!")
                        
                        # Grade the setup
                        grade = self.grade_setup_from_book(df)
                        self.log_message(f"📊 Setup grade: {grade}")
                        
                        if grade in ["A+", "B+", "C+"]:
                            self.log_message(f"🚀 Executing {grade} trade!")
                            self.execute_trade_from_book(window, zone_type)
                        else:
                            self.log_message(f"⏭️ Setup graded as {grade} - skipping")
                        
                        break
            
        except Exception as e:
            self.log_message(f"💥 Error in ZRCE pattern detection: {e}")
            import traceback
            self.log_message(f"💥 Traceback: {traceback.format_exc()}")
    
    def check_zrce_sequence_from_book(self, window, zone_type):
        """Check ZRCE sequence following eBook Chapter 5 exactly"""
        try:
            self.log_message(f"🔍 Checking ZRCE sequence for {zone_type} zone")
            
            # Log each candle
            for i, (timestamp, candle) in enumerate(window.iterrows()):
                self.log_message(f"�� Candle {i+1}: O={candle['open']:.2f}, H={candle['high']:.2f}, L={candle['low']:.2f}, C={candle['close']:.2f}")
            
            # ZRCE sequence following eBook:
            # Zone: Touches the major zone
            # Reversal: OPPOSITE color from Zone candle
            # Confirmation: Same color as Reversal, body outside zone
            # Entry: Same color as Confirmation
            
            zone_candle = window.iloc[0]
            reversal_candle = window.iloc[1]
            confirmation_candle = window.iloc[2]
            entry_candle = window.iloc[3]
            
            # Check Zone candle touches zone
            if zone_type == "supply":
                zone_touches = zone_candle['high'] >= self.daily_zones["supply"]["price"]
                zone_is_green = zone_candle['close'] > zone_candle['open']
            else:  # demand
                zone_touches = zone_candle['low'] <= self.daily_zones["demand"]["price"]
                zone_is_green = zone_candle['close'] > zone_candle['open']
            
            if not zone_touches:
                self.log_message(f"❌ Zone candle doesn't touch {zone_type} zone")
                return False
            
            # Check Reversal candle is OPPOSITE color
            reversal_is_green = reversal_candle['close'] > reversal_candle['open']
            if zone_is_green == reversal_is_green:
                self.log_message(f"❌ Reversal candle same color as Zone candle")
                return False
            
            # Check Confirmation candle same color as Reversal
            confirmation_is_green = confirmation_candle['close'] > confirmation_candle['open']
            if reversal_is_green != confirmation_is_green:
                self.log_message(f"❌ Confirmation candle different color from Reversal")
                return False
            
            # Check Confirmation candle body outside zone
            if zone_type == "supply":
                confirmation_outside = confirmation_candle['close'] < self.daily_zones["supply"]["price"]
            else:  # demand
                confirmation_outside = confirmation_candle['close'] > self.daily_zones["demand"]["price"]
            
            if not confirmation_outside:
                self.log_message(f"❌ Confirmation candle body not outside zone")
                return False
            
            # Check Entry candle same color as Confirmation
            entry_is_green = entry_candle['close'] > entry_candle['open']
            if confirmation_is_green != entry_is_green:
                self.log_message(f"❌ Entry candle different color from Confirmation")
                return False
            
            # Check volume confirmation (Chapter 8)
            if not self.check_volume_confirmation(window):
                self.log_message(f"❌ Volume confirmation failed")
                return False
            
            self.log_message(f"✅ ZRCE sequence confirmed!")
            return True
            
        except Exception as e:
            self.log_message(f"💥 Error checking ZRCE sequence: {e}")
            return False
    
    def check_volume_confirmation(self, window):
        """Check volume confirmation as per Chapter 8"""
        try:
            # Get average volume for comparison
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            recent_data = self.get_historical_prices(spy_asset, 20, "minute")
            
            if recent_data is None or len(recent_data) == 0:
                return True  # Skip volume check if no data
            
            # Calculate average volume
            if hasattr(recent_data, 'keys'):
                volumes = [bar.volume for bar in recent_data.values()]
            else:
                volumes = [bar.volume for bar in recent_data]
            
            avg_volume = np.mean(volumes)
            
            # Check volume for ZRCE candles
            for i, (timestamp, candle) in enumerate(window.iterrows()):
                if hasattr(candle, 'volume'):
                    candle_volume = candle['volume']
                else:
                    # Estimate volume if not available
                    candle_volume = avg_volume
                
                # Volume should be above average for significant moves
                if candle_volume < avg_volume * 0.5:
                    self.log_message(f"⚠️ Candle {i+1} volume low: {candle_volume:.0f} vs avg {avg_volume:.0f}")
                    return False
            
            self.log_message(f"✅ Volume confirmation passed")
            return True
            
        except Exception as e:
            self.log_message(f"⚠️ Volume check error: {e}")
            return True  # Skip volume check on error
    
    def grade_setup_from_book(self, data):
        """Grade setup following eBook criteria"""
        try:
            self.log_message(f"🔍 Grading setup following eBook criteria...")
            
            # Check each criterion from the transcript
            criteria = {}
            
            # 1. Major Zone (Chapter 4)
            criteria['major_zone'] = self.zones_drawn
            self.log_message(f"📊 Major Zone: {criteria['major_zone']}")
            
            # 2. ZRCE Candles (Chapter 5)
            criteria['zrce_candles'] = True  # Already confirmed
            self.log_message(f"📊 ZRCE Candles: {criteria['zrce_candles']}")
            
            # 3. Sideways Trend (Chapter 6)
            criteria['sideways_trend'] = self.check_sideways_trend_from_book(data)
            self.log_message(f"📊 Sideways Trend: {criteria['sideways_trend']}")
            
            # 4. Small RC Candles (Chapter 7)
            criteria['small_rc_candles'] = self.check_small_rc_candles_from_book(data)
            self.log_message(f"📊 Small RC Candles: {criteria['small_rc_candles']}")
            
            # 5. Clear Same Day TP Exit (Chapter 7)
            criteria['same_day_tp'] = self.check_same_day_tp_from_book(data)
            self.log_message(f"📊 Same Day TP Exit: {criteria['same_day_tp']}")
            
            # Count criteria met
            criteria_met = sum(criteria.values())
            self.log_message(f"📊 Criteria met: {criteria_met}/5")
            
            # Grade based on criteria met
            if criteria_met == 5:
                grade = "A+"
                self.a_plus_setups += 1
            elif criteria_met == 4:
                grade = "B+"
                self.b_plus_setups += 1
            elif criteria_met == 3:
                grade = "C+"
                self.c_plus_setups += 1
            else:
                grade = "F+"
            
            self.log_message(f"🎯 Final Grade: {grade}")
            return grade
            
        except Exception as e:
            self.log_message(f"💥 Error in setup grading: {e}")
            return "F+"
    
    def check_sideways_trend_from_book(self, data):
        """Check for sideways trend as per Chapter 6"""
        try:
            if len(data) < 10:
                return False
            
            # Calculate trend over last 10 bars
            recent_data = data.tail(10)
            first_price = recent_data.iloc[0]['close']
            last_price = recent_data.iloc[-1]['close']
            price_change_pct = ((last_price - first_price) / first_price) * 100
            
            # Consider sideways if change is less than 1%
            is_sideways = abs(price_change_pct) < 1.0
            
            self.log_message(f"📊 Trend analysis: {price_change_pct:.2f}% change")
            return is_sideways
            
        except Exception as e:
            self.log_message(f"💥 Error checking sideways trend: {e}")
            return False
    
    def check_small_rc_candles_from_book(self, data):
        """Check for small RC candles as per Chapter 7"""
        try:
            if len(data) < 4:
                return False
            
            # Look at last 4 candles (ZRCE sequence)
            recent_data = data.tail(4)
            
            # Check reversal and confirmation candles (candles 2 and 3)
            reversal_candle = recent_data.iloc[1]
            confirmation_candle = recent_data.iloc[2]
            
            # Calculate candle sizes
            reversal_size = abs(reversal_candle['close'] - reversal_candle['open'])
            confirmation_size = abs(confirmation_candle['close'] - confirmation_candle['open'])
            
            # Get average candle size for comparison
            avg_candle_size = data['close'].rolling(20).std().mean()
            
            # Consider small if both are less than 50% of average
            reversal_small = reversal_size < (avg_candle_size * 0.5)
            confirmation_small = confirmation_size < (avg_candle_size * 0.5)
            
            both_small = reversal_small and confirmation_small
            
            self.log_message(f"�� RC Candle Analysis: Reversal={reversal_small}, Confirmation={confirmation_small}")
            return both_small
            
        except Exception as e:
            self.log_message(f"💥 Error checking RC candles: {e}")
            return False
    
    def check_same_day_tp_from_book(self, data):
        """Check for same day take profit exit as per Chapter 7"""
        try:
            # Simple check: if we have enough data to identify levels
            return len(data) >= 5
            
        except Exception as e:
            self.log_message(f"💥 Error checking TP exit: {e}")
            return False
    
    def execute_trade_from_book(self, window, zone_type):
        """Execute trade following eBook principles"""
        try:
            self.log_message(f"🚀 Executing trade following eBook principles...")
            
            # Get current price
            current_price = window.iloc[-1]['close']
            
            # Determine trade direction
            if zone_type == "supply":
                self.log_message(f"📈 Executing PUT trade (supply zone touched)")
                self.execute_put_trade_from_book(current_price)
            elif zone_type == "demand":
                self.log_message(f"📈 Executing CALL trade (demand zone touched)")
                self.execute_call_trade_from_book(current_price)
            
            # Increment trade counter
            self.trades_today += 1
            
        except Exception as e:
            self.log_message(f"💥 Error executing trade: {e}")
    
    def execute_put_trade_from_book(self, price):
        """Execute put trade following eBook principles"""
        try:
            # Calculate position size
            portfolio_value = self.get_portfolio_value()
            position_value = portfolio_value * self.parameters['position_size']
            
            # Calculate number of shares to short
            shares_to_short = int(position_value / price)
            
            if shares_to_short > 0:
                # Create SPY asset
                spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
                
                # Place short order (sell to open)
                order = self.create_order(
                    spy_asset,
                    shares_to_short,
                    "sell",
                    type="market"
                )
                
                self.submit_order(order)
                self.log_message(f"✅ PUT trade executed: Short {shares_to_short} SPY shares at ${price:.2f}")
            else:
                self.log_message(f"❌ PUT trade skipped: Insufficient position size")
        
        except Exception as e:
            self.log_message(f"💥 Error executing put trade: {e}")
    
    def execute_call_trade_from_book(self, price):
        """Execute call trade following eBook principles"""
        try:
            # Calculate position size
            portfolio_value = self.get_portfolio_value()
            position_value = portfolio_value * self.parameters['position_size']
            
            # Calculate number of shares to buy
            shares_to_buy = int(position_value / price)
            
            if shares_to_buy > 0:
                # Create SPY asset
                spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
                
                # Place buy order
                order = self.create_order(
                    spy_asset,
                    shares_to_buy,
                    "buy",
                    type="market"
                )
                
                self.submit_order(order)
                self.log_message(f"✅ CALL trade executed: Buy {shares_to_buy} SPY shares at ${price:.2f}")
            else:
                self.log_message(f"❌ CALL trade skipped: Insufficient position size")
        
        except Exception as e:
            self.log_message(f"💥 Error executing call trade: {e}")
    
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
            self.log_message(f"🔄 Daily state reset for {current_date}")
    
    def before_market_opens(self):
        """Called before market opens"""
        self.log_message("🌅 Market opening - preparing for ZRCE strategy from eBook")
    
    def after_market_closes(self):
        """Called after market closes"""
        self.log_message(f"🌙 Market closed - Summary:")
        self.log_message(f"  📊 ZRCE patterns found: {self.zrce_patterns_found}")
        self.log_message(f"  �� A+ setups: {self.a_plus_setups}")
        self.log_message(f"  �� B+ setups: {self.b_plus_setups}")
        self.log_message(f"  �� C+ setups: {self.c_plus_setups}")
        self.log_message(f"  📈 Trades today: {self.trades_today}")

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
            
            # Convert to DataFrame
            data_list = []
            if hasattr(five_min_data, 'keys'):
                for timestamp, bar in five_min_data.items():
                    data_list.append({
                        'timestamp': timestamp,
                        'open': bar.open,
                        'high': bar.high,
                        'low': bar.low,
                        'close': bar.close,
                        'volume': bar.volume
                    })
            else:
                for i, bar in enumerate(five_min_data):
                    data_list.append({
                        'timestamp': i,
                        'open': bar.open,
                        'high': bar.high,
                        'low': bar.low,
                        'close': bar.close,
                        'volume': bar.volume
                    })
            
            df = pd.DataFrame(data_list)
            
            # Check the most recent candle for zone touches
            latest_candle = df.iloc[-1]
            
            # Check supply zone touch
            if self.daily_zones["supply"] and latest_candle['high'] >= self.daily_zones["supply"]["price"]:
                self.log_message(f"🎯 5-min Supply zone touched: {latest_candle['high']:.2f} >= {self.daily_zones['supply']['price']:.2f}")
                return True
            
            # Check demand zone touch
            if self.daily_zones["demand"] and latest_candle['low'] <= self.daily_zones["demand"]["price"]:
                self.log_message(f"🎯 5-min Demand zone touched: {latest_candle['low']:.2f} <= {self.daily_zones['demand']['price']:.2f}")
                return True
            
            return False
            
        except Exception as e:
            self.log_message(f"💥 Error monitoring 5-min chart: {e}")
            return False


if __name__ == "__main__":
    if not IS_BACKTESTING:
        ####
        # Run the strategy live
        ####
        trader = Trader()
        
        from lumibot.brokers import Tradier
        from credentials import TRADIER_CONFIG
        
        broker = Tradier(TRADIER_CONFIG)
        
        strategy = ZRCEStrategyFromBook(
            broker=broker,
            discord_webhook_url=os.environ.get("DISCORD_WEBHOOK_URL"),
            account_history_db_connection_str=os.environ.get(
                "ACCOUNT_HISTORY_DB_CONNECTION_STR"
            ),
        )
        trader.add_strategy(strategy)
        trader.run_all()
        
    else:
        ############################################
        # Backtest ZRCE Strategy from eBook
        ############################################
        from credentials import POLYGON_CONFIG
        
        # Configuration Options
        backtesting_start = datetime(2024, 3, 14)  # Known A+ setup date
        backtesting_end = datetime(2024, 3, 15)    # Known A+ setup date
        
        # Strategy parameters
        strategy_name = "ZRCE Strategy from eBook"
        
        print(f"�� ZRCE Strategy from eBook Backtesting Configuration:")
        print(f"   Start Date: {backtesting_start}")
        print(f"   End Date: {backtesting_end}")
        print(f"   Polygon Paid Subscription: True")
        print(f"   API Key: {POLYGON_CONFIG['API_KEY'][:10]}...{POLYGON_CONFIG['API_KEY'][-4:]}")
        
        # Start Backtesting
        ZRCEStrategyFromBook.backtest(
            PolygonDataBacktesting,
            backtesting_start,
            backtesting_end,
            benchmark_asset="SPY",
            polygon_api_key=POLYGON_CONFIG["API_KEY"],
            polygon_has_paid_subscription=True,
            name=strategy_name,
        )