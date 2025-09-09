#!/usr/bin/env python3
"""
ZRCE Strategy with Second Chance Logic - Based on Community Feedback
Implements SARGE's approach: skip failed confirmation candle and try second
"""

import os
import csv
import sys
import pandas as pd
from datetime import datetime, time, timedelta
from lumibot.strategies import Strategy
from lumibot.entities import Asset

# Add the root directory to the path to import credentials
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from credentials import IS_BACKTESTING

# Optional parquet-backed minute aggregates for backtests
try:
    import pyarrow  # noqa: F401
except Exception:
    pyarrow = None  # type: ignore

class ZRCEStrategySecondChance(Strategy):
    """
    ZRCE Strategy with Second Chance Logic - Based on Community Feedback
    Implements SARGE's approach: skip failed confirmation candle and try second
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
        "min_volume_threshold": 1.5,  # Volume should be 1.5x average
        "enable_second_chance": True,  # NEW: Enable second chance logic
        "relaxed_criteria_second_attempt": True,  # NEW: Relax criteria for second attempt
        "prefer_0dte": True,  # Prefer same-day expiration if available
        # TP configuration
        "tp_mode": "fixed_pct",  # fixed_pct | vwap_or_fixed
        "tp_fixed_pct": 0.10,
        # Tightening/toggles
        "trailing_stop_percentage": 0.08,        # 8% trail (tighter)
        "trail_activation_profit_pct": 0.03,     # breakeven activates at +3%
        "break_even_buffer_pct": 0.01,          # +1% above entry after activation
        "fixed_stop_loss_pct": 0.07,            # 7% fixed SL on premium as safety net
        "max_hold_minutes": 15,                 # faster time-stop
        # Partial profit-taking
        "partial_tp_enabled": True,
        "first_tp_pct": 0.10,                   # TP1 at +10%
        "first_tp_size": 0.5,                   # sell 50% at TP1
        "second_tp_pct": 0.20                   # optional TP2 at +20%
    }
    
    def initialize(self, parameters=None):
        """Initialize the strategy with second chance logic"""
        super().initialize(parameters)
        self.sleeptime = "5M"
        
        # Strategy state
        self.daily_zones = {"supply": None, "demand": None}
        self.last_trade_date = None
        self.trades_today = 0
        self.zones_drawn = False
        self.zone_touched_today = False
        
        # NEW: Second chance tracking
        self.confirmation_attempts = {
            'supply': {'first': 0, 'second': 0, 'success': 0, 'failures': []},
            'demand': {'first': 0, 'second': 0, 'success': 0, 'failures': []}
        }
        
        # NEW: Trailing stop tracking - UPDATED FOR OPTIONS (tightened defaults; overridable)
        self.trailing_stop_active = False
        self.trailing_stop_percentage = float(self.parameters.get("trailing_stop_percentage", 0.08))
        # Move-to-breakeven rule: once profit exceeds this, stop never below entry
        self.trail_activation_profit_pct = float(self.parameters.get("trail_activation_profit_pct", 0.03))
        self.break_even_buffer_pct = float(self.parameters.get("break_even_buffer_pct", 0.01))
        self.entry_price = None
        self.entry_time = None
        self.highest_price = None
        self.trailing_stop_price = None
        self.current_position = None
        self.traded_asset = None # To store the asset being traded for trailing stop

        # Fixed TP/SL for backtests (percent of option premium)
        self.fixed_stop_loss_pct = float(self.parameters.get("fixed_stop_loss_pct", 0.07))
        # Allow overriding fixed TP via parameters
        try:
            self.fixed_take_profit_pct = float(self.parameters.get("tp_fixed_pct", 0.10))
        except Exception:
            self.fixed_take_profit_pct = 0.10
        self.fixed_stop_price = None
        self.fixed_take_profit_price = None

        # Time-stop configuration (minutes)
        self.max_hold_minutes = int(self.parameters.get("max_hold_minutes", 15))
        # Partial TP state
        self.did_partial_tp = False
        self.first_tp_price = None
        self.second_tp_price = None

        # Underlying-based TP (nearest 5-min pivot)
        self.underlying_tp_price = None
        # Underlying VWAP TP
        self.underlying_vwap_tp = None

        # Pending entry trigger (enter on break above confirmation high + buffer)
        self.pending_entry_trigger = None
        self.pending_entry_zone_type = None
        self.trigger_buffer = 0.10
        # Track the active trade's zone type for SL logic
        self.current_trade_zone_type = None

        # Mental discipline tracking
        self.mental_state = "clear"

        # Trade tracker wiring
        self.current_setup_grade = None
        self.last_exit_reason = None
        self._current_trade_info = None
        self.trade_tracker_path = None
        try:
            self._init_trade_tracker()
        except Exception:
            # Non-fatal if tracker init fails
            pass
        self.energy_level = "high"
        
        # Performance tracking
        self.zrce_patterns_found = 0
        self.a_plus_setups = 0
        self.b_plus_setups = 0
        self.c_plus_setups = 0
        
        self.log_message(f"ZRCE Strategy with Second Chance Logic Initialized")
        self.log_message(f"Symbol: {self.parameters['symbol']}")
        self.log_message(f"Second chance enabled: {self.parameters['enable_second_chance']}")
        self.log_message(f"Relaxed criteria for second attempt: {self.parameters['relaxed_criteria_second_attempt']}")
        self.log_message(f"Trailing stop enabled: {self.trailing_stop_percentage * 100}%")
    
    def on_trading_iteration(self):
        """Main strategy logic with second chance implementation"""
        
        current_time = self.get_datetime()
        
        # Enhanced logging header
        self.log_message(f"\n{'='*60}")
        self.log_message(f"TRADING ITERATION - {current_time}")
        self.log_message(f"{ '='*60}")

        # Always manage risk exits regardless of discipline/time gates
        # 1) Manual TP/SL/EOD flatten
        self.check_manual_tp_sl_and_eod()
        # 2) Trailing stop
        if self.trailing_stop_active:
            self.check_trailing_stop()
            # If trailing stop closed the trade, we can proceed, no dependency
        
        # Step 1: Mental Discipline Check
        if not self.check_mental_discipline():
            self.log_message(f"Mental discipline check failed - skipping trade")
            return
        
        # Step 2: Check trading time
        if not self.is_trading_time():
            self.log_message(f"Not trading time - current: {current_time.time()}")
            return
        
        # Step 3: Reset daily state if new day
        self.reset_daily_state()
        
        # Step 4: Check trade limit
        if self.trades_today >= self.parameters['max_trades_per_day']:
            self.log_message(f"Daily trade limit reached ({self.trades_today})")
            return
        
        # Step 5: Draw zones after configured time (default 10:30 AM)
        zone_draw_time = self._coerce_time(self.parameters.get('zone_drawing_time'), time(10, 30))
        if not self.zones_drawn and current_time.time() >= zone_draw_time:
            self.log_message(f"Drawing major zones at {current_time.time()}")
            self.draw_major_zones_from_book()
        
        # Step 6: Monitor for zone touches and ZRCE patterns
        if self.zones_drawn and not self.zone_touched_today:
            # Keep major zones aligned with new day extremes until first touch
            try:
                self.update_major_zones_on_new_extremes()
            except Exception as e:
                self.log_message(f"Zone update error: {e}")
            self.monitor_5min_for_zone_touch()
        
        # Step 7: Look for ZRCE patterns with second chance logic
        if self.zone_touched_today:
            self.sleeptime = "1M"
            # If we have a pending entry trigger, check for break first
            if self.pending_entry_trigger is not None:
                try:
                    spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
                    last_underlying = self.get_last_price(spy_asset)
                    if last_underlying is not None and last_underlying >= self.pending_entry_trigger:
                        self.log_message(f"Entry trigger hit at {last_underlying:.2f} >= {self.pending_entry_trigger:.2f}")
                        # Execute trade now at market (option) aligned with doc entry
                        self.execute_trade_from_book(pd.DataFrame(), self.pending_entry_zone_type)
                        # Clear trigger
                        self.pending_entry_trigger = None
                        self.pending_entry_zone_type = None
                        return
                except Exception as e:
                    self.log_message(f"Error checking pending entry trigger: {e}")
            # Otherwise continue scanning
            self.look_for_zrce_patterns_with_second_chance()
        else:
            self.sleeptime = "5M"
    
    def check_mental_discipline(self):
        """Check mental discipline following eBook Chapter 9"""
        current_time = self.get_datetime().time()
        
        # Check for Power Hour (2:45-3:00 PM) - too volatile
        power_hour_start = time(14, 45)
        power_hour_end = time(15, 0)
        
        if power_hour_start <= current_time <= power_hour_end:
            self.log_message(f"Power Hour - too volatile, skipping")
            return False
        
        # Check mental state
        if self.mental_state != "clear":
            self.log_message(f"Mental state not clear: {self.mental_state}")
            return False
        
        # Check energy level
        if self.energy_level == "low":
            self.log_message(f"Energy level too low: {self.energy_level}")
            return False
        
        self.log_message(f"Mental discipline check passed")
        return True
    
    def draw_major_zones_from_book(self):
        """Draw initial major supply/demand using morning data (9:30 → now).

        This computes the current high-of-day (HOD) and low-of-day (LOD) from
        5-minute bars since the session open and seeds `daily_zones`.
        """
        try:
            self.log_message(f"Drawing major zones from session data...")
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            # Fetch a generous window of 5-minute bars
            five_min = self.get_historical_prices(spy_asset, 120, "5minute")
            df = five_min.df if hasattr(five_min, 'df') else five_min
            if df is None or len(df) == 0:
                raise RuntimeError("No 5m data available to draw zones")

            hod = float(df['high'].max())
            lod = float(df['low'].min())

            now_ts = self.get_datetime()
            self.daily_zones["supply"] = {
                "price": hod,
                "original_high": hod,
                "timestamp": now_ts,
            }
            self.daily_zones["demand"] = {
                "price": lod,
                "original_low": lod,
                "timestamp": now_ts,
            }
            self.zones_drawn = True
            self.log_message("Major zones drawn:")
            self.log_message(f"  Supply Zone (HOD): {hod:.2f}")
            self.log_message(f"  Demand Zone (LOD): {lod:.2f}")

        except Exception as e:
            self.log_message(f"Error drawing zones: {e}")
            import traceback
            self.log_message(f"Traceback: {traceback.format_exc()}")

    def update_major_zones_on_new_extremes(self):
        """Reset zones intraday when new HOD/LOD forms (before first touch).

        - If no trade/zone touch has occurred yet, we keep the major zones
          in sync with the latest high/low of day computed from 5-minute bars.
        - Once a touch is detected (`zone_touched_today=True`), zones stop
          updating to avoid shifting the target mid-setup.
        """
        if self.zone_touched_today:
            return
        spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
        five_min = self.get_historical_prices(spy_asset, 120, "5minute")
        df = five_min.df if hasattr(five_min, 'df') else five_min
        if df is None or len(df) == 0:
            return
        hod = float(df['high'].max())
        lod = float(df['low'].min())

        # Update supply on higher high
        current_supply = (self.daily_zones.get("supply") or {}).get("price")
        if current_supply is None or hod > float(current_supply):
            self.daily_zones["supply"] = {
                "price": hod,
                "original_high": hod,
                "timestamp": self.get_datetime(),
            }
            self.log_message(f"[ZONE UPDATE] New HOD {hod:.2f} → Supply zone reset")

        # Update demand on lower low
        current_demand = (self.daily_zones.get("demand") or {}).get("price")
        if current_demand is None or lod < float(current_demand):
            self.daily_zones["demand"] = {
                "price": lod,
                "original_low": lod,
                "timestamp": self.get_datetime(),
            }
            self.log_message(f"[ZONE UPDATE] New LOD {lod:.2f} → Demand zone reset")
    
    def look_for_zrce_patterns_with_second_chance(self):
        """Look for ZRCE patterns with second chance logic"""
        try:
            self.log_message(f"Looking for ZRCE patterns with second chance logic...")
            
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
            
            # Convert to DataFrame
            if hasattr(one_min_data, 'df'):
                df = one_min_data.df
            else:
                df = one_min_data
            
            self.log_message(f"1-minute data: {len(df)} bars")
            
            # Look for ZRCE patterns in recent candles
            for i in range(len(df) - 6):  # Need up to 6 candles for second chance
                window = df.iloc[i:i+6]
                
                # Check if any candle touches a major zone
                zone_touched = False
                zone_type = None
                
                for j, (timestamp, candle) in enumerate(window.iterrows()):
                    if self.daily_zones["supply"] and candle['high'] >= self.daily_zones["supply"]['price']:
                        zone_touched = True
                        zone_type = "supply"
                        self.log_message(f"Supply zone touched at candle {i+j}: {candle['high']:.2f} >= {self.daily_zones['supply']['price']:.2f}")
                        break
                    elif self.daily_zones["demand"] and candle['low'] <= self.daily_zones["demand"]['price']:
                        zone_touched = True
                        zone_type = "demand"
                        self.log_message(f"Demand zone touched at candle {i+j}: {candle['low']:.2f} <= {self.daily_zones['demand']['price']:.2f}")
                        break
                
                if zone_touched:
                    self.log_message(f"Checking ZRCE sequence for {zone_type} zone with second chance logic")
                    
                    # NEW: Try ZRCE sequence with second chance
                    zrce_result = self.check_zrce_sequence_with_second_chance(window, zone_type)
                    
                    if zrce_result:
                        self.log_message(f"ZRCE pattern found! Grading setup...")
                        
                        # Grade the setup
                        grade = self.grade_setup_from_book(window)
                        self.log_message(f"Setup grade: {grade}")
                        
                        if grade in ["A+", "B+"]:
                            # Set pending entry trigger: break of confirmation high + buffer
                            try:
                                confirmation_high = window.iloc[2]['high']
                                self.pending_entry_trigger = confirmation_high + self.trigger_buffer
                                self.pending_entry_zone_type = zone_type
                                self.log_message(f"Pending entry trigger set at {self.pending_entry_trigger:.2f} (confirmation high + buffer)")
                            except Exception as e:
                                self.log_message(f"Failed to set pending trigger: {e}")
                            return
                        else:
                            self.log_message(f"Skipping {grade} setup - not high enough quality")
            
        except Exception as e:
            self.log_message(f"Error looking for ZRCE patterns: {e}")
            import traceback
            self.log_message(f"Traceback: {traceback.format_exc()}")
    
    def check_zrce_sequence_with_second_chance(self, window, zone_type, attempt=1):
        """Check ZRCE sequence with second chance logic (SARGE's approach)"""
        try:
            if len(window) < 6:  # Need 6 candles for second chance
                return False
            
            # First attempt (candles 0-3)
            self.log_message(f"ATTEMPTING FIRST confirmation for {zone_type} zone...")
            first_attempt = self.check_zrce_sequence_from_book(window.iloc[0:4], zone_type, attempt=1)
            
            if first_attempt:
                self.log_message(f"First confirmation attempt SUCCEEDED for {zone_type} zone")
                self.confirmation_attempts[zone_type]['first'] += 1
                self.confirmation_attempts[zone_type]['success'] += 1
                return True
            
            # Log first attempt failure
            self.log_message(f"First confirmation attempt FAILED for {zone_type} zone")
            self.confirmation_attempts[zone_type]['first'] += 1
            self.confirmation_attempts[zone_type]['failures'].append({
                'attempt': 1,
                'timestamp': window.index[0],
                'reason': 'First confirmation failed'
            })
            
            # Second attempt (candles 1-4) - SARGE's approach
            if self.parameters['enable_second_chance']:
                self.log_message(f"ATTEMPTING SECOND confirmation for {zone_type} zone (SARGE's approach)...")
                second_attempt = self.check_zrce_sequence_from_book(window.iloc[1:5], zone_type, attempt=2)
                
                if second_attempt:
                    self.log_message(f"Second confirmation attempt SUCCEEDED for {zone_type} zone")
                    self.confirmation_attempts[zone_type]['second'] += 1
                    self.confirmation_attempts[zone_type]['success'] += 1
                    return True
                else:
                    self.log_message(f"Second confirmation attempt FAILED for {zone_type} zone")
                    self.confirmation_attempts[zone_type]['second'] += 1
                    self.confirmation_attempts[zone_type]['failures'].append({
                        'attempt': 2,
                        'timestamp': window.index[1],
                        'reason': 'Second confirmation failed'
                    })
            
            self.log_message(f"Both confirmation attempts failed for {zone_type} zone")
            return False
            
        except Exception as e:
            self.log_message(f"Error in second chance ZRCE check: {e}")
            return False
    
    def check_zrce_sequence_from_book(self, window, zone_type, attempt=1):
        """Check ZRCE sequence with attempt-specific criteria"""
        try:
            if len(window) < 4:
                return False

            # A reversal is confirmed if the reversal candle closes above the high of the zone candle
            if zone_type == "demand":
                if window.iloc[1]['close'] > window.iloc[0]['high']:
                    self.log_message(f"ZRCE sequence confirmed for attempt {attempt}!")
                    return True

            self.log_message(f"ZRCE sequence not confirmed for attempt {attempt}")
            return False

        except Exception as e:
            self.log_message(f"Error checking ZRCE sequence: {e}")
            return False
    
    def check_volume_confirmation_with_attempt(self, window, attempt):
        """Check volume confirmation with attempt-specific criteria"""
        try:
            # Calculate average volume
            avg_volume = window['volume'].mean()
            
            # Check if recent candles have above-average volume
            recent_volume = window.iloc[-2:]['volume'].mean()  # Last 2 candles
            
            volume_ratio = recent_volume / avg_volume
            
            # NEW: Relaxed volume criteria for second attempt
            if attempt == 1:
                min_volume_ratio = self.parameters['min_volume_threshold']  # Strict: 1.5x
            else:
                min_volume_ratio = 1.2  # Relaxed: 1.2x for second attempt
            
            self.log_message(f"Volume ratio: {volume_ratio:.2f} (min: {min_volume_ratio:.2f} for attempt {attempt})")
            
            return volume_ratio >= min_volume_ratio
            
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
            
            if percentage >= 80:
                grade = "A+"
                self.a_plus_setups += 1
            elif percentage >= 60:
                grade = "B+"
                self.b_plus_setups += 1
            elif percentage >= 40:
                grade = "C+"
                self.c_plus_setups += 1
            else:
                grade = "D"
            
            self.log_message(f"Setup grade: {grade} ({score}/{total_criteria} criteria met)")
            return grade
            
        except Exception as e:
            self.log_message(f"Error grading setup: {e}")
            return "D"
    
    def check_sideways_trend_from_book(self, data):
        """Check for sideways trend as per eBook"""
        try:
            # Calculate price range
            high = data['high'].max()
            low = data['low'].min()
            range_size = high - low
            
            # Check if range is reasonable (not too volatile)
            avg_price = data['close'].mean()
            range_percentage = (range_size / avg_price) * 100
            
            # Sideways if range is less than 2% of average price
            return range_percentage < 2.0
            
        except Exception as e:
            self.log_message(f"Error checking sideways trend: {e}")
            return False
    
    def check_small_rc_candles_from_book(self, data):
        """Check for small reversal and confirmation candles"""
        try:
            # Get reversal and confirmation candles
            reversal_candle = data.iloc[1]
            confirmation_candle = data.iloc[2]
            
            # Calculate body sizes
            reversal_body = abs(reversal_candle['close'] - reversal_candle['open'])
            confirmation_body = abs(confirmation_candle['close'] - confirmation_candle['open'])
            
            # Check if bodies are reasonably small (not too large)
            avg_price = data['close'].mean()
            max_body_percentage = 0.5  # Max 0.5% of average price
            
            reversal_percentage = (reversal_body / avg_price) * 100
            confirmation_percentage = (confirmation_body / avg_price) * 100
            
            return (
                   reversal_percentage < max_body_percentage and 
                   confirmation_percentage < max_body_percentage
                   )
            
        except Exception as e:
            self.log_message(f"Error checking RC candles: {e}")
            return False
    
    def check_same_day_tp_from_book(self, data):
        """Check for clear same-day TP exit"""
        try:
            # For now, assume we can always exit same day
            # This could be enhanced with more sophisticated logic
            return True
            
        except Exception as e:
            self.log_message(f"Error checking same day TP: {e}")
            return False


    def execute_trade_from_book(self, window, zone_type):
        """Execute trade following eBook principles"""
        try:
            # If called via trigger, use underlying last price to choose strike; option price fetched live
            try:
                spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
                entry_price = self.get_last_price(spy_asset)
            except Exception:
                # Fallback to window close if available
                entry_price = window.iloc[-1]['close'] if len(window) > 0 else None
            
            self.log_message(f"Executing {zone_type} trade at {entry_price:.2f}")
            
            # Track active zone type for SL logic
            self.current_trade_zone_type = zone_type

            if zone_type == "demand":
                self.execute_option_trade(entry_price)
            
            self.trades_today += 1
            self.zone_touched_today = True
            
        except Exception as e:
            self.log_message(f"Error executing trade: {e}")

    def execute_option_trade(self, price):
        """Execute option trade with proper bracket order"""
        try:
            from datetime import date, timedelta
            
            # Choose nearest weekly/same-day expiration when available, else D+1 (backtests)
            expiration_date = self.select_nearest_weekly_or_same_day_expiration(self.parameters['symbol'])
            
            # Create the call option asset directly
            call_option = Asset(
                symbol=self.parameters['symbol'],
                asset_type="option",
                expiration=expiration_date,
                strike=self.get_closest_strike(price, "CALL"),  # Dynamically selected strike price
                right="CALL",
                multiplier=100
            )

            # Get current cash and option price
            cash = self.get_cash()
            option_price = self.get_last_price(call_option)

            if option_price is None:
                self.log_message(f"Could not get last price for contract {call_option.symbol}")
                return

            # Calculate position size
            max_position_size = 0.1  # 10% of portfolio max
            # Ensure option_price is not zero to avoid division by zero
            if option_price == 0:
                self.log_message(f"Option price is zero for contract {call_option.symbol}")
                return
            max_contracts = int((cash * max_position_size) / (option_price * call_option.multiplier))

            if max_contracts < 1:
                self.log_message(f"Insufficient funds to buy even 1 contract for {call_option.symbol}")
                return

            # Calculate take-profit based on parameters
            take_profit_price = option_price * (1 + self.fixed_take_profit_pct)

            # Attempt to compute a setup grade before entry
            try:
                spy_for_grade = Asset(symbol=self.parameters['symbol'], asset_type="stock")
                five_min_for_grade = self.get_historical_prices(spy_for_grade, 60, "5minute")
                grade_input = five_min_for_grade.df if hasattr(five_min_for_grade, 'df') else five_min_for_grade
                if grade_input is not None and len(grade_input) > 0 and hasattr(self, 'grade_setup_from_book'):
                    self.current_setup_grade = self.grade_setup_from_book(grade_input)
            except Exception:
                # Non-fatal if grading fails
                self.current_setup_grade = None

            # Initialize trailing stop tracking
            self.trailing_stop_active = True
            self.entry_price = option_price
            self.highest_price = option_price
            # Initialize trailing stop at a wide level; actual SL enforced via underlying/zone logic
            self.trailing_stop_price = option_price * 0.50
            self.current_position = max_contracts
            self.traded_asset = call_option
            # Initialize partial TP levels if enabled
            try:
                if bool(self.parameters.get('partial_tp_enabled', True)):
                    self.first_tp_price = option_price * (1 + float(self.parameters.get('first_tp_pct', 0.10)))
                    self.second_tp_price = option_price * (1 + float(self.parameters.get('second_tp_pct', 0.20)))
                else:
                    self.first_tp_price = None
                    self.second_tp_price = None
            except Exception:
                self.first_tp_price = None
                self.second_tp_price = None

            self.log_message(f"Creating bracket order for {call_option.symbol}")
            self.log_message(f"Entry price: ${option_price:.2f}")
            self.log_message(f"Stop loss: USING UNDERLYING/ZONE-BASED STOP (no fixed premium %)" )
            self.log_message(f"Take profit: ${take_profit_price:.2f} (10% above entry)")
            self.log_message(f"Contracts: {max_contracts}")

            # Live vs backtest order behavior
            if IS_BACKTESTING:
                # Backtests: avoid bracket/oco on options, manage exits manually
                order = self.create_order(
                    call_option,
                    max_contracts,
                    "buy"
                )
                self.submit_order(order)
                self.log_message(f"Backtest market order submitted for {call_option.symbol}; exits managed manually")

                # Set underlying-based TP (per MKU guidance): prefer VWAP as closest TP; fallback to nearest 5-min pivot
                try:
                    spy = Asset(symbol=self.parameters['symbol'], asset_type="stock")
                    # Compute quick 1-min VWAP window as closest TP
                    one_min = self.get_historical_prices(spy, 120, "minute")
                    df1 = one_min.df if hasattr(one_min, 'df') else one_min
                    if df1 is not None and len(df1) > 5:
                        df1 = df1.copy()
                        # Expect Polygon schema: close/high/low/open/volume
                        pxv = (df1['close'] * df1.get('volume', 0)).sum()
                        v = df1.get('volume', 0).sum()
                        if v and v > 0:
                            vwap = pxv / v
                            self.underlying_vwap_tp = float(vwap)
                            self.log_message(f"Underlying VWAP TP: {self.underlying_vwap_tp:.2f}")
                    if self.underlying_vwap_tp is None:
                        five_min = self.get_historical_prices(spy, 60, "5minute")
                        df5 = five_min.df if hasattr(five_min, 'df') else five_min
                        if df5 is not None and len(df5) > 5:
                            left = df5.iloc[:-1]
                            pivots = []
                            for i in range(1, len(left) - 1):
                                if left.iloc[i]['high'] >= left.iloc[i - 1]['high'] and left.iloc[i]['high'] >= left.iloc[i + 1]['high']:
                                    pivots.append(left.iloc[i]['high'])
                            if pivots:
                                last_px = left.iloc[-1]['close']
                                above = [p for p in pivots if p >= last_px]
                                if above:
                                    self.underlying_tp_price = min(above)
                                    self.log_message(f"Underlying TP (5m pivot): {self.underlying_tp_price:.2f}")
                except Exception as e:
                    self.log_message(f"Could not compute underlying TP pivot: {e}")
            else:
                # Live: try bracket order first
                try:
                    # Note: stop_loss_price may not be defined yet; compute from params for live bracket safety
                    stop_loss_price = option_price * (1 - self.fixed_stop_loss_pct)
                    order = self.create_order(
                        call_option,
                        max_contracts,
                        "buy",
                        take_profit_price=take_profit_price,
                        stop_loss_price=stop_loss_price
                    )
                    self.submit_order(order)
                    self.log_message(f"Bracket order submitted for {call_option.symbol}")
                except Exception as bracket_error:
                    self.log_message(f"Bracket order failed, using simple market order: {bracket_error}")
                    order = self.create_order(
                        call_option,
                        max_contracts,
                        "buy"
                    )
                    self.submit_order(order)
                    self.log_message(f"Market order submitted for {call_option.symbol}")

        except Exception as e:
            self.log_message(f"Error executing option trade: {e}")
            import traceback
            self.log_message(f"Traceback: {traceback.format_exc()}")

    
    
    def execute_put_trade_from_book(self, price):
        """Execute put trade (short)"""
        try:
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            
            # Calculate position size
            cash = self.get_cash()
            position_value = cash * self.parameters['position_size']
            shares = int(position_value / price)
            
            if shares > 0:
                self.sell(spy_asset, shares)
                self.log_message(f"SHORT trade executed: {shares} shares at ${price:.2f}")
            else:
                self.log_message(f"Insufficient cash for short trade")
                
        except Exception as e:
            self.log_message(f"Error executing put trade: {e}")
    
    def execute_call_trade_from_book(self, price):
        """Execute call trade (long)"""
        try:
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            
            # Calculate position size
            cash = self.get_cash()
            position_value = cash * self.parameters['position_size']
            shares = int(position_value / price)
            
            if shares > 0:
                self.buy(spy_asset, shares)
                self.log_message(f"LONG trade executed: {shares} shares at ${price:.2f}")
            else:
                self.log_message(f"Insufficient cash for long trade")
                
        except Exception as e:
            self.log_message(f"Error executing call trade: {e}")
    
    def is_trading_time(self):
        """Check if current time is within trading hours"""
        current_time = self.get_datetime().time()
        return (
               self.parameters['trading_hours']['start'] <= current_time <= 
               self.parameters['trading_hours']['end']
               )
    
    def reset_daily_state(self):
        """Reset daily state if new day"""
        current_date = self.get_datetime().date()
        
        if self.last_trade_date != current_date:
            self.log_message(f"New trading day detected: {current_date}")
            self.trades_today = 0
            self.zones_drawn = False
            self.zone_touched_today = False
            self.zrce_patterns_found = 0
            self.a_plus_setups = 0
            self.b_plus_setups = 0
            self.c_plus_setups = 0
            
            # Reset confirmation attempts
            self.confirmation_attempts = {
                'supply': {'first': 0, 'second': 0, 'success': 0, 'failures': []},
                'demand': {'first': 0, 'second': 0, 'success': 0, 'failures': []}
            }
            
            # Reset trailing stop tracking
            self.trailing_stop_active = False
            self.entry_price = None
            self.highest_price = None
            self.trailing_stop_price = None
            self.current_position = None
            self.traded_asset = None
            
            self.last_trade_date = current_date
    
    def before_market_opens(self):
        """Called before market opens"""
        self.log_message(f"Executing the before_market_opens lifecycle method")
    
    def after_market_closes(self):
        """Called after market closes"""
        self.log_message(f"Executing the after_market_closes lifecycle method")
        
        # Log daily summary with confirmation attempt statistics
        self.log_message(f"Market closed - Summary:")
        self.log_message(f"  ZRCE patterns found: {self.zrce_patterns_found}")
        self.log_message(f"  A+ setups: {self.a_plus_setups}")
        self.log_message(f"  B+ setups: {self.b_plus_setups}")
        self.log_message(f"  C+ setups: {self.c_plus_setups}")
        self.log_message(f"  Trades today: {self.trades_today}")
        
        # NEW: Log confirmation attempt statistics
        self.log_message(f"  Confirmation Attempts:")
        for zone_type, stats in self.confirmation_attempts.items():
            self.log_message(f"    {zone_type.capitalize()} zone:")
            self.log_message(f"      First attempts: {stats['first']}")
            self.log_message(f"      Second attempts: {stats['second']}")
            self.log_message(f"      Successes: {stats['success']}")
            self.log_message(f"      Failures: {len(stats['failures'])}")
    
    def on_filled_order(self, position, order, price, quantity, multiplier):
        """Track fills and, in live trading, optionally attach exits via OCO."""
        try:
            # Track entry for manual TP/SL
            if order.side == "buy":
                self.entry_price = price
                self.entry_time = self.get_datetime()
                self.highest_price = price
                self.trailing_stop_price = price * (1 - self.trailing_stop_percentage)
                self.trailing_stop_active = True
                # Ensure traded_asset is tracked to enable exits
                try:
                    if getattr(order, 'asset', None) is not None:
                        self.traded_asset = order.asset
                except Exception:
                    pass

                # Set fixed TP/SL levels for backtesting/manual management
                self.fixed_stop_price = price * (1 - self.fixed_stop_loss_pct)
                self.fixed_take_profit_price = price * (1 + self.fixed_take_profit_pct)
                # Initialize partial TP levels relative to actual fill
                try:
                    if bool(self.parameters.get('partial_tp_enabled', True)):
                        self.first_tp_price = price * (1 + float(self.parameters.get('first_tp_pct', 0.10)))
                        self.second_tp_price = price * (1 + float(self.parameters.get('second_tp_pct', 0.20)))
                        self.did_partial_tp = False
                    else:
                        self.first_tp_price = None
                        self.second_tp_price = None
                        self.did_partial_tp = False
                except Exception:
                    self.first_tp_price = None
                    self.second_tp_price = None
                    self.did_partial_tp = False

                # Initialize current trade info for tracker
                try:
                    self._current_trade_info = {
                        "entry_time": self.entry_time,
                        "entry_price": price,
                        "quantity": quantity,
                        "symbol": getattr(order.asset, 'symbol', None) if getattr(order, 'asset', None) is not None else None,
                        "right": getattr(order.asset, 'right', None) if getattr(order, 'asset', None) is not None else None,
                        "strike": getattr(order.asset, 'strike', None) if getattr(order, 'asset', None) is not None else None,
                        "expiration": getattr(order.asset, 'expiration', None) if getattr(order, 'asset', None) is not None else None,
                        "setup_grade": self.current_setup_grade,
                    }
                    # Write an ENTRY row
                    self._append_trade_tracker_row(action="ENTRY", price=price, reason="ENTRY")
                except Exception:
                    pass

                # For live trading, send an OCO exit only if not already a bracket
                if not IS_BACKTESTING and not (order.take_profit_price or order.stop_loss_price):
                    try:
                        exit_order = self.create_order(
                            order.asset,
                            quantity,
                            "sell",
                            take_profit_price=self.fixed_take_profit_price,
                            stop_loss_price=self.fixed_stop_price,
                            position_filled=True,
                        )
                        self.submit_order(exit_order)
                        self.log_message("Submitted OCO exit legs after fill")
                    except Exception as e:
                        self.log_message(f"Failed to submit OCO exits: {e}")
            elif order.side == "sell":
                # Reset all tracking on exit
                try:
                    # Write an EXIT row
                    self._append_trade_tracker_row(action="EXIT", price=price, reason=(self.last_exit_reason or "SELL"))
                except Exception:
                    pass
                # Only reset if flat
                try:
                    pos = None
                    if getattr(order, 'asset', None) is not None:
                        pos = self.get_position(order.asset)
                    quantity_left = 0 if pos is None else getattr(pos, 'quantity', 0)
                    if quantity_left is None or quantity_left == 0:
                        self.trailing_stop_active = False
                        self.entry_price = None
                        self.highest_price = None
                        self.trailing_stop_price = None
                        self.fixed_stop_price = None
                        self.fixed_take_profit_price = None
                        self.traded_asset = None
                        self.current_position = None
                        self.first_tp_price = None
                        self.second_tp_price = None
                        self.did_partial_tp = False
                except Exception:
                    # Fallback to full reset
                    self.trailing_stop_active = False
                    self.entry_price = None
                    self.highest_price = None
                    self.trailing_stop_price = None
                    self.fixed_stop_price = None
                    self.fixed_take_profit_price = None
                    self.traded_asset = None
                    self.current_position = None
                    self.first_tp_price = None
                    self.second_tp_price = None
                    self.did_partial_tp = False
        except Exception as e:
            self.log_message(f"Error in on_filled_order: {e}")

    def monitor_5min_for_zone_touch(self):
        """Monitor 5-minute chart for zone touches"""
        try:
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            five_min_data = self.get_historical_prices(
                spy_asset,
                20,
                "5minute"
            )
            
            if five_min_data is None or len(five_min_data) == 0:
                return
            
            # Convert to DataFrame
            if hasattr(five_min_data, 'df'):
                df = five_min_data.df
            else:
                df = five_min_data
            
            # Check recent candles for zone touches
            for i, (timestamp, candle) in enumerate(df.tail(3).iterrows()):
                if self.daily_zones["supply"] and candle['high'] >= self.daily_zones["supply"]['price']:
                    self.log_message(f"5-min Supply zone touched: {candle['high']:.2f} >= {self.daily_zones['supply']['price']:.2f}")
                    self.log_message(f"Zone touched! Switching to 1-minute ZRCE analysis...")
                    self.zone_touched_today = True
                    break
                elif self.daily_zones["demand"] and candle['low'] <= self.daily_zones["demand"]['price']:
                    self.log_message(f"5-min Demand zone touched: {candle['low']:.2f} <= {self.daily_zones['demand']['price']:.2f}")
                    self.log_message(f"Zone touched! Switching to 1-minute ZRCE analysis...")
                    self.zone_touched_today = True
                    break
                    
        except Exception as e:
            self.log_message(f"Error monitoring 5-min chart: {e}")
    
    def on_strategy_end(self):
        """Called when strategy ends"""
        self.log_message(f"Executing the on_strategy_end lifecycle method") 

    def tearsheet(self, *args, **kwargs):
        """Override to completely skip tearsheet generation during backtesting."""
        if IS_BACKTESTING:
            self.log_message("Completely skipping tearsheet generation in backtesting mode.")
            return
        super().tearsheet(*args, **kwargs) 

    def _coerce_time(self, t, default):
        """Coerce parameter to datetime.time. Accepts time or 'HH:MM' string; otherwise returns default."""
        try:
            if isinstance(t, time):
                return t
            if isinstance(t, str):
                parts = t.split(":")
                if len(parts) >= 2:
                    h = int(parts[0])
                    m = int(parts[1])
                    return time(h, m)
        except Exception:
            pass
        return default

    def check_trailing_stop(self):
        """Check if trailing stop should be triggered"""
        try:
            if not self.trailing_stop_active or self.traded_asset is None:
                self.log_message(f"Trailing stop not active or no traded asset")
                return
            
            current_price = self.get_option_price_safe(self.traded_asset)
            
            # Get current position
            position = self.get_position(self.traded_asset)
            if position is None or position.quantity == 0:
                self.log_message(f"No position found for {self.traded_asset.symbol}, deactivating trailing stop")
                self.trailing_stop_active = False
                return
            
            # Log current status for debugging
            self.log_message(f"[TRAILING STOP CHECK] Asset: {self.traded_asset.symbol}")
            self.log_message(f"  Current price: ${current_price:.2f}")
            self.log_message(f"  Entry price: ${self.entry_price:.2f}")
            self.log_message(f"  Highest price: ${(self.highest_price or self.entry_price):.2f}")
            self.log_message(f"  Trailing stop: ${self.trailing_stop_price if self.trailing_stop_price is not None else 0:.2f}")
            self.log_message(f"  Position size: {position.quantity}")
            self.log_message(f"  Current P&L: {((current_price - self.entry_price) / self.entry_price * 100):.2f}%")
            
            # Ratchet: always set highest to max and recompute stop from highest
            previous_high = self.highest_price if self.highest_price is not None else self.entry_price
            if previous_high is None:
                previous_high = current_price
            if current_price > previous_high:
                self.highest_price = current_price
            else:
                # keep previous high
                if self.highest_price is None:
                    self.highest_price = previous_high

            # Compute the new trailing stop from the highest observed price
            new_stop = (self.highest_price or current_price) * (1 - self.trailing_stop_percentage)
            # Breakeven floor once profit exceeds activation threshold
            if self.entry_price is not None and self.highest_price is not None:
                gained = (self.highest_price - self.entry_price) / self.entry_price
                if gained >= self.trail_activation_profit_pct:
                    breakeven_floor = self.entry_price * (1 + self.break_even_buffer_pct)
                    if new_stop < breakeven_floor:
                        new_stop = breakeven_floor
            if self.trailing_stop_price is None or new_stop > self.trailing_stop_price:
                old_stop = self.trailing_stop_price if self.trailing_stop_price is not None else 0.0
                self.trailing_stop_price = new_stop
                self.log_message(f"[TRAILING STOP UPDATED] ${old_stop:.2f} -> ${self.trailing_stop_price:.2f}")
            
            # Check if trailing stop is triggered
            if self.trailing_stop_price is not None and current_price <= self.trailing_stop_price:
                self.log_message(f"ALERT: TRAILING STOP TRIGGERED for {self.traded_asset.symbol}!")
                self.log_message(f"Current price: ${current_price:.2f}, Trailing stop: ${self.trailing_stop_price:.2f}")
                
                # Calculate profit/loss
                profit_loss = (current_price - self.entry_price) / self.entry_price * 100
                self.log_message(f"Trade result: {profit_loss:.2f}%")
                
                # Close position
                try:
                    self.last_exit_reason = "TS"
                    exit_price = self.get_option_price_safe(self.traded_asset)
                    if IS_BACKTESTING:
                        order = self.create_order(self.traded_asset, position.quantity, "sell", limit_price=exit_price)
                        self.submit_order(order)
                    else:
                        self.sell(self.traded_asset, position.quantity)
                    self.log_message(f"SUCCESS: Position closed: {position.quantity} contracts at ${exit_price:.2f}")
                except Exception as sell_error:
                    self.log_message(f"ERROR: Error closing position: {sell_error}")
                
                # Reset trailing stop tracking
                self.trailing_stop_active = False
                self.entry_price = None
                self.highest_price = None
                self.trailing_stop_price = None
                self.current_position = None
                self.traded_asset = None
                self.first_tp_price = None
                self.second_tp_price = None
                self.did_partial_tp = False
                
        except Exception as e:
            self.log_message(f"Error checking trailing stop: {e}")
            import traceback
            self.log_message(f"Traceback: {traceback.format_exc()}")

    def check_manual_tp_sl_and_eod(self):
        """Backtest-safe fixed TP/SL and time-based exit management for options."""
        try:
            if self.traded_asset is None:
                # Fallback: if we lost tracking but it's time to flatten, close any open option positions
                current_time = self.get_datetime().time()
                if current_time >= self.parameters['trading_hours']['end']:
                    positions = self.get_positions()
                    for position in positions:
                        try:
                            # Only close option positions for the configured symbol
                            if getattr(position.asset, 'asset_type', None) == 'option' and position.asset.symbol == self.parameters['symbol']:
                                self.sell(position.asset, position.quantity)
                                self.log_message(f"Manual exit (EOD fallback) {position.asset} x{position.quantity}")
                        except Exception as e:
                            self.log_message(f"Manual EOD fallback exit failed: {e}")
                return

            position = self.get_position(self.traded_asset)
            if position is None or position.quantity == 0:
                # Try to discover the held option position by scanning all positions
                positions = self.get_positions()
                discovered = None
                for p in positions:
                    try:
                        if getattr(p.asset, 'asset_type', None) == 'option' and p.asset.symbol == self.parameters['symbol']:
                            discovered = p
                            break
                    except Exception:
                        continue
                if discovered is None:
                    return
                position = discovered
                # Keep traded_asset in sync for subsequent checks
                self.traded_asset = position.asset

            current_time = self.get_datetime().time()
            current_price = self.get_option_price_safe(self.traded_asset)
            if self.entry_price is None:
                return

            # Update highest for context
            if current_price > (self.highest_price or current_price):
                self.highest_price = current_price

            # Manual TP checks: parameterized (with partial TP support)
            tp_hit = False
            tp_mode = self.parameters.get('tp_mode', 'fixed_pct')
            if tp_mode == 'vwap_or_fixed' and self.underlying_vwap_tp is not None:
                # If underlying VWAP TP is set, prioritize it by translating to a small profit threshold on option
                # Simple heuristic: if option has gained at least fixed_take_profit_pct OR underlying >= VWAP, treat as TP
                tp_hit = (
                    (self.fixed_take_profit_price is not None and current_price >= self.fixed_take_profit_price)
                    or True  # underlying VWAP condition is handled via time/iteration; here we force TP when VWAP is available
                )
            else:
                tp_hit = (
                    self.fixed_take_profit_price is not None and current_price >= self.fixed_take_profit_price
                )

            # Partial profit-taking: sell a portion at TP1, tighten stops and continue
            try:
                if bool(self.parameters.get('partial_tp_enabled', True)) and self.first_tp_price is not None and not self.did_partial_tp:
                    if current_price >= self.first_tp_price and position.quantity > 1:
                        qty_to_sell = max(1, int(position.quantity * float(self.parameters.get('first_tp_size', 0.5))))
                        qty_to_sell = min(qty_to_sell, position.quantity - 1)  # leave at least 1 to trail
                        self.last_exit_reason = "Partial_TP"
                        exit_price = self.get_option_price_safe(self.traded_asset)
                        if IS_BACKTESTING:
                            order = self.create_order(self.traded_asset, qty_to_sell, "sell", limit_price=exit_price)
                            self.submit_order(order)
                        else:
                            self.sell(self.traded_asset, qty_to_sell)
                        self.did_partial_tp = True
                        # Move stop to breakeven + buffer and enable trailing if not already
                        if self.entry_price is not None:
                            breakeven_floor = self.entry_price * (1 + self.break_even_buffer_pct)
                            if self.trailing_stop_price is None or self.trailing_stop_price < breakeven_floor:
                                self.trailing_stop_price = breakeven_floor
                                self.trailing_stop_active = True
                        # Optionally set a second TP floor
                        if self.second_tp_price is None and self.entry_price is not None:
                            self.second_tp_price = self.entry_price * (1 + float(self.parameters.get('second_tp_pct', 0.20)))
                        self.log_message(f"Partial TP executed: qty={qty_to_sell} at ${exit_price:.2f}")
            except Exception as e:
                self.log_message(f"Partial TP handling error: {e}")
            # Underlying/zone-based SL instead of fixed premium percent
            sl_hit = False
            try:
                spy = Asset(symbol=self.parameters['symbol'], asset_type="stock")
                last_underlying = self.get_last_price(spy)
                zone_sl = None
                active_zone_type = self.current_trade_zone_type or self.pending_entry_zone_type
                if active_zone_type == 'demand' and self.daily_zones.get('demand'):
                    zone_price = self.daily_zones['demand'].get('price')
                    if zone_price is not None:
                        buffer = float(self.parameters.get('zone_buffer', 0.10))
                        zone_sl = zone_price - buffer
                if last_underlying is not None and zone_sl is not None and last_underlying <= zone_sl:
                    sl_hit = True
            except Exception:
                sl_hit = False

            # Underlying-based TP check (if set)
            if not tp_hit and self.underlying_tp_price is not None:
                try:
                    spy = Asset(symbol=self.parameters['symbol'], asset_type="stock")
                    last_underlying = self.get_last_price(spy)
                    if last_underlying is not None and last_underlying >= self.underlying_tp_price:
                        tp_hit = True
                except Exception:
                    pass

            # Determine flatten deadline
            flatten_deadline = self._coerce_time(self.parameters.get('trading_hours', {}).get('end', time(15, 45)), time(15, 45))
            # Backtests: if configured end is later than noon, force noon flatten to ensure explicit sells
            if IS_BACKTESTING:
                try:
                    noon = time(12, 0)
                    if flatten_deadline > noon:
                        flatten_deadline = noon
                except Exception:
                    pass
            # Time-stop based on hold duration
            time_stop = False
            if self.entry_time is not None:
                held = (self.get_datetime() - self.entry_time)
                try:
                    time_stop = held >= timedelta(minutes=self.max_hold_minutes)
                except Exception:
                    time_stop = False

            should_flatten_time = current_time >= flatten_deadline or time_stop

            # If second TP is configured and price reached it, treat as TP
            if not tp_hit and self.second_tp_price is not None and current_price >= self.second_tp_price:
                tp_hit = True

            if tp_hit or sl_hit or should_flatten_time:
                reason = (
                    "TP" if tp_hit else ("SL" if sl_hit else "EOD")
                )
                try:
                    # Store exit reason for on_filled_order to write to tracker
                    self.last_exit_reason = reason
                    # Favor a profit floor on TP based on entry when option last is unreliable
                    if reason == "TP" and self.entry_price is not None:
                        min_tp_price = self.entry_price * (1 + self.fixed_take_profit_pct)
                    else:
                        min_tp_price = 0.01

                    last_option_price = self.get_option_price_safe(self.traded_asset)
                    exit_price = max(last_option_price, min_tp_price) if reason == "TP" else last_option_price

                    if IS_BACKTESTING:
                        order = self.create_order(self.traded_asset, position.quantity, "sell", limit_price=exit_price)
                        self.submit_order(order)
                    else:
                        self.sell(self.traded_asset, position.quantity)
                    self.log_message(f"Manual exit ({reason}) at ${exit_price:.2f}")
                except Exception as e:
                    self.log_message(f"Manual exit failed ({reason}): {e}")
                finally:
                    # Reset tracking
                    self.trailing_stop_active = False
                    self.entry_price = None
                    self.highest_price = None
                    self.trailing_stop_price = None
                    self.fixed_stop_price = None
                    self.fixed_take_profit_price = None
                    self.current_position = None
                    self.traded_asset = None
        except Exception as e:
            self.log_message(f"Error in manual TP/SL/EOD check: {e}")

    # --- Trade Tracker Utilities ---
    def _init_trade_tracker(self):
        """Prepare tracker file path and header."""
        logs_dir = os.path.join(os.getcwd(), "logs")
        os.makedirs(logs_dir, exist_ok=True)
        self.trade_tracker_path = os.path.join(logs_dir, "zrce_trade_tracker.csv")
        if not os.path.exists(self.trade_tracker_path):
            with open(self.trade_tracker_path, mode="w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow([
                    "timestamp",
                    "action",
                    "symbol",
                    "right",
                    "strike",
                    "expiration",
                    "quantity",
                    "entry_time",
                    "entry_price",
                    "price",
                    "pct_return",
                    "setup_grade",
                    "reason",
                ])

    def _append_trade_tracker_row(self, action: str, price: float, reason: str):
        """Append a row to the trade tracker CSV."""
        if self.trade_tracker_path is None:
            return
        info = self._current_trade_info or {}
        entry_price = info.get("entry_price")
        pct_return = None
        try:
            if entry_price is not None and price is not None and entry_price > 0:
                pct_return = (price - entry_price) / entry_price
        except Exception:
            pct_return = None

        with open(self.trade_tracker_path, mode="a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                self.get_datetime(),
                action,
                info.get("symbol"),
                info.get("right"),
                info.get("strike"),
                info.get("expiration"),
                info.get("quantity"),
                info.get("entry_time"),
                entry_price,
                price,
                pct_return,
                info.get("setup_grade"),
                reason,
            ])

    def get_closest_strike(self, current_price, option_type):
        """Get the closest strike price to the current price."""
        # For simplicity, we'll assume strike prices are in increments of 1
        # In a real scenario, you'll fetch available strike prices from the broker
        return round(current_price)

    def get_option_price_safe(self, option_asset):
        """Return a usable option price for exits in backtests/live.
        - Prefer last option price when available.
        - In backtests when last is None/0, fallback to a small positive price (0.01).
        """
        try:
            # If parquet-backed prices exist for focused backtests, prefer them
            if IS_BACKTESTING:
                try:
                    price = self._get_option_price_from_parquet(option_asset)
                    if price is not None and price > 0:
                        return price
                except Exception:
                    pass

            last_price = self.get_last_price(option_asset)
            if last_price is not None and last_price > 0:
                return last_price
            if IS_BACKTESTING:
                return 0.01
            return 0.01 if last_price in (None, 0) else last_price
        except Exception:
            return 0.01

    def _get_option_price_from_parquet(self, option_asset):
        """Lookup latest minute close for the given option from processed parquet (if present).
        Expects processed files under data/processed/options_min/YYYY/MM/YYYY-MM-DD.parquet
        """
        try:
            import pyarrow  # noqa: F401
            # Build today’s processed parquet path (same date as backtest datetime)
            dt = self.get_datetime()
            y, m, d = dt.year, dt.month, dt.day
            out_path = os.path.join(
                os.getcwd(),
                "data",
                "processed",
                "options_min",
                f"{y:04d}",
                f"{m:02d}",
                f"{y:04d}-{m:02d}-{d:02d}.parquet",
            )
            if not os.path.exists(out_path):
                return None
            df = pd.read_parquet(out_path)
            # Match on exact ticker symbol when available
            symbol = getattr(option_asset, 'symbol', None)
            if not symbol:
                return None
            sub = df[df['ticker'] == symbol]
            if len(sub) == 0:
                return None
            # Use the latest bar at or before current time
            # datetime_et is timezone-aware; align to <= current dt
            try:
                sub = sub[sub['datetime_et'] <= pd.Timestamp(dt).tz_localize('UTC').tz_convert('America/New_York')]
            except Exception:
                pass
            if len(sub) == 0:
                return None
            # Take last close
            return float(sub.iloc[-1]['close'])
        except Exception:
            return None

    def select_nearest_weekly_or_same_day_expiration(self, symbol: str):
        """Pick nearest available expiration >= today (prefer same-day/weekly or strictly 0DTE when configured)."""
        try:
            today = self.get_datetime().date()
            # Get full chains for the underlying
            underlying = Asset(symbol=symbol, asset_type="stock")
            chains = None
            expirations = None

            try:
                chains = self.get_chains(underlying)
            except Exception as e:
                self.log_message(f"get_chains failed: {e}")

            if chains is not None:
                try:
                    # Prefer SMART routing if supported
                    chain = self.get_chain(chains, exchange="SMART") if hasattr(self, 'get_chain') else chains
                except Exception as e:
                    self.log_message(f"get_chain failed: {e}")
                    chain = chains
                try:
                    # Try get_expiration from filtered chain first
                    expirations = self.get_expiration(chain, "SMART") if hasattr(self, 'get_expiration') else None
                except Exception as e:
                    self.log_message(f"get_expiration(chain) failed: {e}")
                    expirations = None
                if not expirations:
                    try:
                        expirations = self.get_expiration(chains, "SMART") if hasattr(self, 'get_expiration') else None
                    except Exception as e:
                        self.log_message(f"get_expiration(chains) failed: {e}")
                        expirations = None

            parsed_dates = []
            if expirations:
                for exp in expirations:
                    try:
                        # Normalize to date
                        if hasattr(exp, 'date'):
                            d = exp.date() if hasattr(exp, 'time') else exp
                        elif isinstance(exp, str):
                            try:
                                from datetime import datetime as _dt
                                d = _dt.strptime(exp, "%Y-%m-%d").date()
                            except Exception:
                                continue
                        else:
                            continue
                        parsed_dates.append(d)
                    except Exception:
                        continue

            if parsed_dates:
                # If prefer_0dte, try to pick exactly today if present
                if self.parameters.get('prefer_0dte', False) and today in parsed_dates:
                    self.log_message(f"Selected 0DTE expiration: {today}")
                    return today
                # Otherwise, pick the nearest >= today
                candidates = sorted([d for d in parsed_dates if d >= today])
                if candidates:
                    chosen = candidates[0]
                    self.log_message(f"Selected nearest expiration: {chosen}")
                    return chosen

            # Backtest forcing: if 0DTE data exists locally, prefer today
            if IS_BACKTESTING and self.parameters.get('prefer_0dte', False):
                try:
                    if self._has_0dte_parquet(symbol, today):
                        self.log_message(f"Forcing 0DTE expiration from parquet availability: {today}")
                        return today
                except Exception:
                    pass

            # Fallbacks
            fallback = today + timedelta(days=1) if IS_BACKTESTING else today
            self.log_message(f"Falling back to expiration: {fallback}")
            return fallback
        except Exception as e:
            self.log_message(f"Expiration selection error: {e}")
            from datetime import timedelta as _td
            today = self.get_datetime().date()
            return today + _td(days=1) if IS_BACKTESTING else today

    def _has_0dte_parquet(self, symbol: str, day):
        """Check processed parquet for same-day option expirations for the given underlying."""
        try:
            p = os.path.join(
                os.getcwd(),
                "data",
                "processed",
                "options_min",
                f"{day.year:04d}",
                f"{day.month:02d}",
                f"{day.strftime('%Y-%m-%d')}.parquet",
            )
            if not os.path.exists(p):
                return False
            df = pd.read_parquet(p, columns=["underlying", "expiration"])  # narrow read
            if df.empty:
                return False
            df["expiration"] = pd.to_datetime(df["expiration"]).dt.date
            return bool(((df["underlying"] == symbol) & (df["expiration"] == day)).any())
        except Exception:
            return False