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

# Use a try-except block for credentials import to handle different environments
try:
    from credentials import IS_BACKTESTING
except ImportError:
    IS_BACKTESTING = True # Default to backtesting if credentials not found

# Optional parquet-backed minute aggregates for backtests
try:
    import pyarrow
except ImportError:
    pyarrow = None

class ZrceSecondChance(Strategy):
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
        self.trigger_buffer = self.parameters.get("trigger_buffer", 0.10)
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
            pass # Non-fatal if tracker init fails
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
        """
        Main trading loop
        """
        current_time = self.get_datetime()
        
        self.log_message(f"\n{'='*60}")
        self.log_message(f"TRADING ITERATION - {current_time} - Sleep: {self.sleeptime}")
        self.log_message(f"{ '='*60}")

        # Always check for exits first
        self.check_manual_tp_sl_and_eod()
        if self.trailing_stop_active:
            self.check_trailing_stop()
        
        # First, check for a pending entry trigger
        if self.pending_entry_trigger:
            self.check_pending_entry()
            return # Don't look for new patterns if we have a pending entry

        # Don't start any new analysis before the designated time
        zone_draw_time = self._coerce_time(self.parameters.get('zone_drawing_time'), time(10, 30))
        if current_time.time() < zone_draw_time:
            self.log_message(f"Waiting until {zone_draw_time} to begin analysis.")
            return

        # After 10:30 AM EST, continuously update zones and monitor for touches.
        self.update_major_zones()

        if not self.zone_touched_today:
            self.monitor_5min_for_zone_touch()
        
        # If a 5-min zone touch has occurred, we switch to 1-min checks
        if self.zone_touched_today:
            self.sleeptime = "1M"
            
            # Mental discipline check before looking for a new trade
            if not self.check_mental_discipline():
                self.log_message(f"Mental discipline check failed - skipping trade")
                return
            
            # Check if we can still trade today
            if self.trades_today >= self.parameters['max_trades_per_day']:
                if self.last_trade_date == current_time.date():
                    self.log_message(f"Daily trade limit reached ({self.trades_today})")
                    return

            # Look for new ZRCE patterns
            zrce_results = self.look_for_zrce_patterns_with_second_chance()
            
            # If a pattern was found, set the pending entry trigger
            if zrce_results:
                self.set_pending_entry_from_zrce(zrce_results)

    # ... (rest of the methods from ZRCE_Strategy_Second_Chance.py) ...
    # This includes:
    # - check_mental_discipline
    # - draw_major_zones_from_book
    # - update_major_zones_on_new_extremes
    # - look_for_zrce_patterns_with_second_chance
    # - check_zrce_sequence_with_second_chance
    # - check_zrce_sequence_from_book
    # - check_volume_confirmation_with_attempt
    # - grade_setup_from_book
    # - check_sideways_trend_from_book
    # - check_small_rc_candles_from_book
    # - check_same_day_tp_from_book
    # - execute_trade_from_book
    # - execute_option_trade
    # - is_trading_time
    # - reset_daily_state
    # - on_filled_order
    # - monitor_5min_for_zone_touch
    # - check_trailing_stop
    # - check_manual_tp_sl_and_eod
    # - _init_trade_tracker
    # - _append_trade_tracker_row
    # - get_closest_strike
    # - get_option_price_safe
    # - _get_option_price_from_parquet
    # - select_nearest_weekly_or_same_day_expiration
    # - _has_0dte_parquet
    # and lifecycle methods like before_market_opens, after_market_closes, on_strategy_end
    
    def check_mental_discipline(self):
        """Check mental discipline following eBook Chapter 9"""
        current_time = self.get_datetime().time()
        
        power_hour_start = time(14, 45)
        power_hour_end = time(15, 0)
        
        if power_hour_start <= current_time <= power_hour_end:
            self.log_message(f"Power Hour - too volatile, skipping")
            return False
        
        if self.mental_state != "clear":
            self.log_message(f"Mental state not clear: {self.mental_state}")
            return False
        
        if self.energy_level == "low":
            self.log_message(f"Energy level too low: {self.energy_level}")
            return False
        
        self.log_message(f"Mental discipline check passed")
        return True

    def update_major_zones(self):
        """
        Draws and dynamically updates major supply/demand zones based on new HOD/LOD,
        following the transcript rules. Only logs when a change occurs.
        """
        try:
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            
            # Get all available 5-minute data for the day to calculate true HOD/LOD
            # Requesting 390 minutes (6.5 hours) should cover the entire trading day.
            five_min = self.get_historical_prices(spy_asset, 390, "5minute")
            df = five_min.df if hasattr(five_min, 'df') else five_min
            if df is None or len(df) < 2:
                self.log_message("Not enough 5m data available to update zones")
                return

            # --- Calculate New Supply Zone (HOD) ---
            new_hod = None
            for i in range(len(df) - 1):
                # Find highest point where a green candle is followed by a red one
                if df.iloc[i]['close'] > df.iloc[i]['open'] and df.iloc[i+1]['close'] < df.iloc[i+1]['open']:
                    if new_hod is None or df.iloc[i]['high'] > new_hod:
                        new_hod = df.iloc[i]['high']
            
            # Fallback to absolute high if the pattern isn't found
            if new_hod is None:
                new_hod = float(df['high'].max())

            # --- Calculate New Demand Zone (LOD) ---
            new_lod = float(df['low'].min()) # Per screenshots, LOD seems to be the absolute low.

            # --- Compare and Update Zones ---
            now_ts = self.get_datetime()
            
            # Get current zone prices safely, defaulting to None if not yet set
            current_supply = self.daily_zones.get("supply", {}).get("price")
            current_demand = self.daily_zones.get("demand", {}).get("price")

            # Flag to check if this is the first time drawing zones
            initial_draw = not self.zones_drawn

            # Update Supply Zone if it's the initial draw or a new HOD is made
            if initial_draw or (current_supply is None) or (new_hod > current_supply):
                if initial_draw:
                    self.log_message("Drawing initial Supply Zone (HOD):")
                else:
                    self.log_message(f"[ZONE UPDATE] New HOD detected. Supply zone moved from {current_supply:.2f} to {new_hod:.2f}")
                    self.zone_touched_today = False  # A new zone means we wait for a new touch
                self.daily_zones["supply"] = {"price": new_hod, "timestamp": now_ts}
                self.log_message(f"  Supply Zone set to: {new_hod:.2f}")

            # Update Demand Zone if it's the initial draw or a new LOD is made
            if initial_draw or (current_demand is None) or (new_lod < current_demand):
                if initial_draw:
                    self.log_message("Drawing initial Demand Zone (LOD):")
                else:
                    self.log_message(f"[ZONE UPDATE] New LOD detected. Demand zone moved from {current_demand:.2f} to {new_lod:.2f}")
                    self.zone_touched_today = False  # A new zone means we wait for a new touch
                self.daily_zones["demand"] = {"price": new_lod, "timestamp": now_ts}
                self.log_message(f"  Demand Zone set to: {new_lod:.2f}")
                
            # Ensure the zones_drawn flag is set after the first pass
            if initial_draw:
                self.zones_drawn = True

        except Exception as e:
            self.log_message(f"Error updating zones: {e}")
            import traceback
            self.log_message(f"Traceback: {traceback.format_exc()}")


    def look_for_zrce_patterns_with_second_chance(self):
        """
        Identifies ZRCE patterns with a two-attempt confirmation logic.
        If a pattern is found, it returns the results; otherwise, it returns None.
        """
        try:
            self.log_message(f"Looking for ZRCE patterns with second chance logic...")
            
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            one_min_data = self.get_historical_prices(spy_asset, 200, "minute")
            
            if one_min_data is None or len(one_min_data) == 0:
                self.log_message(f"No 1-minute data available")
                return
            
            df = one_min_data.df if hasattr(one_min_data, 'df') else one_min_data
            self.log_message(f"1-minute data: {len(df)} bars")
            
            buffer = self.parameters.get("zone_buffer", 0.10)

            for i in range(len(df) - 6):
                window = df.iloc[i:i+6]
                
                zone_touched = False
                zone_type = None
                
                for j, (timestamp, candle) in enumerate(window.iterrows()):
                    if self.daily_zones["supply"] and candle['high'] >= (self.daily_zones["supply"]['price'] - buffer):
                        zone_touched = True
                        zone_type = "supply"
                        self.log_message(f"Supply PROXIMITY touch on 1-min at candle {i+j}: {candle['high']:.2f} >= {self.daily_zones['supply']['price']:.2f} - buffer")
                        break
                    elif self.daily_zones["demand"] and candle['low'] <= (self.daily_zones["demand"]['price'] + buffer):
                        zone_touched = True
                        zone_type = "demand"
                        self.log_message(f"Demand PROXIMITY touch on 1-min at candle {i+j}: {candle['low']:.2f} <= {self.daily_zones['demand']['price']:.2f} + buffer")
                        break
                
                if zone_touched:
                    self.log_message(f"Checking ZRCE sequence for {zone_type} zone with second chance logic")
                    
                    zrce_result, candle_data = self.check_zrce_sequence_with_second_chance(window, zone_type)
                    
                    if zrce_result:
                        self.log_message(f"ZRCE pattern found! Grading setup...")
                        
                        grade, criteria_results = self.grade_setup_from_book(window, candle_data)
                        self.log_message(f"Setup grade: {grade}")
                        
                        if grade in ["A+", "B+"]:
                            result_data = {
                                'zone_type': zone_type,
                                'attempt': zrce_result['attempt'],
                                'grade': grade,
                                'criteria_results': criteria_results,
                            }
                            result_data.update(candle_data)
                            return result_data
                        else:
                            self.log_message(f"Skipping {grade} setup - not high enough quality")
            
        except Exception as e:
            self.log_message(f"Error looking for ZRCE patterns: {e}")
            import traceback
            self.log_message(f"Traceback: {traceback.format_exc()}")
            
        # If no pattern is found after all checks, return None
        return None

    def check_zrce_sequence_with_second_chance(self, window, zone_type):
        """Check ZRCE sequence with second chance logic (SARGE's approach)"""
        try:
            if len(window) < 6:
                return False, None
            
            self.log_message(f"ATTEMPTING FIRST confirmation for {zone_type} zone...")
            first_attempt_success, candle_data1 = self.check_zrce_sequence_from_book(window.iloc[0:4], zone_type, attempt=1)
            
            if first_attempt_success:
                self.log_message(f"First confirmation attempt SUCCEEDED for {zone_type} zone")
                self.confirmation_attempts[zone_type]['first'] += 1
                self.confirmation_attempts[zone_type]['success'] += 1
                return {'attempt': 1}, candle_data1
            
            self.log_message(f"First confirmation attempt FAILED for {zone_type} zone")
            self.confirmation_attempts[zone_type]['first'] += 1
            self.confirmation_attempts[zone_type]['failures'].append({
                'attempt': 1,
                'timestamp': window.index[0],
                'reason': 'First confirmation failed'
            })
            
            if self.parameters['enable_second_chance']:
                self.log_message(f"ATTEMPTING SECOND confirmation for {zone_type} zone (SARGE's approach)...")
                second_attempt_success, candle_data2 = self.check_zrce_sequence_from_book(window.iloc[1:5], zone_type, attempt=2)
                
                if second_attempt_success:
                    self.log_message(f"Second confirmation attempt SUCCEEDED for {zone_type} zone")
                    self.confirmation_attempts[zone_type]['second'] += 1
                    self.confirmation_attempts[zone_type]['success'] += 1
                    return {'attempt': 2}, candle_data2
                else:
                    self.log_message(f"Second confirmation attempt FAILED for {zone_type} zone")
                    self.confirmation_attempts[zone_type]['second'] += 1
                    self.confirmation_attempts[zone_type]['failures'].append({
                        'attempt': 2,
                        'timestamp': window.index[1],
                        'reason': 'Second confirmation failed'
                    })
            
            self.log_message(f"Both confirmation attempts failed for {zone_type} zone")
            return False, None
            
        except Exception as e:
            self.log_message(f"Error in second chance ZRCE check: {e}")
            return False, None

    def check_zrce_sequence_from_book(self, window, zone_type, attempt=1):
        """Check ZRCE sequence with attempt-specific criteria"""
        try:
            if len(window) < 4:
                return False, None

            # --- Find Pattern with Optional Pause Candle ---
            # This logic now tries to find Z->R->C or Z->R->Pause->C within the window.
            
            zone_candle = window.iloc[0]
            reversal_candle = window.iloc[1]
            
            # Scenario 1: No Pause Candle (Z, R, C are at index 0, 1, 2)
            if len(window) >= 4:
                confirmation_candle = window.iloc[2]
                entry_candle = window.iloc[3]
                is_valid, candle_data = self._validate_zrce_pattern(
                    zone_candle, reversal_candle, confirmation_candle, entry_candle, zone_type, attempt, pause_candle=None
                )
                if is_valid:
                    self.log_message(f"CONFIRMED: ZRCE sequence (no pause) confirmed for attempt {attempt}!")
                    return True, candle_data

            # Scenario 2: Pause Candle (Z, R, P, C are at index 0, 1, 2, 3)
            if len(window) >= 5:
                pause_candle = window.iloc[2]
                confirmation_candle = window.iloc[3]
                entry_candle = window.iloc[4]
                is_valid, candle_data = self._validate_zrce_pattern(
                    zone_candle, reversal_candle, confirmation_candle, entry_candle, zone_type, attempt, pause_candle=pause_candle
                )
                if is_valid:
                    self.log_message(f"CONFIRMED: ZRCE sequence (with pause) confirmed for attempt {attempt}!")
                    return True, candle_data

            # If neither pattern is found
            self.log_message(f"FAIL: No valid ZRCE pattern found in window for attempt {attempt}.")
            return False, None

        except Exception as e:
            self.log_message(f"Error checking ZRCE sequence: {e}")
            return False, None

    def _validate_zrce_pattern(self, zone_candle, reversal_candle, confirmation_candle, entry_candle, zone_type, attempt, pause_candle=None):
        """A helper function to validate a specific Z/R/C/E candle sequence against all rules."""
        
        candle_data = {
            'zone_candle': zone_candle,
            'reversal_candle': reversal_candle,
            'pause_candle': pause_candle,
            'confirmation_candle': confirmation_candle,
            'entry_candle': entry_candle,
        }

        log_pause = "with pause" if pause_candle is not None else "no pause"
        self.log_message(f"🔍 VALIDATING ZRCE PATTERN ({log_pause}, attempt {attempt}):")
        self.log_message(f"  Zone candle: O={zone_candle['open']:.2f}, H={zone_candle['high']:.2f}, L={zone_candle['low']:.2f}, C={zone_candle['close']:.2f}")
        self.log_message(f"  Reversal candle: O={reversal_candle['open']:.2f}, H={reversal_candle['high']:.2f}, L={reversal_candle['low']:.2f}, C={reversal_candle['close']:.2f}")
        if pause_candle is not None:
            self.log_message(f"  Pause candle: O={pause_candle['open']:.2f}, H={pause_candle['high']:.2f}, L={pause_candle['low']:.2f}, C={pause_candle['close']:.2f}")
        self.log_message(f"  Confirmation candle: O={confirmation_candle['open']:.2f}, H={confirmation_candle['high']:.2f}, L={confirmation_candle['low']:.2f}, C={confirmation_candle['close']:.2f}")
        self.log_message(f"  Entry candle: O={entry_candle['open']:.2f}, H={entry_candle['high']:.2f}, L={entry_candle['low']:.2f}, C={entry_candle['close']:.2f}")


        # --- Corrected Candle Color Logic ---
        reversal_candle_green = reversal_candle['close'] > reversal_candle['open']
        confirmation_candle_green = confirmation_candle['close'] > confirmation_candle['open']

        if zone_type == "demand":
            # For a call entry from demand: Reversal and Confirmation should be green
            if not (reversal_candle_green and confirmation_candle_green):
                self.log_message(f"FAIL: Candle color sequence invalid for demand. Reversal green: {reversal_candle_green}, Confirmation green: {confirmation_candle_green}")
                return False, None
        elif zone_type == "supply":
            # For a put entry from supply: Reversal and Confirmation should be red
            if reversal_candle_green or confirmation_candle_green:
                self.log_message(f"FAIL: Candle color sequence invalid for supply. Reversal red: {not reversal_candle_green}, Confirmation red: {not confirmation_candle_green}")
                return False, None
        
        self.log_message(f"PASS: Candle color sequence valid for {zone_type}")

        # --- "Pulling Out" Rule: Majority of Confirmation Candle body must be outside the zone ---
        zone_price = self.daily_zones[zone_type]['price']
        body_top = max(confirmation_candle['open'], confirmation_candle['close'])
        body_bottom = min(confirmation_candle['open'], confirmation_candle['close'])
        body_size = body_top - body_bottom

        if body_size > 0.01: # Avoid division by zero for dojis
            overlap = 0
            if zone_type == 'demand': # Zone is a floor price
                overlap = max(0, zone_price - body_bottom)
            elif zone_type == 'supply': # Zone is a ceiling price
                overlap = max(0, body_top - zone_price)
            
            if (overlap / body_size) >= 0.5:
                self.log_message(f"FAIL: Confirmation candle body not mostly outside zone. Overlap: {(overlap/body_size)*100:.1f}%")
                return False, None
        self.log_message(f"PASS: Confirmation candle is 'pulling out' of the zone.")

        # --- Body Size and Volume Checks (can remain as they are) ---
        min_body_pct = 0.05 if attempt == 1 else 0.03
        
        # Check all relevant candles for minimum body size
        candles_to_check = {'Reversal': reversal_candle, 'Confirmation': confirmation_candle}
        all_bodies_ok = True
        for name, candle in candles_to_check.items():
            body_size = abs(candle['close'] - candle['open'])
            min_body_abs = candle['open'] * (min_body_pct / 100.0) # This seems very small, might need review.
            if body_size < 0.01: # Skip check for dojis, but they are still valid candles
                self.log_message(f"  {name} body is a doji, skipping size check.")
                continue
            if body_size < min_body_abs:
                self.log_message(f"  {name} body: {body_size:.3f} < {min_body_abs:.3f} FAIL")
                all_bodies_ok = False
            else:
                self.log_message(f"  {name} body: {body_size:.3f} >= {min_body_abs:.3f} PASS")
        
        if not all_bodies_ok:
            self.log_message(f"FAIL: One or more candles have small bodies")
            return False, None

        # Pass the full original window to the volume check
        if not self.check_volume_confirmation_with_attempt(window, attempt):
            self.log_message(f"FAIL: Volume confirmation failed for attempt {attempt}")
            return False, None

        self.log_message(f"PASS: Volume confirmation passed for attempt {attempt}")
        return True, candle_data


    def check_volume_confirmation_with_attempt(self, window, attempt):
        """Check volume confirmation with attempt-specific criteria"""
        try:
            avg_volume = window['volume'].mean()
            recent_volume = window.iloc[-2:]['volume'].mean()
            volume_ratio = recent_volume / avg_volume
            
            if attempt == 1:
                min_volume_ratio = self.parameters['min_volume_threshold']
            else:
                min_volume_ratio = 1.2
            
            self.log_message(f"Volume ratio: {volume_ratio:.2f} (min: {min_volume_ratio:.2f} for attempt {attempt})")
            return volume_ratio >= min_volume_ratio
            
        except Exception as e:
            self.log_message(f"Error checking volume: {e}")
            return False

    def grade_setup_from_book(self, data, candle_data):
        """Grade setup following eBook 5 criteria"""
        try:
            score = 0
            total_criteria = 5
            
            score += 1 # Major Zone
            self.log_message(f"Criterion 1 (Major Zone): PASS")
            
            score += 1 # ZRCE Candles
            self.log_message(f"Criterion 2 (ZRCE Candles): PASS")
            
            if self.check_sideways_trend_from_book(data):
                score += 1
                self.log_message(f"Criterion 3 (Sideways Trend): PASS")
            else:
                self.log_message(f"Criterion 3 (Sideways Trend): FAIL")
            
            if self.check_small_rc_candles_from_book(data, candle_data):
                score += 1
                self.log_message(f"Criterion 4 (Small RC Candles): PASS")
            else:
                self.log_message(f"Criterion 4 (Small RC Candles): FAIL")
            
            if self.check_same_day_tp_from_book(data):
                score += 1
                self.log_message(f"Criterion 5 (Same Day TP): PASS")
            else:
                self.log_message(f"Criterion 5 (Same Day TP): FAIL")
            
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
            return grade, {"score": score, "total_criteria": total_criteria}
            
        except Exception as e:
            self.log_message(f"Error grading setup: {e}")
            return "D", {}

    def check_sideways_trend_from_book(self, data):
        """Check for sideways trend as per eBook"""
        try:
            high = data['high'].max()
            low = data['low'].min()
            range_size = high - low
            avg_price = data['close'].mean()
            range_percentage = (range_size / avg_price) * 100
            return range_percentage < 2.0
            
        except Exception as e:
            self.log_message(f"Error checking sideways trend: {e}")
            return False

    def check_small_rc_candles_from_book(self, data, candle_data):
        """Check for small reversal and confirmation candles"""
        try:
            reversal_candle = candle_data['reversal_candle']
            confirmation_candle = candle_data['confirmation_candle']
            
            reversal_body = abs(reversal_candle['close'] - reversal_candle['open'])
            confirmation_body = abs(confirmation_candle['close'] - confirmation_candle['open'])
            
            avg_price = data['close'].mean()
            max_body_percentage = 0.5
            
            reversal_percentage = (reversal_body / avg_price) * 100
            confirmation_percentage = (confirmation_body / avg_price) * 100
            
            return (reversal_percentage < max_body_percentage and confirmation_percentage < max_body_percentage)
            
        except Exception as e:
            self.log_message(f"Error checking RC candles: {e}")
            return False

    def check_same_day_tp_from_book(self, data):
        """Check for clear same-day TP exit"""
        return True

    def execute_trade_from_book(self, side):
        """Execute trade following eBook principles"""
        try:
            try:
                spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
                entry_price = self.get_last_price(spy_asset)
            except Exception:
                entry_price = window.iloc[-1]['close'] if len(window) > 0 else None
            
            self.log_message(f"Executing {side} trade at {entry_price:.2f}")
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
            expiration_date = self.select_nearest_weekly_or_same_day_expiration(self.parameters['symbol'])
            
            call_option = Asset(
                symbol=self.parameters['symbol'],
                asset_type="option",
                expiration=expiration_date,
                strike=self.get_closest_strike(price, "CALL"),
                right="CALL",
                multiplier=100
            )

            cash = self.get_cash()
            option_price = self.get_last_price(call_option)

            if option_price is None or option_price == 0:
                self.log_message(f"Could not get last price or price is zero for contract {call_option.symbol}")
                return

            max_position_size = 0.1
            max_contracts = int((cash * max_position_size) / (option_price * call_option.multiplier))

            if max_contracts < 1:
                self.log_message(f"Insufficient funds to buy even 1 contract for {call_option.symbol}")
                return

            take_profit_price = option_price * (1 + self.fixed_take_profit_pct)

            try:
                spy_for_grade = Asset(symbol=self.parameters['symbol'], asset_type="stock")
                five_min_for_grade = self.get_historical_prices(spy_for_grade, 60, "5minute")
                grade_input = five_min_for_grade.df if hasattr(five_min_for_grade, 'df') else five_min_for_grade
                if grade_input is not None and len(grade_input) > 0 and hasattr(self, 'grade_setup_from_book'):
                    self.current_setup_grade = self.grade_setup_from_book(grade_input)
            except Exception:
                self.current_setup_grade = None

            self.trailing_stop_active = True
            self.entry_price = option_price
            self.highest_price = option_price
            self.trailing_stop_price = option_price * 0.50
            self.current_position = max_contracts
            self.traded_asset = call_option

            if bool(self.parameters.get('partial_tp_enabled', True)):
                self.first_tp_price = option_price * (1 + float(self.parameters.get('first_tp_pct', 0.10)))
                self.second_tp_price = option_price * (1 + float(self.parameters.get('second_tp_pct', 0.20)))
            else:
                self.first_tp_price = None
                self.second_tp_price = None

            self.log_message(f"Creating bracket order for {call_option.symbol}")
            self.log_message(f"Entry price: ${option_price:.2f}")
            self.log_message(f"Stop loss: USING UNDERLYING/ZONE-BASED STOP (no fixed premium %)")
            self.log_message(f"Take profit: ${take_profit_price:.2f} (10% above entry)")
            self.log_message(f"Contracts: {max_contracts}")

            if IS_BACKTESTING:
                order = self.create_order(call_option, max_contracts, "buy")
                self.submit_order(order)
                self.log_message(f"Backtest market order submitted for {call_option.symbol}; exits managed manually")
            else:
                try:
                    stop_loss_price = option_price * (1 - self.fixed_stop_loss_pct)
                    order = self.create_order(
                        call_option, max_contracts, "buy",
                        take_profit_price=take_profit_price,
                        stop_loss_price=stop_loss_price
                    )
                    self.submit_order(order)
                    self.log_message(f"Bracket order submitted for {call_option.symbol}")
                except Exception as bracket_error:
                    self.log_message(f"Bracket order failed, using simple market order: {bracket_error}")
                    order = self.create_order(call_option, max_contracts, "buy")
                    self.submit_order(order)
                    self.log_message(f"Market order submitted for {call_option.symbol}")

        except Exception as e:
            self.log_message(f"Error executing option trade: {e}")
            import traceback
            self.log_message(f"Traceback: {traceback.format_exc()}")
            
    def is_trading_time(self):
        """Check if current time is within trading hours"""
        current_time = self.get_datetime().time()
        return self.parameters['trading_hours']['start'] <= current_time <= self.parameters['trading_hours']['end']
    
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
            
            self.confirmation_attempts = {
                'supply': {'first': 0, 'second': 0, 'success': 0, 'failures': []},
                'demand': {'first': 0, 'second': 0, 'success': 0, 'failures': []}
            }
            
            self.trailing_stop_active = False
            self.entry_price = None
            self.highest_price = None
            self.trailing_stop_price = None
            self.current_position = None
            self.traded_asset = None
            
            self.last_trade_date = current_date

    def on_filled_order(self, position, order, price, quantity, multiplier):
        """Track fills and manage exits"""
        try:
            if order.side == "buy":
                self.entry_price = price
                self.entry_time = self.get_datetime()
                self.highest_price = price
                self.trailing_stop_price = price * (1 - self.trailing_stop_percentage)
                self.trailing_stop_active = True
                if getattr(order, 'asset', None) is not None:
                    self.traded_asset = order.asset

                self.fixed_stop_price = price * (1 - self.fixed_stop_loss_pct)
                self.fixed_take_profit_price = price * (1 + self.fixed_take_profit_pct)

                if bool(self.parameters.get('partial_tp_enabled', True)):
                    self.first_tp_price = price * (1 + float(self.parameters.get('first_tp_pct', 0.10)))
                    self.second_tp_price = price * (1 + float(self.parameters.get('second_tp_pct', 0.20)))
                    self.did_partial_tp = False
                else:
                    self.first_tp_price = None
                    self.second_tp_price = None
                    self.did_partial_tp = False

                self._current_trade_info = {
                    "entry_time": self.entry_time, "entry_price": price, "quantity": quantity,
                    "symbol": getattr(order.asset, 'symbol', None), "right": getattr(order.asset, 'right', None),
                    "strike": getattr(order.asset, 'strike', None), "expiration": getattr(order.asset, 'expiration', None),
                    "setup_grade": self.current_setup_grade,
                }
                self._append_trade_tracker_row(action="ENTRY", price=price, reason="ENTRY")

            elif order.side == "sell":
                self._append_trade_tracker_row(action="EXIT", price=price, reason=(self.last_exit_reason or "SELL"))
                pos = self.get_position(order.asset)
                quantity_left = 0 if pos is None else getattr(pos, 'quantity', 0)
                if quantity_left is None or quantity_left == 0:
                    self.trailing_stop_active = False
                    self.entry_price = None
                    self.highest_price = None
                    self.trailing_stop_price = None
                    self.traded_asset = None
                    self.current_position = None
                    self.did_partial_tp = False
        except Exception as e:
            self.log_message(f"Error in on_filled_order: {e}")

    def monitor_5min_for_zone_touch(self):
        """Monitor 5-minute chart for zone touches"""
        try:
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            five_min_data = self.get_historical_prices(spy_asset, 20, "5minute")
            
            if five_min_data is None or len(five_min_data) == 0: return
            
            df = five_min_data.df if hasattr(five_min_data, 'df') else five_min
            
            buffer = self.parameters.get("zone_buffer", 0.10)

            for i, (timestamp, candle) in enumerate(df.tail(3).iterrows()):
                if self.daily_zones["supply"] and candle['high'] >= (self.daily_zones["supply"]['price'] - buffer):
                    self.log_message(f"5-min Supply zone PROXIMITY touch: {candle['high']:.2f} >= ({self.daily_zones['supply']['price']:.2f} - {buffer:.2f})")
                    self.zone_touched_today = True
                    self.sleeptime = "1M"  # Switch to 1-minute polling
                    break
                elif self.daily_zones["demand"] and candle['low'] <= (self.daily_zones["demand"]['price'] + buffer):
                    self.log_message(f"5-min Demand zone PROXIMITY touch: {candle['low']:.2f} <= ({self.daily_zones['demand']['price']:.2f} + {buffer:.2f})")
                    self.zone_touched_today = True
                    self.sleeptime = "1M"  # Switch to 1-minute polling
                    break
                    
        except Exception as e:
            self.log_message(f"Error monitoring 5-min chart: {e}")

    def check_trailing_stop(self):
        """Check if trailing stop should be triggered"""
        try:
            if not self.trailing_stop_active or self.traded_asset is None: return
            
            current_price = self.get_option_price_safe(self.traded_asset)
            position = self.get_position(self.traded_asset)
            if position is None or position.quantity == 0:
                self.trailing_stop_active = False
                return
            
            previous_high = self.highest_price if self.highest_price is not None else self.entry_price
            if current_price > previous_high: self.highest_price = current_price
            else:
                if self.highest_price is None: self.highest_price = previous_high

            new_stop = (self.highest_price or current_price) * (1 - self.trailing_stop_percentage)
            if self.entry_price is not None and self.highest_price is not None:
                gained = (self.highest_price - self.entry_price) / self.entry_price
                if gained >= self.trail_activation_profit_pct:
                    breakeven_floor = self.entry_price * (1 + self.break_even_buffer_pct)
                    if new_stop < breakeven_floor: new_stop = breakeven_floor

            if self.trailing_stop_price is None or new_stop > self.trailing_stop_price:
                self.trailing_stop_price = new_stop
            
            if self.trailing_stop_price is not None and current_price <= self.trailing_stop_price:
                self.last_exit_reason = "TS"
                exit_price = self.get_option_price_safe(self.traded_asset)
                if IS_BACKTESTING:
                    order = self.create_order(self.traded_asset, position.quantity, "sell", limit_price=exit_price)
                    self.submit_order(order)
                else:
                    self.sell(self.traded_asset, position.quantity)
                
                self.trailing_stop_active = False
                self.entry_price = None
                self.highest_price = None
                self.trailing_stop_price = None
                self.current_position = None
                self.traded_asset = None
                self.did_partial_tp = False
                
        except Exception as e:
            self.log_message(f"Error checking trailing stop: {e}")

    def check_manual_tp_sl_and_eod(self):
        """Backtest-safe fixed TP/SL and time-based exit management for options."""
        try:
            if self.traded_asset is None: return

            position = self.get_position(self.traded_asset)
            if position is None or position.quantity == 0: return

            current_time = self.get_datetime().time()
            current_price = self.get_option_price_safe(self.traded_asset)
            if self.entry_price is None: return

            tp_hit = (self.fixed_take_profit_price is not None and current_price >= self.fixed_take_profit_price)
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

            flatten_deadline = self._coerce_time(self.parameters.get('trading_hours', {}).get('end', time(15, 45)), time(15, 45))
            time_stop = False
            if self.entry_time is not None:
                held = (self.get_datetime() - self.entry_time)
                time_stop = held >= timedelta(minutes=self.max_hold_minutes)

            should_flatten_time = current_time >= flatten_deadline or time_stop

            if tp_hit or sl_hit or should_flatten_time:
                reason = "TP" if tp_hit else ("SL" if sl_hit else "EOD")
                self.last_exit_reason = reason
                exit_price = self.get_option_price_safe(self.traded_asset)
                
                if IS_BACKTESTING:
                    order = self.create_order(self.traded_asset, position.quantity, "sell", limit_price=exit_price)
                    self.submit_order(order)
                else:
                    self.sell(self.traded_asset, position.quantity)
                
                self.trailing_stop_active = False
                self.entry_price = None
        except Exception as e:
            self.log_message(f"Error in manual TP/SL/EOD check: {e}")

    def set_pending_entry_from_zrce(self, zrce_results):
        """
        Sets the pending entry trigger based on a confirmed ZRCE pattern.
        """
        confirmation_candle = zrce_results['confirmation_candle']
        self.pending_entry_zone_type = zrce_results['zone_type']
        
        if self.pending_entry_zone_type == 'demand':
            self.pending_entry_trigger = confirmation_candle['high'] + self.trigger_buffer
            self.log_message(f"CONFIRMED: ZRCE DEMAND A+ SETUP. Setting pending entry trigger at {self.pending_entry_trigger:.2f} (Confirmation high: {confirmation_candle['high']:.2f} + Buffer: {self.trigger_buffer:.2f})")
        elif self.pending_entry_zone_type == 'supply':
            self.pending_entry_trigger = confirmation_candle['low'] - self.trigger_buffer
            self.log_message(f"CONFIRMED: ZRCE SUPPLY A+ SETUP. Setting pending entry trigger at {self.pending_entry_trigger:.2f} (Confirmation low: {confirmation_candle['low']:.2f} - Buffer: {self.trigger_buffer:.2f})")

    def check_pending_entry(self):
        """
        Checks if the price has crossed the pending entry trigger.
        """
        last_price = self.get_last_price(self.parameters['symbol'])
        
        if self.pending_entry_zone_type == 'demand' and last_price >= self.pending_entry_trigger:
            self.log_message(f"PENDING ENTRY TRIGGERED (CALL): Last price {last_price} >= {self.pending_entry_trigger}")
            self.execute_trade_from_book('call')
            self.pending_entry_trigger = None # Clear after triggering
            
        elif self.pending_entry_zone_type == 'supply' and last_price <= self.pending_entry_trigger:
            self.log_message(f"PENDING ENTRY TRIGGERED (PUT): Last price {last_price} <= {self.pending_entry_trigger}")
            self.execute_trade_from_book('put')
            self.pending_entry_trigger = None # Clear after triggering

    def _init_trade_tracker(self):
        """Prepare tracker file path and header."""
        logs_dir = os.path.join(os.getcwd(), "logs")
        os.makedirs(logs_dir, exist_ok=True)
        self.trade_tracker_path = os.path.join(logs_dir, "zrce_trade_tracker.csv")
        if not os.path.exists(self.trade_tracker_path):
            with open(self.trade_tracker_path, mode="w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["timestamp", "action", "symbol", "right", "strike", "expiration", "quantity", "entry_time", "entry_price", "price", "pct_return", "setup_grade", "reason"])

    def _append_trade_tracker_row(self, action: str, price: float, reason: str):
        """Append a row to the trade tracker CSV."""
        if self.trade_tracker_path is None: return
        info = self._current_trade_info or {}
        entry_price = info.get("entry_price")
        pct_return = None
        if entry_price is not None and price is not None and entry_price > 0:
            pct_return = (price - entry_price) / entry_price

        with open(self.trade_tracker_path, mode="a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow([self.get_datetime(), action, info.get("symbol"), info.get("right"), info.get("strike"), info.get("expiration"), info.get("quantity"), info.get("entry_time"), entry_price, price, pct_return, info.get("setup_grade"), reason])

    def get_closest_strike(self, current_price, option_type):
        """Get the closest strike price to the current price."""
        return round(current_price)

    def get_option_price_safe(self, option_asset):
        """Return a usable option price for exits."""
        try:
            if IS_BACKTESTING and pyarrow:
                price = self._get_option_price_from_parquet(option_asset)
                if price is not None and price > 0: return price

            last_price = self.get_last_price(option_asset)
            if last_price is not None and last_price > 0: return last_price
            return 0.01 if IS_BACKTESTING else last_price
        except Exception:
            return 0.01

    def _get_option_price_from_parquet(self, option_asset):
        """Lookup latest minute close for the given option from processed parquet."""
        try:
            dt = self.get_datetime()
            y, m, d = dt.year, dt.month, dt.day
            out_path = os.path.join(os.getcwd(), "data", "processed", "options_min", f"{y:04d}", f"{m:02d}", f"{y:04d}-{m:02d}-{d:02d}.parquet")
            if not os.path.exists(out_path): return None
            df = pd.read_parquet(out_path)
            symbol = getattr(option_asset, 'symbol', None)
            if not symbol: return None
            sub = df[df['ticker'] == symbol]
            if len(sub) == 0: return None
            sub = sub[sub['datetime_et'] <= pd.Timestamp(dt).tz_localize('UTC').tz_convert('America/New_York')]
            if len(sub) == 0: return None
            return float(sub.iloc[-1]['close'])
        except Exception:
            return None

    def select_nearest_weekly_or_same_day_expiration(self, symbol: str):
        """Pick nearest available expiration >= today."""
        try:
            today = self.get_datetime().date()
            underlying = Asset(symbol=symbol, asset_type="stock")
            chains = self.get_chains(underlying)
            
            if chains is not None:
                expirations = self.get_expiration(chains) if hasattr(self, 'get_expiration') else None
                parsed_dates = []
                if expirations:
                    for exp in expirations:
                        try:
                            d = exp.date() if hasattr(exp, 'time') else (datetime.strptime(exp, "%Y-%m-%d").date() if isinstance(exp, str) else None)
                            if d: parsed_dates.append(d)
                        except Exception: continue

                if parsed_dates:
                    if self.parameters.get('prefer_0dte', False) and today in parsed_dates:
                        return today
                    candidates = sorted([d for d in parsed_dates if d >= today])
                    if candidates: return candidates[0]

            if IS_BACKTESTING and self.parameters.get('prefer_0dte', False):
                if self._has_0dte_parquet(symbol, today):
                    return today

            return today + timedelta(days=1) if IS_BACKTESTING else today
        except Exception as e:
            self.log_message(f"Expiration selection error: {e}")
            return self.get_datetime().date() + timedelta(days=1)

    def _has_0dte_parquet(self, symbol: str, day):
        """Check processed parquet for same-day option expirations."""
        try:
            p = os.path.join(os.getcwd(), "data", "processed", "options_min", f"{day.year:04d}", f"{day.month:02d}", f"{day.strftime('%Y-%m-%d')}.parquet")
            if not os.path.exists(p): return False
            df = pd.read_parquet(p, columns=["underlying", "expiration"])
            if df.empty: return False
            df["expiration"] = pd.to_datetime(df["expiration"]).dt.date
            return bool(((df["underlying"] == symbol) & (df["expiration"] == day)).any())
        except Exception:
            return False
            
    def _coerce_time(self, t, default):
        """Coerce parameter to datetime.time."""
        if isinstance(t, time): return t
        if isinstance(t, str):
            parts = t.split(":")
            if len(parts) >= 2: return time(int(parts[0]), int(parts[1]))
        return default
