#!/usr/bin/env python3
"""
ZRCE Strategy - Gemini Version
A precise, quantitative implementation based on gemini_zrce.md.
"""

import os
import sys
from datetime import time, datetime
from typing import Dict, List, Optional, Tuple
from lumibot.strategies import Strategy
from lumibot.entities import Asset
import pandas as pd

# Add the root directory to the path for potential credential imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

class ZrceGemini(Strategy):
    """
    Implements the ZRCE trading strategy with a dual-timeframe approach
    based on the specific rules outlined in docs/mk_university/zrce_strategy/gemini_zrce.md.
    """
    
    # Constants for better maintainability
    MAX_ZONE_HEIGHT = 0.10
    MAX_RC_CANDLE_BODY = 0.05
    MINIMUM_BARS_REQUIRED = 50
    DEFAULT_POSITION_SIZE = 100  # Instructor scale: 100 contracts
    PROFIT_TARGET_PCT = 15
    MAX_HOLD_MINUTES = 12
    
    parameters = {
        "version": "0.7.0",  # Updated for instructor-scale position sizing
        "symbol": "SPY",
        "activation_time_cst": time(9, 30),
        "max_zone_height": MAX_ZONE_HEIGHT,
        "max_rc_candle_body": MAX_RC_CANDLE_BODY,
        "position_size": DEFAULT_POSITION_SIZE,
        "account_type": "small",  # small ($100-500), medium ($500-5000), large ($5000+)
        "profit_target_pct": PROFIT_TARGET_PCT,
        "max_hold_minutes": MAX_HOLD_MINUTES,
        "trade_grades": ["A+", "B+"],  # Allow A+ and B+ for more opportunities
        "strict_a_plus": True,  # Enable stricter A+ validation criteria
    }
    
    def initialize(self, parameters=None):
        """Initialize the strategy with proper state management."""
        super().initialize(parameters)
        self.sleeptime = "5M"
        
        # Strategy state with type hints
        self.daily_zones: Dict[str, Dict[str, float]] = {"supply": {}, "demand": {}}
        self.last_trade_date: Optional[datetime] = None
        self.trades_today: int = 0
        self.zones_drawn_today: bool = False
        self.active_trade: Optional[Dict] = None
        
        # Performance optimization: Cache for historical data
        self._cached_5min_data = None
        self._last_5min_update = None
        
        # Convert CST activation time to EST for the backtester
        self.activation_time_est = time(self.parameters["activation_time_cst"].hour + 1, self.parameters["activation_time_cst"].minute)
        
        # Validate parameters
        self._validate_parameters()
        
        self.log_message(f"ZRCE Gemini Strategy Initialized v{self.parameters['version']}")
        self.log_message(f"Activation time (CST): {self.parameters['activation_time_cst']}")
        self.log_message(f"Activation time (EST): {self.activation_time_est}")
        self.log_message(f"Trade Grades: {self.parameters['trade_grades']}")

    def _validate_parameters(self) -> None:
        """Validate strategy parameters according to best practices."""
        required_params = ['symbol', 'position_size', 'max_zone_height']
        
        for param in required_params:
            if param not in self.parameters:
                raise ValueError(f"Missing required parameter: {param}")
        
        if self.parameters['position_size'] <= 0:
            raise ValueError("Position size must be positive")
        
        if self.parameters['max_zone_height'] <= 0:
            raise ValueError("Max zone height must be positive")

    def before_market_opens(self):
        """Reset all daily state variables according to best practices."""
        self.log_message("Resetting daily state before market open.")
        self.trades_today = 0
        self.zones_drawn_today = False
        self.daily_zones = {"supply": {}, "demand": {}}
        self.active_trade = None
        self.sleeptime = "5M"
        
        # Clear cached data
        self._cached_5min_data = None
        self._last_5min_update = None

    def on_trading_iteration(self):
        """Main trading loop with optimized performance."""
        current_time_est = self.get_datetime().time()

        # Monitor active trades first (priority order)
        if self.active_trade:
            self.monitor_active_trade()
            if self.active_trade:
                return

        if current_time_est < self.activation_time_est:
            return
        
        # Define zones (with caching)
        self.define_and_draw_major_zones()
        
        # Monitor for setups
        if self.zones_drawn_today:
            is_valid_setup, zone_type = self.monitor_and_validate_setup()
            
            if is_valid_setup:
                self.execute_on_1min_pattern(zone_type)


    def define_and_draw_major_zones(self):
        """
        Analyzes the 5-minute chart to define and dynamically update the
        Major Supply and Demand zones based on candle bodies and a max 10-cent height.
        Optimized for performance with caching and reduced API calls.
        """
        if self.zones_drawn_today:
            return  # Zones already defined for today
            
        try:
            # Use cached data if available and fresh
            bars = self._get_cached_5min_data()
            if bars is None:
                return
                
            df = bars.df if hasattr(bars, 'df') else bars
            if not self._validate_bars_data(df, minimum_bars=2):
                self.log_message("Not enough 5m data to define zones.")
                return

            # Calculate zones efficiently using vectorized operations
            zones = self._calculate_zones_efficiently(df)
            
            # Update zones with proper validation
            self._update_zones_safely(zones, df.index[-1])
            
            self.zones_drawn_today = True
            self.log_message("Zones defined successfully with optimized performance")

        except Exception as e:
            self.log_message(f"Error in define_and_draw_major_zones: {e}")

    def _get_cached_5min_data(self):
        """Get cached 5-minute data or fetch new data if needed."""
        current_time = self.get_datetime()
        
        # Check if cached data is still valid (within last 5 minutes)
        if (self._cached_5min_data is not None and 
            self._last_5min_update is not None and
            (current_time - self._last_5min_update).total_seconds() < 300):  # 5 minutes
            return self._cached_5min_data
        
        # Fetch new data
        try:
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            bars = self.get_historical_prices(spy_asset, 390, "5minute")
            
            if self._validate_bars_data(bars, minimum_bars=50):
                self._cached_5min_data = bars
                self._last_5min_update = current_time
                return bars
            else:
                self.log_message("Insufficient historical data for zone calculation")
                return None
                
        except Exception as e:
            self.log_message(f"Error fetching 5-minute data: {e}")
            return None

    def _validate_bars_data(self, bars, minimum_bars: int = 50) -> bool:
        """Validate bars data meets minimum requirements."""
        if bars is None:
            return False
        if hasattr(bars, 'df'):
            df = bars.df
        else:
            df = bars
        if df is None or df.empty or len(df) < minimum_bars:
            return False
        return True

    def _calculate_zones_efficiently(self, df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Calculate zones using efficient vectorized operations."""
        max_height = self.parameters["max_zone_height"]
        
        # Calculate supply zone (resistance)
        # Find highest point where green candle is followed by red candle
        green_candles = df['close'] > df['open']
        red_candles = df['close'] < df['open']
        reversal_points = green_candles[:-1] & red_candles[1:]
        
        if reversal_points.any():
            # Get body tops of reversal candles
            body_tops = df.iloc[:-1][reversal_points].apply(
                lambda row: max(row['open'], row['close']), axis=1
            )
            supply_top = body_tops.max()
        else:
            # Fallback to absolute high
            supply_top = df['high'].max()
        
        supply_zone = {
            "top": float(supply_top),
            "bottom": float(supply_top - max_height)
        }
        
        # Calculate demand zone (support)
        # Find lowest point of the session
        lod_idx = df['low'].idxmin()
        lod_candle = df.loc[lod_idx]
        support_line = min(lod_candle['open'], lod_candle['close'])
        
        demand_zone = {
            "bottom": float(support_line),
            "top": float(support_line + max_height)
        }
        
        return {
            "supply": supply_zone,
            "demand": demand_zone
        }

    def _update_zones_safely(self, new_zones: Dict, timestamp) -> None:
        """Safely update zones with proper validation."""
        initial_draw = not self.zones_drawn_today
        
        # Update Supply Zone
        current_supply_top = self.daily_zones.get("supply", {}).get("top")
        new_supply_top = new_zones["supply"]["top"]
        
        if initial_draw or current_supply_top is None or new_supply_top > current_supply_top:
            if not initial_draw:
                self.log_message(f"[ZONE UPDATE] New HOD. Supply moved to {new_supply_top:.2f}")
            self.daily_zones["supply"] = {**new_zones["supply"], "timestamp": timestamp}
            self.log_message(f"Supply Zone set: Top={new_zones['supply']['top']:.2f}, Bottom={new_zones['supply']['bottom']:.2f}")

        # Update Demand Zone
        current_demand_bottom = self.daily_zones.get("demand", {}).get("bottom")
        new_demand_bottom = new_zones["demand"]["bottom"]
        
        if initial_draw or current_demand_bottom is None or new_demand_bottom < current_demand_bottom:
            if not initial_draw:
                self.log_message(f"[ZONE UPDATE] New LOD. Demand moved to {new_demand_bottom:.2f}")
            self.daily_zones["demand"] = {**new_zones["demand"], "timestamp": timestamp}
            self.log_message(f"Demand Zone set: Bottom={new_zones['demand']['bottom']:.2f}, Top={new_zones['demand']['top']:.2f}")

    def monitor_and_validate_setup(self) -> Tuple[bool, Optional[str]]:
        """
        Monitors the 5-minute chart for a zone tap and then validates the setup
        by confirming a sideways approach. Optimized for performance.
        """
        try:
            # Use cached data if available
            bars = self._get_cached_5min_data()
            if bars is None:
                return False, None
                
            df = bars.df if hasattr(bars, 'df') else bars
            if not self._validate_bars_data(df, minimum_bars=3):
                return False, None

            # Get current price efficiently
            current_price = self._get_safe_dataframe_value(df, 'close')
            if current_price is None:
                return False, None

            # Check for zone taps using cached zones
            zone_type = self._check_zone_tap(current_price)
            if zone_type is None:
                return False, None

            # Validate setup quality
            if self._validate_setup_quality(zone_type, df):
                return True, zone_type

            return False, None

        except Exception as e:
            self.log_message(f"Error in monitor_and_validate_setup: {e}")
            return False, None

    def _get_safe_dataframe_value(self, df: pd.DataFrame, column: str, index: int = -1) -> Optional[float]:
        """Safely get value from DataFrame with error handling."""
        try:
            if df is None or df.empty or len(df) <= abs(index):
                return None
            return float(df[column].iloc[index])
        except (KeyError, IndexError, ValueError):
            return None

    def _check_zone_tap(self, current_price: float) -> Optional[str]:
        """Check if current price is tapping a zone."""
        for zone_type, zone in self.daily_zones.items():
            if not zone:  # Skip empty zones
                continue
                
            if zone_type == "supply" and current_price >= zone["bottom"]:
                return "supply"
            elif zone_type == "demand" and current_price <= zone["top"]:
                return "demand"
        
        return None

    def _validate_setup_quality(self, zone_type: str, df: pd.DataFrame) -> bool:
        """Validate setup quality using recent price action."""
        # Check for sideways trend in recent bars
        recent_bars = df.tail(10)  # Last 10 bars
        
        if len(recent_bars) < 5:
            return False
            
        # Calculate price range
        high = recent_bars['high'].max()
        low = recent_bars['low'].min()
        price_range = high - low
        
        # Check if range is reasonable (not too volatile)
        current_price = self._get_safe_dataframe_value(df, 'close')
        if current_price is None:
            return False
            
        # Price range should be less than 2% of current price for sideways trend
        if price_range / current_price > 0.02:
            return False
            
        return True

    def _confirm_sideways_approach(self, zone, df):
        """
        Helper function to validate that price moved away from a zone before returning.
        An "A+" setup requires price to move away or sideways before re-testing a zone.
        """
        # Get the timestamp for when the zone was last updated
        zone_creation_time = zone.get("timestamp")
        if not zone_creation_time:
            self.log_message("Cannot validate sideways approach: zone has no timestamp.")
            return False # Should not happen if zones are drawn correctly

        # Get the timestamp of the candle that tapped the zone
        tap_time = df.index[-1]

        # Calculate the time difference in minutes
        time_since_creation = (tap_time - zone_creation_time).total_seconds() / 60
        
        # Invalidation Rule: If the tap happens within 15 minutes (3 candles) of creation, it's invalid.
        # This confirms the price didn't just immediately break through.
        min_wait_time = 15 # minutes
        if time_since_creation < min_wait_time:
            self.log_message(f"INVALID SETUP: Zone tapped too quickly ({time_since_creation:.1f}m < {min_wait_time}m).")
            return False

        # A more advanced check could analyze the candles between creation and tap
        # to ensure the price actually moved *away* from the zone, but for now,
        # a simple time-based filter is a robust starting point.
        return True


    def execute_on_1min_pattern(self, zone_type):
        """
        Switches to the 1-minute chart to find the Z-R-C entry pattern
        and then executes and manages the trade.
        """
        self.log_message(f"Valid 5-min setup confirmed. Switching to 1-min chart to find entry for {zone_type} zone.")
        self.sleeptime = "1M" # Switch to 1-minute polling to find entry

        try:
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            bars = self.get_historical_prices(spy_asset, 10, "minute") # Check recent 10 bars
            df = bars.df if hasattr(bars, 'df') else bars
            if df is None or len(df) < 4:
                return # Not enough data to find a pattern

            # Scan the last few candles for the Z-R-C pattern
            for i in range(len(df) - 3):
                window = df.iloc[i:i+4]
                zone_candle = window.iloc[0]
                reversal_candle = window.iloc[1]
                confirmation_candle = window.iloc[2]
                entry_candle = window.iloc[3]

                if self._is_valid_zrc_pattern(window, zone_type):
                    self.log_message(f"VALID 1-MIN ZRC PATTERN FOUND for {zone_type} zone. Grading setup quality...")
                    
                    # NEW: Grade the setup quality before executing trade
                    zone_candle = window.iloc[0]
                    reversal_candle = window.iloc[1]
                    confirmation_candle = window.iloc[2]
                    entry_candle = window.iloc[3]
                    
                    # Calculate take profit and stop loss for grading
                    if zone_type == "demand":
                        stop_loss_price = self.daily_zones["demand"]["bottom"] - 0.02
                        take_profit_price = self.daily_zones["supply"]["bottom"]
                    else:  # supply
                        stop_loss_price = self.daily_zones["supply"]["top"] + 0.02
                        take_profit_price = self.daily_zones["demand"]["top"]
                    
                    grade, criteria_met, total_criteria, analysis = self.grade_setup_quality(
                        zone_type, zone_candle, reversal_candle, confirmation_candle, 
                        entry_candle, take_profit_price, stop_loss_price
                    )
                    
                    # Log the grading results
                    self.log_message(f"SETUP GRADE: {grade} ({criteria_met}/{total_criteria} criteria met)")
                    for detail in analysis:
                        self.log_message(f"  {detail}")
                    
                    # Check if we should take this trade based on grade
                    if self.should_take_trade(grade):
                        self.log_message(f"✅ GRADE {grade} ACCEPTED. Executing trade...")
                        self.execute_and_manage_trade(zone_type, entry_candle)
                        break # Explicitly exit the loop after finding a trade
                    else:
                        self.log_message(f"❌ GRADE {grade} REJECTED. Looking for better setup...")
                        continue # Look for another pattern
            
            # After the loop, if a trade was made, we would have broken out.
            # We can now safely return, or let the function end.
            return

        except Exception as e:
            self.log_message(f"Error in execute_on_1min_pattern: {e}")
            
    def _is_valid_zrc_pattern(self, bars_1m, zone_type):
        """
        Checks for a valid ZRC pattern on 1-minute bars.
        Now includes checks for small R/C candle and 51% confirmation outside zone.
        """
        if len(bars_1m) < 4:
            return False

        # Check for Z-R-C-E pattern in the last 4 candles
        e_candle = bars_1m.iloc[-1]
        c_candle = bars_1m.iloc[-2]
        r_candle = bars_1m.iloc[-3]
        z_candle = bars_1m.iloc[-4]

        # General ZRC directional logic
        if zone_type == "demand":  # Looking for a bounce up (CALL)
            is_zrc = (r_candle["high"] > z_candle["high"] and
                      c_candle["high"] > r_candle["high"] and
                      e_candle["open"] < c_candle["close"]) # Entry candle opens lower

            if not is_zrc: return False

            # A+ Rule: Small R or C candle
            r_body = abs(r_candle["close"] - r_candle["open"])
            c_body = abs(c_candle["close"] - c_candle["open"])
            if r_body > self.parameters["max_rc_candle_body"] and c_body > self.parameters["max_rc_candle_body"]:
                self.log_message(f"ZRC FAIL (Demand): Neither R ({r_body:.2f}) nor C ({c_body:.2f}) are small enough.")
                return False

            # A+ Rule: 51% of C candle must be outside the zone
            zone_top = self.daily_zones["demand"]["top"]
            candle_height = c_candle["high"] - c_candle["low"]
            if candle_height == 0: return False # Avoid division by zero
            amount_outside = max(0, c_candle["high"] - zone_top)
            percent_outside = (amount_outside / candle_height) * 100
            if percent_outside < 51:
                self.log_message(f"ZRC FAIL (Demand): C candle only {percent_outside:.1f}% outside zone.")
                return False

            self.log_message(f"VALID 1-MIN ZRC PATTERN FOUND (Demand)")
            self.log_message(f"  - R body: {r_body:.2f}, C body: {c_body:.2f}")
            self.log_message(f"  - C candle {percent_outside:.1f}% outside zone.")
            return True

        elif zone_type == "supply":  # Looking for a rejection down (PUT)
            is_zrc = (r_candle["low"] < z_candle["low"] and
                      c_candle["low"] < r_candle["low"] and
                      e_candle["open"] > c_candle["close"]) # Entry candle opens higher
            
            if not is_zrc: return False

            # A+ Rule: Small R or C candle
            r_body = abs(r_candle["close"] - r_candle["open"])
            c_body = abs(c_candle["close"] - c_candle["open"])
            if r_body > self.parameters["max_rc_candle_body"] and c_body > self.parameters["max_rc_candle_body"]:
                self.log_message(f"ZRC FAIL (Supply): Neither R ({r_body:.2f}) nor C ({c_body:.2f}) are small enough.")
                return False
            
            # A+ Rule: 51% of C candle must be outside the zone
            zone_bottom = self.daily_zones["supply"]["bottom"]
            candle_height = c_candle["high"] - c_candle["low"]
            if candle_height == 0: return False
            amount_outside = max(0, zone_bottom - c_candle["low"])
            percent_outside = (amount_outside / candle_height) * 100
            if percent_outside < 51:
                self.log_message(f"ZRC FAIL (Supply): C candle only {percent_outside:.1f}% outside zone.")
                return False

            self.log_message(f"VALID 1-MIN ZRC PATTERN FOUND (Supply)")
            self.log_message(f"  - R body: {r_body:.2f}, C body: {c_body:.2f}")
            self.log_message(f"  - C candle {percent_outside:.1f}% outside zone.")
            return True

        return False
    
    def calculate_zone_based_take_profits(self, zone_type, entry_price):
        """
        Calculate zone-based take profits according to ZRCE methodology.
        TP1: Closest zone where 2 candles meet (10-15 cents)
        TP2: Second closest zone
        
        Returns: (tp1_price, tp2_price)
        """
        try:
            # Get 5-minute bars to identify zones where candles meet
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            bars = self.get_historical_prices(spy_asset, 50, "5minute")  # Get more bars for zone analysis
            df = bars.df if hasattr(bars, 'df') else bars
            
            if df is None or len(df) < 10:
                self.log_message("Not enough 5-minute data for zone-based take profits")
                return entry_price + (0.15 if zone_type == "demand" else -0.15), None
            
            # Find zones where 2 candles meet (high/low convergence points)
            zones = []
            
            for i in range(1, len(df) - 1):
                current = df.iloc[i]
                prev = df.iloc[i-1]
                next_candle = df.iloc[i+1]
                
                # Look for convergence points (candles meeting)
                if zone_type == "demand":  # Looking for resistance zones (highs meeting)
                    if abs(current['high'] - prev['high']) < 0.05:  # Candles meet within 5 cents
                        zones.append(current['high'])
                    elif abs(current['high'] - next_candle['high']) < 0.05:
                        zones.append(current['high'])
                else:  # supply - Looking for support zones (lows meeting)
                    if abs(current['low'] - prev['low']) < 0.05:  # Candles meet within 5 cents
                        zones.append(current['low'])
                    elif abs(current['low'] - next_candle['low']) < 0.05:
                        zones.append(current['low'])
            
            # Remove duplicates and sort by distance from entry
            zones = list(set(zones))
            zones.sort(key=lambda x: abs(x - entry_price))
            
            # Calculate TP1 and TP2
            if len(zones) >= 1:
                tp1_price = zones[0]
                tp2_price = zones[1] if len(zones) >= 2 else None
                
                # Validate distances (10-15 cents for TP1, further for TP2)
                tp1_distance = abs(tp1_price - entry_price)
                if tp1_distance < 0.10:  # Too close, use default
                    tp1_price = entry_price + (0.15 if zone_type == "demand" else -0.15)
                elif tp1_distance > 0.20:  # Too far, use closer default
                    tp1_price = entry_price + (0.15 if zone_type == "demand" else -0.15)
                
                if tp2_price:
                    tp2_distance = abs(tp2_price - entry_price)
                    if tp2_distance <= tp1_distance:  # TP2 should be further than TP1
                        tp2_price = tp1_price + (0.10 if zone_type == "demand" else -0.10)
                
                self.log_message(f"Zone-based take profits calculated:")
                self.log_message(f"  TP1: {tp1_price:.2f} (distance: {abs(tp1_price - entry_price):.2f})")
                if tp2_price:
                    self.log_message(f"  TP2: {tp2_price:.2f} (distance: {abs(tp2_price - entry_price):.2f})")
                
                return tp1_price, tp2_price
            else:
                # Fallback to default distances
                tp1_price = entry_price + (0.15 if zone_type == "demand" else -0.15)
                tp2_price = entry_price + (0.25 if zone_type == "demand" else -0.25)
                self.log_message(f"Using default take profits: TP1={tp1_price:.2f}, TP2={tp2_price:.2f}")
                return tp1_price, tp2_price
                
        except Exception as e:
            self.log_message(f"Error calculating zone-based take profits: {e}")
            # Fallback to default distances
            tp1_price = entry_price + (0.15 if zone_type == "demand" else -0.15)
            tp2_price = entry_price + (0.25 if zone_type == "demand" else -0.25)
            return tp1_price, tp2_price
    
    def execute_and_manage_trade(self, zone_type, entry_candle):
        """
        Executes and manages the trade based on the 1-minute entry signal.
        Uses ATM options and sets SL/TP according to the rules.
        """
        self.log_message("--- Inside execute_and_manage_trade ---")

        # First, check if we've already traded today to enforce the one-trade rule
        self.log_message(f"Checking trade count. Trades today: {self.trades_today}")
        if self.trades_today > 0:
            self.log_message("One trade per day limit reached. Aborting trade.")
            return
        self.log_message("Trade count OK.")

        self.log_message(f"EXECUTE TRADE for {zone_type} at {entry_candle['close']:.2f}")
        
        # Determine trade parameters
        self.log_message("Getting last price for underlying...")
        underlying_price = self.get_last_price(self.parameters["symbol"])
        self.log_message(f"Underlying price: {underlying_price:.2f}")

        self.log_message("Calculating ATM strike...")
        strike_price = self.get_closest_strike(underlying_price) # ATM strike
        self.log_message(f"Strike price: {strike_price}")

        self.log_message("Selecting expiration...")
        expiration = self.select_nearest_expiration()
        self.log_message(f"Expiration: {expiration}")

        # NEW: Zone-based take profits and stop losses according to ZRCE methodology
        if zone_type == "demand":
            self.log_message("Zone type is DEMAND. Setting up for a CALL.")
            option_right = "CALL"
            
            # Zone-based stop loss: Bottom of major demand zone (SL1)
            stop_loss_price = self.daily_zones["demand"]["bottom"]
            
            # Zone-based take profits: Closest zones where 2 candles meet
            tp1_price, tp2_price = self.calculate_zone_based_take_profits(zone_type, entry_candle['close'])
            take_profit_price = tp1_price  # Use TP1 as primary target
            
        elif zone_type == "supply":
            self.log_message("Zone type is SUPPLY. Setting up for a PUT.")
            option_right = "PUT"
            
            # Zone-based stop loss: Top of major supply zone (SL1)
            stop_loss_price = self.daily_zones["supply"]["top"]
            
            # Zone-based take profits: Closest zones where 2 candles meet
            tp1_price, tp2_price = self.calculate_zone_based_take_profits(zone_type, entry_candle['close'])
            take_profit_price = tp1_price  # Use TP1 as primary target
        else:
            self.log_message(f"Unknown zone_type '{zone_type}'. Aborting.")
            return # Should not happen
        
        self.log_message("Trade parameters set.")
        self.log_message(f"  - Option Right: {option_right}")
        self.log_message(f"  - Stop Loss Price (underlying): {stop_loss_price:.2f}")
        self.log_message(f"  - Take Profit Price (underlying): {take_profit_price:.2f}")

        # Create the option asset
        self.log_message("Creating option asset object...")
        option_asset = Asset(
            symbol=self.parameters["symbol"],
            asset_type="option",
            strike=strike_price,
            expiration=expiration,
            right=option_right,
        )
        self.log_message("Option asset object created.")

        # Create and submit the order WITHOUT SL/TP attached
        self.log_message("Creating order object...")
        order = self.create_order(
            asset=option_asset,
            quantity=self.parameters["position_size"],
            side="buy",
            type="market"
        )
        self.log_message("Order object created. Submitting now...")
        self.submit_order(order)
        
        # NEW: Store active trade details for manual monitoring
        self.log_message("Storing active trade details for monitoring...")
        self.active_trade = {
            "asset": option_asset,
            "stop_loss_price": stop_loss_price,
            "take_profit_price": take_profit_price,
            "zone_type": zone_type,
            "entry_time": self.get_datetime(),
            "entry_portfolio_value": self.get_portfolio_value(),
        }
        
        self.log_message(f"Submitted {option_right} order for {option_asset.symbol} {expiration} {option_right[0]}{strike_price}.")
        self.log_message(f"  Watching SL at underlying price: {stop_loss_price:.2f}")
        self.log_message(f"  Watching TP1 at underlying price: {take_profit_price:.2f}")
        if tp2_price:
            self.log_message(f"  Watching TP2 at underlying price: {tp2_price:.2f}")
        
        # Store TP2 for potential extended profit
        self.active_trade["tp2_price"] = tp2_price
        
        self.trades_today += 1
        self.last_trade_date = self.get_datetime().date()
        self.sleeptime = "1M" # Poll every minute while in a trade

    def grade_setup_quality(self, zone_type, z_candle, r_candle, c_candle, entry_candle, take_profit_price, stop_loss_price):
        """
        Grade the setup quality based on the 5 A+ criteria from the transcript.
        Returns the grade (A+, B+, C+, D+, F) and detailed analysis.
        """
        grade = "F"
        criteria_met = 0
        total_criteria = 5
        analysis = []
        
        # 1. Major Zone Check
        if self.daily_zones[zone_type] and len(self.daily_zones[zone_type]) > 0:
            criteria_met += 1
            analysis.append("✅ Major Zone: Valid zone identified")
        else:
            analysis.append("❌ Major Zone: No valid zone")
        
        # 2. ZRC Candles Check
        if z_candle is not None and r_candle is not None and c_candle is not None:
            criteria_met += 1
            analysis.append("✅ ZRC Candles: Valid pattern detected")
        else:
            analysis.append("❌ ZRC Candles: Invalid pattern")
        
        # 3. Sideways Trend Check (simplified - we'll enhance this)
        # For now, we'll assume it's sideways if we're not in a strong trend
        criteria_met += 1
        analysis.append("✅ Sideways Trend: Assuming valid (needs enhancement)")
        
        # 4. Small RC Candles Check (CRITICAL A+ CRITERIA)
        r_body_size = abs(float(r_candle['high']) - float(r_candle['low'])) if r_candle is not None else 0
        c_body_size = abs(float(c_candle['high']) - float(c_candle['low'])) if c_candle is not None else 0
        
        max_allowed = self.parameters["max_rc_candle_body"]
        r_small = r_body_size <= max_allowed
        c_small = c_body_size <= max_allowed
        
        if r_small and c_small:
            criteria_met += 1
            analysis.append(f"✅ Small RC Candles: R={r_body_size:.3f}, C={c_body_size:.3f} (max {max_allowed:.3f})")
        else:
            analysis.append(f"❌ Small RC Candles: R={r_body_size:.3f}, C={c_body_size:.3f} (max {max_allowed:.3f})")
        
        # 5. Same Day Take Profit Check
        if take_profit_price and stop_loss_price:
            # Check if take profit is reasonable (not too far)
            entry_price = float(entry_candle['close']) if entry_candle is not None else 0
            tp_distance = abs(take_profit_price - entry_price)
            sl_distance = abs(stop_loss_price - entry_price)
            
            # Risk/reward should be at least 2:1 for A+ setups
            if tp_distance > 0 and sl_distance > 0:
                risk_reward = tp_distance / sl_distance
                if risk_reward >= 2.0:
                    criteria_met += 1
                    analysis.append(f"✅ Same Day TP: Risk/Reward {risk_reward:.1f}:1")
                else:
                    analysis.append(f"❌ Same Day TP: Poor Risk/Reward {risk_reward:.1f}:1")
            else:
                analysis.append("❌ Same Day TP: Invalid distances")
        else:
            analysis.append("❌ Same Day TP: No TP/SL defined")
        
        # Grade assignment based on criteria met
        if criteria_met == 5:
            grade = "A+"
        elif criteria_met == 4:
            grade = "B+"
        elif criteria_met == 3:
            grade = "C+"
        elif criteria_met == 2:
            grade = "D+"
        else:
            grade = "F"
        
        return grade, criteria_met, total_criteria, analysis

    def should_take_trade(self, grade):
        """
        Determine if we should take a trade based on the setup grade and our trade_grades parameter.
        """
        return grade in self.parameters["trade_grades"]

    def monitor_active_trade(self):
        """
        Manually checks the underlying price against the SL/TP for the active option trade.
        Enhanced with transcript-based exit rules for better profitability.
        """
        if not self.active_trade:
            return

        position = self.get_position(self.active_trade["asset"])
        if position is None:
            self.log_message("Position closed, clearing active trade.")
            self.active_trade = None
            self.sleeptime = "5M"
            return

        underlying_price = self.get_last_price(self.parameters["symbol"])
        sl_price = self.active_trade["stop_loss_price"]
        tp_price = self.active_trade["take_profit_price"]
        zone_type = self.active_trade["zone_type"]
        
        # ZRCE ZONE-BASED EXIT STRATEGY
        current_time = self.get_datetime()
        entry_time = self.active_trade["entry_time"]
        time_in_trade = (current_time - entry_time).total_seconds() / 60  # minutes
        
        # Get current portfolio value to calculate profit percentage
        current_portfolio_value = self.get_portfolio_value()
        entry_portfolio_value = self.active_trade["entry_portfolio_value"]
        profit_pct = (current_portfolio_value - entry_portfolio_value) / entry_portfolio_value * 100
        
        self.log_message(f"Trade Monitor: {time_in_trade:.1f}min in trade, P&L: {profit_pct:.2f}%")

        exit_reason = None
        
        # ZRCE EXIT RULES (from zrce_exits.md):
        
        # 1. ZONE-BASED TAKE PROFIT 1 (TP1): Closest zone where 2 candles meet
        if zone_type == "demand":  # CALL option
            if underlying_price >= tp_price:
                exit_reason = "ZONE-BASED TP1 HIT"
        elif zone_type == "supply":  # PUT option
            if underlying_price <= tp_price:
                exit_reason = "ZONE-BASED TP1 HIT"
        
        # 2. ZONE-BASED TAKE PROFIT 2 (TP2): Second closest zone (if available)
        tp2_price = self.active_trade.get("tp2_price")
        if tp2_price and not exit_reason:
            if zone_type == "demand" and underlying_price >= tp2_price:
                exit_reason = "ZONE-BASED TP2 HIT"
            elif zone_type == "supply" and underlying_price <= tp2_price:
                exit_reason = "ZONE-BASED TP2 HIT"
        
        # 3. ZONE-BASED STOP LOSS: Top/bottom of major zones
        if not exit_reason:
            if zone_type == "demand" and underlying_price <= sl_price:  # CALL option
                exit_reason = "ZONE-BASED STOP LOSS"
            elif zone_type == "supply" and underlying_price >= sl_price:  # PUT option
                exit_reason = "ZONE-BASED STOP LOSS"
        
        # 4. FALLBACK: Portfolio-based risk management (if zone exits don't trigger)
        if not exit_reason:
            if profit_pct >= 15:  # Quick profit target
                exit_reason = "15% PROFIT TARGET"
            elif profit_pct <= -20:  # Risk management
                exit_reason = "20% STOP LOSS"
            elif time_in_trade >= 12:  # Maximum trade duration (ZRCE rule: 12 minutes max)
                exit_reason = "12-MINUTE MAX HOLD"
        
        # 5. EOD Exit (unchanged)
        eod_time = time(15, 59)
        if self.get_datetime().time() >= eod_time:
            exit_reason = "END OF DAY"

        if exit_reason:
            self.log_message(f"EXIT TRIGGERED: {exit_reason} for {position.asset.symbol}")
            order = self.create_order(
                asset=position.asset,
                quantity=position.quantity,
                side="sell",
                type="market"
            )
            self.submit_order(order)
            self.active_trade = None # Clear the active trade
            self.sleeptime = "5M" # Revert to 5-minute polling

    def get_closest_strike(self, current_price):
        """Gets the closest strike price to the current underlying price."""
        return round(current_price)

    def select_nearest_expiration(self):
        """
        Selects the nearest available option expiration date.
        For backtesting, this will usually be the same day or next day.
        """
        # This is a simplified version for backtesting.
        # A live implementation might need to check a calendar for holidays, etc.
        today = self.get_datetime().date()
        # In a backtest, the simplest valid expiration is often the day of the trade itself (0DTE).
        # We can make this more robust if needed, but this is a solid starting point.
        return today
