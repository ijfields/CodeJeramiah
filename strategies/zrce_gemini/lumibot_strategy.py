#!/usr/bin/env python3
"""
ZRCE Strategy - Gemini Version
A precise, quantitative implementation based on gemini_zrce.md.
"""

import os
import sys
from datetime import time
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
    
    parameters = {
        "version": "0.1.0",
        "symbol": "SPY",
        "activation_time_cst": time(9, 30),
        "max_zone_height": 0.10, # 10 cents
        "position_size": 1, # Start with 1 contract
    }
    
    def initialize(self, parameters=None):
        """Initialize the strategy."""
        super().initialize(parameters)
        self.sleeptime = "5M"
        
        # Strategy state
        self.daily_zones = {"supply": {}, "demand": {}}
        self.last_trade_date = None
        self.trades_today = 0
        self.zones_drawn_today = False
        
        # NEW: Active trade tracking for manual exit management
        self.active_trade = None
        
        # Convert CST activation time to EST for the backtester
        self.activation_time_est = time(self.parameters["activation_time_cst"].hour + 1, self.parameters["activation_time_cst"].minute)
        
        self.log_message(f"ZRCE Gemini Strategy Initialized.")
        self.log_message(f"Activation time (CST): {self.parameters['activation_time_cst']}")
        self.log_message(f"Activation time (EST): {self.activation_time_est}")

    def on_trading_iteration(self):
        """Main trading loop."""
        current_time_est = self.get_datetime().time()

        # --- NEW: Always monitor active trades first ---
        if self.active_trade:
            self.monitor_active_trade()
            # If we still have an active trade after the check, don't look for new ones.
            if self.active_trade:
                return

        if current_time_est < self.activation_time_est:
            return # Wait until activation time
        
        # 1. Define and draw/update major zones
        self.define_and_draw_major_zones()
        
        # 2. Monitor for zone tap and confirm sideways approach
        if self.zones_drawn_today:
            is_valid_setup, zone_type = self.monitor_and_validate_setup()
            
            if is_valid_setup:
                # 3. Find and execute on the 1-minute entry pattern
                self.execute_on_1min_pattern(zone_type)


    def define_and_draw_major_zones(self):
        """
        Analyzes the 5-minute chart to define and dynamically update the
        Major Supply and Demand zones based on candle bodies and a max 10-cent height.
        """
        try:
            # Get all 5-minute data since market open (8:30 AM CST -> 9:30 AM EST)
            # 390 minutes = 6.5 hours, which covers the full day for dynamic updates
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            bars = self.get_historical_prices(spy_asset, 390, "5minute")
            df = bars.df if hasattr(bars, 'df') else bars
            if df is None or len(df) < 2:
                self.log_message("Not enough 5m data to define zones.")
                return

            # --- Calculate New Supply Zone (Resistance) ---
            new_supply_top = None
            for i in range(len(df) - 1):
                # Find highest point where a green candle is followed by a red one
                if df.iloc[i]['close'] > df.iloc[i]['open'] and df.iloc[i+1]['close'] < df.iloc[i+1]['open']:
                    # Use the top of the candle body for the resistance line
                    body_top = max(df.iloc[i]['open'], df.iloc[i]['close'])
                    if new_supply_top is None or body_top > new_supply_top:
                        new_supply_top = body_top
            
            # Fallback to absolute high if the pattern isn't found
            if new_supply_top is None:
                new_supply_top = float(df['high'].max())

            # The zone is drawn *below* the resistance line, with a max height of 10 cents
            max_height = self.parameters["max_zone_height"]
            new_supply_zone = {"top": new_supply_top, "bottom": new_supply_top - max_height}

            # --- Calculate New Demand Zone (Support) ---
            # Find the lowest point of the session
            lod_candle = df.loc[df['low'].idxmin()]
            # The support line is the bottom of the candle body
            support_line = min(lod_candle['open'], lod_candle['close'])
            # The zone is drawn *above* the support line with a height of exactly 10 cents
            new_demand_zone = {"bottom": support_line, "top": support_line + max_height}

            # --- Compare and Update Zones ---
            current_supply_top = self.daily_zones.get("supply", {}).get("top")
            current_demand_bottom = self.daily_zones.get("demand", {}).get("bottom")

            initial_draw = not self.zones_drawn_today

            # Update Supply Zone
            if initial_draw or (current_supply_top is None) or (new_supply_top > current_supply_top):
                if not initial_draw: self.log_message(f"[ZONE UPDATE] New HOD. Supply moved to {new_supply_top:.2f}")
                self.daily_zones["supply"] = {**new_supply_zone, "timestamp": df.index[-1]}
                self.log_message(f"Supply Zone set: Top={new_supply_zone['top']:.2f}, Bottom={new_supply_zone['bottom']:.2f}")

            # Update Demand Zone
            if initial_draw or (current_demand_bottom is None) or (new_demand_zone['bottom'] < current_demand_bottom):
                if not initial_draw: self.log_message(f"[ZONE UPDATE] New LOD. Demand moved to {new_demand_zone['bottom']:.2f}")
                self.daily_zones["demand"] = {**new_demand_zone, "timestamp": df.index[-1]}
                self.log_message(f"Demand Zone set: Bottom={new_demand_zone['bottom']:.2f}, Top={new_demand_zone['top']:.2f}")

            if initial_draw:
                self.zones_drawn_today = True

        except Exception as e:
            self.log_message(f"Error in define_and_draw_major_zones: {e}")

    def monitor_and_validate_setup(self):
        """
        Monitors the 5-minute chart for a zone tap and then validates the setup
        by confirming a sideways approach.
        """
        try:
            spy_asset = Asset(symbol=self.parameters['symbol'], asset_type="stock")
            bars = self.get_historical_prices(spy_asset, 20, "5minute") # Check recent 20 bars
            df = bars.df if hasattr(bars, 'df') else bars
            if df is None or len(df) == 0:
                return False, None

            # Check for a tap on the most recent candle
            last_candle = df.iloc[-1]
            
            # Check for Supply Zone tap
            supply_zone = self.daily_zones.get("supply")
            if supply_zone and last_candle['high'] >= supply_zone['bottom']:
                self.log_message(f"5-min candle tapped Supply Zone at {last_candle['high']:.2f}")
                if self._confirm_sideways_approach(supply_zone, df):
                    self.log_message("Sideways approach confirmed for Supply Zone.")
                    return True, "supply"
                else:
                    self.log_message("Immediate breakout of Supply Zone. Invalidating setup.")
                    return False, None

            # Check for Demand Zone tap
            demand_zone = self.daily_zones.get("demand")
            if demand_zone and last_candle['low'] <= demand_zone['top']:
                self.log_message(f"5-min candle tapped Demand Zone at {last_candle['low']:.2f}")
                if self._confirm_sideways_approach(demand_zone, df):
                    self.log_message("Sideways approach confirmed for Demand Zone.")
                    return True, "demand"
                else:
                    self.log_message("Immediate breakdown of Demand Zone. Invalidating setup.")
                    return False, None

            return False, None

        except Exception as e:
            self.log_message(f"Error in monitor_and_validate_setup: {e}")
            return False, None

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

                if self._is_valid_zrc_pattern(zone_candle, reversal_candle, confirmation_candle, zone_type):
                    self.log_message(f"VALID 1-MIN ZRC PATTERN FOUND for {zone_type} zone. Preparing to trade.")
                    self.execute_and_manage_trade(zone_type, entry_candle)
                    return # Exit after finding the first valid pattern

        except Exception as e:
            self.log_message(f"Error in execute_on_1min_pattern: {e}")
            
    def _is_valid_zrc_pattern(self, zone_candle, reversal_candle, confirmation_candle, zone_type):
        """
        Helper to validate the 1-minute Z-R-C candle pattern.
        """
        # Rule: Zone Candle must touch the zone
        if zone_type == "supply":
            zone = self.daily_zones["supply"]
            if zone_candle['high'] < zone['bottom']: return False
        elif zone_type == "demand":
            zone = self.daily_zones["demand"]
            if zone_candle['low'] > zone['top']: return False

        # Rule: Reversal Candle shows a move away
        reversal_is_green = reversal_candle['close'] > reversal_candle['open']
        if zone_type == "supply" and reversal_is_green: return False # Must be red
        if zone_type == "demand" and not reversal_is_green: return False # Must be green

        # Rule: Confirmation Candle continues the move
        confirmation_is_green = confirmation_candle['close'] > confirmation_candle['open']
        if zone_type == "supply" and confirmation_is_green: return False # Must be red
        if zone_type == "demand" and not confirmation_is_green: return False # Must be green

        # A more robust check could validate candle body sizes, etc.
        # For now, this color-based sequence is a strong starting point.
        return True

    def execute_and_manage_trade(self, zone_type, entry_candle):
        """
        Executes and manages the trade based on the 1-minute entry signal.
        Uses ATM options and sets SL/TP according to the rules.
        """
        # First, check if we've already traded today to enforce the one-trade rule
        if self.trades_today > 0:
            self.log_message("One trade per day limit reached. No more trades.")
            return

        self.log_message(f"EXECUTE TRADE for {zone_type} at {entry_candle['close']:.2f}")
        
        # Determine trade parameters
        underlying_price = self.get_last_price(self.parameters["symbol"])
        strike_price = self.get_closest_strike(underlying_price) # ATM strike
        expiration = self.select_nearest_expiration()

        if zone_type == "demand":
            option_right = "CALL"
            stop_loss_price = self.daily_zones["demand"]["bottom"] - 0.02 # 2 cents below zone
            take_profit_price = self.daily_zones["supply"]["bottom"]
        elif zone_type == "supply":
            option_right = "PUT"
            stop_loss_price = self.daily_zones["supply"]["top"] + 0.02 # 2 cents above zone
            take_profit_price = self.daily_zones["demand"]["top"]
        else:
            return # Should not happen

        # Create the option asset
        option_asset = Asset(
            symbol=self.parameters["symbol"],
            asset_type="option",
            strike=strike_price,
            expiration=expiration,
            right=option_right,
        )

        # Create and submit the order WITHOUT SL/TP attached
        order = self.create_order(
            asset=option_asset,
            quantity=self.parameters["position_size"],
            side="buy",
            type="market"
        )
        self.submit_order(order)
        
        # NEW: Store active trade details for manual monitoring
        self.active_trade = {
            "asset": option_asset,
            "stop_loss_price": stop_loss_price,
            "take_profit_price": take_profit_price,
            "zone_type": zone_type,
        }
        
        self.log_message(f"Submitted {option_right} order for {option_asset.symbol} {expiration} {option_right[0]}{strike_price}.")
        self.log_message(f"  Watching SL at underlying price: {stop_loss_price:.2f}")
        self.log_message(f"  Watching TP at underlying price: {take_profit_price:.2f}")
        
        self.trades_today += 1
        self.last_trade_date = self.get_datetime().date()
        self.sleeptime = "1M" # Poll every minute while in a trade

    def monitor_active_trade(self):
        """
        Manually checks the underlying price against the SL/TP for the active option trade.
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

        exit_reason = None
        if zone_type == "demand": # This is a CALL option
            if underlying_price <= sl_price:
                exit_reason = "STOP LOSS"
            elif underlying_price >= tp_price:
                exit_reason = "TAKE PROFIT"
        
        elif zone_type == "supply": # This is a PUT option
            if underlying_price >= sl_price:
                exit_reason = "STOP LOSS"
            elif underlying_price <= tp_price:
                exit_reason = "TAKE PROFIT"
        
        # EOD Exit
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
