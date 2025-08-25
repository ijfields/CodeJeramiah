#!/usr/bin/env python3
"""
ZRCE Strategy - Simplified Version
A streamlined implementation focused on performance and core functionality.
"""

import os
import sys
from datetime import time
from lumibot.strategies import Strategy
from lumibot.entities import Asset
import pandas as pd

# Add the root directory to the path for potential credential imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

class ZrceGeminiSimple(Strategy):
    """
    Simplified ZRCE trading strategy with reduced complexity for better performance.
    """
    
    parameters = {
        "version": "0.6.0",  # Simplified version
        "symbol": "SPY",
        "activation_time_cst": time(9, 30),
        "max_zone_height": 0.10,  # 10 cents
        "max_rc_candle_body": 0.05,  # Max 5 cents for "small" R or C candle body
        "position_size": 1,  # Small position size for testing
        "profit_target_pct": 15,  # 15% profit target
        "max_hold_minutes": 12,  # 12-minute max hold as fallback
        "trade_grades": ["A+", "B+"],  # Allow A+ and B+ trades
        "strict_a_plus": True,  # Enable strict A+ validation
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
        self.active_trade = None
        
        # Convert CST activation time to EST for the backtester
        self.activation_time_est = time(self.parameters["activation_time_cst"].hour + 1, self.parameters["activation_time_cst"].minute)
        
        self.log_message(f"ZRCE Gemini Simple Strategy Initialized v{self.parameters['version']}")

    def before_market_opens(self):
        """Reset daily state."""
        self.log_message("Resetting daily state before market open.")
        self.trades_today = 0
        self.zones_drawn_today = False
        self.daily_zones = {"supply": {}, "demand": {}}
        self.active_trade = None
        self.sleeptime = "5M"

    def on_trading_iteration(self):
        """Main trading loop."""
        current_time_est = self.get_datetime().time()

        # Monitor active trades first
        if self.active_trade:
            self.monitor_active_trade()
            if self.active_trade:
                return

        if current_time_est < self.activation_time_est:
            return
        
        # Define zones (simplified)
        self.define_major_zones()
        
        # Monitor for setups
        if self.zones_drawn_today:
            is_valid_setup, zone_type = self.monitor_setup()
            
            if is_valid_setup:
                self.execute_trade(zone_type)

    def define_major_zones(self):
        """Simplified zone definition - single historical call."""
        if self.zones_drawn_today:
            return
            
        spy_asset = Asset(self.parameters["symbol"])
        
        try:
            # Single historical call for zones
            bars = self.get_historical_prices(spy_asset, 200, "5minute")
            
            if bars is None or len(bars) < 50:
                return
                
            df = bars.df
            
            # Simple zone detection
            high = df['high'].max()
            low = df['low'].min()
            close = df['close'].iloc[-1]
            
            # Define zones based on current price
            if close > (high + low) / 2:
                # Price in upper half - look for supply zone
                self.daily_zones["supply"] = {
                    "top": high,
                    "bottom": high - self.parameters["max_zone_height"]
                }
            else:
                # Price in lower half - look for demand zone
                self.daily_zones["demand"] = {
                    "top": low + self.parameters["max_zone_height"],
                    "bottom": low
                }
                
            self.zones_drawn_today = True
            self.log_message(f"Zones defined: {self.daily_zones}")
            
        except Exception as e:
            self.log_message(f"Error defining zones: {e}")

    def monitor_setup(self):
        """Simplified setup monitoring."""
        spy_asset = Asset(self.parameters["symbol"])
        
        try:
            # Get recent 5-minute bars
            bars = self.get_historical_prices(spy_asset, 10, "5minute")
            
            if bars is None or len(bars) < 3:
                return False, None
                
            df = bars.df
            
            # Check for zone tap
            current_price = df['close'].iloc[-1]
            
            for zone_type, zone in self.daily_zones.items():
                if zone_type == "supply" and current_price >= zone["bottom"]:
                    return True, "supply"
                elif zone_type == "demand" and current_price <= zone["top"]:
                    return True, "demand"
                    
            return False, None
            
        except Exception as e:
            self.log_message(f"Error monitoring setup: {e}")
            return False, None

    def execute_trade(self, zone_type):
        """Execute trade with simplified logic."""
        spy_asset = Asset(self.parameters["symbol"])
        
        try:
            # Get current price
            bars = self.get_historical_prices(spy_asset, 1, "minute")
            if bars is None:
                return
                
            entry_price = bars.df['close'].iloc[-1]
            
            # Grade the setup
            grade = self.grade_setup(zone_type, entry_price)
            
            if grade not in self.parameters["trade_grades"]:
                return
                
            # Execute trade
            if zone_type == "demand":
                option_right = "CALL"
                strike = round(entry_price)
                stop_loss = self.daily_zones["demand"]["bottom"]
                take_profit = entry_price + (entry_price - stop_loss) * 2  # 2:1 R/R
            else:
                option_right = "PUT"
                strike = round(entry_price)
                stop_loss = self.daily_zones["supply"]["top"]
                take_profit = entry_price - (stop_loss - entry_price) * 2  # 2:1 R/R
            
            # Create option asset
            option_asset = Asset(
                self.parameters["symbol"],
                asset_type="option",
                right=option_right,
                strike=strike,
                expiration=self.get_datetime().date()
            )
            
            # Execute buy order
            order = self.buy(option_asset, self.parameters["position_size"])
            
            if order:
                self.active_trade = {
                    "asset": option_asset,
                    "entry_price": entry_price,
                    "entry_time": self.get_datetime(),
                    "zone_type": zone_type,
                    "grade": grade,
                    "stop_loss": stop_loss,
                    "take_profit": take_profit,
                    "order": order
                }
                
                self.log_message(f"Trade executed: {option_right} {strike} {zone_type} {grade}")
                self.sleeptime = "1M"  # Switch to 1-minute monitoring
                
        except Exception as e:
            self.log_message(f"Error executing trade: {e}")

    def grade_setup(self, zone_type, entry_price):
        """Simplified setup grading."""
        # Basic A+ criteria check
        if zone_type in self.daily_zones and self.daily_zones[zone_type]:
            return "A+"
        return "B+"

    def monitor_active_trade(self):
        """Simplified trade monitoring."""
        if not self.active_trade:
            return
            
        spy_asset = Asset(self.parameters["symbol"])
        
        try:
            # Get current price
            bars = self.get_historical_prices(spy_asset, 1, "minute")
            if bars is None:
                return
                
            current_price = bars.df['close'].iloc[-1]
            entry_price = self.active_trade["entry_price"]
            zone_type = self.active_trade["zone_type"]
            
            # Check exit conditions
            exit_reason = None
            
            # Zone-based exits
            if zone_type == "demand":  # CALL
                if current_price >= self.active_trade["take_profit"]:
                    exit_reason = "ZONE-BASED TP"
                elif current_price <= self.active_trade["stop_loss"]:
                    exit_reason = "ZONE-BASED SL"
            else:  # PUT
                if current_price <= self.active_trade["take_profit"]:
                    exit_reason = "ZONE-BASED TP"
                elif current_price >= self.active_trade["stop_loss"]:
                    exit_reason = "ZONE-BASED SL"
            
            # Time-based fallback
            if not exit_reason:
                time_in_trade = (self.get_datetime() - self.active_trade["entry_time"]).total_seconds() / 60
                if time_in_trade >= self.parameters["max_hold_minutes"]:
                    exit_reason = "TIME-BASED EXIT"
            
            # Execute exit
            if exit_reason:
                order = self.sell(self.active_trade["asset"], self.parameters["position_size"])
                if order:
                    self.log_message(f"Trade exited: {exit_reason}")
                    self.active_trade = None
                    self.sleeptime = "5M"  # Reset to 5-minute monitoring
                    
        except Exception as e:
            self.log_message(f"Error monitoring trade: {e}")
