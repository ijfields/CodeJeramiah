import os
from datetime import datetime, timedelta

from lumibot.backtesting import PolygonDataBacktesting
from lumibot.brokers import Tradier
from lumibot.entities import Asset, TradingFee
from lumibot.strategies.strategy import Strategy
from lumibot.traders import Trader
import numpy as np
import pandas as pd

from credentials import IS_BACKTESTING, TRADIER_CONFIG

class YoutubeVideoStrategyV2Strategy(Strategy):
    parameters = {
        "risk_per_trade": 0.02,
        "max_positions": 3,
        "profit_target_15min": 0.50,  # Target 50% of initial credit for 15min trades
        "profit_target_60min": 0.60,  # Target 60% of initial credit for 60min trades
        "spread_width_15min": 5, # Strike width in points for 15min
        "spread_width_60min": 10, # Strike width in points for 60min
        "max_risk_per_spread": 500,  # Maximum risk per spread ($)
        "contracts_per_trade": 1,  # Number of contracts to trade
    }

    def initialize(self, parameters=None):
        super().initialize(parameters)
        # Use SPX for 0DTE options (SPY for backtesting)
        self.underlying_symbol = "SPX" if not IS_BACKTESTING else "SPY"
        self.underlying = Asset(self.underlying_symbol, asset_type="stock")
        
        # ORB tracking
        self.last_15min_high = None
        self.last_15min_low = None
        self.last_60min_high = None
        self.last_60min_low = None
        
        # Position tracking
        self.active_spreads = {}  # Track active credit spreads by ID
        self.trades_today = 0
        self.max_trades_per_day = 3
        
        # Set up strategy parameters
        self.sleeptime = "1M"  # Run every minute
        self.minutes_before_closing = 15

    def on_trading_iteration(self):
        super().on_trading_iteration()

        try:
            # Check if we've hit daily trade limit
            if self.trades_today >= self.max_trades_per_day:
                return

            # Get current time
            current_time = self.get_datetime()
            
            # Only trade during market hours (9:30 AM - 4:00 PM ET)
            if current_time.hour < 9 or (current_time.hour == 9 and current_time.minute < 30) or current_time.hour >= 16:
                return

            # 15 min data - Opening Range Breakout (using 1-min data aggregated)
            data_1m = self.get_historical_prices(self.underlying, 60, "minute")
            if data_1m and len(data_1m.df) > 0:
                # Calculate 15-minute opening range from first 15 minutes (9:30-9:45)
                market_open_today = current_time.replace(hour=9, minute=30, second=0, microsecond=0)
                
                # Set opening range using first 15 minutes of trading
                if self.last_15min_high is None:
                    # Filter data to get first 15 minutes from market open
                    opening_bars = data_1m.df[data_1m.df.index >= market_open_today][:15]
                    if len(opening_bars) >= 15:  # Ensure we have full 15 minutes
                        self.last_15min_high = opening_bars["high"].max()
                        self.last_15min_low = opening_bars["low"].min()
                        self.logger.info(f"🎯 15-min opening range set: High={self.last_15min_high:.2f}, Low={self.last_15min_low:.2f}")
                        self.logger.info(f"📊 First candle: Open={opening_bars.iloc[0]['open']:.2f}, Close={opening_bars.iloc[0]['close']:.2f}")

                # Check for 15-min breakout if we have opening range and not at trade limit
                if self.last_15min_high is not None and len(self.active_spreads) < self.parameters["max_positions"]:
                    current_price = self.get_last_price(self.underlying)
                    
                    # Get first 15-minute candle for doji check
                    opening_bars = data_1m.df[data_1m.df.index >= market_open_today][:15]
                    if len(opening_bars) >= 15:
                        first_candle = opening_bars.iloc[0]  # First candle of 15-min period
                        
                        # Debug: Log breakout conditions
                        upside_diff = current_price - self.last_15min_high
                        downside_diff = self.last_15min_low - current_price
                        doji_size = abs(first_candle["open"] - first_candle["close"])
                        
                        self.logger.info(f"🔍 Breakout check - Price: {current_price:.2f}, Upside diff: {upside_diff:.3f}, Downside diff: {downside_diff:.3f}, Doji size: {doji_size:.3f}")
                        
                        # Upside breakout - sell put credit spread (reduced buffer)
                        if upside_diff > 0.02:  # Much smaller buffer
                            # Relaxed doji filter
                            if doji_size > 0.02:  # Smaller doji threshold
                                self.logger.info(f"🚀 UPSIDE BREAKOUT DETECTED! Executing PUT trade")
                                self.execute_trade("put", "15m")
                            else:
                                self.logger.info(f"⏸️ Upside breakout blocked by doji filter (size: {doji_size:.3f})")
                        
                        # Downside breakout - sell call credit spread  
                        elif downside_diff > 0.02:  # Much smaller buffer
                            # Relaxed doji filter
                            if doji_size > 0.02:  # Smaller doji threshold
                                self.logger.info(f"🚀 DOWNSIDE BREAKOUT DETECTED! Executing CALL trade")
                                self.execute_trade("call", "15m")
                            else:
                                self.logger.info(f"⏸️ Downside breakout blocked by doji filter (size: {doji_size:.3f})")

            # 60 min data - Secondary entry (using same 1-min data)
            if data_1m and len(data_1m.df) > 0:
                # Calculate 60-minute opening range from first 60 minutes (9:30-10:30)
                market_open_today = current_time.replace(hour=9, minute=30, second=0, microsecond=0)
                
                # Set opening range using first 60 minutes of trading
                if self.last_60min_high is None:
                    # Filter data to get first 60 minutes from market open
                    opening_bars = data_1m.df[data_1m.df.index >= market_open_today][:60]
                    if len(opening_bars) >= 60:  # Ensure we have full 60 minutes
                        self.last_60min_high = opening_bars["high"].max()
                        self.last_60min_low = opening_bars["low"].min()
                        self.logger.info(f"🎯 60-min opening range set: High={self.last_60min_high:.2f}, Low={self.last_60min_low:.2f}")

                # Check for 60-min breakout if we have opening range and not at trade limit
                if self.last_60min_high is not None and len(self.active_spreads) < self.parameters["max_positions"]:
                    current_price = self.get_last_price(self.underlying)
                    
                    # 60-min breakout check (also with reduced buffer)
                    upside_60_diff = current_price - self.last_60min_high
                    downside_60_diff = self.last_60min_low - current_price
                    
                    # Upside breakout - sell put credit spread
                    if upside_60_diff > 0.02:  # Smaller buffer
                        self.logger.info(f"🚀 60MIN UPSIDE BREAKOUT! Diff: {upside_60_diff:.3f}")
                        self.execute_trade("put", "60m")
                    
                    # Downside breakout - sell call credit spread
                    elif downside_60_diff > 0.02:  # Smaller buffer
                        self.logger.info(f"🚀 60MIN DOWNSIDE BREAKOUT! Diff: {downside_60_diff:.3f}")
                        self.execute_trade("call", "60m")

            # Manage existing credit spreads
            self.manage_existing_spreads()

        except Exception as e:
            self.logger.error(f"Error in on_trading_iteration: {e}")

    def execute_trade(self, option_type, timeframe):
        """Execute a real credit spread trade based on ORB breakout"""
        current_price = self.get_last_price(self.underlying)
        
        if timeframe == "15m":
            spread_width = self.parameters["spread_width_15min"]
            profit_target_pct = self.parameters["profit_target_15min"]
        else:
            spread_width = self.parameters["spread_width_60min"] 
            profit_target_pct = self.parameters["profit_target_60min"]

        # Get 0DTE expiration (same day expiration)
        expiration_date = self.get_zero_dte_expiration()
        if not expiration_date:
            self.logger.error("Cannot get 0DTE expiration date")
            return

        # Calculate strike prices for credit spread
        if option_type == "put":
            # Put credit spread: sell higher strike (closer to ATM), buy lower strike (further OTM)
            short_strike = self.round_strike(current_price - (spread_width / 2))
            long_strike = self.round_strike(short_strike - spread_width)
        else:
            # Call credit spread: sell lower strike (closer to ATM), buy higher strike (further OTM)
            short_strike = self.round_strike(current_price + (spread_width / 2))
            long_strike = self.round_strike(short_strike + spread_width)

        try:
            # Create option assets for the credit spread
            short_option = Asset(
                symbol=self.underlying_symbol,
                asset_type="option",
                expiration=expiration_date,
                strike=short_strike,
                right="PUT" if option_type == "put" else "CALL"
            )
            
            long_option = Asset(
                symbol=self.underlying_symbol, 
                asset_type="option",
                expiration=expiration_date,
                strike=long_strike,
                right="PUT" if option_type == "put" else "CALL"
            )

            quantity = self.parameters["contracts_per_trade"]

            # Execute credit spread as two separate orders
            # Sell the short strike (collect premium)
            short_order = self.create_order(
                asset=short_option,
                quantity=quantity,
                side="sell"
            )
            
            # Buy the long strike (protection)
            long_order = self.create_order(
                asset=long_option,
                quantity=quantity,
                side="buy"
            )

            # Submit orders
            if short_order and long_order:
                self.submit_order(short_order)
                self.submit_order(long_order)
                
                # Calculate initial credit received (estimate based on current option prices)
                short_price = self.get_last_price(short_option)
                long_price = self.get_last_price(long_option)
                initial_credit = 0
                
                if short_price is not None and long_price is not None:
                    # Credit received = (short_price - long_price) * 100 * quantity
                    initial_credit = (short_price - long_price) * 100 * quantity
                
                # Calculate actual profit target based on initial credit and percentage
                actual_profit_target = initial_credit * profit_target_pct
                
                # Track the spread
                spread_id = f"{option_type}_{timeframe}_{len(self.active_spreads)}"
                self.active_spreads[spread_id] = {
                    "timeframe": timeframe,
                    "option_type": option_type,
                    "short_option": short_option,
                    "long_option": long_option,
                    "short_strike": short_strike,
                    "long_strike": long_strike,
                    "quantity": quantity,
                    "entry_time": self.get_datetime(),
                    "profit_target": actual_profit_target,  # Actual dollar profit target
                    "max_risk": spread_width * 100 * quantity,  # $100 per point per contract
                    "initial_credit": initial_credit,  # Store initial credit received
                }
                
                self.trades_today += 1
                
                self.logger.info(f"CREDIT SPREAD EXECUTED: {option_type.upper()} {timeframe}")
                self.logger.info(f"Short Strike: {short_strike}, Long Strike: {long_strike}")
                self.logger.info(f"Contracts: {quantity}, Max Risk: ${spread_width * 100 * quantity}")
                self.logger.info(f"Initial Credit: ${initial_credit:.2f}, Profit Target: ${actual_profit_target:.2f} ({profit_target_pct*100:.0f}%)")
                self.logger.info(f"Trade #{self.trades_today} of max {self.max_trades_per_day}")
            else:
                self.logger.error("Failed to create credit spread orders")
                
        except Exception as e:
            self.logger.error(f"Error executing credit spread: {e}")

    def close_spread(self, spread_id):
        """Close a specific credit spread"""
        try:
            spread = self.active_spreads.get(spread_id)
            if not spread:
                self.logger.error(f"Spread {spread_id} not found")
                return
            
            # Close the credit spread by reversing the original trades
            # Buy back the short option (pay premium)
            short_close_order = self.create_order(
                asset=spread["short_option"],
                quantity=spread["quantity"],
                side="buy"  # Buy to close the short position
            )
            
            # Sell the long option (collect remaining premium)
            long_close_order = self.create_order(
                asset=spread["long_option"],
                quantity=spread["quantity"],
                side="sell"  # Sell to close the long position
            )
            
            if short_close_order and long_close_order:
                self.submit_order(short_close_order)
                self.submit_order(long_close_order)
                
                # Remove from active spreads
                del self.active_spreads[spread_id]
                
                self.logger.info(f"CREDIT SPREAD CLOSED: {spread['option_type'].upper()} {spread['timeframe']}")
                self.logger.info(f"Spread ID: {spread_id}")
            else:
                self.logger.error(f"Failed to create closing orders for spread {spread_id}")
                
        except Exception as e:
            self.logger.error(f"Error closing spread {spread_id}: {e}")

    def close_position(self):
        """Legacy method - close all active spreads"""
        for spread_id in list(self.active_spreads.keys()):
            self.close_spread(spread_id)

    def get_zero_dte_expiration(self):
        """Get current day for 0DTE options (same day expiration)"""
        current_date = self.get_datetime().date()
        return current_date
    
    def round_strike(self, price):
        """Round price to nearest valid strike (typically $5 increments for SPX)"""
        if self.underlying_symbol == "SPX":
            return round(price / 5) * 5  # SPX strikes in $5 increments
        else:
            return round(price)  # SPY strikes in $1 increments
    
    def manage_existing_spreads(self):
        """Manage profit/loss for existing credit spreads"""
        current_time = self.get_datetime()
        current_price = self.get_last_price(self.underlying)
        
        for spread_id in list(self.active_spreads.keys()):
            spread = self.active_spreads[spread_id]
            
            # Calculate current P&L for the spread
            spread_pnl = self.calculate_spread_pnl(spread, current_price)
            
            # Check profit target (credit received target)
            if spread_pnl >= spread["profit_target"]:
                self.logger.info(f"Profit target reached for {spread_id}: ${spread_pnl:.2f}")
                self.close_spread(spread_id)
                continue
            
            # Check for stop loss (50% of max risk)
            max_loss_threshold = spread["max_risk"] * 0.5
            if spread_pnl <= -max_loss_threshold:
                self.logger.info(f"Stop loss triggered for {spread_id}: ${spread_pnl:.2f}")
                self.close_spread(spread_id)
                continue
            
            # Check for expiration day management (close 1 hour before market close)
            expiration_date = spread["short_option"].expiration
            if (current_time.date() == expiration_date and 
                current_time.hour >= 15):  # Close after 3 PM on expiration
                self.logger.info(f"Expiration day close for {spread_id}")
                self.close_spread(spread_id)
                continue
    
    def calculate_spread_pnl(self, spread, current_price):
        """Calculate current P&L for a credit spread"""
        try:
            # Get current option prices
            short_price = self.get_last_price(spread["short_option"])
            long_price = self.get_last_price(spread["long_option"])
            
            if short_price is None or long_price is None:
                # If can't get option prices, estimate based on intrinsic value
                return self.estimate_spread_pnl(spread, current_price)
            
            # P&L = Initial credit received - Current cost to close
            # For credit spreads: we initially received credit (positive)
            # To close: we pay to buy back short, receive from selling long
            current_spread_cost = (short_price - long_price) * 100 * spread["quantity"]
            
            # Get the initial credit received (stored when position was opened)
            initial_credit = spread.get("initial_credit", 0)
            
            # P&L = Initial credit - Current cost to close
            # If current cost is less than initial credit, we have profit
            pnl = initial_credit - current_spread_cost
            
            # Debug logging
            self.logger.info(f"P&L Calculation for {spread['option_type']} spread:")
            self.logger.info(f"  Initial Credit: ${initial_credit:.2f}")
            self.logger.info(f"  Current Cost to Close: ${current_spread_cost:.2f}")
            self.logger.info(f"  Current P&L: ${pnl:.2f}")
            self.logger.info(f"  Profit Target: ${spread['profit_target']:.2f}")
            
            return pnl
            
        except Exception as e:
            self.logger.error(f"Error calculating spread P&L: {e}")
            return 0
    
    def estimate_spread_pnl(self, spread, current_price):
        """Estimate P&L based on intrinsic value when option prices unavailable"""
        option_type = spread["option_type"]
        short_strike = spread["short_strike"]
        long_strike = spread["long_strike"]
        initial_credit = spread.get("initial_credit", 0)
        
        if option_type == "put":
            # Put spread: profitable when price stays above short strike
            if current_price > short_strike:
                # Both options expire worthless - we keep the full credit
                return initial_credit
            elif current_price < long_strike:
                # Max loss when fully in-the-money
                return -spread["max_risk"]
            else:
                # Partial loss between strikes
                loss = (short_strike - current_price) * 100 * spread["quantity"]
                return initial_credit - loss
        
        else:  # call spread
            # Call spread: profitable when price stays below short strike
            if current_price < short_strike:
                # Both options expire worthless - we keep the full credit
                return initial_credit
            elif current_price > long_strike:
                # Max loss when fully in-the-money
                return -spread["max_risk"]
            else:
                # Partial loss between strikes
                loss = (current_price - short_strike) * 100 * spread["quantity"]
                return initial_credit - loss

    def before_market_opens(self):
        """Reset daily variables before market opens"""
        self.last_15min_high = None
        self.last_15min_low = None
        self.last_60min_high = None
        self.last_60min_low = None
        self.trades_today = 0
        
        # Close any remaining spreads from previous day
        for spread_id in list(self.active_spreads.keys()):
            self.close_spread(spread_id)

    def on_abrupt_closing(self):
        """Handle abrupt market closing"""
        # Close all active spreads
        for spread_id in list(self.active_spreads.keys()):
            self.close_spread(spread_id)

if __name__ == "__main__":
    if not IS_BACKTESTING:
        ####
        # Run the strategy live with Tradier
        ####
        from lumibot.brokers import Tradier
        from lumibot.traders import Trader
        
        # Create Tradier broker instance
        broker = Tradier(TRADIER_CONFIG)
        
        # Create strategy instance
        strategy = YoutubeVideoStrategyV2Strategy(broker=broker)
        
        # Create trader and add strategy
        trader = Trader()
        trader.add_strategy(strategy)
        
        # Run the strategy
        strategy_executors = trader.run_all()
        
        print("YouTube Video Strategy V2 with Tradier options is running...")
        print("Strategy will trade 0DTE SPX credit spreads based on ORB breakouts")
        print("Press Ctrl+C to stop")

    else:
        ############################################
        # Backtest the strategy
        ############################################
        from credentials import POLYGON_CONFIG

        # Focused backtest for specific trading days mentioned in video
        backtesting_start = datetime(2025, 7, 3)  # July 3rd (half session with trades)
        backtesting_end = datetime(2025, 7, 8)    # Through July 7th + weekend
        trading_fee = TradingFee(percent_fee=0.001)

        YoutubeVideoStrategyV2Strategy.backtest(
            PolygonDataBacktesting,
            backtesting_start,
            backtesting_end,
            benchmark_asset="SPY",
            buy_trading_fees=[trading_fee],
            sell_trading_fees=[trading_fee],
            polygon_api_key=POLYGON_CONFIG["API_KEY"],
            polygon_has_paid_subscription=False,
            name="Youtube Video Strategy V2 - ORB",
        )
