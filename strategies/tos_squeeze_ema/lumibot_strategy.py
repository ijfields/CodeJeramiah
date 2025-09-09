#!/usr/bin/env python3
"""
TTM Squeeze + EMA Lumibot Strategy

Converted from TOS ThinkScript with full trading logic:
- TTM Squeeze detection (5-dot minimum)
- Triple EMA trend confirmation (13/21/34)
- Automated entry/exit with profit targets and stop losses

Original TOS Logic:
- Buy when: 5-dot squeeze release + bullish EMA alignment
- Sell when: 3% profit target OR EMA13 crosses below EMA21
- Short when: 5-dot squeeze release + bearish EMA alignment  
- Cover when: 3% profit target OR EMA13 crosses above EMA21
"""

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from lumibot.entities import Asset, TradingFee
from lumibot.strategies.strategy import Strategy

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Add the directory containing credentials.py to the Python path
credentials_dir = os.environ.get("CREDENTIALS_DIR")
if credentials_dir:
    sys.path.append(os.path.abspath(credentials_dir))

from credentials import IS_BACKTESTING, TRADIER_CONFIG, POLYGON_CONFIG
# Add libs path for indicators
libs_path = project_root / "libs"
sys.path.append(str(libs_path))

from indicators.tos_squeeze_ema_strategy import SqueezeEMAStrategy

class TOSSqueezeEMAStrategy(Strategy):
    """
    TTM Squeeze + EMA Strategy - Direct TOS Conversion
    
    Entry Conditions:
    - Bullish: 5-dot squeeze release + EMA13 > EMA21 > EMA34
    - Bearish: 5-dot squeeze release + EMA13 < EMA21 < EMA34
    
    Exit Conditions:
    - Profit target: 3% gain
    - Stop loss: 3% loss  
    - Trend reversal: EMA crossover against position
    """
    
    parameters = {
        "watchlist": ["SPY", "QQQ", "AAPL", "TSLA", "MSFT", "NVDA", "AMD", "META"],
        "timeframe": "1D",  # Daily timeframe like original TOS script
        
        # TTM Squeeze parameters (from TOS script)
        "length": 20,  # input length = 20
        "nk": 1.5,     # input nk = 1.5 (Keltner multiplier)
        "nBB": 2.0,    # input nBB = 2.0 (Bollinger multiplier)
        
        # Risk management (from TOS AddOrder logic)
        "profit_target_pct": 0.03,  # 3% profit target
        "stop_loss_pct": 0.03,      # 3% stop loss
        "risk_per_trade": 0.02,     # 2% of portfolio per trade
        "max_positions": 5,         # Maximum concurrent positions
        
        # Strategy metadata
        "generated_from": "TOS ThinkScript",
        "strategy_type": "TTM_Squeeze_EMA",
        "original_script": "Dr. B TTM Squeeze + EMA Strategy"
    }
    
    def initialize(self):
        # Set trading frequency
        self.sleeptime = "1D" if not IS_BACKTESTING else 1
        
        # Initialize position tracking
        self.entry_prices = {}  # Track entry prices for profit/loss calculations
        
        self.log_message(f"TTM Squeeze + EMA Strategy initialized")
        self.log_message(f"Parameters: Length={self.parameters['length']}, "
                        f"NK={self.parameters['nk']}, NBB={self.parameters['nBB']}")
        self.log_message(f"Watchlist: {self.parameters['watchlist']}")
        self.log_message(f"Using {'Polygon' if IS_BACKTESTING else 'Tradier'} for "
                        f"{'backtesting' if IS_BACKTESTING else 'live trading'}")
    
    def on_trading_iteration(self):
        """
        Main trading logic - implements TOS script logic
        """
        # Check existing positions for exits first
        positions = self.get_positions()
        for position in positions:
            self.check_exit_conditions(position)
        
        # Look for new entries if we have room
        if len(positions) < self.parameters["max_positions"]:
            for symbol in self.parameters["watchlist"]:
                self.check_entry_conditions(symbol)
    
    def check_entry_conditions(self, symbol):
        """
        Check for TTM Squeeze + EMA entry signals
        """
        try:
            # Get historical data (need enough for EMA calculations)
            asset = Asset(symbol=symbol, asset_type="stock")
            bars = self.get_historical_prices(asset, 100, self.parameters["timeframe"])
            
            if len(bars.df) < 50:
                return
            
            # Calculate squeeze and EMA signals
            signals = SqueezeEMAStrategy.get_latest_signals(
                bars.df,
                length=self.parameters["length"],
                nk=self.parameters["nk"],
                nBB=self.parameters["nBB"]
            )
            
            current_price = self.get_last_price(asset)
            if not current_price:
                return
            
            # Check if we already have a position in this symbol
            existing_position = self.get_position(asset)
            if existing_position:
                return
            
            # Bullish entry signal (equivalent to TOS bullishSignal)
            if signals.get('bullish_signal', False):
                self.enter_long_position(symbol, current_price)
                self.log_message(f"🟢 BULLISH ENTRY: {symbol} at ${current_price:.2f}")
                self.log_message(f"   Squeeze Release: {signals.get('five_dot_squeeze')}")
                self.log_message(f"   EMA Alignment: 13={signals.get('ema13'):.2f} > "
                                f"21={signals.get('ema21'):.2f} > 34={signals.get('ema34'):.2f}")
            
            # Bearish entry signal (equivalent to TOS bearishSignal)
            elif signals.get('bearish_signal', False):
                self.enter_short_position(symbol, current_price)
                self.log_message(f"🔴 BEARISH ENTRY: {symbol} at ${current_price:.2f}")
                self.log_message(f"   Squeeze Release: {signals.get('five_dot_squeeze')}")
                self.log_message(f"   EMA Alignment: 13={signals.get('ema13'):.2f} < "
                                f"21={signals.get('ema21'):.2f} < 34={signals.get('ema34'):.2f}")
                
        except Exception as e:
            self.log_message(f"Error checking entry for {symbol}: {e}")
    
    def check_exit_conditions(self, position):
        """
        Check exit conditions for existing position
        """
        try:
            asset = position.asset
            symbol = asset.symbol
            current_price = self.get_last_price(asset)
            
            if not current_price:
                return
            
            # Get entry price
            entry_price = position.avg_fill_price
            if not entry_price:
                entry_price = self.entry_prices.get(symbol, current_price)
            
            # Calculate P&L percentage
            if position.quantity > 0:  # Long position
                pnl_pct = (current_price - entry_price) / entry_price
            else:  # Short position
                pnl_pct = (entry_price - current_price) / entry_price
            
            # Get EMA signals for trend reversal exits
            bars = self.get_historical_prices(asset, 100, self.parameters["timeframe"])
            signals = SqueezeEMAStrategy.get_latest_signals(
                bars.df,
                length=self.parameters["length"],
                nk=self.parameters["nk"],
                nBB=self.parameters["nBB"]
            )
            
            should_exit = False
            exit_reason = ""
            
            # Profit target (equivalent to TOS 3% profit target)
            if pnl_pct >= self.parameters["profit_target_pct"]:
                should_exit = True
                exit_reason = f"Profit target hit: {pnl_pct*100:.1f}%"
            
            # Stop loss (equivalent to TOS 3% stop loss)
            elif pnl_pct <= -self.parameters["stop_loss_pct"]:
                should_exit = True
                exit_reason = f"Stop loss hit: {pnl_pct*100:.1f}%"
            
            # Long position trend reversal exit (equivalent to TOS exitBullishTrade)
            elif position.quantity > 0 and signals.get('exit_bullish', False):
                should_exit = True
                exit_reason = "EMA trend reversal (13 crossed below 21)"
            
            # Short position trend reversal exit (equivalent to TOS exitBearishTrade)
            elif position.quantity < 0 and signals.get('exit_bearish', False):
                should_exit = True
                exit_reason = "EMA trend reversal (13 crossed above 21)"
            
            if should_exit:
                order = self.create_order(asset, abs(position.quantity), "sell" if position.quantity > 0 else "buy")
                self.submit_order(order)
                
                # Clean up entry price tracking
                if symbol in self.entry_prices:
                    del self.entry_prices[symbol]
                
                self.log_message(f"🚪 EXIT {symbol}: {exit_reason} at ${current_price:.2f}")
                
        except Exception as e:
            self.log_message(f"Error checking exit for {position.asset.symbol}: {e}")
    
    def enter_long_position(self, symbol, current_price):
        """
        Enter long position (equivalent to TOS Buy_To_Open)
        """
        try:
            asset = Asset(symbol=symbol, asset_type="stock")
            
            # Calculate position size based on risk
            portfolio_value = self.get_portfolio_value()
            risk_amount = portfolio_value * self.parameters["risk_per_trade"]
            
            # Position size calculation (like TOS quantity of 100)
            shares = max(1, int(risk_amount / current_price))
            
            # Create and submit order
            order = self.create_order(asset, shares, "buy")
            self.submit_order(order)
            
            # Track entry price
            self.entry_prices[symbol] = current_price
            
        except Exception as e:
            self.log_message(f"Error entering long position on {symbol}: {e}")
    
    def enter_short_position(self, symbol, current_price):
        """
        Enter short position (equivalent to TOS Sell_To_Open)
        """
        try:
            asset = Asset(symbol=symbol, asset_type="stock")
            
            # Calculate position size based on risk
            portfolio_value = self.get_portfolio_value()
            risk_amount = portfolio_value * self.parameters["risk_per_trade"]
            
            # Position size calculation (like TOS quantity of 100)
            shares = max(1, int(risk_amount / current_price))
            
            # Create and submit short order
            order = self.create_order(asset, shares, "sell")
            self.submit_order(order)
            
            # Track entry price
            self.entry_prices[symbol] = current_price
            
        except Exception as e:
            self.log_message(f"Error entering short position on {symbol}: {e}")

if __name__ == "__main__":
    import pandas as pd
    
    is_live = False
    
    if is_live:
        # Live trading with Tradier
        from lumibot.brokers import Tradier
        from lumibot.traders import Trader
        
        trader = Trader()
        broker = Tradier(TRADIER_CONFIG)
        strategy = TOSSqueezeEMAStrategy(broker=broker)
        
        trader.add_strategy(strategy)
        strategy_executors = trader.run_all()
    else:
        # Backtesting with Polygon
        from lumibot.backtesting import PolygonDataBacktesting
        
        backtesting_start = datetime(2023, 1, 1)
        backtesting_end = datetime(2024, 1, 1)
        
        # Trading fees
        trading_fee = TradingFee(percent_fee=0.001)
        
        TOSSqueezeEMAStrategy.backtest(
            PolygonDataBacktesting,
            backtesting_start,
            backtesting_end,
            benchmark_asset="SPY",
            buy_trading_fees=[trading_fee],
            sell_trading_fees=[trading_fee],
            polygon_api_key=POLYGON_CONFIG["API_KEY"],
            polygon_has_paid_subscription=POLYGON_CONFIG["IS_PAID_SUBSCRIPTION"]
        )