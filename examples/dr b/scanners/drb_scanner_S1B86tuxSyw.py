#!/usr/bin/env python3
"""
Dr. B Options Strategy - drb_S1B86tuxSyw_strategy

Options trading strategy based on Dr. B TTM Squeeze: How to Scan for Squeezes Scripts Included

Generated from video transcript analysis:
- Video ID: S1B86tuxSyw  
- Methodology: TTM_Squeeze
- Indicators: ['volume', 'squeeze', 'atr']
- Timeframe: 1d
- Entry Conditions: ['squeeze_release', 'crossover']
"""

import os
import sys
from datetime import datetime, timedelta

from lumibot.entities import Asset, TradingFee
from lumibot.strategies.strategy import Strategy

# Add the directory containing credentials.py to the Python path
credentials_dir = os.environ.get("CREDENTIALS_DIR")
if credentials_dir:
    sys.path.append(os.path.abspath(credentials_dir))

from credentials import IS_BACKTESTING, TRADIER_CONFIG, POLYGON_CONFIG

class DrBOptionsStrategy(Strategy):
    """
    Dr. B Options Trading Strategy
    
    Uses TTM Squeeze methodology from Dr. B's teaching:
    - Looks for squeeze setups on major ETFs and stocks
    - Trades call/put options based on squeeze direction
    - Uses Polygon for backtesting, Tradier for live/demo trading
    
    Generated from video: TTM Squeeze: How to Scan for Squeezes Scripts Included
    """
    
    parameters = {
        "watchlist": ["SPY", "QQQ", "AAPL", "TSLA", "MSFT", "NVDA"],
        "timeframe": "1d",
        "squeeze_dots_required": 5,
        "min_volume_multiplier": 1.5,  # Volume must be 1.5x average
        "stop_loss_pct": 0.20,  # 20% stop loss for options
        "profit_target_pct": 0.50,  # 50% profit target
        "max_positions": 3,
        "risk_per_trade": 0.02,  # 2% risk per trade
        "days_to_expiry": 30,  # Target 30 DTE
        "delta_target": 0.30,  # Target delta for options
        
        # Source tracking
        "generated_from_video": "S1B86tuxSyw",
        "video_name": "TTM Squeeze: How to Scan for Squeezes Scripts Included",
        "methodology_type": "TTM_Squeeze",
        "analysis_date": "2025-08-28T13:39:56.096294"
    }
    
    def initialize(self):
        # Set trading frequency
        self.sleeptime = "1D" if not IS_BACKTESTING else 1
        
        # Initialize tracking
        self.squeeze_counts = {}  # Track consecutive squeeze bars
        
        self.log_message(f"Dr. B Options Strategy initialized")
        self.log_message(f"Video: TTM Squeeze: How to Scan for Squeezes Scripts Included")
        self.log_message(f"Methodology: {self.parameters['methodology_type']}")
        self.log_message(f"Watchlist: {self.parameters['watchlist']}")
        self.log_message(f"Using {'Polygon' if IS_BACKTESTING else 'Tradier'} for {'backtesting' if IS_BACKTESTING else 'live trading'}")
        
    def on_trading_iteration(self):
        """
        Main trading logic - TTM Squeeze methodology
        """
        # Check existing positions for exits
        positions = self.get_positions()
        for position in positions:
            if self.should_exit_position(position):
                order = self.create_order(position.asset, abs(position.quantity), "sell")
                self.submit_order(order)
                self.log_message(f"Exiting {position.asset.symbol}")
        
        # Look for new entries if we have room
        if len(positions) < self.parameters["max_positions"]:
            for symbol in self.parameters["watchlist"]:
                if self.is_squeeze_setup(symbol):
                    self.enter_options_position(symbol)
    
    def is_squeeze_setup(self, symbol):
        """
        Detect TTM Squeeze setup using Dr. B's methodology
        """
        try:
            # Get historical data
            asset = Asset(symbol=symbol, asset_type="stock")
            bars = self.get_historical_prices(asset, 50, self.parameters["timeframe"])
            
            if len(bars.df) < 30:
                return False
                
            df = bars.df
            
            # Calculate Bollinger Bands (20, 2.0)
            sma20 = df['close'].rolling(20).mean()
            std20 = df['close'].rolling(20).std()
            bb_upper = sma20 + (std20 * 2.0)
            bb_lower = sma20 - (std20 * 2.0)
            
            # Calculate Keltner Channels (20, 1.5)
            ema20 = df['close'].ewm(span=20).mean()
            tr = self.true_range(df)
            atr20 = tr.rolling(20).mean()
            kc_upper = ema20 + (atr20 * 1.5)
            kc_lower = ema20 - (atr20 * 1.5)
            
            # Check for squeeze (BB inside KC)
            current_squeeze = (bb_upper.iloc[-1] <= kc_upper.iloc[-1]) and (bb_lower.iloc[-1] >= kc_lower.iloc[-1])
            prev_squeeze = (bb_upper.iloc[-2] <= kc_upper.iloc[-2]) and (bb_lower.iloc[-2] >= kc_lower.iloc[-2])
            
            # Track consecutive squeeze bars
            if symbol not in self.squeeze_counts:
                self.squeeze_counts[symbol] = 0
                
            if current_squeeze:
                self.squeeze_counts[symbol] += 1
            else:
                self.squeeze_counts[symbol] = 0
            
            # Look for squeeze release after minimum squeeze duration
            squeeze_release = (prev_squeeze and not current_squeeze and 
                             self.squeeze_counts[symbol] >= self.parameters["squeeze_dots_required"])
            
            # Volume confirmation
            avg_volume = df['volume'].rolling(20).mean().iloc[-1]
            current_volume = df['volume'].iloc[-1] 
            volume_confirmed = current_volume > (avg_volume * self.parameters["min_volume_multiplier"])
            
            if squeeze_release and volume_confirmed:
                self.log_message(f"TTM Squeeze setup detected on {symbol}")
                return True
                
            return False
            
        except Exception as e:
            self.log_message(f"Error analyzing {symbol}: {e}")
            return False
    
    def true_range(self, df):
        """Calculate True Range for ATR"""
        tr1 = df['high'] - df['low']
        tr2 = abs(df['high'] - df['close'].shift())
        tr3 = abs(df['low'] - df['close'].shift())
        return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    def enter_options_position(self, symbol):
        """
        Enter options position based on squeeze direction
        """
        try:
            # Get current price and momentum direction
            asset = Asset(symbol=symbol, asset_type="stock")
            current_price = self.get_last_price(asset)
            
            # Determine direction (simplified - could be enhanced with momentum indicators)
            bars = self.get_historical_prices(asset, 5, self.parameters["timeframe"])
            price_change = bars.df['close'].iloc[-1] - bars.df['close'].iloc[-5]
            is_bullish = price_change > 0
            
            # Calculate position size
            portfolio_value = self.get_portfolio_value()
            risk_amount = portfolio_value * self.parameters["risk_per_trade"]
            
            # Get option expiration date
            target_date = self.get_datetime() + timedelta(days=self.parameters["days_to_expiry"])
            expiry = self.get_option_expiration_after_date(target_date)
            
            # Calculate strike price
            if is_bullish:
                # Slightly OTM call
                strike = current_price * 1.02
                right = "CALL"
            else:
                # Slightly OTM put  
                strike = current_price * 0.98
                right = "PUT"
            
            # Round strike to nearest dollar
            strike = round(strike)
            
            # Create option asset
            option_asset = Asset(
                symbol=symbol,
                asset_type="option",
                expiration=expiry,
                strike=strike,
                right=right
            )
            
            # Get option price
            option_price = self.get_last_price(option_asset)
            
            if option_price and option_price > 0:
                # Calculate contracts (100 shares per contract)
                contracts = max(1, int(risk_amount / (option_price * 100)))
                
                # Create and submit order
                order = self.create_order(option_asset, contracts, "buy")
                self.submit_order(order)
                
                self.log_message(f"Entered {contracts} {right} contracts on {symbol} strike ${strike} at ${option_price}")
                
        except Exception as e:
            self.log_message(f"Error entering position on {symbol}: {e}")
    
    def should_exit_position(self, position):
        """
        Check if position should be exited
        """
        try:
            current_price = self.get_last_price(position.asset)
            if not current_price:
                return False
            
            # Calculate P&L percentage
            entry_price = position.avg_fill_price
            pnl_pct = (current_price - entry_price) / entry_price
            
            # Time-based exit (5 days before expiration)
            if hasattr(position.asset, 'expiration'):
                days_to_exp = (position.asset.expiration - self.get_datetime().date()).days
                if days_to_exp <= 5:
                    return True
            
            # Profit target
            if pnl_pct >= self.parameters["profit_target_pct"]:
                return True
                
            # Stop loss
            if pnl_pct <= -self.parameters["stop_loss_pct"]:
                return True
                
            return False
            
        except Exception as e:
            self.log_message(f"Error checking exit: {e}")
            return False

if __name__ == "__main__":
    import pandas as pd
    
    is_live = False
    
    if is_live:
        # Live trading with Tradier
        from lumibot.brokers import Tradier
        from lumibot.traders import Trader
        
        trader = Trader()
        broker = Tradier(TRADIER_CONFIG)
        strategy = DrBOptionsStrategy(broker=broker)
        
        trader.add_strategy(strategy)
        strategy_executors = trader.run_all()
    else:
        # Backtesting with Polygon
        from lumibot.backtesting import PolygonDataBacktesting
        
        backtesting_start = datetime(2023, 1, 1)
        backtesting_end = datetime(2024, 1, 1)
        
        # Trading fees for options
        trading_fee = TradingFee(percent_fee=0.001)
        
        DrBOptionsStrategy.backtest(
            PolygonDataBacktesting,
            backtesting_start,
            backtesting_end,
            benchmark_asset="SPY",
            buy_trading_fees=[trading_fee],
            sell_trading_fees=[trading_fee],
            polygon_api_key=POLYGON_CONFIG["API_KEY"],
            polygon_has_paid_subscription=POLYGON_CONFIG["IS_PAID_SUBSCRIPTION"]
        )
