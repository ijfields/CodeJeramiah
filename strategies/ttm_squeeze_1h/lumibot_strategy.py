import os
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from pathlib import Path

from lumibot.backtesting import PolygonDataBacktesting
from lumibot.entities import Asset, TradingFee
from lumibot.strategies.strategy import Strategy
from lumibot.traders import Trader

from credentials import IS_BACKTESTING

class TtmSqueeze1hStrategy(Strategy):
    parameters = {
        "risk_per_trade": 0.02,
        "max_positions": 3,
        "bollinger_period": 20,
        "bollinger_stddev": 2,
        "keltner_period": 20,
        "keltner_multiplier": 1.5,
        "rsi_period": 14,
        "rsi_threshold": 50,
        "timeframe": "1h",
    }

    def initialize(self, parameters=None):
        super().initialize(parameters)
        # No need to initialize indicators - we'll calculate them manually
        
    def calculate_bollinger_bands(self, prices, period=20, std_dev=2):
        """Calculate Bollinger Bands manually"""
        rolling_mean = prices.rolling(window=period).mean()
        rolling_std = prices.rolling(window=period).std()
        upper_band = rolling_mean + (rolling_std * std_dev)
        lower_band = rolling_mean - (rolling_std * std_dev)
        return upper_band, lower_band, rolling_mean
    
    def calculate_keltner_channels(self, high, low, close, period=20, multiplier=1.5):
        """Calculate Keltner Channels manually"""
        typical_price = (high + low + close) / 3
        ema = typical_price.ewm(span=period).mean()
        
        # True Range
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.ewm(span=period).mean()
        
        upper_kc = ema + (atr * multiplier)
        lower_kc = ema - (atr * multiplier)
        return upper_kc, lower_kc, ema
    
    def calculate_rsi(self, prices, period=14):
        """Calculate RSI manually"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def on_trading_iteration(self):
        # Get SPY as default asset if universe not set
        assets = getattr(self, 'universe', [Asset(symbol="SPY", asset_type="stock")])
        
        for asset in assets:
            # Get historical data using Lumibot's method
            bars = self.get_historical_prices(asset, 200, "minute") # Increased lookback for hourly indicators
            if bars is None or bars.df.empty:
                continue
                
            # Resample to 1-hour timeframe for indicator calculation
            df = bars.df.resample('1H').agg({
                'open': 'first',
                'high': 'max',
                'low': 'min',
                'close': 'last',
                'volume': 'sum'
            }).dropna()
            
            # Calculate indicators manually
            bb_upper, bb_lower, bb_middle = self.calculate_bollinger_bands(
                df['close'], 
                self.parameters["bollinger_period"], 
                self.parameters["bollinger_stddev"]
            )
            
            kc_upper, kc_lower, kc_middle = self.calculate_keltner_channels(
                df['high'], df['low'], df['close'],
                self.parameters["keltner_period"],
                self.parameters["keltner_multiplier"]
            )
            
            rsi = self.calculate_rsi(df['close'], self.parameters["rsi_period"])
            
            # Get current values (last row)
            if len(df) < max(self.parameters["bollinger_period"], self.parameters["keltner_period"], self.parameters["rsi_period"]) + 1:
                continue
                
            current_bb_upper = bb_upper.iloc[-1]
            current_bb_lower = bb_lower.iloc[-1]
            current_kc_upper = kc_upper.iloc[-1]
            current_kc_lower = kc_lower.iloc[-1]
            current_rsi = rsi.iloc[-1]
            
            # Previous values for squeeze release detection
            prev_bb_upper = bb_upper.iloc[-2]
            prev_bb_lower = bb_lower.iloc[-2]
            prev_kc_upper = kc_upper.iloc[-2]
            prev_kc_lower = kc_lower.iloc[-2]

            last_price = self.get_last_price(asset)

            # Check for TTM Squeeze
            current_squeeze = (current_bb_lower > current_kc_lower and current_bb_upper < current_kc_upper)
            prev_squeeze = (prev_bb_lower > prev_kc_lower and prev_bb_upper < prev_kc_upper)
            
            # Squeeze release: was in squeeze, now not in squeeze
            squeeze_release = prev_squeeze and not current_squeeze
            
            if squeeze_release and not pd.isna(current_rsi):
                # Check RSI for direction
                if current_rsi > self.parameters["rsi_threshold"]:
                    self.enter_long_position(asset, last_price)
                elif current_rsi < self.parameters["rsi_threshold"]:
                    self.enter_short_position(asset, last_price)

            self.manage_positions(asset, last_price)

    def enter_long_position(self, asset, price):
        """Enter a long position with proper risk management"""
        if self.get_cash() < price * 100:  # Need cash for at least 100 shares
            return
            
        # Calculate position size based on risk
        account_value = self.get_portfolio_value()
        risk_amount = account_value * self.parameters["risk_per_trade"]
        stop_loss_distance = price * 0.02  # 2% stop loss
        shares = int(risk_amount / stop_loss_distance)
        shares = min(shares, self.parameters["max_positions"] * 100)  # Max position limit
        
        if shares > 0:
            order = self.create_order(asset, shares, "buy")
            self.submit_order(order)

    def enter_short_position(self, asset, price):
        """Enter a short position with proper risk management"""
        # Calculate position size based on risk
        account_value = self.get_portfolio_value()
        risk_amount = account_value * self.parameters["risk_per_trade"]
        stop_loss_distance = price * 0.02  # 2% stop loss
        shares = int(risk_amount / stop_loss_distance)
        shares = min(shares, self.parameters["max_positions"] * 100)  # Max position limit
        
        if shares > 0:
            order = self.create_order(asset, shares, "sell")
            self.submit_order(order)

    def manage_positions(self, asset, current_price):
        """Manage existing positions with time-based and profit target exits"""
        positions = self.get_positions()
        
        for position in positions:
            if position.asset == asset and position.quantity != 0:
                # Time-based exit (4 hours / 4 iterations for hourly data)
                # This is simplified - in real implementation you'd track entry time
                
                # Profit target exit (2:1 risk/reward)
                if position.quantity > 0:  # Long position
                    profit_target = position.avg_fill_price * 1.04  # 4% profit target (2x the 2% risk)
                    if current_price >= profit_target:
                        order = self.create_order(asset, abs(position.quantity), "sell")
                        self.submit_order(order)
                elif position.quantity < 0:  # Short position
                    profit_target = position.avg_fill_price * 0.96  # 4% profit target
                    if current_price <= profit_target:
                        order = self.create_order(asset, abs(position.quantity), "buy")
                        self.submit_order(order)

if __name__ == "__main__":
    if not IS_BACKTESTING:
        trader = Trader()
        from lumibot.brokers import Tradier
        from credentials import TRADIER_CONFIG

        broker = Tradier(TRADIER_CONFIG)

        strategy = TtmSqueeze1hStrategy(
            broker=broker,
            discord_webhook_url=os.environ.get("DISCORD_WEBHOOK_URL"),
            account_history_db_connection_str=os.environ.get("ACCOUNT_HISTORY_DB_CONNECTION_STR"),
        )
        trader.add_strategy(strategy)
        trader.run_all()

    else:
        from credentials import POLYGON_CONFIG

        backtesting_start = datetime(2023, 6, 1)
        backtesting_end = datetime(2023, 8, 1)
        trading_fee = TradingFee(percent_fee=0.001)

        TtmSqueeze1hStrategy.backtest(
            PolygonDataBacktesting,
            backtesting_start,
            backtesting_end,
            benchmark_asset="SPY",
            buy_trading_fees=[trading_fee],
            sell_trading_fees=[trading_fee],
            data_folder=Path(os.environ.get("DATA_ROOT", "data/processed/stocks_min")),
            polygon_api_key=POLYGON_CONFIG["API_KEY"],
            polygon_has_paid_subscription=False,
            name="Ttm Squeeze 1H",
        )
