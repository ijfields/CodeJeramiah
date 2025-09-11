import os
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

from lumibot.backtesting import PolygonDataBacktesting
from lumibot.entities import Asset, TradingFee
from lumibot.strategies.strategy import Strategy
from lumibot.traders import Trader

from credentials import IS_BACKTESTING, POLYGON_CONFIG

class TtmSqueezeStockScannerStrategy(Strategy):
    parameters = {
        "risk_per_trade": 0.02,
        "max_positions": 3,
        "max_symbols": 5,  # Maximum symbols to trade simultaneously
        "bollinger_period": 20,
        "bollinger_stddev": 2,
        "keltner_period": 20,
        "keltner_multiplier": 1.5,
        "rsi_period": 14,
        "rsi_threshold": 50,
        "atr_period": 14,
        "min_atr": 2.0,  # Dr. B's ATR filter
        "squeeze_dots_required": 5,  # Dr. B's 5-dot pattern
        "timeframe": "1h",
        "min_volume": 500000,  # Minimum daily volume for liquidity (Dr. B's spec)
        "min_price": 10.0,  # Minimum price to avoid penny stocks
        "max_price": 500.0,  # Maximum price for reasonable position sizing
    }

    def initialize(self, parameters=None):
        super().initialize(parameters)
        # Define universe of symbols to scan
        self.scan_universe = [
            "SPY", "QQQ", "IWM", "DIA",  # Major ETFs
            "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA",  # Tech
            "NVDA", "AMD", "INTC",  # Semiconductors
            "JPM", "BAC", "WFC",  # Financials
            "JNJ", "PFE", "UNH",  # Healthcare
            "XOM", "CVX", "COP",  # Energy
            "HD", "LOW", "COST",  # Consumer
        ]
        self.active_positions = {}  # Track active positions by symbol
        
        # Initialize strategy
        pass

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
        return upper_kc, lower_kc, ema, atr
    
    def calculate_atr(self, high, low, close, period=14):
        """Calculate Average True Range (ATR) - Dr. B's filter"""
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.ewm(span=period).mean()
        return atr
    
    def count_consecutive_squeeze_days(self, squeeze_signals, required_dots=5):
        """Count consecutive squeeze days - Dr. B's 5-dot pattern"""
        consecutive_count = 0
        for i in range(len(squeeze_signals) - 1, -1, -1):
            if squeeze_signals.iloc[i]:
                consecutive_count += 1
            else:
                break
        return consecutive_count >= required_dots
    
    def calculate_rsi(self, prices, period=14):
        """Calculate RSI manually"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def scan_for_opportunities(self):
        """Scan universe for TTM Squeeze opportunities"""
        opportunities = []
        
        for symbol in self.scan_universe:
            try:
                asset = Asset(symbol=symbol, asset_type="stock")
                
                # Get historical data
                bars = self.get_historical_prices(asset, 50, "day")
                if bars is None or bars.df.empty:
                    continue
                    
                df = bars.df
                
                # Basic filters
                current_price = df['close'].iloc[-1]
                current_volume = df['volume'].iloc[-1] if 'volume' in df.columns else 0
                
                # Skip if doesn't meet basic criteria
                if (current_price < self.parameters["min_price"] or 
                    current_price > self.parameters["max_price"] or
                    current_volume < self.parameters["min_volume"]):
                    continue
                
                # Calculate indicators
                bb_upper, bb_lower, bb_middle = self.calculate_bollinger_bands(
                    df['close'], 
                    self.parameters["bollinger_period"], 
                    self.parameters["bollinger_stddev"]
                )
                
                kc_upper, kc_lower, kc_middle, atr = self.calculate_keltner_channels(
                    df['high'], df['low'], df['close'],
                    self.parameters["keltner_period"],
                    self.parameters["keltner_multiplier"]
                )
                
                rsi = self.calculate_rsi(df['close'], self.parameters["rsi_period"])
                
                # Check for sufficient data
                if len(df) < max(self.parameters["bollinger_period"], 
                               self.parameters["keltner_period"], 
                               self.parameters["rsi_period"],
                               self.parameters["squeeze_dots_required"]) + 1:
                    continue
                
                # Dr. B's ATR filter
                current_atr = atr.iloc[-1]
                if current_atr < self.parameters["min_atr"]:
                    continue
                
                # Get current and previous values
                current_bb_upper = bb_upper.iloc[-1]
                current_bb_lower = bb_lower.iloc[-1]
                current_kc_upper = kc_upper.iloc[-1]
                current_kc_lower = kc_lower.iloc[-1]
                current_rsi = rsi.iloc[-1]
                
                prev_bb_upper = bb_upper.iloc[-2]
                prev_bb_lower = bb_lower.iloc[-2]
                prev_kc_upper = kc_upper.iloc[-2]
                prev_kc_lower = kc_lower.iloc[-2]
                
                # Dr. B's Squeeze Detection: Bollinger Bands INSIDE Keltner Channels
                squeeze_signals = (bb_upper <= kc_upper) & (bb_lower >= kc_lower)
                
                # Check for Dr. B's 5-dot consecutive squeeze pattern
                has_consecutive_squeeze = self.count_consecutive_squeeze_days(
                    squeeze_signals, self.parameters["squeeze_dots_required"]
                )
                
                if has_consecutive_squeeze and not pd.isna(current_rsi):
                    # Calculate signal strength
                    bb_width = current_bb_upper - current_bb_lower
                    kc_width = current_kc_upper - current_kc_lower
                    squeeze_intensity = bb_width / kc_width if kc_width > 0 else 1
                    
                    # Determine direction
                    if current_rsi > self.parameters["rsi_threshold"]:
                        direction = "LONG"
                        signal_strength = current_rsi / 100.0
                    else:
                        direction = "SHORT"
                        signal_strength = (100 - current_rsi) / 100.0
                    
                    opportunities.append({
                        'symbol': symbol,
                        'asset': asset,
                        'direction': direction,
                        'signal_strength': signal_strength,
                        'squeeze_intensity': squeeze_intensity,
                        'price': current_price,
                        'rsi': current_rsi,
                        'volume': current_volume
                    })
                    
            except Exception as e:
                # Skip symbols with errors
                continue
        
        # Sort by signal strength and return top opportunities
        opportunities.sort(key=lambda x: x['signal_strength'], reverse=True)
        return opportunities[:self.parameters["max_symbols"]]

    def on_trading_iteration(self):
        """Main trading logic with scanner"""
        # Scan for opportunities
        opportunities = self.scan_for_opportunities()
        
        # Process each opportunity
        for opp in opportunities:
            symbol = opp['symbol']
            asset = opp['asset']
            direction = opp['direction']
            
            # Skip if already have position in this symbol
            if symbol in self.active_positions:
                continue
            
            # Skip if at max positions
            if len(self.active_positions) >= self.parameters["max_positions"]:
                break
            
            # Enter position
            if direction == "LONG":
                self.enter_long_position(asset, opp['price'])
            else:
                self.enter_short_position(asset, opp['price'])
            
            # Track position
            self.active_positions[symbol] = {
                'entry_price': opp['price'],
                'direction': direction,
                'entry_time': self.get_datetime(),
                'signal_strength': opp['signal_strength']
            }
        
        # Manage existing positions
        self.manage_all_positions()

    def enter_long_position(self, asset, price):
        """Enter a long position with proper risk management"""
        if self.get_cash() < price * 100:  # Need cash for at least 100 shares
            return
            
        # Calculate position size based on risk
        account_value = self.get_portfolio_value()
        risk_amount = account_value * self.parameters["risk_per_trade"]
        stop_loss_distance = price * 0.02  # 2% stop loss
        shares = int(risk_amount / stop_loss_distance)
        shares = min(shares, 1000)  # Max 1000 shares per position
        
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
        shares = min(shares, 1000)  # Max 1000 shares per position
        
        if shares > 0:
            order = self.create_order(asset, shares, "sell")
            self.submit_order(order)

    def manage_all_positions(self):
        """Manage all active positions"""
        positions = self.get_positions()
        current_time = self.get_datetime()
        
        for position in positions:
            if position.quantity == 0:
                continue
                
            symbol = position.asset.symbol
            if symbol not in self.active_positions:
                continue
            
            # Time-based exit (4 hours)
            entry_data = self.active_positions[symbol]
            time_in_trade = current_time - entry_data['entry_time']
            if time_in_trade.total_seconds() > 4 * 3600:  # 4 hours
                self.close_position(position)
                del self.active_positions[symbol]
                continue

    def close_position(self, position):
        """Close a position"""
        if position.quantity > 0:
            order = self.create_order(position.asset, abs(position.quantity), "sell")
        else:
            order = self.create_order(position.asset, abs(position.quantity), "buy")
        self.submit_order(order)

if __name__ == "__main__":
    if not IS_BACKTESTING:
        trader = Trader()
        from lumibot.brokers import Tradier
        from credentials import TRADIER_CONFIG

        broker = Tradier(TRADIER_CONFIG)

        strategy = TtmSqueezeStockScannerStrategy(
            broker=broker,
            discord_webhook_url=os.environ.get("DISCORD_WEBHOOK_URL"),
            account_history_db_connection_str=os.environ.get("ACCOUNT_HISTORY_DB_CONNECTION_STR"),
        )
        trader.add_strategy(strategy)
        trader.run_all()

    else:
        backtesting_start = datetime(2023, 6, 1)
        backtesting_end = datetime(2023, 8, 1)
        trading_fee = TradingFee(percent_fee=0.001)

        TtmSqueezeStockScannerStrategy.backtest(
            PolygonDataBacktesting,
            backtesting_start,
            backtesting_end,
            benchmark_asset="SPY",
            buy_trading_fees=[trading_fee],
            sell_trading_fees=[trading_fee],
            polygon_api_key=POLYGON_CONFIG["API_KEY"],
            polygon_has_paid_subscription=True,
            name="Ttm Squeeze Stock Scanner",
        )
