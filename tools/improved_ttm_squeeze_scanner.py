import os
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple

from lumibot.backtesting import PolygonDataBacktesting
from lumibot.entities import Asset, TradingFee
from lumibot.strategies.strategy import Strategy
from lumibot.traders import Trader

from credentials import IS_BACKTESTING, POLYGON_CONFIG

class ImprovedTtmSqueezeScannerStrategy(Strategy):
    """
    Improved TTM Squeeze Scanner Strategy
    
    This strategy implements a scanner for TTM Squeeze setups based on:
    - 5-dot TTM Squeeze detection (like the GitHub implementation)
    - Bollinger Bands inside Keltner Channels (squeeze condition)
    - Bollinger Bands breaking outside Keltner Channels (squeeze release)
    - ATR volatility filtering (from TOS guide)
    - RSI momentum confirmation
    - Volume confirmation
    
    Based on Dr. B's TTM Squeeze methodology and best practices from:
    - GitHub: https://github.com/hackingthemarkets/ttm-squeeze
    - TOS Step-by-Step Guide
    """
    
    parameters = {
        # Risk Management
        "risk_per_trade": 0.02,  # 2% risk per trade
        "max_positions": 3,      # Maximum concurrent positions
        "max_symbols": 5,        # Maximum symbols to scan
        
        # TTM Squeeze Parameters (5-dot system)
        "bollinger_period": 20,
        "bollinger_stddev": 2,
        "keltner_period": 20,
        "keltner_multiplier": 1.5,
        "squeeze_dots_required": 5,  # Number of squeeze dots required (from TOS guide)
        
        # ATR Volatility Filter (from TOS guide)
        "atr_period": 14,
        "min_atr": 2.0,  # Minimum ATR value (from TOS guide)
        
        # Momentum Parameters
        "rsi_period": 14,
        "rsi_oversold": 30,
        "rsi_overbought": 70,
        "rsi_threshold": 50,
        
        # Volume Parameters
        "volume_period": 20,
        "min_volume_multiplier": 1.5,  # Volume must be 1.5x average
        
        # Filters (from TOS guide)
        "min_volume": 500000,    # Minimum average volume (from TOS guide)
        "min_price": 10.0,       # Minimum price (from TOS guide)
        "max_price": 500.0,      # Maximum price
        
        # Timeframes
        "primary_timeframe": "1h",
        "scan_timeframe": "1d",  # Daily aggregation (from TOS guide)
        
        # Exit Parameters
        "stop_loss_pct": 0.02,   # 2% stop loss
        "profit_target_pct": 0.04,  # 4% profit target
        "max_hold_time": 4,      # Maximum hold time in hours
        "trailing_stop": True,
        "trailing_stop_pct": 0.01,  # 1% trailing stop
    }

    def initialize(self, parameters=None):
        super().initialize(parameters)
        
        # Define universe of symbols to scan (focus on optionable stocks like TOS guide)
        self.scan_universe = [
            # Major ETFs (highly liquid)
            "SPY", "QQQ", "IWM", "DIA", "XLF", "XLK", "XLE", "XLV", "XLI", "XLP",
            
            # Tech Giants (high volume, optionable)
            "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "META", "NVDA", "AMD", "INTC", "NFLX",
            
            # Financials (high volume, optionable)
            "JPM", "BAC", "WFC", "GS", "MS", "C", "USB", "PNC", "TFC", "COF",
            
            # Healthcare (high volume, optionable)
            "JNJ", "PFE", "UNH", "ABBV", "MRK", "TMO", "ABT", "DHR", "BMY", "AMGN",
            
            # Consumer (high volume, optionable)
            "HD", "LOW", "COST", "WMT", "TGT", "MCD", "SBUX", "NKE", "DIS", "CMCSA",
            
            # Energy (high volume, optionable)
            "XOM", "CVX", "COP", "EOG", "SLB", "PSX", "VLO", "MPC", "HAL", "BKR",
            
            # Industrials (high volume, optionable)
            "BA", "CAT", "MMM", "GE", "HON", "UPS", "FDX", "RTX", "LMT", "NOC",
        ]
        
        self.active_positions = {}  # Track active positions by symbol
        self.scan_results = []      # Store scan results
        self.last_scan_time = None
        
        # Initialize strategy
        print(f"[green]Improved TTM Squeeze Scanner initialized with {len(self.scan_universe)} symbols[/green]")
        print(f"[blue]Using {self.parameters['squeeze_dots_required']}-dot squeeze detection[/blue]")
        print(f"[blue]ATR filter: minimum {self.parameters['min_atr']} (period {self.parameters['atr_period']})[/blue]")

    def calculate_bollinger_bands(self, prices, period=20, std_dev=2):
        """Calculate Bollinger Bands"""
        rolling_mean = prices.rolling(window=period).mean()
        rolling_std = prices.rolling(window=period).std()
        upper_band = rolling_mean + (rolling_std * std_dev)
        lower_band = rolling_mean - (rolling_std * std_dev)
        return upper_band, lower_band, rolling_mean
    
    def calculate_keltner_channels(self, high, low, close, period=20, multiplier=1.5):
        """Calculate Keltner Channels"""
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
    
    def calculate_atr(self, high, low, close, period=14):
        """Calculate Average True Range (from TOS guide)"""
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(window=period).mean()
        return atr
    
    def calculate_rsi(self, prices, period=14):
        """Calculate RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def calculate_volume_ratio(self, volume, period=20):
        """Calculate volume ratio vs average"""
        avg_volume = volume.rolling(window=period).mean()
        return volume / avg_volume

    def detect_squeeze_condition(self, bb_upper, bb_lower, kc_upper, kc_lower):
        """Detect TTM Squeeze condition (Bollinger Bands inside Keltner Channels)"""
        # Squeeze: Bollinger Bands are inside Keltner Channels
        squeeze = (bb_lower > kc_lower) & (bb_upper < kc_upper)
        return squeeze
    
    def count_squeeze_dots(self, squeeze_condition, lookback=20):
        """Count consecutive squeeze dots (like the 5-dot system from TOS guide)"""
        squeeze_dots = []
        for i in range(len(squeeze_condition)):
            if i < lookback:
                # Count squeeze dots in available data
                dots = squeeze_condition.iloc[max(0, i-lookback+1):i+1].sum()
            else:
                # Count squeeze dots in lookback window
                dots = squeeze_condition.iloc[i-lookback+1:i+1].sum()
            squeeze_dots.append(dots)
        return pd.Series(squeeze_dots, index=squeeze_condition.index)
    
    def detect_squeeze_release(self, bb_upper, bb_lower, kc_upper, kc_lower, squeeze_dots):
        """Detect TTM Squeeze release with dot count requirement"""
        # Previous squeeze condition
        prev_squeeze = self.detect_squeeze_condition(
            bb_upper.shift(1), bb_lower.shift(1), 
            kc_upper.shift(1), kc_lower.shift(1)
        )
        
        # Current non-squeeze condition
        current_squeeze = self.detect_squeeze_condition(bb_upper, bb_lower, kc_upper, kc_lower)
        
        # Release: was in squeeze, now not in squeeze, and had enough squeeze dots
        release = prev_squeeze & ~current_squeeze & (squeeze_dots >= self.parameters['squeeze_dots_required'])
        return release
    
    def get_squeeze_direction(self, close, bb_upper, bb_lower, kc_upper, kc_lower):
        """Determine squeeze release direction"""
        # If price breaks above upper bands, bullish
        bullish_break = close > bb_upper
        bullish_break = bullish_break | (close > kc_upper)
        
        # If price breaks below lower bands, bearish
        bearish_break = close < bb_lower
        bearish_break = bearish_break | (close < kc_lower)
        
        if bullish_break.iloc[-1]:
            return "LONG"
        elif bearish_break.iloc[-1]:
            return "SHORT"
        else:
            return "NEUTRAL"

    def scan_symbol(self, symbol):
        """Scan a single symbol for TTM Squeeze opportunities"""
        try:
            asset = Asset(symbol=symbol, asset_type="stock")
            
            # Get historical data (more data for better squeeze detection)
            bars = self.get_historical_prices(asset, 100, self.parameters["scan_timeframe"])
            if bars is None or bars.df.empty:
                return None
                
            df = bars.df
            
            # Basic filters (from TOS guide)
            current_price = df['close'].iloc[-1]
            current_volume = df['volume'].iloc[-1] if 'volume' in df.columns else 0
            
            # Skip if doesn't meet basic criteria
            if (current_price < self.parameters["min_price"] or 
                current_price > self.parameters["max_price"] or
                current_volume < self.parameters["min_volume"]):
                return None
            
            # Calculate indicators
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
            
            # Calculate ATR (from TOS guide)
            atr = self.calculate_atr(df['high'], df['low'], df['close'], self.parameters["atr_period"])
            
            rsi = self.calculate_rsi(df['close'], self.parameters["rsi_period"])
            volume_ratio = self.calculate_volume_ratio(df['volume'], self.parameters["volume_period"])
            
            # Check for sufficient data
            min_periods = max(self.parameters["bollinger_period"], 
                            self.parameters["keltner_period"], 
                            self.parameters["rsi_period"],
                            self.parameters["atr_period"]) + 1
            
            if len(df) < min_periods:
                return None
            
            # Get current values
            current_bb_upper = bb_upper.iloc[-1]
            current_bb_lower = bb_lower.iloc[-1]
            current_kc_upper = kc_upper.iloc[-1]
            current_kc_lower = kc_lower.iloc[-1]
            current_atr = atr.iloc[-1]
            current_rsi = rsi.iloc[-1]
            current_volume_ratio = volume_ratio.iloc[-1]
            
            # ATR filter (from TOS guide)
            if current_atr < self.parameters["min_atr"]:
                return None
            
            # Detect squeeze condition and count dots
            squeeze_condition = self.detect_squeeze_condition(bb_upper, bb_lower, kc_upper, kc_lower)
            squeeze_dots = self.count_squeeze_dots(squeeze_condition)
            
            # Check for squeeze release with dot requirement
            squeeze_release = self.detect_squeeze_release(bb_upper, bb_lower, kc_upper, kc_lower, squeeze_dots)
            
            if squeeze_release.iloc[-1]:
                # Determine direction
                direction = self.get_squeeze_direction(
                    df['close'], bb_upper, bb_lower, kc_upper, kc_lower
                )
                
                if direction == "NEUTRAL":
                    return None
                
                # Calculate signal strength
                signal_strength = self.calculate_signal_strength(
                    current_rsi, current_volume_ratio, current_atr, direction
                )
                
                # Calculate squeeze intensity
                bb_width = current_bb_upper - current_bb_lower
                kc_width = current_kc_upper - current_kc_lower
                squeeze_intensity = bb_width / kc_width if kc_width > 0 else 1
                
                return {
                    'symbol': symbol,
                    'asset': asset,
                    'direction': direction,
                    'signal_strength': signal_strength,
                    'squeeze_intensity': squeeze_intensity,
                    'squeeze_dots': squeeze_dots.iloc[-1],
                    'price': current_price,
                    'rsi': current_rsi,
                    'atr': current_atr,
                    'volume_ratio': current_volume_ratio,
                    'volume': current_volume,
                    'bb_upper': current_bb_upper,
                    'bb_lower': current_bb_lower,
                    'kc_upper': current_kc_upper,
                    'kc_lower': current_kc_lower
                }
            
            return None
            
        except Exception as e:
            print(f"[red]Error scanning {symbol}: {e}[/red]")
            return None

    def calculate_signal_strength(self, rsi, volume_ratio, atr, direction):
        """Calculate signal strength based on RSI, volume, and ATR"""
        # Base strength from RSI
        if direction == "LONG":
            rsi_strength = min(rsi / 100.0, 1.0)
        else:  # SHORT
            rsi_strength = min((100 - rsi) / 100.0, 1.0)
        
        # Volume confirmation
        volume_strength = min(volume_ratio / self.parameters["min_volume_multiplier"], 1.0)
        
        # ATR strength (higher ATR = stronger signal)
        atr_strength = min(atr / self.parameters["min_atr"], 1.0)
        
        # Combined strength (weighted average)
        signal_strength = (rsi_strength * 0.5) + (volume_strength * 0.3) + (atr_strength * 0.2)
        return signal_strength

    def scan_for_opportunities(self):
        """Scan universe for TTM Squeeze opportunities"""
        opportunities = []
        current_time = self.get_datetime()
        
        # Only scan every hour to avoid excessive API calls
        if (self.last_scan_time is None or 
            (current_time - self.last_scan_time).total_seconds() > 3600):
            
            print(f"[blue]Scanning {len(self.scan_universe)} symbols for TTM Squeeze opportunities...[/blue]")
            print(f"[blue]Looking for {self.parameters['squeeze_dots_required']}-dot squeeze releases with ATR >= {self.parameters['min_atr']}[/blue]")
            
            for symbol in self.scan_universe:
                opportunity = self.scan_symbol(symbol)
                if opportunity:
                    opportunities.append(opportunity)
            
            # Sort by signal strength
            opportunities.sort(key=lambda x: x['signal_strength'], reverse=True)
            
            # Limit to top opportunities
            opportunities = opportunities[:self.parameters["max_symbols"]]
            
            self.scan_results = opportunities
            self.last_scan_time = current_time
            
            print(f"[green]Found {len(opportunities)} TTM Squeeze opportunities[/green]")
            
            # Display top opportunities
            for i, opp in enumerate(opportunities[:3]):
                print(f"[yellow]{i+1}. {opp['symbol']} ({opp['direction']}) - "
                      f"Strength: {opp['signal_strength']:.2f}, "
                      f"Dots: {opp['squeeze_dots']}, "
                      f"ATR: {opp['atr']:.2f}[/yellow]")
        
        return self.scan_results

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
                self.enter_long_position(asset, opp)
            else:
                self.enter_short_position(asset, opp)
            
            # Track position
            self.active_positions[symbol] = {
                'entry_price': opp['price'],
                'direction': direction,
                'entry_time': self.get_datetime(),
                'signal_strength': opp['signal_strength'],
                'squeeze_dots': opp['squeeze_dots'],
                'atr': opp['atr'],
                'stop_loss': self.calculate_stop_loss(opp['price'], direction),
                'profit_target': self.calculate_profit_target(opp['price'], direction)
            }
        
        # Manage existing positions
        self.manage_all_positions()

    def calculate_stop_loss(self, entry_price, direction):
        """Calculate stop loss price"""
        if direction == "LONG":
            return entry_price * (1 - self.parameters["stop_loss_pct"])
        else:
            return entry_price * (1 + self.parameters["stop_loss_pct"])

    def calculate_profit_target(self, entry_price, direction):
        """Calculate profit target price"""
        if direction == "LONG":
            return entry_price * (1 + self.parameters["profit_target_pct"])
        else:
            return entry_price * (1 - self.parameters["profit_target_pct"])

    def enter_long_position(self, asset, opp):
        """Enter a long position with proper risk management"""
        if self.get_cash() < opp['price'] * 100:  # Need cash for at least 100 shares
            return
            
        # Calculate position size based on risk
        account_value = self.get_portfolio_value()
        risk_amount = account_value * self.parameters["risk_per_trade"]
        stop_loss_distance = opp['price'] * self.parameters["stop_loss_pct"]
        shares = int(risk_amount / stop_loss_distance)
        shares = min(shares, 1000)  # Max 1000 shares per position
        
        if shares > 0:
            order = self.create_order(asset, shares, "buy")
            self.submit_order(order)
            print(f"[green]Entered LONG {shares} shares of {opp['symbol']} at ${opp['price']:.2f}[/green]")
            print(f"[blue]Squeeze dots: {opp['squeeze_dots']}, ATR: {opp['atr']:.2f}[/blue]")

    def enter_short_position(self, asset, opp):
        """Enter a short position with proper risk management"""
        # Calculate position size based on risk
        account_value = self.get_portfolio_value()
        risk_amount = account_value * self.parameters["risk_per_trade"]
        stop_loss_distance = opp['price'] * self.parameters["stop_loss_pct"]
        shares = int(risk_amount / stop_loss_distance)
        shares = min(shares, 1000)  # Max 1000 shares per position
        
        if shares > 0:
            order = self.create_order(asset, shares, "sell")
            self.submit_order(order)
            print(f"[red]Entered SHORT {shares} shares of {opp['symbol']} at ${opp['price']:.2f}[/red]")
            print(f"[blue]Squeeze dots: {opp['squeeze_dots']}, ATR: {opp['atr']:.2f}[/blue]")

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
            
            # Get current price
            current_price = self.get_last_price(position.asset)
            if current_price is None:
                continue
            
            entry_data = self.active_positions[symbol]
            
            # Check time-based exit
            time_in_trade = current_time - entry_data['entry_time']
            if time_in_trade.total_seconds() > self.parameters["max_hold_time"] * 3600:
                self.close_position(position, "Time exit")
                del self.active_positions[symbol]
                continue
            
            # Check stop loss
            if self.check_stop_loss(position, current_price, entry_data):
                self.close_position(position, "Stop loss")
                del self.active_positions[symbol]
                continue
            
            # Check profit target
            if self.check_profit_target(position, current_price, entry_data):
                self.close_position(position, "Profit target")
                del self.active_positions[symbol]
                continue
            
            # Update trailing stop if enabled
            if self.parameters["trailing_stop"]:
                self.update_trailing_stop(position, current_price, entry_data)

    def check_stop_loss(self, position, current_price, entry_data):
        """Check if stop loss has been hit"""
        stop_loss = entry_data['stop_loss']
        
        if entry_data['direction'] == "LONG":
            return current_price <= stop_loss
        else:  # SHORT
            return current_price >= stop_loss

    def check_profit_target(self, position, current_price, entry_data):
        """Check if profit target has been hit"""
        profit_target = entry_data['profit_target']
        
        if entry_data['direction'] == "LONG":
            return current_price >= profit_target
        else:  # SHORT
            return current_price <= profit_target

    def update_trailing_stop(self, position, current_price, entry_data):
        """Update trailing stop"""
        if entry_data['direction'] == "LONG":
            new_stop = current_price * (1 - self.parameters["trailing_stop_pct"])
            if new_stop > entry_data['stop_loss']:
                entry_data['stop_loss'] = new_stop
        else:  # SHORT
            new_stop = current_price * (1 + self.parameters["trailing_stop_pct"])
            if new_stop < entry_data['stop_loss']:
                entry_data['stop_loss'] = new_stop

    def close_position(self, position, reason=""):
        """Close a position"""
        if position.quantity > 0:
            order = self.create_order(position.asset, abs(position.quantity), "sell")
        else:
            order = self.create_order(position.asset, abs(position.quantity), "buy")
        self.submit_order(order)
        print(f"[yellow]Closed position in {position.asset.symbol}: {reason}[/yellow]")

if __name__ == "__main__":
    if not IS_BACKTESTING:
        trader = Trader()
        from lumibot.brokers import Tradier
        from credentials import TRADIER_CONFIG

        broker = Tradier(TRADIER_CONFIG)

        strategy = ImprovedTtmSqueezeScannerStrategy(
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

        ImprovedTtmSqueezeScannerStrategy.backtest(
            PolygonDataBacktesting,
            backtesting_start,
            backtesting_end,
            benchmark_asset="SPY",
            buy_trading_fees=[trading_fee],
            sell_trading_fees=[trading_fee],
            polygon_api_key=POLYGON_CONFIG["API_KEY"],
            polygon_has_paid_subscription=True,
            name="Improved TTM Squeeze Scanner",
        )
