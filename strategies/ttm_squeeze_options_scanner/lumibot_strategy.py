import os
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

from lumibot.backtesting import PolygonDataBacktesting
from lumibot.entities import Asset, TradingFee, Option
from lumibot.strategies.strategy import Strategy
from lumibot.traders import Trader

from credentials import IS_BACKTESTING, POLYGON_CONFIG

class TtmSqueezeOptionsScannerStrategy(Strategy):
    parameters = {
        "risk_per_trade": 0.02,
        "max_positions": 3,
        "max_symbols": 3,  # Maximum symbols to trade simultaneously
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
        "option_dte": 30,  # Days to expiration for options
        "option_delta_target": 0.30,  # Target delta for options
        "min_volume": 500000,  # Minimum daily volume for underlying (Dr. B's spec)
        "min_price": 10.0,  # Minimum underlying price
        "max_price": 500.0,  # Maximum underlying price
    }

    def initialize(self, parameters=None):
        super().initialize(parameters)
        # Define universe of underlying symbols to scan
        self.scan_universe = [
            "SPY", "QQQ", "IWM", "DIA",  # Major ETFs (most liquid options)
        ]
        self.active_positions = {}  # Track active positions by symbol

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

    def get_option_chain(self, underlying_symbol, expiration_date):
        """Get option chain for underlying symbol"""
        try:
            # This would need to be implemented based on your broker's API
            # For now, we'll create a placeholder that would work with real data
            underlying = Asset(symbol=underlying_symbol, asset_type="stock")
            
            # Get current price of underlying
            current_price = self.get_last_price(underlying)
            
            # Calculate strike prices around current price
            strikes = []
            for i in range(-5, 6):  # 5 strikes below and above current price
                strike = round(current_price + (i * 2), 0)  # $2 intervals
                if strike > 0:
                    strikes.append(strike)
            
            # Create option objects (this is simplified - real implementation would query broker)
            options = []
            for strike in strikes:
                # Call option
                call_option = Option(
                    symbol=f"{underlying_symbol}{expiration_date.strftime('%y%m%d')}C{int(strike)}",
                    underlying=underlying,
                    strike=strike,
                    expiration=expiration_date,
                    option_type="call"
                )
                options.append(call_option)
                
                # Put option
                put_option = Option(
                    symbol=f"{underlying_symbol}{expiration_date.strftime('%y%m%d')}P{int(strike)}",
                    underlying=underlying,
                    strike=strike,
                    expiration=expiration_date,
                    option_type="put"
                )
                options.append(put_option)
            
            return options
            
        except Exception as e:
            print(f"Error getting option chain for {underlying_symbol}: {e}")
            return []

    def find_best_option(self, underlying_symbol, direction, current_price):
        """Find the best option based on direction and current price"""
        try:
            # Calculate expiration date (30 DTE)
            expiration_date = datetime.now() + timedelta(days=self.parameters["option_dte"])
            
            # Get option chain
            options = self.get_option_chain(underlying_symbol, expiration_date)
            
            if not options:
                return None
            
            # Filter options by type and find best strike
            if direction == "LONG":
                # For long signal, buy calls
                call_options = [opt for opt in options if opt.option_type == "call"]
                
                # Find ATM or slightly OTM call
                best_option = None
                min_distance = float('inf')
                
                for option in call_options:
                    distance = abs(option.strike - current_price)
                    if distance < min_distance:
                        min_distance = distance
                        best_option = option
                
                return best_option
                
            else:  # SHORT
                # For short signal, buy puts
                put_options = [opt for opt in options if opt.option_type == "put"]
                
                # Find ATM or slightly OTM put
                best_option = None
                min_distance = float('inf')
                
                for option in put_options:
                    distance = abs(option.strike - current_price)
                    if distance < min_distance:
                        min_distance = distance
                        best_option = option
                
                return best_option
                
        except Exception as e:
            print(f"Error finding best option for {underlying_symbol}: {e}")
            return None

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
                
                kc_upper, kc_lower, kc_middle = self.calculate_keltner_channels(
                    df['high'], df['low'], df['close'],
                    self.parameters["keltner_period"],
                    self.parameters["keltner_multiplier"]
                )
                
                rsi = self.calculate_rsi(df['close'], self.parameters["rsi_period"])
                
                # Check for sufficient data
                if len(df) < max(self.parameters["bollinger_period"], 
                               self.parameters["keltner_period"], 
                               self.parameters["rsi_period"]) + 1:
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
                
                # Check for squeeze conditions
                current_squeeze = (current_bb_lower > current_kc_lower and 
                                 current_bb_upper < current_kc_upper)
                prev_squeeze = (prev_bb_lower > prev_kc_lower and 
                              prev_bb_upper < prev_kc_upper)
                
                # Squeeze release signal
                squeeze_release = prev_squeeze and not current_squeeze
                
                if squeeze_release and not pd.isna(current_rsi):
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
                    
                    # Find best option for this opportunity
                    best_option = self.find_best_option(symbol, direction, current_price)
                    
                    if best_option:
                        opportunities.append({
                            'symbol': symbol,
                            'asset': asset,
                            'option': best_option,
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
            option = opp['option']
            direction = opp['direction']
            
            # Skip if already have position in this symbol
            if symbol in self.active_positions:
                continue
            
            # Skip if at max positions
            if len(self.active_positions) >= self.parameters["max_positions"]:
                break
            
            # Enter option position
            self.enter_option_position(option, direction)
            
            # Track position
            self.active_positions[symbol] = {
                'option': option,
                'direction': direction,
                'entry_time': self.get_datetime(),
                'signal_strength': opp['signal_strength'],
                'underlying_price': opp['price']
            }
        
        # Manage existing positions
        self.manage_all_positions()

    def enter_option_position(self, option, direction):
        """Enter an option position"""
        try:
            # Get option price (this would be real market data in production)
            option_price = self.get_last_price(option)
            
            if option_price is None or option_price <= 0:
                print(f"Invalid option price for {option.symbol}")
                return
            
            # Calculate position size based on risk
            account_value = self.get_portfolio_value()
            risk_amount = account_value * self.parameters["risk_per_trade"]
            
            # For options, risk is the premium paid
            contracts = int(risk_amount / (option_price * 100))  # 100 shares per contract
            
            # Limit position size
            contracts = min(contracts, 10)  # Max 10 contracts per position
            
            if contracts > 0:
                # Buy the option
                order = self.create_order(option, contracts, "buy")
                self.submit_order(order)
                print(f"Entered {contracts} contracts of {option.symbol} at ${option_price:.2f}")
            
        except Exception as e:
            print(f"Error entering option position: {e}")

    def manage_all_positions(self):
        """Manage all active option positions"""
        positions = self.get_positions()
        current_time = self.get_datetime()
        
        for position in positions:
            if position.quantity == 0:
                continue
                
            # Check if this is an option position we're tracking
            symbol = position.asset.symbol
            if symbol not in self.active_positions:
                continue
            
            entry_data = self.active_positions[symbol]
            option = entry_data['option']
            
            # Get current option price
            current_option_price = self.get_last_price(option)
            if current_option_price is None:
                continue
            
            # Time-based exit (2 hours for options - faster than stocks)
            time_in_trade = current_time - entry_data['entry_time']
            if time_in_trade.total_seconds() > 2 * 3600:  # 2 hours
                self.close_option_position(position)
                del self.active_positions[symbol]
                continue
            
            # Profit target exit (50% profit on option premium)
            entry_option_price = entry_data.get('entry_option_price', current_option_price)
            if entry_option_price > 0:
                profit_pct = (current_option_price - entry_option_price) / entry_option_price
                
                if profit_pct >= 0.5:  # 50% profit target
                    self.close_option_position(position)
                    del self.active_positions[symbol]
                    continue
                    
                # Stop loss (25% loss on option premium)
                if profit_pct <= -0.25:  # 25% stop loss
                    self.close_option_position(position)
                    del self.active_positions[symbol]
                    continue

    def close_option_position(self, position):
        """Close an option position"""
        try:
            # Sell the option
            order = self.create_order(position.asset, abs(position.quantity), "sell")
            self.submit_order(order)
            print(f"Closed position in {position.asset.symbol}")
            
        except Exception as e:
            print(f"Error closing option position: {e}")

if __name__ == "__main__":
    if not IS_BACKTESTING:
        trader = Trader()
        from lumibot.brokers import Tradier
        from credentials import TRADIER_CONFIG

        broker = Tradier(TRADIER_CONFIG)

        strategy = TtmSqueezeOptionsScannerStrategy(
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

        # For options backtesting with Polygon flat files, we need to use mixed data sources
        # Stocks from Polygon, options from broker or flat files
        TtmSqueezeOptionsScannerStrategy.backtest(
            PolygonDataBacktesting,
            backtesting_start,
            backtesting_end,
            benchmark_asset="SPY",
            buy_trading_fees=[trading_fee],
            sell_trading_fees=[trading_fee],
            polygon_api_key=POLYGON_CONFIG["API_KEY"],
            polygon_has_paid_subscription=True,
            name="Ttm Squeeze Options Scanner",
        )
