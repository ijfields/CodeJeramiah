from lumibot.strategies.strategy import Strategy
from lumibot.brokers import Alpaca
from lumibot.traders import Trader
from datetime import datetime, timedelta
import pandas as pd

class MomentumOptionsStrategy(Strategy):
    
    def initialize(self):
        """Initialize the strategy parameters"""
        self.sleeptime = "5M"  # Check every 5 minutes
        
        # Target symbols with weights
        self.chinese_stocks = {
            'BABA': 0.15, 'BIDU': 0.15, 'PDD': 0.10, 'NIO': 0.10, 
            'KWEB': 0.10, 'FXI': 0.05, 'YINN': 0.05
        }
        
        self.tech_stocks = {
            'NVDA': 0.08, 'AAPL': 0.08, 'QQQ': 0.05, 'PLTR': 0.04
        }
        
        self.other_stocks = {
            'SMCI': 0.03, 'SPY': 0.02
        }
        
        # Strategy parameters
        self.max_positions = 10
        self.position_size = 0.02  # 2% of portfolio per trade
        self.stop_loss_pct = 0.30  # 30% stop loss
        self.profit_target_pct = 2.0  # 200% profit target
        
        # Technical indicators
        self.momentum_period = 14
        self.volume_threshold = 2.0  # 2x average volume
        self.breakout_period = 20
        
        # Options parameters
        self.dte_min = 30  # Minimum days to expiration
        self.dte_max = 120  # Maximum days to expiration
        self.delta_min = 0.20  # Minimum delta for options
        self.delta_max = 0.80  # Maximum delta for options
        
    def on_trading_iteration(self):
        """Main trading logic executed every iteration"""
        
        # Get current positions
        positions = self.get_positions()
        
        # Check for exit signals on existing positions
        self.check_exits(positions)
        
        # Look for new entry opportunities if we have capacity
        if len(positions) < self.max_positions:
            self.scan_for_entries()
    
    def scan_for_entries(self):
        """Scan for momentum breakout opportunities"""
        all_symbols = {**self.chinese_stocks, **self.tech_stocks, **self.other_stocks}
        
        for symbol, weight in all_symbols.items():
            try:
                # Get market data
                bars = self.get_historical_prices(symbol, 30, "day")
                if bars is None or len(bars) < self.breakout_period:
                    continue
                
                current_price = self.get_last_price(symbol)
                if current_price is None:
                    continue
                
                # Check momentum signals
                if self.check_momentum_signal(symbol, bars, current_price):
                    self.enter_options_position(symbol, weight)
                    
            except Exception as e:
                self.log_message(f"Error scanning {symbol}: {e}")
    
    def check_momentum_signal(self, symbol, bars, current_price):
        """Check if stock shows momentum breakout signals"""
        
        # Calculate technical indicators
        highs = bars.df['high'].tail(self.breakout_period)
        lows = bars.df['low'].tail(self.breakout_period)
        volumes = bars.df['volume'].tail(self.breakout_period)
        closes = bars.df['close']
        
        # Breakout signal: price above recent high
        recent_high = highs.max()
        breakout_signal = current_price > recent_high * 1.02  # 2% above high
        
        # Volume confirmation
        avg_volume = volumes.mean()
        current_volume = volumes.iloc[-1]
        volume_signal = current_volume > avg_volume * self.volume_threshold
        
        # Momentum confirmation (RSI-like)
        price_changes = closes.pct_change().tail(self.momentum_period)
        momentum_score = price_changes.mean()
        momentum_signal = momentum_score > 0.02  # 2% average daily gain
        
        # Additional filters for Chinese stocks (check market hours)
        is_chinese = symbol in self.chinese_stocks
        if is_chinese:
            # Extra momentum check for Chinese stocks
            recent_performance = (current_price / closes.iloc[-5]) - 1
            momentum_signal = momentum_signal and recent_performance > 0.05
        
        return breakout_signal and volume_signal and momentum_signal
    
    def enter_options_position(self, symbol, weight):
        """Enter options position based on momentum signal"""
        
        try:
            # Get options chain
            options_chain = self.get_options_chains(symbol)
            if options_chain is None:
                return
            
            # Filter options by criteria
            suitable_options = self.filter_options(options_chain)
            if not suitable_options:
                return
            
            # Select best option (highest delta within range)
            best_option = self.select_best_option(suitable_options)
            if best_option is None:
                return
            
            # Calculate position size
            portfolio_value = self.get_portfolio_value()
            position_value = portfolio_value * self.position_size * weight
            
            # Calculate number of contracts
            option_price = best_option.get('last_price', 0)
            if option_price <= 0:
                return
            
            contracts = max(1, int(position_value / (option_price * 100)))
            
            # Create and submit order
            order = self.create_order(
                asset=best_option['asset'],
                quantity=contracts,
                side='buy'
            )
            
            self.submit_order(order)
            
            # Log the trade
            self.log_message(f"Entered {symbol} options position: {contracts} contracts @ ${option_price}")
            
        except Exception as e:
            self.log_message(f"Error entering position for {symbol}: {e}")
    
    def filter_options(self, options_chain):
        """Filter options based on strategy criteria"""
        suitable_options = []
        
        for expiry_date, options in options_chain.items():
            # Check DTE
            days_to_expiry = (expiry_date - datetime.now().date()).days
            if not (self.dte_min <= days_to_expiry <= self.dte_max):
                continue
            
            for option in options:
                # Check delta range
                delta = option.get('delta', 0)
                if not (self.delta_min <= abs(delta) <= self.delta_max):
                    continue
                
                # Prefer calls for momentum strategy
                if option.get('type') == 'call':
                    suitable_options.append(option)
        
        return suitable_options
    
    def select_best_option(self, options):
        """Select the best option from suitable candidates"""
        if not options:
            return None
        
        # Sort by delta (prefer higher delta for momentum)
        options_sorted = sorted(options, key=lambda x: x.get('delta', 0), reverse=True)
        return options_sorted
    
    def check_exits(self, positions):
        """Check exit conditions for existing positions"""
        
        for position in positions:
            try:
                symbol = position.symbol
                current_price = self.get_last_price(position.asset)
                
                if current_price is None:
                    continue
                
                # Calculate P&L
                entry_price = position.avg_fill_price
                pnl_pct = (current_price - entry_price) / entry_price
                
                # Check stop loss
                if pnl_pct <= -self.stop_loss_pct:
                    self.sell_position(position, "Stop Loss")
                
                # Check profit target
                elif pnl_pct >= self.profit_target_pct:
                    self.sell_position(position, "Profit Target")
                
                # Time-based exit (close to expiration)
                elif hasattr(position.asset, 'expiration'):
                    days_to_expiry = (position.asset.expiration - datetime.now().date()).days
                    if days_to_expiry <= 5:  # Close 5 days before expiry
                        self.sell_position(position, "Time Exit")
                        
            except Exception as e:
                self.log_message(f"Error checking exit for {position.symbol}: {e}")
    
    def sell_position(self, position, reason):
        """Sell a position with logging"""
        try:
            sell_order = self.create_order(
                asset=position.asset,
                quantity=position.quantity,
                side='sell'
            )
            
            self.submit_order(sell_order)
            self.log_message(f"Sold {position.symbol} - Reason: {reason}")
            
        except Exception as e:
            self.log_message(f"Error selling position {position.symbol}: {e}")
    
    def on_aborted_order(self, order, error_msg):
        """Handle aborted orders"""
        self.log_message(f"Order aborted: {order.asset.symbol} - {error_msg}")
    
    def on_partially_filled_order(self, order, price, quantity):
        """Handle partially filled orders"""
        self.log_message(f"Partial fill: {order.asset.symbol} - {quantity} @ ${price}")

# Strategy execution
if __name__ == "__main__":
    # Alpaca configuration
    ALPACA_CONFIG = {
        "API_KEY": "YOUR_ALPACA_API_KEY",
        "API_SECRET": "YOUR_ALPACA_SECRET",
        "PAPER": True  # Set to False for live trading
    }
    
    # Create trader and strategy
    trader = Trader()
    broker = Alpaca(ALPACA_CONFIG)
    strategy = MomentumOptionsStrategy(broker=broker)
    
    # Run the strategy
    trader.add_strategy(strategy)
    trader.run_all()
