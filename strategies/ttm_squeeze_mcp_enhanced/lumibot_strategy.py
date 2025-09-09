import os
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

from lumibot.backtesting import PolygonDataBacktesting
from lumibot.entities import Asset, TradingFee, Option
from lumibot.strategies.strategy import Strategy
from lumibot.traders import Trader

from credentials import IS_BACKTESTING, POLYGON_CONFIG

# Import MCP integration
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root / "libs" / "lumibot_helpers"))
from polygon_mcp_integration import MCPEnhancedStrategy

class TtmSqueezeMCPEnhancedStrategy(Strategy, MCPEnhancedStrategy):
    """
    TTM Squeeze Options Scanner Strategy with MCP Enhancement
    
    Features:
    - Real-time market data validation via MCP server
    - News sentiment integration for trade decisions
    - Market status checking before trades
    - Enhanced data validation and consistency checks
    """
    
    parameters = {
        "risk_per_trade": 0.02,
        "max_positions": 3,
        "max_symbols": 3,
        "bollinger_period": 20,
        "bollinger_stddev": 2,
        "keltner_period": 20,
        "keltner_multiplier": 1.5,
        "rsi_period": 14,
        "rsi_threshold": 50,
        "timeframe": "1h",
        "option_dte": 30,
        "option_delta_target": 0.30,
        "min_volume": 1000000,
        "min_price": 10.0,
        "max_price": 500.0,
        
        # MCP Enhancement Parameters
        "enable_mcp": True,
        "mcp_sentiment_threshold": -0.3,  # Block trades below this sentiment
        "mcp_validation_enabled": True,
        "require_market_open": True,
    }

    def initialize(self, parameters=None):
        super().initialize(parameters)
        
        # Initialize MCP integration
        self.init_mcp_integration(enable_mcp=self.parameters.get("enable_mcp", True))
        
        # Define universe of underlying symbols to scan
        self.scan_universe = [
            "SPY", "QQQ", "IWM", "DIA",  # Major ETFs (most liquid options)
            "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA",  # Large cap tech
            "JPM", "BAC", "XLF",  # Financial sector
        ]
        
        self.active_positions = {}
        self.last_scan_time = None
        self.scan_frequency_hours = 4  # Scan every 4 hours
        
        # MCP-specific tracking
        self.mcp_blocked_trades = {}  # Track trades blocked by MCP
        self.mcp_accelerated_exits = {}  # Track exits accelerated by MCP
        
        self.log_message(f"TTM Squeeze MCP Enhanced Strategy initialized")
        self.log_message(f"MCP enabled: {self.parameters.get('enable_mcp')}")
        self.log_message(f"Universe: {len(self.scan_universe)} symbols")

    def on_trading_iteration(self):
        """Main trading logic with MCP enhancements"""
        current_time = self.get_datetime()
        
        # MCP-enhanced market status check
        if self.parameters.get("require_market_open", True):
            market_context = self.get_mcp_market_context("SPY")  # Use SPY as market proxy
            if not market_context.get("market_open", True):
                self.log_message("Market closed - skipping iteration")
                return
        
        # Periodic universe scan
        if self._should_scan_universe(current_time):
            self._scan_and_update_universe()
            self.last_scan_time = current_time
        
        # Process existing positions
        self._manage_existing_positions()
        
        # Look for new opportunities
        if len(self.active_positions) < self.parameters["max_symbols"]:
            self._scan_for_new_opportunities()

    def _should_scan_universe(self, current_time):
        """Check if it's time to scan the universe"""
        if self.last_scan_time is None:
            return True
        
        time_since_scan = current_time - self.last_scan_time
        return time_since_scan >= timedelta(hours=self.scan_frequency_hours)

    def _scan_and_update_universe(self):
        """Scan universe for TTM Squeeze setups with MCP validation"""
        self.log_message("Starting MCP-enhanced universe scan...")
        
        squeeze_candidates = []
        
        for symbol in self.scan_universe:
            if symbol in self.active_positions:
                continue
            
            try:
                # Get market context first
                market_context = self.get_mcp_market_context(symbol)
                
                # Check basic criteria
                if not self._meets_basic_criteria(symbol):
                    continue
                
                # Technical analysis
                squeeze_data = self._analyze_ttm_squeeze(symbol)
                if not squeeze_data["is_squeezed"]:
                    continue
                
                # MCP-enhanced validation
                mcp_decision = self.mcp_enhanced_entry_signal(symbol, True)
                
                if not mcp_decision:
                    self.mcp_blocked_trades[symbol] = {
                        "timestamp": self.get_datetime(),
                        "reason": "MCP blocked entry",
                        "market_context": market_context
                    }
                    self.log_message(f"MCP blocked trade entry for {symbol}")
                    continue
                
                # Add to candidates
                candidate = {
                    "symbol": symbol,
                    "squeeze_data": squeeze_data,
                    "market_context": market_context,
                    "priority_score": self._calculate_mcp_priority_score(symbol, squeeze_data, market_context)
                }
                
                squeeze_candidates.append(candidate)
                
            except Exception as e:
                self.log_message(f"Error scanning {symbol}: {e}")
        
        # Sort by priority and log results
        squeeze_candidates.sort(key=lambda x: x["priority_score"], reverse=True)
        
        self.log_message(f"Found {len(squeeze_candidates)} MCP-validated squeeze candidates")
        
        for candidate in squeeze_candidates[:3]:  # Log top 3
            self.log_message(f"  {candidate['symbol']}: Priority {candidate['priority_score']:.2f}, "
                           f"Sentiment: {candidate['market_context'].get('news_sentiment', 0):.2f}")

    def _calculate_mcp_priority_score(self, symbol: str, squeeze_data: Dict, market_context: Dict) -> float:
        """Calculate priority score with MCP intelligence"""
        base_score = squeeze_data.get("momentum_score", 0) * 10
        
        # News sentiment bonus/penalty
        sentiment = market_context.get("news_sentiment", 0)
        sentiment_bonus = sentiment * 20  # Scale sentiment impact
        
        # Volume and volatility factors
        volume_factor = squeeze_data.get("volume_factor", 1.0)
        volatility_bonus = squeeze_data.get("atr_score", 0) * 5
        
        total_score = base_score + sentiment_bonus + volatility_bonus * volume_factor
        
        return round(total_score, 2)

    def _analyze_ttm_squeeze(self, symbol: str) -> Dict:
        """Analyze TTM Squeeze with MCP data enhancement"""
        try:
            asset = self.create_asset(symbol)
            
            # Get enhanced historical data with MCP validation
            bars = self.mcp.get_enhanced_market_data(symbol, bars=50)
            
            if bars.empty:
                return {"is_squeezed": False, "error": "no_data"}
            
            # Calculate TTM Squeeze indicators
            squeeze_result = self._calculate_ttm_squeeze_indicators(bars)
            
            # Add MCP enhancements
            if not bars.empty and "mcp_current_price" in bars.columns:
                latest_mcp_price = bars["mcp_current_price"].iloc[-1]
                historical_close = bars["close"].iloc[-1]
                
                if pd.notna(latest_mcp_price):
                    price_divergence = abs(latest_mcp_price - historical_close) / historical_close
                    squeeze_result["mcp_price_divergence"] = price_divergence
                    
                    if price_divergence > 0.05:  # 5% divergence warning
                        self.log_message(f"WARNING: {symbol} price divergence {price_divergence:.1%}")
            
            return squeeze_result
            
        except Exception as e:
            self.log_message(f"TTM Squeeze analysis failed for {symbol}: {e}")
            return {"is_squeezed": False, "error": str(e)}

    def _calculate_ttm_squeeze_indicators(self, df: pd.DataFrame) -> Dict:
        """Calculate TTM Squeeze technical indicators"""
        if len(df) < self.parameters["bollinger_period"]:
            return {"is_squeezed": False, "error": "insufficient_data"}
        
        # Bollinger Bands
        sma = df["close"].rolling(self.parameters["bollinger_period"]).mean()
        std = df["close"].rolling(self.parameters["bollinger_period"]).std()
        bb_upper = sma + (std * self.parameters["bollinger_stddev"])
        bb_lower = sma - (std * self.parameters["bollinger_stddev"])
        
        # Keltner Channels
        ema = df["close"].ewm(span=self.parameters["keltner_period"]).mean()
        
        # True Range
        tr1 = df["high"] - df["low"]
        tr2 = abs(df["high"] - df["close"].shift(1))
        tr3 = abs(df["low"] - df["close"].shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(self.parameters["keltner_period"]).mean()
        
        kc_upper = ema + (atr * self.parameters["keltner_multiplier"])
        kc_lower = ema - (atr * self.parameters["keltner_multiplier"])
        
        # Squeeze condition: BB inside KC
        squeeze = (bb_upper <= kc_upper) & (bb_lower >= kc_lower)
        
        # Current state
        current_squeezed = squeeze.iloc[-1] if not squeeze.empty else False
        squeeze_count = squeeze.tail(10).sum()  # Squeeze bars in last 10 periods
        
        # Momentum indicators
        rsi = self._calculate_rsi(df["close"], self.parameters["rsi_period"])
        current_rsi = rsi.iloc[-1] if not rsi.empty else 50
        
        # Volume analysis
        avg_volume = df["volume"].rolling(20).mean().iloc[-1]
        current_volume = df["volume"].iloc[-1]
        volume_factor = current_volume / avg_volume if avg_volume > 0 else 1.0
        
        # ATR for volatility
        current_atr = atr.iloc[-1] if not atr.empty else 0
        current_price = df["close"].iloc[-1]
        atr_percent = (current_atr / current_price) * 100 if current_price > 0 else 0
        
        return {
            "is_squeezed": current_squeezed,
            "squeeze_count": squeeze_count,
            "rsi": current_rsi,
            "volume_factor": volume_factor,
            "atr_percent": atr_percent,
            "atr_score": min(atr_percent / 2, 10),  # Score 0-10
            "momentum_score": abs(current_rsi - 50) / 50,  # 0-1 scale
            "current_price": current_price
        }

    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def _meets_basic_criteria(self, symbol: str) -> bool:
        """Check basic trading criteria"""
        try:
            asset = self.create_asset(symbol)
            current_price = self.get_last_price(asset)
            
            if not current_price:
                return False
            
            # Price range check
            if current_price < self.parameters["min_price"] or current_price > self.parameters["max_price"]:
                return False
            
            # Volume check (simplified for example)
            bars = self.get_historical_prices(asset, 5, "day")
            if not bars or bars.df.empty:
                return False
            
            avg_volume = bars.df["volume"].mean()
            if avg_volume < self.parameters["min_volume"]:
                return False
            
            return True
            
        except Exception as e:
            self.log_message(f"Basic criteria check failed for {symbol}: {e}")
            return False

    def _manage_existing_positions(self):
        """Manage existing positions with MCP-enhanced exit signals"""
        positions_to_close = []
        
        for symbol, position_info in self.active_positions.items():
            try:
                # Get current market context
                market_context = self.get_mcp_market_context(symbol)
                
                # Check for technical exit signals
                technical_exit = self._check_technical_exit(symbol, position_info)
                
                # MCP-enhanced exit decision
                mcp_exit_decision = self.mcp_enhanced_exit_signal(
                    symbol, technical_exit, position_info
                )
                
                if mcp_exit_decision:
                    positions_to_close.append(symbol)
                    
                    # Track if this was MCP-accelerated
                    if not technical_exit:
                        self.mcp_accelerated_exits[symbol] = {
                            "timestamp": self.get_datetime(),
                            "market_context": market_context
                        }
                        self.log_message(f"MCP accelerated exit for {symbol}")
                
                # Update position tracking
                position_info["last_check"] = self.get_datetime()
                position_info["market_context"] = market_context
                
            except Exception as e:
                self.log_message(f"Error managing position {symbol}: {e}")
        
        # Close flagged positions
        for symbol in positions_to_close:
            self._close_position(symbol)

    def _check_technical_exit(self, symbol: str, position_info: Dict) -> bool:
        """Check technical exit conditions"""
        try:
            # Implement your technical exit logic here
            # This is a placeholder for demonstration
            
            asset = self.create_asset(symbol)
            current_price = self.get_last_price(asset)
            entry_price = position_info.get("entry_price")
            
            if not current_price or not entry_price:
                return False
            
            # Simple profit/loss exit
            pnl_percent = (current_price - entry_price) / entry_price
            
            # Exit on 10% profit or 5% loss
            if pnl_percent >= 0.10 or pnl_percent <= -0.05:
                return True
            
            return False
            
        except Exception as e:
            self.log_message(f"Technical exit check failed for {symbol}: {e}")
            return False

    def _close_position(self, symbol: str):
        """Close position and update tracking"""
        try:
            # Close the actual position (implementation depends on your position type)
            self.log_message(f"Closing position in {symbol}")
            
            # Remove from active positions
            if symbol in self.active_positions:
                position_info = self.active_positions[symbol]
                position_info["exit_time"] = self.get_datetime()
                
                # Log performance
                self.log_message(f"Position closed: {symbol}")
                
                del self.active_positions[symbol]
                
        except Exception as e:
            self.log_message(f"Error closing position {symbol}: {e}")

    def _scan_for_new_opportunities(self):
        """Scan for new trading opportunities"""
        # This would implement the logic to find and enter new positions
        # based on the universe scan results
        self.log_message("Scanning for new opportunities (placeholder)")

    def on_aborted_or_cancelled(self, position):
        """Handle aborted or cancelled orders"""
        self.log_message(f"Order cancelled/aborted: {position}")

    def trace_stats(self, context, snapshot_before):
        """Custom statistics tracking"""
        # Add MCP-specific statistics
        stats = super().trace_stats(context, snapshot_before)
        
        # Add MCP statistics
        if hasattr(self, 'mcp_blocked_trades'):
            stats["mcp_blocked_trades"] = len(self.mcp_blocked_trades)
        
        if hasattr(self, 'mcp_accelerated_exits'):
            stats["mcp_accelerated_exits"] = len(self.mcp_accelerated_exits)
        
        return stats

# Backtesting configuration
if __name__ == "__main__":
    if IS_BACKTESTING:
        from lumibot.backtesting import PolygonDataBacktesting
        from datetime import datetime
        
        backtesting_start = datetime(2023, 1, 1)
        backtesting_end = datetime(2023, 12, 31)
        
        # MCP features are limited during backtesting
        strategy_params = {
            "enable_mcp": False,  # Disable MCP for backtesting
            "risk_per_trade": 0.02,
            "max_positions": 2,
        }
        
        results = TtmSqueezeMCPEnhancedStrategy.backtest(
            PolygonDataBacktesting,
            backtesting_start,
            backtesting_end,
            polygon_api_key=POLYGON_CONFIG["API_KEY"],
            polygon_has_paid_subscription=POLYGON_CONFIG["IS_PAID_SUBSCRIPTION"],
            parameters=strategy_params
        )
        
        print("Backtest completed!")
        print(f"Total return: {results}")
    
    else:
        # Live trading configuration
        trader = Trader()
        strategy = TtmSqueezeMCPEnhancedStrategy(
            parameters={
                "enable_mcp": True,  # Enable MCP for live trading
                "risk_per_trade": 0.01,  # More conservative for live trading
                "max_positions": 1,
            }
        )
        
        trader.add_strategy(strategy)
        trader.run_all()