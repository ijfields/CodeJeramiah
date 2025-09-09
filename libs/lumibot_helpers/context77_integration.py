"""
Context77 Integration for Enhanced Lumibot Functionality

This module provides enhanced Lumibot integration using context77 for:
- Better order management
- Enhanced data access
- Improved error handling
- Advanced position management
"""

import logging
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
import pandas as pd

from lumibot.entities import Asset, Order, Position
from lumibot.strategies.strategy import Strategy


class Context77LumibotHelper:
    """Enhanced Lumibot helper using context77 patterns"""
    
    def __init__(self, strategy: Strategy):
        self.strategy = strategy
        self.logger = logging.getLogger(__name__)
        
    def create_enhanced_order(self, asset: Asset, quantity: int, side: str, 
                            order_type: str = "market", **kwargs) -> Order:
        """
        Create an enhanced order with context77 best practices
        
        Args:
            asset: Asset to trade
            quantity: Number of shares/contracts
            side: "buy" or "sell"
            order_type: "market", "limit", "stop", etc.
            **kwargs: Additional order parameters
            
        Returns:
            Enhanced Order object
        """
        try:
            # Create the order using Lumibot's standard method
            order = self.strategy.create_order(
                asset=asset,
                quantity=quantity,
                side=side,
                type=order_type,
                **kwargs
            )
            
            # Add context77 enhancements
            order.metadata = {
                "created_at": self.strategy.get_datetime(),
                "strategy_name": self.strategy.__class__.__name__,
                "context77_enhanced": True
            }
            
            self.logger.info(f"Created enhanced order: {order}")
            return order
            
        except Exception as e:
            self.logger.error(f"Error creating enhanced order: {e}")
            raise
    
    def get_enhanced_historical_data(self, asset: Asset, bars: int, 
                                   timeframe: str = "day") -> Optional[pd.DataFrame]:
        """
        Get enhanced historical data with better error handling
        
        Args:
            asset: Asset to get data for
            bars: Number of bars to retrieve
            timeframe: Timeframe for data
            
        Returns:
            DataFrame with historical data or None if error
        """
        try:
            bars_data = self.strategy.get_historical_prices(asset, bars, timeframe)
            if bars_data and not bars_data.df.empty:
                df = bars_data.df.copy()
                
                # Add context77 enhancements
                df['asset_symbol'] = asset.symbol
                df['timeframe'] = timeframe
                df['data_source'] = 'context77_enhanced'
                
                return df
            else:
                self.logger.warning(f"No historical data available for {asset.symbol}")
                return None
                
        except Exception as e:
            self.logger.error(f"Error getting historical data for {asset.symbol}: {e}")
            return None
    
    def manage_position_with_context77(self, position: Position, 
                                     stop_loss_pct: float = 0.02,
                                     take_profit_pct: float = 0.04) -> bool:
        """
        Enhanced position management using context77 patterns
        
        Args:
            position: Position to manage
            stop_loss_pct: Stop loss percentage
            take_profit_pct: Take profit percentage
            
        Returns:
            True if position was managed, False otherwise
        """
        try:
            if position.quantity == 0:
                return False
                
            current_price = self.strategy.get_last_price(position.asset)
            if current_price is None:
                return False
                
            # Calculate P&L
            if position.quantity > 0:  # Long position
                entry_price = position.entry_price
                pnl_pct = (current_price - entry_price) / entry_price
                
                # Check stop loss
                if pnl_pct <= -stop_loss_pct:
                    self.logger.info(f"Stop loss triggered for {position.asset.symbol}")
                    self.strategy.close_position(position)
                    return True
                    
                # Check take profit
                if pnl_pct >= take_profit_pct:
                    self.logger.info(f"Take profit triggered for {position.asset.symbol}")
                    self.strategy.close_position(position)
                    return True
                    
            elif position.quantity < 0:  # Short position
                entry_price = position.entry_price
                pnl_pct = (entry_price - current_price) / entry_price
                
                # Check stop loss
                if pnl_pct <= -stop_loss_pct:
                    self.logger.info(f"Stop loss triggered for {position.asset.symbol}")
                    self.strategy.close_position(position)
                    return True
                    
                # Check take profit
                if pnl_pct >= take_profit_pct:
                    self.logger.info(f"Take profit triggered for {position.asset.symbol}")
                    self.strategy.close_position(position)
                    return True
                    
            return False
            
        except Exception as e:
            self.logger.error(f"Error managing position for {position.asset.symbol}: {e}")
            return False
    
    def scan_universe_with_context77(self, universe: List[str], 
                                   scan_function: callable) -> List[Dict[str, Any]]:
        """
        Enhanced universe scanning with context77 patterns
        
        Args:
            universe: List of symbols to scan
            scan_function: Function to apply to each symbol
            
        Returns:
            List of scan results
        """
        results = []
        
        for symbol in universe:
            try:
                asset = Asset(symbol=symbol, asset_type="stock")
                result = scan_function(asset)
                
                if result:
                    result['symbol'] = symbol
                    result['scanned_at'] = self.strategy.get_datetime()
                    result['context77_enhanced'] = True
                    results.append(result)
                    
            except Exception as e:
                self.logger.warning(f"Error scanning {symbol}: {e}")
                continue
                
        return results
    
    def log_enhanced_stats(self, context: str = "trading_iteration"):
        """
        Enhanced logging with context77 patterns
        
        Args:
            context: Context for the log entry
        """
        try:
            portfolio_value = self.strategy.get_portfolio_value()
            cash = self.strategy.get_cash()
            positions = self.strategy.get_positions()
            
            self.logger.info(f"=== Context77 Enhanced Stats ({context}) ===")
            self.logger.info(f"Portfolio Value: ${portfolio_value:,.2f}")
            self.logger.info(f"Cash: ${cash:,.2f}")
            self.logger.info(f"Active Positions: {len(positions)}")
            
            for position in positions:
                if position.quantity != 0:
                    current_price = self.strategy.get_last_price(position.asset)
                    if current_price:
                        pnl = (current_price - position.entry_price) * position.quantity
                        self.logger.info(f"  {position.asset.symbol}: {position.quantity} shares, P&L: ${pnl:,.2f}")
                        
        except Exception as e:
            self.logger.error(f"Error logging enhanced stats: {e}")


def enhance_strategy_with_context77(strategy: Strategy) -> Context77LumibotHelper:
    """
    Factory function to create a context77-enhanced helper for a strategy
    
    Args:
        strategy: Lumibot strategy to enhance
        
    Returns:
        Context77LumibotHelper instance
    """
    return Context77LumibotHelper(strategy)

