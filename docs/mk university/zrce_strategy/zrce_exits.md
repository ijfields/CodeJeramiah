# ZRCE Exit Conditions and Take Profit Strategies

## Overview
This document outlines the exit conditions and take profit strategies for the ZRCE (Zone Reversal Confirmation Entry) day trading methodology. These strategies are designed for SPY options trading with same-day expiration contracts and are optimized for implementation in Lumibot trading algorithms.

## Core Exit Philosophy

### Risk-Reward Ratio Requirements
- **Minimum Risk-Reward**: 4:1 ratio (risk $1 to make $4)
- **Target Risk-Reward**: 8:1 ratio for optimal trades
- **Avoid**: 1:1 or 50/50 risk-reward scenarios

### Exit Timing
- **Entry to Exit**: 3-7 minutes for most trades
- **Maximum Trade Duration**: 12 minutes for extended moves
- **Daily Commitment**: 1 hour per week (12 minutes × 5 days)

## Take Profit Levels

### Take Profit 1 (TP1)
- **Location**: Closest zone where two candles meet
- **Distance**: 10-15 cents from entry
- **Target**: $500 per trade with 40 contracts

### Take Profit 2 (TP2)
- **Location**: Second closest zone for extended profits
- **Distance**: 20-30 cents from entry
- **Target**: $1000+ per trade with 40 contracts

## Stop Loss Conditions

### Stop Loss 1 (SL1) - Conservative
- **Location**: Top/bottom of major zones
- **Risk**: Lower risk, tighter stop

### Stop Loss 2 (SL2) - Aggressive
- **Location**: Bottom/top of major zones
- **Risk**: More room for price movement

## Trade Grading System

### A+ Trades (Only Trades to Take)
- **Win Rate**: 70%+
- **Risk-Reward**: 8:1 or better
- **Characteristics**: Clear zone reversals, strong momentum

### B+ Trades (Avoid)
- **Win Rate**: 50-60%
- **Risk-Reward**: 2:1 to 4:1
- **Characteristics**: Weak signals, unclear zones

### C+/D+/F Trades (Never Take)
- **Win Rate**: <50%
- **Risk-Reward**: <2:1
- **Characteristics**: Poor setups, high risk

## Lumibot Implementation Examples

### Bracket Orders for Complete Risk Management
```python
# Complete bracket order with TP and SL
bracket_order = self.create_order(
    asset,
    quantity,
    "buy" if long else "sell",
    order_type="market",
    order_class="bracket",
    take_profit_price=tp1_price,
    stop_loss_price=sl1_price
)
self.submit_order(bracket_order)
```

### OCO (One-Cancels-Other) Orders
```python
# OCO order for exit strategy
oco_order = self.create_order(
    asset,
    quantity,
    "sell" if long else "buy",
    limit_price=tp1_price,  # Take profit
    stop_price=sl1_price,   # Stop loss
    order_class=Order.OrderClass.OCO
)
self.submit_order(oco_order)
```

### Trailing Stop Implementation
```python
# Trailing stop for dynamic exit management
trailing_order = self.create_order(
    asset,
    quantity,
    "sell" if long else "buy",
    stop_price=initial_stop,
    trail_percent=2.0,  # 2% trailing stop
    order_class=Order.OrderClass.STOP
)
```

## Time-Based Exit Conditions

### Market Close Management
```python
# Exit all positions before market close
def before_market_closes(self):
    if self.get_datetime().time() >= datetime.time(15, 45):  # 3:45 PM
        self.sell_all(asset)
        self.cancel_open_orders()
```

### Maximum Trade Duration
```python
# Exit after maximum trade time
def check_trade_duration(self):
    if self.in_trade:
        trade_duration = self.get_datetime() - self.trade_start_time
        if trade_duration.total_seconds() > 720:  # 12 minutes
            self.exit_position("Maximum duration reached")
```

## Complete ZRCE Exit Strategy Implementation
```python
class ZRCEExitStrategy(Strategy):
    def initialize(self):
        self.max_trade_duration = 720  # 12 minutes
        self.tp1_target = 0.10  # 10 cents
        self.tp2_target = 0.25  # 25 cents
        self.sl_target = 0.05   # 5 cents
        self.minutes_before_closing = 15
        
    def on_trading_iteration(self):
        # Check for exit conditions
        self.check_take_profit_conditions()
        self.check_stop_loss_conditions()
        self.check_time_based_exits()
        
    def check_take_profit_conditions(self):
        for position in self.get_positions():
            if position.quantity > 0:
                current_price = self.get_last_price(position.asset)
                entry_price = position.avg_fill_price
                
                # Check TP1
                if current_price >= entry_price + self.tp1_target:
                    self.exit_position(position.asset, "TP1 Hit")
                    
                # Check TP2
                elif current_price >= entry_price + self.tp2_target:
                    self.exit_position(position.asset, "TP2 Hit")
                    
    def check_stop_loss_conditions(self):
        for position in self.get_positions():
            if position.quantity > 0:
                current_price = self.get_last_price(position.asset)
                entry_price = position.avg_fill_price
                
                # Check stop loss
                if current_price <= entry_price - self.sl_target:
                    self.exit_position(position.asset, "Stop Loss Hit")
                    
    def check_time_based_exits(self):
        # Exit all positions before market close
        if self.get_datetime().time() >= datetime.time(15, 45):
            for position in self.get_positions():
                self.exit_position(position.asset, "Market Close")
                
    def exit_position(self, asset, reason):
        """Exit position with proper order management"""
        position = self.get_position(asset)
        if position and position.quantity > 0:
            order = self.create_order(
                asset,
                position.quantity,
                "sell",
                order_type="market"
            )
            self.submit_order(order)
            self.log(f"Exiting {asset} - {reason}")
```

## Emergency Exit Procedures

### Market Crash Protection
```python
def on_abrupt_closing(self):
    """Emergency exit on market crash"""
    self.cancel_open_orders()
    for position in self.get_positions():
        self.sell_all(position.asset)
```

### Bot Crash Recovery
```python
def on_bot_crash(self, error):
    """Handle bot crashes with position safety"""
    self.log(f"Bot crashed: {error}")
    # Positions are automatically backed up by Lumibot
    # Manual intervention may be required
```

## Performance Monitoring

### Trade Statistics Tracking
```python
def track_trade_performance(self):
    """Track key performance metrics"""
    stats = {
        'total_trades': len(self.completed_trades),
        'win_rate': self.calculate_win_rate(),
        'avg_risk_reward': self.calculate_avg_risk_reward(),
        'max_drawdown': self.calculate_max_drawdown()
    }
    return stats
```

### Real-time P&L Monitoring
```python
def monitor_pnl(self):
    """Monitor real-time profit and loss"""
    total_pnl = 0
    for position in self.get_positions():
        current_price = self.get_last_price(position.asset)
        pnl = (current_price - position.avg_fill_price) * position.quantity
        total_pnl += pnl
    
    if total_pnl < -self.daily_loss_limit:
        self.emergency_exit_all()
```

## Conclusion

The ZRCE exit strategy emphasizes disciplined risk management with clear profit targets and stop losses. By implementing these exit conditions in Lumibot, traders can automate the execution of proven exit strategies while maintaining strict risk controls. The key is to always prioritize capital preservation while allowing profitable trades to run to their full potential.

### Key Implementation Notes:
1. **Always use bracket orders** for complete risk management
2. **Set clear time-based exits** to avoid overnight risk
3. **Monitor portfolio risk** continuously
4. **Implement emergency procedures** for market disruptions
5. **Track performance metrics** to optimize strategy parameters

This document serves as a comprehensive guide for implementing ZRCE exit strategies in Lumibot trading algorithms, ensuring consistent execution of proven risk management principles.