# YouTube Video Strategy V2 - Tradier Credit Spread Integration Architecture

## Executive Summary

This technical design document outlines the architecture for replacing the current stock simulation in `strategies/youtube_video_strategy_v2/lumibot_strategy.py` (lines 182-188) with real Tradier credit spread orders. The integration transforms the Opening Range Breakout (ORB) strategy from simulated stock trades to actual options credit spreads, targeting the 85¢ entry → 50¢ exit = $35 profit per contract mentioned in the transcript.

## Current State Analysis

### Existing Implementation (Lines 182-188)
```python
# Create a simple long position to simulate the credit spread
# In real implementation, this would be a proper options order
order = self.create_order(
    asset=self.sp500,
    quantity=quantity,
    side="buy"  # Simplified for backtesting
)
```

### Current Strategy Logic
- **15-minute ORB**: First 15 minutes (9:30-9:45 AM) establish high/low range
- **60-minute ORB**: First 60 minutes (9:30-10:30 AM) establish high/low range
- **Breakout Detection**: Price breaks above/below range with 0.02 buffer
- **Trade Direction**:
  - Upside breakout → PUT credit spread
  - Downside breakout → CALL credit spread

## Target Architecture

### 1. Credit Spread Implementation Pattern

Following the Tradier options example from `docs/options_covered_call_tradier.py`:

```python
# Asset creation pattern for options
call_asset = Asset(symbol, "option", expiry_date, strike, "call")
put_asset = Asset(symbol, "option", expiry_date, strike, "put")
```

### 2. Credit Spread Order Structure

#### Call Credit Spread (Downside ORB Breakout)
```python
def create_call_credit_spread(self, current_price, timeframe):
    """
    Create call credit spread for downside ORB breakout
    Sell lower strike call, buy higher strike call
    """
    # Get 0 DTE expiration
    dt = self.get_datetime()
    expiry_date = self.get_option_expiration_after_date(dt)
    
    # Calculate strikes based on timeframe
    if timeframe == "15m":
        spread_width = self.parameters["spread_width_15min"]  # 5 points
    else:
        spread_width = self.parameters["spread_width_60min"]   # 10 points
    
    # Strike selection for call credit spread
    short_strike = round(current_price - spread_width, 0)  # Sell this call
    long_strike = round(current_price, 0)                  # Buy this call
    
    # Create option assets
    short_call = Asset("SPY", "option", expiry_date, short_strike, "call")
    long_call = Asset("SPY", "option", expiry_date, long_strike, "call")
    
    # Execute spread as two separate orders
    quantity = 1
    
    # Order 1: Sell short call (collect premium)
    sell_order = self.create_order(short_call, quantity, "sell")
    
    # Order 2: Buy long call (pay premium, limit risk)
    buy_order = self.create_order(long_call, quantity, "buy")
    
    return [sell_order, buy_order]
```

#### Put Credit Spread (Upside ORB Breakout)
```python
def create_put_credit_spread(self, current_price, timeframe):
    """
    Create put credit spread for upside ORB breakout
    Sell higher strike put, buy lower strike put
    """
    # Get 0 DTE expiration
    dt = self.get_datetime()
    expiry_date = self.get_option_expiration_after_date(dt)
    
    # Calculate strikes based on timeframe
    if timeframe == "15m":
        spread_width = self.parameters["spread_width_15min"]  # 5 points
    else:
        spread_width = self.parameters["spread_width_60min"]   # 10 points
    
    # Strike selection for put credit spread
    short_strike = round(current_price + spread_width, 0)  # Sell this put
    long_strike = round(current_price, 0)                  # Buy this put
    
    # Create option assets
    short_put = Asset("SPY", "option", expiry_date, short_strike, "put")
    long_put = Asset("SPY", "option", expiry_date, long_strike, "put")
    
    # Execute spread as two separate orders
    quantity = 1
    
    # Order 1: Sell short put (collect premium)
    sell_order = self.create_order(short_put, quantity, "sell")
    
    # Order 2: Buy long put (pay premium, limit risk)
    buy_order = self.create_order(long_put, quantity, "buy")
    
    return [sell_order, buy_order]
```

### 3. Position Management Architecture

#### Enhanced Position Tracking
```python
class YoutubeVideoStrategyV2Strategy(Strategy):
    def initialize(self, parameters=None):
        # ... existing initialization ...
        
        # Enhanced position tracking for spreads
        self.active_spreads = {}  # Track multiple spread positions
        self.spread_metadata = {}  # Store spread details
        self.entry_premiums = {}   # Track entry premiums for P&L calc
        
    def get_spread_positions(self):
        """Get all current option positions grouped by spread"""
        positions = self.get_positions()
        option_positions = {}
        
        for position in positions:
            if position.asset.asset_type == "option":
                spread_key = f"{position.asset.expiration}_{position.asset.right}"
                if spread_key not in option_positions:
                    option_positions[spread_key] = []
                option_positions[spread_key].append(position)
        
        return option_positions
```

#### Real-time P&L Calculation
```python
def calculate_spread_pnl(self, spread_key):
    """Calculate P&L for a specific spread"""
    if spread_key not in self.entry_premiums:
        return 0
    
    positions = self.get_spread_positions().get(spread_key, [])
    if not positions:
        return 0
    
    current_value = 0
    for position in positions:
        current_price = self.get_last_price(position.asset)
        if current_price is not None:
            # Short positions (negative quantity) reduce current value
            # Long positions (positive quantity) increase current value
            current_value += position.quantity * current_price * 100  # Convert to dollars
    
    entry_premium = self.entry_premiums[spread_key]
    pnl = entry_premium - current_value  # Credit spread P&L
    
    return pnl
```

### 4. Enhanced Execute Trade Method

```python
def execute_trade(self, option_type, timeframe):
    """Execute a credit spread trade based on ORB breakout"""
    current_price = self.get_last_price(self.sp500)
    
    # Get profit target based on timeframe
    if timeframe == "15m":
        profit_target = self.parameters["profit_target_15min"]  # $0.40
    else:
        profit_target = self.parameters["profit_target_60min"]   # $0.55
    
    try:
        # Create spread orders
        if option_type == "put":
            orders = self.create_put_credit_spread(current_price, timeframe)
        else:
            orders = self.create_call_credit_spread(current_price, timeframe)
        
        # Submit both legs of the spread
        spread_id = f"{self.get_datetime().strftime('%H%M%S')}_{option_type}_{timeframe}"
        
        executed_orders = []
        entry_premium = 0
        
        for order in orders:
            executed_order = self.submit_order(order)
            if executed_order:
                executed_orders.append(executed_order)
                
                # Calculate entry premium (credit received - debit paid)
                fill_price = self.get_last_price(order.asset) or 0
                if order.side == "sell":
                    entry_premium += fill_price * order.quantity * 100
                else:
                    entry_premium -= fill_price * order.quantity * 100
        
        if executed_orders:
            # Store spread metadata
            self.active_spreads[spread_id] = {
                "timeframe": timeframe,
                "option_type": option_type,
                "entry_time": self.get_datetime(),
                "orders": executed_orders,
                "target_profit": profit_target * 100  # Convert to dollars
            }
            
            self.entry_premiums[spread_id] = entry_premium
            self.trades_today += 1
            
            self.logger.info(f"💰 SPREAD EXECUTED: {option_type} {timeframe}")
            self.logger.info(f"📊 Entry Premium: ${entry_premium:.2f}")
            self.logger.info(f"🎯 Target Profit: ${profit_target * 100:.2f}")
            
    except Exception as e:
        self.logger.error(f"Error executing spread trade: {e}")
```

### 5. Position Management Loop Enhancement

```python
def manage_existing_positions(self):
    """Manage all active spread positions"""
    for spread_id, spread_data in list(self.active_spreads.items()):
        try:
            # Calculate current P&L
            current_pnl = self.calculate_spread_pnl(spread_id)
            target_profit = spread_data["target_profit"]
            
            # Check profit target (e.g., 85¢ → 50¢ = $35 profit)
            if current_pnl >= target_profit:
                self.close_spread(spread_id, "PROFIT_TARGET")
            
            # Check time-based exit (close before market close)
            current_time = self.get_datetime()
            if current_time.hour >= 15 and current_time.minute >= 45:  # 3:45 PM
                self.close_spread(spread_id, "TIME_EXIT")
            
            # Check stop loss (optional - could be -2x credit received)
            max_loss = abs(self.entry_premiums.get(spread_id, 0)) * 2
            if current_pnl <= -max_loss:
                self.close_spread(spread_id, "STOP_LOSS")
                
        except Exception as e:
            self.logger.error(f"Error managing spread {spread_id}: {e}")

def close_spread(self, spread_id, reason):
    """Close a specific spread position"""
    if spread_id not in self.active_spreads:
        return
    
    try:
        spread_positions = self.get_spread_positions()
        
        # Find positions belonging to this spread
        for position_group in spread_positions.values():
            for position in position_group:
                if position.quantity != 0:
                    # Close position (reverse the original trade)
                    close_side = "buy" if position.quantity < 0 else "sell"
                    close_order = self.create_order(
                        position.asset, 
                        abs(position.quantity), 
                        close_side
                    )
                    self.submit_order(close_order)
        
        # Calculate final P&L
        final_pnl = self.calculate_spread_pnl(spread_id)
        
        self.logger.info(f"🔒 SPREAD CLOSED: {spread_id}")
        self.logger.info(f"📊 Reason: {reason}")
        self.logger.info(f"💰 Final P&L: ${final_pnl:.2f}")
        
        # Clean up tracking
        del self.active_spreads[spread_id]
        if spread_id in self.entry_premiums:
            del self.entry_premiums[spread_id]
            
    except Exception as e:
        self.logger.error(f"Error closing spread {spread_id}: {e}")
```

### 6. Integration with Trading Iteration

```python
def on_trading_iteration(self):
    super().on_trading_iteration()
    
    try:
        # Check if we've hit daily trade limit
        if self.trades_today >= self.max_trades_per_day:
            return
        
        # ... existing ORB logic remains the same ...
        
        # REPLACE the existing position management section:
        # OLD: Manage existing positions (lines 137-152)
        # NEW: Enhanced spread position management
        self.manage_existing_positions()
        
        # ... rest of the method remains the same ...
        
    except Exception as e:
        self.logger.error(f"Error in on_trading_iteration: {e}")
```

## Strategy Spec v1 JSON Configuration

### Updated Parameters Structure

```json
{
  "version": "1.0",
  "name": "YouTube Video Strategy V2 - Tradier Credit Spreads",
  "slug": "youtube_video_strategy_v2_tradier",
  "universe": ["SPY"],
  "timeframe": "1min",
  "entry": {
    "signal_logic": [
      "15-minute Opening Range Breakout (9:30-9:45 AM)",
      "60-minute Opening Range Breakout (9:30-10:30 AM)",
      "Upside breakout triggers PUT credit spread",
      "Downside breakout triggers CALL credit spread",
      "Doji filter applied to first candle"
    ],
    "enter_time": "09:45:00",
    "breakout_buffer": 0.02,
    "doji_threshold": 0.02
  },
  "legs": [
    {
      "type": "call_credit_spread",
      "trigger": "downside_orb_breakout",
      "asset_class": "option",
      "underlying": "SPY",
      "expiry": "0dte",
      "short_strike_offset": -5,
      "long_strike_offset": 0,
      "quantity": 1
    },
    {
      "type": "put_credit_spread", 
      "trigger": "upside_orb_breakout",
      "asset_class": "option",
      "underlying": "SPY",
      "expiry": "0dte",
      "short_strike_offset": 5,
      "long_strike_offset": 0,
      "quantity": 1
    }
  ],
  "risk_exits": {
    "profit_target_15min": 40.0,
    "profit_target_60min": 55.0,
    "time_exit": "15:45:00",
    "stop_loss_multiplier": 2.0,
    "max_loss_per_spread": 500.0
  },
  "sizing": {
    "risk_per_trade": 0.02,
    "max_positions": 3,
    "contracts_per_trade": 1
  },
  "data": {
    "source": "polygon_flat",
    "paths": {
      "equities_min": "data/processed/equities_min/{YYYY}/{MM}/{YYYY}-{MM}-{DD}.parquet",
      "equities_5min": "data/processed/equities_5min/{YYYY}/{MM}/{YYYY}-{MM}-{DD}.parquet",
      "options_min": "data/processed/options_min/{YYYY}/{MM}/{YYYY}-{MM}-{DD}.parquet"
    },
    "tz": "America/New_York"
  },
  "broker": {
    "name": "tradier",
    "account_type": "paper"
  },
  "backtest": {
    "start": "2025-07-03",
    "end": "2025-07-08",
    "cash": 100000,
    "fees": {
      "options_per_contract": 0.65,
      "percent_fee": 0.001
    }
  },
  "outputs": [
    "settings.json",
    "tearsheet.csv", 
    "tearsheet.html",
    "trades.csv",
    "trades.html",
    "stats.csv"
  ]
}
```

## Implementation Phases

### Phase 1: Core Credit Spread Implementation
1. Replace lines 182-188 with credit spread order creation
2. Implement `create_call_credit_spread()` and `create_put_credit_spread()`
3. Update position tracking for multiple option legs
4. Test with paper trading account

### Phase 2: Enhanced Position Management
1. Implement `manage_existing_positions()`
2. Add real-time P&L calculation
3. Implement `close_spread()` method
4. Add comprehensive logging

### Phase 3: Risk Management & Optimization
1. Add stop-loss functionality
2. Implement time-based exits
3. Add position sizing based on account value
4. Performance optimization and error handling

### Phase 4: Strategy Spec Integration
1. Create validated `strategy_spec.json`
2. Update parameters to match new implementation
3. Add broker configuration for Tradier
4. Comprehensive backtesting validation

## Risk Considerations

### 1. Options-Specific Risks
- **Liquidity Risk**: SPY options are highly liquid, but check bid-ask spreads
- **Pin Risk**: Manage positions near strike prices at expiration
- **Early Assignment**: Credit spreads can be assigned early on short legs
- **Time Decay**: 0 DTE options have accelerated time decay

### 2. Implementation Risks
- **Order Fill Risk**: Market orders on options can have poor fills
- **Spread Legging Risk**: Getting filled on only one leg of the spread
- **Data Quality**: Ensure real-time option pricing data
- **Position Tracking**: Accurate tracking of multi-leg positions

### 3. Backtesting Limitations
- **Options Data**: Historical options data may be incomplete
- **Bid-Ask Spreads**: Backtests may not reflect realistic fills
- **Slippage**: Real trading will have more slippage than backtests

## Performance Targets

Based on transcript analysis (85¢ entry → 50¢ exit = $35 profit):
- **Entry Premium**: ~$85 per spread (0.85 × 100)
- **Exit Premium**: ~$50 per spread (0.50 × 100) 
- **Target Profit**: $35 per spread
- **Success Rate**: Target 60-70% profitable trades
- **Max Daily Trades**: 3 trades per day
- **Expected Daily P&L**: 2-3 successful trades × $35 = $70-105

## Testing Strategy

### 1. Paper Trading Validation
- Deploy to Tradier paper account first
- Monitor order execution and fills
- Validate P&L calculations
- Test position management logic

### 2. Limited Live Testing
- Start with 1 contract per trade
- Monitor for 1-2 weeks
- Compare actual vs. expected performance
- Scale up after validation

### 3. Performance Metrics
- **Win Rate**: Percentage of profitable trades
- **Average Profit**: Average profit per winning trade
- **Average Loss**: Average loss per losing trade
- **Sharpe Ratio**: Risk-adjusted returns
- **Maximum Drawdown**: Largest losing streak

## Conclusion

This architecture transforms the YouTube Video Strategy V2 from stock simulation to real credit spread trading using Tradier. The design maintains the core ORB logic while adding sophisticated options position management, real-time P&L tracking, and comprehensive risk controls. The phased implementation approach allows for careful validation at each step, ensuring the strategy performs as expected before full deployment.

The integration follows Lumibot best practices and the established Strategy Spec v1 schema, making it compatible with the existing platform architecture while adding the complexity necessary for professional options trading.