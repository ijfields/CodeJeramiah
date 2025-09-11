# YouTube Video Strategy V2 - Options Credit Spreads Implementation

## Overview
Successfully implemented real Tradier options credit spreads in the YouTube video strategy V2, replacing the previous stock simulation with actual options trading logic.

## Key Implementation Changes

### 1. Import Updates
- Added `from lumibot.brokers import Tradier`
- Added `from lumibot.entities import Option`
- Added `from credentials import TRADIER_CONFIG`

### 2. Strategy Parameters
```python
parameters = {
    "profit_target_15min": 0.40,  # Credit received target for 15min trades
    "profit_target_60min": 0.55,  # Credit received target for 60min trades
    "spread_width_15min": 5,      # Strike width in points for 15min
    "spread_width_60min": 10,     # Strike width in points for 60min
    "max_risk_per_spread": 500,   # Maximum risk per spread ($)
    "contracts_per_trade": 1,     # Number of contracts to trade
}
```

### 3. Core Changes

#### Initialization
- Changed from stock asset to underlying options asset (SPX for live, SPY for backtest)
- Replaced single position tracking with `active_spreads` dictionary
- Removed `in_trade`, `entry_price`, `trade_metadata` variables

#### Execute Trade Method - Complete Rewrite
- **Real Options Creation**: Creates actual `Asset` objects for options with proper strikes, expiration, and rights
- **0DTE Expiration**: Implements same-day expiration for true 0DTE trading
- **Credit Spread Logic**: 
  - Put spreads: Sell higher strike (closer to ATM), buy lower strike (further OTM)
  - Call spreads: Sell lower strike (closer to ATM), buy higher strike (further OTM)
- **Order Execution**: Creates and submits separate sell/buy orders for the spread
- **Position Tracking**: Stores spread details in `active_spreads` dictionary

### 4. Position Management

#### New Methods Added
- `close_spread(spread_id)`: Closes specific credit spread by reversing original trades
- `manage_existing_spreads()`: Monitors all active spreads for profit targets and stop losses
- `calculate_spread_pnl(spread, current_price)`: Calculates current P&L for spreads
- `estimate_spread_pnl(spread, current_price)`: Estimates P&L when option prices unavailable

#### Helper Methods
- `get_zero_dte_expiration()`: Returns current date for 0DTE options
- `round_strike(price)`: Rounds to valid strike increments ($5 for SPX, $1 for SPY)

### 5. Risk Management
- **Profit Targets**: Closes spreads when profit target reached
- **Stop Loss**: Closes at 50% of max risk
- **Expiration Management**: Auto-closes spreads 1 hour before market close on expiration day
- **Position Limits**: Respects `max_positions` parameter

### 6. Broker Integration
- **Live Trading**: Full Tradier broker integration with proper configuration
- **Backtesting**: Maintains compatibility with Polygon backtesting

## Trading Logic Flow

1. **Opening Range Breakout Detection** (unchanged)
   - 15-minute ORB: First 15 minutes (9:30-9:45 AM)
   - 60-minute ORB: First 60 minutes (9:30-10:30 AM)

2. **Breakout Signal Processing**
   - Upside breakout → Sell put credit spread
   - Downside breakout → Sell call credit spread

3. **Credit Spread Execution**
   - Calculate appropriate strikes based on current price and spread width
   - Create option assets with 0DTE expiration
   - Execute as two separate orders (sell short strike, buy long strike)
   - Track spread in `active_spreads` dictionary

4. **Position Management**
   - Monitor P&L continuously
   - Close at profit target or stop loss
   - Handle expiration day management

## Files Modified
- `C:\Data\Cousin Ingrid\Git Hub\CodeJeramiah\strategies\youtube_video_strategy_v2\lumibot_strategy.py`

## Key Benefits
1. **Real Options Trading**: Actual credit spreads instead of stock simulation
2. **0DTE Implementation**: True same-day expiration options
3. **Proper Risk Management**: Defined max loss with credit spread structure
4. **Scalable Architecture**: Can handle multiple simultaneous spreads
5. **Broker Integration**: Ready for live trading with Tradier

## Usage
- **Live Trading**: Set `IS_BACKTESTING=false` in credentials, configure Tradier API keys
- **Backtesting**: Uses existing Polygon backtesting framework with SPY

The implementation maintains the original ORB breakout detection logic while adding sophisticated options trading capabilities suitable for professional 0DTE credit spread trading.