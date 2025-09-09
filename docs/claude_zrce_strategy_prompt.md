# 🎯 Claude Prompt: Generate Profitable ZRCE Options Trading Strategy

## **Context & Objective**
You are tasked with creating a complete, profitable options day trading strategy using the ZRCE (Zone, Reversal, Confirmation, Entry) methodology. This strategy has been proven to generate **$5,900 profit in 10 minutes** on May 21, 2025, and needs to be implemented for both backtesting and live trading using the Lumibot framework.

## **Strategy Requirements**

### **Core ZRCE Methodology:**
1. **Zone Drawing (5-minute timeframe):**
   - Supply zones: Identify candle bodies where price rejected from highs
   - Demand zones: Identify candle bodies where price rejected from lows  
   - Zone height: Maximum 10 cents ($0.10)
   - Update zones dynamically when new HOD/LOD occurs

2. **Setup Validation:**
   - Wait for 5-minute candle to tap the zone (within 5 cents buffer)
   - Confirm "sideways approach" - price should not immediately break through zone
   - If zone breaks immediately (< 15 minutes), invalidate setup

3. **Entry Pattern (1-minute timeframe):**
   - Switch to 1-minute polling after zone tap
   - Look for Z-R-C pattern: Zone touch → Reversal → Confirmation → Entry
   - Reversal and Confirmation candles must have small bodies (< $0.10)
   - Confirmation candle must be 50%+ outside the zone

4. **Trade Execution:**
   - Use ATM (At-The-Money) SPY options, same-day expiration (0DTE)
   - Demand zone = BUY CALLS, Supply zone = BUY PUTS
   - Position size: Start with 1 contract ($88-100), scale up to 100+ contracts

5. **Exit Strategy (Critical for Profitability):**
   - **Primary:** 15% profit target (exit immediately when hit)
   - **Secondary:** 10-minute maximum hold time (force exit)
   - **Risk Management:** Stop loss at zone boundary break

## **Technical Implementation Requirements**

### **Lumibot Framework Integration:**
```python
# Key components needed:
class ZrceStrategy(Strategy):
    parameters = {
        "version": "0.4.0",
        "symbol": "SPY",
        "position_size": 1,  # Scale from 1 to 100+ contracts
        "max_zone_height": 0.10,
        "profit_target_pct": 15,
        "max_hold_minutes": 10,
    }
    
    # Required methods:
    def before_market_opens(self):
        # Reset daily zones and state
        
    def on_trading_iteration(self):
        # Main strategy logic
        
    def monitor_active_trade(self):
        # Exit management with 15% target + 10min max
```

### **Data Requirements:**
- 5-minute SPY data for zone identification
- 1-minute SPY data for entry patterns  
- Real-time options chain data for ATM strikes
- Same-day expiration options (0DTE)

### **Backtesting Setup:**
```python
# Use PolygonDataBacktesting for historical data
backtest = Backtesting(
    datetime_start=datetime(2025, 5, 1),
    datetime_end=datetime(2025, 5, 31),
    budget=100000,  # Adjust for scaling tests
)
```

## **Proven Performance Metrics**
- **Test Date:** May 21, 2025 (instructor's $1500 winning day)
- **Entry:** 8:19:36 AM EDT, SPY 585 CALL
- **Exit:** 10-minute max hold trigger  
- **Result:** $5,900 profit (5.9% return) in 10 minutes
- **Position:** 100 contracts

## **Scaling Strategy (Based on Instructor's Plan)**
```
Week 1-4:   Paper trading (learn strategy)
Week 5-6:   1 contract  ($88-100 risk)
Week 7:     3 contracts ($264-300 risk)  
Week 8:     5 contracts ($440-500 risk)
Week 9:     10 contracts ($880-1000 risk)
Week 10:    15 contracts ($1320-1500 risk)
Week 11:    20 contracts ($1760-2000 risk)
Week 12:    30 contracts ($2640-3000 risk)
Week 13:    40 contracts ($3520-4000 risk)
Week 14:    50 contracts ($4400-5000 risk)
Week 15:    70 contracts ($6160-7000 risk)
Week 16:    100 contracts ($8800-10000 risk)
```

## **Critical Success Factors**
1. **Exit Timing:** The 10-minute max hold is CRUCIAL - holds longer than 10 minutes typically become losers
2. **Zone Quality:** Only trade zones with clear rejection patterns and proper height (≤ $0.10)
3. **Pattern Validation:** Strict adherence to small R/C candle bodies and sideways approach
4. **Risk Management:** Never risk more than 50% of account on single trade during scaling

## **Expected Deliverables**
1. Complete Lumibot strategy class with all methods implemented
2. Backtesting script that can run single days or full months
3. Position sizing logic that scales from 1 to 100+ contracts
4. Tearsheet generation for performance analysis
5. Demo trading capability for live validation

## **Testing Requirements**
- **Validation Test:** Must be profitable on May 21, 2025
- **Monthly Test:** Run full month backtest (May 2025) 
- **Scaling Test:** Simulate 16-week progression from $150 to $10,000+
- **Edge Cases:** Handle no-trade days and invalid setups gracefully

Generate a complete, production-ready implementation that matches these exact specifications and proven performance metrics.
