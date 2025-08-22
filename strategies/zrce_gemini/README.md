# ZRCE Gemini Strategy

This directory contains the `ZrceGemini` Lumibot strategy, a precise, quantitative implementation of the Zone, Reversal, Confirmation, Entry (ZRCE) trading strategy.

## Strategy Logic

The strategy is based on a specific set of rules outlined in `docs/mk_university/zrce_strategy/gemini_zrce.md`. It operates on a dual-timeframe analysis of SPY, using 5-minute candles to establish zones and a 1-minute chart to find entry patterns.

### 1. Zone Definition (5-Minute Chart)

- **Activation Time:** Zone analysis begins after 9:30 AM CST (10:30 AM EST).
- **Supply Zone (Resistance):** Drawn from the top of the candle bodies at the session high, specifically where a green candle is followed by a red one.
- **Demand Zone (Support):** Drawn from the bottom of the candle bodies at the session low.
- **Zone Height:** Both zones are exactly 10 cents high.
- **Dynamic Updates:** The zones are dynamically recalculated and moved if a new high or low of day is made.

### 2. Setup Validation (5-Minute Chart)

Before an entry is considered, a setup must be validated:

- **Zone Tap:** A 5-minute candle must touch the supply or demand zone.
- **Sideways Approach Filter:** To prevent trading against strong momentum, the strategy confirms that at least 15 minutes (3 candles) have passed between the zone's creation/last update and the tap. Setups that form and tap a zone too quickly are invalidated.

### 3. Entry Pattern (1-Minute Chart)

Once a 5-minute setup is validated, the strategy switches to a 1-minute chart to find the following Z-R-C (Zone -> Reversal -> Confirmation) pattern:

- **Zone Candle:** A 1-minute candle touches the established 5-minute zone.
- **Reversal Candle:** The next candle must be a reversal (e.g., a green candle for a demand zone bounce).
- **Confirmation Candle:** The next candle must continue in the direction of the reversal.

### 4. Trade Execution & Management

- **Entry:** A market order is placed upon confirmation of the 1-minute Z-R-C pattern.
- **Contract:** An At-The-Money (ATM) option is used (Call for demand, Put for supply).
- **Exit Logic:** The strategy uses a robust manual monitoring system for backtesting. On every iteration, it checks the underlying SPY price against the SL/TP levels.
  - **Stop Loss:** Placed 2 cents outside the entry zone (e.g., 2 cents below a demand zone).
  - **Take Profit:** Placed at the opposing major zone.
- **Daily Limit:** The strategy will only take one trade per day.

## Validation

The core logic of this strategy was successfully validated against the market data for **May 21, 2025**. On this day, the strategy correctly:
1.  Established and dynamically updated the major zones.
2.  Filtered out invalid setups during the morning volatility using the sideways approach rule.
3.  Identified a valid A+ setup in the afternoon.
4.  Entered a trade based on the 1-minute Z-R-C pattern.
5.  Triggered a stop-loss exit based on the underlying price movement.

This confirms that the implementation aligns with the rules defined in the source document.
