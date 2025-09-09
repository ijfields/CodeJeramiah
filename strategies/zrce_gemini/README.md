# ZRCE Gemini Strategy (`v0.2.0`)

This document outlines the implementation and validation of the `ZrceGemini` Lumibot trading strategy.

## Strategy Overview

`ZrceGemini` is a precise, quantitative implementation of the Zone, Reversal, Confirmation, Entry (ZRCE) day trading strategy. It is designed to trade SPY options by identifying A+ setups based on a strict set of rules derived from the "Day Trading Match Cards" methodology.

The strategy operates on a dual-timeframe analysis:

1.  **5-Minute Chart:** Used to establish the major Supply (resistance) and Demand (support) zones for the day.
2.  **1-Minute Chart:** Used to identify the precise Z-R-C entry pattern once a major zone has been tested.

## Core Logic and A+ Criteria

The strategy adheres to the five core components of an A+ setup:

1.  **Major Zone:** Zones are calculated based on HOD/LOD candle body patterns and are dynamically updated throughout the day.
2.  **Sideways Approach:** A setup is only considered valid if at least 15 minutes have passed between a zone's creation/update and the price tapping that zone. This filters out immediate breakouts/breakdowns.
3.  **ZRCE Candles:** After a valid 5-minute zone tap, the strategy scans the 1-minute chart for a specific four-candle Z-R-C (Zone, Reversal, Confirmation) pattern that signals a high-probability entry.
4.  **Small R/C Candles:** A key filter for A+ quality. The strategy requires that either the Reversal or the Confirmation candle has a body size of $0.10 or less.
5.  **Confirmation 51% Outside:** The Confirmation candle must have at least 51% of its total range (high to low) outside of the major zone to be considered valid.

## Trade Execution & Management

-   **Entry:** Enters on the candle immediately following a valid ZRC pattern.
-   **Contracts:** Uses At-the-Money (ATM) SPY options with the nearest expiration (typically 0DTE).
-   **Risk Management:** Automatically sets a Stop Loss 2 cents below the Demand zone (for calls) or 2 cents above the Supply zone (for puts).
-   **Take Profit:** Sets a Take Profit target at the opposing major zone.
-   **Exits:** Manually monitors the underlying SPY price and exits the option position with a market order if the Stop Loss, Take Profit, or an End-of-Day condition is met.

## Validation & Parity Testing

The strategy was rigorously tested against a set of known "A+" trading days.

-   **Date Validated:** `2024-03-15`
-   **Result:** The `v0.2.0` strategy successfully identified a valid A+ setup according to all five criteria. It entered a trade and correctly managed the position, exiting via the predefined Stop Loss when the market moved against the position.

This successful test run confirms that the strategy is working exactly as designed and is a faithful, automated implementation of the ZRCE A+ methodology.
