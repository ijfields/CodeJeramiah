Excellent point. A deeper dive into the `mku_transcript.txt` file reveals several crucial, specific details that will significantly enhance the algorithm's precision.

Based on that transcript, here is the fully revised and refined set of instructions. This version includes more quantitative rules and clearer conditions for what constitutes a valid "A+" trade.

### **Project Objective (Final Refined Version)**

Create a highly specific trading algorithm to automate the "Day Trading Match Cards" strategy for the **SPY (S&P 500 ETF)**. The algorithm must use a dual-timeframe approach, identifying key trading zones on the 5-minute chart and executing entries on the 1-minute chart. The primary directive is to filter for and execute *only* the highest probability "A+" setups by strictly adhering to the refined rules below.

---

### **Algorithm Logic & Instructions (Final Refined Version)**

#### **1. Initialization Phase: 5-Minute Chart & Zone Definition**

This phase runs once daily to set up the trading environment.

* [cite_start]**Asset:** SPY (S&P 500 ETF) [cite: 39]
* [cite_start]**Primary Timeframe:** 5-minute chart [cite: 43, 63]
* [cite_start]**Activation Time:** **9:30 AM CST**[cite: 46, 47]. The algorithm will not consider any trades before this time.
* **Function: `define_and_draw_major_zones()`**
    * [cite_start]At 9:30 AM CST, the function analyzes the chart from the 8:30 AM CST open up to the current time[cite: 46, 47].
    * **Major Demand Zone (Support):**
        * It identifies the lowest point of the morning session.
        * [cite_start]A "support line" is drawn precisely at the **bottom of the candle bodies** at this low point, not on the wicks[cite: 49, 50].
        * A green rectangle, representing the demand zone, is drawn *above* this support line. [cite_start]The height of this zone must be **exactly 10 cents**[cite: 52, 54].
    * **Major Supply Zone (Resistance):**
        * [cite_start]It identifies the highest point where two candles (green and red) meet in the morning session[cite: 50, 51].
        * [cite_start]A "resistance line" is drawn at the top of the candle bodies at this high point[cite: 51].
        * A red rectangle, representing the supply zone, is drawn *below* this resistance line. [cite_start]The zone's height is determined by the size of the candle body, but its **maximum size cannot exceed 10 cents**[cite: 55, 56, 60].
    * **Dynamic Zone Updates:** The algorithm must continuously monitor for new highs or lows of the day after 9:30 AM. [cite_start]If a new high or low is established, the corresponding Major Supply or Demand Zone must be **redrawn and updated** to reflect the new price level[cite: 60].

---

#### **2. Monitoring & Analysis Phase: The Setup Conditions**

The algorithm waits for specific conditions to be met before considering a trade.

* **Condition 1: Zone Tap (5-Min Chart)**
    * The algorithm waits for the price to return and touch one of the pre-defined Major Zones. [cite_start]Upon a confirmed tap, it shifts focus to the 1-minute chart for entry analysis[cite: 63].

* **Condition 2: `confirm_sideways_approach()` (Critical Filter)**
    * This is a crucial rule to validate a high-quality setup. [cite_start]The algorithm must verify that the price action, after the zone was created, moved **sideways or away from the zone for a period before returning to test it**[cite: 58, 61].
    * [cite_start]**Invalidation Rule:** If the price creates a zone and then breaks through it *immediately* or very quickly without moving away first, the setup is **invalid** and no trade should be considered[cite: 58, 61]. This prevents trading against strong, immediate momentum.

---

#### **3. Execution Phase: 1-Minute Chart Entry**

This "micro" phase executes the trade based on a precise candle pattern.

* [cite_start]**Execution Timeframe:** 1-minute chart[cite: 63].
* **Function: `find_and_validate_entry_pattern()`**
    * After the 5-minute zone is tapped and the sideways approach is confirmed, this function looks for the following specific candle sequence on the 1-minute chart:
        * [cite_start]**The "Zone Candle":** The candle that first enters the major zone[cite: 64].
        * **The "Reversal Candle":** The next candle that shows a move away from the zone.
        * **The "Confirmation Candle":** A subsequent candle that continues the reversal.
    * **Entry Signal:** The trade is entered on the candle following a valid confirmation.

* **Function: `execute_and_manage_trade()`**
    * **Entry:** Place a market order based on the validated 1-minute entry signal.
    * **Stop-Loss (SL):** Place the SL just outside the Major Zone (e.g., a few ticks below the demand zone for a long trade).
    * **Take-Profit (TP):** The TP target is the opposing Major Zone defined on the 5-minute chart.
    * **One Trade Goal:** The primary objective is to capture **one clean, high-quality trade per day** to meet the daily profit target. [cite_start]The algorithm should not overtrade[cite: 62].