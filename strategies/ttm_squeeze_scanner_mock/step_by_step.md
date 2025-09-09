Here’s a clear, no-fluff, step-by-step guide to build the **“5-Dot TTM Squeeze”** scan in Thinkorswim (TOS):

1. **Open the scanner**

   * Go to **Scan** → **Stock Hacker**.

2. **Set the universe**

   * At the top: **Scan in** → **All Optionable**.
   * **Intersect with** → **Public** → **Weeklies** (better liquidity).

3. **Remove defaults**

   * Delete any preloaded filters you don’t need (e.g., price/volume) so you start clean.

4. **Add the Squeeze condition (5 dots)**

   * Click **Add filter** → **Study** → **Custom** → **ThinkScript Editor**.
   * Paste the 5-dot TTM Squeeze script (from the video description).
   * Set **Aggregation** to **Day** (or your preferred timeframe).
   * If you use intraday (1h/2h), **turn off Extended Hours** in the scan’s gear/settings.

5. **Add volatility (ATR) filter — optional but recommended**

   * **Option A (no code):** **Add filter** → **Study** → **Average True Range** → “**is at least**” → enter **2**; Length **14**; Aggregation **Day**.
   * **Option B (code):** **Study** → **Custom** → **ThinkScript Editor** → `ATR() >= 2`.

6. **(Optional) Add liquidity/quality filters**

   * **Stock** → **Last** “**is at least**” **10** (or your min price).
   * **Study** → **VolumeAvg** “**is at least**” **500,000** (or your min average volume).

7. **Save the scan**

   * Menu (≡) → **Save scan query…** → name it **“5-Dot Squeeze (D)”** (or similar).

8. **Run the scan**

   * Click **Scan**.
   * Verify a few charts (e.g., you should see the squeeze dots ≥ 5 in the lower study).

9. **Turn results into a watchlist**

   * Menu (≡) → **Save as watch list…** → choose a name.

10. **Get alerts when results change**

* From the scan menu or by right-clicking the saved scan in the left sidebar: **Alert when scan results change**.

### Tips & Troubleshooting

* **Too few results?** Lower the dots requirement in the script (e.g., 3) or reduce ATR threshold.
* **Too many results?** Increase ATR, add min price/volume, or filter by sectors.
* **Timeframes:** Keep your scan timeframe aligned with how you trade. If switching to intraday, double-check **Extended Hours = Off**.
* **Workflow:** Re-run daily, then sort your watchlist by ATR or % change to prioritize setups.
