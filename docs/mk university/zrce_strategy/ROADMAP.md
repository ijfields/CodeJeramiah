### ZRCE Strategy Comprehensive Roadmap

ZRCE is a profitable manual strategy. Our goal is to implement it faithfully, demonstrate profitability with reproducible backtests, and verify that the algo logic matches the MK University match cards/transcript. This plan unifies data readiness (Polygon Flat Files), configurable exits (TP/SL/Trailing/partials), parity checks against match cards, scalable backtests and analytics, and forward demos.

## Phases

1) Data readiness (Polygon Flat Files, EST normalization)
- Source: Polygon options Flat Files (per-contract minute bars and chains). Stage to `data/raw/polygon_flatfiles/`.
- Normalize time to EST across all aggregates; persist processed parquet in `data/processed/options_min/`.
- Backfill target window (≥ 2 years) for SPY same-day weeklies, with re-runs for known failure days.
- Scripts: extend `scripts/preprocess_polygon_options.py` to read Flat Files; add `scripts/download_polygon_flatfiles.py` to automate fetch with retries; document in `docs/polygon_data_access_guide.md`.

2) Scalable backtests (fees, slippage, determinism)
- Use scalable framework/batch runner and realistic fees via `strategies/mk_university/zrce_strategy/tradier_fees.py` or `get_trading_fees("pro", 2.50)`.
- Deterministic runs: version inputs, freeze seeds, save configs and parameter stamps under `logs/scalable_backtests/`.
- Data priority: staged Flat Files → live Polygon API fallback (telemetry when falling back).

3) Make exits configurable (TP/SL/Trail)
- Parameters: `fixed_take_profit_pct`, `fixed_stop_loss_pct`, `trailing_stop_percentage`, `trail_activation_profit_pct`, `break_even_buffer_pct`, `max_hold_minutes`, optional partials (`first_tp_pct`, `first_tp_size`, `second_tp_pct`).
- Wire into `initialize` and replace hardcoded values in `ZRCE_Strategy_Second_Chance.py` around entry, fill handling, trailing, and manual TP/SL/EOD.
- Surface in `config/mk_university/zrce_strategy/scalable_config.json`.

4) Trailing stop and breakeven
- Activate trailing only after profit ≥ `trail_activation_profit_pct`.
- Move stop to breakeven + `break_even_buffer_pct` on activation; then trail by `trailing_stop_percentage`.
- Ensure no conflict with fixed TP/SL checks.

5) Partial profit-taking (optional)
- At `first_tp_pct`, sell `first_tp_size`; move stop on remainder to breakeven + buffer and enable trailing.
- At `second_tp_pct` (or continue trailing), exit remainder or hold to time/EOD.

6) Dynamic profit targets (toggles)
- Toggles: `use_vwap_tp`, `use_pivot_tp`, `use_minor_zone_tp`.
- Compute nearest of fixed TP, VWAP TP, minor-zone TP, pivot TP; choose minimum.

7) Time-based exits
- Keep noon flatten in backtests configurable via `backtest_flatten_time` if `trading_hours.end` > 12:00.
- Keep `max_hold_minutes` configurable per session.

8) Logging and analytics
- Tag exits: `TP`, `Partial_TP`, `SL`, `TS`, `TimeStop`, `EOD`, `Pivot_TP`, `VWAP_TP`.
- Include reason, entry/exit, pct_return, hold_minutes in trades CSV and a lightweight tracker.
- Aggregate: TP hit rate, SL rate, avg hold, avg R, drawdown to TP.

9) Match card parity (transcript + `public/match` images)
- Codify A+/B+/C+/D/F/S grading from `docs/mk_university/zrce_strategy/transcripts/match transcript.txt`.
- Build a parity harness that logs, per trade: `setup_grade, zone_type, trigger_level, entry_reason, exit_reason, holding_minutes, rr_est, pnl_pct`.
- Create a checklist evaluator that asserts all five A+ criteria before entry (Major Zone; Z,R,C,E; Sideways; Small RC; Clear same-day TP). Expose a `--require_aplus` test mode.
- Dataset: use curated dates plus visual references from `public/match/images/` and `docs/.../known_setup_dates.csv`; store expected grades and outcomes for parity tests.

10) Profitability proof (focused and long-window tearsheets)
- Focused: re-run 2025-05-21 (09:30–12:00 EST) to confirm +10% TP close at 10:59 and correct `reason=TP`.
- Long-window: produce multi-month tearsheet and JSON summary; compare to SPY benchmark.
- Output to `logs/` and `results/` with parameter stamps.

11) Forward demo (paper) and pilot
- 2–4 weeks on a demo broker; same order templates (marketable limit exits). Capture P&L, slippage, exit reasons.
- Bundle dashboard (HTML + CSV) and quickstart for friends & family pilot.

12) Hosting and automation
- Choose hosting (Railway/Render/Fly/VPS) for scheduled focused/full-day runs; publish artifacts to `results/`.
- Minimal pipeline: env secrets, scheduled jobs, retention policy for logs and data.
- Default (TP=10%, SL=10%, Trail=10%): single TP exit at 10:59.
- Partials: 50% at 8% TP; remainder trails or exits by noon.

8) Sweeps and reproducibility
- Parameter grids: TP {8,10,12}% × SL {6,8,10}% × Trail {8,10,12}% × Partial size {50,66}%.
- Update scalable runner to stamp logs with params.

9) Live parity and safety
- Backtests: manual exits (no options brackets); live: prefer bracket, OCO on fill fallback.

## KPIs
- TP hit rate; SL rate; Partial_TP rate
- Average R multiple; average hold minutes
- Max adverse excursion before TP; max favorable excursion before SL
- Noon flatten rate in backtests; reason distribution across exits
 - Grade-to-outcome matrix (A+/B+/C+/D/F): win rate, avg R, MAE/MFE per grade
 - Slippage impact vs backtest; percent of days with A+ opportunity

## Engineering Checklists

- Data & Flat Files
  - [ ] `scripts/download_polygon_flatfiles.py` implemented (resume, retries)
  - [ ] `scripts/preprocess_polygon_options.py` supports Flat Files → parquet with EST timestamps
  - [ ] Data availability documented; fallback to API telemetry

- Parameters/config
  - [ ] Add parameters to strategy and config
  - [ ] Read parameters in `initialize`
  - [ ] Replace hardcoded TP/SL/trail values

- Trailing & breakeven
  - [ ] Trail activates after `trail_activation_profit_pct`
  - [ ] Stop moves to breakeven + buffer on activation
  - [ ] Trail updates do not conflict with fixed TP/SL

- Partials
  - [ ] First TP partial reduces quantity
  - [ ] Remaining position stop to breakeven + buffer
  - [ ] Second TP or trailing to EOD/time-stop

- Dynamic TPs
  - [ ] VWAP TP calculation
  - [ ] Minor-zone TP detection
  - [ ] Pivot TP retained; choose minimum target

- Time exits
  - [ ] Noon flatten configurable for backtests
  - [ ] `max_hold_minutes` enforced

- Logging/analytics
  - [ ] Exit reason tagging everywhere TP/SL/TS/Time/EOD
  - [ ] Setup grade logged on entry
  - [ ] Lightweight tracker CSV records grade, reason, and pct_return
  - [ ] Per-run aggregates computed

- Tests
  - [ ] Grade-to-outcome tests across sample weeks
  - [ ] May 21 focused session default asserts TP at 10:59
  - [ ] Partials scenario asserts early partial exit and remainder handling

## Lightweight Tracker
- File: `logs/zrce_trade_tracker.csv`
- Rows: `timestamp, action, symbol, right, strike, expiration, quantity, entry_time, entry_price, price, pct_return, setup_grade, reason`
- Entry row written on fill; exit row includes reason (TP/SL/TS/EOD/TimeStop/etc.).

## Next 72 hours (concrete)
- DONE: Flat Files downloader + preprocessor; processed 2025-05-21 to parquet (EST).
- DONE: 0DTE preference with parquet fallback; VWAP-or-fixed TP; zone-based SL for backtests.
- TODO: `require_aplus` gate and parity tests using `docs/.../known_setup_dates.csv`.
- TODO: Sweep TP percent and zone buffer; generate comparison CSV.

