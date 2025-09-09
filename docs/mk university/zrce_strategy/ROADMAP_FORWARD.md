Ran tool
Ran tool
### Plan to reach 2-year profitable tearsheet, forward demo, and pilot

- Phase 1 — Data readiness (0DTE)
  - Confirm Polygon options coverage for same-day SPY weeklies (chains + per-contract minute bars).
  - If gaps, stage per-contract minute aggregates (Flat Files T+1; see Polygon Flat Files sample minute aggregates: https://polygon.io/docs/flat-files/quickstart#sample-data).
  - Normalize timezone to EST for backtests.

- Phase 2 — Scalable 2-year backtests
  - Use scalable framework/batch runner; inject fees via get_trading_fees("pro", 2.50).
  - Persist logs to logs/scalable_backtests/.
  - Re-run any failure days with staged per-contract minute bars.

- Phase 3 — Analytics and long-window tearsheet
  - Aggregate logs; run performance_analytics.py (safe histogram, no KDE crash).
  - Produce dashboard, comparison CSV, and summary JSON.
  - Generate a long-window tearsheet (multi-day window).

- Phase 4 — Forward demo (paper)
  - Run 2–4 weeks on a demo broker; same order templates (marketable limit exits).
  - Capture P&L, slippage vs backtest, exit reasons.

- Phase 5 — Friends & family pilot
  - Bundle a read-only dashboard (HTML + CSV) and a quickstart.
  - Distribute a simplified runner script; provide a feedback form.

- Phase 6 — Hosting
  - Choose one: Replit (quick), Railway/Render/Fly (cron + env), VPS/EC2 (systemd/cron), or GitHub Actions (batch backtests).
  - Minimal pipeline: env secrets, scheduled focused/full-day runs, publish artifacts to results/.

- Phase 7 — Docs and handoff
  - Quickstart, risk policy (trail/breakeven/time-stop), data assumptions, troubleshooting.

- Setup taxonomy (Match transcript)
  - Grade criteria: Major zone; ZRCE (Z,R,C,E); sideways; small RC candles; clear same-day TP.
  - Grades: A+ (5/5), B+ (4/5), C+ (3/5), D+ (2/5), F (≤1/5), S (satisfactory: no trade).
  - Entry rule for calls: break of confirmation high + $0.10 (CST doc) — mirrored for puts at supply.
  - Log per trade: setup_grade, zone_type, trigger_level, entry_reason, exit_reason, holding_minutes, rr_est, pnl_pct.

If you want, I’ll add a `strategies/mk_university/zrce_strategy/ROADMAP.md` file with these phases, KPIs, and checklists, and wire a small tracker to log setup_grade and reasons per trade.

---

Consolidation note (read this first)
- The forward plan above has been consolidated into a single comprehensive roadmap: `strategies/mk_university/zrce_strategy/ROADMAP.md`.
- Key additions based on your notes and match cards/transcript:
  - Polygon Flat Files pipeline (download → preprocess → EST parquet) to ensure robust backtests.
  - Match-card parity harness: codifies A+/B+/C+/D/F/S criteria and asserts A+ gating when enabled.
  - Configurable exits (TP/SL/Trail/Partials) with reason-coded logging and a lightweight tracker CSV.
  - Scalable, parameter-stamped backtests, long-window tearsheet, and forward paper demo.
  - Concrete 72-hour checklist to bootstrap data + parity + focused-day proof (2025-05-21).

See `ROADMAP.md` for the canonical, up-to-date plan, KPIs, and engineering checklists.