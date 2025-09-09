"""
Tradier fee helper for backtests.

This module provides a simple approximation of Tradier options fees so backtests
produce non-zero trade_cost and more realistic PnL. Because the Lumibot
backtester applies fees as static flat/percent amounts (not per contract), we
map the per-contract schedule to an equivalent percent of notional using an
assumed average option premium (defaults to $2.50 per contract => $250 notional
per contract with 100 multiplier).

References:
- Tradier pricing (commissions and pass-throughs): https://tradier.com/individuals/pricing

Usage:
    from strategies.mk_university.zrce_strategy.tradier_fees import get_trading_fees
    buy_fees, sell_fees = get_trading_fees(plan="pro", avg_option_premium=2.50)
    strategy.run_backtest(..., buy_trading_fees=buy_fees, sell_trading_fees=sell_fees)

Notes:
- This is an approximation. For accurate per-contract fees, integrate broker
  fills/confirm data. Here we include: commission + clearing + ORF + TAF.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from lumibot.entities import TradingFee


@dataclass
class TradierFeeConfig:
    # Per-contract commissions (USD)
    commission_equity_option: float  # e.g., 0.35 (Lite), 0.00 (Pro/Pro Plus)
    # Pass-through per-contract (USD)
    clearing_fee: float = 0.0775
    orf_fee: float = 0.02425
    taf_fee: float = 0.00279

    @property
    def per_contract_total(self) -> float:
        return self.commission_equity_option + self.clearing_fee + self.orf_fee + self.taf_fee


PLAN_TO_CONFIG = {
    # Lite: $0.35 per contract commissions
    "lite": TradierFeeConfig(commission_equity_option=0.35),
    # Pro: $0 commissions for equity/ETF options (index options excluded)
    "pro": TradierFeeConfig(commission_equity_option=0.00),
    # Pro Plus: same $0 for equity/ETF options
    "pro_plus": TradierFeeConfig(commission_equity_option=0.00),
}


def _percent_from_per_contract(per_contract_usd: float, avg_option_premium: float, multiplier: int = 100) -> float:
    """Convert a per-contract USD fee to a percent of order notional.

    percent = fee / (avg_premium * multiplier)
    """
    notional = max(0.01, avg_option_premium) * multiplier
    return per_contract_usd / notional


def get_tradier_fee_percent(plan: str = "pro", avg_option_premium: float = 2.50) -> float:
    """Return an approximate percent fee to mimic Tradier's per-contract costs.

    - plan: one of {"lite", "pro", "pro_plus"}
    - avg_option_premium: assumed premium per contract in USD (default $2.50)
    """
    cfg = PLAN_TO_CONFIG.get(plan.lower())
    if cfg is None:
        cfg = PLAN_TO_CONFIG["pro"]
    return _percent_from_per_contract(cfg.per_contract_total, avg_option_premium)


def get_trading_fees(plan: str = "pro", avg_option_premium: float = 2.50) -> Tuple[List[TradingFee], List[TradingFee]]:
    """Build TradingFee lists (buy, sell) for Lumibot backtester.

    We use a single percent_fee to approximate per-contract costs.
    """
    percent = get_tradier_fee_percent(plan=plan, avg_option_premium=avg_option_premium)
    fee = TradingFee(percent_fee=percent)
    return [fee], [fee]


__all__ = [
    "TradierFeeConfig",
    "get_tradier_fee_percent",
    "get_trading_fees",
]

