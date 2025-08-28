# simulator/core.py

from typing import Dict, Any

def simulate(
    exchange_id: str = "binance",
    symbol: str = "BTC/USDT",
    notional_usd: float = 500.0,
    entry_price: float = None,
    stop_price: float = None,
    tp_price: float = None,
    holding_hours: float = 24.0,
    use_taker_fee: bool = True,
    net_rr_target: float = 2.0,
    **kwargs
) -> Dict[str, Any]:
    """
    Dummy implementation. 
    Nanti bisa dihubungkan ke CCXT untuk ambil orderbook & funding.
    """

    entry = entry_price or 50000.0
    stop = stop_price or entry * 0.98
    tp = tp_price or entry * 1.04

    slip = 0.05
    fee = 0.04 if use_taker_fee else 0.02
    funding = 0.01

    gross_reward = (tp - entry) / entry * 100
    gross_risk = (entry - stop) / entry * 100
    cost = slip * 2 + fee * 2 + funding * (holding_hours / 8)

    net_reward = gross_reward - cost
    net_risk = gross_risk + cost
    net_rr = net_reward / net_risk if net_risk > 0 else None

    return {
        "exchange": exchange_id,
        "symbol": symbol,
        "market_symbol": symbol,
        "entry": entry,
        "stop": stop,
        "tp": tp,
        "mid_price": entry,
        "notional_usd": notional_usd,
        "slippage_open_pct": slip,
        "slippage_close_pct": slip,
        "fee_pct_used": fee,
        "funding_per_interval_pct": funding,
        "funding_total_pct": funding * (holding_hours / 8),
        "G_risk_pct": gross_risk,
        "G_reward_pct": gross_reward,
        "C_total_pct": cost,
        "Net_reward_pct": net_reward,
        "Net_risk_pct": net_risk,
        "Net_RR": net_rr,
        "pass_threshold": bool(net_rr and net_rr >= net_rr_target),
    }
