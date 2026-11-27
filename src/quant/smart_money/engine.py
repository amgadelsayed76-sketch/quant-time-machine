"""Smart Money Engine — all SMC features in one pass."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd

from quant.smart_money import bos_choch, fvg as fvg_mod, liquidity as liq_mod
from quant.smart_money import order_blocks as ob_mod
from quant.smart_money.fvg import FairValueGap
from quant.smart_money.liquidity import LiquidityPool, LiquiditySweep
from quant.smart_money.order_blocks import OrderBlock

logger = logging.getLogger(__name__)

SIGNAL_COLUMNS = [
    "bos_bull", "bos_bear", "choch_bull", "choch_bear", "trend",
    "sweep_above", "sweep_below",
    "range_top", "range_bottom", "equilibrium", "premium_zone", "discount_zone",
]


@dataclass
class SmartMoneyResult:
    """`df` holds per-bar causal columns; the lists are snapshots as of the last bar."""

    df: pd.DataFrame
    order_blocks: list[OrderBlock]
    fvgs: list[FairValueGap]
    liquidity_pools: list[LiquidityPool]
    sweeps: list[LiquiditySweep]

    @property
    def trend(self) -> int:
        return int(self.df["trend"].iloc[-1])

    @property
    def zone(self) -> str:
        last = self.df.iloc[-1]
        if last["premium_zone"]:
            return "premium"
        if last["discount_zone"]:
            return "discount"
        return "equilibrium"

    def nearest_order_block(self, direction: str) -> OrderBlock | None:
        current = float(self.df["close"].iloc[-1])
        blocks = [b for b in self.order_blocks if b.direction == direction]
        return min(blocks, key=lambda b: abs(b.midpoint - current), default=None)

    def summary(self) -> dict[str, Any]:
        return {
            "trend": {1: "bullish", -1: "bearish", 0: "unknown"}[self.trend],
            "zone": self.zone,
            "order_blocks": len(self.order_blocks),
            "fvgs": len(self.fvgs),
            "liquidity_pools": len(self.liquidity_pools),
            "sweeps": len(self.sweeps),
        }


class SmartMoneyEngine:
    """Compute BOS/CHoCH, order blocks, FVGs, liquidity and premium/discount zones."""

    def __init__(
        self,
        lookback: int = 5,
        ob_max_lookback_bars: int = 20,
        fvg_min_size_pct: float = 0.001,
        fvg_mitigation_pct: float = 0.5,
        liq_tolerance_pct: float = 0.002,
        liq_min_touches: int = 2,
    ) -> None:
        self.lookback = lookback
        self.ob_max_lookback_bars = ob_max_lookback_bars
        self.fvg_min_size_pct = fvg_min_size_pct
        self.fvg_mitigation_pct = fvg_mitigation_pct
        self.liq_tolerance_pct = liq_tolerance_pct
        self.liq_min_touches = liq_min_touches

    def compute(self, df: pd.DataFrame) -> SmartMoneyResult:
        self._validate(df, self.lookback)
        out = df.copy()

        structure = bos_choch.market_structure(df, self.lookback)
        for col in ("bos_bull", "bos_bear", "choch_bull", "choch_bear"):
            out[col] = structure[col].astype(int)
        out["trend"] = structure["trend"]

        sweep_cols = liq_mod.sweep_signals(df, self.lookback)
        out["sweep_above"] = sweep_cols["sweep_above"].astype(int)
        out["sweep_below"] = sweep_cols["sweep_below"].astype(int)

        # Dealing range = last confirmed swing high / low; above the midpoint is premium.
        levels = bos_choch.confirmed_swing_levels(df["high"], df["low"], self.lookback)
        out["range_top"] = levels["last_swing_high"]
        out["range_bottom"] = levels["last_swing_low"]
        out["equilibrium"] = (out["range_top"] + out["range_bottom"]) / 2
        out["premium_zone"] = (out["close"] > out["equilibrium"]).astype(int)
        out["discount_zone"] = (out["close"] < out["equilibrium"]).astype(int)

        result = SmartMoneyResult(
            df=out,
            order_blocks=ob_mod.find_order_blocks(
                df, self.lookback, self.ob_max_lookback_bars),
            fvgs=fvg_mod.find_fvgs(
                df, self.fvg_min_size_pct, self.fvg_mitigation_pct),
            liquidity_pools=liq_mod.find_liquidity_pools(
                df, self.liq_tolerance_pct, self.liq_min_touches, self.lookback),
            sweeps=liq_mod.find_liquidity_sweeps(df, self.lookback),
        )
        logger.debug("SmartMoneyEngine: %s", result.summary())
        return result

    def compute_multi_timeframe(
        self, frames: dict[str, pd.DataFrame]
    ) -> dict[str, SmartMoneyResult]:
        """Run the engine on each timeframe's OHLCV frame."""
        return {tf: self.compute(frame) for tf, frame in frames.items()}

    @staticmethod
    def _validate(df: pd.DataFrame, lookback: int) -> None:
        missing = {"open", "high", "low", "close", "volume"} - set(df.columns)
        if missing:
            raise ValueError(f"SmartMoneyEngine: missing columns {missing}")
        if len(df) < 2 * lookback + 1:
            raise ValueError(
                f"SmartMoneyEngine: need at least {2 * lookback + 1} bars, got {len(df)}"
            )


_engine: SmartMoneyEngine | None = None


def get_engine(**kwargs: Any) -> SmartMoneyEngine:
    global _engine
    if _engine is None or kwargs:
        _engine = SmartMoneyEngine(**kwargs)
    return _engine
