"""Portfolio tracker built on the three-part `Position` model.

Read-only bookkeeping: positions come from a CSV the user maintains, prices
are supplied by the caller. Nothing here talks to a broker.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from quant.models.position import Position, PositionPart

# AED is pegged to the dollar at 3.6725.
DEFAULT_FX_TO_USD: dict[str, float] = {"USD": 1.0, "AED": 1 / 3.6725}

CSV_COLUMNS = [
    "symbol", "part", "entry_time", "entry_price", "shares",
    "stop_price", "target_price", "market", "currency",
]


class PortfolioTracker:
    """Positions plus cash, valued in USD."""

    def __init__(
        self,
        positions: list[Position],
        cash: float = 0.0,
        fx_to_usd: dict[str, float] | None = None,
    ) -> None:
        self.positions = positions
        self.cash = cash
        self.fx_to_usd = fx_to_usd or DEFAULT_FX_TO_USD
        for p in positions:
            self._fx(p)

    # ── Loading / saving ──────────────────────────────────────────────────────

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        prices: dict[str, float],
        cash: float = 0.0,
        fx_to_usd: dict[str, float] | None = None,
    ) -> "PortfolioTracker":
        """Load one row per filled part. Every symbol needs a price in `prices`."""
        return cls.from_frame(pd.read_csv(path), prices, cash, fx_to_usd)

    @classmethod
    def from_frame(
        cls,
        df: pd.DataFrame,
        prices: dict[str, float],
        cash: float = 0.0,
        fx_to_usd: dict[str, float] | None = None,
    ) -> "PortfolioTracker":
        """Build from a table with one row per filled part (columns: CSV_COLUMNS)."""
        df = df.copy()
        if "entry_time" in df.columns:
            df["entry_time"] = pd.to_datetime(df["entry_time"])
        missing_cols = set(CSV_COLUMNS) - set(df.columns)
        if missing_cols:
            raise ValueError(f"positions file is missing columns {sorted(missing_cols)}")
        no_price = sorted(set(df["symbol"]) - set(prices))
        if no_price:
            raise ValueError(f"no current price supplied for {no_price}")

        positions = []
        for symbol, rows in df.sort_values("part").groupby("symbol", sort=False):
            parts = [PositionPart(
                part=int(r.part), entry_time=r.entry_time.to_pydatetime(),
                entry_price=float(r.entry_price), shares=float(r.shares),
                stop_price=float(r.stop_price), target_price=float(r.target_price),
            ) for r in rows.itertuples()]
            positions.append(Position(
                symbol=symbol, parts=parts, current_price=float(prices[symbol]),
                market=str(rows["market"].iloc[0]), currency=str(rows["currency"].iloc[0]),
            ))
        return cls(positions, cash, fx_to_usd)

    def to_csv(self, path: str | Path) -> None:
        rows = [{
            "symbol": p.symbol, "part": part.part, "entry_time": part.entry_time,
            "entry_price": part.entry_price, "shares": part.shares,
            "stop_price": part.stop_price, "target_price": part.target_price,
            "market": p.market, "currency": p.currency,
        } for p in self.positions for part in p.parts if part.filled]
        pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(path, index=False)

    def update_prices(self, prices: dict[str, float]) -> list[str]:
        """Apply new prices; returns the symbols that had no price (left unchanged)."""
        stale = []
        for p in self.positions:
            if p.symbol in prices:
                p.current_price = float(prices[p.symbol])
            else:
                stale.append(p.symbol)
        return stale

    # ── Valuation (USD) ───────────────────────────────────────────────────────

    def _fx(self, position: Position) -> float:
        if position.currency not in self.fx_to_usd:
            raise ValueError(f"no FX rate to USD for currency '{position.currency}'")
        return self.fx_to_usd[position.currency]

    def value_usd(self, position: Position) -> float:
        return position.market_value * self._fx(position)

    def risk_usd(self, position: Position) -> float:
        """Loss from the current price down to the stop (0 if already below it)."""
        per_share = max(position.current_price - position.stop_price, 0.0)
        return per_share * position.total_shares * self._fx(position)

    @property
    def positions_value(self) -> float:
        return sum(self.value_usd(p) for p in self.positions)

    @property
    def equity(self) -> float:
        return self.cash + self.positions_value

    @property
    def unrealized_pnl(self) -> float:
        return sum(p.unrealized_pnl * self._fx(p) for p in self.positions)

    @property
    def open_risk(self) -> float:
        return sum(self.risk_usd(p) for p in self.positions)

    def get(self, symbol: str) -> Position | None:
        return next((p for p in self.positions if p.symbol == symbol), None)

    def to_dataframe(self) -> pd.DataFrame:
        equity = self.equity
        return pd.DataFrame([{
            "symbol": p.symbol,
            "market": p.market,
            "currency": p.currency,
            "shares": p.total_shares,
            "parts_filled": p.parts_filled,
            "avg_cost": p.avg_cost,
            "current_price": p.current_price,
            "stop": p.stop_price,
            "target": p.target_price,
            "value_usd": self.value_usd(p),
            "weight_pct": self.value_usd(p) / equity * 100 if equity else 0.0,
            "unrealized_pnl_usd": p.unrealized_pnl * self._fx(p),
            "pnl_pct": p.unrealized_pnl_pct * 100,
            "risk_usd": self.risk_usd(p),
        } for p in self.positions])
