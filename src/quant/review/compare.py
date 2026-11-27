"""Compare two weekly reviews and separate real change from sampling noise."""
from __future__ import annotations

import math
from typing import Any

REAL, NOISE, UNKNOWN = "real", "noise", "unmeasurable"

LABELS = {
    "avg_r": "متوسط R (خارج العيّنة)",
    "win": "نسبة الربح (خارج العيّنة)",
    "calib_gap": "فجوة معايرة Monte Carlo (الفعلي − المتوقع)",
    "ob_bullish": "OB صاعد: العائد الزائد",
    "ob_bearish": "OB هابط: العائد الزائد",
    "sweeps": "Sweeps: العائد الزائد",
    "support_hold": "ثبات الدعم",
    "resistance_hold": "ثبات المقاومة",
}


def _get(d: dict, *path: str) -> Any:
    for key in path:
        if not isinstance(d, dict) or key not in d:
            return None
        d = d[key]
    return d


def flatten_metrics(review: dict) -> dict[str, tuple[str, float | None, float | None]]:
    """name -> (Arabic label, value, standard error or None)."""
    out: dict[str, tuple[str, float | None, float | None]] = {}

    def put(name: str, label: str, value: Any, se: Any = None) -> None:
        if isinstance(value, (int, float)):
            out[name] = (label, float(value), None if se is None else float(se))

    for strategy, m in (review.get("walk_forward_pooled") or {}).items():
        put(f"wf.{strategy}.avg_r", f"{strategy} — {LABELS['avg_r']}", m.get("avg_r"), m.get("avg_r_se"))
        put(f"wf.{strategy}.win", f"{strategy} — {LABELS['win']}", m.get("win"), m.get("win_se"))
        put(f"wf.{strategy}.sharpe", f"{strategy} — Sharpe", m.get("avg_sharpe"))
        put(f"wf.{strategy}.worst_dd", f"{strategy} — أسوأ Drawdown", m.get("worst_dd"))

    mc = review.get("monte_carlo") or {}
    put("mc.calib_gap", LABELS["calib_gap"], mc.get("calib_gap_target"), mc.get("calib_gap_se"))
    put("mc.seed_sd", "تذبذب Monte Carlo بين البذور", mc.get("seed_sd_prob_target"))

    smc = review.get("smc") or {}
    for direction in ("bullish", "bearish"):
        ob = _get(smc, "order_blocks", direction) or {}
        put(f"smc.ob_{direction}", LABELS[f"ob_{direction}"], ob.get("excess"), ob.get("se"))
    put("smc.sweeps", LABELS["sweeps"], _get(smc, "sweeps", "excess"), _get(smc, "sweeps", "se"))
    put("smc.support_hold", LABELS["support_hold"], _get(smc, "support", "hold"), _get(smc, "support", "se"))
    put("smc.resistance_hold", LABELS["resistance_hold"], _get(smc, "resistance", "hold"),
        _get(smc, "resistance", "se"))

    for strategy, scenarios in (review.get("cost_sensitivity") or {}).items():
        put(f"cost.{strategy}.default", f"{strategy} — Avg R بالتكاليف الافتراضية",
            _get(scenarios, "default", "avg_r"))
    return out


def compare(current: dict, baseline: dict, sigma: float = 2.0) -> dict:
    """Changes in every metric present in both reviews.

    A change is `real` only when both reviews carry a standard error and the
    difference exceeds `sigma` combined standard errors; with a standard error
    but a smaller difference it is `noise`; without one it cannot be judged.
    """
    now, before = flatten_metrics(current), flatten_metrics(baseline)
    changes = []
    for name in sorted(set(now) & set(before)):
        label, new, se_new = now[name]
        _, old, se_old = before[name]
        delta = new - old
        if se_new is not None and se_old is not None:
            threshold = sigma * math.sqrt(se_new ** 2 + se_old ** 2)
            status = REAL if abs(delta) > threshold else NOISE
        else:
            threshold, status = None, UNKNOWN
        changes.append({"name": name, "label": label, "old": old, "new": new,
                        "delta": delta, "threshold": threshold, "status": status})

    cur_integrity, old_integrity = current.get("integrity", {}), baseline.get("integrity", {})
    cur_symbols, old_symbols = set(current.get("symbols", [])), set(baseline.get("symbols", []))
    return {
        "baseline_date": baseline.get("date"),
        "changes": sorted(changes, key=lambda c: (c["status"] != REAL, c["name"])),
        "added_symbols": sorted(cur_symbols - old_symbols),
        "removed_symbols": sorted(old_symbols - cur_symbols),
        "integrity_regressions": sorted(k for k, ok in cur_integrity.items()
                                        if not ok and old_integrity.get(k, True)),
        "integrity_fixed": sorted(k for k, ok in cur_integrity.items()
                                  if ok and not old_integrity.get(k, True)),
        "compared": len(changes),
        "real_changes": sum(c["status"] == REAL for c in changes),
    }
