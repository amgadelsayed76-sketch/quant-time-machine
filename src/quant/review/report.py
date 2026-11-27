"""Arabic markdown, JSON and HTML reports for the weekly review.

RC5 Section 10 — Research Report Generator.
IS_PAPER=True  READ_ONLY=True — no orders, no recommendations.
"""
from __future__ import annotations

import html as _html
import json as _json

from quant.review.compare import REAL, UNKNOWN

INTEGRITY_LABELS = {
    "monte_carlo_min_paths": "Monte Carlo ينفّذ 10,000 مسار على الأقل",
    "monte_carlo_seed_reproducible": "البذرة نفسها تعطي نتيجة مطابقة",
    "monte_carlo_probabilities_sum_to_one": "مجموع احتمالات الهدف/الوقف/لا شيء = 1",
    "monte_carlo_ci_ordered": "فواصل الثقة مرتبة",
    "no_lookahead": "لا انحياز للمستقبل (اختبار الاقتطاع على البيانات الحقيقية)",
    "data_fresh": "البيانات حديثة",
    "no_zero_volume_or_gaps": "لا ثغرات ولا شموع بلا حجم",
}


def _pct(x, digits: int = 1) -> str:
    return "—" if x is None else f"{x * 100:.{digits}f}%"


def _num(x, digits: int = 2, sign: bool = False) -> str:
    return "—" if x is None else f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def priorities(review: dict, comparison: dict | None, thresholds: dict) -> list[str]:
    """Up to three next-week priorities, ordered by severity, derived from the measurements."""
    items: list[str] = []
    failed = [INTEGRITY_LABELS.get(k, k) for k, ok in review["integrity"].items()
              if not ok and k not in ("data_fresh", "no_zero_volume_or_gaps")]
    if failed:
        items.append("إصلاح فوري لفحوص السلامة الفاشلة: " + "، ".join(failed))

    stale = [s for s, d in review["data"].items() if d["stale_days"] > thresholds.get("max_stale_days", 4)]
    if stale:
        items.append("تحديث البيانات المتأخرة: " + "، ".join(stale))

    cov = review["coverage"]
    if cov["adx_missing"]:
        items.append("توفير بيانات سوق أبوظبي (ADX): " + "، ".join(cov["adx_missing"])
                     + " — ملفات CSV في data/raw أو تفعيل موصل ADX MCP")

    pooled = [m["n"] for m in review["walk_forward_pooled"].values()]
    if pooled and max(pooled) < thresholds.get("min_pooled_trades", 150):
        items.append(f"توسيع عيّنة الأسهم: أكبر عدد صفقات مجمّعة خارج العيّنة {max(pooled)} "
                     f"من {thresholds.get('min_pooled_trades', 150)} المطلوبة لتضييق فواصل الثقة")

    mc = review["monte_carlo"]
    if mc["calib_gap_target"] is not None and mc["calib_gap_se"] and \
            abs(mc["calib_gap_target"]) > thresholds.get("noise_sigma", 2.0) * mc["calib_gap_se"]:
        items.append("فحص انحياز معايرة Monte Carlo: فجوة الهدف "
                     f"{mc['calib_gap_target'] * 100:+.1f} نقطة تتجاوز الضوضاء المتوقعة")

    odd = [s for s, d in review["data"].items()
           if d["moves_gt_25pct"] >= thresholds.get("anomalous_move_count", 5)]
    if odd:
        items.append("التحقق يدوياً من الحركات اليومية الشاذة (>25%) في: " + "، ".join(odd))

    if comparison and comparison["real_changes"]:
        items.append(f"مراجعة {comparison['real_changes']} تغيّر حقيقي عن خط الأساس (القسم 8)")
    items.append("تكرار المراجعة وتتبع الاتجاه عند توفر خط أساس أطول")
    return items[:3]


def render(review: dict, comparison: dict | None, thresholds: dict, today_label: str,
          known_limits: dict | None = None) -> str:
    cov, mc, smc = review["coverage"], review["monte_carlo"], review["smc"]
    pooled = review["walk_forward_pooled"]
    L: list[str] = []

    partial = []
    if cov["adx_missing"]:
        partial.append("بيانات ADX غير متوفرة")
    if comparison is None:
        partial.append("لا خط أساس سابق للمقارنة")
    partial.append("إطار يومي فقط (لا بيانات داخل اليوم)")
    L += [f"# مراجعة أسبوعية — Quant Time Machine ({today_label})", "",
          f"**حالة المراجعة:** {'جزئية — ' + '، '.join(partial) if partial else 'كاملة'}", ""]

    L += ["## 1. ملخص الحالة", ""]
    for key, ok in review["integrity"].items():
        line = f"- {'✅' if ok else '❌'} {INTEGRITY_LABELS.get(key, key)}"
        if not ok and key == "no_zero_volume_or_gaps":
            # say WHICH symbols trip this data-quality check, so a known vendor gap is not read as a new fault
            who = [f"{s} ({'حجم صفر ' + str(d['zero_volume']) if d.get('zero_volume') else ''}"
                   f"{'؛ ' if d.get('zero_volume') and d.get('gaps_gt5d') else ''}"
                   f"{'ثغرات >5 أيام ' + str(d['gaps_gt5d']) if d.get('gaps_gt5d') else ''}"
                   f"{' — معروف' if s.upper() in {k.upper() for k in (known_limits or {})} else ''})"
                   for s, d in review["data"].items() if d.get("zero_volume") or d.get("gaps_gt5d")]
            if who:
                line += " — بسبب: " + "، ".join(who) + " (فحص جودة بيانات وليس فحص سلامة أساسياً؛ التفاصيل في القسم 2)"
        L.append(line)
    if review["lookahead_violations"]:
        L.append(f"- ⚠️ مخالفات look-ahead: {review['lookahead_violations'][:5]}")
    ci_includes_zero = all(m.get("n", 0) and m["avg_r_ci95"][0] <= 0 <= m["avg_r_ci95"][1]
                           for m in pooled.values() if m.get("n"))
    L += ["", "**القراءة:** " + (
        "كل فواصل الثقة 95% لمتوسط R خارج العيّنة تشمل الصفر — لا أفضلية مثبتة لأي استراتيجية."
        if ci_includes_zero else
        "بعض الاستراتيجيات يستثني فاصل ثقتها الصفر؛ راجع القسم 5 وتحقق من العيّنة قبل أي استنتاج."), ""]

    L += ["## 2. جودة البيانات والتغطية", "",
          "| السهم | الشموع | آخر شمعة | تأخر (يوم) | ثغرات >5 أيام | حجم صفر | حركات >25% | شموع شاذة |",
          "|---|---|---|---|---|---|---|---|"]
    for s, d in review["data"].items():
        L.append(f"| {s} | {d['bars']} | {d['last']} | {d['stale_days']} | {d['gaps_gt5d']} | "
                 f"{d['zero_volume']} | {d['moves_gt_25pct']} | {d.get('outlier_bars', 0)} |")
    flagged = {s: d for s, d in review["data"].items() if d.get("outlier_bars")}
    if flagged:
        L += ["", "- **شموع شاذة مُعلَّمة (لم تُحذف ولم تُعدَّل):** "
              + "؛ ".join(f"{s}: {d['outlier_bars']} ({'، '.join(d.get('outlier_bar_dates', []))})"
                          for s, d in flagged.items())
              + " — ذيل High/Low بعيد عن جسم الشمعة بأكثر من الحد المعتمد؛ راجعها قبل الاعتماد على ATR أو الدعم/المقاومة."]
    L += ["", f"- الأطر المتاحة: {', '.join(cov['timeframes_available'])} (مشتقة: {', '.join(cov['timeframes_derived'])})؛ "
          "داخل اليوم غير متوفر.",
          f"- أسهم US: {', '.join(cov['us_symbols']) or '—'}",
          f"- ADX: {'، '.join(cov['adx_present']) or 'لا بيانات'}"
          + (f" — ناقص: {'، '.join(cov['adx_missing'])}" if cov["adx_missing"] else ""),
          "- الأسعار معدَّلة للتقسيم لا للتوزيعات.", ""]
    external = review.get("external_source_symbols") or []
    if external:
        L += ["- **مصدرها IBKR (تصدير أسبوعي موثّق، لا تُحدَّث من Yahoo):** " + "، ".join(external)
              + " — بيانات متأخرة 15 دقيقة وتاريخها نحو سنة؛ راجع ملف `<الرمز>.provenance.json`.", ""]
    short = review.get("skipped_short_history") or {}
    if short:
        L += [f"- **استُبعدت من القياسات** (تاريخ أقصر من {review.get('min_bars_for_measurements', 300)} شمعة، "
              "وتبقى في جدول الجودة): " + "، ".join(f"{s} ({n} شمعة)" for s, n in short.items()), ""]
    # Owner's note (2026-11-15): known limits of specific data files, so they are read as such and not as new faults.
    notes = {s: t for s, t in (known_limits or {}).items() if s.upper() in {k.upper() for k in review["data"]}}
    if notes:
        L += ["**ملاحظات معروفة على البيانات** (من `config/monitoring.yaml`؛ ليست أعطالاً جديدة):", ""]
        L += [f"- **{s}:** {t}" for s, t in sorted(notes.items())]
        L.append("")

    L += ["## 3. سلامة Monte Carlo", "",
          f"- المسارات عند طلب 100: **{mc['paths_when_100_requested']:,}**؛ مطابقة البذرة: "
          f"{'نعم' if mc['same_seed_identical'] else 'لا'}؛ مجموع الاحتمالات: {mc['prob_sum']}",
          f"- {mc['reference_symbol']}: P(هدف) {_pct(mc['prob_target_reference'])} · "
          f"P(وقف) {_pct(mc['prob_stop_reference'])} · فاصل R (5%–95%): {mc['ci_p5_p95'][0]:+.2f} إلى {mc['ci_p5_p95'][1]:+.2f}",
          f"- فاصل ثقة 95% لـ P(هدف) من أخذ العينات: {_pct(mc['prob_target_reference_ci95_mc'][0])} – "
          f"{_pct(mc['prob_target_reference_ci95_mc'][1])}"
          + (f"؛ ومع إعادة تعيين التاريخ المحدود: {_pct(mc['prob_target_reference_history_p5_p95'][0])} – "
             f"{_pct(mc['prob_target_reference_history_p5_p95'][1])}" if mc.get("prob_target_reference_history_p5_p95") else ""),
          f"- قواعد المحاكاة: نمط {mc['intrabar_mode']} (الوقف أولاً عند لمس الاثنين في شمعة)، تكاليف "
          f"{mc['costs_pct_per_side'][0]:.2%} + انزلاق {mc['costs_pct_per_side'][1]:.2%} لكل جهة، آخر شمعة مستخدمة {mc['data_as_of']}، "
          f"بذور محفوظة: مرجع {mc['seeds']['reference']}، معايرة {mc['seeds']['calibration']}",
          f"- تذبذب P(هدف) بين البذور: {_pct(mc['seed_sd_prob_target'], 2)} "
          f"(الخطأ الثنائي النظري {_pct(mc['binomial_se'], 2)})"]
    if mc["calib_n"]:
        L += [f"- المعايرة ({mc['calib_n']} نقطة تاريخية، نوافذ متداخلة): هدف متوقع {_pct(mc['pred_target'])} "
              f"مقابل فعلي {_pct(mc['real_target'])}؛ وقف متوقع {_pct(mc['pred_stop'])} مقابل فعلي {_pct(mc['real_stop'])}",
              f"- فجوة الهدف: {mc['calib_gap_target'] * 100:+.1f} نقطة، خطأ معياري ≈ {_pct(mc['calib_gap_se'])} "
              + ("(تتجاوز الضوضاء)" if mc["calib_gap_se"] and abs(mc["calib_gap_target"]) > 2 * mc["calib_gap_se"]
                 else "(ضمن الضوضاء)")]
    L.append("")

    ob = smc["order_blocks"]
    L += ["## 4. Order Blocks والسيولة والدعم/المقاومة", "",
          f"العائد بعد الحدث مقابل متوسط السهم نفسه (OB: {smc['ob_horizon_bars']} شموع). "
          "العائد الزائد موقَّع باتجاه الإشارة: موجب = الإشارة عملت كما يُتوقع، سالب = عكس المتوقع.", "",
          "| الاختبار | العدد | العائد الزائد | الخطأ المعياري | نسبة الإيجابي |", "|---|---|---|---|---|"]
    for label, m in (("OB صاعد", ob["bullish"]), ("OB هابط", ob["bearish"]), ("Sweeps", smc["sweeps"])):
        L.append(f"| {label} | {m['n']} | {_pct(m['excess'], 2)} | {_pct(m['se'], 2)} | {_pct(m['hit'])} |")
    L += ["", f"- ثبات الدعم: {_pct(smc['support']['hold'])} (n={smc['support']['n']}) · "
          f"ثبات المقاومة: {_pct(smc['resistance']['hold'])} (n={smc['resistance']['n']}) — "
          "تعريف الثبات صارم ولا يوجد مستوى عشوائي للمقارنة، فهي أرقام وصفية فقط.", ""]

    L += ["## 5. Walk-Forward خارج العيّنة (التكاليف الافتراضية)", "",
          "| الاستراتيجية | الصفقات | Win Rate | Avg R | CI 95% | Profit Factor | Sharpe | Sortino | أسوأ DD |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, m in pooled.items():
        if not m.get("n"):
            L.append(f"| {name} | 0 | — | — | — | — | — | — | — |")
            continue
        L.append(f"| {name} | {m['n']} | {_pct(m['win'])} | {_num(m['avg_r'], 2, True)} | "
                 f"[{m['avg_r_ci95'][0]:+.2f}, {m['avg_r_ci95'][1]:+.2f}] | {_num(m['pf'])} | "
                 f"{_num(m['avg_sharpe'])} | {_num(m['avg_sortino'])} | {_pct(m['worst_dd'])} |")
    L.append("")

    L += ["## 6. أثر العمولات والانزلاق (معاملات ثابتة، كامل الفترة)", "",
          "| الاستراتيجية | بلا تكاليف | افتراضي | الضعف | الصفقات |", "|---|---|---|---|---|"]
    for name, sc in review["cost_sensitivity"].items():
        L.append(f"| {name} | {_num(sc['zero']['avg_r'], 3, True)} | {_num(sc['default']['avg_r'], 3, True)} | "
                 f"{_num(sc['double']['avg_r'], 3, True)} | {sc['default']['n']} |")
    L.append("")

    L += ["## 7. مخاطر التحيّز", "",
          f"- **Look-ahead:** {'لا مخالفات' if not review['lookahead_violations'] else str(len(review['lookahead_violations'])) + ' مخالفة'} "
          "في اختبار الاقتطاع على البيانات الحقيقية.",
          f"- **Survivorship:** الكون {len(review['symbols'])} أسهم مدرجة حالياً اختيرت يدوياً؛ لا يشمل أسهماً أُوقفت أو انهارت "
          "(غير قابل للقياس هنا).",
          "- **عيّنة واحدة:** نتائج فترة واحدة لأسهم الكون الحالي فقط.", ""]

    L += ["## 8. التغيّر عن خط الأساس", ""]
    if comparison is None:
        L.append("لا يوجد تقرير سابق؛ هذا التقرير هو خط الأساس لأسبوع القادم.")
    else:
        L.append(f"الأساس: {comparison['baseline_date']} — قورنت {comparison['compared']} مقاييس، "
                 f"**{comparison['real_changes']}** تغيّر حقيقي (> {thresholds.get('noise_sigma', 2.0)} أخطاء معيارية).")
        if comparison["added_symbols"] or comparison["removed_symbols"]:
            L.append(f"- أسهم مضافة: {', '.join(comparison['added_symbols']) or '—'} · "
                     f"محذوفة: {', '.join(comparison['removed_symbols']) or '—'} (قد تفسّر الفروق)")
        if comparison["integrity_regressions"]:
            L.append("- ❌ تراجع في السلامة: " + "، ".join(
                INTEGRITY_LABELS.get(k, k) for k in comparison["integrity_regressions"]))
        if comparison["integrity_fixed"]:
            L.append("- ✅ أُصلح: " + "، ".join(INTEGRITY_LABELS.get(k, k) for k in comparison["integrity_fixed"]))
        real = [c for c in comparison["changes"] if c["status"] == REAL]
        if real:
            L += ["", "| المقياس | قبل | الآن | الفرق |", "|---|---|---|---|"]
            L += [f"| {c['label']} | {c['old']:+.3f} | {c['new']:+.3f} | {c['delta']:+.3f} |" for c in real]
        unknown = sum(c["status"] == UNKNOWN for c in comparison["changes"])
        L.append(f"\nباقي المقاييس ضمن الضوضاء" + (f" ({unknown} بلا خطأ معياري، لا يمكن الحكم عليها)." if unknown else "."))
    L.append("")

    L += ["## 9. أولويات الأسبوع القادم", ""]
    L += [f"{i}. {p}" for i, p in enumerate(priorities(review, comparison, thresholds), 1)]
    L += ["", "---",
          "**المقاس:** الأقسام 2–7. **التقدير/الافتراض:** تفسير فروق المعايرة، وتقييم تحيّز البقاء، وأي ربط بنظام السوق. "
          "مراجعة بحثية على بيانات تاريخية؛ ليست توصية شراء أو بيع، ولا تنفّذ ولا تقترح أي أمر تداول.", ""]
    return "\n".join(L)


# ── RC5 Section 10: JSON output ───────────────────────────────────────────────

_JSON_TTL = 604_800  # 1 week in seconds
_DISCLAIMER_JSON = (
    "QTM weekly research review — simulation reference only. "
    "Not for trading decisions. IS_PAPER=True READ_ONLY=True."
)


def render_json(
    review: dict,
    comparison: dict | None,
    thresholds: dict,
    today_label: str,
    known_limits: dict | None = None,
) -> dict:
    """
    Return a JSON-serializable QTM result envelope for the weekly review.

    ``is_decision_input`` is always False — this output is a research reference,
    never a decision input for Buy&Sell agents.
    """
    partial = bool(
        review["coverage"].get("adx_missing") or comparison is None
    )
    return {
        "schema_version": "1.0",
        "result_type": "weekly_review",
        "symbol": "*",
        "source": "quant-time-machine",
        "as_of": today_label,
        "ttl_seconds": _JSON_TTL,
        "seed": None,
        "is_decision_input": False,
        "disclaimer": _DISCLAIMER_JSON,
        "result": {
            "date": today_label,
            "partial": partial,
            "integrity": review["integrity"],
            "coverage": {
                k: v for k, v in review["coverage"].items()
            },
            "data_quality": review["data"],
            "monte_carlo_summary": {
                k: review["monte_carlo"].get(k)
                for k in (
                    "paths_when_100_requested",
                    "same_seed_identical",
                    "prob_sum",
                    "reference_symbol",
                    "prob_target_reference",
                    "prob_stop_reference",
                    "calib_n",
                    "calib_gap_target",
                    "calib_gap_se",
                )
            },
            "walk_forward_pooled": review["walk_forward_pooled"],
            "cost_sensitivity": review["cost_sensitivity"],
            "lookahead_violations": review["lookahead_violations"],
            "comparison_summary": (
                {
                    "baseline_date": comparison.get("baseline_date"),
                    "real_changes": comparison.get("real_changes", 0),
                    "integrity_regressions": comparison.get("integrity_regressions", []),
                    "integrity_fixed": comparison.get("integrity_fixed", []),
                }
                if comparison is not None
                else None
            ),
            "priorities": priorities(review, comparison, thresholds),
            "known_limits": known_limits or {},
        },
    }


# ── RC5 Section 10: HTML output ───────────────────────────────────────────────

_HTML_CSS = """
<style>
  :root {
    --bg: #fafafa; --fg: #1a1a1a; --accent: #1565c0;
    --ok: #2e7d32; --fail: #c62828; --warn: #e65100;
    --border: #d0d7de; --row-alt: #f3f6fb;
    --font: 'Segoe UI', Tahoma, Arial, sans-serif;
  }
  body {
    direction: rtl; font-family: var(--font);
    background: var(--bg); color: var(--fg);
    max-width: 1100px; margin: 0 auto; padding: 1.5rem;
    line-height: 1.6; font-size: 15px;
  }
  h1 { color: var(--accent); border-bottom: 2px solid var(--accent);
       padding-bottom: .4rem; font-size: 1.5rem; }
  h2 { color: var(--accent); font-size: 1.1rem; margin-top: 2rem;
       border-right: 4px solid var(--accent); padding-right: .5rem; }
  table { border-collapse: collapse; width: 100%; margin: .75rem 0; font-size: .875rem; }
  th { background: var(--accent); color: #fff; padding: .4rem .6rem; text-align: right; }
  td { padding: .35rem .6rem; border: 1px solid var(--border); }
  tr:nth-child(even) td { background: var(--row-alt); }
  .ok   { color: var(--ok); font-weight: 600; }
  .fail { color: var(--fail); font-weight: 600; }
  .warn { color: var(--warn); font-weight: 600; }
  .badge-ok   { background: var(--ok); }
  .badge-fail { background: var(--fail); }
  .badge-warn { background: var(--warn); }
  .badge { color: #fff; border-radius: 3px; padding: .1rem .4rem;
           font-size: .8rem; font-weight: 600; }
  .priority { background: #fff3e0; border-right: 4px solid var(--warn);
              padding: .5rem .75rem; margin: .4rem 0; border-radius: 3px; }
  .meta { font-size: .8rem; color: #555; margin-bottom: 1rem; }
  .disclaimer { font-size: .78rem; color: #888; border-top: 1px solid var(--border);
                margin-top: 2rem; padding-top: .6rem; }
  ul { padding-right: 1.4rem; }
  li { margin: .2rem 0; }
</style>
"""

_DISCLAIMER_HTML = (
    "مراجعة بحثية على بيانات تاريخية — ليست توصية شراء أو بيع، "
    "ولا تنفّذ ولا تقترح أي أمر تداول. IS_PAPER=True READ_ONLY=True."
)


def _h(text: object) -> str:
    return _html.escape(str(text))


def _badge(ok: bool) -> str:
    cls = "ok" if ok else "fail"
    lbl = "✅ نجح" if ok else "❌ فشل"
    return f'<span class="badge badge-{cls}">{lbl}</span>'


def render_html(
    review: dict,
    comparison: dict | None,
    thresholds: dict,
    today_label: str,
    known_limits: dict | None = None,
) -> str:
    """
    Return a self-contained HTML research report (RTL Arabic).
    IS_PAPER=True  READ_ONLY=True — no orders, no signals.
    """
    cov = review["coverage"]
    mc = review["monte_carlo"]
    smc = review["smc"]
    pooled = review["walk_forward_pooled"]
    integ = review["integrity"]

    partial_items: list[str] = []
    if cov.get("adx_missing"):
        partial_items.append("بيانات ADX غير متوفرة")
    if comparison is None:
        partial_items.append("لا خط أساس سابق للمقارنة")
    partial_items.append("إطار يومي فقط")
    status_badge = (
        '<span class="badge badge-warn">جزئية</span>' if partial_items
        else '<span class="badge badge-ok">كاملة</span>'
    )
    partial_note = "؛ ".join(partial_items)

    B: list[str] = [
        "<!doctype html><html lang='ar' dir='rtl'><head>",
        "<meta charset='utf-8'>",
        f"<title>مراجعة QTM الأسبوعية — {_h(today_label)}</title>",
        _HTML_CSS,
        "</head><body>",
        f"<h1>مراجعة QTM الأسبوعية — {_h(today_label)}</h1>",
        f"<p class='meta'>الحالة: {status_badge} — {_h(partial_note)}</p>",

        # §1 Integrity
        "<h2>١. ملخص السلامة</h2>",
        "<table><tr><th>الفحص</th><th>النتيجة</th></tr>",
    ]
    for key, ok in integ.items():
        label = _h(INTEGRITY_LABELS.get(key, key))
        B.append(f"<tr><td>{label}</td><td>{_badge(ok)}</td></tr>")
    B.append("</table>")
    if review.get("lookahead_violations"):
        B.append(f"<p class='warn'>⚠️ مخالفات look-ahead: {_h(review['lookahead_violations'][:5])}</p>")

    # §2 Data quality
    B += [
        "<h2>٢. جودة البيانات والتغطية</h2>",
        "<table><tr>"
        "<th>السهم</th><th>الشموع</th><th>آخر شمعة</th>"
        "<th>تأخر (يوم)</th><th>ثغرات >5 أيام</th>"
        "<th>حجم صفر</th><th>حركات >25%</th></tr>",
    ]
    for s, d in review["data"].items():
        stale_cls = "fail" if d["stale_days"] > thresholds.get("max_stale_days", 4) else ""
        B.append(
            f"<tr><td>{_h(s)}</td><td>{_h(d['bars'])}</td><td>{_h(d['last'])}</td>"
            f"<td class='{stale_cls}'>{_h(d['stale_days'])}</td>"
            f"<td>{_h(d['gaps_gt5d'])}</td><td>{_h(d['zero_volume'])}</td>"
            f"<td>{_h(d['moves_gt_25pct'])}</td></tr>"
        )
    B.append("</table>")
    B.append(
        f"<ul><li>أسهم US: {_h(', '.join(cov.get('us_symbols', [])) or '—')}</li>"
        f"<li>ADX: {_h(', '.join(cov.get('adx_present', [])) or 'لا بيانات')}"
        + (f" — ناقص: {_h(', '.join(cov.get('adx_missing', [])))}" if cov.get("adx_missing") else "")
        + "</li></ul>"
    )
    if review.get("skipped_short_history"):
        min_bars = review.get("min_bars_for_measurements", 300)
        skipped_str = "، ".join(
            f"{_h(s)} ({_h(n)} شمعة)"
            for s, n in review["skipped_short_history"].items()
        )
        B.append(
            f"<p><strong>استُبعدت من القياسات</strong> (تاريخ أقصر من {_h(min_bars)} شمعة): "
            f"{skipped_str}</p>"
        )

    # §3 Monte Carlo
    B += [
        "<h2>٣. سلامة Monte Carlo</h2>",
        "<table><tr><th>المقياس</th><th>القيمة</th></tr>",
        f"<tr><td>المسارات (طلب 100)</td><td>{_h(mc.get('paths_when_100_requested', '—'))}</td></tr>",
        f"<tr><td>البذرة قابلة للتكرار</td><td>{_badge(mc.get('same_seed_identical', False))}</td></tr>",
        f"<tr><td>مجموع الاحتمالات</td><td>{_h(mc.get('prob_sum', '—'))}</td></tr>",
        f"<tr><td>P(هدف) المرجع</td><td>{_pct(mc.get('prob_target_reference'))}</td></tr>",
        f"<tr><td>P(وقف) المرجع</td><td>{_pct(mc.get('prob_stop_reference'))}</td></tr>",
        "</table>",
    ]
    if mc.get("calib_n"):
        gap = mc.get("calib_gap_target", 0) or 0
        gap_se = mc.get("calib_gap_se") or 0
        beyond = gap_se and abs(gap) > 2 * gap_se
        gap_cls = "fail" if beyond else "ok"
        B.append(
            f"<p>المعايرة ({_h(mc['calib_n'])} نقطة): "
            f"فجوة الهدف <span class='{gap_cls}'>{gap * 100:+.1f} نقطة</span> "
            f"({'تتجاوز الضوضاء' if beyond else 'ضمن الضوضاء'})</p>"
        )

    # §4 Order blocks & SMC
    ob = smc["order_blocks"]
    B += [
        "<h2>٤. Order Blocks والسيولة</h2>",
        "<table><tr><th>الاختبار</th><th>العدد</th><th>العائد الزائد</th>"
        "<th>الخطأ المعياري</th><th>نسبة الإيجابي</th></tr>",
    ]
    for label, m in (("OB صاعد", ob["bullish"]), ("OB هابط", ob["bearish"]), ("Sweeps", smc["sweeps"])):
        B.append(
            f"<tr><td>{_h(label)}</td><td>{_h(m.get('n', '—'))}</td>"
            f"<td>{_pct(m.get('excess'))}</td><td>{_pct(m.get('se'))}</td>"
            f"<td>{_pct(m.get('hit'))}</td></tr>"
        )
    B.append("</table>")

    # §5 Walk-forward
    B += [
        "<h2>٥. Walk-Forward خارج العيّنة</h2>",
        "<table><tr><th>الاستراتيجية</th><th>الصفقات</th><th>Win Rate</th>"
        "<th>Avg R</th><th>CI 95%</th><th>Profit Factor</th>"
        "<th>Sharpe</th><th>أسوأ DD</th></tr>",
    ]
    for name, m in pooled.items():
        if not m.get("n"):
            B.append(f"<tr><td>{_h(name)}</td><td>0</td><td colspan='6'>—</td></tr>")
            continue
        ci = m.get("avg_r_ci95", [None, None])
        ci_str = f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci[0] is not None else "—"
        B.append(
            f"<tr><td>{_h(name)}</td><td>{_h(m['n'])}</td>"
            f"<td>{_pct(m.get('win'))}</td><td>{_num(m.get('avg_r'), 2, True)}</td>"
            f"<td>{_h(ci_str)}</td><td>{_num(m.get('pf'))}</td>"
            f"<td>{_num(m.get('avg_sharpe'))}</td><td>{_pct(m.get('worst_dd'))}</td></tr>"
        )
    B.append("</table>")

    # §6 Cost sensitivity
    B += [
        "<h2>٦. أثر العمولات والانزلاق</h2>",
        "<table><tr><th>الاستراتيجية</th><th>بلا تكاليف</th>"
        "<th>افتراضي</th><th>الضعف</th><th>الصفقات</th></tr>",
    ]
    for name, sc in review["cost_sensitivity"].items():
        B.append(
            f"<tr><td>{_h(name)}</td>"
            f"<td>{_num(sc['zero']['avg_r'], 3, True)}</td>"
            f"<td>{_num(sc['default']['avg_r'], 3, True)}</td>"
            f"<td>{_num(sc['double']['avg_r'], 3, True)}</td>"
            f"<td>{_h(sc['default']['n'])}</td></tr>"
        )
    B.append("</table>")

    # §7 Bias
    B += [
        "<h2>٧. مخاطر التحيّز</h2>",
        f"<ul><li><strong>Look-ahead:</strong> "
        f"{'لا مخالفات' if not review['lookahead_violations'] else str(len(review['lookahead_violations'])) + ' مخالفة'}</li>"
        f"<li><strong>Survivorship:</strong> {_h(len(review.get('symbols', [])))} سهماً مدرجاً حالياً.</li>"
        f"<li><strong>عيّنة واحدة:</strong> نتائج فترة واحدة فقط.</li></ul>",
    ]

    # §8 Comparison
    B.append("<h2>٨. التغيّر عن خط الأساس</h2>")
    if comparison is None:
        B.append("<p>لا يوجد تقرير سابق؛ هذا التقرير هو خط الأساس للأسبوع القادم.</p>")
    else:
        B.append(
            f"<p>الأساس: {_h(comparison['baseline_date'])} — "
            f"<strong>{_h(comparison['real_changes'])}</strong> تغيّر حقيقي.</p>"
        )
        real = [c for c in comparison.get("changes", []) if c["status"] == REAL]
        if real:
            B += [
                "<table><tr><th>المقياس</th><th>قبل</th><th>الآن</th><th>الفرق</th></tr>",
            ]
            for c in real:
                B.append(
                    f"<tr><td>{_h(c['label'])}</td>"
                    f"<td>{c['old']:+.3f}</td><td>{c['new']:+.3f}</td>"
                    f"<td>{c['delta']:+.3f}</td></tr>"
                )
            B.append("</table>")

    # §9 Priorities
    B.append("<h2>٩. أولويات الأسبوع القادم</h2>")
    for p in priorities(review, comparison, thresholds):
        B.append(f"<div class='priority'>{_h(p)}</div>")

    B += [
        f"<p class='disclaimer'>{_h(_DISCLAIMER_HTML)}</p>",
        "</body></html>",
    ]
    return "\n".join(B)
