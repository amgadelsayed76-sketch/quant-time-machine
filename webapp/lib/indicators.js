export function computeRSI(closes, period = 14) {
  if (closes.length < period + 1) return null;
  let gains = 0, losses = 0;
  for (let i = closes.length - period; i < closes.length; i++) {
    const change = closes[i] - closes[i - 1];
    if (change > 0) gains += change;
    else losses -= change;
  }
  const avgGain = gains / period;
  const avgLoss = losses / period;
  if (avgLoss === 0) return 100;
  const rs = avgGain / avgLoss;
  return 100 - 100 / (1 + rs);
}

export function computeEMA(closes, period) {
  if (closes.length < period) return null;
  const k = 2 / (period + 1);
  let ema = closes.slice(0, period).reduce((a, b) => a + b, 0) / period;
  for (let i = period; i < closes.length; i++) {
    ema = closes[i] * k + ema * (1 - k);
  }
  return ema;
}

export function computeATR(quotes, period = 14) {
  if (quotes.length < period + 1) return null;
  const trs = [];
  for (let i = 1; i < quotes.length; i++) {
    const h = quotes[i].high, l = quotes[i].low, pc = quotes[i - 1].close;
    trs.push(Math.max(h - l, Math.abs(h - pc), Math.abs(l - pc)));
  }
  return trs.slice(-period).reduce((a, b) => a + b, 0) / period;
}

export function detectSignals(closes, ema20, ema200, rsi) {
  const price = closes[closes.length - 1];
  const signals = [];
  if (rsi !== null && rsi < 40 && price > ema200) signals.push('trend_pullback');
  if (ema20 !== null && price < ema20 * 1.02 && price > ema20 * 0.98 && price > ema200) {
    signals.push('support_bounce');
  }
  if (rsi !== null && rsi < 30) signals.push('oversold');
  if (rsi !== null && rsi > 70) signals.push('overbought');
  return signals;
}
