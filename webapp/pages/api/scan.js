import { fetchChart } from '../../lib/yahoo';
import { computeRSI, computeEMA, computeATR, detectSignals } from '../../lib/indicators';

const DEFAULT_SYMBOLS = ['NVDA', 'INTC', 'MRVL', 'QBTS', 'AMD', 'AAPL', 'MSFT', 'META', 'GOOGL', 'TSLA'];

async function scanSymbol(symbol) {
  const bars = await fetchChart(symbol, '1y', '1d');
  if (!bars || bars.length < 30) return { symbol, error: 'not enough data' };

  const closes = bars.map(b => b.close);
  const latest = bars[bars.length - 1];
  const prev = bars[bars.length - 2];

  const rsi = computeRSI(closes);
  const ema200 = computeEMA(closes, 200);
  const ema20 = computeEMA(closes, 20);
  const ema50 = computeEMA(closes, 50);
  const atr = computeATR(bars);

  const price = latest.close;
  const changePct = prev ? ((price - prev.close) / prev.close) * 100 : 0;
  const atrPct = atr ? (atr / price) * 100 : null;
  const aboveEma200 = ema200 ? price > ema200 : null;
  const signals = detectSignals(closes, ema20, ema200, rsi);

  return {
    symbol,
    price: +price.toFixed(2),
    change_pct: +changePct.toFixed(2),
    rsi14: rsi ? +rsi.toFixed(1) : null,
    atr_pct: atrPct ? +atrPct.toFixed(2) : null,
    ema20: ema20 ? +ema20.toFixed(2) : null,
    ema50: ema50 ? +ema50.toFixed(2) : null,
    ema200: ema200 ? +ema200.toFixed(2) : null,
    above_ema200: aboveEma200,
    signals,
    volume: latest.volume,
    bars: bars.length,
  };
}

export default async function handler(req, res) {
  const raw = req.query.symbols || DEFAULT_SYMBOLS.join(',');
  const symbols = raw.split(',').map(s => s.trim().toUpperCase()).filter(Boolean).slice(0, 20);

  const results = [];
  for (const symbol of symbols) {
    try {
      const r = await scanSymbol(symbol);
      results.push(r);
    } catch (e) {
      results.push({ symbol, error: String(e.message || e) });
    }
    // small delay between requests to avoid rate limiting
    await new Promise(r => setTimeout(r, 300));
  }

  const good = results.filter(r => !r.error);
  res.setHeader('Cache-Control', 's-maxage=120, stale-while-revalidate=300');
  res.json(good.length > 0 ? good : results);
}
