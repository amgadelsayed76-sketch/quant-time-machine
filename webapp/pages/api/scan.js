import yahooFinance from 'yahoo-finance2';
import { computeRSI, computeEMA, computeATR, detectSignals } from '../../lib/indicators';

const DEFAULT_SYMBOLS = ['NVDA', 'INTC', 'MRVL', 'QBTS', 'AMD', 'AAPL', 'MSFT', 'META', 'GOOGL', 'TSLA'];

export default async function handler(req, res) {
  const raw = req.query.symbols || DEFAULT_SYMBOLS.join(',');
  const symbols = raw.split(',').map(s => s.trim().toUpperCase()).filter(Boolean).slice(0, 20);

  const results = await Promise.all(symbols.map(async (symbol) => {
    try {
      const quotes = await yahooFinance.historical(symbol, {
        period1: new Date(Date.now() - 400 * 24 * 60 * 60 * 1000),
        interval: '1d',
      });
      if (!quotes || quotes.length < 30) return { symbol, error: 'not enough data' };

      const closes = quotes.map(q => q.close).filter(Boolean);
      const latest = quotes[quotes.length - 1];
      const prev = quotes[quotes.length - 2];

      const rsi = computeRSI(closes);
      const ema200 = computeEMA(closes, 200);
      const ema20 = computeEMA(closes, 20);
      const ema50 = computeEMA(closes, 50);
      const atr = computeATR(quotes);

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
        bars: quotes.length,
      };
    } catch (e) {
      return { symbol, error: String(e.message || e) };
    }
  }));

  res.setHeader('Cache-Control', 's-maxage=120, stale-while-revalidate=300');
  res.json(results.filter(r => !r.error));
}
