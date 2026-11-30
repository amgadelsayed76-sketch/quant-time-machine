import yahooFinance from 'yahoo-finance2';
import { computeEMA } from '../../lib/indicators';

export default async function handler(req, res) {
  const { symbol, days = '180' } = req.query;
  if (!symbol) return res.status(400).json({ error: 'symbol required' });

  try {
    const quotes = await yahooFinance.historical(symbol.toUpperCase(), {
      period1: new Date(Date.now() - parseInt(days) * 24 * 60 * 60 * 1000),
      interval: '1d',
    });

    if (!quotes || quotes.length === 0) {
      return res.status(404).json({ error: 'no data' });
    }

    const closes = quotes.map(q => q.close);

    // Compute EMA series for each bar
    const ema20Series = [], ema50Series = [], ema200Series = [];
    for (let i = 0; i < closes.length; i++) {
      const slice = closes.slice(0, i + 1);
      ema20Series.push(slice.length >= 20 ? computeEMA(slice, 20) : null);
      ema50Series.push(slice.length >= 50 ? computeEMA(slice, 50) : null);
      ema200Series.push(slice.length >= 200 ? computeEMA(slice, 200) : null);
    }

    const bars = quotes.map((q, i) => ({
      date: q.date.toISOString().slice(0, 10),
      open: +q.open.toFixed(2),
      high: +q.high.toFixed(2),
      low: +q.low.toFixed(2),
      close: +q.close.toFixed(2),
      volume: q.volume,
      ema20: ema20Series[i] ? +ema20Series[i].toFixed(2) : null,
      ema50: ema50Series[i] ? +ema50Series[i].toFixed(2) : null,
      ema200: ema200Series[i] ? +ema200Series[i].toFixed(2) : null,
    }));

    res.setHeader('Cache-Control', 's-maxage=300, stale-while-revalidate=600');
    res.json({ symbol: symbol.toUpperCase(), bars });
  } catch (e) {
    res.status(500).json({ error: String(e.message || e) });
  }
}
