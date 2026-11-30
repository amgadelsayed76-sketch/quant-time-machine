import { fetchChart } from '../../lib/yahoo';
import { computeEMA } from '../../lib/indicators';

export default async function handler(req, res) {
  const symbol = (req.query.symbol || '').trim().toUpperCase();
  if (!symbol) return res.status(400).json({ error: 'symbol required' });

  const days = parseInt(req.query.days || '180', 10);
  const range = days <= 30 ? '1mo' : days <= 90 ? '3mo' : days <= 180 ? '6mo' : '1y';

  try {
    const bars = await fetchChart(symbol, range, '1d');
    if (!bars || bars.length < 5) return res.status(404).json({ error: 'no data' });

    const closes = bars.map(b => b.close);
    const ema20series = closes.map((_, i) => {
      const slice = closes.slice(0, i + 1);
      return slice.length >= 2 ? computeEMA(slice, 20) : null;
    });
    const ema50series = closes.map((_, i) => {
      const slice = closes.slice(0, i + 1);
      return slice.length >= 2 ? computeEMA(slice, 50) : null;
    });
    const ema200series = closes.map((_, i) => {
      const slice = closes.slice(0, i + 1);
      return slice.length >= 2 ? computeEMA(slice, 200) : null;
    });

    const enriched = bars.map((b, i) => ({
      ...b,
      open: b.open != null ? +b.open.toFixed(2) : null,
      high: b.high != null ? +b.high.toFixed(2) : null,
      low: b.low != null ? +b.low.toFixed(2) : null,
      close: +b.close.toFixed(2),
      ema20: ema20series[i] ? +ema20series[i].toFixed(2) : null,
      ema50: ema50series[i] ? +ema50series[i].toFixed(2) : null,
      ema200: ema200series[i] ? +ema200series[i].toFixed(2) : null,
    }));

    res.setHeader('Cache-Control', 's-maxage=120, stale-while-revalidate=300');
    res.json({ symbol, bars: enriched });
  } catch (e) {
    res.status(500).json({ error: String(e.message || e) });
  }
}
