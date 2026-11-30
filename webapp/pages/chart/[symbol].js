import { useState, useEffect } from 'react';
import { useRouter } from 'next/router';
import Head from 'next/head';
import Link from 'next/link';
import {
  ResponsiveContainer, ComposedChart, Line, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ReferenceLine,
} from 'recharts';

const PERIODS = [
  { label: '1M', days: 30 },
  { label: '3M', days: 90 },
  { label: '6M', days: 180 },
  { label: '1Y', days: 365 },
];

function CustomTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  const d = payload[0]?.payload;
  if (!d) return null;
  return (
    <div style={{
      background: 'var(--bg2)', border: '1px solid var(--border)',
      borderRadius: 8, padding: '10px 14px', fontSize: 12
    }}>
      <p style={{ margin: '0 0 6px', fontWeight: 700, color: 'var(--fg2)' }}>{d.date}</p>
      <p style={{ margin: '2px 0', color: 'var(--fg)' }}>O: ${d.open} H: ${d.high} L: ${d.low} C: <strong>{d.close}</strong></p>
      {d.ema20 && <p style={{ margin: '2px 0', color: '#f59e0b' }}>EMA 20: ${d.ema20}</p>}
      {d.ema50 && <p style={{ margin: '2px 0', color: '#06b6d4' }}>EMA 50: ${d.ema50}</p>}
      {d.ema200 && <p style={{ margin: '2px 0', color: '#a78bfa' }}>EMA 200: ${d.ema200}</p>}
    </div>
  );
}

export default function ChartPage() {
  const router = useRouter();
  const { symbol } = router.query;
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [period, setPeriod] = useState(180);

  useEffect(() => {
    if (!symbol) return;
    setLoading(true);
    setError('');
    fetch(`/api/chart?symbol=${symbol}&days=${period}`)
      .then(r => r.json())
      .then(d => {
        if (d.error) throw new Error(d.error);
        setData(d);
      })
      .catch(e => setError(e.message))
      .finally(() => setLoading(false));
  }, [symbol, period]);

  const bars = data?.bars || [];
  const latest = bars[bars.length - 1];
  const prev = bars[bars.length - 2];
  const change = latest && prev ? ((latest.close - prev.close) / prev.close * 100) : null;

  // Thin bars for the chart (every 2nd label on X axis)
  const tickInterval = Math.max(1, Math.floor(bars.length / 8));

  return (
    <>
      <Head>
        <title>{symbol ? `${symbol} Chart` : 'Chart'} · QTM</title>
        <meta name="viewport" content="width=device-width,initial-scale=1" />
      </Head>

      <div style={{ maxWidth: 1100, margin: '0 auto', padding: '20px 16px' }}>
        {/* Nav */}
        <div style={{ marginBottom: 20 }}>
          <Link href="/" style={{ color: 'var(--fg2)', fontSize: 13 }}>← Back to Scanner</Link>
        </div>

        {/* Header */}
        <div style={{ display: 'flex', alignItems: 'flex-start', gap: 20, marginBottom: 20, flexWrap: 'wrap' }}>
          <div>
            <h1 style={{ margin: 0, fontSize: 28, fontWeight: 800, color: 'var(--accent2)' }}>{symbol}</h1>
            {latest && (
              <div style={{ display: 'flex', gap: 12, alignItems: 'baseline', marginTop: 4 }}>
                <span style={{ fontSize: 24, fontWeight: 700 }}>${latest.close.toFixed(2)}</span>
                {change !== null && (
                  <span style={{ fontSize: 16, fontWeight: 600, color: change >= 0 ? 'var(--green)' : 'var(--red)' }}>
                    {change >= 0 ? '+' : ''}{change.toFixed(2)}%
                  </span>
                )}
              </div>
            )}
          </div>

          {/* Period selector */}
          <div style={{ display: 'flex', gap: 6, marginLeft: 'auto' }}>
            {PERIODS.map(p => (
              <button key={p.days} onClick={() => setPeriod(p.days)}
                style={{
                  background: period === p.days ? 'var(--accent)' : 'var(--bg3)',
                  color: period === p.days ? '#fff' : 'var(--fg2)',
                  border: `1px solid ${period === p.days ? 'var(--accent)' : 'var(--border)'}`,
                  padding: '5px 12px', fontSize: 12,
                }}>
                {p.label}
              </button>
            ))}
          </div>
        </div>

        {error && (
          <div style={{ background: '#7f1d1d', border: '1px solid #ef4444', borderRadius: 8, padding: '10px 14px', marginBottom: 16, color: '#fca5a5' }}>
            {error}
          </div>
        )}

        {loading && (
          <div style={{ textAlign: 'center', color: 'var(--fg2)', padding: 80 }}>Loading chart data...</div>
        )}

        {!loading && bars.length > 0 && (
          <>
            {/* Price chart */}
            <div style={{ background: 'var(--bg2)', borderRadius: 10, border: '1px solid var(--border)', padding: '16px 8px 8px', marginBottom: 16 }}>
              <ResponsiveContainer width="100%" height={340}>
                <ComposedChart data={bars} margin={{ top: 5, right: 20, left: 10, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                  <XAxis dataKey="date" tick={{ fill: 'var(--fg2)', fontSize: 10 }} interval={tickInterval} tickLine={false} />
                  <YAxis domain={['auto', 'auto']} tick={{ fill: 'var(--fg2)', fontSize: 10 }} tickLine={false} axisLine={false}
                    tickFormatter={v => `$${v}`} width={60} />
                  <Tooltip content={<CustomTooltip />} />
                  <Legend wrapperStyle={{ fontSize: 12, color: 'var(--fg2)' }} />
                  <Line type="monotone" dataKey="close" stroke="#6366f1" dot={false} strokeWidth={2} name="Close" />
                  <Line type="monotone" dataKey="ema20" stroke="#f59e0b" dot={false} strokeWidth={1.5} name="EMA 20" strokeDasharray="4 2" />
                  <Line type="monotone" dataKey="ema50" stroke="#06b6d4" dot={false} strokeWidth={1.5} name="EMA 50" strokeDasharray="4 2" />
                  <Line type="monotone" dataKey="ema200" stroke="#a78bfa" dot={false} strokeWidth={2} name="EMA 200" />
                </ComposedChart>
              </ResponsiveContainer>
            </div>

            {/* Volume chart */}
            <div style={{ background: 'var(--bg2)', borderRadius: 10, border: '1px solid var(--border)', padding: '12px 8px 8px' }}>
              <p style={{ margin: '0 0 8px 10px', color: 'var(--fg2)', fontSize: 11, textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: 600 }}>Volume</p>
              <ResponsiveContainer width="100%" height={100}>
                <ComposedChart data={bars} margin={{ top: 0, right: 20, left: 10, bottom: 0 }}>
                  <XAxis dataKey="date" hide />
                  <YAxis tickFormatter={v => v >= 1e6 ? `${(v / 1e6).toFixed(0)}M` : v >= 1e3 ? `${(v / 1e3).toFixed(0)}K` : v}
                    tick={{ fill: 'var(--fg2)', fontSize: 9 }} width={40} axisLine={false} tickLine={false} />
                  <Bar dataKey="volume" fill="#334155" name="Volume" />
                </ComposedChart>
              </ResponsiveContainer>
            </div>

            {/* Stats row */}
            {latest && (
              <div style={{ display: 'flex', gap: 12, marginTop: 16, flexWrap: 'wrap' }}>
                {[
                  { label: 'Open', value: `$${latest.open}` },
                  { label: 'High', value: `$${latest.high}` },
                  { label: 'Low', value: `$${latest.low}` },
                  { label: 'Close', value: `$${latest.close}` },
                  { label: 'EMA 20', value: latest.ema20 ? `$${latest.ema20}` : '—' },
                  { label: 'EMA 200', value: latest.ema200 ? `$${latest.ema200}` : '—' },
                  { label: 'Volume', value: latest.volume ? (latest.volume / 1e6).toFixed(2) + 'M' : '—' },
                ].map(stat => (
                  <div key={stat.label} style={{ background: 'var(--bg2)', borderRadius: 8, border: '1px solid var(--border)', padding: '10px 16px', minWidth: 90 }}>
                    <p style={{ margin: 0, color: 'var(--fg2)', fontSize: 10, textTransform: 'uppercase', letterSpacing: '0.05em' }}>{stat.label}</p>
                    <p style={{ margin: '4px 0 0', fontWeight: 700, fontSize: 15 }}>{stat.value}</p>
                  </div>
                ))}
              </div>
            )}
          </>
        )}

        <p style={{ color: 'var(--fg2)', fontSize: 11, marginTop: 24, textAlign: 'center' }}>
          Data from Yahoo Finance · READ ONLY · No live trading
        </p>
      </div>
    </>
  );
}
