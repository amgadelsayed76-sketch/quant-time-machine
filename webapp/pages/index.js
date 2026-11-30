import { useState, useEffect, useCallback } from 'react';
import Head from 'next/head';
import Link from 'next/link';

const PORTFOLIO = ['NVDA', 'INTC', 'MRVL', 'QBTS', 'SPCX', 'USAR', 'SMCI', 'CBRS'];
const WATCHLIST = ['NVDA', 'INTC', 'MRVL', 'QBTS', 'AMD', 'AAPL', 'MSFT', 'META', 'GOOGL', 'TSLA'];

function Badge({ signals }) {
  if (!signals || signals.length === 0) return <span style={{ color: 'var(--fg2)' }}>—</span>;
  const colors = {
    trend_pullback: '#6366f1',
    support_bounce: '#22c55e',
    oversold: '#f59e0b',
    overbought: '#ef4444',
  };
  return (
    <span style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
      {signals.map(s => (
        <span key={s} style={{
          background: colors[s] || '#475569',
          color: '#fff',
          borderRadius: 4,
          padding: '1px 6px',
          fontSize: 11,
          fontWeight: 600,
          whiteSpace: 'nowrap',
        }}>{s.replace('_', ' ')}</span>
      ))}
    </span>
  );
}

function Pct({ v }) {
  if (v === null || v === undefined) return <span style={{ color: 'var(--fg2)' }}>—</span>;
  const color = v > 0 ? 'var(--green)' : v < 0 ? 'var(--red)' : 'var(--fg2)';
  return <span style={{ color, fontWeight: 600 }}>{v > 0 ? '+' : ''}{v.toFixed(2)}%</span>;
}

function RSICell({ v }) {
  if (v === null || v === undefined) return <span style={{ color: 'var(--fg2)' }}>—</span>;
  let color = 'var(--fg)';
  if (v < 30) color = 'var(--green)';
  else if (v > 70) color = 'var(--red)';
  else if (v < 40) color = '#86efac';
  return <span style={{ color, fontWeight: 600 }}>{v.toFixed(0)}</span>;
}

export default function Scanner() {
  const [rows, setRows] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [input, setInput] = useState(WATCHLIST.join(', '));
  const [lastFetch, setLastFetch] = useState('');

  const fetchScan = useCallback(async (symbolStr) => {
    setLoading(true);
    setError('');
    try {
      const syms = symbolStr.split(/[,\s]+/).map(s => s.trim().toUpperCase()).filter(Boolean).join(',');
      const res = await fetch(`/api/scan?symbols=${syms}`);
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setRows(data);
      setLastFetch(new Date().toLocaleTimeString());
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { fetchScan(input); }, []);

  const handleSubmit = (e) => {
    e.preventDefault();
    fetchScan(input);
  };

  return (
    <>
      <Head>
        <title>QTM Scanner</title>
        <meta name="viewport" content="width=device-width,initial-scale=1" />
      </Head>

      <div style={{ maxWidth: 1200, margin: '0 auto', padding: '20px 16px' }}>
        {/* Header */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 24 }}>
          <div>
            <h1 style={{ margin: 0, fontSize: 22, fontWeight: 700, color: 'var(--accent2)' }}>
              ⚡ QTM Scanner
            </h1>
            <p style={{ margin: '4px 0 0', color: 'var(--fg2)', fontSize: 12 }}>
              Yahoo Finance · READ ONLY · Paper mode
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button onClick={() => { setInput(PORTFOLIO.join(', ')); fetchScan(PORTFOLIO.join(',')); }}
              style={{ background: 'var(--bg3)', color: 'var(--fg)', border: '1px solid var(--border)' }}>
              Portfolio
            </button>
            <button onClick={() => { setInput(WATCHLIST.join(', ')); fetchScan(WATCHLIST.join(',')); }}
              style={{ background: 'var(--bg3)', color: 'var(--fg)', border: '1px solid var(--border)' }}>
              Watchlist
            </button>
          </div>
        </div>

        {/* Search bar */}
        <form onSubmit={handleSubmit} style={{ display: 'flex', gap: 8, marginBottom: 20 }}>
          <input
            value={input}
            onChange={e => setInput(e.target.value)}
            placeholder="NVDA, INTC, MRVL ..."
            style={{ flex: 1 }}
          />
          <button type="submit" disabled={loading}>
            {loading ? 'Loading...' : 'Scan'}
          </button>
        </form>

        {error && (
          <div style={{ background: '#7f1d1d', border: '1px solid #ef4444', borderRadius: 8, padding: '10px 14px', marginBottom: 16, color: '#fca5a5' }}>
            {error}
          </div>
        )}

        {lastFetch && (
          <p style={{ color: 'var(--fg2)', fontSize: 12, marginBottom: 12 }}>
            Last update: {lastFetch} · {rows.length} symbols
          </p>
        )}

        {/* Table */}
        {rows.length > 0 && (
          <div style={{ overflowX: 'auto', borderRadius: 10, border: '1px solid var(--border)' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
              <thead>
                <tr style={{ background: 'var(--bg2)', color: 'var(--fg2)', fontSize: 11, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  {['Symbol', 'Price', 'Change', 'RSI 14', 'ATR %', 'EMA 20', 'EMA 200', '> EMA 200', 'Signals', 'Chart'].map(h => (
                    <th key={h} style={{ padding: '10px 12px', textAlign: 'left', fontWeight: 600, whiteSpace: 'nowrap' }}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row, i) => (
                  <tr key={row.symbol} style={{
                    background: i % 2 === 0 ? 'var(--bg)' : 'var(--bg2)',
                    borderTop: '1px solid var(--border)',
                    transition: 'background 0.1s',
                  }}
                    onMouseEnter={e => e.currentTarget.style.background = 'var(--bg3)'}
                    onMouseLeave={e => e.currentTarget.style.background = i % 2 === 0 ? 'var(--bg)' : 'var(--bg2)'}
                  >
                    <td style={{ padding: '10px 12px', fontWeight: 700, color: 'var(--accent2)' }}>{row.symbol}</td>
                    <td style={{ padding: '10px 12px', fontWeight: 600 }}>${row.price?.toLocaleString('en-US', { minimumFractionDigits: 2 })}</td>
                    <td style={{ padding: '10px 12px' }}><Pct v={row.change_pct} /></td>
                    <td style={{ padding: '10px 12px' }}><RSICell v={row.rsi14} /></td>
                    <td style={{ padding: '10px 12px', color: 'var(--fg2)' }}>{row.atr_pct != null ? row.atr_pct.toFixed(2) + '%' : '—'}</td>
                    <td style={{ padding: '10px 12px', color: 'var(--fg2)' }}>${row.ema20?.toFixed(2) ?? '—'}</td>
                    <td style={{ padding: '10px 12px', color: 'var(--fg2)' }}>${row.ema200?.toFixed(2) ?? '—'}</td>
                    <td style={{ padding: '10px 12px' }}>
                      {row.above_ema200 === null ? '—' : row.above_ema200
                        ? <span style={{ color: 'var(--green)' }}>✓</span>
                        : <span style={{ color: 'var(--red)' }}>✗</span>}
                    </td>
                    <td style={{ padding: '10px 12px' }}><Badge signals={row.signals} /></td>
                    <td style={{ padding: '10px 12px' }}>
                      <Link href={`/chart/${row.symbol}`}
                        style={{ color: 'var(--accent2)', fontSize: 12, fontWeight: 600 }}>
                        Chart →
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {!loading && rows.length === 0 && !error && (
          <div style={{ textAlign: 'center', color: 'var(--fg2)', padding: 60 }}>
            Enter symbols and click Scan
          </div>
        )}

        <p style={{ color: 'var(--fg2)', fontSize: 11, marginTop: 24, textAlign: 'center' }}>
          Data from Yahoo Finance · For research only · No live trading
        </p>
      </div>
    </>
  );
}
