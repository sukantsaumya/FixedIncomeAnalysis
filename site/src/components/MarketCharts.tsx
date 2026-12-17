import { useState } from 'react';
import Chart, { type Series } from './Chart';
import type { CurvePoint, Point } from '../lib/data';

const DAY = 86_400_000;
const t = (iso: string) => Date.parse(`${iso.slice(0, 10)}T00:00:00Z`);
const monthYear = new Intl.DateTimeFormat('en-IN', { month: 'short', year: 'numeric', timeZone: 'UTC' });
const fullDate = new Intl.DateTimeFormat('en-IN', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
const yearOnly = (x: number) => String(new Date(x).getUTCFullYear());
const inr = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 0 });

const tenorLabel = (y: number) => (y < 0.75 ? `${Math.round(y * 12)}m` : `${Math.round(y)}y`);

/* ------------------------------------------------------------------ yield curve */

export function CurveChart({ points, fit }: { points: CurvePoint[]; fit: [number, number, number][] }) {
  const centre = points.filter((p) => p.issuer === 'Centre');
  const states = points.filter((p) => p.issuer !== 'Centre');
  const series: Series[] = [
    {
      id: 'fit',
      name: 'Fitted curve (Nelson-Siegel)',
      color: 'var(--series-1)',
      points: fit.map(([x, ns]) => ({ x, y: ns })),
    },
    {
      id: 'centre',
      name: 'Central government',
      color: 'var(--series-1)',
      kind: 'dots',
      points: centre.map((p) => ({ x: p.years, y: p.ytm, label: `${p.security} · ${tenorLabel(p.years)}` })),
    },
  ];
  if (states.length)
    series.push({
      id: 'states',
      name: 'State governments',
      color: 'var(--series-2)',
      kind: 'dots',
      points: states.map((p) => ({ x: p.years, y: p.ytm, label: `${p.security} · ${tenorLabel(p.years)}` })),
    });
  return (
    <Chart
      series={series}
      xType="number"
      formatX={(x) => (x < 1 ? `${Math.round(x * 12)}m` : `${Math.round(x)}y`)}
      formatY={(y) => `${y.toFixed(2)}%`}
      ticksX={[0, 5, 10, 15, 20, 25, 30]}
      tableXLabel="Years to maturity"
      ariaLabel="Indian government bond yields by years to maturity, with a fitted curve"
      height={300}
    />
  );
}

/* ------------------------------------------------------------------ gold */

type Range = '1Y' | '5Y' | '10Y' | 'All';

export function GoldChart({ daily, weekly }: { daily: Point[]; weekly: Point[] }) {
  const [range, setRange] = useState<Range>('5Y');
  const end = t(weekly[weekly.length - 1][0]);
  const span: Record<Range, number> = { '1Y': 365, '5Y': 5 * 365, '10Y': 10 * 365, All: Infinity };
  const src = range === '1Y' ? daily : weekly;
  const pts = src.filter(([d]) => end - t(d) <= span[range] * DAY).map(([d, v]) => ({ x: t(d), y: v }));
  const first = pts[0]?.y ?? 0;
  const last = pts[pts.length - 1]?.y ?? 0;
  const change = first ? last / first - 1 : 0;
  return (
    <div>
      <div className="section-head" style={{ marginBottom: 8 }}>
        <div className="segmented" role="group" aria-label="Time range">
          {(['1Y', '5Y', '10Y', 'All'] as Range[]).map((r) => (
            <button key={r} type="button" aria-pressed={range === r} onClick={() => setRange(r)}>
              {r}
            </button>
          ))}
        </div>
        <span className="muted small">
          {change >= 0 ? 'Up' : 'Down'} {Math.abs(change * 100).toFixed(0)}% over this period
        </span>
      </div>
      <Chart
        series={[{ id: 'gold', name: 'Gold, ₹ per gram', color: 'var(--series-1)', points: pts, endLabel: true }]}
        xType="time"
        formatX={(x) => (range === '1Y' ? monthYear.format(x) : yearOnly(x))}
        formatY={(y) => `₹${inr.format(y)}`}
        ariaLabel={`Gold price in India per gram, ${range}`}
        height={280}
      />
    </div>
  );
}

/* ------------------------------------------------------------------ India vs US */

export function RatesChart({ india, us }: { india: Point[]; us: Point[] }) {
  return (
    <Chart
      series={[
        { id: 'in', name: 'India 10-year', color: 'var(--series-1)', points: india.map(([d, v]) => ({ x: t(d), y: v })), endLabel: true },
        { id: 'us', name: 'US 10-year', color: 'var(--series-2)', points: us.map(([d, v]) => ({ x: t(d), y: v })), endLabel: true },
      ]}
      xType="time"
      formatX={yearOnly}
      formatY={(y) => `${y.toFixed(1)}%`}
      yZero
      tableXLabel="Month"
      ariaLabel="India and US 10-year government bond yields, monthly"
      height={260}
    />
  );
}

export function FxChart({ fx }: { fx: Point[] }) {
  return (
    <Chart
      series={[{ id: 'fx', name: 'Rupees per US dollar', color: 'var(--series-3)', points: fx.map(([d, v]) => ({ x: t(d), y: v })), endLabel: true }]}
      xType="time"
      formatX={yearOnly}
      formatY={(y) => `₹${y.toFixed(0)}`}
      tableXLabel="Month"
      ariaLabel="Rupees per US dollar, monthly average"
      height={220}
    />
  );
}

export { fullDate };
