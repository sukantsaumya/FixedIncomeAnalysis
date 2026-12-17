/**
 * Price <-> yield for a quoted bond, Indian market conventions:
 * coupons every 12/f months counted back from maturity, 30/360 day count,
 * clean price + accrued interest = what you pay, compounding at the coupon frequency.
 *
 * Dirty price = Σ CF_k / (1 + y/f)^(k - 1 + τ), τ = fraction of the current coupon
 * period still to run (the street / FIMMDA formula).
 */

import { addMonths, type ISODate } from './sgb';

export interface QuoteBond {
  coupon: number; // % a year
  maturity: ISODate;
  freq: 1 | 2 | 4 | 12; // payments a year
}

const parts = (d: ISODate) => d.split('-').map(Number) as [number, number, number];

/** 30E/360 day count. */
export function days360(a: ISODate, b: ISODate): number {
  const [y1, m1, d1] = parts(a);
  const [y2, m2, d2] = parts(b);
  return 360 * (y2 - y1) + 30 * (m2 - m1) + (Math.min(d2, 30) - Math.min(d1, 30));
}

/** Coupon dates after `settle` (ascending, last = maturity) and the one on/before it. */
export function schedule(b: QuoteBond, settle: ISODate): { prev: ISODate; next: ISODate[] } {
  const step = 12 / b.freq;
  const next: ISODate[] = [];
  let k = 0;
  let d = b.maturity;
  while (d > settle) {
    next.unshift(d);
    k += 1;
    d = addMonths(b.maturity, -step * k);
  }
  return { prev: d, next };
}

export interface Priced {
  dirty: number;
  clean: number;
  accrued: number;
  years: number; // to maturity, from settlement
}

export function priceFromYield(b: QuoteBond, settle: ISODate, ytm: number): Priced {
  if (settle >= b.maturity) throw new Error('The bond has already matured on that date.');
  const { prev, next } = schedule(b, settle);
  const c = b.coupon / b.freq;
  const period = 360 / b.freq;
  const tau = days360(settle, next[0]) / period;
  const v = 1 / (1 + ytm / 100 / b.freq);
  let dirty = 0;
  next.forEach((_, i) => {
    dirty += (c + (i === next.length - 1 ? 100 : 0)) * v ** (i + tau);
  });
  const accrued = (b.coupon * days360(prev, settle)) / 360;
  const years = days360(settle, b.maturity) / 360;
  return { dirty, clean: dirty - accrued, accrued, years };
}

/** Yield to maturity (% a year) for a price per ₹100 face, clean unless `dirty` is true. */
export function yieldFromPrice(b: QuoteBond, settle: ISODate, price: number, dirty = false): number {
  const f = (y: number) => {
    const p = priceFromYield(b, settle, y);
    return (dirty ? p.dirty : p.clean) - price;
  };
  let lo = -5;
  let hi = 60;
  if (f(lo) * f(hi) > 0) throw new Error('That price gives an impossible yield; check the numbers.');
  for (let i = 0; i < 200 && hi - lo > 1e-10; i++) {
    const mid = (lo + hi) / 2;
    if (f(lo) * f(mid) <= 0) hi = mid;
    else lo = mid;
  }
  return (lo + hi) / 2;
}

/* ------------------------------------------------------------ the benchmark */

export interface Benchmark {
  security: string;
  years: number;
  ytm: number;
}

export interface FairYield {
  ytm: number;
  below: Benchmark | null;
  above: Benchmark | null;
  nearestGap: number; // years to the closest benchmark bond
}

/**
 * Government yield for a maturity, read straight off today's CCIL closing yields:
 * linear between the two central-government securities either side (flat beyond the ends).
 */
export function fairYield(points: Benchmark[], years: number): FairYield {
  const pts = [...points].sort((a, b) => a.years - b.years);
  const above = pts.find((p) => p.years >= years) ?? null;
  const below = [...pts].reverse().find((p) => p.years <= years) ?? null;
  let ytm: number;
  if (below && above && above.years > below.years) {
    const w = (years - below.years) / (above.years - below.years);
    ytm = below.ytm + w * (above.ytm - below.ytm);
  } else {
    ytm = (above ?? below)!.ytm;
  }
  const nearestGap = Math.min(...pts.map((p) => Math.abs(p.years - years)));
  return { ytm, below, above, nearestGap };
}
