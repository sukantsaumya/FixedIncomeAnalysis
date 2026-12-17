import { describe, expect, it } from 'vitest';
import { days360, fairYield, priceFromYield, schedule, yieldFromPrice } from './quote';

const gsec = { coupon: 7.1, maturity: '2034-04-08', freq: 2 as const };

describe('day count and schedule', () => {
  it('counts 30/360', () => {
    expect(days360('2026-04-08', '2026-10-08')).toBe(180);
    expect(days360('2026-01-31', '2026-03-01')).toBe(31); // 30E: 31st becomes 30th
    expect(days360('2026-10-08', '2027-01-06')).toBe(88);
  });

  it('lists coupon dates back from maturity', () => {
    const s = schedule(gsec, '2026-12-18');
    expect(s.prev).toBe('2026-10-08');
    expect(s.next[0]).toBe('2027-04-08');
    expect(s.next.at(-1)).toBe('2034-04-08');
    expect(s.next.length).toBe(15);
  });
});

describe('price and yield', () => {
  it('is at par with no accrued interest on a coupon date when yield = coupon', () => {
    const p = priceFromYield(gsec, '2026-10-08', 7.1);
    expect(p.accrued).toBeCloseTo(0, 10);
    expect(p.dirty).toBeCloseTo(100, 8);
  });

  it('accrues coupon by 30/360 days since the last payment', () => {
    const p = priceFromYield(gsec, '2027-01-08', 7.1); // 90 days after 8 Oct
    expect(p.accrued).toBeCloseTo((7.1 * 90) / 360, 10);
  });

  it('round-trips price -> yield -> price, clean and dirty', () => {
    for (const y of [5.5, 7.2, 9.75]) {
      const p = priceFromYield(gsec, '2026-12-18', y);
      expect(yieldFromPrice(gsec, '2026-12-18', p.clean)).toBeCloseTo(y, 7);
      expect(yieldFromPrice(gsec, '2026-12-18', p.dirty, true)).toBeCloseTo(y, 7);
    }
  });

  it('prices higher when yield is lower, and a premium bond above 100', () => {
    const lo = priceFromYield(gsec, '2026-12-18', 6.5).clean;
    const hi = priceFromYield(gsec, '2026-12-18', 7.5).clean;
    expect(lo).toBeGreaterThan(100);
    expect(hi).toBeLessThan(100);
  });

  it('handles annual and monthly payers', () => {
    for (const freq of [1, 12] as const) {
      const b = { coupon: 9, maturity: '2029-06-30', freq };
      const p = priceFromYield(b, '2026-12-18', 9.5);
      expect(yieldFromPrice(b, '2026-12-18', p.clean)).toBeCloseTo(9.5, 7);
    }
  });

  it('rejects a matured bond', () => {
    expect(() => priceFromYield(gsec, '2034-04-08', 7)).toThrow();
  });
});

describe('fair government yield', () => {
  const pts = [
    { security: 'A', years: 1, ytm: 6.7 },
    { security: 'B', years: 5, ytm: 7.0 },
    { security: 'C', years: 10, ytm: 7.2 },
  ];
  it('interpolates between neighbours', () => {
    const f = fairYield(pts, 7.5);
    expect(f.ytm).toBeCloseTo(7.1, 10);
    expect(f.below?.security).toBe('B');
    expect(f.above?.security).toBe('C');
    expect(f.nearestGap).toBeCloseTo(2.5, 10);
  });
  it('stays flat beyond the ends', () => {
    expect(fairYield(pts, 0.2).ytm).toBe(6.7);
    expect(fairYield(pts, 40).ytm).toBe(7.2);
  });
});
