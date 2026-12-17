import { describe, expect, it } from 'vitest';
import cases from './sgb-cases.json';
import { addMonths, evaluate, exitDates, type Holding } from './sgb';

describe('addMonths matches dateutil.relativedelta', () => {
  it.each([
    ['2016-02-29', 12, '2017-02-28'],
    ['2016-02-29', 96, '2024-02-29'],
    ['2017-08-31', 6, '2018-02-28'],
    ['2018-12-31', 6, '2019-06-30'],
    ['2020-01-31', 1, '2020-02-29'],
  ])('%s + %i months = %s', (d, m, want) => expect(addMonths(d, m)).toBe(want));
});

describe('TypeScript SGB model reproduces the Python model', () => {
  for (const c of cases) {
    it(c.label, () => {
      const h: Holding = {
        issueDate: c.holding.issueDate,
        issuePrice: c.holding.issuePrice,
        grams: c.holding.grams,
        boughtAtIssue: c.holding.boughtAtIssue,
        purchaseDate: c.holding.purchaseDate ?? undefined,
        purchasePrice: c.holding.purchasePrice ?? undefined,
      };
      expect(exitDates(h)).toEqual(c.exitDates);
      const r = evaluate(h, c.redemption, c.price, c.slab);
      const e = c.expected;
      expect(r.invested).toBeCloseTo(e.invested, 6);
      expect(r.interestGross).toBeCloseTo(e.interestGross, 6);
      expect(r.interestTax).toBeCloseTo(e.interestTax, 6);
      expect(r.capitalGain).toBeCloseTo(e.capitalGain, 6);
      expect(r.gainTax).toBeCloseTo(e.gainTax, 6);
      expect(r.netReceived).toBeCloseTo(e.netReceived, 6);
      expect(r.xirr).toBeCloseTo(e.xirr, 7);
      expect(r.tax.contested).toBe(e.contested);
    });
  }
});

describe('input checks', () => {
  const h: Holding = { issueDate: '2018-12-31', issuePrice: 3119, grams: 10, boughtAtIssue: true };
  it('rejects a redemption before year 5', () => {
    expect(() => evaluate(h, '2021-12-31', 5000, 0.3)).toThrow();
  });
  it('needs purchase details for exchange buys', () => {
    expect(() => evaluate({ ...h, boughtAtIssue: false }, '2026-12-31', 5000, 0.3)).toThrow();
  });
});
