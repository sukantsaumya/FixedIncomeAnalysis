import { describe, expect, it } from 'vitest';
import { couponFromName, impact, modifiedDuration, price } from './bond';

describe('bond maths', () => {
  it('prices at par when yield equals coupon on a coupon date', () => {
    expect(price({ coupon: 7, years: 10 }, 7)).toBeCloseTo(100, 8);
    expect(price({ coupon: 6.5, years: 3 }, 6.5)).toBeCloseTo(100, 8);
  });

  it('prices a T-bill as a discounted ₹100', () => {
    expect(price({ coupon: 0, years: 0.5 }, 6)).toBeCloseTo(100 / 1.03, 8);
  });

  it('gives the textbook duration for a zero-coupon bond', () => {
    // Zero: modified duration = t / (1 + y/2)
    expect(modifiedDuration({ coupon: 0, years: 5 }, 8)).toBeCloseTo(5 / 1.04, 4);
  });

  it('matches the known duration of a 10-year 7% par bond (~7.11)', () => {
    expect(modifiedDuration({ coupon: 7, years: 10 }, 7)).toBeCloseTo(7.106, 2);
  });

  it('long bonds move more than short ones, and losses exceed gains less than duration says (convexity)', () => {
    const long = { coupon: 7.63, years: 29.5 };
    const short = { coupon: 7.06, years: 1.5 };
    expect(Math.abs(impact(long, 7.6, 25, 100000))).toBeGreaterThan(Math.abs(impact(short, 6.7, 25, 100000)) * 5);
    const up = impact(long, 7.6, 25, 100000);
    const down = impact(long, 7.6, -25, 100000);
    expect(up).toBeLessThan(0);
    expect(down).toBeGreaterThan(-up);
  });

  it('reads coupons from CCIL names', () => {
    expect(couponFromName('6.94% GS 2036')).toBe(6.94);
    expect(couponFromName('91 DTB (18/03/2027)')).toBe(0);
    expect(couponFromName('7.92% MADHYA PRADESH SGS 2037*')).toBe(7.92);
  });
});
