/**
 * Just enough bond maths to answer "what does a yield move do to my bond?".
 * Indian G-secs pay half-yearly; T-bills are zero-coupon. Cash flows are placed
 * back from maturity in half-year steps, which is accurate to a few paise per
 * ₹100 for a what-if, though not a settlement price.
 */

export interface SimpleBond {
  coupon: number; // % a year, 0 for T-bills
  years: number; // to maturity
}

function flows(b: SimpleBond): [number, number][] {
  if (b.coupon === 0) return [[b.years, 100]];
  const n = Math.max(1, Math.ceil(b.years * 2 - 1e-9));
  const out: [number, number][] = [];
  for (let k = 1; k <= n; k++) {
    const t = b.years - (n - k) / 2;
    out.push([t, b.coupon / 2 + (k === n ? 100 : 0)]);
  }
  return out;
}

/** Price per ₹100 face value (including accrued interest) at a yield in %. */
export function price(b: SimpleBond, ytm: number): number {
  const y = ytm / 100;
  return flows(b).reduce((s, [t, c]) => s + c / (1 + y / 2) ** (2 * t), 0);
}

/** Modified duration in years: % price change for a 1-point yield change. */
export function modifiedDuration(b: SimpleBond, ytm: number): number {
  const h = 0.01;
  return (price(b, ytm - h) - price(b, ytm + h)) / (2 * h * price(b, ytm)) * 100;
}

/** Rupee change in a holding worth `value` today if its yield moves by `bp` basis points (exact repricing). */
export function impact(b: SimpleBond, ytm: number, bp: number, value: number): number {
  return value * (price(b, ytm + bp / 100) / price(b, ytm) - 1);
}

/** Coupon from a CCIL security name: "6.94% GS 2036" -> 6.94; "91 DTB (...)" -> 0. */
export function couponFromName(name: string): number {
  if (/DTB/i.test(name)) return 0;
  const m = name.match(/(\d+(?:\.\d+)?)\s*%/);
  return m ? parseFloat(m[1]) : 0;
}
