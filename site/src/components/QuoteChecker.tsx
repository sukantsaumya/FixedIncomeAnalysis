import { useEffect, useState } from 'react';
import { fairYield, priceFromYield, yieldFromPrice, type Benchmark, type QuoteBond } from '../lib/quote';
import type { CurvePoint } from '../lib/data';

interface Props {
  points: CurvePoint[];
  curveDate: string;
}

type Issuer = 'central' | 'state' | 'corporate';

const inr = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 0 });
const rs = (x: number) => `${x < 0 ? '−' : ''}₹${inr.format(Math.abs(Math.round(x)))}`;
const dfmt = new Intl.DateTimeFormat('en-IN', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
const d = (iso: string) => dfmt.format(new Date(`${iso}T00:00:00Z`));
const addDays = (iso: string, n: number) => new Date(Date.parse(`${iso}T00:00:00Z`) + n * 86_400_000).toISOString().slice(0, 10);
const coupon = (name: string) => parseFloat(name.match(/(\d+(?:\.\d+)?)\s*%/)?.[1] ?? 'NaN');
const year = (name: string) => name.match(/(\d{4})\D*$/)?.[1];

export default function QuoteChecker({ points, curveDate }: Props) {
  const [issuer, setIssuer] = useState<Issuer>('central');
  const [cpn, setCpn] = useState(7.1);
  const [mat, setMat] = useState('2034-04-08');
  const [freq, setFreq] = useState<1 | 2 | 4 | 12>(2);
  const [kind, setKind] = useState<'price' | 'yield'>('price');
  const [quote, setQuote] = useState(99.2);
  const [allIn, setAllIn] = useState(false);
  const [face, setFace] = useState(100000);
  const [settle, setSettle] = useState(addDays(curveDate, 1));
  useEffect(() => setSettle(addDays(new Date().toISOString().slice(0, 10), 1)), []);

  const centre: Benchmark[] = points.filter((p) => p.issuer === 'Centre').map(({ security, years, ytm }) => ({ security, years, ytm }));
  const sdlSpreads = points.filter((p) => p.issuer !== 'Centre' && p.spread_bp !== null).map((p) => p.spread_bp!);
  const bond: QuoteBond = { coupon: cpn, maturity: mat, freq: issuer === 'corporate' ? freq : 2 };

  let out: React.ReactNode;
  try {
    if (!(cpn >= 0) || !/^\d{4}-\d{2}-\d{2}$/.test(mat)) throw new Error('Enter the coupon and maturity date.');
    if (!(quote > 0)) throw new Error('Enter the price or yield the app shows.');
    const ytm = kind === 'yield' ? quote : yieldFromPrice(bond, settle, quote, allIn);
    const p = priceFromYield(bond, settle, ytm);

    // The government benchmark: an exact CCIL match if this is a listed central bond, else interpolate.
    const exact =
      issuer === 'central'
        ? points.find((pt) => pt.issuer === 'Centre' && Math.abs(coupon(pt.security) - cpn) < 1e-6 && year(pt.security) === mat.slice(0, 4))
        : undefined;
    const fy = fairYield(centre, p.years);
    const gov = exact ? exact.ytm : fy.ytm;

    // What "fair" means for each issuer.
    let lo = gov;
    let hi = gov;
    let tol = exact ? 5 : fy.nearestGap <= 1 ? 10 : 20;
    if (issuer === 'state' && sdlSpreads.length) {
      lo = gov + Math.min(...sdlSpreads) / 100;
      hi = gov + Math.max(...sdlSpreads) / 100;
      tol = 10;
    }
    const fairMid = (lo + hi) / 2;
    // Positive = the quote yields less than the market: you'd be paying more than fair.
    const overBp = issuer === 'corporate' ? 0 : (lo - ytm) * 100;
    const fairPrice = priceFromYield(bond, settle, issuer === 'state' ? Math.max(Math.min(ytm, hi), lo) : gov);
    const shown = allIn ? p.dirty : p.clean;
    const extraPer100 = issuer === 'corporate' ? 0 : shown - (allIn ? fairPrice.dirty : fairPrice.clean);
    const pay = (p.dirty / 100) * face;
    const perBp = (priceFromYield(bond, settle, ytm - 0.01).dirty - p.dirty) / 100 * face;

    let verdict: { label: string; cls: string; text: string } | null = null;
    if (issuer !== 'corporate') {
      const spreadOver = (ytm - hi) * 100; // positive = yields more than even the top of the fair band
      if (overBp > 3 * tol)
        verdict = { label: 'Expensive', cls: 'bad', text: `It yields ${overBp.toFixed(0)} bp less than the market, so you'd pay about ${rs((extraPer100 / 100) * face)} more than fair on ${rs(face)} face value.` };
      else if (overBp > tol)
        verdict = { label: 'A bit expensive', cls: 'meh', text: `It yields ${overBp.toFixed(0)} bp less than the market: about ${rs((extraPer100 / 100) * face)} extra on ${rs(face)} face value. Some markup is normal on apps; compare with RBI Retail Direct.` };
      else if (spreadOver > 3 * tol)
        verdict = { label: 'Unusually cheap', cls: 'bad', text: `It yields ${spreadOver.toFixed(0)} bp more than comparable government bonds. Double-check the coupon, maturity and price, and whether it is really a government bond.` };
      else if (spreadOver > tol)
        verdict = { label: 'Cheaper than the market', cls: 'ok', text: `It yields ${spreadOver.toFixed(0)} bp more than comparable government bonds closed at. Good for you if the quote is current; prices may have moved since yesterday's close.` };
      else verdict = { label: 'In line with the market', cls: 'ok', text: `Within ${tol} bp of today's government yields, which is about as close as end-of-day data allows.` };
    }

    out = (
      <>
        {verdict && (
          <div className={`verdict-box ${verdict.cls}`}>
            <span className="verdict-label">{verdict.label}</span>
            <p>{verdict.text}</p>
          </div>
        )}
        <table className="breakdown" style={{ marginTop: 12 }}>
          <tbody>
            <tr><th scope="row">Yield to maturity of this quote</th><td>{ytm.toFixed(2)}%</td></tr>
            <tr>
              <th scope="row">
                {issuer === 'state' ? 'State bonds of this length today' : 'Government bonds of this length today'}
              </th>
              <td>{issuer === 'state' ? `${lo.toFixed(2)}–${hi.toFixed(2)}%` : `${gov.toFixed(2)}%`}</td>
            </tr>
            <tr><th scope="row">{issuer === 'corporate' ? 'Extra yield over government (credit spread + markup)' : 'Difference'}</th><td>{((ytm - (issuer === 'corporate' ? gov : fairMid)) * 100).toFixed(0)} bp</td></tr>
            <tr><th scope="row">Clean price / accrued interest</th><td>₹{p.clean.toFixed(2)} + ₹{p.accrued.toFixed(2)}</td></tr>
            <tr className="total"><th scope="row">You'd pay for {rs(face)} face value</th><td>{rs(pay)}</td></tr>
          </tbody>
        </table>
        <p className="muted small" style={{ marginTop: 10 }}>
          {exact
            ? <>Compared with CCIL's closing yield for <strong>{exact.security}</strong> on {d(curveDate)}.</>
            : <>Compared with CCIL closing yields on {d(curveDate)}{fy.below && fy.above && fy.below !== fy.above
                ? <>, between <strong>{fy.below.security}</strong> ({fy.below.ytm.toFixed(2)}%) and <strong>{fy.above.security}</strong> ({fy.above.ytm.toFixed(2)}%)</>
                : <>, nearest: <strong>{(fy.above ?? fy.below)!.security}</strong></>}.
              </>}{' '}
          {issuer === 'state' && `State bonds trade ${Math.min(...sdlSpreads).toFixed(0)}–${Math.max(...sdlSpreads).toFixed(0)} bp above central ones today, depending on the state. `}
          Each 0.01% of yield is worth about {rs(perBp)} on this amount.
        </p>
        {issuer === 'corporate' && (
          <div className="callout info small">
            <p>
              For company bonds we can't say what's fair: the extra yield pays you for the chance the company can't repay, plus the
              platform's markup, and we can't separate the two. A higher yield means more risk, not a better deal. Check the credit
              rating, and compare the same bond (same ISIN) across platforms on the same day.
            </p>
          </div>
        )}
      </>
    );
  } catch (e) {
    out = <p className="error">{(e as Error).message}</p>;
  }

  return (
    <div className="grid calc-grid">
      <form className="card" onSubmit={(e) => e.preventDefault()} aria-label="The quote">
        <fieldset className="field">
          <legend>Who issued the bond?</legend>
          <div className="choice">
            {([
              ['central', 'Government of India', 'G-sec, e.g. "7.10% GS 2034"'],
              ['state', 'A state government', 'SDL, e.g. "7.45% Maharashtra SDL 2036"'],
              ['corporate', 'A company or PSU', 'NCD or corporate bond'],
            ] as const).map(([v, t, s]) => (
              <label key={v}>
                <input type="radio" name="issuer" checked={issuer === v} onChange={() => setIssuer(v)} />
                <span>{t}<small>{s}</small></span>
              </label>
            ))}
          </div>
        </fieldset>

        <div className="grid grid-2" style={{ gap: 12, marginTop: 14 }}>
          <div className="field">
            <label htmlFor="q-c">Coupon (% a year)</label>
            <input id="q-c" type="number" step="0.01" min={0} value={cpn} onChange={(e) => setCpn(Number(e.target.value))} />
            <span className="hint">The % in the bond's name</span>
          </div>
          <div className="field">
            <label htmlFor="q-m">Maturity date</label>
            <input id="q-m" type="date" value={mat} onChange={(e) => setMat(e.target.value)} />
            <span className="hint">Exact date, from the app</span>
          </div>
          {issuer === 'corporate' && (
            <div className="field">
              <label htmlFor="q-f">Interest paid</label>
              <select id="q-f" value={freq} onChange={(e) => setFreq(Number(e.target.value) as 1 | 2 | 4 | 12)}>
                <option value={12}>Every month</option>
                <option value={4}>Every quarter</option>
                <option value={2}>Every six months</option>
                <option value={1}>Once a year</option>
              </select>
            </div>
          )}
          <div className="field">
            <label htmlFor="q-face">Face value you want (₹)</label>
            <input id="q-face" type="number" min={1000} step={10000} value={face} onChange={(e) => setFace(Number(e.target.value))} />
          </div>
        </div>

        <fieldset className="field" style={{ marginTop: 14 }}>
          <legend>What does the app show?</legend>
          <div className="segmented" role="group" aria-label="Quote type">
            <button type="button" aria-pressed={kind === 'price'} onClick={() => { setKind('price'); setQuote(99.2); }}>A price</button>
            <button type="button" aria-pressed={kind === 'yield'} onClick={() => { setKind('yield'); setQuote(7.0); }}>A yield</button>
          </div>
        </fieldset>
        <div className="field" style={{ marginTop: 10 }}>
          <label htmlFor="q-v">{kind === 'price' ? 'Price per ₹100 of face value' : 'Yield shown (% a year)'}</label>
          <input id="q-v" type="number" step="0.01" min={0} value={quote} onChange={(e) => setQuote(Number(e.target.value))} />
          {kind === 'price' && (
            <label className="hint" style={{ display: 'flex', gap: 8, alignItems: 'center', fontWeight: 400 }}>
              <input type="checkbox" checked={allIn} onChange={(e) => setAllIn(e.target.checked)} />
              This price already includes accrued interest
            </label>
          )}
          <span className="hint">
            {kind === 'price'
              ? 'Bond prices are usually quoted "clean": the interest built up since the last payment is added when you pay.'
              : 'Use the yield to maturity (YTM), not the coupon or "current yield".'}
          </span>
        </div>
        <div className="field" style={{ marginTop: 10 }}>
          <label htmlFor="q-s">Settlement date</label>
          <input id="q-s" type="date" value={settle} onChange={(e) => setSettle(e.target.value)} />
          <span className="hint">Usually the next working day</span>
        </div>
      </form>

      <section className="card calc-result" aria-live="polite" aria-label="Result">
        <h2 style={{ fontSize: '1.1rem' }}>Is this a fair price?</h2>
        {out}
      </section>
    </div>
  );
}
