import { useMemo, useState } from 'react';
import { couponFromName, impact, modifiedDuration } from '../lib/bond';
import type { CurvePoint } from '../lib/data';

export interface NewsItem {
  id: string;
  kind: 'official' | 'news';
  feed: string;
  title: string;
  url: string;
  publisher: string;
  published: string;
  summary: string;
  claim: { subject: string; yields: 'up' | 'down' | 'flat'; forecast?: boolean } | null;
  check: { date: string; prev_date: string; change_bp: number; verdict: 'matches' | 'small' | 'differs'; text: string } | null;
  flag: string | null;
  ai: {
    category: string;
    what_happened: string;
    why_it_matters: string;
    bond_effect: 'prices_up' | 'prices_down' | 'mixed' | 'unclear' | 'none';
    affected: string[];
    misreading: string;
  } | null;
}

const inr = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 0 });
const rupees = (x: number) => `${x < 0 ? '−' : '+'}₹${inr.format(Math.abs(Math.round(x)))}`;
const when = new Intl.DateTimeFormat('en-IN', { day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit', timeZone: 'Asia/Kolkata' });

const AFFECTED: Record<string, string> = {
  t_bills: 'T-bills',
  short_bonds: 'Short bonds',
  long_bonds: 'Long bonds',
  state_bonds: 'State bonds',
  gold_bonds: 'Gold bonds',
  fd_savers: 'FDs',
};

type Topic = 'all' | 'rbi' | 'moves' | 'gold' | 'rates';
const TOPICS: [Topic, string][] = [
  ['all', 'All'],
  ['rbi', 'RBI announcements'],
  ['moves', 'Market moves'],
  ['rates', 'Rates & inflation'],
  ['gold', 'Gold bonds'],
];

function topic(i: NewsItem): Topic {
  if (i.kind === 'official') return 'rbi';
  if (/\bsgb\b|gold bond/i.test(i.title) || i.ai?.category === 'gold_bonds') return 'gold';
  if (i.claim || i.ai?.category === 'market_moves') return 'moves';
  return 'rates';
}

const CLAIM: Record<string, string> = {
  up: 'Yields went up, so prices of bonds people already hold went down.',
  down: 'Yields went down, so prices of bonds people already hold went up.',
  flat: 'Little changed: prices of existing bonds barely moved.',
};

const VERDICT: Record<string, { label: string; cls: string }> = {
  matches: { label: 'Closing data agrees', cls: 'ok' },
  small: { label: 'Small move by the close', cls: 'meh' },
  differs: { label: 'Close went the other way', cls: 'warn' },
};

export default function NewsFeed({ items, bonds, aiModel }: { items: NewsItem[]; bonds: CurvePoint[]; aiModel: string | null }) {
  const centre = bonds.filter((b) => b.issuer === 'Centre');
  const [pick, setPick] = useState(centre.find((b) => b.bucket.startsWith('9Y'))?.security ?? centre[0]?.security);
  const [amount, setAmount] = useState(100000);
  const [show, setShow] = useState<Topic>('all');

  const bond = bonds.find((b) => b.security === pick)!;
  const sb = useMemo(() => ({ coupon: couponFromName(bond.security), years: bond.years }), [bond]);
  const dur = modifiedDuration(sb, bond.ytm);
  const move = (bp: number) => impact(sb, bond.ytm, bp, amount);

  const shown = items.filter((i) => show === 'all' || topic(i) === show);

  return (
    <div className="news-layout">
      <aside className="card your-bond" aria-labelledby="yb-h">
        <h2 id="yb-h" style={{ fontSize: '1.1rem' }}>What news means for your bond</h2>
        <p className="muted small">Pick a bond like yours. Each story below then shows what its yield move did to it.</p>
        <div className="field">
          <label htmlFor="yb-bond">Bond</label>
          <select id="yb-bond" value={pick} onChange={(e) => setPick(e.target.value)}>
            <optgroup label="Central government">
              {centre.map((b) => (
                <option key={b.security} value={b.security}>{b.security} · {b.ytm.toFixed(2)}%</option>
              ))}
            </optgroup>
            <optgroup label="State governments">
              {bonds.filter((b) => b.issuer !== 'Centre').map((b) => (
                <option key={b.security} value={b.security}>{b.security} · {b.ytm.toFixed(2)}%</option>
              ))}
            </optgroup>
          </select>
        </div>
        <div className="field" style={{ marginTop: 10 }}>
          <label htmlFor="yb-amt">Worth today (₹)</label>
          <input id="yb-amt" type="number" min={1000} step={10000} value={amount} onChange={(e) => setAmount(Math.max(0, Number(e.target.value)))} />
        </div>
        <table className="what-if" style={{ marginTop: 12 }}>
          <caption className="muted small" style={{ textAlign: 'left', paddingBottom: 6 }}>If its yield moved by…</caption>
          <tbody>
            {[-50, -25, 25, 50].map((bp) => (
              <tr key={bp}>
                <th scope="row">{bp > 0 ? '+' : '−'}{Math.abs(bp / 100).toFixed(2)}%</th>
                <td className={move(bp) >= 0 ? 'pos' : 'neg'}>{rupees(move(bp))}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted small" style={{ marginTop: 10, marginBottom: 0 }}>
          Its price moves about {dur.toFixed(1)}% for each 1% change in yield (its <em>duration</em>). Held to maturity, you still get every
          coupon and the full face value: these moves matter only if you sell early.
        </p>
      </aside>

      <section aria-label="Stories">
        <div className="segmented" role="group" aria-label="Filter stories" style={{ marginBottom: 14, flexWrap: 'wrap' }}>
          {TOPICS.map(([t, label]) => (
            <button key={t} type="button" aria-pressed={show === t} onClick={() => setShow(t)}>{label}</button>
          ))}
        </div>
        {shown.length === 0 && <p className="muted">No stories in this group this week.</p>}
        <ol className="stories">
          {shown.map((i) => (
            <li key={i.id} className="card story">
              <div className="story-meta small">
                <span className={`badge ${i.kind === 'official' ? 'badge-official' : ''}`}>{i.kind === 'official' ? 'RBI' : 'News'}</span>
                <span>{i.publisher}</span>
                <span aria-hidden="true">·</span>
                <time dateTime={i.published}>{when.format(new Date(i.published))}</time>
              </div>
              <h3 className="story-title">
                <a href={i.url} rel="noopener nofollow" target="_blank">{i.title}</a>
              </h3>

              {i.flag && <div className="callout warn small" role="note"><strong>Check the date: </strong>{i.flag}</div>}

              {i.ai ? (
                <div className="explain">
                  <p>{i.ai.what_happened}</p>
                  {i.ai.why_it_matters && <p><strong>Why it matters: </strong>{i.ai.why_it_matters}</p>}
                  {i.ai.misreading && <p className="muted"><strong>Easy to misread: </strong>{i.ai.misreading}</p>}
                </div>
              ) : i.claim ? (
                <div className="explain"><p>{CLAIM[i.claim.yields]}</p></div>
              ) : i.kind === 'official' ? (
                <div className="explain"><p className="muted">An official RBI announcement. Follow the link for the full release.</p></div>
              ) : null}

              {i.claim && (
                <div className="claim small">
                  <span className="claim-label">Headline says</span> yields {i.claim.forecast ? 'will likely go' : 'went'}{' '}
                  <strong>{i.claim.yields === 'flat' ? 'sideways' : i.claim.yields}</strong>
                  {i.claim.subject === 'prices' && <span className="muted"> (it talks about bond prices, which move the other way)</span>}
                  {i.check ? (
                    <div className="check">
                      <span className={`verdict ${VERDICT[i.check.verdict].cls}`}>{VERDICT[i.check.verdict].label}</span>
                      <span>{i.check.text}</span>
                      {Math.abs(i.check.change_bp) >= 0.5 && (
                        <span>
                          {' '}For your {bond.security}, a {Math.abs(i.check.change_bp).toFixed(0)} bp move is about{' '}
                          <strong className={-i.check.change_bp >= 0 ? 'pos' : 'neg'}>{rupees(move(i.check.change_bp))}</strong> on {rupees(amount).slice(1)}.
                        </span>
                      )}
                    </div>
                  ) : (
                    <span className="muted"> · {i.claim.forecast ? 'a forecast, so nothing to check yet' : 'no closing data for that day yet'}</span>
                  )}
                </div>
              )}

              {i.ai && i.ai.affected.length > 0 && (
                <ul className="chips" aria-label="Most affected">
                  {i.ai.affected.map((a) => <li key={a}>{AFFECTED[a] ?? a}</li>)}
                </ul>
              )}
              {i.ai && <p className="ai-note">Explanation written by AI ({aiModel ?? 'Gemini'}) from the headline and our data; numbers checked automatically.</p>}
            </li>
          ))}
        </ol>
      </section>
    </div>
  );
}
