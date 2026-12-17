/** Shape of public/data/india.json, written daily by pipeline/build.py. */

export type Point = [string, number];

export interface CurvePoint {
  bucket: string;
  security: string;
  issuer: 'Centre' | 'State (SDL)';
  years: number;
  ytm: number;
  change_bp: number | null;
  spread_bp: number | null;
}

export interface IndiaData {
  generated_at: string;
  stale: string[];
  sources: Record<string, { name: string; url: string }>;
  curve: {
    date: string;
    previous_date: string | null;
    days_of_history: number;
    points: CurvePoint[];
    fit: {
      ns: { params: number[]; rmse_bp: number };
      nss: { params: number[]; rmse_bp: number };
      curve: [number, number, number][]; // years, NS, NSS
    };
    sdl_spread_bp: number | null;
    ten_year_history: Point[];
  };
  gold: {
    latest: { date: string; per_gram: number };
    ibja_daily: Point[];
    daily_last_year: Point[];
    weekly: Point[];
    first_ibja_date: string;
    cagr: Record<string, number | null>;
    high_52w: number;
    low_52w: number;
  };
  rates: {
    india_10y_monthly: Point[];
    us_10y_monthly: Point[];
    spread_bp_latest: number;
    spread_bp_month: string;
    spread_bp_average: number;
    spread_since: string;
    usdinr_monthly: Point[];
    usdinr_latest: { date: string; value: number };
    rupee_change_5y: number;
    us_10y_latest: { date: string; value: number };
  };
}

import raw from '../../public/data/india.json';
export const india = raw as unknown as IndiaData;

export const centre = () => india.curve.points.filter((p) => p.issuer === 'Centre');
export const states = () => india.curve.points.filter((p) => p.issuer !== 'Centre');
export const byBucket = (prefix: string) => centre().find((p) => p.bucket.startsWith(prefix));
