// Shared criteria engine for the explore-page prototypes (/cohorts-v2, -v3, -v4).
// A criterion is one condition an analyst puts on a study (design, size, period,
// morbidity, a measured variable at given visits, age, country, free text,
// available resources). Each is evaluated per cohort to met / partial / missed /
// unknown (unknown = the study does not report what the criterion needs), with
// the evidence behind it (the metadata value, or the matching variables and
// their visits). parseQuery turns a typed request into criteria, client-side,
// with the character spans it recognised.

import {Cohort, Variable} from '@/types';
import {parseAgeRange} from '@/utils/parseAgeRange';
import {cohortIcd10Entries} from '@/components/Icd10FilterTree';
import {foldWords} from './fold';

export type Status = 'met' | 'partial' | 'missed' | 'unknown';
export type VisitReq = 'any' | 'baseline' | 'followup' | 'both';
export type DesignKey = 'rct' | 'observational' | 'other';
export type ResourceKey = 'eda' | 'sample' | 'longitudinal';

interface Base { id: string; required: boolean; }
export type Criterion = Base & (
  | {kind: 'design'; values: DesignKey[]}
  | {kind: 'size'; min?: number; max?: number}
  | {kind: 'period'; from?: number; to?: number}
  | {kind: 'morbidity'; label: string; terms: string[]; codes: string[]}
  | {kind: 'variable'; label: string; terms: string[]; visit: VisitReq; scope?: 'vars' | 'all'}
  | {kind: 'age'; min?: number; max?: number}
  | {kind: 'country'; label: string; terms: string[]}
  | {kind: 'text'; label: string; terms: string[]}
  | {kind: 'resource'; what: ResourceKey}
);
export type CriterionKind = Criterion['kind'];

export interface VarHit {
  name: string;
  label: string;
  visit: 'baseline' | 'followup' | 'other';
  visitLabel: string;
  month: number | null;
  domain: string;
  count: number | null;
  units: string;
}

export interface Evaluation {
  status: Status;
  value: string;      // short evidence, e.g. "n = 4,256" or "baseline + 12m"
  vars?: VarHit[];
}

export interface CohortResult {
  id: string;
  cohort: Cohort;
  evals: Record<string, Evaluation>;
  score: number;      // 0..1
  requiredMissed: string[];  // criterion ids
  group: 'match' | 'near' | 'rest';
}

// ---------------------------------------------------------------- text helpers

// Case, accents, punctuation and plurals do not count (see fold.ts).
export const compact = (s: string) => foldWords(s).join('');
export const spaced = (s: string) => ' ' + foldWords(s).join(' ') + ' ';

/** Does `term` occur in the text? Long terms match inside words (ignoring
 * separators, so "NTproBNP" matches "nt-probnp"); short ones (≤ 4 letters, e.g.
 * "ef", "bmi", "hb") must be a whole word. */
export function termIn(haySpaced: string, hayCompact: string, term: string): boolean {
  const c = compact(term);
  if (!c) return false;
  if (c.length >= 5) return hayCompact.includes(c);
  return haySpaced.includes(spaced(term)) || haySpaced.includes(spaced(term).replace(/ $/, 's '));
}

const fmtInt = (n: number) => n.toLocaleString('en-GB');

// ------------------------------------------------------------- cohort fields

export function participants(c: Cohort): number | null {
  const raw = String(c.study_participants || '').trim();
  const m = raw.match(/\d[\d,.]*/);
  if (!m) return null;
  let s = m[0].replace(/,/g, '');
  if (/^\d{1,3}(\.\d{3})+$/.test(s)) s = s.replace(/\./g, '');
  const n = parseInt(s, 10);
  return Number.isFinite(n) && n > 0 ? n : null;
}

/** The year in a free-form date cell ("1/1/2003", "28.1.2020", "Nov-10", "2015"). */
export function yearOf(raw?: string | null): number | null {
  if (!raw) return null;
  const m = String(raw).match(/(19|20)\d{2}/);
  if (m) return +m[0];
  const m2 = String(raw).match(/[A-Za-z]{3}[-\s'](\d{2})\b/);
  if (m2) { const y = +m2[1]; return y > 50 ? 1900 + y : 2000 + y; }
  return null;
}

export function designOf(c: Cohort): DesignKey | null {
  const s = String(c.study_design || '').toLowerCase();
  if (!s.trim()) return null;
  if (/rand|rct|trial/.test(s)) return 'rct';
  if (/observ|cohort|regist|retrospect|cross.?sectional|population|case.?control/.test(s)) return 'observational';
  return 'other';
}
export const DESIGN_LABEL: Record<DesignKey, string> = {rct: 'RCT', observational: 'Observational', other: 'Other design'};

const ICD_PREFIX = (code: string) => code.toUpperCase().replace(/\s/g, '');

// ------------------------------------------------------------- variable index

interface VarIndexEntry { v: Variable; name: string; sp: string; cp: string; }
const varIndexCache = new WeakMap<object, VarIndexEntry[]>();

export function varIndex(c: Cohort): VarIndexEntry[] {
  const vars = c.variables || {};
  const cached = varIndexCache.get(vars);
  if (cached) return cached;
  const out = Object.entries(vars).map(([name, v]) => {
    const text = [name, v.var_label, v.concept_name, v.mapped_label, v.definition].filter(Boolean).join(' | ');
    return {v, name, sp: spaced(text), cp: compact(text)};
  });
  varIndexCache.set(vars, out);
  return out;
}

/** A variable's visit: baseline, follow-up, or other/unspecified, with the
 * follow-up month when one can be read (for visit timelines). */
export function visitOf(v: Variable): {visit: VarHit['visit']; label: string; month: number | null} {
  const name = String(v.visit_concept_name || '').trim();
  const s = `${name} ${v.visits || ''}`.toLowerCase();
  if (/baseline|month 0\b|visit 0\b|screening|enrol|inclusion|prior to baseline|admission/.test(s)) {
    return {visit: 'baseline', label: 'BL', month: 0};
  }
  if (/end of study|final visit|close.?out/.test(s)) return {visit: 'followup', label: 'EoS', month: 99};
  const m = s.match(/(\d+(?:\.\d+)?)\s*(year|yr|month|mo|week|wk|day)/);
  if (m && +m[1] > 0) {
    const n = +m[1];
    const months = /year|yr/.test(m[2]) ? n * 12 : /week|wk/.test(m[2]) ? Math.max(1, Math.round(n / 4.3)) : /day/.test(m[2]) ? Math.max(1, Math.round(n / 30)) : n;
    return {visit: 'followup', label: `${Math.round(months)}m`, month: Math.round(months)};
  }
  if (/month\s*([1-9]\d*)/.test(s)) { const mm = +(s.match(/month\s*([1-9]\d*)/) as RegExpMatchArray)[1]; return {visit: 'followup', label: `${mm}m`, month: mm}; }
  if (/follow|discharge|visit\s*[1-9]/.test(s)) return {visit: 'followup', label: 'FU', month: 50};
  return {visit: 'other', label: name && !/visit date/i.test(name) ? name : '–', month: null};
}

export function varHit(name: string, v: Variable): VarHit {
  const vi = visitOf(v);
  return {
    name, label: v.var_label || name, visit: vi.visit, visitLabel: vi.label, month: vi.month,
    domain: v.omop_domain || '', count: typeof v.count === 'number' ? v.count : null, units: v.units || '',
  };
}

export function matchingVars(c: Cohort, terms: string[]): VarHit[] {
  if (!terms.length) return [];
  return varIndex(c).filter(e => terms.some(t => termIn(e.sp, e.cp, t))).map(e => varHit(e.name, e.v));
}

const META_FIELDS: [keyof Cohort, string][] = [
  ['study_objective', 'objective'], ['primary_outcome_spec', 'primary outcome'], ['secondary_outcome_spec', 'secondary outcome'],
  ['interventions', 'interventions'], ['comparator', 'comparator'], ['study_type', 'study type'], ['morbidity', 'morbidity'],
  ['study_population', 'population'], ['study_participants', 'participants'], ['health_status_inclusion', 'inclusion'],
  ['clinically_relevant_exposure_inclusion', 'inclusion'], ['health_status_exclusion', 'exclusion'],
  ['data_collection_frequency', 'data collection'], ['available_data_types', 'data types'], ['institution', 'institution'],
  ['population_location', 'location'], ['part_of_study', 'part of study'],
];

function metaHits(c: Cohort, terms: string[]): string[] {
  const out = new Set<string>();
  for (const [field, label] of META_FIELDS) {
    const raw = c[field];
    if (!raw || typeof raw !== 'string') continue;
    const sp = spaced(raw), cp = compact(raw);
    if (terms.some(t => termIn(sp, cp, t))) out.add(label);
  }
  return Array.from(out);
}

// ------------------------------------------------------------------ evaluate

const visitSummary = (vars: VarHit[]) => {
  const labels = Array.from(new Set(vars.map(v => v.visitLabel)));
  const order = (l: string) => l === 'BL' ? -1 : l === 'EoS' ? 999 : l === 'FU' ? 500 : parseInt(l) || 1000;
  return labels.sort((a, b) => order(a) - order(b)).slice(0, 6).join(' · ');
};

export function evaluate(c: Cohort, cr: Criterion): Evaluation {
  switch (cr.kind) {
    case 'design': {
      const d = designOf(c);
      if (!d) return {status: 'unknown', value: 'design not reported'};
      return {status: cr.values.includes(d) ? 'met' : 'missed', value: c.study_design || DESIGN_LABEL[d]};
    }
    case 'size': {
      const n = participants(c);
      if (n === null) return {status: 'unknown', value: 'size not reported'};
      const ok = (cr.min === undefined || n >= cr.min) && (cr.max === undefined || n <= cr.max);
      return {status: ok ? 'met' : 'missed', value: `n = ${fmtInt(n)}`};
    }
    case 'period': {
      const s = yearOf(c.study_start), e = yearOf(c.study_end);
      if (s === null && e === null) return {status: 'unknown', value: 'dates not reported'};
      const okFrom = cr.from === undefined || (s !== null ? s >= cr.from : e !== null && e >= cr.from ? null : false);
      const okTo = cr.to === undefined || (e !== null ? e <= cr.to : s !== null && s <= cr.to ? null : false);
      const value = `${s ?? '?'}–${e ?? (String(c.study_ongoing).toLowerCase().startsWith('y') ? 'ongoing' : '?')}`;
      if (okFrom === false || okTo === false) return {status: 'missed', value};
      if (okFrom === null || okTo === null) return {status: 'partial', value};
      return {status: 'met', value};
    }
    case 'morbidity': {
      const entries = cohortIcd10Entries(c);
      const text = [c.morbidity, c.study_type, ...(c.morbidity_icd10_terms || [])].filter(Boolean).join(' | ');
      if (!entries.length && !text.trim()) return {status: 'unknown', value: 'morbidity not reported'};
      const codeHit = entries.find(e => e.code && cr.codes.some(p => ICD_PREFIX(e.code as string).startsWith(ICD_PREFIX(p))));
      if (codeHit) return {status: 'met', value: `${codeHit.term || ''} ${codeHit.code}`.trim()};
      const sp = spaced(text), cp = compact(text);
      const t = cr.terms.find(t => termIn(sp, cp, t));
      if (t) return {status: 'met', value: c.morbidity || t};
      return {status: 'missed', value: c.morbidity || entries.map(e => e.term).join(', ') || '—'};
    }
    case 'variable': {
      const vars = matchingVars(c, cr.terms);
      const meta = cr.scope === 'all' ? metaHits(c, cr.terms) : [];
      if (!vars.length) {
        if (meta.length) return {status: 'partial', value: `mentioned in ${meta.join(', ')}`, vars};
        return {status: Object.keys(c.variables || {}).length ? 'missed' : 'unknown', value: Object.keys(c.variables || {}).length ? 'no matching variable' : 'no data dictionary', vars};
      }
      const bl = vars.some(v => v.visit === 'baseline'), fu = vars.some(v => v.visit === 'followup');
      const value = `${vars.length} var${vars.length > 1 ? 's' : ''} · ${visitSummary(vars)}`;
      const need = cr.visit;
      if (need === 'any') return {status: 'met', value, vars};
      const ok = need === 'baseline' ? bl : need === 'followup' ? fu : bl && fu;
      return {status: ok ? 'met' : 'partial', value, vars};
    }
    case 'age': {
      const r = parseAgeRange(c.age_group_inclusion);
      if (!r || (r.min === undefined && r.max === undefined)) return {status: 'unknown', value: 'age not reported'};
      const lo = r.min ?? 0, hi = r.max ?? 120;
      const wantLo = cr.min ?? 0, wantHi = cr.max ?? 120;
      const value = `${r.min !== undefined ? Math.round(r.min) : '…'}–${r.max !== undefined ? Math.round(r.max) : '…'} y`;
      if (hi < wantLo || lo > wantHi) return {status: 'missed', value};
      if (lo >= wantLo && hi <= wantHi) return {status: 'met', value};
      return {status: 'partial', value: value + ' (overlaps)'};
    }
    case 'country': {
      const loc = String(c.population_location || '');
      if (!loc.trim()) return {status: 'unknown', value: 'location not reported'};
      const sp = spaced(loc), cp = compact(loc);
      return {status: cr.terms.some(t => termIn(sp, cp, t)) ? 'met' : 'missed', value: loc.length > 40 ? loc.slice(0, 38) + '…' : loc};
    }
    case 'text': {
      const meta = metaHits(c, cr.terms);
      const vars = matchingVars(c, cr.terms);
      if (meta.length || vars.length) {
        return {status: 'met', value: [meta.length ? meta.join(', ') : '', vars.length ? `${vars.length} variable${vars.length > 1 ? 's' : ''}` : ''].filter(Boolean).join(' + '), vars};
      }
      return {status: 'missed', value: 'not mentioned'};
    }
    case 'resource': {
      const ok = cr.what === 'eda' ? !!c.eda_version : cr.what === 'sample' ? !!c.shuffled_sample_generated_at : !!c.has_longitudinal;
      const label = cr.what === 'eda' ? (c.eda_version ? `profiling ${c.eda_version}` : 'no profiling') : cr.what === 'sample' ? (ok ? 'sample on file' : 'no sample') : (ok ? 'longitudinal analysis' : 'none');
      return {status: ok ? 'met' : 'missed', value: label};
    }
  }
}

const STATUS_WEIGHT: Record<Status, number> = {met: 1, partial: 0.5, unknown: 0.25, missed: 0};

export function evaluateAll(cohorts: Record<string, Cohort>, criteria: Criterion[]): CohortResult[] {
  return Object.entries(cohorts).map(([id, cohort]) => {
    const evals: Record<string, Evaluation> = {};
    let num = 0, den = 0;
    const requiredMissed: string[] = [];
    for (const cr of criteria) {
      const e = evaluate(cohort, cr);
      evals[cr.id] = e;
      const w = cr.required ? 2 : 1;
      num += STATUS_WEIGHT[e.status] * w; den += w;
      if (cr.required && e.status !== 'met') requiredMissed.push(cr.id);
    }
    const score = den ? num / den : 0;
    const group: CohortResult['group'] = !criteria.length || requiredMissed.length === 0 ? 'match' : requiredMissed.length === 1 ? 'near' : 'rest';
    return {id, cohort, evals, score, requiredMissed, group};
  }).sort((a, b) => b.score - a.score || (participants(b.cohort) || 0) - (participants(a.cohort) || 0));
}

// ------------------------------------------------------------- descriptions

export const KIND_LABEL: Record<CriterionKind, string> = {
  design: 'Design', size: 'Participants', period: 'Study period', morbidity: 'Morbidity', variable: 'Measure',
  age: 'Age', country: 'Country', text: 'Keyword', resource: 'Resource',
};
const VISIT_LABEL: Record<VisitReq, string> = {any: '', baseline: 'at baseline', followup: 'at follow-up', both: 'baseline + follow-up'};
export const VISIT_SHORT: Record<VisitReq, string> = {any: 'any visit', baseline: 'BL', followup: 'FU', both: 'BL+FU'};

export function describe(cr: Criterion): string {
  switch (cr.kind) {
    case 'design': return cr.values.map(v => DESIGN_LABEL[v]).join(' or ') || 'Any design';
    case 'size': return cr.min !== undefined && cr.max !== undefined ? `n ${fmtInt(cr.min)}–${fmtInt(cr.max)}` : cr.min !== undefined ? `n ≥ ${fmtInt(cr.min)}` : cr.max !== undefined ? `n ≤ ${fmtInt(cr.max)}` : 'Any size';
    case 'period': return cr.from !== undefined && cr.to !== undefined ? `${cr.from}–${cr.to}` : cr.from !== undefined ? `Started ${cr.from} or later` : cr.to !== undefined ? `Ended by ${cr.to}` : 'Any period';
    case 'morbidity': return cr.label;
    case 'variable': return `${cr.label}${cr.visit !== 'any' ? ' ' + VISIT_LABEL[cr.visit] : ''}`;
    case 'age': return cr.min !== undefined && cr.max !== undefined ? `Aged ${cr.min}–${cr.max}` : cr.min !== undefined ? `Aged ${cr.min}+` : cr.max !== undefined ? `Aged ≤ ${cr.max}` : 'Any age';
    case 'country': return cr.label;
    case 'text': return `“${cr.label}”`;
    case 'resource': return cr.what === 'eda' ? 'Variable profiling available' : cr.what === 'sample' ? 'Shuffled sample available' : 'Longitudinal analysis available';
  }
}

/** Short label for narrow places (matrix column headers). */
export function shortLabel(cr: Criterion): string {
  switch (cr.kind) {
    case 'design': return cr.values.map(v => v === 'rct' ? 'RCT' : v === 'observational' ? 'Obs.' : 'Other').join('/');
    case 'size': return describe(cr);
    case 'period': return cr.from !== undefined && cr.to !== undefined ? `${cr.from}–${cr.to}` : cr.from !== undefined ? `≥ ${cr.from}` : cr.to !== undefined ? `≤ ${cr.to}` : 'Period';
    case 'variable': return cr.label;
    case 'resource': return cr.what === 'eda' ? 'Profiling' : cr.what === 'sample' ? 'Sample' : 'Longit.';
    default: return describe(cr).replace(/[“”]/g, '');
  }
}

/** What a near-miss cohort lacks, in words ("n = 622", "LVEF only at baseline"). */
export function missReason(cr: Criterion, e: Evaluation): string {
  if (e.status === 'unknown') return `${KIND_LABEL[cr.kind].toLowerCase()} not reported`;
  if (cr.kind === 'variable') {
    if (!e.vars?.length) return e.status === 'partial' ? `${cr.label} ${e.value}` : `no ${cr.label} variable`;
    const bl = e.vars.some(v => v.visit === 'baseline'), fu = e.vars.some(v => v.visit === 'followup');
    return `${cr.label} ${bl && !fu ? 'only at baseline' : fu && !bl ? 'only at follow-up' : 'visits unspecified'}`;
  }
  if (cr.kind === 'period') return `runs ${e.value}`;
  return e.value;
}

// ---------------------------------------------------------- vocabularies

interface Lexeme { label: string; re: RegExp; terms: string[]; codes?: string[]; }

export const MEASURES: Lexeme[] = [
  {label: 'LVEF', re: /\b(lvef|lv ?ef|ejection fraction|ef)\b/g, terms: ['lvef', 'ejection fraction', 'lv ef', 'ef']},
  {label: 'NT-proBNP', re: /\bnt[- ]?pro[- ]?bnp\b|\bntprobnp\b|\bnt[- ]?bnp\b/g, terms: ['nt-probnp', 'ntprobnp', 'nt-pro-bnp', 'nt-bnp', 'ntbnp']},
  {label: 'BNP', re: /(?<!pro[- ]?)(?<!nt[- ]?)\bbnp\b|natriuretic peptide/g, terms: ['bnp', 'natriuretic peptide', 'brain natriuretic']},
  {label: 'eGFR', re: /\be?gfr\b|glomerular filtration|kidney function|renal function/g, terms: ['egfr', 'gfr', 'glomerular filtration', 'ckd-epi', 'mdrd']},
  {label: 'Creatinine', re: /\bcreatinine\b/g, terms: ['creatinine', 'kreatinin']},
  {label: 'HbA1c', re: /\bhba1c\b|\ba1c\b|glycated h/g, terms: ['hba1c', 'a1c', 'glycated', 'glycosylated']},
  {label: 'Glucose', re: /\bglucose\b/g, terms: ['glucose']},
  {label: 'LDL cholesterol', re: /\bldl\b/g, terms: ['ldl']},
  {label: 'HDL cholesterol', re: /\bhdl\b/g, terms: ['hdl']},
  {label: 'Cholesterol', re: /(?<!(ldl|hdl) )\bcholesterol\b|\blipids?\b/g, terms: ['cholesterol']},
  {label: 'Triglycerides', re: /\btriglycerides?\b/g, terms: ['triglyceride']},
  {label: 'Blood pressure', re: /\bblood pressure\b|\bsystolic\b|\bdiastolic\b|\bsbp\b|\bdbp\b/g, terms: ['blood pressure', 'systolic', 'diastolic', 'sbp', 'dbp']},
  {label: 'Heart rate', re: /\bheart rate\b|\bpulse\b/g, terms: ['heart rate', 'pulse']},
  {label: 'BMI', re: /\bbmi\b|body mass/g, terms: ['bmi', 'body mass']},
  {label: 'Weight', re: /\bweight\b/g, terms: ['weight', 'gewicht']},
  {label: 'Troponin', re: /\btroponin\b|\bhs-?tn[ti]\b/g, terms: ['troponin', 'tnt', 'tni']},
  {label: 'Haemoglobin', re: /\bha?emoglobin\b|\bhgb\b|\bhb\b/g, terms: ['hemoglobin', 'haemoglobin', 'hb', 'hgb']},
  {label: 'Potassium', re: /\bpotassium\b/g, terms: ['potassium', 'kalium']},
  {label: 'Sodium', re: /\bsodium\b/g, terms: ['sodium', 'natrium']},
  {label: 'NYHA class', re: /\bnyha\b/g, terms: ['nyha']},
  {label: 'Quality of life', re: /\bkccq\b|quality of life|\bqol\b|\beq-?5d\b|\bmlhfq\b/g, terms: ['kccq', 'quality of life', 'qol', 'eq5d', 'mlhfq', 'minnesota']},
  {label: '6-minute walk', re: /\b6 ?-?min(ute)? walk|six.minute walk|\b6mwt?\b/g, terms: ['6mwt', '6 minute walk', 'six minute walk', 'walk test', '6mw']},
  {label: 'ECG', re: /\becg\b|\bekg\b|electrocardiogra/g, terms: ['ecg', 'ekg', 'electrocardiogram', 'qrs']},
  {label: 'Echocardiography', re: /\becho(cardiograph\w*)?\b/g, terms: ['echo', 'echocardiography', 'lvedd', 'lvesd', 'e/e']},
  {label: 'Smoking', re: /\bsmok\w*/g, terms: ['smoking', 'smoker', 'tobacco']},
  {label: 'Mortality', re: /\bmortality\b|\bdeath\b|\bsurvival\b|\bvital status\b/g, terms: ['death', 'mortality', 'died', 'vital status', 'survival']},
  {label: 'Hospitalisation', re: /\bhospitali[sz]\w*|\breadmission\w*/g, terms: ['hospitalization', 'hospitalisation', 'hospital admission', 'readmission']},
  {label: 'Beta blocker', re: /\bbeta.?block\w*|bisoprolol|metoprolol|carvedilol|nebivolol/g, terms: ['beta blocker', 'beta blocking', 'betablocker', 'bisoprolol', 'metoprolol', 'carvedilol', 'nebivolol']},
  {label: 'ACE inhibitor', re: /\bace.?inhib\w*|\bacei\b|ramipril|enalapril|lisinopril|perindopril/g, terms: ['ace inhibitor', 'acei', 'ramipril', 'enalapril', 'lisinopril', 'perindopril']},
  {label: 'ARB', re: /\barbs?\b|\w+sartan\b|angiotensin receptor/g, terms: ['arb', 'sartan', 'angiotensin receptor', 'losartan', 'valsartan', 'candesartan']},
  {label: 'ARNI', re: /\barni\b|sacubitril|entresto/g, terms: ['arni', 'sacubitril', 'entresto']},
  {label: 'MRA', re: /\bmras?\b|spironolactone|eplerenone|mineralocorticoid/g, terms: ['mra', 'spironolactone', 'eplerenone', 'mineralocorticoid', 'aldosterone antagonist']},
  {label: 'SGLT2 inhibitor', re: /\bsglt-?2\w*|\w+gliflozin\b/g, terms: ['sglt2', 'sglt-2', 'gliflozin', 'empagliflozin', 'dapagliflozin']},
  {label: 'Diuretic', re: /\bdiuretics?\b|furosemide|torasemide|bumetanide|thiazide/g, terms: ['diuretic', 'furosemide', 'torasemide', 'bumetanide', 'thiazide']},
  {label: 'Statin', re: /\bstatins?\b|atorvastatin|simvastatin|rosuvastatin/g, terms: ['statin', 'atorvastatin', 'simvastatin', 'rosuvastatin', 'pravastatin']},
  {label: 'Anticoagulant', re: /\banticoag\w*|warfarin|apixaban|rivaroxaban|edoxaban|dabigatran|\bdoacs?\b|\bnoacs?\b/g, terms: ['anticoagulant', 'warfarin', 'apixaban', 'rivaroxaban', 'edoxaban', 'dabigatran', 'doac', 'noac']},
  {label: 'Insulin', re: /\binsulin\b/g, terms: ['insulin']},
  {label: 'Metformin', re: /\bmetformin\b/g, terms: ['metformin']},
];

export const MORBIDITIES: Lexeme[] = [
  {label: 'Heart failure', re: /\bheart[- ]failure\b|\bhfref\b|\bhfpef\b|\bhfmref\b|\bchf\b|\bhf\b/g, terms: ['heart failure', 'cardiac failure', 'chf', 'hfref', 'hfpef'], codes: ['I50', 'I11.0', 'I13.0']},
  {label: 'Atrial fibrillation', re: /\batrial fibrillation\b|\bafib\b|\baf\b/g, terms: ['atrial fibrillation', 'afib'], codes: ['I48']},
  {label: 'Hypertension', re: /\bhypertension\b|\bhypertensive\b/g, terms: ['hypertension', 'hypertensive'], codes: ['I10', 'I11', 'I12', 'I13', 'I15']},
  {label: 'Type 2 diabetes', re: /\btype 2 diabetes\b|\bt2dm?\b/g, terms: ['type 2 diabetes', 't2dm', 't2d'], codes: ['E11']},
  {label: 'Type 1 diabetes', re: /\btype 1 diabetes\b|\bt1dm?\b/g, terms: ['type 1 diabetes', 't1dm', 't1d'], codes: ['E10']},
  {label: 'Diabetes', re: /(?<!type [12] )\bdiabet\w*/g, terms: ['diabetes', 'diabetic'], codes: ['E10', 'E11', 'E13', 'E14']},
  {label: 'Chronic kidney disease', re: /\bchronic kidney\b|\bckd\b|\bkidney disease\b|\brenal (failure|disease)\b|\bdialysis\b/g, terms: ['chronic kidney', 'ckd', 'renal', 'dialysis'], codes: ['N18', 'N19', 'Z99.2']},
  {label: 'Myocardial infarction', re: /\bmyocardial infarction\b|\bheart attack\b|\bstemi\b|\bnstemi\b|\bacs\b|\bmi\b/g, terms: ['myocardial infarction', 'stemi', 'acute coronary'], codes: ['I21', 'I22', 'I25.2']},
  {label: 'Coronary artery disease', re: /\bcoronary\b|\bcad\b|\bisch(a)?emic heart\b|\bangina\b/g, terms: ['coronary', 'ischemic heart', 'ischaemic heart', 'angina', 'atherosclerotic heart'], codes: ['I20', 'I21', 'I22', 'I23', 'I24', 'I25']},
  {label: 'Stroke', re: /\bstrokes?\b|\bcerebrovascular\b|\btia\b/g, terms: ['stroke', 'cerebrovascular', 'cerebral infarction'], codes: ['I6', 'G45']},
  {label: 'Peripheral artery disease', re: /\bperipheral (arter\w*|vascular)\b|\bpad\b/g, terms: ['peripheral arter', 'peripheral vascular'], codes: ['I70', 'I73']},
  {label: 'Obesity', re: /\bobes\w*/g, terms: ['obesity', 'obese'], codes: ['E66']},
  {label: 'COPD', re: /\bcopd\b|chronic obstructive/g, terms: ['copd', 'chronic obstructive'], codes: ['J44']},
  {label: 'Cardiovascular disease', re: /\bcardiovascular diseases?\b|\bcvd\b/g, terms: ['cardiovascular'], codes: ['I']},
];

export const COUNTRIES: [string, RegExp, string[]][] = [
  ['Netherlands', /\bnetherlands\b|\bdutch\b|\bholland\b/g, ['netherlands', 'dutch', 'holland', 'maastricht', 'rotterdam', 'leiden', 'groningen']],
  ['Germany', /\bgermany\b|\bgerman\b/g, ['germany', 'german', 'aachen', 'berlin']],
  ['Belgium', /\bbelgium\b|\bbelgian\b/g, ['belgium', 'belgian']],
  ['Italy', /\bitaly\b|\bitalian\b/g, ['italy', 'italian']],
  ['France', /\bfrance\b|\bfrench\b/g, ['france', 'french']],
  ['Switzerland', /\bswitzerland\b|\bswiss\b/g, ['switzerland', 'switserland', 'swiss']],
  ['United Kingdom', /\bunited kingdom\b|\buk\b|\bbritish\b|\bengland\b|\bscotland\b/g, ['united kingdom', 'uk', 'british', 'england', 'scotland', 'belfast']],
  ['Finland', /\bfinland\b|\bfinnish\b/g, ['finland', 'finnish']],
  ['Sweden', /\bsweden\b|\bswedish\b/g, ['sweden', 'swedish']],
  ['Denmark', /\bdenmark\b|\bdanish\b/g, ['denmark', 'danish']],
  ['Norway', /\bnorway\b|\bnorwegian\b/g, ['norway', 'norwegian']],
  ['Spain', /\bspain\b|\bspanish\b/g, ['spain', 'spanish']],
  ['Poland', /\bpoland\b|\bpolish\b/g, ['poland', 'polish']],
  ['Greece', /\bgreece\b|\bgreek\b/g, ['greece', 'greek']],
  ['Austria', /\baustria\b|\baustrian\b/g, ['austria', 'austrian']],
  ['United States', /\bunited states\b|\busa\b|\bamerican\b/g, ['united states', 'usa', 'america']],
  ['Bangladesh', /\bbangladesh\w*/g, ['bangladesh']],
  ['Multinational', /\bmultinational\b|\bmulti-?country\b|\binternational\b/g, ['multinational', 'countries', 'international']],
];

// --------------------------------------------------------------- parse

export interface Span { start: number; end: number; critId: string; kind: CriterionKind; }
export interface ParseResult { criteria: Criterion[]; spans: Span[]; leftovers: string[]; }

const STOP = new Set('a an and or the of in on at to with without for from by be is are was were that which who whose have has having had measured measure measurement measurements available data study studies cohort cohorts patient patients participant participants people subjects individuals both well as also any all some where i we need want looking find show me list give least more than over above under below between baseline follow up followup visit visits years year aged age older younger only plus including include includes design designs use uses using used taking take takes treated receiving received who having those these such like e.g. i.e'.split(' '));

const num = (s: string) => {
  const t = s.toLowerCase().replace(/,/g, '').trim();
  const k = t.endsWith('k');
  const n = parseFloat(t.replace(/k$/, ''));
  return Number.isFinite(n) ? Math.round(k ? n * 1000 : n) : NaN;
};

/** Turn a request like "RCTs or observational heart-failure cohorts, n > 1000,
 * with LVEF and NT-proBNP at baseline and follow-up, eGFR available, from 2010
 * or later" into criteria. Deterministic, client-side, and forgiving: what it
 * does not recognise comes back as leftover words the UI can offer as keywords. */
export function parseQuery(text: string): ParseResult {
  const src = text.toLowerCase();
  const taken: [number, number][] = [];
  const spans: Span[] = [];
  const crits: Criterion[] = [];
  const free = (s: number, e: number) => !taken.some(([a, b]) => s < b && e > a);
  const take = (s: number, e: number) => taken.push([s, e]);

  const each = (re: RegExp, fn: (m: RegExpExecArray) => void) => {
    const r = new RegExp(re.source, re.flags.includes('g') ? re.flags : re.flags + 'g');
    let m: RegExpExecArray | null;
    while ((m = r.exec(src))) { if (m[0].length === 0) { r.lastIndex++; continue; } fn(m); }
  };

  // Quoted phrases are keywords, verbatim.
  each(/"([^"]{2,})"|“([^”]{2,})”/g, m => {
    const phrase = (m[1] || m[2]).trim();
    const id = `text:${phrase}`;
    crits.push({id, required: true, kind: 'text', label: phrase, terms: [phrase]});
    spans.push({start: m.index, end: m.index + m[0].length, critId: id, kind: 'text'});
    take(m.index, m.index + m[0].length);
  });

  // Size
  const size: {min?: number; max?: number; spans: [number, number][]} = {spans: []};
  const people = '(?:participants|patients|subjects|people|individuals|persons|cases)';
  each(new RegExp(`\\bn\\s*(>=|≥|>|=>|=)\\s*([\\d.,]+k?)`, 'g'), m => {
    const v = num(m[2]); if (isNaN(v)) return;
    if (m[1] === '=') { size.min = v; size.max = v; } else size.min = v;
    size.spans.push([m.index, m.index + m[0].length]);
  });
  each(new RegExp(`\\bn\\s*(<=|≤|<)\\s*([\\d.,]+k?)`, 'g'), m => {
    const v = num(m[2]); if (isNaN(v)) return; size.max = m[1] === '<' ? v - 1 : v; size.spans.push([m.index, m.index + m[0].length]);
  });
  each(new RegExp(`(more than|over|above|at least|minimum of|min\\.?|>=|≥|>)\\s*([\\d.,]+k?)\\s*(${people})?`, 'g'), m => {
    const v = num(m[2]); if (isNaN(v)) return;
    if (!m[3] && v >= 1900 && v <= 2100) return; // a year
    if (!m[3] && v < 100 && /age/.test(src.slice(Math.max(0, m.index - 12), m.index))) return;
    if (!free(m.index, m.index + m[0].length) || size.spans.some(([a, b]) => m.index < b && m.index + m[0].length > a)) return;
    size.min = v;
    size.spans.push([m.index, m.index + m[0].length]);
  });
  each(new RegExp(`(fewer than|less than|under|below|at most|<=|≤|<)\\s*([\\d.,]+k?)\\s*(${people})`, 'g'), m => {
    const v = num(m[2]); if (isNaN(v)) return; size.max = v; size.spans.push([m.index, m.index + m[0].length]);
  });
  each(/\b(large|big)\s+(cohorts?|studies|trials?)\b/g, m => { if (size.min === undefined) { size.min = 1000; size.spans.push([m.index, m.index + m[1].length]); } });
  if (size.spans.length) {
    const id = 'size';
    crits.push({id, required: true, kind: 'size', min: size.min, max: size.max});
    size.spans.forEach(([s, e]) => { if (free(s, e)) { spans.push({start: s, end: e, critId: id, kind: 'size'}); take(s, e); } });
  }

  // Age
  const age: {min?: number; max?: number; spans: [number, number][]} = {spans: []};
  each(/\b(aged|age[sd]?)\s*(between\s*)?(\d{2})\s*(-|–|to|and)\s*(\d{2})/g, m => { age.min = +m[3]; age.max = +m[5]; age.spans.push([m.index, m.index + m[0].length]); });
  each(/\b(aged|age)\s*(>=|≥|>|over|above|at least)?\s*(\d{2})\s*(\+|or older|and older|years and older|years or older)?/g, m => {
    if (!free(m.index, m.index + m[0].length) || age.spans.some(([a, b]) => m.index < b && m.index + m[0].length > a)) return;
    if (!m[2] && !m[4]) return;
    age.min = +m[3]; age.spans.push([m.index, m.index + m[0].length]);
  });
  each(/\b(aged|age)\s*(<=|≤|<|under|below|up to)\s*(\d{2})/g, m => { age.max = +m[3]; age.spans.push([m.index, m.index + m[0].length]); });
  each(/\b(elderly|older adults|older patients)\b/g, m => { age.min = 65; age.spans.push([m.index, m.index + m[0].length]); });
  if (age.spans.length) {
    const id = 'age';
    crits.push({id, required: true, kind: 'age', min: age.min, max: age.max});
    age.spans.forEach(([s, e]) => { if (free(s, e)) { spans.push({start: s, end: e, critId: id, kind: 'age'}); take(s, e); } });
  }

  // Period
  const per: {from?: number; to?: number; spans: [number, number][]} = {spans: []};
  each(/\bbetween\s*((?:19|20)\d{2})\s*(and|-|–|to)\s*((?:19|20)\d{2})|\b((?:19|20)\d{2})\s*(-|–|to)\s*((?:19|20)\d{2})\b/g, m => {
    per.from = +(m[1] || m[4]); per.to = +(m[3] || m[6]); per.spans.push([m.index, m.index + m[0].length]);
  });
  each(/\b(from|since|after|starting(?: in)?|started(?: in| after)?|>=|≥|>)\s*((?:19|20)\d{2})\b(\s*(or later|onwards|and later|or after|and after|or more recent|\+))?/g, m => {
    if (!free(m.index, m.index + m[0].length) || per.spans.some(([a, b]) => m.index < b && m.index + m[0].length > a)) return;
    per.from = +m[2] + (m[1] === 'after' || m[1] === '>' ? 1 : 0); per.spans.push([m.index, m.index + m[0].length]);
  });
  each(/\b((?:19|20)\d{2})\s*(or later|onwards|and later|\+|or after|or newer|and after|or more recent)/g, m => {
    if (per.spans.some(([a, b]) => m.index < b && m.index + m[0].length > a)) return;
    per.from = +m[1]; per.spans.push([m.index, m.index + m[0].length]);
  });
  each(/\b(before|until|up to|prior to|by|ended by|<=|≤|<)\s*((?:19|20)\d{2})\b/g, m => {
    if (per.spans.some(([a, b]) => m.index < b && m.index + m[0].length > a)) return;
    per.to = +m[2] - (m[1] === 'before' || m[1] === 'prior to' || m[1] === '<' ? 1 : 0); per.spans.push([m.index, m.index + m[0].length]);
  });
  each(/\b(recent|modern)\s+(cohorts?|studies|trials?)\b/g, m => { if (per.from === undefined) { per.from = 2010; per.spans.push([m.index, m.index + m[1].length]); } });
  if (per.spans.length) {
    const id = 'period';
    crits.push({id, required: true, kind: 'period', from: per.from, to: per.to});
    per.spans.forEach(([s, e]) => { if (free(s, e)) { spans.push({start: s, end: e, critId: id, kind: 'period'}); take(s, e); } });
  }

  // Resources (before measures so "longitudinal analysis" is not a visit hint)
  const RES: [ResourceKey, RegExp][] = [
    ['sample', /\b(shuffled|synthetic) samples?\b/g],
    ['eda', /\b(variable profiling|profiled|summary statistics|eda)\b/g],
    ['longitudinal', /\blongitudinal analys[ie]s\b/g],
  ];
  for (const [what, re] of RES) {
    each(re, m => {
      if (!free(m.index, m.index + m[0].length)) return;
      const id = `resource:${what}`;
      if (!crits.some(c => c.id === id)) crits.push({id, required: true, kind: 'resource', what});
      spans.push({start: m.index, end: m.index + m[0].length, critId: id, kind: 'resource'}); take(m.index, m.index + m[0].length);
    });
  }

  // Design
  const designs: DesignKey[] = [];
  const dspans: [number, number][] = [];
  each(/\brcts?\b|\brandomi[sz]ed( controlled)?( trials?)?\b|\b(clinical )?trials?\b/g, m => { if (free(m.index, m.index + m[0].length)) { if (!designs.includes('rct')) designs.push('rct'); dspans.push([m.index, m.index + m[0].length]); } });
  each(/\bobservational\b|\bregistr(y|ies)\b|\bcohort stud(y|ies)\b|\bpopulation[- ]based\b|\bretrospective\b|\bprospective cohorts?\b/g, m => { if (free(m.index, m.index + m[0].length)) { if (!designs.includes('observational')) designs.push('observational'); dspans.push([m.index, m.index + m[0].length]); } });
  if (designs.length) {
    crits.push({id: 'design', required: true, kind: 'design', values: designs});
    dspans.forEach(([s, e]) => { spans.push({start: s, end: e, critId: 'design', kind: 'design'}); take(s, e); });
  }

  // Clauses, for visit qualifiers and OR-grouping.
  const clauses: [number, number][] = [];
  { let s = 0; const r = /[,;]|\.\s|\bwhere\b|\bwhich\b/g; let m: RegExpExecArray | null;
    while ((m = r.exec(src))) { clauses.push([s, m.index]); s = m.index + m[0].length; } clauses.push([s, src.length]); }
  const clauseOf = (i: number) => clauses.find(([a, b]) => i >= a && i <= b) || [0, src.length];
  const visitIn = (a: number, b: number): {v: VisitReq; span?: [number, number]} => {
    const seg = src.slice(a, b);
    const both = seg.match(/baseline\s*(and|&|\+|as well as|plus)\s*(at\s*)?(follow[- ]?ups?|fu\b|later|subsequent)|\b(repeated(ly)?|serial(ly)?|longitudinal(ly)?|over time|at multiple (visits|time ?points)|several visits|before and after)\b/);
    if (both) return {v: 'both', span: [a + (both.index || 0), a + (both.index || 0) + both[0].length]};
    const bl = seg.match(/\b(at baseline|baseline|at inclusion|at enrol(l)?ment)\b/);
    const fu = seg.match(/\b(at follow[- ]?ups?|follow[- ]?ups?|at \d+ (months|years))\b/);
    if (bl && !fu) return {v: 'baseline', span: [a + (bl.index || 0), a + (bl.index || 0) + bl[0].length]};
    if (fu && !bl) return {v: 'followup', span: [a + (fu.index || 0), a + (fu.index || 0) + fu[0].length]};
    return {v: 'any'};
  };

  // Morbidities and measures: lexicon hits, merged when joined by "or" / "/".
  const lexHits = (lex: Lexeme[], kind: 'morbidity' | 'variable') => {
    const hits: {lx: Lexeme; s: number; e: number}[] = [];
    // A measure also takes in the words that only say what kind of thing it is
    // or how it is used ("SGLT2 inhibitor use", "NT-proBNP levels", "statin therapy").
    const TAIL = /^[\s-]*(?:(?:inhibitors?|blockers?|blocking agents?|antagonists?|agonists?|agents?|therapy|therapies|treatment|medications?|drugs?|use|users?|intake|levels?|values?|concentrations?|measurements?|tests?|scores?)\b[\s-]*)+/;
    lex.forEach(lx => each(lx.re, m => {
      const s = m.index;
      let e = m.index + m[0].length;
      if (kind === 'variable') { const t = src.slice(e).match(TAIL); if (t) e += t[0].replace(/[\s-]+$/, '').length; }
      if (free(s, e) && !hits.some(h => s < h.e && e > h.s)) hits.push({lx, s, e});
    }));
    hits.sort((a, b) => a.s - b.s);
    const groups: typeof hits[] = [];
    hits.forEach(h => {
      const last = groups[groups.length - 1];
      const prev = last?.[last.length - 1];
      if (prev && /^\s*(or|\/|either)\s*$/.test(src.slice(prev.e, h.s))) last.push(h);
      else groups.push([h]);
    });
    groups.forEach(g => {
      const labels = Array.from(new Set(g.map(h => h.lx.label)));
      const id = `${kind}:${labels.join('|').toLowerCase()}`;
      if (crits.some(c => c.id === id)) { g.forEach(h => { spans.push({start: h.s, end: h.e, critId: id, kind}); take(h.s, h.e); }); return; }
      const terms = Array.from(new Set(g.flatMap(h => h.lx.terms)));
      if (kind === 'morbidity') {
        const codes = Array.from(new Set(g.flatMap(h => h.lx.codes || [])));
        crits.push({id, required: true, kind, label: labels.join(' or '), terms, codes});
      } else {
        const [a, b] = clauseOf(g[0].s);
        const vq = visitIn(a, b);
        crits.push({id, required: true, kind, label: labels.join(' or '), terms, visit: vq.v});
        if (vq.span && free(vq.span[0], vq.span[1])) { spans.push({start: vq.span[0], end: vq.span[1], critId: id, kind: 'variable'}); take(vq.span[0], vq.span[1]); }
      }
      g.forEach(h => { spans.push({start: h.s, end: h.e, critId: id, kind}); take(h.s, h.e); });
    });
  };
  lexHits(MEASURES, 'variable');
  lexHits(MORBIDITIES, 'morbidity');

  // Countries
  const cHits: [string, string[], number, number][] = [];
  COUNTRIES.forEach(([label, re, terms]) => each(re, m => { if (free(m.index, m.index + m[0].length)) cHits.push([label, terms, m.index, m.index + m[0].length]); }));
  if (cHits.length) {
    const labels = Array.from(new Set(cHits.map(h => h[0])));
    const id = `country:${labels.join('|').toLowerCase()}`;
    crits.push({id, required: true, kind: 'country', label: labels.join(' or '), terms: Array.from(new Set(cHits.flatMap(h => h[1])))});
    cHits.forEach(([, , s, e]) => { spans.push({start: s, end: e, critId: id, kind: 'country'}); take(s, e); });
  }

  // Leftover content words
  const leftovers: string[] = [];
  each(/[a-z][a-z0-9\-]{2,}/g, m => {
    if (!free(m.index, m.index + m[0].length)) return;
    const w = m[0].replace(/-+$/, '');
    if (STOP.has(w) || w.length < 3) return;
    if (!leftovers.includes(w)) leftovers.push(w);
  });

  spans.sort((a, b) => a.start - b.start);
  const firstAt = (id: string) => spans.find(sp => sp.critId === id)?.start ?? 1e9;
  crits.sort((a, b) => firstAt(a.id) - firstAt(b.id));
  return {criteria: crits, spans, leftovers};
}

// ----------------------------------------------------------- concept catalog

export interface ConceptEntry { label: string; terms: string[]; cohorts: number; vars: number; }

/** The measured concepts across all cohorts (OMOP concept name, else the
 * variable label), with how many cohorts have each: the vocabulary for
 * "add a measure" pickers. Scales to ~8k variables (one pass). */
export function conceptCatalog(cohorts: Record<string, Cohort>): ConceptEntry[] {
  const map = new Map<string, {label: string; cohorts: Set<string>; vars: number}>();
  for (const [id, c] of Object.entries(cohorts)) {
    for (const [name, v] of Object.entries(c.variables || {})) {
      const label = (v.concept_name || v.mapped_label || '').trim();
      if (!label) continue;
      const key = label.toLowerCase();
      const e = map.get(key) || {label, cohorts: new Set<string>(), vars: 0};
      e.cohorts.add(id); e.vars++;
      map.set(key, e);
      void name;
    }
  }
  return Array.from(map.values())
    .map(e => ({label: e.label, terms: [e.label], cohorts: e.cohorts.size, vars: e.vars}))
    .sort((a, b) => b.cohorts - a.cohorts || b.vars - a.vars);
}

let uid = 0;
export const newId = (kind: string) => `${kind}:manual-${++uid}-${Date.now() % 100000}`;

export const EXAMPLE_QUERIES = [
  'RCTs or observational heart-failure cohorts, n > 1000, with LVEF and NT-proBNP measured at baseline and follow-up, eGFR available, from 2010 or later',
  'Type 2 diabetes cohorts with HbA1c and SGLT2 inhibitor use, aged 65+',
  'Atrial fibrillation patients with anticoagulant and echo at baseline, Netherlands or Belgium',
  'Observational studies with troponin and mortality, at least 5000 participants, variable profiling',
];
