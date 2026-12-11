// Evaluation behind the sentence-search prototype (/cohorts-new): the criteria
// (sentence lines or criteria read from free text), how each cohort fares on
// each, the bands the cards are grouped in, and the per-cohort upper bound of
// participants with every selected variable.
//
// A criterion's status for a cohort:
//   met     — found deterministically: label phrase, the variable's own concept,
//             a broader concept in the OMOP hierarchy, or the study metadata;
//   ai      — found only through iCARE-AI (a related term it proposed, or its
//             catalogue search): shown apart, never passed off as "met";
//   partial — "all of these" with only some, or a measure without the visits asked for;
//   missed  — with a reason: no dictionary, not collected, possibly unmapped,
//             not reported in the metadata, or a different value.

import {Cohort} from '@/types';
import {Icd10Tree, cohortIcd10Entries, cohortMatchesIcd10} from '@/components/Icd10FilterTree';
import {
  COUNTRIES, Criterion, CriterionKind, DESIGN_LABEL, DesignKey, Evaluation, KIND_LABEL, ParseResult,
  compact, describe, designOf, evaluate, matchingVars, participants, termIn, yearOf,
} from './criteria';
import {DomainKey, PhraseHit, conceptName, isConcept, phraseHits, termHits} from './phrases';
import {AiResult, extraTerms, overlap, serverHits} from './aiExpand';
import {HierMap, hierarchyHits} from './hierarchy';

// ------------------------------------------------------------ criteria lines

export type LineType = 'icd' | 'drug' | 'measurement' | 'condition' | 'observation' | 'design' | 'size' | 'period' | 'country' | 'keyword';
export interface Line { id: string; type: LineType; values: string[]; mode: 'any' | 'all'; }

export const LINE: Record<LineType, {first: string; next: string; blank: string; menu: string; short: string; single?: boolean}> = {
  icd: {first: 'focused on', next: 'focused on', blank: 'any condition', menu: 'Study focus (ICD-10)', short: 'Focus'},
  drug: {first: 'with medication', next: 'with medication', blank: 'any medication', menu: 'Medication', short: 'Medication'},
  measurement: {first: 'that measures', next: 'that also measures', blank: 'anything', menu: 'Measurement', short: 'Measures'},
  condition: {first: 'that records the condition', next: 'that records the condition', blank: 'any condition', menu: 'Recorded condition (variables)', short: 'Condition'},
  observation: {first: 'that records', next: 'that also records', blank: 'any observation', menu: 'Observation (e.g. smoking, NYHA)', short: 'Records'},
  design: {first: 'designed as', next: 'designed as', blank: 'any design', menu: 'Study design', short: 'Design'},
  size: {first: 'with at least', next: 'with at least', blank: 'any number of', menu: 'Number of participants', short: 'Size', single: true},
  period: {first: 'that started in or after', next: 'that started in or after', blank: 'any year', menu: 'Study start', short: 'Start', single: true},
  country: {first: 'based in', next: 'based in', blank: 'any country', menu: 'Country', short: 'Country'},
  keyword: {first: 'mentioning', next: 'mentioning', blank: 'a word or phrase', menu: 'Keyword anywhere', short: 'Keyword'},
};
export const CLOUD: Partial<Record<LineType, DomainKey>> = {drug: 'drug', measurement: 'measurement', condition: 'condition', observation: 'observation'};
export const SIZE_OPTIONS = ['100', '500', '1000', '2000', '5000', '10000', '50000'];
export const YEAR_OPTIONS = ['1990', '2000', '2005', '2010', '2015', '2018', '2020'];

let lineSeq = 0;
export const newLine = (type: LineType): Line => ({id: `l${++lineSeq}`, type, values: [], mode: 'any'});
export const fmt = (n: number) => n.toLocaleString('en-GB');
export const valueLabel = (v: string) => (isConcept(v) ? conceptName(v) : v);

export const countriesOf = (c: Cohort): string[] => {
  const loc = String(c.population_location || '');
  if (!loc.trim()) return [];
  const sp = ' ' + loc.toLowerCase().replace(/[^a-z0-9]+/g, ' ') + ' ', cp = compact(loc);
  return COUNTRIES.filter(([, , terms]) => terms.some(t => termIn(sp, cp, t))).map(([label]) => label);
};

export const META: [keyof Cohort, string][] = [
  ['study_design', 'Study design'], ['study_type', 'Study type'], ['morbidity', 'Morbidity'], ['study_participants', 'Participants'],
  ['study_population', 'Population'], ['population_location', 'Location'], ['study_start', 'Start'], ['study_end', 'End'],
  ['study_ongoing', 'Ongoing'], ['age_group_inclusion', 'Age'], ['sex_inclusion', 'Sex'], ['study_objective', 'Objective'],
  ['primary_outcome_spec', 'Primary outcome'], ['secondary_outcome_spec', 'Secondary outcome'], ['interventions', 'Interventions'],
  ['comparator', 'Comparator'], ['health_status_inclusion', 'Inclusion: health status'], ['clinically_relevant_exposure_inclusion', 'Inclusion: exposure'],
  ['health_status_exclusion', 'Exclusion: health status'], ['clinically_relevant_exposure_exclusion', 'Exclusion: exposure'],
  ['data_collection_frequency', 'Data collection'], ['pi', 'PI'], ['data_provider', 'Data provider'],
];

// ------------------------------------------------------------- evaluation

export type Status = 'met' | 'ai' | 'partial' | 'missed';
export interface MetaHit { label: string; text: string; term?: string; }
export interface LineEval { status: Status; vars: PhraseHit[]; meta: MetaHit[]; reason?: string; }

/** One active criterion, from the sentence or read from the free text. */
export interface Active {
  id: string;
  short: string;
  text: string;
  kind?: CriterionKind | 'ai';
  aiTerms?: string[];        // iCARE-AI related terms in use (rejected ones removed)
  variableBased?: boolean;   // counts towards the participants bound
  ev: (c: Cohort) => LineEval;
}

/** What the evaluation reads besides the cohort. */
export interface Ctx { tree: Icd10Tree; ai: AiResult | null; hier: HierMap | null; }

export const isMet = (s: Status) => s === 'met' || s === 'ai';

const snippet = (text: string, term: string) => {
  const i = text.toLowerCase().indexOf(term.toLowerCase());
  if (i < 0) return text.length > 90 ? text.slice(0, 88) + '…' : text;
  const a = Math.max(0, i - 35), b = Math.min(text.length, i + term.length + 45);
  return (a > 0 ? '…' : '') + text.slice(a, b) + (b < text.length ? '…' : '');
};

const addVars = (into: PhraseHit[], more: PhraseHit[]) => more.forEach(v => { if (!into.some(x => x.name === v.name)) into.push(v); });

/** Share of the cohort's variables without a standard concept. */
export function unmappedShare(c: Cohort): number {
  const vs = Object.values(c.variables || {});
  if (!vs.length) return 0;
  return vs.filter(v => !v.omop_id && !v.concept_code && !v.concept_id).length / vs.length;
}
export const isUnmapped = (c: Cohort, name: string) => { const v = c.variables?.[name]; return !!v && !v.omop_id && !v.concept_code && !v.concept_id; };

/** Why a variable criterion found nothing in this cohort. */
function variableMissWhy(c: Cohort): string {
  const n = Object.keys(c.variables || {}).length;
  if (!n) return 'No data dictionary uploaded';
  const pct = Math.round(unmappedShare(c) * 100);
  return pct >= 20
    ? `Not found. ${pct}% of its variables have no standard concept, so it may be recorded under another name`
    : 'Not collected (not in the data dictionary)';
}

/** Metadata snippets and variables mentioning any of the terms. */
function keywordEval(c: Cohort, terms: string[]): {hits: Set<string>; vars: PhraseHit[]; meta: MetaHit[]} {
  const hits = new Set<string>(), vars: PhraseHit[] = [], meta: MetaHit[] = [];
  terms.forEach(term => {
    let found = false;
    META.forEach(([f, label]) => {
      const t = c[f];
      if (typeof t === 'string' && t.toLowerCase().includes(term.toLowerCase())) { found = true; if (!meta.some(m => m.label === label)) meta.push({label, text: snippet(t, term), term}); }
    });
    const vs = matchingVars(c, [term]).map(v => ({name: v.name, label: v.label, phrase: term, visitLabel: v.visitLabel, domain: v.domain, how: 'label' as const}));
    if (vs.length) found = true;
    addVars(vars, vs);
    if (found) hits.add(term);
  });
  return {hits, vars, meta};
}

export function evalLine(c: Cohort, line: Line, ctx: Ctx, aiTerms: string[]): LineEval {
  const {tree, ai, hier} = ctx;
  let vars: PhraseHit[] = [];
  const meta: MetaHit[] = [];
  const hits = new Set<string>();
  const domain = CLOUD[line.type];
  let reason: string | undefined;
  if (domain) {
    line.values.forEach(p => {
      const h = [...phraseHits(c, domain, p), ...hierarchyHits(hier, c, [valueLabel(p)], domain)];
      if (h.length) { hits.add(p); addVars(vars, h); }
    });
    reason = variableMissWhy(c);
  } else if (line.type === 'icd') {
    const entries = cohortIcd10Entries(c);
    line.values.forEach(key => {
      if (!cohortMatchesIcd10(c, new Set([key]), tree)) return;
      hits.add(key);
      entries.forEach(e => {
        for (let k: string | null = e.key; k; k = tree.nodes.get(k)?.parent ?? null) {
          if (k === key) { if (!meta.some(m => m.text.startsWith(e.term))) meta.push({label: 'ICD-10', text: `${e.term}${e.code ? ` (${e.code})` : ''}`}); break; }
        }
      });
    });
    reason = entries.length ? `Focused on ${Array.from(new Set(entries.map(e => e.term))).slice(0, 3).join(', ')}` : 'No ICD-10 terms reported';
  } else if (line.type === 'design') {
    const d = designOf(c);
    if (d && line.values.includes(d)) { hits.add(d); meta.push({label: 'Study design', text: c.study_design || DESIGN_LABEL[d]}); }
    reason = c.study_design ? `Designed as ${c.study_design}` : 'Design not reported';
  } else if (line.type === 'size') {
    const n = participants(c);
    if (n !== null && n >= +line.values[0]) { hits.add(line.values[0]); meta.push({label: 'Participants', text: fmt(n)}); }
    reason = n === null ? 'Number of participants not reported' : `${fmt(n)} participants`;
  } else if (line.type === 'period') {
    const y = yearOf(c.study_start);
    if (y !== null && y >= +line.values[0]) { hits.add(line.values[0]); meta.push({label: 'Study start', text: String(c.study_start)}); }
    reason = y === null ? 'Start not reported' : `Started ${c.study_start}`;
  } else if (line.type === 'country') {
    const cs = countriesOf(c);
    line.values.forEach(v => { if (cs.includes(v)) hits.add(v); });
    if (hits.size) meta.push({label: 'Location', text: String(c.population_location)});
    reason = c.population_location ? `Located in ${String(c.population_location).slice(0, 60)}` : 'Location not reported';
  } else if (line.type === 'keyword') {
    const k = keywordEval(c, line.values);
    const h = hierarchyHits(hier, c, line.values, null);
    k.hits.forEach(x => hits.add(x)); vars = k.vars; addVars(vars, h); meta.push(...k.meta);
    if (h.length) line.values.forEach(v => { if (h.some(x => x.phrase === v)) hits.add(v); });
    reason = 'Not mentioned in the metadata or the variables';
  }
  let status: Status = hits.size === 0 ? 'missed' : line.mode === 'all' && hits.size < line.values.length ? 'partial' : 'met';
  // iCARE-AI: related terms (label, concept, hierarchy) and its catalogue search.
  if (domain || line.type === 'keyword') {
    const d = domain || null;
    const extra: PhraseHit[] = [];
    aiTerms.forEach(t => { addVars(extra, termHits(c, t, d)); addVars(extra, hierarchyHits(hier, c, [t], d, true)); });
    addVars(extra, serverHits(ai, c, [...aiTerms, ...line.values.filter(v => !isConcept(v))], d));
    const fresh = extra.filter(x => !vars.some(v => v.name === x.name));
    vars = [...vars, ...fresh];
    if (status === 'missed' && fresh.length) status = 'ai';
  }
  return {status, vars, meta, reason: status === 'missed' ? reason : undefined};
}

const whichTerm = (label: string, terms: string[]) => terms.find(t => compact(label).includes(compact(t))) || terms[0] || '';
const isBaseline = (v: PhraseHit) => v.visitLabel === 'BL';
const isFollowUp = (v: PhraseHit) => /^\d+m$|^EoS$|^FU$/.test(v.visitLabel);

function toLineEval(e: Evaluation, cr: Criterion): LineEval {
  const terms = 'terms' in cr ? cr.terms : [];
  const vars: PhraseHit[] = (e.vars || []).map(v => ({name: v.name, label: v.label, phrase: whichTerm(v.label, terms), visitLabel: v.visitLabel, domain: v.domain, how: 'label' as const}));
  const meta: MetaHit[] = cr.kind === 'variable' && vars.length ? [] : [{label: KIND_LABEL[cr.kind], text: e.value}];
  return {status: e.status === 'met' ? 'met' : e.status === 'partial' ? 'partial' : 'missed', vars, meta};
}

// Terms that say nothing about what is measured: numbers, and words about age,
// people or study use. iCARE-AI sometimes returns them for a part of the request
// the parser already turned into a criterion ("aged 65+" → "age", "65").
const GENERIC = new Set(['age', 'aged', 'ages', 'year', 'years', 'old', 'older', 'elderly', 'adult', 'adults', 'patient', 'patients',
  'participant', 'participants', 'subject', 'subjects', 'people', 'person', 'persons', 'study', 'studies', 'cohort', 'cohorts',
  'trial', 'trials', 'use', 'user', 'users', 'usage', 'male', 'female', 'men', 'women', 'sex', 'gender', 'data', 'baseline', 'follow-up', 'follow up']);
export const isGenericTerm = (t: string) => { const s = t.trim().toLowerCase(); return !s || /^[\d.,<>=≥≤+\-\s%]+$/.test(s) || GENERIC.has(s); };

/** Criteria read from the free text, each widened by the iCARE-AI concept it
 * overlaps. `dropped` holds "<criterion id>|<term>" keys of AI terms not to use:
 * those the user removed and those that would change no result. */
export function textActives(parsed: ParseResult, ctx: Ctx, removed: Set<string>, dropped: Set<string>, keywords: string[]): Active[] {
  const {ai, hier} = ctx;
  const used = new Set<string>();
  const out: Active[] = [];
  const crits = parsed.criteria.filter(cr => !removed.has(cr.id));
  // AI concepts that restate a criterion the parser already has without search
  // terms (age, size, period, design…), or that hold only generic terms, add nothing.
  (ai?.concepts || []).forEach(con => {
    if (con.terms.every(isGenericTerm)) { used.add(con.name); return; }
    if (crits.some(cr => !('terms' in cr) && overlap(con, [], describe(cr)) > 0)) used.add(con.name);
  });
  crits.forEach(cr => {
    let aiTerms: string[] = [];
    if (ai && 'terms' in cr && (cr.kind === 'variable' || cr.kind === 'text' || cr.kind === 'morbidity')) {
      const own = [...cr.terms, cr.label, describe(cr)];
      ai.concepts.forEach(con => {
        if (used.has(con.name) || overlap(con, cr.terms, cr.label) <= 0) return;
        used.add(con.name);
        aiTerms.push(...extraTerms(con, [...own, ...aiTerms]).filter(t => !isGenericTerm(t)));
      });
    }
    aiTerms = aiTerms.filter(t => !dropped.has(`${cr.id}|${t}`));
    const variableBased = cr.kind === 'variable' || cr.kind === 'text';
    out.push({
      id: cr.id, short: KIND_LABEL[cr.kind], text: describe(cr), kind: cr.kind, aiTerms, variableBased: cr.kind === 'variable',
      ev: c => {
        const le = toLineEval(evaluate(c, cr), cr);
        if (variableBased && 'terms' in cr) {
          // The vocabulary: own concept and broader concepts.
          const hh = hierarchyHits(hier, c, cr.terms, null).filter(x => !le.vars.some(v => v.name === x.name));
          le.vars.push(...hh);
          if (le.status !== 'met' && le.vars.length) {
            const visit = cr.kind === 'variable' ? cr.visit : 'any';
            const bl = le.vars.some(isBaseline), fu = le.vars.some(isFollowUp);
            le.status = visit === 'any' || (visit === 'baseline' && bl) || (visit === 'followup' && fu) || (visit === 'both' && bl && fu) ? 'met' : 'partial';
          }
          if (le.vars.length) le.meta = le.meta.filter(m => m.label !== KIND_LABEL[cr.kind]);
        }
        if (aiTerms.length || ai) {
          const extra: PhraseHit[] = [];
          if (variableBased) {
            aiTerms.forEach(t => { addVars(extra, termHits(c, t, null)); addVars(extra, hierarchyHits(hier, c, [t], null, true)); });
            addVars(extra, serverHits(ai, c, ['terms' in cr ? cr.terms : [], aiTerms].flat(), null));
          }
          const fresh = extra.filter(x => !le.vars.some(v => v.name === x.name));
          le.vars.push(...fresh);
          let aiMet = fresh.length > 0;
          if (cr.kind === 'morbidity' && aiTerms.length && le.status === 'missed') aiMet = evaluate(c, {...cr, terms: aiTerms}).status === 'met';
          if (le.status === 'missed' && aiMet) le.status = 'ai';
        }
        if (le.status === 'missed') le.reason = variableBased ? variableMissWhy(c) : le.meta[0]?.text;
        return le;
      },
    });
  });
  // Concepts iCARE-AI found that the text parser did not.
  (ai?.concepts || []).filter(con => !used.has(con.name)).forEach(con => {
    const id = `ai:${con.name.toLowerCase()}`;
    const terms = con.terms.filter(t => !isGenericTerm(t) && !dropped.has(`${id}|${t}`));
    if (!terms.length) return;
    out.push({
      id, short: 'iCARE-AI', text: con.name, kind: 'ai', aiTerms: terms, variableBased: true,
      ev: c => {
        const k = keywordEval(c, terms);
        const vars = k.vars.map(v => ({...v, ai: true, how: 'ai' as const}));
        terms.forEach(t => addVars(vars, hierarchyHits(hier, c, [t], null, true)));
        addVars(vars, serverHits(ai, c, terms, null));
        const found = vars.length > 0 || k.meta.length > 0;
        return {status: found ? 'ai' : 'missed', vars, meta: k.meta, reason: found ? undefined : variableMissWhy(c)};
      },
    });
  });
  keywords.forEach(w => out.push({
    id: `kw:${w}`, short: 'Keyword', text: `“${w}”`, kind: 'text',
    ev: c => { const k = keywordEval(c, [w]); return {status: k.hits.size ? 'met' : 'missed', vars: k.vars, meta: k.meta, reason: k.hits.size ? undefined : 'Not mentioned in the metadata or the variables'}; },
  }));
  return out.filter(a => !removed.has(a.id));
}

export function lineValueText(l: Line, tree: Icd10Tree) {
  const lab = (v: string) => l.type === 'icd' ? (tree.nodes.get(v)?.label || v) : l.type === 'design' ? DESIGN_LABEL[v as DesignKey] : l.type === 'size' ? `≥ ${fmt(+v)}` : l.type === 'period' ? `≥ ${v}` : valueLabel(v);
  return l.values.map(lab).join(l.mode === 'all' ? ' + ' : ' / ');
}

/** The sentence, for iCARE-AI; empty when no criterion is one it can widen. */
export function sentenceOf(lines: Line[], tree: Icd10Tree): string {
  if (!lines.some(l => l.values.length && (CLOUD[l.type] || l.type === 'keyword'))) return '';
  return lines.filter(l => l.values.length)
    .map((l, i) => `${i === 0 ? `I am looking for a study ${LINE[l.type].first}` : LINE[l.type].next} ${lineValueText(l, tree).replace(/ \/ /g, ' or ').replace(/ \+ /g, ' and ')}${l.type === 'size' ? ' participants' : ''}`)
    .join(', ');
}

// ------------------------------------------------------------- results

export type Band = 'all' | 'full' | 'near' | 'some' | 'none';
export interface Result {
  c: Cohort;
  evals: Record<string, LineEval>;
  score: number;
  met: number;          // criteria met, incl. via iCARE-AI
  viaAi: number;        // of which only through iCARE-AI
  missing: string[];    // ids of the criteria not met
  band: Band;
}

const WEIGHT: Record<Status, number> = {met: 1, ai: 0.85, partial: 0.5, missed: 0};

export function computeResults(all: Cohort[], actives: Active[]): Result[] {
  const hasDict = (c: Cohort) => Object.keys(c.variables || {}).length > 0;
  return all.map(c => {
    const evals: Record<string, LineEval> = {};
    let score = 0;
    actives.forEach(a => { const e = a.ev(c); evals[a.id] = e; score += WEIGHT[e.status]; });
    const missing = actives.filter(a => !isMet(evals[a.id].status)).map(a => a.id);
    const viaAi = actives.filter(a => evals[a.id].status === 'ai').length;
    const band: Band = !actives.length ? 'all' : missing.length === 0 ? 'full' : missing.length === 1 ? 'near' : score > 0 ? 'some' : 'none';
    return {c, evals, score, met: actives.length - missing.length, viaAi, missing, band};
  }).sort((a, b) => b.score - a.score || a.viaAi - b.viaAi
    || Number(hasDict(b.c)) - Number(hasDict(a.c))
    || (participants(b.c) || 0) - (participants(a.c) || 0) || a.c.cohort_id.localeCompare(b.c.cohort_id));
}

export interface Bound { value: number; parts: {criterion: string; variable: string; count: number}[]; capped: boolean; }

/** At most this many participants can have every selected variable: for each
 * variable criterion, its best-recorded matching variable; the smallest of
 * those counts (and of the participants). Joint availability can be lower. */
export function participantsBound(r: Result, actives: Active[]): Bound | null {
  const parts: Bound['parts'] = [];
  actives.forEach(a => {
    if (!a.variableBased) return;
    const e = r.evals[a.id];
    if (!isMet(e.status) && e.status !== 'partial') return;
    let best: {variable: string; count: number} | null = null;
    e.vars.forEach(v => {
      const n = Number(r.c.variables?.[v.name]?.count);
      if (Number.isFinite(n) && n > 0 && (!best || n > best.count)) best = {variable: v.name, count: n};
    });
    if (best) parts.push({criterion: a.text, ...(best as {variable: string; count: number})});
  });
  if (!parts.length) return null;
  const n = participants(r.c);
  const min = Math.min(...parts.map(p => p.count));
  return {value: n !== null ? Math.min(min, n) : min, parts, capped: n !== null && n < min};
}

/** The terms worth asking the concept hierarchy about. */
export function hierarchyTerms(mode: 'criteria' | 'text', lines: Line[], parsed: ParseResult, aiTermsById: Record<string, string[]>, aiConceptTerms: string[]): string[] {
  const out = new Set<string>();
  if (mode === 'criteria') {
    lines.forEach(l => { if (CLOUD[l.type] || l.type === 'keyword') l.values.forEach(v => out.add(valueLabel(v))); });
  } else {
    parsed.criteria.forEach(cr => { if ((cr.kind === 'variable' || cr.kind === 'text') && 'terms' in cr) cr.terms.forEach(t => out.add(t)); });
    aiConceptTerms.forEach(t => out.add(t));
  }
  Object.values(aiTermsById).flat().forEach(t => out.add(t));
  return Array.from(out).filter(t => t.trim().length >= 3).sort();
}
