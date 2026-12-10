// Word clouds of the sentence-builder prototype (/cohorts-new), one per criterion
// type: medication (OMOP Drug_Exposure), measurement, condition, observation.
//
// Items, from the variables of every cohort in that domain:
//   - 1-word phrases of the labels (stop words left out);
//   - 2- and 3-word phrases of the labels in two versions: the text as is
//     (e.g. "use of statins": it may hold stop words inside, never at either end)
//     and the text with its stop words removed first (e.g. "beta blocker" from
//     "beta blocker at baseline"); a phrase made both ways is one item;
//   - the standardized concept names of the variables (OMOP / LOINC / SNOMED …).
// 2- and 3-word phrases are kept when at least two variables carry them.
// A phrase is "redundant" when a longer phrase that contains it has exactly the
// same counts (same variables, same cohorts): "c-reactive" next to "c-reactive
// protein". Admins can exclude more by hand ("admin excluded", stored on the
// server). Neither kind is shown in the clouds; /word-clouds lists them all.
// A cohort matches an item when one of its variables in the domain has the
// phrase in its label (as is, or with stop words removed) or has that concept.

import {Cohort, Variable} from '@/types';
import {apiUrl} from '@/utils';
import {matchingVars, visitOf} from './criteria';

export type DomainKey = 'drug' | 'measurement' | 'condition' | 'observation';
export const DOMAIN_KEYS: DomainKey[] = ['drug', 'measurement', 'condition', 'observation'];
export const DOMAIN_TITLE: Record<DomainKey, string> = {drug: 'Medication', measurement: 'Measurement', condition: 'Condition', observation: 'Observation'};

export function domainKeyOf(d?: string | null): DomainKey | null {
  const s = String(d || '').toLowerCase();
  if (s.startsWith('drug')) return 'drug';
  if (s.startsWith('measurement')) return 'measurement';
  if (s.startsWith('condition')) return 'condition';
  if (s.startsWith('observation') && !s.includes('period')) return 'observation';
  return null;
}

// Words that say when or how something was recorded, not what.
export const STOP_WORDS = new Set((
  'a an the and or of in on at to by for from with without per vs via as is are was were be been not no yes ' +
  'baseline visit visits month months year years week weeks day days date dates time times follow up followup fu bl ' +
  'end start study patient patients subject subjects participant participants value values result results ' +
  'measured measurement measurements measure number total type status current currently prior previous ' +
  'unknown other others any some none mg ml dl mmol umol µmol nmol pmol mol kg cm mm hg bpm min sec ' +
  'g l u iu ng pg dosage dose doses daily per_day yesno flag code category categories score level levels ' +
  'used use using taken take intake if was ever never self reported report data info information ' +
  'target achieved specific substance dosis absolute all left right mean estimated ii iii new old which what whether expressed'
).split(/\s+/));

const tokenize = (s: string): string[] =>
  s.replace(/([a-z])([A-Z])/g, '$1 $2').toLowerCase()
    .split(/[^a-z0-9äöüßéèàç\-+]+/i)
    .map(t => t.replace(/^[-+]+|[-+]+$/g, ''))
    .filter(Boolean);

const content = (t: string) => t.length >= 2 && !STOP_WORDS.has(t) && !/^[a-z]?\d+([.,]\d+)?[a-z]?$/.test(t) && !/^\d/.test(t);

export const CONCEPT_PREFIX = 'concept:';
export const isConcept = (key: string) => key.startsWith(CONCEPT_PREFIX);
export const conceptName = (key: string) => key.slice(CONCEPT_PREFIX.length);

/** The phrases of one label: 1-grams, then 2/3-grams as is and without stop words. */
function labelPhrases(label: string): Map<string, Set<'raw' | 'nostop'>> {
  const raw = tokenize(label);
  const clean = raw.filter(content);
  const out = new Map<string, Set<'raw' | 'nostop'>>();
  const add = (p: string, form: 'raw' | 'nostop') => { const s = out.get(p) || new Set(); s.add(form); out.set(p, s); };
  clean.forEach(t => add(t, 'nostop'));
  for (const n of [2, 3]) {
    for (let i = 0; i + n <= raw.length; i++) {
      const w = raw.slice(i, i + n);
      if (content(w[0]) && content(w[n - 1])) add(w.join(' '), 'raw');
    }
    for (let i = 0; i + n <= clean.length; i++) add(clean.slice(i, i + n).join(' '), 'nostop');
  }
  return out;
}

interface VarForms { name: string; v: Variable; domain: DomainKey | null; raw: string; nostop: string; concept: string; }
const cache = new WeakMap<object, VarForms[]>();

export function varForms(c: Cohort): VarForms[] {
  const vars = c.variables || {};
  const hit = cache.get(vars);
  if (hit) return hit;
  const out = Object.entries(vars).map(([name, v]) => {
    const toks = tokenize(v.var_label || name);
    return {
      name, v, domain: domainKeyOf(v.omop_domain),
      raw: ' ' + toks.join(' ') + ' ', nostop: ' ' + toks.filter(content).join(' ') + ' ',
      concept: String(v.concept_name || '').trim().toLowerCase(),
    };
  });
  cache.set(vars, out);
  return out;
}

export type PhraseStatus = 'shown' | 'redundant' | 'admin';
export interface Phrase {
  key: string;          // the phrase, or "concept:<name>"
  text: string;         // what is shown
  kind: 'word' | 'ngram' | 'concept';
  words: number;
  forms: ('raw' | 'nostop')[];
  cohorts: number;
  cohortIds: string[];
  vars: number;
  status: PhraseStatus;
  redundantOf?: string;
}

/** Every item of the domain's cloud, shown or not, most widespread first. */
export function phraseVocabulary(cohorts: Record<string, Cohort>, domain: DomainKey, adminExcluded: string[] = []): Phrase[] {
  const acc = new Map<string, {text: string; kind: Phrase['kind']; words: number; forms: Set<'raw' | 'nostop'>; cohorts: Set<string>; vars: number}>();
  for (const [id, c] of Object.entries(cohorts)) {
    for (const [name, v] of Object.entries(c.variables || {})) {
      if (domainKeyOf(v.omop_domain) !== domain) continue;
      labelPhrases(v.var_label || name).forEach((forms, p) => {
        const words = p.split(' ').length;
        const e = acc.get(p) || {text: p, kind: words === 1 ? 'word' as const : 'ngram' as const, words, forms: new Set(), cohorts: new Set<string>(), vars: 0};
        forms.forEach(f => e.forms.add(f)); e.cohorts.add(id); e.vars++;
        acc.set(p, e);
      });
      const cn = String(v.concept_name || '').trim();
      if (cn) {
        const key = CONCEPT_PREFIX + cn.toLowerCase();
        const e = acc.get(key) || {text: cn, kind: 'concept' as const, words: 0, forms: new Set(), cohorts: new Set<string>(), vars: 0};
        e.cohorts.add(id); e.vars++;
        acc.set(key, e);
      }
    }
  }
  const items: Phrase[] = Array.from(acc.entries())
    .filter(([, e]) => e.kind !== 'ngram' || e.vars >= 2)
    .map(([key, e]) => ({key, text: e.text, kind: e.kind, words: e.words, forms: Array.from(e.forms), cohorts: e.cohorts.size, cohortIds: Array.from(e.cohorts), vars: e.vars, status: 'shown' as PhraseStatus}));

  // Redundant: a longer phrase containing this one has the same counts.
  const byWords: Record<number, Phrase[]> = {1: [], 2: [], 3: []};
  items.forEach(p => { if (p.kind !== 'concept') byWords[p.words].push(p); });
  for (const n of [1, 2]) {
    const longer = byWords[n + 1];
    for (const p of byWords[n]) {
      const inner = ` ${p.key} `;
      const sup = longer.find(q => q.vars === p.vars && q.cohorts === p.cohorts && ` ${q.key} `.includes(inner));
      if (sup) { p.status = 'redundant'; p.redundantOf = sup.key; }
    }
  }
  // Point at the longest phrase of a chain (c-reactive → c-reactive protein → …).
  const index = new Map(items.map(p => [p.key, p]));
  items.forEach(p => { let q = p.redundantOf ? index.get(p.redundantOf) : undefined; while (q?.redundantOf && index.get(q.redundantOf)) q = index.get(q.redundantOf); if (q) p.redundantOf = q.key; });

  const admin = new Set(adminExcluded.map(s => s.toLowerCase()));
  items.forEach(p => { if (admin.has(p.key.toLowerCase())) p.status = 'admin'; });
  return items.sort((a, b) => b.cohorts - a.cohorts || b.vars - a.vars || a.text.localeCompare(b.text));
}

// How a variable was found: its label ('label'), its own standard concept
// ('concept'), a broader concept above it in the OMOP hierarchy ('hierarchy'),
// or iCARE-AI ('ai': a related term the AI proposed, or its catalogue search,
// incl. variables sharing a standard code). ai is true for the last kind.
// why: the provenance shown to the user (the concept it matched through…).
export type HitHow = 'label' | 'concept' | 'hierarchy' | 'ai';
export interface PhraseHit { name: string; label: string; phrase: string; visitLabel: string; domain: string; ai?: boolean; via?: string; how?: HitHow; why?: string; }

const hit = (f: VarForms, phrase: string, how: HitHow): PhraseHit =>
  ({name: f.name, label: f.v.var_label || f.name, phrase, visitLabel: visitOf(f.v).label, domain: f.v.omop_domain, how});

/** The cohort's variables in the domain that carry a cloud item. */
export function phraseHits(c: Cohort, domain: DomainKey, key: string): PhraseHit[] {
  if (isConcept(key)) {
    const name = conceptName(key);
    return varForms(c).filter(f => f.domain === domain && f.concept === name).map(f => ({...hit(f, f.v.var_label || f.name, 'concept'), why: `mapped to the concept ${f.v.concept_name}`}));
  }
  const p = ' ' + tokenize(key).join(' ') + ' ';
  return varForms(c).filter(f => f.domain === domain && (f.raw.includes(p) || f.nostop.includes(p))).map(f => hit(f, key, 'label'));
}

/** Variables matching a free term (AI expansions, keywords): label, concept or
 * mapped label, separators ignored; optionally only in one domain. */
export function termHits(c: Cohort, term: string, domain?: DomainKey | null): PhraseHit[] {
  return matchingVars(c, [term])
    .filter(v => !domain || domainKeyOf(v.domain) === domain)
    .map(v => ({name: v.name, label: v.label, phrase: term, visitLabel: v.visitLabel, domain: v.domain, ai: true, how: 'ai' as HitHow}));
}

// ----------------------------------------------------- admin exclusions

export type Exclusions = Record<DomainKey, string[]>;
export const NO_EXCLUSIONS: Exclusions = {drug: [], measurement: [], condition: [], observation: []};

export async function fetchExclusions(): Promise<Exclusions> {
  try {
    const res = await fetch(`${apiUrl}/api/word-cloud-exclusions`, {credentials: 'include'});
    if (!res.ok) return NO_EXCLUSIONS;
    const j = await res.json();
    return {...NO_EXCLUSIONS, ...(j.admin_excluded || {})};
  } catch {
    return NO_EXCLUSIONS;
  }
}

export async function setExclusion(domain: DomainKey, phrase: string, excluded: boolean): Promise<Exclusions> {
  const res = await fetch(`${apiUrl}/api/word-cloud-exclusions`, {
    method: 'POST', credentials: 'include', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({domain, phrase, excluded}),
  });
  if (!res.ok) throw new Error(res.status === 403 ? 'Only admins can change the exclusions.' : `Saving failed (${res.status})`);
  const j = await res.json();
  return {...NO_EXCLUSIONS, ...(j.admin_excluded || {})};
}
