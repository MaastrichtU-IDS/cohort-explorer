// Phrase vocabularies for the sentence-builder prototype (/cohorts-v5): the
// one- and two-word phrases of the variable labels of every cohort, per OMOP
// domain (medication = Drug_Exposure, measurement, condition, observation),
// with how many cohorts and variables carry each. A cohort matches a phrase
// when one of its variables in that domain has it in its label or concept name.

import {Cohort, Variable} from '@/types';
import {visitOf} from './criteria';

export type DomainKey = 'drug' | 'measurement' | 'condition' | 'observation';

export function domainKeyOf(d?: string | null): DomainKey | null {
  const s = String(d || '').toLowerCase();
  if (s.startsWith('drug')) return 'drug';
  if (s.startsWith('measurement')) return 'measurement';
  if (s.startsWith('condition')) return 'condition';
  if (s.startsWith('observation') && !s.includes('period')) return 'observation';
  return null;
}

// Words that say when or how something was recorded, not what: never offered
// as a phrase on their own, and they break two-word phrases.
const STOP = new Set((
  'a an the and or of in on at to by for from with without per vs via as is are was were be been not no yes ' +
  'baseline visit visits month months year years week weeks day days date dates time times follow up followup fu bl ' +
  'end start study patient patients subject subjects participant participants value values result results ' +
  'measured measurement measurements measure number total type status current currently prior previous ' +
  'unknown other others any some none mg ml dl mmol umol µmol nmol pmol mol kg cm mm hg bpm min sec ' +
  'g l u iu ng pg dosage dose doses daily per_day yesno flag code category categories score level levels ' +
  'used use using taken take intake if was ever never self reported report data info information ' +
  'target achieved specific substance dosis absolute all left right mean estimated ii iii new old'
).split(/\s+/));

const tokenize = (s: string): string[] =>
  s.toLowerCase()
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .split(/[^a-z0-9äöüßéèàç\-+]+/i)
    .map(t => t.replace(/^[-+]+|[-+]+$/g, ''))
    .filter(Boolean);

const keep = (t: string) => t.length >= 2 && !STOP.has(t) && !/^[a-z]?\d+([.,]\d+)?[a-z]?$/.test(t) && !/^\d/.test(t);

interface VarTokens { name: string; v: Variable; domain: DomainKey | null; hay: string; }
const cache = new WeakMap<object, VarTokens[]>();

/** Per variable: its domain and its label + concept name as one token string
 * (" systolic blood pressure | blood pressure systolic "). */
export function varTokens(c: Cohort): VarTokens[] {
  const vars = c.variables || {};
  const hit = cache.get(vars);
  if (hit) return hit;
  const out = Object.entries(vars).map(([name, v]) => {
    const parts = [v.var_label || name, v.concept_name || '', v.mapped_label || ''].filter(Boolean).map(p => tokenize(p).join(' '));
    return {name, v, domain: domainKeyOf(v.omop_domain), hay: ' ' + parts.join(' | ') + ' '};
  });
  cache.set(vars, out);
  return out;
}

export interface Phrase { text: string; cohorts: number; vars: number; words: 1 | 2; }

/** One- and two-word phrases of the labels of every variable in the domain. */
export function phraseVocabulary(cohorts: Record<string, Cohort>, domain: DomainKey): Phrase[] {
  const map = new Map<string, {cohorts: Set<string>; vars: number; words: 1 | 2}>();
  const add = (p: string, id: string, words: 1 | 2) => {
    const e = map.get(p) || {cohorts: new Set<string>(), vars: 0, words};
    e.cohorts.add(id); e.vars++; map.set(p, e);
  };
  for (const [id, c] of Object.entries(cohorts)) {
    for (const [name, v] of Object.entries(c.variables || {})) {
      if (domainKeyOf(v.omop_domain) !== domain) continue;
      const toks = tokenize(v.var_label || name);
      const seen = new Set<string>();
      toks.forEach((t, i) => {
        if (keep(t) && !seen.has(t)) { seen.add(t); add(t, id, 1); }
        const n = toks[i + 1];
        if (n && keep(t) && keep(n)) { const b = `${t} ${n}`; if (!seen.has(b)) { seen.add(b); add(b, id, 2); } }
      });
    }
  }
  return Array.from(map.entries())
    // two-word phrases only when they recur, so the cloud is not one entry per label
    .filter(([, e]) => e.words === 1 || e.vars >= 2)
    .map(([text, e]) => ({text, cohorts: e.cohorts.size, vars: e.vars, words: e.words}))
    .sort((a, b) => b.cohorts - a.cohorts || b.vars - a.vars || a.text.localeCompare(b.text));
}

export interface PhraseHit { name: string; label: string; phrase: string; visitLabel: string; domain: string; }

/** The cohort's variables in the domain whose label or concept has the phrase. */
export function phraseHits(c: Cohort, domain: DomainKey, phrase: string): PhraseHit[] {
  const p = ' ' + tokenize(phrase).join(' ') + ' ';
  return varTokens(c)
    .filter(t => t.domain === domain && t.hay.includes(p))
    .map(t => ({name: t.name, label: t.v.var_label || t.name, phrase, visitLabel: visitOf(t.v).label, domain: t.v.omop_domain}));
}
