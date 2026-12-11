// iCARE-AI query expansion for the sentence-builder prototype (/cohorts-new),
// through the existing planning endpoint /api/chat/plan-search: the model
// groups the request into concepts, each with related terms (synonyms,
// abbreviations, drug class members), and the server runs every term through
// the catalogue search, which also pulls in variables that share a standard code
// with a text match (e.g. a beta-blocker variable via its ATC code).

import {Cohort} from '@/types';
import {planSearchWithRetry, SearchVariable} from '@/components/ai/chatClient';
import {compact, visitOf} from './criteria';
import {DomainKey, PhraseHit, domainKeyOf} from './phrases';

export interface AiConcept { name: string; terms: string[]; }
export interface AiResult {
  question: string;
  concepts: AiConcept[];
  // term (lowercased) → cohort id → the variables the server search found
  server: Map<string, Map<string, SearchVariable[]>>;
}

export async function runAi(question: string): Promise<AiResult> {
  const res = await planSearchWithRetry(question, [], []);
  const server = new Map<string, Map<string, SearchVariable[]>>();
  (res.searches || []).forEach(run => {
    const m = new Map<string, SearchVariable[]>();
    (run.cohorts || []).forEach(c => m.set(c.cohort_id, c.variables || []));
    server.set(run.term.toLowerCase(), m);
  });
  const concepts = (res.concepts || []).map(c => ({name: c.name || c.terms[0], terms: c.terms})).filter(c => c.terms.length);
  if (!concepts.length && res.terms?.length) concepts.push({name: res.terms[0], terms: res.terms});
  return {question, concepts, server};
}

/** The variables the server search found for these terms in this cohort. */
export function serverHits(ai: AiResult | null | undefined, c: Cohort, terms: string[], domain?: DomainKey | null): PhraseHit[] {
  if (!ai) return [];
  const out: PhraseHit[] = [];
  terms.forEach(t => {
    (ai.server.get(t.toLowerCase())?.get(c.cohort_id) || []).forEach(v => {
      if (domain && domainKeyOf(v.omop_domain) !== domain) return;
      if (out.some(o => o.name === v.var_name)) return;
      const full = c.variables?.[v.var_name];
      out.push({
        name: v.var_name, label: v.var_label || full?.var_label || v.var_name, phrase: t,
        visitLabel: full ? visitOf(full).label : '', domain: v.omop_domain || full?.omop_domain || '',
        ai: true, via: v.via_code ? (v.matched_code || 'a shared standard code') : undefined, how: 'ai',
        why: v.via_code ? `shares the standard code ${v.matched_code || ''} with a match of iCARE-AI's search for “${t}”` : `found by iCARE-AI's catalogue search for “${t}”`,
      });
    });
  });
  return out;
}

const words = (s: string) => s.toLowerCase().split(/[^a-z0-9]+/).filter(w => w.length >= 3);

/** How much a concept and a set of values overlap (shared words or terms). */
export function overlap(concept: AiConcept, values: string[], label = ''): number {
  const cw = new Set([concept.name, ...concept.terms].flatMap(words));
  const cc = new Set([concept.name, ...concept.terms].map(compact));
  let n = 0;
  [...values, label].filter(Boolean).forEach(v => {
    if (cc.has(compact(v))) n += 3;
    words(v).forEach(w => { if (cw.has(w)) n++; });
  });
  return n;
}

/** The concept terms not already among the values. */
export const extraTerms = (concept: AiConcept, values: string[]) => {
  const have = new Set(values.map(compact));
  return concept.terms.filter(t => !have.has(compact(t)));
};

/** Two AI answers as one: concepts (by name) and catalogue-search hits. */
export function mergeAi(a: AiResult | null, b: AiResult | null): AiResult | null {
  if (!a) return b;
  if (!b) return a;
  const names = new Set(a.concepts.map(c => c.name.toLowerCase()));
  const server = new Map(a.server);
  b.server.forEach((v, k) => { if (!server.has(k)) server.set(k, v); });
  return {question: a.question, concepts: [...a.concepts, ...b.concepts.filter(c => !names.has(c.name.toLowerCase()))], server};
}
