// Concept-hierarchy matching (backend /api/concept-expansion): a term matches a
// variable whose OMOP concept, or a broader concept above it (after the
// ATC ↔ RxNorm ↔ SNOMED equivalences), has the term in its name or synonyms —
// "beta blocker" finds a variable mapped to metoprolol through ATC C07A
// "Beta blocking agents". Each hit says which concept it matched through.

import {Cohort} from '@/types';
import {apiUrl} from '@/utils';
import {visitOf} from './criteria';
import {DomainKey, PhraseHit, domainKeyOf} from './phrases';

export interface HierHit { var_name: string; via_id: number; via_name: string; via_vocabulary: string; via_code: string; depth: number; }
export interface HierResult { concepts: {id: number; name: string; vocabulary: string; code: string}[]; too_broad: boolean; hits: Record<string, HierHit[]>; }
export type HierMap = Record<string, HierResult>;

const EMPTY: HierResult = {concepts: [], too_broad: false, hits: {}};

/** Expansions for the terms; null when the server has no OMOP graph. Terms the
 * server skips (too short) come back empty, so they are not asked again. */
export async function fetchHierarchy(terms: string[]): Promise<HierMap | null> {
  const out: HierMap = {};
  for (let i = 0; i < terms.length; i += 12) {
    const chunk = terms.slice(i, i + 12);
    const res = await fetch(`${apiUrl}/api/concept-expansion`, {
      method: 'POST', credentials: 'include', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({terms: chunk}),
    });
    if (!res.ok) throw new Error(`Concept expansion failed (${res.status})`);
    const j = await res.json();
    if (!j.available) return null;
    chunk.forEach(t => { out[t] = j.results?.[t] || EMPTY; });
  }
  return out;
}

const titleCase = (s: string) => s.replace(/\b([a-z])/g, m => m.toUpperCase());

/** The cohort's variables the hierarchy matches for these terms. */
export function hierarchyHits(h: HierMap | null | undefined, c: Cohort, terms: string[], domain: DomainKey | null, ai = false): PhraseHit[] {
  if (!h) return [];
  const out: PhraseHit[] = [];
  terms.forEach(t => {
    (h[t]?.hits?.[c.cohort_id] || []).forEach(x => {
      const v = c.variables?.[x.var_name];
      if (!v || out.some(o => o.name === x.var_name)) return;
      if (domain && domainKeyOf(v.omop_domain) !== domain) return;
      const via = `${titleCase(x.via_name)}${x.via_vocabulary ? ` (${x.via_vocabulary}${x.via_code ? ` ${x.via_code}` : ''})` : ''}`;
      out.push({
        name: x.var_name, label: v.var_label || x.var_name, phrase: t, visitLabel: visitOf(v).label, domain: v.omop_domain,
        ai, how: ai ? 'ai' : x.depth === 0 ? 'concept' : 'hierarchy',
        why: x.depth === 0 ? `mapped to the concept ${titleCase(x.via_name)}` : `its concept is a kind of ${via}, ${x.depth} level${x.depth === 1 ? '' : 's'} up the OMOP hierarchy`,
      });
    });
  });
  return out;
}
