// Word clouds of the explore page (/cohorts-new), one per criterion type:
// medication (OMOP Drug_Exposure) and recorded data (every other variable:
// measurements, conditions, observations, procedures, devices, and variables
// without an OMOP domain). Studies do not file their variables in the OMOP
// domains consistently ("heart failure" is a condition in one, an observation in
// another), so these are one cloud; each item says which domains it comes from.
//
// Items, from the variables of every cohort in that domain:
//   - 1-word phrases of the labels (stop words left out);
//   - 2- and 3-word phrases of the labels in two versions: the text as is
//     (e.g. "use of statins": it may hold stop words inside, never at either end)
//     and the text with its stop words removed first (e.g. "beta blocker" from
//     "beta blocker at baseline");
//   - the same phrases of the variables' value names (the labels of their
//     categories, e.g. "never smoker");
//   - the standardized concept names of the variables and of their values.
// The ways one term is written are one item (fold.ts): case, accents,
// punctuation, hyphens and plurals do not count ("ACE-Inhibitors", "ace
// inhibitor", "ACE INHIBITORS" are one item), and a concept name joins the label
// phrases written the same way. An item is shown as its standardized concept name
// when one of its forms is one (in its most common casing, when the concept is
// written in capitals), otherwise as the form most studies write. Every form is
// listed with its counts.
// 2- and 3-word phrases are kept when at least two variables carry them.
// A phrase is "redundant" when a longer phrase that contains it has exactly the
// same counts (same variables, same cohorts): "reactive protein" next to
// "C-reactive protein". Admins can exclude more by hand ("admin excluded") and
// merge items that mean the same ("ACEi" into "ACE inhibitors"), both stored on
// the server. Excluded and redundant items are not shown in the clouds;
// /word-clouds lists them all, and suggests merges: items whose variables are
// mostly mapped to the same standard concept.
// A cohort matches an item when one of its variables in the domain has the item
// (or an item merged into it) in its label or in a value name, as is or with
// stop words removed, or has it as its concept or the concept of one of its values.

import {Cohort, Variable} from '@/types';
import {apiUrl} from '@/utils';
import {matchingVars, visitOf} from './criteria';
import {Tok, cleanSurface, containsKey, foldKey, foldWords, wordTokens} from './fold';

export type DomainKey = 'drug' | 'records';
export const DOMAIN_KEYS: DomainKey[] = ['drug', 'records'];
export const DOMAIN_TITLE: Record<DomainKey, string> = {drug: 'Medication', records: 'Recorded data'};

export function domainKeyOf(d?: string | null): DomainKey {
  return String(d || '').toLowerCase().startsWith('drug') ? 'drug' : 'records';
}

/** The OMOP domain of a recorded variable, as the cloud's buttons group them. */
export type SubDomain = 'Measurement' | 'Condition' | 'Observation' | 'Other';
export const SUB_DOMAINS: SubDomain[] = ['Measurement', 'Condition', 'Observation', 'Other'];
export function subDomainOf(d?: string | null): SubDomain {
  const s = String(d || '').toLowerCase();
  if (s.startsWith('measurement')) return 'Measurement';
  if (s.startsWith('condition')) return 'Condition';
  if (s.startsWith('observation') && !s.includes('period')) return 'Observation';
  return 'Other';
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


// Words that say how much or whether, not what: left out of value names
// ("Yes", "Moderate", "less than"), whose items would match half the variables.
const VALUE_STOP = new Set((
  'yes no none unknown other others missing not applicable done mild mildly moderate moderately severe severely ' +
  'slight slightly less more than quite very much little few many normal abnormal present absent positive negative ' +
  'high low medium increased decreased reduced elevated never ever current currently former always often sometimes ' +
  'rarely daily weekly monthly true false male female man woman men women grade class stage level category ' +
  'unchanged improved worsened stable same better worse partly partially fully completely good poor fair excellent extremely trivial'
).split(/\s+/));
const valueContent = (t: Tok) => content(t) && !VALUE_STOP.has(t.w) && !VALUE_STOP.has(t.text.toLowerCase());

const content = (t: Tok) => t.w.length >= 2 && !STOP_WORDS.has(t.w) && !STOP_WORDS.has(t.text.toLowerCase())
  && !/^[a-z]?\d+[a-z]?$/.test(t.w) && !/^\d/.test(t.w);

/** Former cloud keys of concept names ("concept:<name>"): values still read. */
export const valueText = (v: string) => v.replace(/^concept:/i, '');

// Where a form of an item comes from.
export type PhraseSource = 'label' | 'value' | 'concept' | 'valueConcept';
export const SOURCE_TEXT: Record<PhraseSource, string> = {
  label: 'variable labels', value: 'value names', concept: 'standardized concepts', valueConcept: 'standardized concepts of values',
};

interface Found { key: string; text: string; words: string[]; form?: 'raw' | 'nostop'; source: PhraseSource; concept: boolean; }

/** The phrases of a label or value name: 1-grams, then 2/3-grams as is and
 * without stop words, each with its text as written. */
function textPhrases(label: string, source: 'label' | 'value', put: (f: Found) => void) {
  const toks = wordTokens(label);
  const ok = source === 'value' ? valueContent : content;
  const clean = toks.filter(ok);
  clean.forEach(t => put({key: t.w, text: t.text, words: [t.w], form: 'nostop', source, concept: false}));
  for (const n of [2, 3]) {
    for (let i = 0; i + n <= toks.length; i++) {
      const w = toks.slice(i, i + n);
      if (ok(w[0]) && ok(w[n - 1])) put({key: w.map(t => t.w).join(''), text: balance(cleanSurface(label.slice(w[0].start, w[n - 1].end))), words: w.map(t => t.w), form: 'raw', source, concept: false});
    }
    for (let i = 0; i + n <= clean.length; i++) {
      const w = clean.slice(i, i + n);
      put({key: w.map(t => t.w).join(''), text: w.map(t => t.text).join(' '), words: w.map(t => t.w), form: 'nostop', source, concept: false});
    }
  }
}

function conceptPhrase(name: string | null | undefined, source: 'concept' | 'valueConcept', put: (f: Found) => void) {
  const text = cleanSurface(String(name || ''));
  const toks = wordTokens(text);
  // A value's concept says something only when one of its words does ("Yes", "Moderate" do not).
  if (source === 'valueConcept' && !toks.some(valueContent)) return;
  if (toks.length) put({key: toks.map(t => t.w).join(''), text, words: toks.map(t => t.w), source, concept: true});
}

/** A cut-out phrase without brackets left open or closed alone: "adverse
 * events(AEs" → "adverse events AEs". */
function balance(s: string): string {
  const pairs: Record<string, string> = {')': '(', ']': '[', '}': '{'};
  const chars = s.split('');
  const open: number[] = [];
  chars.forEach((ch, i) => {
    if ('([{'.includes(ch)) open.push(i);
    else if (pairs[ch]) { if (open.length && chars[open[open.length - 1]] === pairs[ch]) open.pop(); else chars[i] = ' '; }
  });
  open.forEach(i => { chars[i] = ' '; });
  return chars.join('').replace(/\s+/g, ' ').replace(/\s+([-/,:;])/g, '$1').trim();
}

/** Every phrase and concept of one variable, once per key, with one written
 * form of its labels (a label's before a value name's, as is before stop words
 * removed) and its concept name. */
interface VarPhrase { key: string; label?: Found; concept?: Found; forms: Set<'raw' | 'nostop'>; sources: Set<PhraseSource>; }
function variablePhrases(name: string, v: Variable): Iterable<VarPhrase> {
  const by = new Map<string, VarPhrase>();
  const put = (f: Found) => {
    const e = by.get(f.key) || {key: f.key, forms: new Set(), sources: new Set()};
    if (f.form) e.forms.add(f.form);
    e.sources.add(f.source);
    if (f.concept) { if (!e.concept) e.concept = f; }
    else if (!e.label || (e.label.source === 'value' && f.source === 'label') || (e.label.source === f.source && e.label.form === 'nostop' && f.form === 'raw')) e.label = f;
    by.set(f.key, e);
  };
  textPhrases(v.var_label || name, 'label', put);
  conceptPhrase(v.concept_name, 'concept', put);
  (v.categories || []).forEach(cat => {
    if (cat.label && cat.label !== cat.value) textPhrases(cat.label, 'value', put);
    conceptPhrase(cat.mapped_label, 'valueConcept', put);
  });
  return by.values();
}

interface CatForms { label: string; raw: string[]; nostop: string[]; concept: string; conceptName: string; }
interface VarForms { name: string; v: Variable; domain: DomainKey | null; raw: string[]; nostop: string[]; concept: string; cats: CatForms[]; }
const cache = new WeakMap<object, VarForms[]>();

const wordsOf = (s: string) => { const t = wordTokens(s); return {raw: t.map(x => x.w), nostop: t.filter(content).map(x => x.w)}; };

export function varForms(c: Cohort): VarForms[] {
  const vars = c.variables || {};
  const hit = cache.get(vars);
  if (hit) return hit;
  const out = Object.entries(vars).map(([name, v]) => ({
    name, v, domain: domainKeyOf(v.omop_domain),
    ...wordsOf(v.var_label || name),
    concept: foldKey(String(v.concept_name || '')),
    cats: (v.categories || []).map(cat => ({
      label: cat.label || cat.value, ...wordsOf(cat.label && cat.label !== cat.value ? cat.label : ''),
      concept: foldKey(String(cat.mapped_label || '')), conceptName: String(cat.mapped_label || ''),
    })),
  }));
  cache.set(vars, out);
  return out;
}

export type PhraseStatus = 'shown' | 'redundant' | 'admin';
export interface Variant { text: string; concept: boolean; cohorts: number; vars: number; }
export interface Phrase {
  key: string;          // the folded form (fold.ts): one key for every way it is written
  text: string;         // what is shown
  kind: 'word' | 'ngram' | 'concept';  // 'concept': one of its forms is a standardized concept name
  words: number;
  tokens: string[];     // folded words of what is shown
  forms: ('raw' | 'nostop')[];
  sources: PhraseSource[];
  cohorts: number;
  cohortIds: string[];
  vars: number;
  status: PhraseStatus;
  redundantOf?: string;
  variants: Variant[];  // every way it is written, most widespread first
  merged: {key: string; text: string}[];  // items an admin merged into it
  topConcept?: {id: string; name: string; share: number};  // the concept most of its variables are mapped to
  subDomains: Partial<Record<SubDomain, number>>;  // its variables per OMOP domain (recorded data)
}

const isCaps = (t: string) => t === t.toUpperCase() && /\p{Lu}{3}/u.test(t);

/** "ACE INHIBITORS" → "ACE inhibitors", "AGENTS ACTING ON THE RENIN-ANGIOTENSIN
 * SYSTEM" → "Agents acting on the renin-angiotensin system": short words stay
 * capitals (they are mostly abbreviations), unless they are stop words. */
function sentenceCase(t: string): string {
  const out = t.replace(/\p{L}+/gu, w => (w.length <= 4 && !STOP_WORDS.has(w.toLowerCase()) ? w : w.toLowerCase()));
  return out.replace(/\p{L}/u, ch => ch.toUpperCase());
}

/** What an item shows. Its standardized concept name if one of its forms is one,
 * else the spelling most studies use (ignoring case), in each case written in
 * its most common casing (sentence case when it only occurs in capitals). */
function displayOf(vs: Variant[]): string {
  const casing = (lc: string, fallback: string) => {
    const best = vs.filter(v => v.text.toLowerCase() === lc && !isCaps(v.text))[0];
    return best ? best.text : isCaps(fallback) ? sentenceCase(fallback) : fallback;
  };
  const concept = vs.find(v => v.concept);
  if (concept) return isCaps(concept.text) ? casing(concept.text.toLowerCase(), concept.text) : concept.text;
  const spellings = new Map<string, number>();
  vs.forEach(v => { const lc = v.text.toLowerCase(); spellings.set(lc, (spellings.get(lc) || 0) + v.cohorts * 1000 + v.vars); });
  const lc = Array.from(spellings.entries()).sort((a, b) => b[1] - a[1])[0][0];
  return casing(lc, vs.find(v => v.text.toLowerCase() === lc)!.text);
}

type VariantAcc = Map<string, {concept: boolean; cohorts: Set<string>; vars: number}>;
const variantsOf = (m: VariantAcc): Variant[] => Array.from(m.entries())
  .map(([k, va]) => ({text: k.split('\u0000')[1], concept: va.concept, cohorts: va.cohorts.size, vars: va.vars}))
  .sort((a, b) => b.cohorts - a.cohorts || b.vars - a.vars || a.text.localeCompare(b.text));

// ----------------------------------------------------- admin merges (registry)

export type Merges = Record<DomainKey, Record<string, string>>;
export const NO_MERGES: Merges = {drug: {}, records: {}};
let MERGES: Merges = NO_MERGES;

/** The item a key was merged into (following merges of merges). */
export function rootKey(domain: DomainKey, key: string, merges: Record<string, string> = MERGES[domain]): string {
  const seen = new Set<string>();
  let k = key;
  while (merges[k] && !seen.has(k)) { seen.add(k); k = merges[k]; }
  return k;
}
/** The key's item and every key merged into it. */
export function groupKeys(domain: DomainKey, key: string): string[] {
  const m = MERGES[domain] || {};
  const r = rootKey(domain, key, m);
  return [r, ...Object.keys(m).filter(f => f !== r && rootKey(domain, f, m) === r)];
}

/** Every item of the domain's cloud, shown or not, most widespread first. */
export function phraseVocabulary(cohorts: Record<string, Cohort>, domain: DomainKey, adminExcluded: string[] = [], merges: Record<string, string> = MERGES[domain] || {}): Phrase[] {
  interface Acc { varIds: Set<string>; cohorts: Set<string>; variants: Map<string, {concept: boolean; cohorts: Set<string>; vars: number}>; forms: Set<'raw' | 'nostop'>; sources: Set<PhraseSource>; concepts: Map<string, {name: string; n: number}>; merged: {key: string; text: string}[]; subs: Map<string, SubDomain>; }
  const acc = new Map<string, Acc>();
  for (const [id, c] of Object.entries(cohorts)) {
    for (const [name, v] of Object.entries(c.variables || {})) {
      if (domainKeyOf(v.omop_domain) !== domain) continue;
      const vid = `${id}\u0000${name}`;
      const cid = String(v.concept_id || v.omop_id || '').trim();
      const sub = subDomainOf(v.omop_domain);
      for (const f of Array.from(variablePhrases(name, v))) {
        const e = acc.get(f.key) || {varIds: new Set(), cohorts: new Set(), variants: new Map(), forms: new Set(), sources: new Set(), concepts: new Map(), merged: [], subs: new Map()};
        e.varIds.add(vid); e.cohorts.add(id); e.subs.set(vid, sub);
        f.forms.forEach(x => e.forms.add(x)); f.sources.forEach(x => e.sources.add(x));
        [f.label, f.concept].forEach(x => {
          if (!x) return;
          const vk = `${x.concept ? 'c' : 'l'}\u0000${x.text}`;
          const va = e.variants.get(vk) || {concept: x.concept, cohorts: new Set<string>(), vars: 0};
          va.cohorts.add(id); va.vars++;
          e.variants.set(vk, va);
        });
        if (cid && (f.sources.has('label') || f.sources.has('concept'))) { const k = e.concepts.get(cid) || {name: String(v.concept_name || cid), n: 0}; k.n++; e.concepts.set(cid, k); }
        acc.set(f.key, e);
      }
    }
  }
  // Admin merges: the variables of an item go to the one it was merged into.
  Object.keys(merges).forEach(from => {
    const to = rootKey(domain, from, merges);
    const a = acc.get(from), b = acc.get(to);
    if (!a || !b || a === b) return;
    a.varIds.forEach(x => b.varIds.add(x)); a.cohorts.forEach(x => b.cohorts.add(x)); a.subs.forEach((v, k) => b.subs.set(k, v));
    a.forms.forEach(x => b.forms.add(x)); a.sources.forEach(x => b.sources.add(x));
    a.variants.forEach((va, k) => {
      const vb = b.variants.get(k);
      if (vb) { va.cohorts.forEach(x => vb.cohorts.add(x)); vb.vars += va.vars; } else b.variants.set(k, va);
    });
    a.concepts.forEach((k, cid) => { const kb = b.concepts.get(cid); if (kb) kb.n += k.n; else b.concepts.set(cid, k); });
    b.merged.push({key: from, text: displayOf(variantsOf(a.variants))}, ...a.merged);
    acc.delete(from);
  });

  const items: Phrase[] = [];
  acc.forEach((e, key) => {
    const variants = variantsOf(e.variants);
    const text = displayOf(variants);
    const tokens = foldWords(text);
    const concept = variants.some(v => v.concept);
    const words = tokens.length;
    const vars = e.varIds.size;
    if (!concept && words > 1 && vars < 2 && !e.merged.length) return;
    let top: Phrase['topConcept'];
    e.concepts.forEach((k, id) => { if (!top || k.n > top.share) top = {id, name: k.name, share: k.n}; });
    if (top) top = {...top, share: top.share / vars};
    items.push({
      key, text, kind: concept ? 'concept' : words === 1 ? 'word' : 'ngram', words, tokens,
      forms: Array.from(e.forms), sources: Array.from(e.sources), cohorts: e.cohorts.size, cohortIds: Array.from(e.cohorts), vars,
      status: 'shown', variants, merged: e.merged, topConcept: top,
      subDomains: Array.from(e.subs.values()).reduce((m, d) => ({...m, [d]: (m[d] || 0) + 1}), {} as Partial<Record<SubDomain, number>>),
    });
  });

  // Redundant: a longer item containing this one has the same counts.
  const byCounts = new Map<string, Phrase[]>();
  items.forEach(p => { const k = `${p.vars}|${p.cohorts}`; byCounts.set(k, [...(byCounts.get(k) || []), p]); });
  items.forEach(p => {
    if (p.kind === 'concept' || p.words > 2 || p.merged.length) return;
    const sup = (byCounts.get(`${p.vars}|${p.cohorts}`) || [])
      .filter(q => q !== p && q.words > p.words && q.key.includes(p.key) && containsKey(q.tokens, p.key))
      .sort((a, b) => a.words - b.words)[0];
    if (sup) { p.status = 'redundant'; p.redundantOf = sup.key; }
  });
  // Point at the longest phrase of a chain (reactive → reactive protein → …).
  const index = new Map(items.map(p => [p.key, p]));
  items.forEach(p => { let q = p.redundantOf ? index.get(p.redundantOf) : undefined; while (q?.redundantOf && index.get(q.redundantOf)) q = index.get(q.redundantOf); if (q) p.redundantOf = q.key; });

  const admin = new Set(adminExcluded.map(foldKey));
  items.forEach(p => { if (admin.has(p.key)) p.status = 'admin'; });
  return items.sort((a, b) => b.cohorts - a.cohorts || b.vars - a.vars || a.text.localeCompare(b.text));
}

/** Items that probably mean the same: most of their variables are mapped to the
 * same standard concept, and neither contains the other's words. Each goes to
 * the item that is the concept's name, else to the most widespread one. */
export interface MergeSuggestion { from: Phrase; to: Phrase; concept: string; }
export function mergeSuggestions(items: Phrase[], rejected: string[] = []): MergeSuggestion[] {
  const rej = new Set(rejected);
  const groups = new Map<string, Phrase[]>();
  items.forEach(p => {
    if (p.status !== 'shown' || !p.topConcept || p.topConcept.share < 0.8 || p.vars < 2) return;
    groups.set(p.topConcept.id, [...(groups.get(p.topConcept.id) || []), p]);
  });
  const out: MergeSuggestion[] = [];
  groups.forEach(ps => {
    if (ps.length < 2) return;
    const name = ps[0].topConcept!.name;
    const nk = foldKey(name);
    const to = ps.find(p => p.key === nk) || [...ps].sort((a, b) => b.cohorts - a.cohorts || b.vars - a.vars)[0];
    ps.forEach(p => {
      if (p === to || containsKey(to.tokens, p.key) || containsKey(p.tokens, to.key) || rej.has(`${p.key}>${to.key}`)) return;
      // A piece of a longer item of the group ("NT" of "NT-proBNP", "beta" of "betablocker").
      if (ps.some(q => q !== p && q.key.length > p.key.length && q.key.includes(p.key))) return;
      out.push({from: p, to, concept: name});
    });
  });
  return out.sort((a, b) => b.from.cohorts - a.from.cohorts || b.from.vars - a.from.vars);
}

// How a variable was found: its label or one of its value names ('label'), its
// own standard concept or that of one of its values ('concept'), a broader
// concept above it in the OMOP hierarchy ('hierarchy'), or iCARE-AI ('ai': a
// related term the AI proposed, or its catalogue search, incl. variables sharing
// a standard code). ai is true for the last kind.
// why: the provenance shown to the user (the concept it matched through…).
export type HitHow = 'label' | 'concept' | 'hierarchy' | 'ai';
export interface PhraseHit { name: string; label: string; phrase: string; visitLabel: string; domain: string; ai?: boolean; via?: string; how?: HitHow; why?: string; }

const hit = (f: VarForms, phrase: string, how: HitHow, why?: string): PhraseHit =>
  ({name: f.name, label: f.v.var_label || f.name, phrase, visitLabel: visitOf(f.v).label, domain: f.v.omop_domain, how, ...(why ? {why} : {})});

/** The cohort's variables in the domain that carry a cloud item, however it is
 * written there (and the items an admin merged into it). */
export function phraseHits(c: Cohort, domain: DomainKey, value: string): PhraseHit[] {
  const keys = groupKeys(domain, foldKey(value));
  const has = (ws: string[]) => keys.some(k => containsKey(ws, k));
  const out: PhraseHit[] = [];
  for (const f of varForms(c)) {
    if (f.domain !== domain) continue;
    if (f.concept && keys.includes(f.concept)) { out.push(hit(f, value, 'concept', `mapped to the concept ${f.v.concept_name}`)); continue; }
    if (has(f.raw) || has(f.nostop)) { out.push(hit(f, value, 'label')); continue; }
    const cc = f.cats.find(x => x.concept && keys.includes(x.concept));
    if (cc) { out.push(hit(f, value, 'concept', `its value “${cc.label}” is mapped to the concept ${cc.conceptName}`)); continue; }
    const cl = f.cats.find(x => has(x.raw) || has(x.nostop));
    if (cl) out.push(hit(f, value, 'label', `its value “${cl.label}”`));
  }
  return out;
}

/** Variables matching a free term (AI expansions, keywords): label, concept or
 * mapped label, separators ignored; optionally only in one domain. */
export function termHits(c: Cohort, term: string, domain?: DomainKey | null): PhraseHit[] {
  return matchingVars(c, [term])
    .filter(v => !domain || domainKeyOf(v.domain) === domain)
    .map(v => ({name: v.name, label: v.label, phrase: term, visitLabel: v.visitLabel, domain: v.domain, ai: true, how: 'ai' as HitHow}));
}

// ----------------------------------------------------- admin settings

export type Exclusions = Record<DomainKey, string[]>;
export const NO_EXCLUSIONS: Exclusions = {drug: [], records: []};
export interface CloudSettings { excluded: Exclusions; merges: Merges; rejected: Exclusions; }

// Before the recorded-data cloud there was one cloud per OMOP domain: what
// admins chose there counts for recorded data (the server migrates it too).
const LEGACY = ['measurement', 'condition', 'observation'];
const settingsOf = (j: any): CloudSettings => {
  const lists = (o: any): Exclusions => ({
    drug: o?.drug || [],
    records: Array.from(new Set([...(o?.records || []), ...LEGACY.flatMap(d => o?.[d] || [])])),
  });
  const maps = (o: any): Merges => ({drug: o?.drug || {}, records: Object.assign({}, ...LEGACY.map(d => o?.[d] || {}), o?.records || {})});
  const s = {excluded: lists(j?.admin_excluded), merges: maps(j?.merges), rejected: lists(j?.rejected_merges)};
  MERGES = s.merges;
  return s;
};

/** The admins' exclusions, merges and rejected merge suggestions. The merges
 * also apply to every match made after this (phraseHits). */
export async function fetchCloudSettings(): Promise<CloudSettings> {
  try {
    const res = await fetch(`${apiUrl}/api/word-cloud-exclusions`, {credentials: 'include'});
    if (!res.ok) return settingsOf({});
    return settingsOf(await res.json());
  } catch {
    return settingsOf({});
  }
}
export const fetchExclusions = async (): Promise<Exclusions> => (await fetchCloudSettings()).excluded;

async function post(path: string, body: object): Promise<CloudSettings> {
  const res = await fetch(`${apiUrl}${path}`, {
    method: 'POST', credentials: 'include', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = '';
    try { detail = (await res.json()).detail || ''; } catch { /* ignore */ }
    throw new Error(res.status === 403 ? 'Only admins can change the word clouds.' : detail || `Saving failed (${res.status})`);
  }
  return settingsOf(await res.json());
}

export const setExclusion = (domain: DomainKey, key: string, excluded: boolean) =>
  post('/api/word-cloud-exclusions', {domain, phrase: key, excluded});

/** Merge the item `from` into `to` (to = null: split it off again), or reject /
 * un-reject the suggestion to merge them. Keys are folded keys. */
export const setMerge = (domain: DomainKey, from: string, to: string | null, action: 'merge' | 'split' | 'reject' | 'unreject' = to ? 'merge' : 'split') =>
  post('/api/word-cloud-merges', {domain, from, to, action});
