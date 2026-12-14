// How the explore page (/cohorts-new) compares words: one folded form for all
// the ways a term is written in the data dictionaries.
//
//   - case, accents and punctuation do not count: "ACE-Inhibitors", "ace
//     inhibitors" and "ACE inhibitors," are one term;
//   - a single letter joined by a hyphen stays with its word: "C-reactive" is
//     one word, as is "vitamin-D";
//   - a word is split where a lower-case run meets a capitalised word
//     ("bloodPressure"), but not inside abbreviations ("eGFR", "HbA1c", "proBNP");
//   - plurals fold to the singular ("inhibitors" → "inhibitor", "therapies" →
//     "therapy", "classes" → "class"), except words ending in -ss, -us, -is
//     and a list of words that only look plural ("diabetes", "AIDS", "species").
//     Both sides of a comparison are folded the same way, so even an imperfect
//     singular still matches;
//   - the key of a term is its folded words without spaces, so "ace inhibitor"
//     and "aceinhibitor" are one key too.

const NO_SINGULAR = new Set((
  'aids diabetes insipidus mellitus status sepsis analysis lupus virus bus gas atlas bias alias canvas pancreas ' +
  'mumps measles rabies scabies herpes series species news means lens thorax physics genetics kinetics ' +
  'pharmacokinetics pharmacodynamics ethics economics statistics obstetrics paediatrics pediatrics geriatrics ' +
  'orthopaedics orthopedics politics mathematics diagnostics biostatistics aerobics rickets shingles'
).split(/\s+/));

export function singular(w: string): string {
  if (w.length < 4 || NO_SINGULAR.has(w) || !w.endsWith('s') || /(ss|us|is)$/.test(w) || /\d/.test(w)) return w;
  if (w.endsWith('ies') && w.length >= 5) return w.slice(0, -3) + 'y';
  if (/(ches|shes|xes|zes|sses)$/.test(w)) return w.slice(0, -2);
  return w.slice(0, -1);
}

export const deaccent = (s: string) => s.normalize('NFKD').replace(/[̀-ͯ]/g, '').replace(/ß/g, 'ss');

/** A word of a text: where it is (start/end, to show the text as written) and
 * its folded form w (lower case, no accents, singular). */
export interface Tok { text: string; start: number; end: number; w: string; }

const RUN = /[\p{L}\p{N}]+/gu;
const LOWER = /\p{Ll}/u, UPPER = /\p{Lu}/u;
const foldWord = (s: string) => singular(deaccent(s).toLowerCase().replace(/[^a-z0-9]/g, ''));

export function wordTokens(s: string): Tok[] {
  const parts: {text: string; start: number; end: number}[] = [];
  for (const m of s.matchAll(RUN)) {
    const t = m[0], at = m.index ?? 0;
    let last = 0;
    for (let i = 1; i < t.length - 1; i++) {
      if (LOWER.test(t[i - 1]) && UPPER.test(t[i]) && LOWER.test(t[i + 1]) && i - last >= 2) {
        parts.push({text: t.slice(last, i), start: at + last, end: at + i});
        last = i;
      }
    }
    parts.push({text: t.slice(last), start: at + last, end: at + t.length});
  }
  const out: Tok[] = [];
  for (const p of parts) {
    const prev = out[out.length - 1];
    if (prev && s.slice(prev.end, p.start) === '-' && (p.text.length === 1 || prev.end - prev.start === 1)) {
      const text = s.slice(prev.start, p.end);
      out[out.length - 1] = {text, start: prev.start, end: p.end, w: foldWord(text)};
    } else {
      out.push({...p, w: foldWord(p.text)});
    }
  }
  return out.filter(t => t.w);
}

const memo = new Map<string, string[]>();
/** The folded words of a text (memoised: terms are folded again and again). */
export function foldWords(s: string): string[] {
  let r = memo.get(s);
  if (!r) {
    if (memo.size > 20000) memo.clear();
    r = wordTokens(s).map(t => t.w);
    memo.set(s, r);
  }
  return r;
}

/** The key of a term: its folded words without spaces ("concept:" of the
 * former cloud keys left out). */
export const foldKey = (s: string) => foldWords(s.replace(/^concept:/i, '')).join('');

/** Do the words contain the key, starting and ending at word boundaries? Spaces
 * do not count: the key "aceinhibitor" is in [ace, inhibitor, use] and in
 * [aceinhibitor], but "ace" is not in [surface]. */
export function containsKey(words: string[], key: string): boolean {
  if (!key) return false;
  for (let i = 0; i < words.length; i++) {
    let s = '';
    for (let j = i; j < words.length; j++) {
      s += words[j];
      if (s === key) return true;
      if (s.length >= key.length || !key.startsWith(s)) break;
    }
  }
  return false;
}

/** Text as shown: whitespace collapsed, quotes around the whole of it removed. */
export const cleanSurface = (s: string) => s.replace(/\s+/g, ' ').trim().replace(/^["'“”‘’]+|["'“”‘’]+$/g, '').trim();

/** Where the term is in the text, however either is written: [start, end) of
 * the first run of words that folds to the term's key, or null. */
export function findSpan(text: string, term: string): [number, number] | null {
  const key = foldKey(term);
  if (!key) return null;
  const toks = wordTokens(text);
  for (let i = 0; i < toks.length; i++) {
    let s = '';
    for (let j = i; j < toks.length; j++) {
      s += toks[j].w;
      if (s === key) return [toks[i].start, toks[j].end];
      if (s.length >= key.length || !key.startsWith(s)) break;
    }
  }
  return null;
}
