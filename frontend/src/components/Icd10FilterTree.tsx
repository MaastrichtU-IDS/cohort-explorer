import React, { useState } from 'react';

// The ICD-10 morbidity filter of the explore page, as a tree built from the codes:
//   chapter (fixed WHO table) → 3-character category (I50) → longer codes (I50.1, I50.11 …).
// A longer code hangs under the longest other code of the data that is a prefix of it,
// else under its 3-character category. Terms are normalised for display (whitespace,
// title case), and one label is kept per code (the spelling most studies use).
// Terms without a usable code go to a last group, "Other (no ICD-10 code)".
// Ticking a node selects everything under it; a study passes when any of its codes or
// terms lies under a ticked node.

// WHO ICD-10 chapters, by the first code of each (a code belongs to the last chapter
// starting at or before it).
const CHAPTERS: [string, string, string][] = [
  ['A00', 'I', 'Certain infectious and parasitic diseases'],
  ['C00', 'II', 'Neoplasms'],
  ['D50', 'III', 'Diseases of the blood and immune mechanism'],
  ['E00', 'IV', 'Endocrine, nutritional and metabolic diseases'],
  ['F00', 'V', 'Mental and behavioural disorders'],
  ['G00', 'VI', 'Diseases of the nervous system'],
  ['H00', 'VII', 'Diseases of the eye and adnexa'],
  ['H60', 'VIII', 'Diseases of the ear and mastoid process'],
  ['I00', 'IX', 'Diseases of the circulatory system'],
  ['J00', 'X', 'Diseases of the respiratory system'],
  ['K00', 'XI', 'Diseases of the digestive system'],
  ['L00', 'XII', 'Diseases of the skin and subcutaneous tissue'],
  ['M00', 'XIII', 'Diseases of the musculoskeletal system and connective tissue'],
  ['N00', 'XIV', 'Diseases of the genitourinary system'],
  ['O00', 'XV', 'Pregnancy, childbirth and the puerperium'],
  ['P00', 'XVI', 'Certain conditions originating in the perinatal period'],
  ['Q00', 'XVII', 'Congenital malformations and chromosomal abnormalities'],
  ['R00', 'XVIII', 'Symptoms, signs and abnormal findings, not elsewhere classified'],
  ['S00', 'XIX', 'Injury, poisoning and other consequences of external causes'],
  ['U00', 'XXII', 'Codes for special purposes'],
  ['V00', 'XX', 'External causes of morbidity and mortality'],
  ['Z00', 'XXI', 'Factors influencing health status and contact with health services'],
];
const OTHER_GROUP = 'group:other';

const MINOR_WORDS = new Set(['a', 'an', 'and', 'as', 'at', 'by', 'for', 'in', 'of', 'on', 'or', 'the', 'to', 'with', 'without']);

// "  CHRONIC heart   failure" → "Chronic Heart Failure". Minor words after the first stay
// lower case. Acronyms are kept: a lone all-caps word of up to 5 letters (COPD), and in a
// mixed-case term an all-caps word of up to 5 letters or one with inner capitals (HFpEF).
// An all-caps term of several words is title-cased throughout.
export function normaliseIcd10Term(raw: string): string {
  const text = String(raw || '').replace(/\s+/g, ' ').trim();
  if (!text) return '';
  const words = text.split(' ');
  const allCaps = text === text.toUpperCase();
  return words.map((word, i) => {
    const letters = word.replace(/[^\p{L}]/gu, '');
    const lower = word.toLowerCase();
    if (i > 0 && MINOR_WORDS.has(lower)) return lower;
    const upperWord = letters.length > 1 && letters === letters.toUpperCase();
    if (words.length === 1 && upperWord && letters.length <= 5) return word;
    if (!allCaps && upperWord && letters.length <= 5) return word;
    if (!allCaps && !upperWord && letters.length > 1 && /\p{Lu}/u.test(letters.slice(1))) return word;
    return lower.replace(/(^|[-(/'"])(\p{L})/gu, (_m, before, letter) => before + letter.toUpperCase());
  }).join(' ');
}

// "i50 1" / "I501" / "I50.1." → "I50.1"; null when it does not look like an ICD-10 code.
export function normaliseIcd10Code(raw: string): string | null {
  let code = String(raw || '').toUpperCase().replace(/\s+/g, '').replace(/\.+$/, '');
  if (/^[A-Z]\d[0-9A-Z][0-9A-Z]+$/.test(code)) code = `${code.slice(0, 3)}.${code.slice(3)}`;
  return /^[A-Z]\d[0-9A-Z](\.[0-9A-Z]{1,4})?$/.test(code) ? code : null;
}

type Entry = { key: string; code: string | null; term: string };

// A study's (code, term) pairs. Codes and terms are paired by position only when the
// two cells hold as many values; otherwise each is taken on its own.
export function cohortIcd10Entries(cohort: any): Entry[] {
  const codes: string[] = cohort?.morbidity_icd10_codes || [];
  const terms: string[] = cohort?.morbidity_icd10_terms || [];
  const paired = codes.length === terms.length;
  const entries: Entry[] = [];
  const add = (rawCode: string | null, rawTerm: string | null) => {
    const code = rawCode ? normaliseIcd10Code(rawCode) : null;
    const term = normaliseIcd10Term(rawTerm || (code ? '' : rawCode || ''));
    if (code) entries.push({ key: `code:${code}`, code, term });
    else if (term) entries.push({ key: `term:${term.toLowerCase()}`, code: null, term });
  };
  if (paired) codes.forEach((code, i) => add(code, terms[i]));
  else {
    codes.forEach(code => add(code, null));
    terms.forEach(term => add(null, term));
  }
  return entries;
}

export type Icd10Node = { key: string; label: string; code: string | null; parent: string | null; children: Icd10Node[] };
export type Icd10Tree = { roots: Icd10Node[]; nodes: Map<string, Icd10Node> };

const dotless = (code: string) => code.replace('.', '');
const chapterOf = (code: string) => {
  const category = code.slice(0, 3);
  let found = CHAPTERS[0];
  for (const chapter of CHAPTERS) if (chapter[0] <= category) found = chapter;
  return found;
};

export function buildIcd10Tree(cohorts: any[]): Icd10Tree {
  // The label of each code or codeless term: the spelling most studies use.
  const spellings = new Map<string, Map<string, number>>();
  const codes = new Set<string>();
  for (const cohort of cohorts) {
    for (const entry of cohortIcd10Entries(cohort)) {
      if (entry.code) codes.add(entry.code);
      if (!entry.term) continue;
      const counts = spellings.get(entry.key) || new Map<string, number>();
      counts.set(entry.term, (counts.get(entry.term) || 0) + 1);
      spellings.set(entry.key, counts);
    }
  }
  const labelOf = (key: string) => {
    const counts = spellings.get(key);
    if (!counts) return '';
    return Array.from(counts.entries()).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))[0][0];
  };

  const nodes = new Map<string, Icd10Node>();
  const node = (key: string, label: string, code: string | null, parent: string | null) => {
    if (!nodes.has(key)) nodes.set(key, { key, label, code, parent, children: [] });
    return nodes.get(key)!;
  };

  const sortedCodes = Array.from(codes).sort();
  for (const code of sortedCodes) {
    const [, roman, title] = chapterOf(code);
    node(`chapter:${roman}`, `${roman}. ${title}`, null, null);
    const category = code.slice(0, 3);
    node(`code:${category}`, labelOf(`code:${category}`), category, `chapter:${roman}`);
    if (code === category) continue;
    // The longest other code of the data that is a prefix of this one, else its category.
    const prefixes = sortedCodes.filter(other => other !== code && other.length > 3
      && dotless(code).startsWith(dotless(other)));
    const parent = prefixes.sort((a, b) => b.length - a.length)[0] || category;
    node(`code:${code}`, labelOf(`code:${code}`), code, `code:${parent}`);
  }
  for (const key of Array.from(spellings.keys())) {
    if (!key.startsWith('term:')) continue;
    node(OTHER_GROUP, 'Other (no ICD-10 code)', null, null);
    node(key, labelOf(key), null, OTHER_GROUP);
  }

  const roots: Icd10Node[] = [];
  for (const n of Array.from(nodes.values())) {
    if (n.parent) nodes.get(n.parent)!.children.push(n);
    else roots.push(n);
  }
  const chapterIndex = (key: string) => CHAPTERS.findIndex(c => `chapter:${c[1]}` === key);
  roots.sort((a, b) => (a.key === OTHER_GROUP ? 1 : 0) - (b.key === OTHER_GROUP ? 1 : 0)
    || chapterIndex(a.key) - chapterIndex(b.key));
  for (const n of Array.from(nodes.values())) {
    n.children.sort((a, b) => (a.code && b.code ? a.code.localeCompare(b.code) : a.label.localeCompare(b.label)));
  }
  return { roots, nodes };
}

// True when one of the study's codes or terms lies under one of the selected nodes.
export function cohortMatchesIcd10(cohort: any, selected: Set<string>, tree: Icd10Tree): boolean {
  return cohortIcd10Entries(cohort).some(entry => {
    for (let key: string | null = entry.key; key; key = tree.nodes.get(key)?.parent ?? null) {
      if (selected.has(key)) return true;
    }
    return false;
  });
}

type Props = {
  tree: Icd10Tree;
  searchResults: any[];
  selectedValues: Set<string>;
  onFiltersChange: (selected: Set<string>) => void;
};

const Icd10FilterTree = ({ tree, searchResults, selectedValues, onFiltersChange }: Props) => {
  // Chapters start open; deeper levels start closed.
  const [open, setOpen] = useState<Set<string>>(() => new Set(tree.roots.map(r => r.key)));

  const descendants = (n: Icd10Node): string[] => n.children.flatMap(c => [c.key, ...descendants(c)]);
  const ancestorSelected = (n: Icd10Node) => {
    for (let key = n.parent; key; key = tree.nodes.get(key)?.parent ?? null) {
      if (selectedValues.has(key)) return true;
    }
    return false;
  };
  const toggle = (n: Icd10Node) => {
    const next = new Set(selectedValues);
    if (next.has(n.key)) next.delete(n.key);
    else {
      next.add(n.key);
      descendants(n).forEach(key => next.delete(key)); // covered by the node now
    }
    onFiltersChange(next);
  };
  const count = (n: Icd10Node) => searchResults.filter(c => cohortMatchesIcd10(c, new Set([n.key]), tree)).length;

  const render = (n: Icd10Node, depth: number): React.ReactNode => {
    const inherited = ancestorSelected(n);
    const isOpen = open.has(n.key);
    return (
      <div key={n.key}>
        <div className="flex items-start gap-1 py-0.5" style={{ paddingLeft: depth * 12 }}>
          {n.children.length > 0 ? (
            <button type="button" className="w-3 text-[10px] leading-4 opacity-60 hover:opacity-100 shrink-0"
                    onClick={() => setOpen(prev => {
                      const next = new Set(prev);
                      if (next.has(n.key)) next.delete(n.key); else next.add(n.key);
                      return next;
                    })}
                    aria-label={isOpen ? 'Collapse' : 'Expand'}>
              {isOpen ? '▾' : '▸'}
            </button>
          ) : <span className="w-3 shrink-0" />}
          <label className="flex-1 flex items-start justify-between gap-2 cursor-pointer">
            <span className={`label-text text-xs leading-4 ${depth === 0 ? 'font-medium' : ''}`}>
              {n.label || n.code}
              {n.code && n.label && <span className="opacity-50 ml-1">{n.code}</span>}
              <span className="opacity-50 ml-1">({count(n)})</span>
            </span>
            <input type="checkbox" className="checkbox checkbox-xs shrink-0 mt-0.5"
                   checked={inherited || selectedValues.has(n.key)}
                   disabled={inherited}
                   onChange={() => toggle(n)} />
          </label>
        </div>
        {isOpen && n.children.map(c => render(c, depth + 1))}
      </div>
    );
  };

  return <div className="w-full">{tree.roots.map(r => render(r, 0))}</div>;
};

export default Icd10FilterTree;
