'use client';

// Explore prototype v5 — "Sentence".
// The search reads as a sentence, one criterion per line:
//   I am looking for a study focused on [ICD-10 term ▾]
//   with medication [phrase ▾]
//   that also measures [phrase ▾]
//   + (add a line: condition, observation, design, size, start year, country, keyword)
// ICD-10 terms are those of the studies; the medication / measurement /
// condition / observation menus are word clouds of the one- and two-word phrases
// of the variable labels of every cohort, in that OMOP domain. Lines are ANDed;
// the values of one line are "any of" (or "all of").
// Below, every cohort is a square card. With criteria, cards that match nothing
// drop out, full matches come first, then partial ones, and each card lists the
// variables or metadata that matched, with a button per variable for its
// summary statistics (or its details when there are none). A card opens the
// study in an overlay.

import React, {useEffect, useMemo, useRef, useState} from 'react';
import {flushSync} from 'react-dom';
import Head from 'next/head';
import {BarChart2, Info, Plus, Users, X} from 'react-feather';
import {useCohorts} from '@/components/CohortsContext';
import {Cohort, Variable} from '@/types';
import {buildIcd10Tree, cohortIcd10Entries, cohortMatchesIcd10, Icd10Node, Icd10Tree} from '@/components/Icd10FilterTree';
import {COUNTRIES, DESIGN_LABEL, DesignKey, compact, designOf, matchingVars, participants, termIn, yearOf} from '@/components/explore-lab/criteria';
import {DomainKey, Phrase, PhraseHit, phraseHits, phraseVocabulary, domainKeyOf} from '@/components/explore-lab/phrases';
import {LabSwitcher} from '@/components/explore-lab/LabUI';
import GenderPieChart from '@/components/GenderPieChart';
import AgeRangeWhisker from '@/components/AgeRangeWhisker';
import VariableGraphModal from '@/components/VariableGraphModal';
import VariablesList from '@/components/VariablesList';
import EdaDashboard from '@/components/eda/EdaDashboard';
import {loadEdaSummaryStats, variableKind} from '@/utils/variableStats';

// ------------------------------------------------------------------ lines

type LineType = 'icd' | 'drug' | 'measurement' | 'condition' | 'observation' | 'design' | 'size' | 'period' | 'country' | 'keyword';
interface Line { id: string; type: LineType; values: string[]; mode: 'any' | 'all'; }

const LINE: Record<LineType, {first: string; next: string; blank: string; menu: string; short: string; single?: boolean}> = {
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
const CLOUD: Partial<Record<LineType, DomainKey>> = {drug: 'drug', measurement: 'measurement', condition: 'condition', observation: 'observation'};
const SIZE_OPTIONS = ['100', '500', '1000', '2000', '5000', '10000', '50000'];
const YEAR_OPTIONS = ['1990', '2000', '2005', '2010', '2015', '2018', '2020'];

let lineSeq = 0;
const newLine = (type: LineType): Line => ({id: `l${++lineSeq}`, type, values: [], mode: 'any'});
const fmt = (n: number) => n.toLocaleString('en-GB');
const isoToDmy = (iso?: string | null) => { if (!iso) return ''; const [y, m, d] = iso.split('-'); return y && m && d ? `${d}.${m}.${y}` : iso; };

const countriesOf = (c: Cohort): string[] => {
  const loc = String(c.population_location || '');
  if (!loc.trim()) return [];
  const sp = ' ' + loc.toLowerCase().replace(/[^a-z0-9]+/g, ' ') + ' ', cp = compact(loc);
  return COUNTRIES.filter(([, , terms]) => terms.some(t => termIn(sp, cp, t))).map(([label]) => label);
};

// Metadata searched by keyword lines and shown in the overlay.
const META: [keyof Cohort, string][] = [
  ['study_design', 'Study design'], ['study_type', 'Study type'], ['morbidity', 'Morbidity'], ['study_participants', 'Participants'],
  ['study_population', 'Population'], ['population_location', 'Location'], ['study_start', 'Start'], ['study_end', 'End'],
  ['study_ongoing', 'Ongoing'], ['age_group_inclusion', 'Age'], ['sex_inclusion', 'Sex'], ['study_objective', 'Objective'],
  ['primary_outcome_spec', 'Primary outcome'], ['secondary_outcome_spec', 'Secondary outcome'], ['interventions', 'Interventions'],
  ['comparator', 'Comparator'], ['health_status_inclusion', 'Inclusion: health status'], ['clinically_relevant_exposure_inclusion', 'Inclusion: exposure'],
  ['health_status_exclusion', 'Exclusion: health status'], ['clinically_relevant_exposure_exclusion', 'Exclusion: exposure'],
  ['data_collection_frequency', 'Data collection'], ['pi', 'PI'], ['data_provider', 'Data provider'],
];

// ------------------------------------------------------------- evaluation

type Status = 'met' | 'partial' | 'missed';
interface MetaHit { label: string; text: string; term?: string; }
interface LineEval { status: Status; vars: PhraseHit[]; meta: MetaHit[]; }

const snippet = (text: string, term: string) => {
  const i = text.toLowerCase().indexOf(term.toLowerCase());
  if (i < 0) return text.length > 90 ? text.slice(0, 88) + '…' : text;
  const a = Math.max(0, i - 35), b = Math.min(text.length, i + term.length + 45);
  return (a > 0 ? '…' : '') + text.slice(a, b) + (b < text.length ? '…' : '');
};

function evalLine(c: Cohort, line: Line, tree: Icd10Tree): LineEval {
  const vars: PhraseHit[] = [];
  const meta: MetaHit[] = [];
  const hits = new Set<string>();
  const domain = CLOUD[line.type];
  if (domain) {
    line.values.forEach(p => { const h = phraseHits(c, domain, p); if (h.length) { hits.add(p); h.forEach(x => { if (!vars.some(v => v.name === x.name)) vars.push(x); }); } });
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
  } else if (line.type === 'design') {
    const d = designOf(c);
    if (d && line.values.includes(d)) { hits.add(d); meta.push({label: 'Study design', text: c.study_design || DESIGN_LABEL[d]}); }
  } else if (line.type === 'size') {
    const n = participants(c);
    if (n !== null && n >= +line.values[0]) { hits.add(line.values[0]); meta.push({label: 'Participants', text: fmt(n)}); }
  } else if (line.type === 'period') {
    const y = yearOf(c.study_start);
    if (y !== null && y >= +line.values[0]) { hits.add(line.values[0]); meta.push({label: 'Study start', text: String(c.study_start)}); }
  } else if (line.type === 'country') {
    const cs = countriesOf(c);
    line.values.forEach(v => { if (cs.includes(v)) hits.add(v); });
    if (hits.size) meta.push({label: 'Location', text: String(c.population_location)});
  } else if (line.type === 'keyword') {
    line.values.forEach(term => {
      let found = false;
      META.forEach(([f, label]) => {
        const t = c[f];
        if (typeof t === 'string' && t.toLowerCase().includes(term.toLowerCase())) { found = true; meta.push({label, text: snippet(t, term), term}); }
      });
      matchingVars(c, [term]).forEach(v => { found = true; if (!vars.some(x => x.name === v.name)) vars.push({name: v.name, label: v.label, phrase: term, visitLabel: v.visitLabel, domain: v.domain}); });
      if (found) hits.add(term);
    });
  }
  const status: Status = hits.size === 0 ? 'missed' : line.mode === 'all' && hits.size < line.values.length ? 'partial' : 'met';
  return {status, vars, meta};
}

// ------------------------------------------------------------------ page

export default function CohortsV5() {
  const {cohortsData, isLoading} = useCohorts();
  const cohorts: Record<string, Cohort> = cohortsData || {};
  const all = useMemo(() => Object.values(cohorts), [cohorts]);
  const tree = useMemo(() => buildIcd10Tree(all), [all]);

  const [lines, setLines] = useState<Line[]>(() => [newLine('icd'), newLine('drug'), newLine('measurement')]);
  const [adding, setAdding] = useState(false);
  const [showOthers, setShowOthers] = useState(false);
  const [overlay, setOverlay] = useState<string | null>(null);
  const [graph, setGraph] = useState<{cohortId: string; name: string} | null>(null);
  const [detail, setDetail] = useState<{cohortId: string; name: string} | null>(null);
  const [stats, setStats] = useState<Record<string, Set<string> | 'loading'>>({});

  // Animate the cards to their new places when the criteria change.
  const change = (fn: () => void) => {
    const reduce = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    const doc = document as any;
    if (!reduce && doc.startViewTransition) doc.startViewTransition(() => flushSync(fn));
    else fn();
  };
  const setLine = (l: Line) => change(() => setLines(ls => ls.map(x => (x.id === l.id ? l : x))));
  const removeLine = (id: string) => change(() => setLines(ls => ls.filter(x => x.id !== id)));

  const active = lines.filter(l => l.values.length > 0);
  const results = useMemo(() => all.map(c => {
    const evals: Record<string, LineEval> = {};
    let score = 0;
    active.forEach(l => { const e = evalLine(c, l, tree); evals[l.id] = e; score += e.status === 'met' ? 1 : e.status === 'partial' ? 0.5 : 0; });
    const met = active.filter(l => evals[l.id].status === 'met').length;
    return {c, evals, score, met, perfect: met === active.length};
  }).sort((a, b) => (active.length ? (Number(b.perfect) - Number(a.perfect)) || b.score - a.score : 0) || (participants(b.c) || 0) - (participants(a.c) || 0) || a.c.cohort_id.localeCompare(b.c.cohort_id)),
  // eslint-disable-next-line react-hooks/exhaustive-deps
  [all, tree, JSON.stringify(active)]);

  const matching = active.length ? results.filter(r => r.score > 0) : results;
  const others = active.length ? results.filter(r => r.score === 0) : [];
  const perfectCount = active.length ? results.filter(r => r.perfect).length : 0;

  // Which matched variables have summary statistics: read once per cohort with profiling.
  useEffect(() => {
    if (!active.length) return;
    matching.forEach(r => {
      const id = r.c.cohort_id;
      const anyVars = Object.values(r.evals).some(e => e.vars.length);
      if (!anyVars || !r.c.eda_version || stats[id]) return;
      setStats(s => ({...s, [id]: 'loading'}));
      loadEdaSummaryStats(id).then(m => setStats(s => ({...s, [id]: new Set(Object.keys(m))})));
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [results]);

  const openVar = (cohortId: string, name: string) => {
    const s = stats[cohortId];
    if (s instanceof Set && s.has(name.toLowerCase().trim())) setGraph({cohortId, name});
    else setDetail({cohortId, name});
  };

  const overlayResult = overlay ? results.find(r => r.c.cohort_id === overlay) : null;

  return (
    <main className="lab5 min-h-screen bg-base-200">
      <Head><title>Explore · Sentence</title></Head>

      <div className="flex justify-end px-6 pt-3"><LabSwitcher /></div>

      {/* The sentence */}
      <section className="max-w-5xl mx-auto px-6 pt-4 pb-8 flex justify-center" aria-label="Search criteria">
       <div className="w-fit max-w-full min-w-[min(36rem,100%)]">
        <div className="lab5-sentence">
          {lines.map((l, i) => (
            <SentenceLine key={l.id} line={l} first={i === 0} cohorts={cohorts} tree={tree}
                          onChange={setLine} onRemove={() => removeLine(l.id)} />
          ))}
          {lines.length === 0 && <div className="lab5-line"><span className="opacity-70">I am looking for a study…</span></div>}
        </div>
        <div className="relative mt-4 flex items-center gap-4">
          <button type="button" className="lab5-plus" aria-label="Add a criterion" aria-expanded={adding} onClick={() => setAdding(!adding)}>
            <Plus size={26} />
          </button>
          <span className="text-sm opacity-60">{adding ? 'Choose what the next line asks for' : 'Add a line'}</span>
          {active.length > 0 && (
            <button type="button" className="ml-auto text-sm link link-hover opacity-70"
                    onClick={() => change(() => setLines(ls => ls.map(l => ({...l, values: []}))))}>Clear all values</button>
          )}
          {adding && (
            <Popover onClose={() => setAdding(false)} className="top-14 left-0 w-80">
              <ul className="menu menu-sm p-1">
                {(Object.keys(LINE) as LineType[]).map(t => (
                  <li key={t}>
                    <button type="button" onClick={() => { change(() => setLines(ls => [...ls, newLine(t)])); setAdding(false); }}>
                      <span className="font-medium">{LINE[t].menu}</span>
                      <span className="opacity-50 text-xs ml-auto">…{lines.length ? LINE[t].next : LINE[t].first}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </Popover>
          )}
        </div>
       </div>
      </section>

      {/* Cards */}
      <section className="max-w-7xl mx-auto px-6 pb-20">
        <div className="flex items-baseline gap-3 mb-4 text-sm" aria-live="polite">
          {isLoading && !all.length ? <span className="opacity-60">Loading cohorts…</span> : active.length === 0 ? (
            <span><b>{all.length}</b> cohorts. Fill in a line above to narrow them down.</span>
          ) : (
            <span><b>{perfectCount}</b> {perfectCount === 1 ? 'cohort matches' : 'cohorts match'} every line{matching.length > perfectCount && <>, <b>{matching.length - perfectCount}</b> some of them</>}.</span>
          )}
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
          {matching.map(r => (
            <CohortCard key={r.c.cohort_id} r={r} lines={active} tree={tree} stats={stats[r.c.cohort_id]}
                        onOpen={() => setOverlay(r.c.cohort_id)} onVar={name => openVar(r.c.cohort_id, name)} />
          ))}
        </div>
        {others.length > 0 && (
          <div className="mt-8">
            <button type="button" className="text-sm link link-hover opacity-70" onClick={() => setShowOthers(!showOthers)}>
              {showOthers ? 'Hide' : 'Show'} the {others.length} cohorts that match no line
            </button>
            {showOthers && (
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5 mt-4 opacity-60">
                {others.map(r => <CohortCard key={r.c.cohort_id} r={r} lines={active} tree={tree} onOpen={() => setOverlay(r.c.cohort_id)} onVar={name => openVar(r.c.cohort_id, name)} />)}
              </div>
            )}
          </div>
        )}
      </section>

      {overlayResult && <StudyOverlay r={overlayResult} lines={active} tree={tree} onClose={() => setOverlay(null)} onVar={name => openVar(overlayResult.c.cohort_id, name)} stats={stats[overlayResult.c.cohort_id]} />}
      {graph && (
        <VariableGraphModal isOpen cohortId={graph.cohortId} variableName={graph.name}
                            variableLabel={cohorts[graph.cohortId]?.variables?.[graph.name]?.var_label}
                            omopId={cohorts[graph.cohortId]?.variables?.[graph.name]?.omop_id}
                            conceptCode={cohorts[graph.cohortId]?.variables?.[graph.name]?.concept_code}
                            onClose={() => setGraph(null)} />
      )}
      {detail && cohorts[detail.cohortId]?.variables?.[detail.name] && (
        <VariableDetail cohortId={detail.cohortId} name={detail.name} v={cohorts[detail.cohortId].variables[detail.name]} onClose={() => setDetail(null)} />
      )}

      <style jsx global>{`
        .lab5 { --lab-ink: oklch(var(--bc)); --lab-surface: oklch(var(--b1)); --lab-line: oklch(var(--b3)); --lab-muted: oklch(var(--bc) / .6); }
        .lab5-sentence { font-size: clamp(1.25rem, 2.4vw, 1.85rem); line-height: 1.6; font-weight: 300; letter-spacing: -0.01em; }
        .lab5-line { position: relative; display: flex; flex-wrap: wrap; align-items: baseline; gap: 0 .4em; }
        .lab5-blank { font-weight: 500; color: oklch(var(--p)); border-bottom: 2px solid currentColor; padding: 0 .1em; text-align: left; }
        .lab5-blank[data-empty='1'] { color: inherit; opacity: .45; border-bottom-style: dashed; font-weight: 300; }
        .lab5-blank:hover { opacity: 1; }
        .lab5-blank:focus-visible, .lab5-plus:focus-visible, .lab5-card:focus-visible { outline: 2px solid oklch(var(--p)); outline-offset: 3px; }
        .lab5-remove { opacity: 0; transition: opacity .15s; align-self: center; }
        .lab5-line:hover .lab5-remove, .lab5-remove:focus-visible { opacity: .5; }
        .lab5-plus { width: 52px; height: 52px; border-radius: 999px; display: grid; place-items: center; background: oklch(var(--p)); color: oklch(var(--pc)); box-shadow: 0 2px 8px rgba(0,0,0,.15); }
        .lab5-plus:hover { transform: scale(1.04); }
        .lab5-card { aspect-ratio: 1 / 1; }
        @media (max-width: 767px) { .lab5-card { aspect-ratio: auto; min-height: 320px; } }
        ::view-transition-group(*) { animation-duration: .35s; }
      `}</style>
    </main>
  );
}

// ------------------------------------------------------------- one line

function SentenceLine({line, first, cohorts, tree, onChange, onRemove}: {
  line: Line; first: boolean; cohorts: Record<string, Cohort>; tree: Icd10Tree; onChange: (l: Line) => void; onRemove: () => void;
}) {
  const [open, setOpen] = useState(false);
  const def = LINE[line.type];
  const label = (v: string) => line.type === 'icd' ? (tree.nodes.get(v)?.label || tree.nodes.get(v)?.code || v)
    : line.type === 'design' ? DESIGN_LABEL[v as DesignKey] : line.type === 'size' ? `${fmt(+v)}` : v;
  const joiner = line.mode === 'all' ? ' and ' : ' or ';
  return (
    <div className="lab5-line">
      {first && <span>I am looking for a study</span>}
      <span>{first ? def.first : def.next}</span>
      <span className="relative">
        <button type="button" className="lab5-blank" data-empty={line.values.length ? '0' : '1'} aria-haspopup="dialog" aria-expanded={open} onClick={() => setOpen(!open)}>
          {line.values.length ? line.values.map(label).join(joiner) : def.blank} <span aria-hidden className="text-[.6em] align-middle">▾</span>
        </button>
        {open && (
          <Popover onClose={() => setOpen(false)} className="top-full mt-2 left-0 w-[min(40rem,90vw)]">
            <Picker line={line} cohorts={cohorts} tree={tree} onChange={onChange} onDone={() => setOpen(false)} />
          </Popover>
        )}
      </span>
      {line.type === 'size' && <span>participants</span>}
      <button type="button" className="lab5-remove" aria-label={`Remove the line “${def.next}”`} onClick={onRemove}><X size={18} /></button>
    </div>
  );
}

function Popover({children, onClose, className = ''}: {children: React.ReactNode; onClose: () => void; className?: string}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // Outside the popover and its trigger (the popover's parent holds both).
    const down = (e: MouseEvent) => { const host = ref.current?.parentElement || ref.current; if (host && !host.contains(e.target as Node)) onClose(); };
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    document.addEventListener('mousedown', down); document.addEventListener('keydown', key);
    return () => { document.removeEventListener('mousedown', down); document.removeEventListener('keydown', key); };
  }, [onClose]);
  return (
    <div ref={ref} role="dialog" className={`absolute z-30 bg-base-100 rounded-xl shadow-xl border border-base-300 text-base font-normal tracking-normal leading-normal ${className}`}>
      {children}
    </div>
  );
}

// ------------------------------------------------------------- pickers

function Picker({line, cohorts, tree, onChange, onDone}: {line: Line; cohorts: Record<string, Cohort>; tree: Icd10Tree; onChange: (l: Line) => void; onDone: () => void}) {
  const def = LINE[line.type];
  const toggle = (v: string) => {
    if (def.single) { onChange({...line, values: line.values[0] === v ? [] : [v]}); onDone(); return; }
    onChange({...line, values: line.values.includes(v) ? line.values.filter(x => x !== v) : [...line.values, v]});
  };
  const footer = !def.single && (
    <div className="flex items-center gap-3 border-t border-base-300 px-4 py-2 text-sm">
      {line.values.length > 1 && (
        <div className="join">
          {(['any', 'all'] as const).map(m => (
            <button key={m} type="button" className={`join-item btn btn-xs ${line.mode === m ? 'btn-primary' : 'btn-ghost'}`} onClick={() => onChange({...line, mode: m})}>
              {m === 'any' ? 'Any of these' : 'All of these'}
            </button>
          ))}
        </div>
      )}
      {line.values.length > 0 && <button type="button" className="link link-hover opacity-70" onClick={() => onChange({...line, values: []})}>Clear</button>}
      <button type="button" className="btn btn-sm btn-primary ml-auto" onClick={onDone}>Done</button>
    </div>
  );
  const domain = CLOUD[line.type];
  return (
    <div className="flex flex-col max-h-[70vh]">
      {domain && <Cloud domain={domain} cohorts={cohorts} selected={line.values} onToggle={toggle} />}
      {line.type === 'icd' && <IcdList tree={tree} cohorts={cohorts} selected={line.values} onToggle={toggle} />}
      {line.type === 'design' && <OptionList options={(['rct', 'observational', 'other'] as DesignKey[]).map(d => [d, DESIGN_LABEL[d], Object.values(cohorts).filter(c => designOf(c) === d).length])} selected={line.values} onToggle={toggle} />}
      {line.type === 'size' && <OptionList options={SIZE_OPTIONS.map(s => [s, `${fmt(+s)} participants`, Object.values(cohorts).filter(c => (participants(c) || 0) >= +s).length])} selected={line.values} onToggle={toggle} />}
      {line.type === 'period' && <OptionList options={YEAR_OPTIONS.map(y => [y, y, Object.values(cohorts).filter(c => (yearOf(c.study_start) || 0) >= +y).length])} selected={line.values} onToggle={toggle} />}
      {line.type === 'country' && <OptionList options={COUNTRIES.map(([l]) => [l, l, Object.values(cohorts).filter(c => countriesOf(c).includes(l)).length] as [string, string, number]).filter(o => o[2] > 0)} selected={line.values} onToggle={toggle} />}
      {line.type === 'keyword' && <KeywordInput selected={line.values} onToggle={toggle} />}
      {footer}
    </div>
  );
}

function OptionList({options, selected, onToggle}: {options: [string, string, number][]; selected: string[]; onToggle: (v: string) => void}) {
  return (
    <ul className="menu p-2">
      {options.map(([v, l, n]) => (
        <li key={v}>
          <button type="button" className={selected.includes(v) ? 'active' : ''} onClick={() => onToggle(v)}>
            {l}<span className="ml-auto opacity-60 text-xs">{n} cohort{n === 1 ? '' : 's'}</span>
          </button>
        </li>
      ))}
      {options.length === 0 && <li className="p-3 opacity-60">No cohort reports this.</li>}
    </ul>
  );
}

function KeywordInput({selected, onToggle}: {selected: string[]; onToggle: (v: string) => void}) {
  const [q, setQ] = useState('');
  return (
    <div className="p-4 flex flex-col gap-3">
      <input autoFocus className="input input-bordered input-sm" placeholder="Type a word or phrase and press Enter" value={q}
             onChange={e => setQ(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && q.trim()) { onToggle(q.trim()); setQ(''); } }} />
      <div className="flex flex-wrap gap-1">{selected.map(s => <button key={s} type="button" className="badge badge-primary gap-1" onClick={() => onToggle(s)}>{s} <X size={10} /></button>)}</div>
      <p className="text-xs opacity-60">Looked for in the study metadata (objective, outcomes, inclusion and exclusion criteria…) and in every variable name and label.</p>
    </div>
  );
}

/** Word cloud of the domain's label phrases, sized by how many cohorts have each. */
function Cloud({domain, cohorts, selected, onToggle}: {domain: DomainKey; cohorts: Record<string, Cohort>; selected: string[]; onToggle: (v: string) => void}) {
  const vocab = useMemo(() => phraseVocabulary(cohorts, domain), [cohorts, domain]);
  const [q, setQ] = useState('');
  const [words, setWords] = useState<'all' | '1' | '2'>('all');
  const shown = useMemo(() => {
    const d = q.trim().toLowerCase();
    const f = vocab.filter(p => (words === 'all' || String(p.words) === words) && (!d || p.text.includes(d)));
    return f.slice(0, d ? 300 : 140).sort((a, b) => a.text.localeCompare(b.text));
  }, [vocab, q, words]);
  const max = Math.max(2, ...vocab.map(p => p.cohorts));
  const size = (p: Phrase) => 0.78 + 0.75 * (Math.log(p.cohorts) / Math.log(max));
  return (
    <>
      <div className="flex items-center gap-2 px-4 pt-4 pb-2">
        <input autoFocus className="input input-bordered input-sm flex-1" placeholder={`Filter ${vocab.length} phrases`} value={q} onChange={e => setQ(e.target.value)} />
        <div className="join">
          {([['all', 'All'], ['1', '1 word'], ['2', '2 words']] as const).map(([k, l]) => (
            <button key={k} type="button" className={`join-item btn btn-xs ${words === k ? 'btn-active' : 'btn-ghost'}`} onClick={() => setWords(k)}>{l}</button>
          ))}
        </div>
      </div>
      {selected.length > 0 && (
        <div className="flex flex-wrap gap-1 px-4 pb-2">
          {selected.map(s => <button key={s} type="button" className="badge badge-primary gap-1" onClick={() => onToggle(s)}>{s} <X size={10} /></button>)}
        </div>
      )}
      <div className="px-4 pb-4 overflow-y-auto flex flex-wrap gap-x-3 gap-y-1 items-baseline leading-tight">
        {shown.map(p => {
          const on = selected.includes(p.text);
          return (
            <button key={p.text} type="button" onClick={() => onToggle(p.text)} aria-pressed={on}
                    title={`${p.cohorts} cohort${p.cohorts === 1 ? '' : 's'} · ${p.vars} variable${p.vars === 1 ? '' : 's'}`}
                    className={`rounded px-1 transition-colors ${on ? 'bg-primary text-primary-content' : 'hover:bg-base-200'}`}
                    style={{fontSize: `${size(p)}rem`, fontWeight: p.cohorts > 1 ? 500 : 400, opacity: on ? 1 : 0.55 + 0.45 * (Math.log(p.cohorts) / Math.log(max))}}>
              {p.text}<sup className="ml-0.5 text-[0.55rem] opacity-60">{p.cohorts}</sup>
            </button>
          );
        })}
        {shown.length === 0 && <span className="opacity-60 text-sm">{vocab.length ? 'No phrase contains that.' : 'No cohort has variables in this domain yet.'}</span>}
      </div>
    </>
  );
}

/** The ICD-10 terms of the studies, as their tree (chapter, block, code). */
function IcdList({tree, cohorts, selected, onToggle}: {tree: Icd10Tree; cohorts: Record<string, Cohort>; selected: string[]; onToggle: (v: string) => void}) {
  const [q, setQ] = useState('');
  const counts = useMemo(() => {
    const m = new Map<string, number>();
    const cs = Object.values(cohorts);
    tree.nodes.forEach(n => m.set(n.key, cs.filter(c => cohortMatchesIcd10(c, new Set([n.key]), tree)).length));
    return m;
  }, [tree, cohorts]);
  const rows: [Icd10Node, number][] = [];
  const d = q.trim().toLowerCase();
  const matches = (n: Icd10Node): boolean => !d || `${n.label} ${n.code || ''}`.toLowerCase().includes(d) || n.children.some(matches);
  const walk = (n: Icd10Node, depth: number) => { if (!matches(n)) return; rows.push([n, depth]); n.children.forEach(c => walk(c, depth + 1)); };
  tree.roots.forEach(r => walk(r, 0));
  return (
    <>
      <div className="px-4 pt-4 pb-2"><input autoFocus className="input input-bordered input-sm w-full" placeholder="Filter the ICD-10 terms of the studies" value={q} onChange={e => setQ(e.target.value)} /></div>
      <ul className="px-2 pb-2 overflow-y-auto">
        {rows.map(([n, depth]) => {
          const on = selected.includes(n.key);
          return (
            <li key={n.key}>
              <button type="button" onClick={() => onToggle(n.key)} aria-pressed={on}
                      className={`w-full flex items-baseline gap-2 text-left rounded px-2 py-1 text-sm ${on ? 'bg-primary text-primary-content' : 'hover:bg-base-200'} ${depth === 0 ? 'font-semibold mt-1' : ''}`}
                      style={{paddingLeft: 8 + depth * 14}}>
                <span>{n.label || n.code}</span>
                {n.code && n.label && <span className="opacity-50 text-xs">{n.code}</span>}
                <span className="ml-auto opacity-60 text-xs">{counts.get(n.key)}</span>
              </button>
            </li>
          );
        })}
        {rows.length === 0 && <li className="p-3 opacity-60 text-sm">No ICD-10 term of the studies matches.</li>}
      </ul>
    </>
  );
}

// ------------------------------------------------------------------ cards

type Result = {c: Cohort; evals: Record<string, LineEval>; score: number; met: number; perfect: boolean};

const DOMAIN_COLORS: [DomainKey | 'other', string, string][] = [
  ['measurement', '#4f6bd8', 'Measurement'], ['observation', '#2aa39a', 'Observation'], ['drug', '#d1823a', 'Drug'], ['condition', '#c2566e', 'Condition'], ['other', '#a3a9b5', 'Other'],
];

function lineValueText(l: Line, tree: Icd10Tree) {
  const lab = (v: string) => l.type === 'icd' ? (tree.nodes.get(v)?.label || v) : l.type === 'design' ? DESIGN_LABEL[v as DesignKey] : l.type === 'size' ? `≥ ${fmt(+v)}` : l.type === 'period' ? `≥ ${v}` : v;
  return l.values.map(lab).join(l.mode === 'all' ? ' + ' : ' / ');
}

function CohortCard({r, lines, tree, stats, onOpen, onVar}: {
  r: Result; lines: Line[]; tree: Icd10Tree; stats?: Set<string> | 'loading'; onOpen: () => void; onVar: (name: string) => void;
}) {
  const c = r.c;
  const n = participants(c);
  const icdTerms = Array.from(new Set(cohortIcd10Entries(c).map(e => e.term).filter(Boolean)));
  const domains = useMemo(() => {
    const m: Record<string, number> = {};
    Object.values(c.variables || {}).forEach(v => { const k = domainKeyOf(v.omop_domain) || 'other'; m[k] = (m[k] || 0) + 1; });
    return m;
  }, [c]);
  const nVars = Object.keys(c.variables || {}).length;
  const vtName = `card-${c.cohort_id.replace(/[^a-zA-Z0-9_-]/g, '_')}`;
  const border = !lines.length ? 'border-base-300' : r.perfect ? 'border-emerald-500' : 'border-amber-400';

  return (
    <div role="button" tabIndex={0} onClick={onOpen} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onOpen(); } }}
         className={`lab5-card bg-base-100 rounded-2xl border-2 ${border} shadow-sm hover:shadow-md transition-shadow p-4 flex flex-col gap-2 cursor-pointer min-w-0 overflow-hidden`}
         style={{viewTransitionName: vtName} as React.CSSProperties} aria-label={`${c.cohort_id}, open the study`}>
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h3 className="text-lg font-semibold leading-tight truncate">{c.cohort_id}</h3>
          <span className="badge badge-outline badge-sm mt-1 max-w-full truncate" title={c.institution}>{c.institution}</span>
        </div>
        {lines.length > 0 && (
          <div className="flex flex-col items-end shrink-0">
            <span className={`text-xs font-semibold ${r.perfect ? 'text-emerald-600' : 'text-amber-600'}`}>{r.perfect ? 'Matches all' : `${r.met} of ${lines.length}`}</span>
            <span className="flex gap-0.5 mt-1">
              {lines.map(l => {
                const s = r.evals[l.id].status;
                return <span key={l.id} title={`${LINE[l.type].short}: ${lineValueText(l, tree)} — ${s === 'met' ? 'matches' : s === 'partial' ? 'partly' : 'no match'}`}
                             className={`w-4 h-1.5 rounded-full ${s === 'met' ? 'bg-emerald-500' : s === 'partial' ? 'bg-amber-400' : 'bg-base-300'}`} />;
              })}
            </span>
          </div>
        )}
      </div>

      <div className="flex flex-wrap gap-1 items-center text-xs">
        {c.morbidity && <span className="badge badge-ghost badge-sm max-w-full truncate">{c.morbidity}</span>}
        {c.study_design && <span className="badge badge-ghost badge-sm">{c.study_design}</span>}
        {n && <span className="badge badge-ghost badge-sm gap-1"><Users size={11} />{fmt(n)}</span>}
        <span className="inline-flex items-center gap-1" title={`Male ${c.male_percentage ?? '?'}% · Age ${c.age_group_inclusion || 'not reported'}`}>
          <GenderPieChart malePercentage={c.male_percentage} femalePercentage={c.female_percentage} size={18} />
          <AgeRangeWhisker ageRangeRaw={c.age_group_inclusion} width={48} height={18} />
        </span>
        {c.eda_version && <span className="badge badge-sm" style={{backgroundColor: '#dbeafe', color: '#1e3a8a', border: '1px solid #bfdbfe'}}>{c.eda_version === 'v1' ? 'profiling v1' : `profiling ${c.eda_version}`}</span>}
        {c.shuffled_sample_generated_at && <span className="badge badge-sm" style={{backgroundColor: '#dbeafe', color: '#1e3a8a', border: '1px solid #bfdbfe'}}>shuffled sample</span>}
        {!lines.length && icdTerms.slice(0, 3).map(t => <span key={t} className="badge badge-sm bg-amber-100 text-amber-800 border-amber-200">{t}</span>)}
        {!lines.length && icdTerms.length > 3 && <span className="text-xs opacity-60">+{icdTerms.length - 3}</span>}
      </div>

      {lines.length === 0 ? (
        <p className="text-sm opacity-75 line-clamp-6 flex-1">{c.study_objective || c.study_population || 'No study objective recorded.'}</p>
      ) : (
        <div className="flex-1 min-h-0 overflow-y-auto pr-1 flex flex-col gap-2 text-sm" onClick={e => e.stopPropagation()}>
          {lines.map(l => <Matches key={l.id} line={l} e={r.evals[l.id]} tree={tree} stats={stats} onVar={onVar} />)}
        </div>
      )}

      <div className="mt-auto pt-1">
        <div className="flex h-1.5 rounded-full overflow-hidden bg-base-200" title={DOMAIN_COLORS.map(([k, , l]) => `${l}: ${domains[k] || 0}`).join(' · ')}>
          {nVars > 0 && DOMAIN_COLORS.map(([k, col]) => domains[k] ? <span key={k} style={{width: `${(domains[k] / nVars) * 100}%`, background: col}} /> : null)}
        </div>
        <div className="flex justify-between text-[11px] opacity-60 mt-1">
          <span>{nVars ? `${fmt(nVars)} variables` : 'No data dictionary'}</span>
          <span>{[yearOf(c.study_start), yearOf(c.study_end)].some(Boolean) ? `${yearOf(c.study_start) ?? '?'}–${yearOf(c.study_end) ?? '…'}` : ''}</span>
        </div>
      </div>
    </div>
  );
}

function Matches({line, e, tree, stats, onVar}: {line: Line; e: LineEval; tree: Icd10Tree; stats?: Set<string> | 'loading'; onVar: (name: string) => void}) {
  const [all, setAll] = useState(false);
  const vars = all ? e.vars : e.vars.slice(0, 4);
  return (
    <div className={e.status === 'missed' ? 'opacity-50' : ''}>
      <div className="text-xs font-semibold flex gap-1 items-baseline">
        <span className={e.status === 'met' ? 'text-emerald-600' : e.status === 'partial' ? 'text-amber-600' : ''}>{e.status === 'missed' ? '✕' : '✓'}</span>
        <span className="opacity-70">{LINE[line.type].short}</span>
        <span className="truncate">{lineValueText(line, tree)}</span>
      </div>
      {e.status === 'missed' && <div className="text-xs opacity-70 pl-3">No match</div>}
      {e.meta.slice(0, 3).map((m, i) => (
        <div key={i} className="text-xs pl-3 leading-snug"><span className="opacity-60">{m.label}:</span> {m.term ? <Hl text={m.text} term={m.term} /> : m.text}</div>
      ))}
      {vars.map(v => {
        const hasStats = stats instanceof Set && stats.has(v.name.toLowerCase().trim());
        return (
          <div key={v.name} className="flex items-center gap-1.5 pl-3 text-xs leading-snug group">
            <code className="font-mono text-[11px] bg-base-200 rounded px-1 truncate max-w-[40%]" title={v.name}>{v.name}</code>
            <span className="truncate flex-1" title={v.label}><Hl text={v.label} term={v.phrase} /></span>
            {v.visitLabel && v.visitLabel !== '–' && <span className="opacity-50 shrink-0">{v.visitLabel}</span>}
            <button type="button" onClick={() => onVar(v.name)} className={`btn btn-ghost btn-xs px-1 min-h-0 h-5 shrink-0 ${hasStats ? 'text-primary' : 'opacity-60'}`}
                    aria-label={hasStats ? `Summary statistics of ${v.name}` : `Details of ${v.name}`} title={hasStats ? 'Summary statistics' : stats === 'loading' ? 'Checking for statistics… (details for now)' : 'Variable details'}>
              {hasStats ? <BarChart2 size={13} /> : <Info size={13} />}
            </button>
          </div>
        );
      })}
      {e.vars.length > 4 && <button type="button" className="text-xs link link-hover pl-3 opacity-70" onClick={() => setAll(!all)}>{all ? 'Fewer' : `+${e.vars.length - 4} more variables`}</button>}
    </div>
  );
}

const Hl = ({text, term}: {text: string; term: string}) => {
  const words = term.toLowerCase().split(/\s+/).filter(Boolean);
  const i = text.toLowerCase().indexOf(term.toLowerCase());
  if (i >= 0) return <>{text.slice(0, i)}<mark className="bg-yellow-200 dark:bg-yellow-700 rounded px-0.5">{text.slice(i, i + term.length)}</mark>{text.slice(i + term.length)}</>;
  const j = words.length ? text.toLowerCase().indexOf(words[0]) : -1;
  if (j >= 0) return <>{text.slice(0, j)}<mark className="bg-yellow-200 dark:bg-yellow-700 rounded px-0.5">{text.slice(j, j + words[0].length)}</mark>{text.slice(j + words[0].length)}</>;
  return <>{text}</>;
};

// --------------------------------------------------------- variable detail

function VariableDetail({cohortId, name, v, onClose}: {cohortId: string; name: string; v: Variable; onClose: () => void}) {
  const rows: [string, any][] = [
    ['Label', v.var_label], ['Kind', variableKind(v)], ['Type', v.var_type], ['Units', v.units], ['Min / max', v.min || v.max ? `${v.min ?? '?'} – ${v.max ?? '?'}` : ''],
    ['Values', v.count != null ? `${fmt(v.count)} recorded${v.na ? `, ${fmt(v.na)} missing` : ''}` : ''], ['Visit', v.visit_concept_name || v.visits],
    ['Concept', v.concept_name ? `${v.concept_name}${v.concept_code ? ` (${v.concept_code})` : ''}` : ''], ['OMOP domain', v.omop_domain], ['Definition', v.definition], ['Formula', v.formula],
  ];
  return (
    <div className="modal modal-open" onClick={onClose}>
      <div className="modal-box max-w-xl" onClick={e => e.stopPropagation()}>
        <div className="flex justify-between items-start gap-4">
          <div><h3 className="font-bold text-lg">{name}</h3><p className="text-sm opacity-60">{cohortId} · no summary statistics available</p></div>
          <button type="button" className="btn btn-sm btn-circle" aria-label="Close" onClick={onClose}>✕</button>
        </div>
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm mt-4">
          {rows.filter(([, x]) => x !== undefined && x !== null && x !== '').map(([k, x]) => (
            <React.Fragment key={k}><dt className="opacity-60">{k}</dt><dd>{String(x)}</dd></React.Fragment>
          ))}
        </dl>
        {v.categories?.length > 0 && (
          <div className="mt-4">
            <div className="text-sm font-semibold mb-1">Categories</div>
            <ul className="text-sm grid grid-cols-[auto_1fr] gap-x-3">
              {v.categories.map(cat => <React.Fragment key={cat.value}><li className="font-mono opacity-70">{cat.value}</li><li>{cat.label}{cat.mapped_label ? <span className="opacity-50"> → {cat.mapped_label}</span> : null}</li></React.Fragment>)}
            </ul>
          </div>
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------- overlay

function StudyOverlay({r, lines, tree, onClose, onVar, stats}: {r: Result; lines: Line[]; tree: Icd10Tree; onClose: () => void; onVar: (name: string) => void; stats?: Set<string> | 'loading'}) {
  const c = r.c;
  const [tab, setTab] = useState<'overview' | 'variables' | 'analyses'>('overview');
  const [domains, setDomains] = useState<Set<string>>(new Set());
  const [types, setTypes] = useState<Set<string>>(new Set());
  const [cats, setCats] = useState<Set<string>>(new Set());
  const [visits, setVisits] = useState<Set<string>>(new Set());
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    document.addEventListener('keydown', key);
    const prev = document.body.style.overflow; document.body.style.overflow = 'hidden';
    return () => { document.removeEventListener('keydown', key); document.body.style.overflow = prev; };
  }, [onClose]);
  const icd = cohortIcd10Entries(c);
  return (
    <div className="fixed inset-0 z-40 bg-black/40 flex items-start justify-center p-4 md:p-10" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-label={c.cohort_id} className="bg-base-100 rounded-2xl shadow-2xl w-full max-w-6xl max-h-full flex flex-col overflow-hidden" onClick={e => e.stopPropagation()}>
        <header className="flex items-start gap-4 px-6 pt-5 pb-3 border-b border-base-300">
          <div className="min-w-0">
            <h2 className="text-2xl font-semibold">{c.cohort_id}</h2>
            <p className="text-sm opacity-70">{c.institution}</p>
          </div>
          <div className="tabs tabs-boxed ml-auto">
            <button type="button" className={`tab ${tab === 'overview' ? 'tab-active' : ''}`} onClick={() => setTab('overview')}>Overview</button>
            <button type="button" className={`tab ${tab === 'variables' ? 'tab-active' : ''}`} onClick={() => setTab('variables')}>Variables ({Object.keys(c.variables || {}).length})</button>
            {c.eda_version && <button type="button" className={`tab ${tab === 'analyses' ? 'tab-active' : ''}`} onClick={() => setTab('analyses')}>Profiling</button>}
          </div>
          <button type="button" className="btn btn-sm btn-circle" aria-label="Close" onClick={onClose}>✕</button>
        </header>
        <div className="overflow-y-auto px-6 py-5">
          {tab === 'overview' && (
            <div className="grid md:grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)] gap-8">
              <div className="flex flex-col gap-4">
                {lines.length > 0 && (
                  <div>
                    <h3 className="font-semibold mb-2">{r.perfect ? 'Matches every line' : `Matches ${r.met} of ${lines.length} lines`}</h3>
                    <div className="flex flex-col gap-2 text-sm">{lines.map(l => <Matches key={l.id} line={l} e={r.evals[l.id]} tree={tree} stats={stats} onVar={onVar} />)}</div>
                  </div>
                )}
                {icd.length > 0 && (
                  <div>
                    <h3 className="font-semibold mb-1">Morbidity (ICD-10)</h3>
                    <div className="flex flex-wrap gap-1">{icd.map(e => <span key={e.key} className="badge badge-sm bg-amber-100 text-amber-800 border-amber-200">{e.term}{e.code ? ` · ${e.code}` : ''}</span>)}</div>
                  </div>
                )}
                <div className="text-xs opacity-60">
                  Dictionary updated {isoToDmy(c.dictionary_updated_at) || 'not available'}{c.eda_updated_at ? ` · profiling ${isoToDmy(c.eda_updated_at)}` : ''}{c.shuffled_sample_generated_at ? ` · shuffled sample ${isoToDmy(c.shuffled_sample_generated_at)}` : ''}
                </div>
              </div>
              <dl className="grid grid-cols-[auto_1fr] gap-x-5 gap-y-1.5 text-sm">
                {META.filter(([f]) => c[f] && String(c[f]).trim()).map(([f, label]) => (
                  <React.Fragment key={String(f)}><dt className="opacity-60">{label}</dt><dd className="whitespace-pre-line">{String(c[f])}</dd></React.Fragment>
                ))}
              </dl>
            </div>
          )}
          {tab === 'variables' && (
            <VariablesList cohortId={c.cohort_id} selectedOMOPDomains={domains} selectedDataTypes={types} selectedCategoryTypes={cats} selectedVisitTypes={visits}
                           onOMOPDomainsChange={setDomains} onDataTypesChange={setTypes} onCategoryTypesChange={setCats} onVisitTypesChange={setVisits}
                           onResetFilters={() => { setDomains(new Set()); setTypes(new Set()); setCats(new Set()); setVisits(new Set()); }} />
          )}
          {tab === 'analyses' && <EdaDashboard cohortId={c.cohort_id} />}
        </div>
      </div>
    </div>
  );
}
