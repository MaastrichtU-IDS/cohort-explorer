'use client';

// Explore prototype v4 — "Atlas".
// No query language: every facet is a small chart you act on directly. Drag
// across the participants or start-year histograms to brush a range, click
// bars to pick designs, morbidities and countries, add measures from the
// concept catalogue. Facets cross-filter: each chart's dark bars count the
// cohorts that pass all the *other* facets, the light bars all cohorts.
// The cohorts are drawn as study-period traces on ECG paper (bar length = study
// period, thickness = participants on a log scale, colour = design), and each
// row opens to a fingerprint of its data dictionary: OMOP domain × visit.

import React, {useMemo, useRef, useState} from 'react';
import Head from 'next/head';
import Link from 'next/link';
import {useCohorts} from '@/components/CohortsContext';
import {Cohort} from '@/types';
import {buildIcd10Tree, cohortMatchesIcd10} from '@/components/Icd10FilterTree';
import {
  COUNTRIES, Criterion, DESIGN_LABEL, DesignKey, Evaluation, VisitReq, conceptCatalog, designOf, evaluate, participants,
  varIndex, visitOf, yearOf, VISIT_SHORT, compact, termIn,
} from '@/components/explore-lab/criteria';
import {LabSwitcher, Segmented, StatusGlyph, defaultCriterion, fontHref} from '@/components/explore-lab/LabUI';

type Range = [number, number] | null;
const NOW = new Date().getFullYear();
const Y0 = 1985, Y1 = NOW + 1;
const LOG0 = 1, LOG1 = 5.2; // 10 … ~160k participants
const fmt = (n: number) => n.toLocaleString('en-GB');
const DESIGN_COLOR: Record<DesignKey | 'none', string> = {rct: 'var(--ink-red)', observational: 'var(--graphite)', other: 'var(--muted)', none: 'var(--muted)'};

const countriesOf = (c: Cohort): string[] => {
  const loc = String(c.population_location || '');
  if (!loc.trim()) return [];
  const sp = ' ' + loc.toLowerCase().replace(/[^a-z0-9]+/g, ' ') + ' ', cp = compact(loc);
  return COUNTRIES.filter(([, , terms]) => terms.some(t => termIn(sp, cp, t))).map(([label]) => label);
};

export default function CohortsV4() {
  const {cohortsData, isLoading} = useCohorts();
  const cohorts: Record<string, Cohort> = cohortsData || {};
  const list = useMemo(() => Object.values(cohorts).map(c => ({
    c, id: c.cohort_id, n: participants(c), start: yearOf(c.study_start), end: yearOf(c.study_end),
    design: designOf(c), countries: countriesOf(c), ongoing: String(c.study_ongoing || '').toLowerCase().startsWith('y'),
  })), [cohorts]);
  const catalog = useMemo(() => conceptCatalog(cohorts), [cohorts]);
  const tree = useMemo(() => buildIcd10Tree(Object.values(cohorts)), [cohorts]);

  const [sizeR, setSizeR] = useState<Range>(null);
  const [yearR, setYearR] = useState<Range>(null);
  const [keepUnknown, setKeepUnknown] = useState(true);
  const [designs, setDesigns] = useState<Set<string>>(new Set());
  const [morb, setMorb] = useState<Set<string>>(new Set());
  const [countries, setCountries] = useState<Set<string>>(new Set());
  const [res, setRes] = useState<Set<string>>(new Set());
  const [measures, setMeasures] = useState<(Criterion & {kind: 'variable'})[]>([]);
  const [mq, setMq] = useState('');
  const [name, setName] = useState('');
  const [sort, setSort] = useState<'start' | 'n' | 'name'>('start');
  const [ghosts, setGhosts] = useState(false);
  const [open, setOpen] = useState<Set<string>>(new Set());

  type Row = typeof list[number];
  const measureEval = useMemo(() => {
    const m: Record<string, Record<string, Evaluation>> = {};
    list.forEach(r => { m[r.id] = {}; measures.forEach(cr => { m[r.id][cr.id] = evaluate(r.c, cr); }); });
    return m;
  }, [list, measures]);

  const facets: Record<string, (r: Row) => boolean> = {
    size: r => !sizeR || (r.n === null ? keepUnknown : Math.log10(r.n) >= sizeR[0] && Math.log10(r.n) <= sizeR[1]),
    year: r => !yearR || (r.start === null ? keepUnknown : r.start >= yearR[0] && r.start <= yearR[1]),
    design: r => !designs.size || designs.has(r.design || 'none'),
    morb: r => !morb.size || cohortMatchesIcd10(r.c, morb, tree),
    country: r => !countries.size || r.countries.some(c => countries.has(c)),
    res: r => (!res.has('eda') || !!r.c.eda_version) && (!res.has('sample') || !!r.c.shuffled_sample_generated_at),
    measures: r => measures.every(cr => measureEval[r.id]?.[cr.id]?.status === 'met'),
    name: r => !name.trim() || `${r.id} ${r.c.institution}`.toLowerCase().includes(name.trim().toLowerCase()),
  };
  const passExcept = (r: Row, skip?: string) => Object.entries(facets).every(([k, f]) => k === skip || f(r));
  const shown = list.filter(r => passExcept(r));
  const pool = (skip: string) => list.filter(r => passExcept(r, skip));

  const sorted = [...(ghosts ? list : shown)].sort((a, b) =>
    sort === 'n' ? (b.n || 0) - (a.n || 0) : sort === 'name' ? a.id.localeCompare(b.id) : (a.start ?? 9999) - (b.start ?? 9999) || a.id.localeCompare(b.id));
  const dated = sorted.filter(r => r.start !== null || r.end !== null);
  const undated = sorted.filter(r => r.start === null && r.end === null);
  const shownIds = new Set(shown.map(r => r.id));

  // Facet data
  const sizeBins = useMemo(() => binsOf(16, LOG0, LOG1), []);
  const yearBins = useMemo(() => binsOf(Math.ceil((Y1 - Y0) / 2), Y0, Y1), []);
  const sizePool = pool('size'), yearPool = pool('year');
  const sizeHist = sizeBins.map(([a, b]) => ({a, b, all: list.filter(r => r.n && inBin(Math.log10(r.n), a, b, LOG1)).length, cur: sizePool.filter(r => r.n && inBin(Math.log10(r.n), a, b, LOG1)).length}));
  const yearHist = yearBins.map(([a, b]) => ({a, b, all: list.filter(r => r.start !== null && inBin(r.start, a, b, Y1)).length, cur: yearPool.filter(r => r.start !== null && inBin(r.start, a, b, Y1)).length}));

  const designPool = pool('design');
  const designBars = (['rct', 'observational', 'other', 'none'] as const).map(k => ({
    key: k, label: k === 'none' ? 'Not reported' : DESIGN_LABEL[k], all: list.filter(r => (r.design || 'none') === k).length, cur: designPool.filter(r => (r.design || 'none') === k).length,
  })).filter(b => b.all > 0);

  const morbPool = pool('morb');
  const morbBars = useMemo(() => Array.from(tree.nodes.values())
    .filter(n => (n.code && n.code.length === 3) || n.key.startsWith('term:'))
    .map(n => ({key: n.key, label: n.label || n.code || '', code: n.code, all: list.filter(r => cohortMatchesIcd10(r.c, new Set([n.key]), tree)).length}))
    .sort((a, b) => b.all - a.all), [tree, list]);
  const [allMorb, setAllMorb] = useState(false);

  const countryPool = pool('country');
  const countryBars = COUNTRIES.map(([label]) => ({key: label, label, all: list.filter(r => r.countries.includes(label)).length, cur: countryPool.filter(r => r.countries.includes(label)).length}))
    .filter(b => b.all > 0).sort((a, b) => b.all - a.all);

  const measurePool = pool('measures');
  const mSugg = useMemo(() => {
    const q = mq.trim().toLowerCase();
    return (q ? catalog.filter(c => c.label.toLowerCase().includes(q)) : catalog).slice(0, 8);
  }, [catalog, mq]);
  const addMeasure = (label: string) => {
    setMeasures([...measures, defaultCriterion('variable', {label, terms: [label]} as any) as any]);
    setMq('');
  };

  const anyFilter = sizeR || yearR || designs.size || morb.size || countries.size || res.size || measures.length || name.trim();
  const clearAll = () => { setSizeR(null); setYearR(null); setDesigns(new Set()); setMorb(new Set()); setCountries(new Set()); setRes(new Set()); setMeasures([]); setName(''); };
  const toggleIn = (s: Set<string>, set: (s: Set<string>) => void, k: string) => { const n = new Set(s); n.has(k) ? n.delete(k) : n.add(k); set(n); };
  const toggleRow = (id: string) => setOpen(prev => { const n = new Set(prev); n.has(id) ? n.delete(id) : n.add(id); return n; });

  return (
    <main className="lab4 min-h-screen">
      <Head>
        <title>Explore · Atlas</title>
        <link rel="stylesheet" href={fontHref(['Archivo:wght@400;500;600;700', 'Archivo+Narrow:wght@500;600'])} />
      </Head>

      <div className="lab4-grid">
        {/* Facets */}
        <aside className="lab4-facets" aria-label="Filters">
          <div className="lab4-headline">
            <span className="lab4-count">{shown.length}</span>
            <span> of {list.length} cohorts</span>
            {anyFilter ? <button type="button" className="lab4-clear" onClick={clearAll}>Clear all</button> : null}
          </div>
          <input className="lab4-input" placeholder="Cohort or institution name" value={name} onChange={e => setName(e.target.value)} aria-label="Filter by cohort or institution name" />

          <Facet title="Participants" hint={sizeR ? `${fmt(Math.round(10 ** sizeR[0]))} – ${fmt(Math.round(10 ** sizeR[1]))}` : 'drag to select a range'} onClear={sizeR ? () => setSizeR(null) : undefined}>
            <Hist bins={sizeHist} lo={LOG0} hi={LOG1} range={sizeR} onRange={setSizeR} ticks={[[1, '10'], [2, '100'], [3, '1k'], [4, '10k'], [5, '100k']]} snap={v => Math.round(v * 10) / 10} />
          </Facet>
          <Facet title="Study start" hint={yearR ? `${yearR[0]} – ${yearR[1]}` : 'drag to select years'} onClear={yearR ? () => setYearR(null) : undefined}>
            <Hist bins={yearHist} lo={Y0} hi={Y1} range={yearR} onRange={r => setYearR(r && [Math.round(r[0]), Math.round(r[1])])} ticks={[[1990, '1990'], [2000, '2000'], [2010, '2010'], [2020, '2020']]} snap={Math.round} />
          </Facet>
          {(sizeR || yearR) && (
            <label className="lab4-check">
              <input type="checkbox" checked={keepUnknown} onChange={e => setKeepUnknown(e.target.checked)} />
              Keep cohorts that do not report size or dates
            </label>
          )}

          <Facet title="Design" onClear={designs.size ? () => setDesigns(new Set()) : undefined}>
            <Bars items={designBars} selected={designs} onToggle={k => toggleIn(designs, setDesigns, k)} color={k => DESIGN_COLOR[k as DesignKey]} />
          </Facet>

          <Facet title="Morbidity (ICD-10)" onClear={morb.size ? () => setMorb(new Set()) : undefined}>
            <Bars items={(allMorb ? morbBars : morbBars.slice(0, 8)).map(b => ({...b, cur: morbPool.filter(r => cohortMatchesIcd10(r.c, new Set([b.key]), tree)).length, suffix: b.code || undefined}))}
                  selected={morb} onToggle={k => toggleIn(morb, setMorb, k)} />
            {morbBars.length > 8 && <button type="button" className="lab4-more" onClick={() => setAllMorb(!allMorb)}>{allMorb ? 'Fewer' : `All ${morbBars.length}`}</button>}
          </Facet>

          <Facet title="Measured" hint="every measure must be present" onClear={measures.length ? () => setMeasures([]) : undefined}>
            <div className="flex flex-col gap-2">
              {measures.map(m => {
                const cur = measurePool.filter(r => evaluate(r.c, m).status === 'met').length;
                return (
                  <div key={m.id} className="lab4-measure">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-medium" title={m.terms.join(', ')}>{m.label}</span>
                      <span className="lab4-narrow" style={{color: 'var(--muted)'}}>{cur}</span>
                      <button type="button" aria-label={`Remove ${m.label}`} className="lab4-x" onClick={() => setMeasures(measures.filter(x => x.id !== m.id))}>×</button>
                    </div>
                    <Segmented<VisitReq> label={`Visits for ${m.label}`} value={m.visit}
                                         onChange={v => setMeasures(measures.map(x => (x.id === m.id ? {...x, visit: v} : x)))}
                                         options={[['any', 'Any'], ['baseline', 'BL'], ['followup', 'FU'], ['both', 'BL+FU']]} />
                  </div>
                );
              })}
              <input className="lab4-input" placeholder="Add a measure, e.g. ejection fraction" value={mq} onChange={e => setMq(e.target.value)}
                     onKeyDown={e => { if (e.key === 'Enter' && mq.trim()) addMeasure(mSugg[0]?.label || mq.trim()); }} aria-label="Add a measure" />
              {(mq || !measures.length) && (
                <div className="flex flex-col">
                  {mSugg.map(s => (
                    <button key={s.label} type="button" className="lab4-sugg" onClick={() => addMeasure(s.label)}>
                      <span className="truncate">{s.label}</span><span>{s.cohorts}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </Facet>

          {countryBars.length > 0 && (
            <Facet title="Country" onClear={countries.size ? () => setCountries(new Set()) : undefined}>
              <Bars items={countryBars} selected={countries} onToggle={k => toggleIn(countries, setCountries, k)} />
            </Facet>
          )}

          <Facet title="Resources">
            {[['eda', 'Variable profiling', (c: Cohort) => !!c.eda_version], ['sample', 'Shuffled sample', (c: Cohort) => !!c.shuffled_sample_generated_at]].map(([k, label, f]: any) => (
              <label key={k} className="lab4-check">
                <input type="checkbox" checked={res.has(k)} onChange={() => toggleIn(res, setRes, k)} />
                {label} <span style={{color: 'var(--muted)'}}>({pool('res').filter(r => f(r.c)).length})</span>
              </label>
            ))}
          </Facet>
        </aside>

        {/* Traces */}
        <section className="lab4-main">
          <div className="lab4-toolbar">
            <LabSwitcher />
            <div className="flex items-center gap-3 ml-auto text-xs">
              <Segmented<'start' | 'n' | 'name'> label="Sort" value={sort} onChange={setSort} options={[['start', 'By start'], ['n', 'By size'], ['name', 'By name']]} />
              <label className="lab4-check !m-0"><input type="checkbox" checked={ghosts} onChange={e => setGhosts(e.target.checked)} /> Show filtered-out</label>
            </div>
          </div>
          <div className="lab4-paper">
            {isLoading && !list.length && <p className="p-4">Loading cohorts…</p>}
            <Axis />
            {dated.map(r => <Trace key={r.id} r={r} dim={!shownIds.has(r.id)} open={open.has(r.id)} onToggle={() => toggleRow(r.id)} measures={measures} evals={measureEval[r.id]} />)}
            {undated.length > 0 && <div className="lab4-sep">No study dates reported</div>}
            {undated.map(r => <Trace key={r.id} r={r} dim={!shownIds.has(r.id)} open={open.has(r.id)} onToggle={() => toggleRow(r.id)} measures={measures} evals={measureEval[r.id]} />)}
            {!sorted.length && list.length > 0 && <p className="p-6">No cohort passes every filter. Clear one of them on the left.</p>}
          </div>
          <div className="lab4-legend">
            <span><i style={{background: 'var(--ink-red)'}} /> RCT</span>
            <span><i style={{background: 'var(--graphite)'}} /> Observational</span>
            <span><i style={{background: 'var(--muted)'}} /> Other / not reported</span>
            <span>Bar thickness: participants (log scale). Fading end: ongoing.</span>
          </div>
        </section>
      </div>

      <style jsx global>{`
        .lab4 {
          --paper: #fff7f4; --grid-minor: #f9e1da; --grid-major: #f1c3b7; --ink-red: #b3202a; --graphite: #2c2b30; --muted: #8a7a75; --line: #ecc9bf; --surface: #fffcfb;
          --lab-ink: var(--graphite); --lab-surface: var(--surface); --lab-muted: var(--muted); --lab-line: var(--line); --lab-accent: var(--ink-red);
          --st-met: var(--ink-red); --st-partial: #d48a2c; --st-missed: #8a7a75; --st-unknown: #c8b4ae;
          background: var(--paper); color: var(--graphite); font-family: 'Archivo', ui-sans-serif, system-ui, sans-serif;
        }
        html[data-theme='dark'] .lab4 {
          --paper: #1b1515; --grid-minor: #2a1f1d; --grid-major: #3d2a26; --ink-red: #ff6b6b; --graphite: #ece4e2; --muted: #a8968f; --line: #43302c; --surface: #221a19;
          --st-unknown: #5a4844;
        }
        .lab4-narrow { font-family: 'Archivo Narrow', 'Arial Narrow', sans-serif; font-weight: 600; font-variant-numeric: tabular-nums; }
        .lab4-grid { display: grid; grid-template-columns: 300px minmax(0, 1fr); min-height: calc(100vh - 140px); }
        .lab4-facets { background: var(--surface); border-right: 1px solid var(--line); padding: 18px 18px 60px; display: flex; flex-direction: column; gap: 4px; position: sticky; top: 0; align-self: start; max-height: 100vh; overflow-y: auto; }
        .lab4-headline { font-size: .95rem; display: flex; align-items: baseline; gap: 2px; margin-bottom: 8px; }
        .lab4-count { font-family: 'Archivo Narrow', sans-serif; font-weight: 600; font-size: 1.9rem; color: var(--ink-red); font-variant-numeric: tabular-nums; line-height: 1; margin-right: 4px; }
        .lab4-clear { margin-left: auto; font-size: .76rem; color: var(--ink-red); text-decoration: underline; }
        .lab4-input { width: 100%; font-size: .84rem; padding: 6px 9px; border: 1px solid var(--line); border-radius: 4px; background: var(--paper); color: var(--graphite); outline: none; }
        .lab4-input:focus-visible { border-color: var(--ink-red); }
        .lab4 button:focus-visible, .lab4 input:focus-visible { outline: 2px solid var(--ink-red); outline-offset: 1px; }
        .lab4-facet { border-top: 1px solid var(--line); padding: 12px 0 8px; margin-top: 6px; }
        .lab4-facet h2 { font-size: .82rem; font-weight: 600; display: flex; align-items: baseline; gap: 8px; margin-bottom: 8px; }
        .lab4-facet h2 small { font-weight: 400; color: var(--muted); font-size: .74rem; }
        .lab4-facet h2 button { margin-left: auto; font-weight: 400; font-size: .72rem; color: var(--ink-red); }
        .lab4-bar { display: grid; grid-template-columns: 1fr 34px; gap: 8px; align-items: center; width: 100%; text-align: left; font-size: .8rem; padding: 2px 0; }
        .lab4-bar-track { position: relative; height: 18px; display: flex; align-items: center; }
        .lab4-bar-all, .lab4-bar-cur { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 2px; }
        .lab4-bar-all { background: var(--grid-minor); }
        .lab4-bar-label { position: relative; padding-left: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .lab4-bar[aria-pressed='true'] .lab4-bar-label { font-weight: 600; }
        .lab4-bar[aria-pressed='true'] { box-shadow: inset 3px 0 0 var(--ink-red); padding-left: 4px; }
        .lab4-more { font-size: .74rem; color: var(--ink-red); text-decoration: underline; margin-top: 4px; }
        .lab4-check { display: flex; gap: 6px; align-items: center; font-size: .8rem; margin: 4px 0; }
        .lab4-check input { accent-color: var(--ink-red); }
        .lab4-measure { border: 1px solid var(--line); border-radius: 5px; padding: 6px 8px; display: flex; flex-direction: column; gap: 5px; font-size: .82rem; background: var(--paper); }
        .lab4-x { color: var(--muted); padding: 0 3px; }
        .lab4-sugg { display: flex; justify-content: space-between; gap: 8px; font-size: .78rem; padding: 2px 4px; text-align: left; border-radius: 3px; }
        .lab4-sugg span:last-child { color: var(--muted); font-variant-numeric: tabular-nums; }
        .lab4-sugg:hover { background: var(--grid-minor); }
        .lab4-main { min-width: 0; padding: 14px 22px 60px; }
        .lab4-toolbar { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 10px; }
        .lab4-paper {
          border: 1px solid var(--grid-major); border-radius: 4px; padding-bottom: 8px;
          background-color: var(--paper);
          background-image: linear-gradient(var(--grid-major) 1px, transparent 1px), linear-gradient(90deg, var(--grid-major) 1px, transparent 1px),
                            linear-gradient(var(--grid-minor) 1px, transparent 1px), linear-gradient(90deg, var(--grid-minor) 1px, transparent 1px);
          background-size: 30px 30px, 30px 30px, 6px 6px, 6px 6px;
        }
        .lab4-row { display: grid; grid-template-columns: 200px minmax(0, 1fr) auto 64px; gap: 10px; align-items: center; min-height: 24px; padding: 0 12px; width: 100%; text-align: left; font-size: .82rem; }
        .lab4-row:hover { background: color-mix(in srgb, var(--surface) 75%, transparent); }
        .lab4-row[data-dim='1'] { opacity: .28; }
        .lab4-rowname { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-weight: 500; }
        .lab4-track { position: relative; height: 24px; }
        .lab4-axis { display: grid; grid-template-columns: 200px minmax(0, 1fr) auto 64px; gap: 10px; padding: 6px 12px 4px; position: sticky; top: 0; background: color-mix(in srgb, var(--paper) 92%, transparent); z-index: 1; border-bottom: 1px solid var(--grid-major); }
        .lab4-axis-track { position: relative; height: 14px; font-size: .68rem; color: var(--muted); }
        .lab4-axis-track span { position: absolute; transform: translateX(-50%); font-variant-numeric: tabular-nums; }
        .lab4-sep { padding: 14px 12px 4px; font-size: .74rem; color: var(--muted); border-bottom: 1px dashed var(--grid-major); }
        .lab4-detail { margin: 2px 12px 10px 12px; padding: 12px 14px; background: var(--surface); border: 1px solid var(--line); border-radius: 4px; display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 22px; font-size: .8rem; }
        .lab4-legend { display: flex; gap: 18px; flex-wrap: wrap; font-size: .74rem; color: var(--muted); margin-top: 10px; }
        .lab4-legend i { display: inline-block; width: 14px; height: 5px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }
        @media (max-width: 900px) { .lab4-grid { grid-template-columns: 1fr; } .lab4-facets { position: static; max-height: none; } .lab4-row, .lab4-axis { grid-template-columns: 120px minmax(0, 1fr) auto 50px; } }
        @media (prefers-reduced-motion: no-preference) { .lab4-detail { animation: lab4-open .16s ease-out; } }
        @keyframes lab4-open { from { opacity: 0; } to { opacity: 1; } }
      `}</style>
    </main>
  );
}

// ---------------------------------------------------------------- pieces

function binsOf(k: number, lo: number, hi: number): [number, number][] {
  const w = (hi - lo) / k;
  return Array.from({length: k}, (_, i) => [lo + i * w, lo + (i + 1) * w] as [number, number]);
}
const inBin = (v: number, a: number, b: number, hi: number) => v >= a && (v < b || (b >= hi && v <= b));

function Facet({title, hint, onClear, children}: {title: string; hint?: string; onClear?: () => void; children: React.ReactNode}) {
  return (
    <div className="lab4-facet">
      <h2>{title}{hint && <small>{hint}</small>}{onClear && <button type="button" onClick={onClear}>clear</button>}</h2>
      {children}
    </div>
  );
}

function Bars({items, selected, onToggle, color}: {
  items: {key: string; label: string; all: number; cur: number; suffix?: string}[]; selected: Set<string>; onToggle: (k: string) => void; color?: (k: string) => string;
}) {
  const max = Math.max(1, ...items.map(i => i.all));
  return (
    <div className="flex flex-col">
      {items.map(i => (
        <button key={i.key} type="button" className="lab4-bar" aria-pressed={selected.has(i.key)} onClick={() => onToggle(i.key)}
                title={`${i.label}${i.suffix ? ` (${i.suffix})` : ''}: ${i.cur} with the other filters, ${i.all} in all`}>
          <span className="lab4-bar-track">
            <span className="lab4-bar-all" style={{width: `${(i.all / max) * 100}%`}} />
            <span className="lab4-bar-cur" style={{width: `${(i.cur / max) * 100}%`, background: color ? color(i.key) : 'var(--ink-red)', opacity: color ? 0.85 : 0.75}} />
            <span className="lab4-bar-label" style={{color: i.cur && (i.cur / max) > 0.35 ? 'var(--paper)' : 'inherit', mixBlendMode: 'normal'}}>
              {i.label}{i.suffix && <span style={{opacity: .65}}> {i.suffix}</span>}
            </span>
          </span>
          <span className="lab4-narrow text-right">{i.cur}<span style={{color: 'var(--muted)', fontWeight: 400}}>/{i.all}</span></span>
        </button>
      ))}
    </div>
  );
}

/** Histogram with a brushable range: drag to select, click a bar to select
 * it, double-click to clear. */
function Hist({bins, lo, hi, range, onRange, ticks, snap}: {
  bins: {a: number; b: number; all: number; cur: number}[]; lo: number; hi: number; range: Range; onRange: (r: Range) => void;
  ticks: [number, string][]; snap: (v: number) => number;
}) {
  const W = 260, H = 64, B = 14;
  const ref = useRef<SVGSVGElement>(null);
  const drag = useRef<{x0: number; moved: boolean} | null>(null);
  const max = Math.max(1, ...bins.map(b => b.all));
  const x = (v: number) => ((v - lo) / (hi - lo)) * W;
  const v = (clientX: number) => {
    const rect = ref.current!.getBoundingClientRect();
    return lo + Math.min(1, Math.max(0, (clientX - rect.left) / rect.width)) * (hi - lo);
  };
  return (
    <svg ref={ref} viewBox={`0 0 ${W} ${H + B}`} className="w-full select-none touch-none" role="img"
         aria-label={`Histogram${range ? `, selected ${range[0]} to ${range[1]}` : ''}`}
         onPointerDown={e => { (e.target as Element).setPointerCapture?.(e.pointerId); drag.current = {x0: v(e.clientX), moved: false}; }}
         onPointerMove={e => {
           if (!drag.current) return;
           const cur = v(e.clientX);
           if (Math.abs(x(cur) - x(drag.current.x0)) > 3) drag.current.moved = true;
           if (drag.current.moved) onRange([snap(Math.min(drag.current.x0, cur)), snap(Math.max(drag.current.x0, cur))]);
         }}
         onPointerUp={e => {
           if (drag.current && !drag.current.moved) {
             const at = v(e.clientX);
             const bin = bins.find(b => at >= b.a && at <= b.b);
             if (bin) onRange(range && range[0] === snap(bin.a) && range[1] === snap(bin.b) ? null : [snap(bin.a), snap(bin.b)]);
           }
           drag.current = null;
         }}
         onDoubleClick={() => onRange(null)}>
      {range && <rect x={x(range[0])} y={0} width={Math.max(1, x(range[1]) - x(range[0]))} height={H} fill="var(--grid-minor)" />}
      {bins.map((b, i) => {
        const bw = x(b.b) - x(b.a) - 1.5;
        const inR = !range || (b.b > range[0] && b.a < range[1]);
        return (
          <g key={i}>
            <rect x={x(b.a)} y={H - (b.all / max) * H} width={bw} height={(b.all / max) * H} fill="var(--grid-major)" opacity={0.7} />
            <rect x={x(b.a)} y={H - (b.cur / max) * H} width={bw} height={(b.cur / max) * H} fill={inR ? 'var(--ink-red)' : 'var(--muted)'} />
          </g>
        );
      })}
      {range && <>
        <line x1={x(range[0])} x2={x(range[0])} y1={0} y2={H} stroke="var(--graphite)" strokeWidth={1.5} />
        <line x1={x(range[1])} x2={x(range[1])} y1={0} y2={H} stroke="var(--graphite)" strokeWidth={1.5} />
      </>}
      <line x1={0} x2={W} y1={H + 0.5} y2={H + 0.5} stroke="var(--grid-major)" />
      {ticks.map(([t, l]) => <text key={t} x={x(t)} y={H + 11} fontSize={9} textAnchor="middle" fill="var(--muted)">{l}</text>)}
    </svg>
  );
}

const pct = (y: number) => `${((Math.min(Y1, Math.max(Y0, y)) - Y0) / (Y1 - Y0)) * 100}%`;

function Axis() {
  const years: number[] = [];
  for (let y = 1990; y <= Y1; y += 5) years.push(y);
  return (
    <div className="lab4-axis" aria-hidden>
      <span className="text-xs" style={{color: 'var(--muted)'}}>Cohort</span>
      <div className="lab4-axis-track">{years.map(y => <span key={y} style={{left: pct(y)}}>{y}</span>)}</div>
      <span />
      <span className="text-xs text-right" style={{color: 'var(--muted)'}}>n</span>
    </div>
  );
}

function Trace({r, dim, open, onToggle, measures, evals}: {
  r: {c: Cohort; id: string; n: number | null; start: number | null; end: number | null; design: DesignKey | null; ongoing: boolean};
  dim: boolean; open: boolean; onToggle: () => void; measures: (Criterion & {kind: 'variable'})[]; evals?: Record<string, Evaluation>;
}) {
  const thick = r.n ? 3 + (Math.log10(r.n) / LOG1) * 11 : 3;
  const color = DESIGN_COLOR[r.design || 'none'];
  const s = r.start ?? r.end, e = r.end ?? (r.ongoing ? NOW : null);
  return (
    <>
      <button type="button" className="lab4-row" data-dim={dim ? '1' : '0'} aria-expanded={open} onClick={onToggle}
              title={`${r.id} · ${r.c.institution}\n${r.c.study_design || 'design not reported'} · ${r.n ? fmt(r.n) + ' participants' : 'size not reported'} · ${r.start ?? '?'}–${r.end ?? (r.ongoing ? 'ongoing' : '?')}`}>
        <span className="lab4-rowname">{r.id}</span>
        <span className="lab4-track">
          {s !== null && (
            <span style={{
              position: 'absolute', left: pct(s), width: e !== null ? `max(4px, calc(${pct(e)} - ${pct(s)}))` : '6px', top: '50%', height: thick, transform: 'translateY(-50%)',
              borderRadius: thick / 2, background: r.ongoing && r.end === null ? `linear-gradient(90deg, ${color} 70%, transparent)` : color,
              opacity: e === null ? 0.5 : 0.9,
            }} />
          )}
          {s === null && <span style={{position: 'absolute', left: 0, right: 0, top: '50%', borderTop: '1px dashed var(--grid-major)'}} />}
        </span>
        <span className="flex gap-1">{measures.map(m => evals?.[m.id] && <StatusGlyph key={m.id} status={evals[m.id].status} size={10} title={`${m.label}${m.visit !== 'any' ? ` (${VISIT_SHORT[m.visit]})` : ''}: ${evals[m.id].value}`} />)}</span>
        <span className="lab4-narrow text-right">{r.n ? (r.n >= 10000 ? `${Math.round(r.n / 1000)}k` : fmt(r.n)) : '—'}</span>
      </button>
      {open && <Fingerprint c={r.c} measures={measures} evals={evals} />}
    </>
  );
}

const DOMAINS = ['Measurement', 'Observation', 'Condition', 'Drug', 'Procedure', 'Person', 'Visit', 'Death', 'Other'];
const VSLOTS = ['BL', '≤3m', '≤6m', '≤12m', '≤24m', 'later', 'unspec.'];
const domainOf = (d: string) => {
  const s = d.toLowerCase();
  return s.startsWith('measure') ? 'Measurement' : s.startsWith('observation') && !s.includes('period') ? 'Observation' : s.startsWith('condition') ? 'Condition'
    : s.startsWith('drug') ? 'Drug' : s.startsWith('procedure') ? 'Procedure' : s.startsWith('person') ? 'Person' : s.startsWith('visit') ? 'Visit' : s.startsWith('death') ? 'Death' : 'Other';
};
const slotOf = (month: number | null, visit: string) =>
  visit === 'baseline' ? 0 : visit === 'other' ? 6 : month === null || month > 24 ? 5 : month <= 3 ? 1 : month <= 6 ? 2 : month <= 12 ? 3 : 4;

/** Data-dictionary fingerprint: variables per OMOP domain and visit. */
function Fingerprint({c, measures, evals}: {c: Cohort; measures: (Criterion & {kind: 'variable'})[]; evals?: Record<string, Evaluation>}) {
  const grid = useMemo(() => {
    const g: number[][] = DOMAINS.map(() => VSLOTS.map(() => 0));
    varIndex(c).forEach(({v}) => {
      const vi = visitOf(v);
      g[DOMAINS.indexOf(domainOf(v.omop_domain || ''))][slotOf(vi.month, vi.visit)]++;
    });
    return g;
  }, [c]);
  const max = Math.max(1, ...grid.flat());
  const rowsUsed = DOMAINS.map((d, i) => [d, i] as const).filter(([, i]) => grid[i].some(x => x > 0));
  const total = Object.keys(c.variables || {}).length;
  return (
    <div className="lab4-detail">
      <div>
        <div className="mb-1 font-semibold">{total} variables, by domain and visit</div>
        {total === 0 ? <div style={{color: 'var(--muted)'}}>No data dictionary uploaded.</div> : (
          <table className="text-[10px]" style={{borderSpacing: 2, borderCollapse: 'separate'}}>
            <thead><tr><th />{VSLOTS.map(s => <th key={s} className="font-normal px-0.5" style={{color: 'var(--muted)'}}>{s}</th>)}</tr></thead>
            <tbody>
              {rowsUsed.map(([d, i]) => (
                <tr key={d}>
                  <th className="text-right pr-1.5 font-normal" style={{color: 'var(--muted)'}}>{d}</th>
                  {grid[i].map((n, j) => (
                    <td key={j} title={`${d}, ${VSLOTS[j]}: ${n} variable${n === 1 ? '' : 's'}`}
                        style={{width: 26, height: 16, borderRadius: 2, textAlign: 'center', background: n ? `color-mix(in srgb, var(--ink-red) ${Math.round(15 + (n / max) * 80)}%, transparent)` : 'var(--grid-minor)', color: n / max > 0.5 ? 'var(--paper)' : 'var(--graphite)'}}>
                      {n || ''}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
      <div className="flex flex-col gap-1.5 min-w-0">
        <div className="font-semibold">{c.institution}</div>
        {c.study_objective && <p className="line-clamp-3">{c.study_objective}</p>}
        <div style={{color: 'var(--muted)'}}>{[c.study_design, c.morbidity, c.population_location, c.age_group_inclusion].filter(Boolean).join(' / ')}</div>
        {measures.map(m => evals?.[m.id] && (
          <div key={m.id} className="flex gap-2 items-start">
            <span className="mt-0.5"><StatusGlyph status={evals[m.id].status} size={10} /></span>
            <span><b className="font-medium">{m.label}</b> <span style={{color: 'var(--muted)'}}>— {evals[m.id].value}{evals[m.id].vars?.length ? `: ${evals[m.id].vars!.slice(0, 6).map(v => v.name).join(', ')}` : ''}</span></span>
          </div>
        ))}
        <Link href={{pathname: '/cohorts', query: {cohort: c.cohort_id}}} className="underline mt-1" style={{color: 'var(--ink-red)'}}>Open in the explorer</Link>
      </div>
    </div>
  );
}
