'use client';

// Explore prototype v3 — "Plate".
// Cohorts × criteria as an assay plate: one row per cohort, one column per
// criterion, one well per cell. A filled well meets the criterion, a half well
// partly meets it, an empty well misses it, a dotted one is not reported. For a
// measure, the cell is instead a small visit timeline (baseline, 3, 6, 12, 24
// months, later) with a dot where a matching variable was collected, so
// "measured at baseline and follow-up" is visible at a glance. Above the plate,
// a funnel applies the required criteria in column order and shows which one
// removes the most cohorts. Rows expand in place to the evidence.

import React, {useEffect, useMemo, useRef, useState} from 'react';
import Head from 'next/head';
import Link from 'next/link';
import {useRouter} from 'next/router';
import {useCohorts} from '@/components/CohortsContext';
import {Cohort} from '@/types';
import {
  CohortResult, Criterion, EXAMPLE_QUERIES, Evaluation, VarHit, conceptCatalog, describe, evaluateAll, parseQuery,
  participants, shortLabel, compact, KIND_LABEL,
} from '@/components/explore-lab/criteria';
import {AddCriterionMenu, CriterionEditor, LabSwitcher, STATUS_TEXT, defaultCriterion, fontHref} from '@/components/explore-lab/LabUI';

const SLOTS: {label: string; test: (v: VarHit) => boolean}[] = [
  {label: 'BL', test: v => v.visit === 'baseline'},
  {label: '≤3m', test: v => v.visit === 'followup' && v.month !== null && v.month <= 3},
  {label: '≤6m', test: v => v.visit === 'followup' && v.month !== null && v.month > 3 && v.month <= 6},
  {label: '≤12m', test: v => v.visit === 'followup' && v.month !== null && v.month > 6 && v.month <= 12},
  {label: '≤24m', test: v => v.visit === 'followup' && v.month !== null && v.month > 12 && v.month <= 24},
  {label: 'later', test: v => v.visit === 'followup' && (v.month === null || v.month > 24)},
  {label: '?', test: v => v.visit === 'other'},
];

const kfmt = (n: number) => (n >= 10000 ? `${Math.round(n / 1000)}k` : n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));

export default function CohortsV3() {
  const router = useRouter();
  const {cohortsData, isLoading} = useCohorts();
  const cohorts: Record<string, Cohort> = cohortsData || {};
  const catalog = useMemo(() => conceptCatalog(cohorts), [cohorts]);

  const [query, setQuery] = useState('');
  const [cols, setCols] = useState<Criterion[]>([]);
  const [editing, setEditing] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [sortBy, setSortBy] = useState<string | null>(null);
  const [open, setOpen] = useState<Set<string>>(new Set());
  const seeded = useRef(false);

  const apply = (q: string) => { setQuery(q); setCols(parseQuery(q).criteria); setEditing(null); setSortBy(null); };
  useEffect(() => {
    if (seeded.current || !router.isReady) return;
    seeded.current = true;
    if (typeof router.query.q === 'string') apply(router.query.q);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [router.isReady]);

  const results = useMemo(() => evaluateAll(cohorts, cols), [cohorts, cols]);
  const W = {met: 1, partial: 0.5, unknown: 0.2, missed: 0};
  const rows = useMemo(() => {
    if (!sortBy) return results;
    return [...results].sort((a, b) => (W[b.evals[sortBy]?.status || 'missed'] - W[a.evals[sortBy]?.status || 'missed']) || b.score - a.score);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [results, sortBy]);
  const nAll = Object.keys(cohorts).length;
  const fullCount = results.filter(r => r.group === 'match').length;

  // Funnel: required criteria applied left to right.
  const funnel = useMemo(() => {
    let pool = results;
    const steps: {cr: Criterion; left: number; drop: number}[] = [];
    cols.filter(c => c.required).forEach(cr => {
      const next = pool.filter(r => r.evals[cr.id]?.status === 'met');
      steps.push({cr, left: next.length, drop: pool.length - next.length});
      pool = next;
    });
    return steps;
  }, [results, cols]);
  const bottleneck = funnel.reduce<string | null>((best, s) => (!best || s.drop > (funnel.find(f => f.cr.id === best)?.drop || 0) ? s.cr.id : best), null);

  const metCount = (id: string) => results.filter(r => r.evals[id]?.status === 'met').length;
  const update = (c: Criterion) => setCols(cols.map(x => (x.id === c.id ? c : x)));
  const move = (id: string, d: -1 | 1) => {
    const i = cols.findIndex(c => c.id === id), j = i + d;
    if (i < 0 || j < 0 || j >= cols.length) return;
    const next = [...cols]; [next[i], next[j]] = [next[j], next[i]]; setCols(next);
  };
  const suggestions = useMemo(() => {
    const have = new Set(cols.flatMap(c => ('terms' in c ? c.terms.map(compact) : [])));
    return catalog.filter(c => !have.has(compact(c.label))).slice(0, 10);
  }, [catalog, cols]);
  const editingCol = cols.find(c => c.id === editing);
  const toggleRow = (id: string) => setOpen(prev => { const n = new Set(prev); n.has(id) ? n.delete(id) : n.add(id); return n; });

  let dividerDone = false;

  return (
    <main className="lab3 min-h-screen">
      <Head>
        <title>Explore · Plate</title>
        <link rel="stylesheet" href={fontHref(['Barlow:wght@400;500;600', 'Barlow+Condensed:wght@500;600;700'])} />
      </Head>

      <header className="lab3-top">
        <form className="lab3-q" onSubmit={e => { e.preventDefault(); apply(query); }}>
          <label htmlFor="lab3-q" className="lab3-cond">Criteria</label>
          <input id="lab3-q" value={query} onChange={e => setQuery(e.target.value)} spellCheck={false}
                 placeholder="Type criteria and press Enter, e.g. heart failure, n > 1000, LVEF at baseline and follow-up" />
          <button type="submit" className="lab3-btn">Set columns</button>
        </form>
        <LabSwitcher q={query || undefined} />
      </header>

      <section className="lab3-wrap">
        {/* Funnel */}
        {funnel.length > 0 && (
          <div className="lab3-funnel" aria-label="How the required criteria narrow the cohorts, in column order">
            <div className="lab3-step">
              <div className="lab3-cond lab3-step-n">{nAll}</div>
              <div className="lab3-step-bar" style={{width: '100%'}} />
              <div className="lab3-step-l">all cohorts</div>
            </div>
            {funnel.map(s => (
              <button key={s.cr.id} type="button" className="lab3-step" data-bottleneck={s.cr.id === bottleneck && s.drop > 0 ? '1' : '0'}
                      onClick={() => { setEditing(s.cr.id); setAdding(false); }}
                      title={`${describe(s.cr)}: removes ${s.drop}, leaves ${s.left}`}>
                <div className="lab3-cond lab3-step-n">{s.left}</div>
                <div className="lab3-step-bar" style={{width: `${nAll ? (s.left / nAll) * 100 : 0}%`}} />
                <div className="lab3-step-l truncate">{shortLabel(s.cr)} <span>−{s.drop}</span></div>
              </button>
            ))}
            {bottleneck && (funnel.find(f => f.cr.id === bottleneck)?.drop || 0) > 0 && (
              <p className="lab3-note">The tightest criterion is <b>{describe(funnel.find(f => f.cr.id === bottleneck)!.cr)}</b>. Relax it or make it nice-to-have to see more cohorts.</p>
            )}
          </div>
        )}

        {/* Column editor / add menu */}
        {(editingCol || adding) && (
          <div className="lab3-panel">
            {adding && <AddCriterionMenu catalog={catalog} onClose={() => setAdding(false)} onAdd={c => { setCols([...cols, c]); setAdding(false); setEditing(c.id); }} />}
            {editingCol && <>
              <div className="flex items-center gap-3 mb-3 text-xs">
                <span className="lab3-cond text-base">{KIND_LABEL[editingCol.kind]} · {describe(editingCol)}</span>
                <button type="button" className="underline" onClick={() => move(editingCol.id, -1)}>Move left</button>
                <button type="button" className="underline" onClick={() => move(editingCol.id, 1)}>Move right</button>
                <button type="button" className="underline" onClick={() => setSortBy(sortBy === editingCol.id ? null : editingCol.id)}>{sortBy === editingCol.id ? 'Sort by overall fit' : 'Sort by this column'}</button>
                <button type="button" className="underline ml-auto" onClick={() => setEditing(null)}>Done</button>
              </div>
              <CriterionEditor criterion={editingCol} catalog={catalog} onChange={update}
                               onRemove={() => { setCols(cols.filter(c => c.id !== editingCol.id)); setEditing(null); }} />
            </>}
          </div>
        )}

        {cols.length === 0 && (
          <div className="lab3-empty">
            <p>Each criterion becomes a column. Type them above, start from an example, or add measures that many cohorts share.</p>
            {EXAMPLE_QUERIES.slice(0, 2).map(q => <button key={q} type="button" className="lab3-link" onClick={() => apply(q)}>{q}</button>)}
          </div>
        )}

        <div className="lab3-sugg">
          <span className="lab3-cond">Common measures</span>
          {suggestions.map(s => (
            <button key={s.label} type="button" className="lab3-pill" title={`${s.vars} variables in ${s.cohorts} cohorts`}
                    onClick={() => setCols([...cols, defaultCriterion('variable', {label: s.label, terms: [s.label], required: false} as any)])}>
              + {s.label} <span>{s.cohorts}</span>
            </button>
          ))}
          <button type="button" className="lab3-pill lab3-pill-strong" onClick={() => { setAdding(true); setEditing(null); }}>+ Any criterion</button>
        </div>

        {/* Plate */}
        <div className="lab3-plate-wrap">
          {isLoading && !nAll && <p className="p-4">Loading cohorts…</p>}
          <table className="lab3-plate">
            <thead>
              <tr>
                <th className="lab3-namecol lab3-corner">
                  <span className="lab3-cond">{nAll} cohorts</span>
                  {cols.length > 0 && <span className="block text-[11px] font-normal" style={{color: 'var(--lab-muted)'}}>{fullCount} meet all required</span>}
                </th>
                {cols.map(c => (
                  <th key={c.id} className="lab3-colhead" data-req={c.required ? '1' : '0'} data-sel={editing === c.id ? '1' : '0'}>
                    <button type="button" onClick={() => { setEditing(editing === c.id ? null : c.id); setAdding(false); }}
                            title={`${describe(c)} · ${c.required ? 'required' : 'nice to have'} · click to edit`}>
                      <span className="lab3-vert lab3-cond">{shortLabel(c)}{sortBy === c.id ? ' ↓' : ''}</span>
                      <span className="lab3-colcount">
                        <span className="lab3-colbar" style={{height: `${nAll ? (metCount(c.id) / nAll) * 22 : 0}px`}} />
                        <span className="lab3-cond">{metCount(c.id)}</span>
                      </span>
                    </button>
                  </th>
                ))}
                <th className="lab3-fitcol"><span className="lab3-vert lab3-cond">Fit</span></th>
                <th className="lab3-ncol"><span className="lab3-vert lab3-cond">Participants</span></th>
              </tr>
            </thead>
            <tbody>
              {rows.map(r => {
                const showDivider = !sortBy && cols.length > 0 && !dividerDone && r.group !== 'match';
                if (showDivider) dividerDone = true;
                const isOpen = open.has(r.id);
                const n = participants(r.cohort);
                return (
                  <React.Fragment key={r.id}>
                    {showDivider && (
                      <tr className="lab3-divider"><td colSpan={cols.length + 3}><span>{fullCount ? `↑ ${fullCount} meet every required criterion` : 'No cohort meets every required criterion'}</span></td></tr>
                    )}
                    <tr className="lab3-row" data-open={isOpen ? '1' : '0'} data-dim={cols.length && r.group === 'rest' ? '1' : '0'}>
                      <th scope="row" className="lab3-namecol">
                        <button type="button" aria-expanded={isOpen} onClick={() => toggleRow(r.id)} className="lab3-name" title={r.cohort.institution}>
                          <span aria-hidden className="lab3-caret">{isOpen ? '−' : '+'}</span>{r.id}
                        </button>
                      </th>
                      {cols.map(c => <Cell key={c.id} cr={c} e={r.evals[c.id]} />)}
                      <td className="lab3-fitcol">
                        <span className="lab3-fit"><span style={{width: `${Math.round(r.score * 100)}%`}} /></span>
                      </td>
                      <td className="lab3-ncol lab3-cond">{n ? kfmt(n) : '—'}</td>
                    </tr>
                    {isOpen && (
                      <tr className="lab3-detail"><td colSpan={cols.length + 3}><Detail r={r} cols={cols} /></td></tr>
                    )}
                  </React.Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
        <Legend />
      </section>

      <style jsx global>{`
        .lab3 {
          --lab-bg: #e6eaef; --lab-surface: #f8fafc; --lab-ink: #1b2532; --lab-muted: #5f6c7c; --lab-line: #c9d1db; --lab-accent: #2747c8;
          --st-met: #2747c8; --st-partial: #d6922a; --st-missed: #b23b3b; --st-unknown: #9aa5b3; --well: #d3dae3;
          background: var(--lab-bg); color: var(--lab-ink); font-family: 'Barlow', ui-sans-serif, system-ui, sans-serif;
        }
        html[data-theme='dark'] .lab3 {
          --lab-bg: #121820; --lab-surface: #19212c; --lab-ink: #e4e9f0; --lab-muted: #8f9bab; --lab-line: #2c3644; --lab-accent: #7f9cff;
          --st-met: #7f9cff; --st-partial: #f0b04e; --st-missed: #ef7b7b; --st-unknown: #566173; --well: #2a3341;
        }
        .lab3-cond { font-family: 'Barlow Condensed', 'Arial Narrow', ui-sans-serif, sans-serif; font-weight: 600; letter-spacing: .01em; }
        .lab3-top { display: flex; align-items: center; gap: 20px; flex-wrap: wrap; padding: 14px 24px; background: var(--lab-surface); border-bottom: 1px solid var(--lab-line); }
        .lab3-q { display: flex; align-items: center; gap: 10px; flex: 1; min-width: 320px; }
        .lab3-q input { flex: 1; font-size: 1rem; padding: 7px 12px; border-radius: 6px; border: 1px solid var(--lab-line); background: var(--lab-bg); color: var(--lab-ink); outline: none; }
        .lab3-q input:focus-visible { border-color: var(--lab-accent); box-shadow: 0 0 0 3px color-mix(in srgb, var(--lab-accent) 25%, transparent); }
        .lab3-btn { font-size: .85rem; padding: 7px 14px; border-radius: 6px; background: var(--lab-ink); color: var(--lab-surface); }
        .lab3-wrap { padding: 18px 24px 80px; }
        .lab3 button:focus-visible { outline: 2px solid var(--lab-accent); outline-offset: 2px; }
        .lab3-funnel { display: flex; gap: 6px; align-items: flex-end; flex-wrap: wrap; margin-bottom: 14px; }
        .lab3-step { width: 128px; text-align: left; padding: 6px 8px; border-radius: 6px; background: var(--lab-surface); border: 1px solid var(--lab-line); }
        .lab3-step[data-bottleneck='1'] { border-color: var(--st-partial); box-shadow: inset 0 -3px 0 var(--st-partial); }
        .lab3-step-n { font-size: 1.6rem; line-height: 1; font-variant-numeric: tabular-nums; }
        .lab3-step-bar { height: 4px; background: var(--st-met); border-radius: 2px; margin: 5px 0 4px; min-width: 2px; }
        .lab3-step-l { font-size: .74rem; color: var(--lab-muted); }
        .lab3-step-l span { color: var(--st-missed); }
        .lab3-note { flex-basis: 100%; font-size: .82rem; color: var(--lab-muted); margin-top: 4px; }
        .lab3-note b { color: var(--lab-ink); font-weight: 600; }
        .lab3-panel { background: var(--lab-surface); border: 1px solid var(--lab-line); border-radius: 8px; padding: 14px 16px; margin-bottom: 14px; }
        .lab3-empty { background: var(--lab-surface); border: 1px dashed var(--lab-line); border-radius: 8px; padding: 14px 16px; margin-bottom: 14px; font-size: .9rem; display: flex; flex-direction: column; gap: 4px; }
        .lab3-link { text-align: left; color: var(--lab-accent); }
        .lab3-link:hover { text-decoration: underline; }
        .lab3-sugg { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 12px; font-size: .8rem; }
        .lab3-sugg > .lab3-cond { color: var(--lab-muted); margin-right: 4px; }
        .lab3-pill { padding: 2px 9px; border-radius: 999px; border: 1px solid var(--lab-line); background: var(--lab-surface); }
        .lab3-pill span { color: var(--lab-muted); margin-left: 3px; font-variant-numeric: tabular-nums; }
        .lab3-pill:hover { border-color: var(--lab-accent); }
        .lab3-pill-strong { background: var(--lab-ink); color: var(--lab-surface); border-color: var(--lab-ink); }
        .lab3-plate-wrap { background: var(--lab-surface); border: 1px solid var(--lab-line); border-radius: 14px; overflow: auto; max-height: calc(100vh - 140px); }
        .lab3-plate { border-collapse: separate; border-spacing: 0; font-size: .86rem; }
        .lab3-plate thead th { position: sticky; top: 0; z-index: 2; background: var(--lab-surface); border-bottom: 1px solid var(--lab-line); vertical-align: bottom; padding: 8px 0 6px; }
        .lab3-namecol { position: sticky; left: 0; z-index: 1; background: var(--lab-surface); text-align: left; min-width: 190px; max-width: 220px; padding: 0 12px; border-right: 1px solid var(--lab-line); }
        .lab3-plate thead .lab3-corner { z-index: 3; }
        .lab3-colhead button { display: flex; flex-direction: column; align-items: center; gap: 6px; width: 64px; padding: 0 4px; }
        .lab3-colhead[data-req='0'] .lab3-vert { color: var(--lab-muted); font-style: italic; }
        .lab3-colhead[data-sel='1'] { box-shadow: inset 0 -3px 0 var(--lab-accent); }
        .lab3-vert { writing-mode: vertical-rl; transform: rotate(180deg); max-height: 120px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: .92rem; text-align: left; }
        .lab3-colcount { display: flex; align-items: flex-end; gap: 3px; height: 24px; font-size: .78rem; font-variant-numeric: tabular-nums; }
        .lab3-colbar { width: 5px; background: var(--st-met); border-radius: 1px; }
        .lab3-row td, .lab3-row th { border-bottom: 1px solid color-mix(in srgb, var(--lab-line) 55%, transparent); height: 30px; }
        .lab3-row:hover td, .lab3-row:hover th { background: color-mix(in srgb, var(--lab-accent) 6%, var(--lab-surface)); }
        .lab3-row[data-dim='1'] td { opacity: .55; }
        .lab3-row[data-open='1'] th, .lab3-row[data-open='1'] td { background: color-mix(in srgb, var(--lab-accent) 9%, var(--lab-surface)); }
        .lab3-name { display: flex; align-items: center; gap: 8px; width: 100%; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: left; }
        .lab3-caret { display: inline-grid; place-items: center; width: 14px; height: 14px; border-radius: 3px; border: 1px solid var(--lab-line); font-size: 11px; color: var(--lab-muted); flex-shrink: 0; }
        .lab3-cell { width: 64px; text-align: center; padding: 0 4px; }
        .lab3-well { display: inline-block; width: 15px; height: 15px; border-radius: 50%; vertical-align: middle; }
        .lab3-val { display: block; font-size: .66rem; line-height: 1; color: var(--lab-muted); margin-top: 1px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .lab3-tl { display: inline-flex; gap: 2px; align-items: center; padding: 3px 4px; border-radius: 8px; }
        .lab3-tl i { width: 5px; height: 5px; border-radius: 50%; background: var(--well); display: block; }
        .lab3-tl i[data-on='1'] { background: var(--st-met); }
        .lab3-tl i[data-need='1'] { box-shadow: 0 0 0 1.2px var(--st-partial); }
        .lab3-tl i[data-other='1'] { background: var(--st-unknown); }
        .lab3-fitcol { width: 64px; padding: 0 8px; }
        .lab3-fit { display: block; height: 6px; border-radius: 3px; background: var(--well); overflow: hidden; }
        .lab3-fit span { display: block; height: 100%; background: var(--lab-ink); }
        .lab3-ncol { width: 64px; padding-right: 14px; text-align: right; font-variant-numeric: tabular-nums; }
        .lab3-divider td { padding: 4px 12px; font-size: .74rem; color: var(--lab-accent); background: color-mix(in srgb, var(--lab-accent) 6%, var(--lab-surface)); border-bottom: 1px solid var(--lab-accent); position: sticky; left: 0; }
        .lab3-detail td { padding: 12px 16px 16px 40px; border-bottom: 1px solid var(--lab-line); background: var(--lab-bg); }
        .lab3-legend { display: flex; gap: 18px; flex-wrap: wrap; font-size: .76rem; color: var(--lab-muted); margin-top: 10px; align-items: center; }
      `}</style>
    </main>
  );
}

function Well({e}: {e: Evaluation}) {
  const s = e.status;
  const style: React.CSSProperties =
    s === 'met' ? {background: 'var(--st-met)'}
    : s === 'partial' ? {background: 'linear-gradient(90deg, var(--st-partial) 50%, var(--well) 50%)'}
    : s === 'missed' ? {background: 'transparent', boxShadow: 'inset 0 0 0 1.5px var(--well)'}
    : {background: 'transparent', boxShadow: 'inset 0 0 0 1.5px var(--st-unknown)', outline: '1.5px dotted var(--st-unknown)', outlineOffset: -1.5};
  return <span className="lab3-well" style={style} />;
}

function Cell({cr, e}: {cr: Criterion; e: Evaluation}) {
  const title = `${describe(cr)} — ${STATUS_TEXT[e.status]}: ${e.value}`;
  if (cr.kind === 'variable' && e.vars && e.vars.length) {
    const vars = e.vars;
    const need = (i: number) => (cr.visit === 'baseline' || cr.visit === 'both') && i === 0 || (cr.visit === 'followup' || cr.visit === 'both') && i > 0 && i < 6 && !SLOTS.slice(1, 6).some(sl => vars.some(sl.test));
    return (
      <td className="lab3-cell" title={`${title}\n${vars.slice(0, 8).map(v => `${v.name} (${v.visitLabel})`).join(', ')}${vars.length > 8 ? '…' : ''}`}>
        <span className="lab3-tl" style={{background: e.status === 'met' ? 'color-mix(in srgb, var(--st-met) 12%, transparent)' : 'color-mix(in srgb, var(--st-partial) 14%, transparent)'}}>
          {SLOTS.map((sl, i) => {
            const on = vars.some(sl.test);
            if (sl.label === '?' && !on) return null;
            return <i key={sl.label} data-on={on && sl.label !== '?' ? '1' : '0'} data-other={on && sl.label === '?' ? '1' : '0'} data-need={!on && need(i) ? '1' : '0'} />;
          })}
        </span>
      </td>
    );
  }
  const val = cr.kind === 'size' ? e.value.replace('n = ', '') : cr.kind === 'period' ? e.value.split('–')[0] : cr.kind === 'design' ? '' : '';
  return (
    <td className="lab3-cell" title={title}>
      <Well e={e} />
      {val && e.status !== 'unknown' && <span className="lab3-val">{val}</span>}
    </td>
  );
}

function Detail({r, cols}: {r: CohortResult; cols: Criterion[]}) {
  const c = r.cohort;
  return (
    <div className="grid gap-4" style={{gridTemplateColumns: 'minmax(0, 2fr) minmax(0, 1fr)'}}>
      <div className="flex flex-col gap-2 text-sm">
        {cols.map(cr => {
          const e = r.evals[cr.id];
          return (
            <div key={cr.id} className="flex gap-3 items-start">
              <span className="mt-0.5"><Well e={e} /></span>
              <div className="min-w-0">
                <span className="font-medium">{describe(cr)}</span> <span style={{color: 'var(--lab-muted)'}}>— {e.value}</span>
                {e.vars && e.vars.length > 0 && (
                  <div className="text-xs mt-0.5" style={{color: 'var(--lab-muted)'}}>
                    {e.vars.slice(0, 10).map(v => `${v.name} · ${v.visitLabel}`).join('   ')}{e.vars.length > 10 ? `   +${e.vars.length - 10}` : ''}
                  </div>
                )}
              </div>
            </div>
          );
        })}
        {cols.length === 0 && <span style={{color: 'var(--lab-muted)'}}>Add columns to compare this cohort.</span>}
      </div>
      <div className="text-xs flex flex-col gap-1">
        <div className="lab3-cond text-sm">{c.institution}</div>
        {c.study_objective && <p className="line-clamp-4">{c.study_objective}</p>}
        <div style={{color: 'var(--lab-muted)'}}>{[c.study_design, c.morbidity, c.population_location].filter(Boolean).join(' / ')}</div>
        <div style={{color: 'var(--lab-muted)'}}>{Object.keys(c.variables || {}).length} variables in the dictionary</div>
        <Link href={{pathname: '/cohorts', query: {cohort: r.id}}} className="underline mt-1" style={{color: 'var(--lab-accent)'}}>Open in the explorer</Link>
      </div>
    </div>
  );
}

function Legend() {
  const ex = (status: Evaluation['status']) => <Well e={{status, value: ''}} />;
  return (
    <div className="lab3-legend">
      <span className="inline-flex items-center gap-1.5">{ex('met')} meets</span>
      <span className="inline-flex items-center gap-1.5">{ex('partial')} partly</span>
      <span className="inline-flex items-center gap-1.5">{ex('missed')} misses</span>
      <span className="inline-flex items-center gap-1.5">{ex('unknown')} not reported</span>
      <span className="inline-flex items-center gap-1.5">
        <span className="lab3-tl" style={{background: 'color-mix(in srgb, var(--st-met) 12%, transparent)'}}>
          {SLOTS.slice(0, 6).map((s, i) => <i key={s.label} data-on={i === 0 || i === 3 ? '1' : '0'} />)}
        </span>
        measure at baseline, 3, 6, 12, 24 months and later (here: baseline and 12 months); a ringed dot is a visit the criterion needs
      </span>
      <span>Italic column = nice to have. Click a column to edit, reorder or sort by it.</span>
    </div>
  );
}
