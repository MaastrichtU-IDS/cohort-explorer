'use client';

// Explore prototype v2 — "Composer".
// The analyst writes the request as a sentence. Recognised phrases are marked in
// place, like a highlighter on a lab requisition, and each becomes an editable
// criterion chip. Cohorts come back in three bands: meets every required
// criterion, misses exactly one (with what is missing), and the rest. Each row
// carries a strip with one cell per criterion and expands in place to show the
// evidence: the metadata value or the matching variables and their visits.

import React, {useEffect, useMemo, useRef, useState} from 'react';
import Head from 'next/head';
import Link from 'next/link';
import {useRouter} from 'next/router';
import {useCohorts} from '@/components/CohortsContext';
import {Cohort} from '@/types';
import {
  CohortResult, Criterion, CriterionKind, EXAMPLE_QUERIES, Evaluation, KIND_LABEL, VISIT_SHORT, compact, conceptCatalog,
  describe, designOf, evaluateAll, missReason, parseQuery, participants, yearOf, DESIGN_LABEL,
} from '@/components/explore-lab/criteria';
import {AddCriterionMenu, CriterionEditor, LabSwitcher, StatusGlyph, STATUS_TEXT, fontHref, defaultCriterion} from '@/components/explore-lab/LabUI';
import {planSearchWithRetry} from '@/components/ai/chatClient';

const HL: Record<CriterionKind, string> = {
  design: 'var(--hl-design)', size: 'var(--hl-size)', period: 'var(--hl-period)', morbidity: 'var(--hl-morbidity)',
  variable: 'var(--hl-variable)', age: 'var(--hl-age)', country: 'var(--hl-country)', text: 'var(--hl-text)', resource: 'var(--hl-resource)',
};

const fmt = (n: number) => n.toLocaleString('en-GB');

export default function CohortsV2() {
  const router = useRouter();
  const {cohortsData, isLoading, dataCleanRoom, setDataCleanRoom} = useCohorts();
  const cohorts: Record<string, Cohort> = cohortsData || {};

  const [text, setText] = useState('');
  const [overrides, setOverrides] = useState<Record<string, Criterion | null>>({});
  const [manual, setManual] = useState<Criterion[]>([]);
  const [aiCrits, setAiCrits] = useState<Criterion[]>([]);
  const [ai, setAi] = useState<{state: 'idle' | 'loading' | 'error'; msg?: string}>({state: 'idle'});
  const [editing, setEditing] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [showRest, setShowRest] = useState(false);
  const seeded = useRef(false);

  useEffect(() => {
    if (seeded.current || !router.isReady) return;
    seeded.current = true;
    if (typeof router.query.q === 'string') setText(router.query.q);
  }, [router.isReady, router.query.q]);

  const parsed = useMemo(() => parseQuery(text), [text]);
  const catalog = useMemo(() => conceptCatalog(cohorts), [cohorts]);

  const criteria: Criterion[] = useMemo(() => {
    const fromText = parsed.criteria.map(c => (c.id in overrides ? overrides[c.id] : c)).filter(Boolean) as Criterion[];
    const fromAi = aiCrits.map(c => (c.id in overrides ? overrides[c.id] : c)).filter(Boolean) as Criterion[];
    return [...fromText, ...fromAi, ...manual];
  }, [parsed, overrides, aiCrits, manual]);

  const results = useMemo(() => evaluateAll(cohorts, criteria), [cohorts, criteria]);
  const metCount = useMemo(() => {
    const m: Record<string, number> = {};
    criteria.forEach(c => { m[c.id] = results.filter(r => r.evals[c.id]?.status === 'met').length; });
    return m;
  }, [criteria, results]);

  const groups = useMemo(() => ({
    match: results.filter(r => r.group === 'match'),
    near: results.filter(r => r.group === 'near'),
    rest: results.filter(r => r.group === 'rest'),
  }), [results]);
  const required = criteria.filter(c => c.required).length;

  const update = (c: Criterion) => {
    if (manual.some(m => m.id === c.id)) setManual(manual.map(m => (m.id === c.id ? c : m)));
    else setOverrides({...overrides, [c.id]: c});
  };
  const remove = (id: string) => {
    if (manual.some(m => m.id === id)) setManual(manual.filter(m => m.id !== id));
    else setOverrides({...overrides, [id]: null});
    setEditing(null);
  };
  const toggle = (id: string) => setExpanded(prev => { const n = new Set(prev); n.has(id) ? n.delete(id) : n.add(id); return n; });

  const askAi = async () => {
    if (!text.trim()) return;
    setAi({state: 'loading'});
    try {
      const res = await planSearchWithRetry(text, [], []);
      const have = new Set(criteria.flatMap(c => ('terms' in c ? c.terms.map(compact) : [])));
      const next: Criterion[] = (res.concepts || [])
        .filter(c => c.terms.length && !c.terms.some(t => have.has(compact(t))))
        .map(c => ({id: `ai:${(c.name || c.terms[0]).toLowerCase()}`, required: false, kind: 'variable' as const, label: c.name || c.terms[0], terms: c.terms, visit: 'any' as const, scope: 'all' as const}));
      setAiCrits(next);
      setAi({state: 'idle', msg: next.length ? `iCARE-AI added ${next.length} related concept${next.length > 1 ? 's' : ''} as nice-to-have` : 'iCARE-AI found nothing to add'});
    } catch (e: any) {
      setAi({state: 'error', msg: String(e?.message || e)});
    }
  };

  const addToDcr = (r: CohortResult) => {
    const names = new Set<string>(dataCleanRoom?.cohorts?.[r.id] || []);
    Object.values(r.evals).forEach(e => e.vars?.forEach(v => names.add(v.name)));
    const updated = {...dataCleanRoom, cohorts: {...(dataCleanRoom?.cohorts || {}), [r.id]: Array.from(names)}};
    setDataCleanRoom(updated);
    sessionStorage.setItem('dataCleanRoom', JSON.stringify(updated));
  };

  // Highlighted copy of the text, drawn under the transparent textarea.
  const marks = useMemo(() => {
    const out: React.ReactNode[] = [];
    let i = 0;
    parsed.spans.forEach((s, k) => {
      if (s.start < i) return;
      if (s.start > i) out.push(text.slice(i, s.start));
      const removed = overrides[s.critId] === null;
      out.push(
        <mark key={k} style={{background: removed ? 'transparent' : HL[s.kind], color: 'transparent', borderRadius: 4, boxShadow: removed ? 'inset 0 -1px 0 var(--lab-muted)' : 'none', padding: '0.05em 0'}}>
          {text.slice(s.start, s.end)}
        </mark>,
      );
      i = s.end;
    });
    out.push(text.slice(i) + '​');
    return out;
  }, [parsed, text, overrides]);

  const nCohorts = Object.keys(cohorts).length;

  return (
    <main className="lab2 min-h-screen">
      <Head>
        <title>Explore · Composer</title>
        <link rel="stylesheet" href={fontHref(['Schibsted+Grotesk:wght@400;500;600;700'])} />
      </Head>

      <section className="lab2-sheet">
        <div className="flex items-center justify-between gap-4 flex-wrap mb-6">
          <h1 className="lab2-title">Describe the cohorts you need</h1>
          <LabSwitcher q={text || undefined} />
        </div>

        <div className="lab2-composer">
          <div aria-hidden className="lab2-type lab2-mirror">{marks}</div>
          <textarea
            className="lab2-type lab2-input"
            value={text}
            spellCheck={false}
            aria-label="Describe the cohorts you need"
            placeholder="e.g. heart-failure trials with more than 1000 patients and NT-proBNP at baseline and follow-up"
            onChange={e => { setText(e.target.value); setAiCrits([]); setAi({state: 'idle'}); }}
          />
        </div>

        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 mt-3 text-sm">
          {!text && (
            <div className="flex flex-col gap-1 w-full">
              <span style={{color: 'var(--lab-muted)'}}>Start from an example</span>
              {EXAMPLE_QUERIES.map(q => (
                <button key={q} type="button" className="text-left hover:underline" style={{color: 'var(--lab-accent)'}} onClick={() => setText(q)}>{q}</button>
              ))}
            </div>
          )}
          {text && parsed.leftovers.length > 0 && (
            <div className="flex flex-wrap items-center gap-1">
              <span style={{color: 'var(--lab-muted)'}}>Not understood:</span>
              {parsed.leftovers.slice(0, 8).map(w => (
                <button key={w} type="button" className="lab2-ghost" title={`Look for “${w}” anywhere in the study metadata and variables`}
                        onClick={() => setManual([...manual, defaultCriterion('text', {label: w, terms: [w]} as any)])}>
                  {w} <span aria-hidden>+</span>
                </button>
              ))}
            </div>
          )}
          {text && (
            <button type="button" className="lab2-ai ml-auto" onClick={askAi} disabled={ai.state === 'loading'}>
              {ai.state === 'loading' ? 'Reading…' : 'Ask iCARE-AI for related terms'}
            </button>
          )}
          {ai.msg && <span className="text-xs w-full text-right" style={{color: ai.state === 'error' ? 'var(--st-missed)' : 'var(--lab-muted)'}}>{ai.msg}</span>}
        </div>

        {/* Criteria rail */}
        <div className="mt-6">
          <div className="flex flex-wrap gap-2 items-center" role="list" aria-label="Criteria">
            {criteria.map(c => (
              <button key={c.id} type="button" role="listitem" aria-expanded={editing === c.id}
                      className="lab2-chip" data-req={c.required ? '1' : '0'} data-on={editing === c.id ? '1' : '0'}
                      style={{['--chip' as any]: HL[c.kind]}}
                      onClick={() => { setEditing(editing === c.id ? null : c.id); setAdding(false); }}
                      title={`${KIND_LABEL[c.kind]} · ${c.required ? 'required' : 'nice to have'} · click to edit`}>
                <span className="lab2-chip-kind">{KIND_LABEL[c.kind]}</span>
                <span>{describe(c)}</span>
                {c.id.startsWith('ai:') && <span title="Suggested by iCARE-AI" aria-label="suggested by iCARE-AI">✦</span>}
                <span className="lab2-chip-count" title={`${metCount[c.id]} of ${nCohorts} cohorts meet this`}>{metCount[c.id]}</span>
              </button>
            ))}
            <button type="button" className="lab2-chip lab2-chip-add" aria-expanded={adding} onClick={() => { setAdding(!adding); setEditing(null); }}>
              + Add criterion
            </button>
          </div>
          {(editing || adding) && (
            <div className="lab2-editor">
              {adding && <AddCriterionMenu catalog={catalog} onClose={() => setAdding(false)}
                                           onAdd={c => { setManual([...manual, c]); setAdding(false); setEditing(c.id); }} />}
              {editing && criteria.find(c => c.id === editing) && (
                <CriterionEditor criterion={criteria.find(c => c.id === editing) as Criterion} catalog={catalog}
                                 onChange={update} onRemove={() => remove(editing)} />
              )}
            </div>
          )}
        </div>
      </section>

      {/* Results */}
      <section className="lab2-results">
        {isLoading && !nCohorts && <p style={{color: 'var(--lab-muted)'}}>Loading cohorts…</p>}
        {nCohorts > 0 && (
          <p className="lab2-summary" aria-live="polite">
            {criteria.length === 0 ? <>All <b>{nCohorts}</b> cohorts. Describe what you need above to rank them.</> : <>
              <b>{groups.match.length}</b> of {nCohorts} cohorts meet {required === 1 ? 'the required criterion' : required ? `all ${required} required criteria` : 'your criteria'}
              {groups.near.length > 0 && <>, <b>{groups.near.length}</b> miss one</>}.
            </>}
            <span className="lab2-legend">
              {(['met', 'partial', 'missed', 'unknown'] as const).map(s => (
                <span key={s} className="inline-flex items-center gap-1"><StatusGlyph status={s} size={10} />{STATUS_TEXT[s]}</span>
              ))}
            </span>
          </p>
        )}

        {criteria.length > 0 && <Band title={groups.match.length ? 'Meets every required criterion' : 'No cohort meets every required criterion'} rows={groups.match} criteria={criteria} expanded={expanded} toggle={toggle} addToDcr={addToDcr} dcr={dataCleanRoom} />}
        {groups.near.length > 0 && <Band title="Misses one" hint="What each would need relaxed is shown under its name" rows={groups.near} criteria={criteria} expanded={expanded} toggle={toggle} addToDcr={addToDcr} dcr={dataCleanRoom} near />}
        {criteria.length === 0 && <Band title="" rows={results} criteria={criteria} expanded={expanded} toggle={toggle} addToDcr={addToDcr} dcr={dataCleanRoom} />}
        {criteria.length > 0 && groups.rest.length > 0 && (
          showRest
            ? <Band title="Further away" rows={groups.rest} criteria={criteria} expanded={expanded} toggle={toggle} addToDcr={addToDcr} dcr={dataCleanRoom} />
            : <button type="button" className="lab2-more" onClick={() => setShowRest(true)}>Show {groups.rest.length} cohorts that miss two or more</button>
        )}
      </section>

      <style jsx global>{`
        .lab2 {
          --lab-bg: #f3f5f9; --lab-surface: #ffffff; --lab-ink: #162033; --lab-muted: #5d677c; --lab-line: #d9dfe9; --lab-accent: #2f4fb3;
          --st-met: #0e7c66; --st-partial: #c27c0e; --st-missed: #c23a52; --st-unknown: #a0a9ba;
          --hl-design: #e5dcff; --hl-size: #ffe39b; --hl-period: #cbe6ff; --hl-morbidity: #ffd0da; --hl-variable: #bdeed6;
          --hl-age: #ffd9bd; --hl-country: #d9e1ff; --hl-text: #e6e6e6; --hl-resource: #c9eff2;
          background: var(--lab-bg); color: var(--lab-ink);
          font-family: 'Schibsted Grotesk', ui-sans-serif, system-ui, sans-serif;
        }
        html[data-theme='dark'] .lab2 {
          --lab-bg: #12161f; --lab-surface: #1a202c; --lab-ink: #e7ebf3; --lab-muted: #9aa4b8; --lab-line: #2e3646; --lab-accent: #8fa8ff;
          --st-met: #34c79f; --st-partial: #f0b44c; --st-missed: #f0708a; --st-unknown: #5d6779;
          --hl-design: rgba(160,130,255,.32); --hl-size: rgba(255,200,60,.30); --hl-period: rgba(90,170,255,.30); --hl-morbidity: rgba(255,110,140,.30);
          --hl-variable: rgba(60,210,150,.28); --hl-age: rgba(255,150,80,.30); --hl-country: rgba(120,140,255,.30); --hl-text: rgba(200,200,200,.22); --hl-resource: rgba(70,200,210,.28);
        }
        .lab2-sheet { background: var(--lab-surface); border-bottom: 1px solid var(--lab-line); padding: 28px max(24px, calc((100vw - 1180px) / 2)) 22px; }
        .lab2-title { font-size: 1.05rem; font-weight: 600; letter-spacing: -0.005em; }
        .lab2-composer { position: relative; border-bottom: 2px solid var(--lab-ink); padding-bottom: 6px; }
        .lab2-type { font: 450 clamp(1.3rem, 2.2vw, 1.75rem)/1.45 'Schibsted Grotesk', ui-sans-serif, system-ui, sans-serif; letter-spacing: -0.012em; white-space: pre-wrap; overflow-wrap: break-word; padding: 0; margin: 0; }
        .lab2-mirror { min-height: 2.9em; color: transparent; }
        .lab2-input { position: absolute; inset: 0 0 6px 0; width: 100%; height: calc(100% - 6px); resize: none; background: transparent; color: var(--lab-ink); border: 0; outline: none; overflow: hidden; caret-color: var(--lab-accent); }
        .lab2-input::placeholder { color: var(--lab-muted); opacity: .6; }
        .lab2-ghost { border: 1px dashed var(--lab-line); border-radius: 999px; padding: 0 8px; font-size: .78rem; color: var(--lab-muted); }
        .lab2-ghost:hover { color: var(--lab-ink); border-color: var(--lab-muted); }
        .lab2-ai { font-size: .8rem; padding: 4px 12px; border-radius: 999px; border: 1px solid var(--lab-accent); color: var(--lab-accent); }
        .lab2-ai:disabled { opacity: .6; }
        .lab2-chip { display: inline-flex; align-items: center; gap: 8px; font-size: .86rem; padding: 4px 6px 4px 10px; border-radius: 8px; background: var(--chip); border: 1.5px solid transparent; color: var(--lab-ink); }
        .lab2-chip[data-req='0'] { background: transparent; border: 1.5px dashed var(--chip); }
        .lab2-chip[data-on='1'] { border-color: var(--lab-ink); }
        .lab2-chip:focus-visible, .lab2-row:focus-visible, .lab2 button:focus-visible { outline: 2px solid var(--lab-accent); outline-offset: 2px; }
        .lab2-chip-kind { font-size: .7rem; color: var(--lab-muted); }
        .lab2-chip-count { font-size: .72rem; font-variant-numeric: tabular-nums; background: var(--lab-surface); border-radius: 5px; padding: 0 6px; }
        .lab2-chip-add { background: transparent; border: 1.5px solid var(--lab-line); color: var(--lab-muted); padding-right: 10px; }
        .lab2-editor { margin-top: 12px; padding: 14px 16px; border: 1px solid var(--lab-line); border-radius: 10px; background: var(--lab-bg); }
        .lab2-results { padding: 20px max(24px, calc((100vw - 1180px) / 2)) 80px; }
        .lab2-summary { display: flex; flex-wrap: wrap; gap: 6px 24px; align-items: baseline; font-size: .95rem; margin-bottom: 14px; }
        .lab2-summary b { font-weight: 650; font-variant-numeric: tabular-nums; }
        .lab2-legend { display: inline-flex; gap: 14px; font-size: .74rem; color: var(--lab-muted); margin-left: auto; }
        .lab2-band { margin-top: 22px; }
        .lab2-band h2 { font-size: .82rem; font-weight: 600; color: var(--lab-muted); margin: 0 0 6px 2px; }
        .lab2-band h2 span { font-weight: 400; }
        .lab2-list { background: var(--lab-surface); border: 1px solid var(--lab-line); border-radius: 10px; overflow: hidden; }
        .lab2-row { display: grid; grid-template-columns: 14px minmax(160px, 1.4fr) minmax(90px, auto) 40px minmax(110px, 150px) 80px 96px; gap: 14px; align-items: center; padding: 7px 14px; width: 100%; text-align: left; font-size: .86rem; }
        .lab2-row:hover { background: color-mix(in srgb, var(--lab-accent) 5%, transparent); }
        .lab2-item + .lab2-item { border-top: 1px solid var(--lab-line); }
        .lab2-num { font-variant-numeric: tabular-nums; }
        .lab2-detail { padding: 6px 14px 16px 42px; display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr); gap: 28px; font-size: .84rem; }
        .lab2-more { margin-top: 18px; font-size: .86rem; color: var(--lab-accent); text-decoration: underline; }
        @media (max-width: 860px) {
          .lab2-row { grid-template-columns: 14px 1fr auto; }
          .lab2-row > .lab2-hide-sm { display: none; }
          .lab2-detail { grid-template-columns: 1fr; padding-left: 14px; }
        }
        @media (prefers-reduced-motion: no-preference) { .lab2-detail { animation: lab2-open .16s ease-out; } }
        @keyframes lab2-open { from { opacity: 0; transform: translateY(-3px); } to { opacity: 1; transform: none; } }
      `}</style>
    </main>
  );
}

// ----------------------------------------------------------------- bands

const maxN = 100000;
const logW = (n: number | null) => (n ? Math.max(4, (Math.log10(n) / Math.log10(maxN)) * 100) : 0);

function Band({title, hint, rows, criteria, expanded, toggle, addToDcr, dcr, near}: {
  title: string; hint?: string; rows: CohortResult[]; criteria: Criterion[]; expanded: Set<string>;
  toggle: (id: string) => void; addToDcr: (r: CohortResult) => void; dcr: any; near?: boolean;
}) {
  return (
    <div className="lab2-band">
      {title && <h2>{title} <span>· {rows.length}{hint ? ` · ${hint}` : ''}</span></h2>}
      {rows.length > 0 && (
        <div className="lab2-list">
          {rows.map(r => <Row key={r.id} r={r} criteria={criteria} open={expanded.has(r.id)} toggle={toggle} addToDcr={addToDcr} dcr={dcr} near={near} />)}
        </div>
      )}
    </div>
  );
}

function Row({r, criteria, open, toggle, addToDcr, dcr, near}: {
  r: CohortResult; criteria: Criterion[]; open: boolean; toggle: (id: string) => void; addToDcr: (r: CohortResult) => void; dcr: any; near?: boolean;
}) {
  const c = r.cohort;
  const n = participants(c);
  const s = yearOf(c.study_start), e = yearOf(c.study_end);
  const d = designOf(c);
  const met = criteria.filter(cr => r.evals[cr.id]?.status === 'met').length;
  const missId = near ? r.requiredMissed[0] : null;
  const missCr = missId ? criteria.find(cr => cr.id === missId) : null;
  const inDcr = (dcr?.cohorts?.[r.id] || []).length;
  const matchedVars = Object.values(r.evals).reduce((k, ev) => k + (ev.vars?.length || 0), 0);

  return (
    <div className="lab2-item">
      <button type="button" className="lab2-row" aria-expanded={open} onClick={() => toggle(r.id)}>
        <span aria-hidden style={{color: 'var(--lab-muted)', fontSize: 10}}>{open ? '▾' : '▸'}</span>
        <span className="min-w-0">
          <span className="font-semibold">{r.id}</span>
          <span className="block truncate text-xs" style={{color: missCr ? 'var(--st-partial)' : 'var(--lab-muted)'}}>
            {missCr ? `Would match if: ${missReason(missCr, r.evals[missCr.id])} were accepted` : c.institution}
          </span>
        </span>
        <span className="flex gap-[3px]" aria-label={`${met} of ${criteria.length} criteria met`}>
          {criteria.map(cr => (
            <StatusGlyph key={cr.id} status={r.evals[cr.id].status} size={13} title={`${describe(cr)} — ${STATUS_TEXT[r.evals[cr.id].status]}: ${r.evals[cr.id].value}`} />
          ))}
        </span>
        <span className="lab2-num text-xs lab2-hide-sm" style={{color: 'var(--lab-muted)'}}>{criteria.length ? `${met}/${criteria.length}` : ''}</span>
        <span className="flex items-center gap-2 lab2-hide-sm" title={n ? `${fmt(n)} participants` : 'size not reported'}>
          <span className="h-1.5 rounded-full" style={{width: `${logW(n)}%`, maxWidth: 70, minWidth: n ? 4 : 0, background: 'var(--lab-ink)', opacity: .7}} />
          <span className="lab2-num text-xs">{n ? fmt(n) : '—'}</span>
        </span>
        <span className="lab2-num text-xs lab2-hide-sm">{s || e ? `${s ?? '?'}–${e ?? '…'}` : '—'}</span>
        <span className="text-xs lab2-hide-sm truncate" style={{color: 'var(--lab-muted)'}}>{d ? DESIGN_LABEL[d] : '—'}</span>
      </button>
      {open && (
        <div className="lab2-detail">
          <div className="flex flex-col gap-2.5">
            {criteria.length === 0 && <p style={{color: 'var(--lab-muted)'}}>Add criteria to see how this cohort fits them.</p>}
            {criteria.map(cr => <Evidence key={cr.id} cr={cr} e={r.evals[cr.id]} />)}
          </div>
          <div className="flex flex-col gap-2">
            {c.study_objective && <p className="line-clamp-4" title={c.study_objective}>{c.study_objective}</p>}
            <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
              {[
                ['Morbidity', c.morbidity], ['Location', c.population_location], ['Age', c.age_group_inclusion],
                ['Sex', c.male_percentage != null ? `${c.male_percentage}% male` : ''], ['Primary outcome', c.primary_outcome_spec],
                ['Variables', `${Object.keys(c.variables || {}).length}`],
              ].filter(([, v]) => v).map(([k, v]) => (
                <React.Fragment key={k}><dt style={{color: 'var(--lab-muted)'}}>{k}</dt><dd className="line-clamp-2">{v}</dd></React.Fragment>
              ))}
            </dl>
            <div className="flex flex-wrap gap-2 mt-1">
              <Link href={{pathname: '/cohorts', query: {cohort: r.id}}} className="text-xs underline" style={{color: 'var(--lab-accent)'}}>Open in the explorer</Link>
              {matchedVars > 0 && (
                <button type="button" className="text-xs underline" style={{color: 'var(--lab-accent)'}} onClick={() => addToDcr(r)}>
                  Add {matchedVars} matched variable{matchedVars > 1 ? 's' : ''} to the data clean room
                </button>
              )}
              {inDcr > 0 && <span className="text-xs" style={{color: 'var(--st-met)'}}>{inDcr} in the data clean room</span>}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function Evidence({cr, e}: {cr: Criterion; e: Evaluation}) {
  const [all, setAll] = useState(false);
  const vars = e.vars || [];
  const shown = all ? vars : vars.slice(0, 6);
  return (
    <div className="flex gap-2.5 items-start">
      <span className="mt-1"><StatusGlyph status={e.status} /></span>
      <div className="min-w-0">
        <div><span className="font-medium">{describe(cr)}</span> <span style={{color: 'var(--lab-muted)'}}>— {e.value}</span>
          {cr.kind === 'variable' && cr.visit !== 'any' && <span className="text-xs ml-1" style={{color: 'var(--lab-muted)'}}>(needs {VISIT_SHORT[cr.visit]})</span>}
        </div>
        {shown.length > 0 && (
          <div className="flex flex-wrap gap-1 mt-1">
            {shown.map(v => (
              <span key={v.name} className="text-[11px] px-1.5 py-px rounded" style={{background: 'var(--lab-bg)', border: '1px solid var(--lab-line)'}}
                    title={`${v.label}${v.units ? ` (${v.units})` : ''}${v.count != null ? ` · ${v.count} values` : ''}${v.domain ? ` · ${v.domain}` : ''}`}>
                {v.name} <span style={{color: v.visit === 'baseline' ? 'var(--st-met)' : v.visit === 'followup' ? 'var(--lab-accent)' : 'var(--lab-muted)'}}>{v.visitLabel}</span>
              </span>
            ))}
            {vars.length > 6 && !all && <button type="button" className="text-[11px] underline" onClick={() => setAll(true)}>+{vars.length - 6} more</button>}
          </div>
        )}
      </div>
    </div>
  );
}
