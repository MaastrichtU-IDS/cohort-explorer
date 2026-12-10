// Shared UI for the explore-page prototypes. Colours come from CSS variables
// each page defines on its root (--lab-ink, --lab-muted, --lab-line,
// --lab-surface, --lab-accent, --st-met, --st-partial, --st-missed,
// --st-unknown), so every prototype keeps its own look.

import React, {useMemo, useState} from 'react';
import Link from 'next/link';
import {useRouter} from 'next/router';
import {
  ConceptEntry, Criterion, CriterionKind, DESIGN_LABEL, DesignKey, KIND_LABEL, ResourceKey, Status, VisitReq, newId,
} from './criteria';

// ------------------------------------------------------------ switcher

const VERSIONS = [
  {href: '/cohorts', label: 'Current'},
  {href: '/cohorts-v2', label: 'Composer'},
  {href: '/cohorts-v3', label: 'Plate'},
  {href: '/cohorts-v4', label: 'Atlas'},
  {href: '/cohorts-new', label: 'Sentence'},
];

/** Thin bar linking the prototypes, carrying the typed request (?q=) along. */
export function LabSwitcher({q}: {q?: string}) {
  const router = useRouter();
  return (
    <nav aria-label="Explore page prototypes" className="flex items-center gap-1 text-xs" style={{color: 'var(--lab-muted)'}}>
      <span className="mr-1">Prototype</span>
      {VERSIONS.map(v => {
        const active = router.pathname === v.href;
        const href = q && v.href !== '/cohorts' ? {pathname: v.href, query: {q}} : v.href;
        return (
          <Link key={v.href} href={href}
                className="px-2 py-0.5 rounded-full transition-colors"
                style={active ? {background: 'var(--lab-ink)', color: 'var(--lab-surface)'} : {border: '1px solid var(--lab-line)'}}>
            {v.label}
          </Link>
        );
      })}
    </nav>
  );
}

// -------------------------------------------------------------- status

export const STATUS_TEXT: Record<Status, string> = {met: 'meets', partial: 'partly meets', missed: 'misses', unknown: 'not reported'};

export function StatusGlyph({status, size = 12, title}: {status: Status; size?: number; title?: string}) {
  const common: React.CSSProperties = {width: size, height: size, borderRadius: 3, display: 'inline-block', flexShrink: 0};
  const style: React.CSSProperties =
    status === 'met' ? {...common, background: 'var(--st-met)'}
    : status === 'partial' ? {...common, background: 'linear-gradient(135deg, var(--st-partial) 50%, transparent 50%)', boxShadow: 'inset 0 0 0 1.5px var(--st-partial)'}
    : status === 'missed' ? {...common, boxShadow: 'inset 0 0 0 1.5px var(--st-missed)', opacity: 0.8}
    : {...common, background: 'repeating-linear-gradient(45deg, var(--st-unknown) 0 1.5px, transparent 1.5px 4px)', boxShadow: 'inset 0 0 0 1px var(--st-unknown)'};
  return <span role="img" aria-label={STATUS_TEXT[status]} title={title} style={style} />;
}

// ------------------------------------------------------- defaults

export function defaultCriterion(kind: CriterionKind, extra?: Partial<Criterion>): Criterion {
  const id = newId(kind);
  const base = {id, required: true};
  let c: Criterion;
  switch (kind) {
    case 'design': c = {...base, kind, values: ['rct', 'observational']}; break;
    case 'size': c = {...base, kind, min: 1000}; break;
    case 'period': c = {...base, kind, from: 2010}; break;
    case 'morbidity': c = {...base, kind, label: 'Heart failure', terms: ['heart failure'], codes: ['I50']}; break;
    case 'variable': c = {...base, kind, label: 'New measure', terms: [], visit: 'any'}; break;
    case 'age': c = {...base, kind, min: 18}; break;
    case 'country': c = {...base, kind, label: 'Netherlands', terms: ['netherlands', 'dutch']}; break;
    case 'text': c = {...base, kind, label: 'keyword', terms: []}; break;
    case 'resource': c = {...base, kind, what: 'eda'}; break;
  }
  return {...c, ...(extra as any)};
}

// ------------------------------------------------------- small inputs

const inputCls = 'px-2 py-1 rounded-md text-sm bg-transparent outline-none focus-visible:ring-2';
const inputStyle: React.CSSProperties = {border: '1px solid var(--lab-line)', color: 'var(--lab-ink)'};

function NumberField({label, value, onChange, placeholder}: {label: string; value?: number; onChange: (v?: number) => void; placeholder?: string}) {
  return (
    <label className="flex flex-col gap-1 text-xs" style={{color: 'var(--lab-muted)'}}>
      {label}
      <input type="number" className={inputCls + ' w-28'} style={inputStyle} value={value ?? ''} placeholder={placeholder}
             onChange={e => onChange(e.target.value === '' ? undefined : Number(e.target.value))} />
    </label>
  );
}

export function Segmented<T extends string>({options, value, onChange, label}: {options: [T, string][]; value: T; onChange: (v: T) => void; label: string}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-md overflow-hidden text-xs" style={{border: '1px solid var(--lab-line)'}}>
      {options.map(([v, l]) => (
        <button key={v} type="button" role="radio" aria-checked={value === v}
                className="px-2.5 py-1 focus-visible:outline focus-visible:outline-2"
                style={value === v ? {background: 'var(--lab-ink)', color: 'var(--lab-surface)'} : {color: 'var(--lab-ink)'}}
                onClick={() => onChange(v)}>{l}</button>
      ))}
    </div>
  );
}

/** Terms as removable tokens, with an input and suggestions from the
 * catalogue of measured concepts. */
export function TagEditor({values, onChange, catalog, placeholder = 'Add a term'}: {values: string[]; onChange: (v: string[]) => void; catalog?: ConceptEntry[]; placeholder?: string}) {
  const [draft, setDraft] = useState('');
  const sugg = useMemo(() => {
    if (!catalog || draft.trim().length < 2) return [];
    const d = draft.toLowerCase();
    return catalog.filter(c => c.label.toLowerCase().includes(d) && !values.includes(c.label)).slice(0, 6);
  }, [catalog, draft, values]);
  const add = (t: string) => { const v = t.trim(); if (v && !values.includes(v)) onChange([...values, v]); setDraft(''); };
  return (
    <div className="flex flex-col gap-1">
      <div className="flex flex-wrap gap-1 items-center">
        {values.map(v => (
          <span key={v} className="inline-flex items-center gap-1 pl-2 pr-1 py-0.5 rounded text-xs" style={{border: '1px solid var(--lab-line)'}}>
            {v}
            <button type="button" aria-label={`Remove ${v}`} className="px-1 opacity-60 hover:opacity-100" onClick={() => onChange(values.filter(x => x !== v))}>×</button>
          </span>
        ))}
        <input className={inputCls + ' min-w-[10rem] flex-1'} style={inputStyle} value={draft} placeholder={placeholder}
               onChange={e => setDraft(e.target.value)}
               onKeyDown={e => { if (e.key === 'Enter') { e.preventDefault(); add(draft); } }} />
      </div>
      {sugg.length > 0 && (
        <div className="flex flex-wrap gap-1 text-xs">
          {sugg.map(s => (
            <button key={s.label} type="button" className="px-2 py-0.5 rounded hover:underline" style={{color: 'var(--lab-accent)'}} onClick={() => add(s.label)}>
              + {s.label} <span style={{color: 'var(--lab-muted)'}}>({s.cohorts})</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------- editor

export function CriterionEditor({criterion: c, onChange, onRemove, catalog}: {
  criterion: Criterion; onChange: (c: Criterion) => void; onRemove: () => void; catalog?: ConceptEntry[];
}) {
  const set = (patch: Partial<Criterion>) => onChange({...c, ...patch} as Criterion);
  return (
    <div className="flex flex-wrap items-end gap-x-6 gap-y-3 text-sm" style={{color: 'var(--lab-ink)'}}>
      {c.kind === 'design' && (
        <div className="flex gap-1">
          {(['rct', 'observational', 'other'] as DesignKey[]).map(d => {
            const on = c.values.includes(d);
            return (
              <button key={d} type="button" aria-pressed={on} className="px-2.5 py-1 rounded-md text-xs"
                      style={on ? {background: 'var(--lab-ink)', color: 'var(--lab-surface)'} : {border: '1px solid var(--lab-line)'}}
                      onClick={() => set({values: on ? c.values.filter(x => x !== d) : [...c.values, d]} as any)}>
                {DESIGN_LABEL[d]}
              </button>
            );
          })}
        </div>
      )}
      {c.kind === 'size' && <>
        <NumberField label="At least" value={c.min} onChange={v => set({min: v} as any)} placeholder="any" />
        <NumberField label="At most" value={c.max} onChange={v => set({max: v} as any)} placeholder="any" />
      </>}
      {c.kind === 'period' && <>
        <NumberField label="Started in or after" value={c.from} onChange={v => set({from: v} as any)} placeholder="any" />
        <NumberField label="Ended in or before" value={c.to} onChange={v => set({to: v} as any)} placeholder="any" />
      </>}
      {c.kind === 'age' && <>
        <NumberField label="Includes ages from" value={c.min} onChange={v => set({min: v} as any)} placeholder="any" />
        <NumberField label="up to" value={c.max} onChange={v => set({max: v} as any)} placeholder="any" />
      </>}
      {(c.kind === 'morbidity' || c.kind === 'variable' || c.kind === 'country' || c.kind === 'text') && (
        <div className="flex flex-col gap-2 min-w-[18rem] flex-1">
          <label className="flex flex-col gap-1 text-xs" style={{color: 'var(--lab-muted)'}}>
            Name
            <input className={inputCls} style={inputStyle} value={c.label} onChange={e => set({label: e.target.value} as any)} />
          </label>
          <div className="text-xs" style={{color: 'var(--lab-muted)'}}>
            {c.kind === 'variable' ? 'Matches a variable whose name, label or concept contains any of' : c.kind === 'morbidity' ? 'Matches the study morbidity text containing any of' : 'Matches any of'}
          </div>
          <TagEditor values={c.terms} onChange={terms => set({terms} as any)} catalog={c.kind === 'variable' || c.kind === 'text' ? catalog : undefined} />
          {c.kind === 'morbidity' && <>
            <div className="text-xs" style={{color: 'var(--lab-muted)'}}>or an ICD-10 code starting with</div>
            <TagEditor values={c.codes} onChange={codes => set({codes} as any)} placeholder="e.g. I50" />
          </>}
        </div>
      )}
      {c.kind === 'variable' && (
        <div className="flex flex-col gap-1 text-xs" style={{color: 'var(--lab-muted)'}}>
          Measured
          <Segmented<VisitReq> label="Visits" value={c.visit} onChange={visit => set({visit} as any)}
                               options={[['any', 'Any visit'], ['baseline', 'Baseline'], ['followup', 'Follow-up'], ['both', 'Both']]} />
        </div>
      )}
      {c.kind === 'resource' && (
        <Segmented<ResourceKey> label="Resource" value={c.what} onChange={what => set({what} as any)}
                                options={[['eda', 'Variable profiling'], ['sample', 'Shuffled sample'], ['longitudinal', 'Longitudinal analysis']]} />
      )}
      <div className="flex items-center gap-3 ml-auto">
        <Segmented<'req' | 'opt'> label="Weight" value={c.required ? 'req' : 'opt'} onChange={v => set({required: v === 'req'})}
                                  options={[['req', 'Required'], ['opt', 'Nice to have']]} />
        {c.kind === 'morbidity' && (
          <button type="button" className="text-xs underline" onClick={() => onChange({id: c.id, required: c.required, kind: 'variable', label: c.label, terms: c.terms, visit: 'any'})}>
            Look for it as a variable instead
          </button>
        )}
        {c.kind === 'variable' && (
          <button type="button" className="text-xs underline" onClick={() => onChange({id: c.id, required: c.required, kind: 'morbidity', label: c.label, terms: c.terms, codes: []})}>
            Treat as study morbidity
          </button>
        )}
        <button type="button" className="text-xs px-2 py-1 rounded-md" style={{color: 'var(--st-missed)', border: '1px solid var(--lab-line)'}} onClick={onRemove}>
          Remove
        </button>
      </div>
    </div>
  );
}

// ------------------------------------------------------- add menu

const ADDABLE: CriterionKind[] = ['variable', 'morbidity', 'design', 'size', 'period', 'age', 'country', 'text', 'resource'];

/** "Add criterion": a measure picker over the concept catalogue first (the
 * common case), then the other kinds. */
export function AddCriterionMenu({catalog, onAdd, onClose}: {catalog: ConceptEntry[]; onAdd: (c: Criterion) => void; onClose: () => void}) {
  const [q, setQ] = useState('');
  const list = useMemo(() => {
    const d = q.trim().toLowerCase();
    return (d ? catalog.filter(c => c.label.toLowerCase().includes(d)) : catalog).slice(0, 12);
  }, [catalog, q]);
  return (
    <div className="flex flex-col gap-3 text-sm" style={{color: 'var(--lab-ink)'}}>
      <div className="flex items-center gap-2">
        <input autoFocus className={inputCls + ' flex-1'} style={inputStyle} placeholder="Find a measured concept, e.g. ejection fraction"
               value={q} onChange={e => setQ(e.target.value)}
               onKeyDown={e => {
                 if (e.key === 'Escape') onClose();
                 if (e.key === 'Enter' && q.trim()) { onAdd(defaultCriterion('variable', {label: list[0]?.label || q.trim(), terms: [list[0]?.label || q.trim()]} as any)); }
               }} />
        <button type="button" className="text-xs underline" onClick={onClose}>Close</button>
      </div>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-x-4 gap-y-0.5 text-xs">
        {list.map(c => (
          <button key={c.label} type="button" className="text-left flex justify-between gap-2 px-1.5 py-1 rounded hover:bg-black/5"
                  onClick={() => onAdd(defaultCriterion('variable', {label: c.label, terms: [c.label]} as any))}>
            <span className="truncate">{c.label}</span>
            <span style={{color: 'var(--lab-muted)'}}>{c.cohorts} cohort{c.cohorts > 1 ? 's' : ''}</span>
          </button>
        ))}
        {list.length === 0 && <span style={{color: 'var(--lab-muted)'}}>No concept with that name. Press Enter to look for “{q}” in variable names and labels.</span>}
      </div>
      <div className="flex flex-wrap gap-1 text-xs items-center">
        <span style={{color: 'var(--lab-muted)'}}>Or add</span>
        {ADDABLE.filter(k => k !== 'variable').map(k => (
          <button key={k} type="button" className="px-2 py-0.5 rounded-full" style={{border: '1px solid var(--lab-line)'}} onClick={() => onAdd(defaultCriterion(k))}>
            {KIND_LABEL[k].toLowerCase()}
          </button>
        ))}
      </div>
    </div>
  );
}

/** Google Fonts for a prototype, loaded at runtime (falls back to system faces). */
export function fontHref(families: string[]) {
  return `https://fonts.googleapis.com/css2?${families.map(f => `family=${f}`).join('&')}&display=swap`;
}
