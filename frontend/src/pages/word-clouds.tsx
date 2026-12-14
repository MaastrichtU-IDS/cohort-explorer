'use client';

// Admin page: the word clouds of the explore page's sentence search
// (/cohorts-new), one per criterion: medication, and recorded data (every
// other variable: measurements, conditions, observations, procedures…). Lists every item of each cloud (words, 2- and 3-word phrases of
// the variable labels and value names, and standardized concept names; every
// way an item is written counts as one item) with its counts, the ways it is
// written, and whether it is shown, left out as redundant (a longer phrase
// containing it has the same counts), or excluded by an admin. Admins exclude
// and restore items, merge items that mean the same ("acei" into "ACE
// inhibitors") and split them again, and accept or reject suggested merges
// (items whose variables are mostly mapped to the same standard concept).
// Stored on the server (/api/word-cloud-exclusions, /api/word-cloud-merges).

import React, {useEffect, useMemo, useState} from 'react';
import Link from 'next/link';
import AdminOnly from '@/components/AdminOnly';
import {useCohorts} from '@/components/CohortsContext';
import {Cohort} from '@/types';
import {
  CloudSettings, DOMAIN_KEYS, DOMAIN_TITLE, DomainKey, NO_EXCLUSIONS, NO_MERGES, Phrase, PhraseStatus, SOURCE_TEXT, SUB_DOMAINS,
  fetchCloudSettings, mergeSuggestions, phraseVocabulary, setExclusion, setMerge,
} from '@/components/explore-lab/phrases';
import {foldKey} from '@/components/explore-lab/fold';

const PAGE = 400;
const kindText = (p: Phrase) => p.kind === 'concept' ? 'Concept name'
  : p.words === 1 ? '1 word'
  : `${p.words} words, ${p.forms.length === 2 ? 'as written and without stop words' : p.forms[0] === 'raw' ? 'as written' : 'stop words removed'}`;
const studies = (n: number) => `${n} stud${n === 1 ? 'y' : 'ies'}`;
const EMPTY: CloudSettings = {excluded: NO_EXCLUSIONS, merges: NO_MERGES, rejected: NO_EXCLUSIONS};

export default function WordCloudsPage() {
  return <AdminOnly><WordClouds /></AdminOnly>;
}

function WordClouds() {
  const {cohortsData, isLoading} = useCohorts();
  const cohorts: Record<string, Cohort> = useMemo(() => cohortsData || {}, [cohortsData]);
  const [cfg, setCfg] = useState<CloudSettings>(EMPTY);
  const [domain, setDomain] = useState<DomainKey>('drug');
  const [status, setStatus] = useState<PhraseStatus | 'all'>('all');
  const [kind, setKind] = useState<'all' | '1' | '2' | '3' | 'concept'>('all');
  const [q, setQ] = useState('');
  const [limit, setLimit] = useState(PAGE);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [mergeFrom, setMergeFrom] = useState<string | null>(null);
  const [mergeTo, setMergeTo] = useState('');
  const [showAllSugg, setShowAllSugg] = useState(false);

  useEffect(() => { fetchCloudSettings().then(setCfg); }, []);

  const vocab = useMemo(() => {
    const out: Record<string, Phrase[]> = {};
    DOMAIN_KEYS.forEach(d => { out[d] = phraseVocabulary(cohorts, d, cfg.excluded[d], cfg.merges[d]); });
    return out as Record<DomainKey, Phrase[]>;
  }, [cohorts, cfg]);
  const index = useMemo(() => new Map((vocab[domain] || []).map(p => [p.key, p])), [vocab, domain]);

  const counts = (d: DomainKey) => {
    const v = vocab[d] || [];
    return {shown: v.filter(p => p.status === 'shown').length, redundant: v.filter(p => p.status === 'redundant').length, admin: v.filter(p => p.status === 'admin').length, merged: Object.keys(cfg.merges[d] || {}).length};
  };
  const items = useMemo(() => {
    const d = q.trim().toLowerCase(), fq = foldKey(d);
    return (vocab[domain] || []).filter(p =>
      (status === 'all' || p.status === status)
      && (kind === 'all' || (kind === 'concept' ? p.kind === 'concept' : p.kind !== 'concept' && String(p.words) === kind))
      && (!d || (fq && p.key.includes(fq)) || p.variants.some(v => v.text.toLowerCase().includes(d))));
  }, [vocab, domain, status, kind, q]);
  const suggestions = useMemo(() => mergeSuggestions(vocab[domain] || [], cfg.rejected[domain]), [vocab, domain, cfg]);
  // Exclusions and merges that name items no cohort has any more (a dictionary changed).
  const staleExcluded = useMemo(() => (cfg.excluded[domain] || []).filter(x => !index.has(foldKey(x))), [cfg, domain, index]);
  const staleMerges = useMemo(() => Object.entries(cfg.merges[domain] || {}).filter(([from, to]) =>
    !(vocab[domain] || []).some(p => p.merged.some(m => m.key === from)) && !index.has(from) && !index.has(to)), [cfg, domain, vocab, index]);

  const run = async (id: string, f: () => Promise<CloudSettings>) => {
    setBusy(id); setError(null);
    try { setCfg(await f()); return true; }
    catch (e: any) { setError(String(e?.message || e)); return false; }
    finally { setBusy(null); }
  };
  // Restoring removes every stored form of the item (older entries were stored as written).
  const restore = (key: string) => run(key, async () => {
    let out = cfg;
    for (const x of (cfg.excluded[domain] || []).filter(x => foldKey(x) === key || x === key)) out = await setExclusion(domain, x, false);
    return out;
  });
  const merge = async (from: string) => {
    const t = mergeTo.trim();
    const target = (vocab[domain] || []).find(p => p.text.toLowerCase() === t.toLowerCase()) || index.get(foldKey(t));
    if (!target) { setError(`No item “${t}” in the ${DOMAIN_TITLE[domain].toLowerCase()} cloud.`); return; }
    if (target.key === from) { setError('An item cannot be merged into itself.'); return; }
    if (await run(from, () => setMerge(domain, from, target.key, 'merge'))) { setMergeFrom(null); setMergeTo(''); }
  };
  const textOf = (key: string) => index.get(key)?.text || key;

  return (
    <main className="min-h-screen bg-base-200 px-6 py-8">
      <div className="max-w-6xl mx-auto flex flex-col gap-5">
        <div>
          <h1 className="text-2xl font-semibold">Word clouds of the sentence search</h1>
          <p className="text-sm opacity-70 mt-1 max-w-3xl">
            The items offered for each criterion of the <Link className="link" href="/cohorts-new">explore page&apos;s sentence search</Link>: the words and the 2- and 3-word
            phrases of the variable labels and value names (as written, and with stop words removed), and the standardized concept names of the variables and their values,
            from every cohort: medication, and recorded data (every other OMOP domain, and variables without one). The ways a term is written (case, punctuation, hyphens, plurals) are one item. It is shown as its standardized concept name when
            it has one, otherwise as most studies write it. An item is left out as redundant when a longer phrase that contains it has the same counts. What you exclude or
            merge here applies to everyone. Merging an item into another makes both find the variables of each.
          </p>
        </div>

        <div role="tablist" className="tabs tabs-boxed w-fit">
          {DOMAIN_KEYS.map(d => (
            <button key={d} type="button" role="tab" aria-selected={domain === d} className={`tab gap-2 ${domain === d ? 'tab-active' : ''}`} onClick={() => { setDomain(d); setLimit(PAGE); setMergeFrom(null); }}>
              {DOMAIN_TITLE[d]} <span className="text-xs opacity-70">{counts(d).shown}</span>
            </button>
          ))}
        </div>

        {(() => { const c = counts(domain); return (
          <div className="flex flex-wrap gap-6 text-sm">
            <span><b>{c.shown}</b> shown</span>
            <span><b>{c.redundant}</b> redundant</span>
            <span><b>{c.admin}</b> admin excluded</span>
            <span><b>{c.merged}</b> merged into others</span>
          </div>
        ); })()}
        {error && <div className="alert alert-error text-sm">{error}</div>}

        {suggestions.length > 0 && (
          <div className="bg-base-100 rounded-xl border border-base-300 p-4">
            <h2 className="font-semibold text-sm">Suggested merges <span className="opacity-60 font-normal">({suggestions.length})</span></h2>
            <p className="text-xs opacity-70 mb-2">Most variables of both items are mapped to the same standard concept, and neither contains the other&apos;s words. Abbreviations and synonyms show up here.</p>
            <ul className="flex flex-col gap-1">
              {(showAllSugg ? suggestions : suggestions.slice(0, 12)).map(s => {
                const id = `${s.from.key}>${s.to.key}`;
                return (
                  <li key={id} className="flex flex-wrap items-center gap-2 text-sm">
                    <span className="font-medium">{s.from.text}</span><span className="text-xs opacity-60">{s.from.vars} vars, {studies(s.from.cohorts)}</span>
                    <span className="opacity-60">→</span>
                    <span className="font-medium">{s.to.text}</span><span className="text-xs opacity-60">{s.to.vars} vars, {studies(s.to.cohorts)}</span>
                    <span className="text-xs opacity-60">· concept {s.concept}</span>
                    <span className="ml-auto flex gap-1">
                      <button type="button" className="btn btn-xs btn-primary" disabled={busy === id} onClick={() => run(id, () => setMerge(domain, s.from.key, s.to.key, 'merge'))}>Merge</button>
                      <button type="button" className="btn btn-xs btn-ghost" disabled={busy === id} onClick={() => run(id, () => setMerge(domain, s.from.key, s.to.key, 'reject'))}>Not the same</button>
                    </span>
                  </li>
                );
              })}
            </ul>
            {suggestions.length > 12 && <button type="button" className="btn btn-xs btn-ghost mt-2" onClick={() => setShowAllSugg(!showAllSugg)}>{showAllSugg ? 'Show fewer' : `Show all ${suggestions.length}`}</button>}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-3">
          <input className="input input-bordered input-sm w-72" placeholder="Filter by text (any spelling)" value={q} onChange={e => { setQ(e.target.value); setLimit(PAGE); }} />
          <div className="join">
            {([['all', 'All'], ['shown', 'Shown'], ['redundant', 'Redundant'], ['admin', 'Admin excluded']] as const).map(([k, l]) => (
              <button key={k} type="button" className={`join-item btn btn-sm ${status === k ? 'btn-active' : ''}`} onClick={() => { setStatus(k); setLimit(PAGE); }}>{l}</button>
            ))}
          </div>
          <div className="join">
            {([['all', 'Any length'], ['1', '1 word'], ['2', '2 words'], ['3', '3 words'], ['concept', 'Concepts']] as const).map(([k, l]) => (
              <button key={k} type="button" className={`join-item btn btn-sm ${kind === k ? 'btn-active' : ''}`} onClick={() => { setKind(k); setLimit(PAGE); }}>{l}</button>
            ))}
          </div>
        </div>
        {isLoading && !Object.keys(cohorts).length && <p className="opacity-60">Loading cohorts…</p>}

        <datalist id="wc-items">{(vocab[domain] || []).filter(p => p.status !== 'admin').slice(0, 3000).map(p => <option key={p.key} value={p.text} />)}</datalist>
        <div className="bg-base-100 rounded-xl border border-base-300 overflow-x-auto">
          <table className="table table-sm">
            <thead>
              <tr><th>Item</th><th>Also written</th><th>Kind</th><th className="text-right">Variables</th><th className="text-right">Studies</th><th>Status</th><th /></tr>
            </thead>
            <tbody>
              {items.slice(0, limit).map(p => {
                const others = p.variants.filter(v => v.text !== p.text);
                return (
                  <tr key={p.key} className={p.status === 'shown' ? '' : 'opacity-70'}>
                    <td>
                      <span className={p.kind === 'concept' ? 'inline-block border border-base-content/25 bg-base-200 rounded-md px-1.5 shadow-sm' : ''}>{p.text}</span>
                      <div className="text-[11px] opacity-60">from the {p.sources.map(x => SOURCE_TEXT[x]).join(', ')}{domain === 'records' ? ` · ${SUB_DOMAINS.filter(d => p.subDomains[d]).map(d => `${d} ${p.subDomains[d]}`).join(', ')}` : ''}</div>
                      {p.merged.length > 0 && (
                        <div className="flex flex-wrap gap-1 mt-1">
                          {p.merged.map(m => (
                            <span key={m.key} className="badge badge-sm badge-outline gap-1" title="Merged into this item by an admin">
                              + {m.text}
                              <button type="button" className="link text-[10px]" disabled={busy === m.key} onClick={() => run(m.key, () => setMerge(domain, m.key, null, 'split'))}>split</button>
                            </span>
                          ))}
                        </div>
                      )}
                    </td>
                    <td className="text-xs max-w-xs">
                      {others.slice(0, 6).map(v => <span key={`${v.concept}${v.text}`} className="mr-2 whitespace-nowrap">{v.text} <span className="opacity-50">({v.cohorts})</span></span>)}
                      {others.length > 6 && <span className="opacity-60">+{others.length - 6} more</span>}
                    </td>
                    <td className="text-xs opacity-70 whitespace-nowrap">{kindText(p)}</td>
                    <td className="text-right tabular-nums">{p.vars}</td>
                    <td className="text-right tabular-nums">{p.cohorts}</td>
                    <td className="text-xs">
                      {p.status === 'shown' && <span className="badge badge-sm badge-success badge-outline">shown</span>}
                      {p.status === 'redundant' && <span title="A longer phrase containing it has the same counts"><span className="badge badge-sm badge-ghost">redundant</span> <span className="opacity-70">of “{textOf(p.redundantOf || '')}”</span></span>}
                      {p.status === 'admin' && <span className="badge badge-sm badge-warning">admin excluded</span>}
                    </td>
                    <td className="text-right whitespace-nowrap">
                      {mergeFrom === p.key ? (
                        <form className="flex items-center gap-1 justify-end" onSubmit={e => { e.preventDefault(); merge(p.key); }}>
                          <input autoFocus list="wc-items" className="input input-bordered input-xs w-48" placeholder="Merge into…" value={mergeTo} onChange={e => setMergeTo(e.target.value)} />
                          <button type="submit" className="btn btn-xs btn-primary" disabled={!mergeTo.trim() || busy === p.key}>Merge</button>
                          <button type="button" className="btn btn-xs btn-ghost" onClick={() => { setMergeFrom(null); setMergeTo(''); }}>Cancel</button>
                        </form>
                      ) : (
                        <span className="flex gap-1 justify-end">
                          <button type="button" className="btn btn-xs btn-ghost" onClick={() => { setMergeFrom(p.key); setMergeTo(''); }}>Merge into…</button>
                          {p.status === 'admin'
                            ? <button type="button" className="btn btn-xs" disabled={busy === p.key} onClick={() => restore(p.key)}>Restore</button>
                            : <button type="button" className="btn btn-xs btn-ghost" disabled={busy === p.key} onClick={() => run(p.key, () => setExclusion(domain, p.key, true))}>Exclude</button>}
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
              {items.length === 0 && <tr><td colSpan={7} className="opacity-60">Nothing matches these filters.</td></tr>}
            </tbody>
          </table>
        </div>
        {items.length > limit && <button type="button" className="btn btn-sm w-fit" onClick={() => setLimit(limit + PAGE)}>Show {Math.min(PAGE, items.length - limit)} more of {items.length - limit}</button>}

        {(staleExcluded.length > 0 || staleMerges.length > 0) && (
          <div className="bg-base-100 rounded-xl border border-base-300 p-4 flex flex-col gap-3">
            <div>
              <h2 className="font-semibold text-sm mb-1">Exclusions and merges of items no cohort has any more</h2>
              <p className="text-xs opacity-70">They stay on the list and apply again if a dictionary brings the items back.</p>
            </div>
            {staleExcluded.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {staleExcluded.map(s => (
                  <span key={s} className="badge gap-2">{s.replace(/^concept:/, '')}<button type="button" className="link text-xs" disabled={busy === s} onClick={() => run(s, () => setExclusion(domain, s, false))}>Restore</button></span>
                ))}
              </div>
            )}
            {staleMerges.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {staleMerges.map(([from, to]) => (
                  <span key={from} className="badge gap-2">{from} → {to}<button type="button" className="link text-xs" disabled={busy === from} onClick={() => run(from, () => setMerge(domain, from, null, 'split'))}>Split</button></span>
                ))}
              </div>
            )}
          </div>
        )}

        {(cfg.rejected[domain] || []).length > 0 && (
          <details className="bg-base-100 rounded-xl border border-base-300 p-4 text-sm">
            <summary className="cursor-pointer font-semibold">Rejected merge suggestions ({cfg.rejected[domain].length})</summary>
            <div className="flex flex-wrap gap-2 mt-2">
              {cfg.rejected[domain].map(r => {
                const [from, to] = r.split('>');
                return <span key={r} className="badge gap-2">{textOf(from)} → {textOf(to)}<button type="button" className="link text-xs" disabled={busy === r} onClick={() => run(r, () => setMerge(domain, from, to, 'unreject'))}>Suggest again</button></span>;
              })}
            </div>
          </details>
        )}
      </div>
    </main>
  );
}
