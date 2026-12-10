'use client';

// Admin page: the word clouds of the explore page's sentence search
// (/cohorts-new), one per criterion (medication, measurement, condition,
// observation). Lists every item of each cloud (words, 2- and 3-word phrases
// of the variable labels as written and with stop words removed, and
// standardized concept names) with its counts and whether it is shown, left out
// as redundant (a longer phrase containing it has the same counts), or excluded
// by an admin. Admins add to or remove from the "admin excluded" list here; the
// list is stored on the server (/api/word-cloud-exclusions).

import React, {useEffect, useMemo, useState} from 'react';
import Link from 'next/link';
import AdminOnly from '@/components/AdminOnly';
import {useCohorts} from '@/components/CohortsContext';
import {Cohort} from '@/types';
import {
  DOMAIN_KEYS, DOMAIN_TITLE, DomainKey, Exclusions, NO_EXCLUSIONS, Phrase, PhraseStatus, fetchExclusions, phraseVocabulary, setExclusion,
} from '@/components/explore-lab/phrases';

const PAGE = 400;
const kindText = (p: Phrase) => p.kind === 'concept' ? 'Concept name'
  : p.words === 1 ? '1 word'
  : `${p.words} words, ${p.forms.length === 2 ? 'as written and without stop words' : p.forms[0] === 'raw' ? 'as written' : 'stop words removed'}`;

export default function WordCloudsPage() {
  return <AdminOnly><WordClouds /></AdminOnly>;
}

function WordClouds() {
  const {cohortsData, isLoading} = useCohorts();
  const cohorts: Record<string, Cohort> = useMemo(() => cohortsData || {}, [cohortsData]);
  const [exclusions, setExclusions] = useState<Exclusions>(NO_EXCLUSIONS);
  const [domain, setDomain] = useState<DomainKey>('drug');
  const [status, setStatus] = useState<PhraseStatus | 'all'>('all');
  const [kind, setKind] = useState<'all' | '1' | '2' | '3' | 'concept'>('all');
  const [q, setQ] = useState('');
  const [limit, setLimit] = useState(PAGE);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { fetchExclusions().then(setExclusions); }, []);

  const vocab = useMemo(() => {
    const out: Record<string, Phrase[]> = {};
    DOMAIN_KEYS.forEach(d => { out[d] = phraseVocabulary(cohorts, d, exclusions[d]); });
    return out as Record<DomainKey, Phrase[]>;
  }, [cohorts, exclusions]);

  const counts = (d: DomainKey) => {
    const v = vocab[d] || [];
    return {shown: v.filter(p => p.status === 'shown').length, redundant: v.filter(p => p.status === 'redundant').length, admin: v.filter(p => p.status === 'admin').length};
  };
  const items = useMemo(() => {
    const d = q.trim().toLowerCase();
    return (vocab[domain] || []).filter(p =>
      (status === 'all' || p.status === status)
      && (kind === 'all' || (kind === 'concept' ? p.kind === 'concept' : p.kind !== 'concept' && String(p.words) === kind))
      && (!d || p.text.toLowerCase().includes(d)));
  }, [vocab, domain, status, kind, q]);
  // Excluded phrases that the clouds no longer contain (a dictionary changed).
  const stale = useMemo(() => {
    const keys = new Set((vocab[domain] || []).map(p => p.key.toLowerCase()));
    return (exclusions[domain] || []).filter(p => !keys.has(p));
  }, [vocab, exclusions, domain]);

  const toggle = async (key: string, excluded: boolean) => {
    setBusy(key); setError(null);
    try { setExclusions(await setExclusion(domain, key, excluded)); }
    catch (e: any) { setError(String(e?.message || e)); }
    finally { setBusy(null); }
  };
  const textOf = (key: string) => (vocab[domain] || []).find(p => p.key === key)?.text || key;

  return (
    <main className="min-h-screen bg-base-200 px-6 py-8">
      <div className="max-w-6xl mx-auto flex flex-col gap-5">
        <div>
          <h1 className="text-2xl font-semibold">Word clouds of the sentence search</h1>
          <p className="text-sm opacity-70 mt-1 max-w-3xl">
            The items offered for each criterion of the <Link className="link" href="/cohorts-new">explore page&apos;s sentence search</Link>: the words, the 2- and 3-word phrases of the variable labels
            (as written, and with stop words removed), and the standardized concept names. They come from the variables of every cohort in that OMOP domain.
            An item is left out as redundant when a longer phrase that contains it has the same counts. Items you exclude here go to the admin-excluded list,
            which applies to everyone.
          </p>
        </div>

        <div role="tablist" className="tabs tabs-boxed w-fit">
          {DOMAIN_KEYS.map(d => {
            const c = counts(d);
            return (
              <button key={d} type="button" role="tab" aria-selected={domain === d} className={`tab gap-2 ${domain === d ? 'tab-active' : ''}`} onClick={() => { setDomain(d); setLimit(PAGE); }}>
                {DOMAIN_TITLE[d]} <span className="text-xs opacity-70">{c.shown}</span>
              </button>
            );
          })}
        </div>

        {(() => { const c = counts(domain); return (
          <div className="flex flex-wrap gap-6 text-sm">
            <span><b>{c.shown}</b> shown</span>
            <span><b>{c.redundant}</b> redundant</span>
            <span><b>{c.admin}</b> admin excluded</span>
          </div>
        ); })()}

        <div className="flex flex-wrap items-center gap-3">
          <input className="input input-bordered input-sm w-72" placeholder="Filter by text" value={q} onChange={e => { setQ(e.target.value); setLimit(PAGE); }} />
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
        {error && <div className="alert alert-error text-sm">{error}</div>}
        {isLoading && !Object.keys(cohorts).length && <p className="opacity-60">Loading cohorts…</p>}

        <div className="bg-base-100 rounded-xl border border-base-300 overflow-x-auto">
          <table className="table table-sm">
            <thead>
              <tr><th>Item</th><th>Kind</th><th className="text-right">Variables</th><th className="text-right">Studies</th><th>Status</th><th /></tr>
            </thead>
            <tbody>
              {items.slice(0, limit).map(p => (
                <tr key={p.key} className={p.status === 'shown' ? '' : 'opacity-70'}>
                  <td className={p.kind === 'concept' ? 'italic' : ''}>{p.text}</td>
                  <td className="text-xs opacity-70 whitespace-nowrap">{kindText(p)}</td>
                  <td className="text-right tabular-nums">{p.vars}</td>
                  <td className="text-right tabular-nums">{p.cohorts}</td>
                  <td className="text-xs">
                    {p.status === 'shown' && <span className="badge badge-sm badge-success badge-outline">shown</span>}
                    {p.status === 'redundant' && <span title="A longer phrase containing it has the same counts"><span className="badge badge-sm badge-ghost">redundant</span> <span className="opacity-70">of “{textOf(p.redundantOf || '')}”</span></span>}
                    {p.status === 'admin' && <span className="badge badge-sm badge-warning">admin excluded</span>}
                  </td>
                  <td className="text-right">
                    {p.status === 'admin'
                      ? <button type="button" className="btn btn-xs" disabled={busy === p.key} onClick={() => toggle(p.key, false)}>Restore</button>
                      : <button type="button" className="btn btn-xs btn-ghost" disabled={busy === p.key} onClick={() => toggle(p.key, true)}>Exclude</button>}
                  </td>
                </tr>
              ))}
              {items.length === 0 && <tr><td colSpan={6} className="opacity-60">Nothing matches these filters.</td></tr>}
            </tbody>
          </table>
        </div>
        {items.length > limit && <button type="button" className="btn btn-sm w-fit" onClick={() => setLimit(limit + PAGE)}>Show {Math.min(PAGE, items.length - limit)} more of {items.length - limit}</button>}

        {stale.length > 0 && (
          <div className="bg-base-100 rounded-xl border border-base-300 p-4">
            <h2 className="font-semibold text-sm mb-1">Excluded items no cohort has any more</h2>
            <p className="text-xs opacity-70 mb-2">They stay on the list and apply again if a dictionary brings them back.</p>
            <div className="flex flex-wrap gap-2">
              {stale.map(s => (
                <span key={s} className="badge gap-2">{s.replace(/^concept:/, '')}<button type="button" className="link text-xs" disabled={busy === s} onClick={() => toggle(s, false)}>Restore</button></span>
              ))}
            </div>
          </div>
        )}
      </div>
    </main>
  );
}
