'use client';

// Data Quality Dashboard (/data-quality): every known issue of a cohort, from
// the dictionary syntax check every upload goes through, the OMOP concept-code
// check, the dictionary-vs-data checks on the variable profiling, and the
// suspect values. Without a cohort chosen the page shows one card per cohort;
// with one (?cohort=…) it shows that cohort's issues (components/
// DataQualityIssues), its concept check, and whether its issues are shared on
// the explore page with the cohort's owners, and which types.

import React, {useCallback, useEffect, useMemo, useState} from 'react';
import {CheckCircle, Eye, EyeOff, Play, RefreshCw, Search} from 'react-feather';
import {useRouter} from 'next/router';
import {apiUrl} from '@/utils';
import AdminOnly from '@/components/AdminOnly';
import {BLUE, CohortIssuesView, ConceptJob, Payload, fmtDay, fmtDayFirst, typeLabel} from '@/components/DataQualityIssues';

type Sharing = {enabled: boolean; types: string[]; updated_at?: string; updated_by?: string;
                // An admin confirmed sharing types that are not meant for the data owners.
                not_for_owners_confirmed?: boolean};

// Shared by default: every type meant for the data owners.
const defaultSharedTypes = (data: Payload): string[] => data.types.filter(t => !t.not_for_owners).map(t => t.key);

// The explore page's data quality tab for one cohort, a saved setting, kept
// apart from the list's filters: a strip that says whether the tab is shown and
// with how many issue types, and a dialog to choose the types. Saved at each change.
const ExplorePageSetting = ({cohort, data, sharing, onChange}: {
  cohort: string;
  data: Payload;
  sharing: Sharing;
  onChange: (next: Sharing) => void;
}) => {
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [choosing, setChoosing] = useState(false);
  // A selection waiting for the admin to confirm sharing types not meant for the data owners.
  const [pending, setPending] = useState<string[] | null>(null);
  const selected = new Set(sharing.types);
  const notForOwners = new Set(data.types.filter(t => t.not_for_owners).map(t => t.key));

  const save = async (patch: Record<string, unknown>, optimistic?: Partial<Sharing>) => {
    setSaving(true);
    setError(null);
    const previous = sharing;
    if (optimistic) onChange({...sharing, ...optimistic});
    try {
      const r = await fetch(`${apiUrl}/api/data-quality/sharing/${encodeURIComponent(cohort)}`, {
        method: 'PUT', credentials: 'include',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(patch),
      });
      if (!r.ok) {
        const detail = (await r.json().catch(() => ({}))).detail;
        throw new Error((typeof detail === 'string' ? detail : detail?.message) || `HTTP ${r.status}`);
      }
      const d = await r.json();
      onChange({enabled: !!d.enabled, types: d.types || [], updated_at: d.updated_at, updated_by: d.updated_by,
                not_for_owners_confirmed: !!d.not_for_owners_confirmed});
    } catch (e: any) {
      onChange(previous);
      setError(e?.message || 'Could not save');
    } finally {
      setSaving(false);
    }
  };

  // Asked once per cohort: again only after these types (or the whole tab) were hidden.
  const requestTypes = (types: string[]) => {
    const adds = types.some(k => notForOwners.has(k) && !selected.has(k));
    if (adds && !sharing.not_for_owners_confirmed) setPending(types);
    else save({types}, {types});
  };
  const ordered = (keys: Set<string>) => data.types.filter(t => keys.has(t.key)).map(t => t.key);
  const toggle = (key: string) => {
    const next = new Set(selected);
    if (next.has(key)) next.delete(key); else next.add(key);
    requestTypes(ordered(next));
  };
  const setGroup = (category: string | null, on: boolean) => {
    const next = new Set(selected);
    for (const t of data.types) if (category === null || t.category === category) { if (on) next.add(t.key); else next.delete(t.key); }
    requestTypes(ordered(next));
  };

  const shownTo = `the platform admins and ${cohort}'s owners`;
  return (
    <section aria-labelledby="explore-tab-heading"
             className="rounded-lg border border-red-200 bg-red-50/70 text-red-950 dark:bg-red-950/20 dark:text-red-100 dark:border-red-900 px-4 py-3 flex flex-wrap items-center gap-x-5 gap-y-2">
      <span className="text-red-700 dark:text-red-300" aria-hidden="true">{sharing.enabled ? <Eye size={20} /> : <EyeOff size={20} />}</span>
      <div className="flex-1 min-w-[16rem]">
        <h2 id="explore-tab-heading" className="text-sm font-semibold">Explore page tab</h2>
        <p className="text-xs opacity-80">
          {sharing.enabled
            ? <>Shown to {shownTo}, with {selected.size} of {data.types.length} issue types. Saved as you change it.</>
            : <>Hidden. Show it to give {shownTo} a data quality tab on the cohort&apos;s card.</>}
          {sharing.updated_at && <> Last changed {fmtDayFirst(sharing.updated_at)}{sharing.updated_by ? ` by ${sharing.updated_by}` : ''}.</>}
        </p>
        {error && <p className="text-error text-xs">{error}</p>}
      </div>
      {sharing.enabled && (
        <button className="btn btn-sm btn-outline border-red-300 text-red-900 hover:bg-red-100 hover:border-red-400 dark:text-red-100 dark:border-red-800"
                onClick={() => setChoosing(true)}>
          Choose issue types
        </button>
      )}
      <label className="flex items-center gap-2 text-sm cursor-pointer">
        <input type="checkbox" className="toggle toggle-sm toggle-error" checked={sharing.enabled} disabled={saving}
               onChange={e => save({enabled: e.target.checked})} aria-describedby="explore-tab-heading" />
        <span className="w-12">{sharing.enabled ? 'Shown' : 'Hidden'}</span>
        {saving && <span className="loading loading-spinner loading-xs" />}
      </label>

      {choosing && (
        <div className="modal modal-open" role="dialog" aria-modal="true" aria-labelledby="explore-types-heading"
             onKeyDown={e => { if (e.key === 'Escape') setChoosing(false); }}>
          <div className="modal-box max-w-5xl text-base-content">
            <div className="flex flex-wrap items-baseline justify-between gap-2 mb-1">
              <h3 id="explore-types-heading" className="font-bold text-lg">Issue types on {cohort}&apos;s explore page tab</h3>
              <div className="flex gap-3 text-sm">
                <button className="link link-hover" onClick={() => setGroup(null, true)}>Select all</button>
                <button className="link link-hover" onClick={() => setGroup(null, false)}>Select none</button>
              </div>
            </div>
            <p className="text-sm text-base-content/70 mb-4">
              {shownTo[0].toUpperCase() + shownTo.slice(1)} see these {selected.size} of {data.types.length} types.
              Saved as you change them. This does not filter the list on this page.
              {error && <span className="text-error ml-2">{error}</span>}
            </p>
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-5">
              {data.categories.map(cat => {
                const types = data.types.filter(t => t.category === cat.key);
                if (!types.length) return null;
                return (
                  <fieldset key={cat.key}>
                    <legend className="flex items-baseline gap-2 mb-1">
                      <span className="text-sm font-semibold">{cat.label}</span>
                      <button className="link link-hover text-xs" onClick={() => setGroup(cat.key, true)}>all</button>
                      <button className="link link-hover text-xs" onClick={() => setGroup(cat.key, false)}>none</button>
                    </legend>
                    <div className="flex flex-col gap-1">
                      {types.map(t => (
                        <label key={t.key} className="flex items-start gap-2 text-xs cursor-pointer" title={t.description}>
                          <input type="checkbox" className="checkbox checkbox-xs mt-0.5" checked={selected.has(t.key)}
                                 onChange={() => toggle(t.key)} />
                          <span>
                            {typeLabel(t)}
                            {t.not_for_owners && <span className="text-base-content/50"> (not for data owners)</span>}
                          </span>
                        </label>
                      ))}
                    </div>
                  </fieldset>
                );
              })}
            </div>
            <div className="modal-action">
              <button className="btn" onClick={() => setChoosing(false)} autoFocus>Done</button>
            </div>
          </div>
          <div className="modal-backdrop" onClick={() => setChoosing(false)} />
        </div>
      )}

      {pending && (
        <div className="modal modal-open z-[1000]" role="dialog" aria-modal="true">
          <div className="modal-box text-base-content">
            <h3 className="font-bold text-lg">Show these issues to the data owners?</h3>
            <p className="py-3 text-sm">
              These issues are not likely to be relevant to the data owners of {cohort}: they concern the
              platform&apos;s own work (the cross-study mappings, or a check that did not finish), not the
              dictionary or the data.
            </p>
            <ul className="list-disc ml-5 text-sm">
              {data.types.filter(t => notForOwners.has(t.key) && pending.includes(t.key) && !selected.has(t.key))
                .map(t => <li key={t.key}>{typeLabel(t)}</li>)}
            </ul>
            <p className="pt-3 text-sm">Do you really want to display them on the explore page?</p>
            <div className="modal-action">
              <button className="btn" onClick={() => setPending(null)}>No, keep them hidden</button>
              <button className="btn btn-primary" onClick={() => {
                const types = pending; setPending(null); save({types, confirm_not_for_owners: true}, {types});
              }}>
                Yes, show them
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};

function DataQualityPage() {
  const router = useRouter();
  const [data, setData] = useState<Payload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<ConceptJob | null>(null);
  const [jobError, setJobError] = useState<string | null>(null);
  const [sharing, setSharing] = useState<Record<string, Sharing>>({});
  // A newer set of issues is being gathered in the background: re-ask now and then.
  const updating = !!data?.updating;

  // The cohort lives in the URL, so a card opens it, the back button returns to
  // the cards, and a cohort's view can be linked to.
  const cohort = typeof router.query.cohort === 'string' ? router.query.cohort : '';
  const setCohort = (next: string) =>
    router.push({pathname: router.pathname, query: next ? {cohort: next} : {}}, undefined, {shallow: true});

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    let retrying = false;
    try {
      const r = await fetch(`${apiUrl}/api/data-quality/issues`, {credentials: 'include'});
      // 202: the issues are being gathered for the first time; ask again shortly.
      if (r.status === 202) {
        retrying = true;
        setTimeout(() => load(), 5000);
        return;
      }
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
      const payload: Payload = await r.json();
      setData(payload);
      setJob(payload.sources.concepts.job);
      const s: Record<string, Sharing> = {};
      for (const [c, v] of Object.entries(payload.sharing || {})) {
        s[c] = {enabled: !!v.enabled, types: v.types || defaultSharedTypes(payload),
                updated_at: v.updated_at, updated_by: v.updated_by,
                not_for_owners_confirmed: !!v.not_for_owners_confirmed};
      }
      setSharing(s);
    } catch (e: any) {
      setError(e?.message || 'Could not load the data issues');
    } finally {
      if (!retrying) setLoading(false);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  useEffect(() => {
    if (!updating) return;
    const timer = setTimeout(() => load(), 15000);
    return () => clearTimeout(timer);
  }, [updating, load]);

  // While a concept check runs, follow it, and reload the issues when it ends.
  useEffect(() => {
    if (!job?.running) return;
    const timer = setInterval(async () => {
      try {
        const r = await fetch(`${apiUrl}/api/data-quality/concept-check/status`, {credentials: 'include'});
        if (!r.ok) return;
        const next: ConceptJob = await r.json();
        setJob(next);
        if (!next.running) load();
      } catch {
        // a missed poll is retried on the next tick
      }
    }, 4000);
    return () => clearInterval(timer);
  }, [job?.running, load]);

  // Check every cohort: the concept check of each in the background, and every
  // other check recomputed at the next load. Its end is recorded on the server.
  const runFullCheck = async () => {
    if (!window.confirm('Check all cohorts? Every check is recomputed, and the concept-code check runs for every cohort in the background, which takes a while.')) return;
    setJobError(null);
    try {
      const r = await fetch(`${apiUrl}/api/data-quality/full-check`, {method: 'POST', credentials: 'include'});
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
      setJob(await r.json());
      load();
    } catch (e: any) {
      setJobError(e?.message || 'Could not start the check of all cohorts');
    }
  };

  const runConceptCheck = async (forCohort: string) => {
    setJobError(null);
    try {
      const r = await fetch(`${apiUrl}/api/data-quality/concept-check?cohort=${encodeURIComponent(forCohort)}`,
                            {method: 'POST', credentials: 'include'});
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
      setJob(await r.json());
    } catch (e: any) {
      setJobError(e?.message || 'Could not start the concept check');
    }
  };

  const summaries = useMemo(() => data?.cohort_summary || {}, [data]);

  // The cards: every cohort with a dictionary or with issues.
  const cardCohorts = useMemo(
    () => (data?.cohorts || []).filter(c => summaries[c]?.dictionary_file || summaries[c]?.issues),
    [data, summaries]);

  // The cohorts a data quality tab can be shown for (those with a dictionary),
  // and those it is shown for now.
  const tabCohorts = useMemo(
    () => (data?.cohorts || []).filter(c => summaries[c]?.dictionary_file),
    [data, summaries]);
  const shownCohorts = useMemo(
    () => (data?.cohorts || []).filter(c => sharing[c]?.enabled),
    [data, sharing]);
  const [bulkSaving, setBulkSaving] = useState(false);
  const [bulkError, setBulkError] = useState<string | null>(null);

  const setTabForAll = async (enabled: boolean) => {
    const question = enabled
      ? `Show the data quality tab on the explore page for all ${tabCohorts.length} cohorts with a dictionary? Each cohort keeps its selection of issue types.`
      : `Hide the data quality tab on the explore page for all cohorts?`;
    if (!window.confirm(question)) return;
    setBulkSaving(true);
    setBulkError(null);
    try {
      const r = await fetch(`${apiUrl}/api/data-quality/sharing`, {
        method: 'PUT', credentials: 'include',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({enabled, cohorts: enabled ? tabCohorts : shownCohorts}),
      });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
      const d = await r.json();
      const next: Record<string, Sharing> = {};
      for (const [c, v] of Object.entries<any>(d.sharing || {})) {
        next[c] = {enabled: !!v.enabled, types: v.types || (data ? defaultSharedTypes(data) : []),
                   updated_at: v.updated_at, updated_by: v.updated_by,
                   not_for_owners_confirmed: !!v.not_for_owners_confirmed};
      }
      setSharing(next);
    } catch (e: any) {
      setBulkError(e?.message || 'Could not save');
    } finally {
      setBulkSaving(false);
    }
  };

  const cohortSharing: Sharing = sharing[cohort] || {enabled: false, types: data ? defaultSharedTypes(data) : []};
  const conceptStatus = cohort ? data?.sources.concepts.cohorts[cohort] : undefined;

  const picker = (
    <label className="form-control w-full max-w-xl mx-auto">
      <span className="label-text font-semibold mb-1">Cohort</span>
      <select className="select select-bordered select-lg w-full" value={cohort}
              onChange={e => setCohort(e.target.value)}>
        {!cohort && <option value="" disabled>Choose a cohort…</option>}
        {(data?.cohorts || []).filter(c => summaries[c]?.dictionary_file).map(c => {
          const n = summaries[c]?.variables_with_issues || 0;
          return <option key={c} value={c}>{c} ({n} {n === 1 ? 'variable' : 'variables'} with issues)</option>;
        })}
      </select>
    </label>
  );

  // Landing: find and sort the cards.
  const [query, setQuery] = useState('');
  const [sortBy, setSortBy] = useState<'name' | 'issues' | 'updated'>('name');
  const visibleCards = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = cardCohorts.filter(c => !q || c.toLowerCase().includes(q));
    if (sortBy === 'issues') list.sort((a, b) => (summaries[b]?.variables_with_issues || 0) - (summaries[a]?.variables_with_issues || 0));
    else if (sortBy === 'updated') list.sort((a, b) => String(summaries[b]?.dictionary_uploaded_at || '').localeCompare(String(summaries[a]?.dictionary_uploaded_at || '')));
    else list.sort((a, b) => a.toLowerCase().localeCompare(b.toLowerCase()));
    return list;
  }, [cardCohorts, summaries, query, sortBy]);

  const last = data?.sources.last_full_check;
  const lastCheckLine = last?.finished_at ? (
    <>
      Last full check {fmtDayFirst(last.finished_at)}
      {last.by && ` by ${last.by}`}
      {/* A run from before the check was limited to cohorts with a dictionary
          counted every cohort; only those with a dictionary had anything to check. */}
      {` · ${Math.min(last.completed ?? 0, tabCohorts.length)} of ${Math.min(last.cohorts ?? 0, tabCohorts.length)} cohorts with a dictionary checked`}
      {last.started_at && (() => {
        const minutes = Math.round((new Date(last.finished_at!).getTime() - new Date(last.started_at!).getTime()) / 60000);
        return ` · took ${minutes < 1 ? 'under a minute' : `${minutes} min`}`;
      })()}
      {last.error && <span className="text-error"> · stopped: {last.error}</span>}
    </>
  ) : 'No full check of all cohorts has been run yet.';

  return (
    <div className="container mx-auto p-6 max-w-[90rem]">
      {!cohort ? (
        // Landing header: title and the check's status on the left, the page's actions on the right.
        <header className="flex flex-wrap items-end justify-between gap-4 mb-5 max-w-[78rem] mx-auto">
          <div className="flex flex-col gap-1">
            <h1 className="text-3xl font-bold">Data Quality Dashboard</h1>
            {data && (
              <p className="text-sm text-base-content/70">
                {tabCohorts.length} cohorts with a dictionary · {lastCheckLine}
              </p>
            )}
            {jobError && <p className="text-error text-xs">{jobError}</p>}
          </div>
          <div className="flex items-center gap-2">
            {job?.running ? (
              <span className="flex items-center gap-2 text-sm text-base-content/80 px-2">
                <span className="loading loading-spinner loading-sm" />
                {job.full
                  ? <>Checking: {job.current || '…'} ({job.done} of {job.total})</>
                  : <>Concept check of {job.current || '…'} running</>}
              </span>
            ) : (
              <button className="btn btn-primary gap-2" onClick={runFullCheck} disabled={!data}>
                <CheckCircle size={16} /> Check all cohorts
              </button>
            )}
          </div>
        </header>
      ) : (
        <div className="relative mb-4">
          <h1 className="text-3xl font-bold text-center">
            {/* Back to the dashboard's home, the cohort cards. */}
            <button className="hover:underline underline-offset-4" onClick={() => setCohort('')} title="Back to all cohorts">
              Data Quality Dashboard
            </button>
          </h1>
          <div className="absolute right-0 top-1/2 -translate-y-1/2">
            <button className="btn btn-ghost btn-sm" onClick={load} title="Refresh">
              <RefreshCw size={16} />
            </button>
          </div>
        </div>
      )}

      {error && <div className="alert alert-error mb-4 text-sm">{error}</div>}
      {updating && data && (
        <div className="text-xs text-base-content/70 text-center mb-3 flex items-center justify-center gap-2">
          <span className="loading loading-spinner loading-xs" />
          Showing the issues gathered {fmtDayFirst(data.generated_at)}; newer ones are being gathered and will appear by themselves.
        </div>
      )}

      {loading && !data ? (
        <div className="flex items-center justify-center gap-3 text-base-content/70 py-8">
          <span className="loading loading-spinner loading-md" /> <span>Gathering the issues…</span>
        </div>
      ) : !data ? null : !cohort ? (
        // --- landing: one toolbar, then one card per cohort ---
        <div className="max-w-[78rem] mx-auto flex flex-col gap-5">
          <section className="flex flex-wrap items-center gap-3 rounded-xl border border-base-300 bg-base-100 p-3">
            <label className="input input-bordered flex items-center gap-2 flex-1 min-w-[16rem]">
              <Search size={16} className="opacity-60" aria-hidden="true" />
              <span className="sr-only">Find a cohort</span>
              <input type="search" className="grow" placeholder="Find a cohort…" value={query}
                     onChange={e => setQuery(e.target.value)}
                     onKeyDown={e => { if (e.key === 'Enter' && visibleCards.length === 1) setCohort(visibleCards[0]); }} />
            </label>
            <label className="flex items-center gap-2 text-sm text-base-content/70">
              Sort
              <select className="select select-bordered" value={sortBy}
                      onChange={e => setSortBy(e.target.value as 'name' | 'issues' | 'updated')}>
                <option value="name">Name</option>
                <option value="issues">Most variables with issues</option>
                <option value="updated">Dictionary updated</option>
              </select>
            </label>
            <div className="flex flex-wrap items-center gap-3 ml-auto lg:pl-3 lg:border-l border-base-300">
              <div className="flex flex-col">
                <span className="text-xs font-semibold">Issues tab on the Explore page</span>
                <span className="text-xs text-base-content/70">Shown for {shownCohorts.length} of {tabCohorts.length} cohorts</span>
              </div>
              <div className="join" role="group" aria-label="Issues tab for all cohorts">
                <button className="btn join-item gap-2" disabled={bulkSaving || tabCohorts.every(c => sharing[c]?.enabled)}
                        onClick={() => setTabForAll(true)}>
                  <Eye size={15} /> Show for all
                </button>
                <button className="btn join-item gap-2" disabled={bulkSaving || shownCohorts.length === 0}
                        onClick={() => setTabForAll(false)}>
                  <EyeOff size={15} /> Hide for all
                </button>
              </div>
              {bulkSaving && <span className="loading loading-spinner loading-sm" />}
            </div>
            {bulkError && <div className="text-error text-xs w-full">{bulkError}</div>}
          </section>

          {visibleCards.length === 0 && (
            <p className="text-sm text-base-content/60 text-center">No cohort matches &quot;{query}&quot;.</p>
          )}
          <div className="grid gap-3.5" style={{gridTemplateColumns: 'repeat(auto-fill, minmax(17.5rem, 1fr))'}}>
            {visibleCards.map(c => {
              const s = summaries[c];
              const hasDictionary = !!s.dictionary_file;
              return (
                <button key={c} onClick={() => setCohort(c)} title={`Open ${c}`}
                        className={`rounded-xl border p-4 text-left flex flex-col gap-2 shadow-sm hover:shadow-md hover:brightness-[0.97] transition ${hasDictionary ? '' : 'opacity-70'}`}
                        style={{...BLUE, ...(hasDictionary ? {} : {background: '#f1f5f9'})}}>
                  <span className="text-base font-bold leading-tight break-words">{c}</span>
                  <span className="flex items-baseline gap-1.5">
                    <span className="text-2xl font-bold">{s.variables_with_issues}</span>
                    <span className="text-sm opacity-80">of {s.variables_total ?? '—'} variables with issues</span>
                  </span>
                  <span className="text-xs opacity-75">
                    {s.dictionary_uploaded_at ? `Dictionary updated ${fmtDay(s.dictionary_uploaded_at)}` : 'No dictionary on file'}
                  </span>
                  {sharing[c]?.enabled && (
                    <span className="text-xs font-semibold text-red-700">Issues tab shown on the Explore page</span>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      ) : (
        // --- one cohort: the shared view, with the dashboard's own controls in its slots ---
        <CohortIssuesView
          key={cohort}
          data={data}
          cohort={cohort}
          defaultHiddenTypes={data.types.filter(t => t.not_for_owners).map(t => t.key)}
          picker={picker}
          canJudge
          belowTop={
            <ExplorePageSetting cohort={cohort} data={data} sharing={cohortSharing}
                                onChange={next => setSharing(prev => ({...prev, [cohort]: next}))} />
          }
          afterCard={
            <div className="flex flex-wrap items-center gap-3 mb-4 text-sm">
              <span className="text-base-content/70">
                Concept codes:{' '}
                {job?.running
                  ? `checking ${job.current || '…'} (${job.done} of ${job.total} cohorts)`
                  : conceptStatus?.checked_at
                    ? <>checked {fmtDayFirst(conceptStatus.checked_at)}{conceptStatus.stale && <span className="badge badge-warning badge-sm ml-2">dictionary changed since</span>}</>
                    : 'not checked yet for this cohort'}
              </span>
              {job?.running ? <span className="loading loading-spinner loading-sm" /> : (
                <>
                  <button className="btn btn-outline btn-xs gap-1" onClick={() => runConceptCheck(cohort)} title="A minute or two for one cohort">
                    <Play size={12} /> Check {cohort} now
                  </button>
                  <span className="text-xs text-base-content/50">Runs in the background.</span>
                </>
              )}
              {jobError && <span className="text-error text-xs">{jobError}</span>}
              {job?.error && !job.running && <span className="text-error text-xs">Last run stopped: {job.error}</span>}
            </div>
          }
        />
      )}
    </div>
  );
}

export default function DataQualityPageAdminOnly() {
  return <AdminOnly><DataQualityPage /></AdminOnly>;
}
