'use client';

import React, {useEffect, useState} from 'react';
import Link from 'next/link';
import {Settings, Shield, AlertTriangle, ArrowRight, Database, Search, Upload, RefreshCw} from 'react-feather';
import {SparklesIcon} from '@/components/Icons';
import {useCohorts} from '@/components/CohortsContext';
import {apiUrl} from '@/utils';
import LoginPrompt from '@/components/LoginPrompt';

export default function AdminSettingsPage() {
  const {userEmail} = useCohorts();
  const [isAdmin, setIsAdmin] = useState<boolean | null>(null);
  const [loading, setLoading] = useState(true);
  const [timechfTesting, setTimechfTesting] = useState(false);
  const [aiNavEnabled, setAiNavEnabled] = useState(false);
  const [togglingAiNav, setTogglingAiNav] = useState(false);
  const [codeExplain, setCodeExplain] = useState(true);
  const [codeExplainStopped, setCodeExplainStopped] = useState(true);
  const [togglingCodeExplain, setTogglingCodeExplain] = useState(false);
  const [toggling, setToggling] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Read-only SPARQL console (POST /admin/sparql)
  const DEFAULT_SPARQL = `SELECT ?g (COUNT(*) AS ?triples)
WHERE { GRAPH ?g { ?s ?p ?o } }
GROUP BY ?g
ORDER BY DESC(?triples)`;
  const [sparqlQuery, setSparqlQuery] = useState(DEFAULT_SPARQL);
  const [sparqlRunning, setSparqlRunning] = useState(false);
  const [sparqlError, setSparqlError] = useState<string | null>(null);
  const [sparqlResult, setSparqlResult] = useState<any>(null);
  // OMOP concept lookup: what the upload validator's local graph and Athena say about a code / id
  const [conceptCode, setConceptCode] = useState('');
  const [conceptId, setConceptId] = useState('');
  const [conceptRunning, setConceptRunning] = useState(false);
  const [conceptError, setConceptError] = useState<string | null>(null);
  const [conceptResult, setConceptResult] = useState<any>(null);

  const lookupConcept = async () => {
    if (!conceptCode.trim() && !conceptId.trim()) return;
    setConceptRunning(true);
    setConceptError(null);
    setConceptResult(null);
    try {
      const params = new URLSearchParams();
      if (conceptCode.trim()) params.set('code', conceptCode.trim());
      if (conceptId.trim()) params.set('omop_id', conceptId.trim());
      const res = await fetch(`${apiUrl}/admin/omop-concept?${params.toString()}`, {credentials: 'include'});
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      setConceptResult(data);
    } catch (e: any) {
      setConceptError(e.message || 'Lookup failed');
    } finally {
      setConceptRunning(false);
    }
  };

  const runSparql = async () => {
    if (!sparqlQuery.trim()) return;
    setSparqlRunning(true);
    setSparqlError(null);
    setSparqlResult(null);
    try {
      const res = await fetch(`${apiUrl}/admin/sparql`, {
        method: 'POST',
        credentials: 'include',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({query: sparqlQuery}),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `Query failed (HTTP ${res.status})`);
      setSparqlResult(data);
    } catch (err: any) {
      setSparqlError(err.message);
    } finally {
      setSparqlRunning(false);
    }
  };

  const downloadSparqlCsv = () => {
    if (!sparqlResult || sparqlResult.kind !== 'bindings') return;
    const esc = (v: any) => `"${String(v ?? '').replace(/"/g, '""')}"`;
    const lines = [sparqlResult.vars.map(esc).join(',')].concat(
      sparqlResult.rows.map((r: any[]) => r.map(esc).join(','))
    );
    const blob = new Blob([lines.join('\n')], {type: 'text/csv;charset=utf-8'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'sparql_results.csv';
    a.click();
    URL.revokeObjectURL(a.href);
  };

  // Check if the user is an admin
  useEffect(() => {
    if (!userEmail) return;

    fetch(`${apiUrl}/admin/check`, {credentials: 'include'})
      .then(res => {
        if (!res.ok) throw new Error('Not authenticated');
        return res.json();
      })
      .then(data => {
        setIsAdmin(data.is_admin);
        if (data.is_admin) {
          // Fetch current settings
          return fetch(`${apiUrl}/admin/settings`, {credentials: 'include'});
        }
      })
      .then(res => {
        if (!res) return;
        if (!res.ok) throw new Error('Failed to load admin settings');
        return res.json();
      })
      .then(data => {
        if (data) {
          setTimechfTesting(data.timechf_testing_enabled);
          setAiNavEnabled(!!data.ai_nav_enabled);
          setCodeExplain(!!data.code_explain_enabled);
          setCodeExplainStopped(!!data.code_explain_stopped_enabled);
        }
      })
      .catch(err => {
        console.error('Admin check failed:', err);
        setError(err.message);
      })
      .finally(() => setLoading(false));
  }, [userEmail]);

  const handleToggle = async () => {
    setToggling(true);
    setError(null);
    try {
      const res = await fetch(`${apiUrl}/admin/toggle-timechf-testing`, {
        method: 'POST',
        credentials: 'include',
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || 'Toggle failed');
      }
      const data = await res.json();
      setTimechfTesting(data.timechf_testing_enabled);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setToggling(false);
    }
  };

  const handleToggleAiNav = async () => {
    setTogglingAiNav(true);
    setError(null);
    try {
      const res = await fetch(`${apiUrl}/admin/toggle-ai-nav`, {
        method: 'POST',
        credentials: 'include',
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || 'Toggle failed');
      }
      const data = await res.json();
      setAiNavEnabled(!!data.ai_nav_enabled);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setTogglingAiNav(false);
    }
  };

  const handleToggleCodeExplain = async (which: 'code-explain' | 'code-explain-stopped') => {
    setTogglingCodeExplain(true);
    setError(null);
    try {
      const res = await fetch(`${apiUrl}/admin/toggle-${which}`, {method: 'POST', credentials: 'include'});
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || 'Toggle failed');
      }
      const data = await res.json();
      setCodeExplain(!!data.code_explain_enabled);
      setCodeExplainStopped(!!data.code_explain_stopped_enabled);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setTogglingCodeExplain(false);
    }
  };

  // Loading state
  if (loading) {
    return (
      <div className="flex justify-center items-center min-h-[60vh]">
        <span className="loading loading-spinner loading-lg"></span>
      </div>
    );
  }

  // Not authenticated
  // userEmail is '' while the session is still being verified (see
  // CohortsContext): show a spinner rather than flashing the login notice.
  if (userEmail === '') {
    return (
      <div className="flex justify-center items-center min-h-[60vh]">
        <span className="loading loading-spinner loading-lg"></span>
      </div>
    );
  }
  if (!userEmail) {
    return <LoginPrompt message="Authenticate to access this page (administrators only)" />;
  }

  // Not an admin
  if (isAdmin === false) {
    return (
      <div className="flex justify-center items-center min-h-[60vh]">
        <div className="alert alert-error max-w-md">
          <Shield size={20} />
          <span>Access denied. This page is restricted to administrators.</span>
        </div>
      </div>
    );
  }

  return (
    <div className="container mx-auto px-4 py-8 max-w-2xl">
      <div className="flex items-center gap-3 mb-8">
        <Settings size={28} />
        <h1 className="text-2xl font-bold">Admin Settings</h1>
      </div>

      {error && (
        <div className="alert alert-error mb-6">
          <AlertTriangle size={16} />
          <span>{error}</span>
          <button className="btn btn-sm btn-ghost" onClick={() => setError(null)}>✕</button>
        </div>
      )}

      <CohortsSheetCard />

      <RebuildEverythingCard />

      <div className="card bg-base-200 shadow-md mt-6">
        <div className="card-body">
          <h2 className="card-title text-lg">TIME-CHF Testing</h2>
          <p className="text-sm text-base-content/70 mb-4">
            Allow using the TIME-CHF cohort for testing purposes.
          </p>

          <div className="form-control">
            <label className="label cursor-pointer justify-start gap-4">
              <input
                type="checkbox"
                className={`toggle toggle-primary toggle-lg ${toggling ? 'opacity-50' : ''}`}
                checked={timechfTesting}
                onChange={handleToggle}
                disabled={toggling}
              />
              <div>
                <span className="label-text text-base font-medium">
                  Use TIME-CHF in testing capacity
                </span>
                <p className="text-xs text-base-content/50 mt-1">
                  {timechfTesting
                    ? 'Enabled — TIME-CHF is available for testing'
                    : 'Disabled — TIME-CHF testing is off'}
                </p>
              </div>
              {toggling && <span className="loading loading-spinner loading-sm ml-2"></span>}
            </label>
          </div>
        </div>
      </div>

      {/* AI code explanation (My DCRs) */}
      <div className="card bg-base-200 shadow-md mt-6">
        <div className="card-body">
          <h2 className="card-title text-lg flex items-center gap-2">
            <SparklesIcon size={18} /> AI - Explain the Code
          </h2>
          <p className="text-sm text-base-content/70 mb-4">
            The button on the My DCRs page that has the local model explain a DCR&apos;s compute nodes. Turning it off also
            blocks the underlying requests.
          </p>

          <div className="form-control">
            <label className="label cursor-pointer justify-start gap-4">
              <input
                type="checkbox"
                className={`toggle toggle-primary toggle-lg ${togglingCodeExplain ? 'opacity-50' : ''}`}
                checked={codeExplain}
                onChange={() => handleToggleCodeExplain('code-explain')}
                disabled={togglingCodeExplain}
              />
              <div>
                <span className="label-text text-base font-medium">Offer the AI code explanation on My DCRs</span>
                <p className="text-xs text-base-content/50 mt-1">
                  {codeExplain ? 'Enabled.' : 'Disabled. The button is hidden for everyone.'}
                </p>
              </div>
            </label>
          </div>

          <div className={`form-control ml-10 ${codeExplain ? '' : 'opacity-50'}`}>
            <label className="label cursor-pointer justify-start gap-4">
              <input
                type="checkbox"
                className="toggle toggle-primary"
                checked={codeExplainStopped}
                onChange={() => handleToggleCodeExplain('code-explain-stopped')}
                disabled={togglingCodeExplain || !codeExplain}
              />
              <div>
                <span className="label-text font-medium">Also offer it for stopped DCRs</span>
                <p className="text-xs text-base-content/50 mt-1">
                  {codeExplainStopped
                    ? 'Enabled. The button shows on stopped (deactivated) DCRs too.'
                    : 'Disabled. The button is hidden on stopped DCRs.'}
                  {!codeExplain && ' Has no effect while the feature above is off.'}
                </p>
              </div>
              {togglingCodeExplain && <span className="loading loading-spinner loading-sm ml-2"></span>}
            </label>
          </div>
        </div>
      </div>

      <ConstellationModeCard />

      {/* iCARE-AI nav toggle */}
      <div className="card bg-base-200 shadow-md mt-6">
        <div className="card-body">
          <h2 className="card-title text-lg flex items-center gap-2">
            <SparklesIcon size={18} /> iCARE-AI
          </h2>
          <p className="text-sm text-base-content/70 mb-4">
            Show or hide the iCARE-AI button in the navigation bar for all users.
          </p>

          <div className="form-control">
            <label className="label cursor-pointer justify-start gap-4">
              <input
                type="checkbox"
                className={`toggle toggle-primary toggle-lg ${togglingAiNav ? 'opacity-50' : ''}`}
                checked={aiNavEnabled}
                onChange={handleToggleAiNav}
                disabled={togglingAiNav}
              />
              <div>
                <span className="label-text text-base font-medium">Show iCARE-AI in the navigation bar</span>
                <p className="text-xs text-base-content/50 mt-1">
                  {aiNavEnabled
                    ? 'Enabled. The iCARE-AI button is visible to users.'
                    : 'Disabled. The iCARE-AI button is hidden.'}
                </p>
              </div>
              {togglingAiNav && <span className="loading loading-spinner loading-sm ml-2"></span>}
            </label>
          </div>

          <div className="divider my-2"></div>

          <Link
            href="/ai/starters"
            className="flex items-center justify-between gap-3 rounded-lg border border-base-300 bg-base-100 px-4 py-3 hover:border-primary transition-colors"
          >
            <div>
              <div className="font-medium">Manage conversation starters</div>
              <p className="text-xs text-base-content/60 mt-0.5">
                Add, delete, and generate the example questions shown on the iCARE-AI chat page, and
                regroup them into keyword themes.
              </p>
            </div>
            <ArrowRight size={18} className="shrink-0 text-primary" />
          </Link>

          <Link
            href="/data-quality-hub"
            className="mt-3 flex items-center justify-between gap-3 rounded-lg border border-base-300 bg-base-100 px-4 py-3 hover:border-primary transition-colors"
          >
            <div>
              <div className="font-medium">Data quality hub</div>
              <p className="text-xs text-base-content/60 mt-0.5">
                One entry point for the checks on values, visits, concept mappings and metadata,
                including suspect values and the dictionary reports.
              </p>
            </div>
            <ArrowRight size={18} className="shrink-0 text-primary" />
          </Link>
        </div>
      </div>

      {/* SPARQL console */}
      <div className="card bg-base-200 shadow-md mt-6">
        <div className="card-body">
          <h2 className="card-title text-lg flex items-center gap-2">
            <Database size={18} /> SPARQL query
          </h2>
          <p className="text-sm text-base-content/70 mb-2">
            Runs against the Oxigraph triplestore through the backend. Read-only: SELECT, ASK, CONSTRUCT and
            DESCRIBE are accepted; updates are refused by the store. Results are capped at 5000 rows and 120 s.
          </p>
          <textarea
            className="textarea textarea-bordered font-mono text-xs w-full h-40"
            value={sparqlQuery}
            onChange={e => setSparqlQuery(e.target.value)}
            onKeyDown={e => {
              if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') runSparql();
            }}
            spellCheck={false}
          />
          <div className="flex items-center gap-3 mt-2 flex-wrap">
            <button className="btn btn-primary btn-sm" onClick={runSparql} disabled={sparqlRunning || !sparqlQuery.trim()}>
              {sparqlRunning ? <span className="loading loading-spinner loading-xs"></span> : 'Run query'}
            </button>
            <span className="text-xs text-base-content/50">Ctrl/Cmd + Enter also runs it</span>
            {sparqlResult && (
              <span className="text-xs text-base-content/70 ml-auto">
                {sparqlResult.kind === 'bindings' &&
                  `${sparqlResult.total} row${sparqlResult.total === 1 ? '' : 's'}${sparqlResult.truncated ? ` (showing ${sparqlResult.rows.length})` : ''}`}
                {sparqlResult.kind === 'boolean' && `ASK → ${sparqlResult.value ? 'true' : 'false'}`}
                {sparqlResult.kind === 'graph' && 'Graph result (Turtle)'}
                {` · ${sparqlResult.duration_s} s`}
              </span>
            )}
            {sparqlResult?.kind === 'bindings' && sparqlResult.rows.length > 0 && (
              <button className="btn btn-ghost btn-xs" onClick={downloadSparqlCsv}>
                Download CSV
              </button>
            )}
          </div>
          {sparqlError && (
            <pre className="alert alert-error text-xs whitespace-pre-wrap mt-3 font-mono">{sparqlError}</pre>
          )}
          {sparqlResult?.kind === 'bindings' && (
            <div className="overflow-auto max-h-[32rem] mt-3 rounded border border-base-300 bg-base-100">
              <table className="table table-xs table-zebra table-pin-rows">
                <thead>
                  <tr>
                    <th className="w-10">#</th>
                    {sparqlResult.vars.map((v: string) => (
                      <th key={v}>?{v}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {sparqlResult.rows.map((row: any[], i: number) => (
                    <tr key={i}>
                      <td className="text-base-content/50">{i + 1}</td>
                      {row.map((cell, j) => (
                        <td key={j} className="font-mono text-xs whitespace-nowrap max-w-md truncate" title={cell ?? ''}>
                          {cell === null ? <span className="text-base-content/30">—</span> : cell}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
              {sparqlResult.rows.length === 0 && (
                <p className="text-sm text-base-content/60 p-4">No results.</p>
              )}
            </div>
          )}
          {sparqlResult?.kind === 'graph' && (
            <pre className="mt-3 p-3 rounded border border-base-300 bg-base-100 text-xs font-mono overflow-auto max-h-[32rem]">
              {sparqlResult.text}
              {sparqlResult.truncated && '\n… (output truncated)'}
            </pre>
          )}
        </div>
      </div>

      {/* OMOP concept lookup */}
      <div className="card bg-base-200 shadow-md mt-6">
        <div className="card-body">
          <h2 className="card-title text-lg flex items-center gap-2">
            <Search size={18} /> OMOP concept lookup
          </h2>
          <p className="text-sm text-base-content/70 mb-2">
            What the upload validator knows about a concept. The Athena check of an uploaded dictionary asks the
            local OMOP graph first and only falls back to Athena when the id is unknown there, so a
            &quot;concept_id and concept_code do not match&quot; error is the graph&apos;s verdict. Enter the row&apos;s
            prefixed code and OMOP id to see the graph&apos;s record of the id, the id the graph has for the code,
            the verdict for the pair, and what Athena returns. The first lookup loads the graph pickle and can take a
            minute.
          </p>
          <div className="flex items-end gap-3 flex-wrap">
            <label className="form-control">
              <span className="label-text text-xs mb-1">Concept code (prefixed)</span>
              <input
                className="input input-bordered input-sm font-mono w-64"
                placeholder="UCUM:ng/mL"
                value={conceptCode}
                onChange={e => setConceptCode(e.target.value)}
                onKeyDown={e => { if (e.key === 'Enter') lookupConcept(); }}
                spellCheck={false}
              />
            </label>
            <label className="form-control">
              <span className="label-text text-xs mb-1">OMOP id</span>
              <input
                className="input input-bordered input-sm font-mono w-40"
                placeholder="8842"
                value={conceptId}
                onChange={e => setConceptId(e.target.value)}
                onKeyDown={e => { if (e.key === 'Enter') lookupConcept(); }}
                spellCheck={false}
              />
            </label>
            <button
              className="btn btn-primary btn-sm"
              onClick={lookupConcept}
              disabled={conceptRunning || (!conceptCode.trim() && !conceptId.trim())}
            >
              {conceptRunning ? <span className="loading loading-spinner loading-xs"></span> : 'Look up'}
            </button>
          </div>
          {conceptError && (
            <div className="alert alert-error text-sm mt-3 whitespace-pre-wrap">{conceptError}</div>
          )}
          {conceptResult && (
            <div className="mt-3 space-y-3 text-sm">
              {conceptResult.verdict && (
                <div className={`alert ${conceptResult.verdict.pass ? 'alert-success' : conceptResult.verdict.status === 'not found' ? 'alert-info' : 'alert-warning'} text-sm`}>
                  <span>
                    <strong>Validator verdict: {conceptResult.verdict.status}.</strong> {conceptResult.verdict.meaning}
                  </span>
                </div>
              )}
              <div className="grid md:grid-cols-2 gap-3">
                {[
                  ['Local OMOP graph', conceptResult.graph.by_id, conceptResult.graph.by_code],
                  ['Athena', conceptResult.athena.by_id, conceptResult.athena.by_code],
                ].map(([title, byId, byCode]: any) => (
                  <div key={title} className="rounded border border-base-300 bg-base-100 p-3">
                    <h3 className="font-semibold mb-2">{title}</h3>
                    <p className="text-xs text-base-content/60 mb-1">By id{conceptResult.input.omop_id != null ? ` ${conceptResult.input.omop_id}` : ''}</p>
                    {byId ? (
                      <ConceptLine c={byId} />
                    ) : (
                      <p className="text-xs text-base-content/40 mb-2">{conceptResult.input.omop_id == null ? 'no id given' : 'not found'}</p>
                    )}
                    <p className="text-xs text-base-content/60 mb-1 mt-2">By code{conceptResult.input.bare_code ? ` ${conceptResult.input.bare_code}` : ''}</p>
                    {byCode && byCode.length > 0 ? (
                      byCode.map((c: any, i: number) => <ConceptLine key={i} c={c} />)
                    ) : (
                      <p className="text-xs text-base-content/40">{conceptResult.input.bare_code ? 'not found' : 'no code given'}</p>
                    )}
                  </div>
                ))}
              </div>
              {conceptResult.athena.error && (
                <p className="text-xs text-warning">{conceptResult.athena.error}</p>
              )}
              <p className="text-xs text-base-content/50">
                Graph: {conceptResult.graph.concepts?.toLocaleString()} concepts · pickle{' '}
                {conceptResult.graph.pickle.exists ? `${conceptResult.graph.pickle.modified} (${conceptResult.graph.pickle.size_mb} MB)` : 'missing'}
                {' '}· source CSV{' '}
                {conceptResult.graph.source_csv.exists ? conceptResult.graph.source_csv.modified : 'missing'}
                {' '}· loaded in {conceptResult.graph.load_s} s
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// One concept as a line: id, vocabulary, code (monospace, case preserved), name; the
// by-code matches say whether they matched exactly or only ignoring case.
function ConceptLine({c}: {c: any}) {
  return (
    <div className="flex flex-wrap items-baseline gap-x-2 text-sm mb-1">
      <span className="font-mono">{c.concept_id}</span>
      <span className="badge badge-ghost badge-sm">{c.vocabulary}</span>
      <code className="font-mono bg-base-200 px-1 rounded">{c.code}</code>
      <span className="text-base-content/80">{c.name}</span>
      {c.match === 'case-insensitive' && <span className="badge badge-warning badge-sm">case differs</span>}
      {c.invalid_reason && <span className="badge badge-error badge-sm">{c.invalid_reason}</span>}
    </div>
  );
}


// How the rotating metadata constellation shows a study that belongs to several
// theme groups: one node pulled between them, or one node per group (tethered copies).
function ConstellationModeCard() {
  const [mode, setMode] = useState<'edges' | 'copies' | null>(null);
  const [saving, setSaving] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    fetch(`${apiUrl}/admin/settings`, {credentials: 'include'})
      .then(r => (r.ok ? r.json() : null))
      .then(d => { if (d) setMode(d.constellation_mode === 'copies' ? 'copies' : 'edges'); })
      .catch(() => {});
  }, []);
  const save = async (m: 'edges' | 'copies') => {
    setSaving(true);
    setErr(null);
    try {
      const r = await fetch(`${apiUrl}/admin/constellation-mode`, {
        method: 'POST', credentials: 'include', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({mode: m}),
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
      setMode(d.constellation_mode);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setSaving(false);
    }
  };
  return (
    <div className="card bg-base-200 shadow-md mt-6">
      <div className="card-body">
        <h2 className="card-title text-lg">Metadata constellation: multi-group studies</h2>
        <p className="text-sm text-base-content/70 mb-2">
          In the rotating constellation a study whose shared themes fall under several groups is shown either as one node
          pulled between those groups (<strong>edges</strong>) or as one node per group, the copies tethered and marked
          ×n (<strong>copies</strong>). This is the default the page opens with; viewers can switch on the page to compare.
        </p>
        <div className="join">
          {(['edges', 'copies'] as const).map(m => (
            <button key={m} className={`btn btn-sm join-item ${mode === m ? 'btn-primary' : 'btn-outline'}`} disabled={saving || mode === null} onClick={() => save(m)}>
              {m}
            </button>
          ))}
        </div>
        {err && <div className="alert alert-error text-sm mt-2">{err}</div>}
      </div>
    </div>
  );
}

// Replace the cohorts spreadsheet (POST /upload-cohorts-metadata). The backend
// checks the sheet first: problems stop the upload and come back as a list
// (nothing is replaced); on success it sums up the change, with any warnings.
function CohortsSheetCard() {
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [result, setResult] = useState<{
    ok: boolean;
    message: string;
    problems: string[];
    warnings: string[];
  } | null>(null);
  const inputRef = React.useRef<HTMLInputElement>(null);
  // The spreadsheet in effect: when it was uploaded, its cohorts and rows.
  const [current, setCurrent] = useState<{uploaded: string | null; cohorts: number | null; rows: number | null;
                                          error: string | null} | null>(null);
  const loadCurrent = () => {
    fetch(`${apiUrl}/cohorts-metadata-info`, {credentials: 'include'})
      .then(res => (res.ok ? res.json() : null))
      .then(data => setCurrent(data))
      .catch(() => setCurrent(null));
  };
  useEffect(loadCurrent, []);

  const upload = async () => {
    if (!file) return;
    if (!window.confirm(`Replace the cohorts spreadsheet with "${file.name}"? This updates every cohort's metadata.`)) return;
    setUploading(true);
    setResult(null);
    try {
      const form = new FormData();
      form.append('cohorts_metadata', file);
      const res = await fetch(`${apiUrl}/upload-cohorts-metadata`, {method: 'POST', credentials: 'include', body: form});
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setResult({ok: true, message: data.message || 'Uploaded.', problems: [], warnings: data.warnings || []});
        loadCurrent();
        setFile(null);
        if (inputRef.current) inputRef.current.value = '';
      } else {
        const d = data.detail;
        if (d && typeof d === 'object') {
          setResult({ok: false, message: d.message || `Upload failed (HTTP ${res.status})`,
                     problems: d.problems || [], warnings: d.warnings || []});
        } else {
          setResult({ok: false, message: (typeof d === 'string' && d) || `Upload failed (HTTP ${res.status})`,
                     problems: [], warnings: []});
        }
      }
    } catch (e: any) {
      setResult({ok: false, message: e.message || 'Upload failed', problems: [], warnings: []});
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="card bg-base-200 shadow-md">
      <div className="card-body">
        <h2 className="card-title text-lg flex items-center gap-2">
          <Upload size={18} /> Cohorts spreadsheet
        </h2>
        <p className="text-sm text-base-content/70 mb-2">
          Upload a new iCARE4CVD cohorts spreadsheet (.xlsx, sheet &quot;Descriptions&quot;). It is checked first; if it
          has problems, nothing is changed and they are listed here.
        </p>
        <div className="flex flex-wrap items-center gap-3">
          <input
            ref={inputRef}
            type="file"
            accept=".xlsx"
            className="file-input file-input-bordered file-input-sm w-full max-w-xs"
            onChange={e => { setFile(e.target.files?.[0] || null); setResult(null); }}
            disabled={uploading}
          />
          <button className="btn btn-primary btn-sm" onClick={upload} disabled={!file || uploading}>
            {uploading ? <span className="loading loading-spinner loading-sm"></span> : <Upload size={14} />}
            Upload
          </button>
        </div>
        {current && (
          <p className="text-xs text-base-content/60 mt-2">
            {current.uploaded
              ? <>In effect: the spreadsheet uploaded {current.uploaded}
                  {current.cohorts !== null && <>, with {current.cohorts} cohort{current.cohorts === 1 ? '' : 's'}</>}.
                  {current.error && <span className="text-error"> {current.error}</span>}</>
              : 'No cohorts spreadsheet has been uploaded yet.'}
          </p>
        )}

        {result && (
          <div className={`alert ${result.ok ? 'alert-success' : 'alert-error'} mt-4 items-start`}>
            <div className="w-full">
              <p className="font-medium">{result.message}</p>
              {result.problems.length > 0 && (
                <ul className="list-disc ml-5 mt-2 text-sm space-y-1">
                  {result.problems.map((p, i) => <li key={i}>{p}</li>)}
                </ul>
              )}
            </div>
          </div>
        )}
        {result && result.warnings.length > 0 && (
          <div className="alert alert-warning mt-2 items-start">
            <div className="w-full">
              <p className="font-medium">Warnings</p>
              <ul className="list-disc ml-5 mt-1 text-sm space-y-1">
                {result.warnings.map((w, i) => <li key={i}>{w}</li>)}
              </ul>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

// Rebuild everything the explorer and the mapping derive from the files on the
// server (POST /mapping-maintenance/rebuild-everything-from-source-files):
// studies graph, cohort graphs, vector index, explore cache. It runs in the
// background; the progress window reads the status every few seconds.
const REBUILD_URL = `${apiUrl}/mapping-maintenance/rebuild-everything-from-source-files`;
const REBUILD_STEPS: [string, string][] = [
  ['studies_graph', 'Studies graph (from the cohorts spreadsheet)'],
  ['cohort_graphs', 'Cohort graphs (from the data dictionaries)'],
  ['vector_index', 'Vector index (embeddings of the data dictionaries)'],
  ['cohort_cache', 'Explore page cache'],
];

type RebuildStep = {status?: string; started?: string; finished?: string; duration_seconds?: number;
                    error?: string | null; detail?: any};
type RebuildRun = {started?: string; finished?: string; duration_seconds?: number; error?: string | null;
                   completed?: boolean; steps?: Record<string, RebuildStep>};
type RebuildStatus = RebuildRun & {running?: boolean; last_run?: RebuildRun; last_complete_run?: RebuildRun;
                                   cohort_graphs_progress?: {done: number; failed: number; total: number}};

const fmtDateTime = (iso?: string | null) => {
  if (!iso) return '';
  const d = new Date(iso);
  if (isNaN(d.getTime())) return iso;
  const p = (n: number) => String(n).padStart(2, '0');
  return `${p(d.getDate())}.${p(d.getMonth() + 1)}.${d.getFullYear()} ${p(d.getHours())}:${p(d.getMinutes())}`;
};
const fmtDuration = (seconds?: number | null) => {
  if (seconds === undefined || seconds === null) return '';
  const h = Math.floor(seconds / 3600), m = Math.floor((seconds % 3600) / 60), s = Math.round(seconds % 60);
  return h ? `${h} h ${m} min` : m ? `${m} min ${s} s` : `${s} s`;
};

function RebuildEverythingCard() {
  const [status, setStatus] = useState<RebuildStatus | null>(null);
  const [open, setOpen] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [now, setNow] = useState(Date.now());

  const load = () =>
    fetch(`${REBUILD_URL}/status`, {credentials: 'include'})
      .then(res => (res.ok ? res.json() : null))
      .then(data => { if (data) setStatus(data); })
      .catch(() => {});
  useEffect(() => { load(); }, []);
  // Poll while the window is open or a rebuild runs (and tick the clock for the elapsed time).
  const polling = open || !!status?.running;
  useEffect(() => {
    if (!polling) return;
    load();
    const poll = setInterval(load, 3000);
    const tick = setInterval(() => setNow(Date.now()), 1000);
    return () => { clearInterval(poll); clearInterval(tick); };
  }, [polling]);

  const start = async () => {
    if (!window.confirm('Rebuild everything from the source files? This empties and republishes the studies graph '
        + 'and every cohort graph, rebuilds the vector index and reloads the explore cache. It takes a while; '
        + 'mappings may fail or be incomplete meanwhile.')) return;
    setStarting(true);
    setError(null);
    try {
      const res = await fetch(REBUILD_URL, {method: 'POST', credentials: 'include'});
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setError((typeof data.detail === 'string' && data.detail) || `Could not start (HTTP ${res.status})`);
        if (res.status !== 409) return;
      }
      setOpen(true);
    } catch (e: any) {
      setError(e.message || 'Could not start the rebuild');
    } finally {
      setStarting(false);
    }
  };

  const running = !!status?.running;
  const last = status?.last_run;
  const lastComplete = status?.last_complete_run;
  const runLine = (run: RebuildRun) => (
    <>{fmtDateTime(run.started)}{run.duration_seconds !== undefined && run.duration_seconds !== null
        ? <>, took {fmtDuration(run.duration_seconds)}</> : null}
      {run.completed ? ', every step succeeded' : <span className="text-error">, {run.error || 'did not complete'}</span>}</>
  );

  const stepBadge = (st?: RebuildStep) => {
    const s = st?.status || 'pending';
    const cls = s === 'done' ? 'badge-success' : (s === 'failed' || s === 'interrupted') ? 'badge-error'
      : s === 'running' ? 'badge-info'
      : 'badge-ghost';
    return <span className={`badge badge-sm ${cls}`}>{s === 'running' ? 'running…' : s}</span>;
  };
  const stepDetail = (name: string, st?: RebuildStep) => {
    if (!st) return null;
    if (st.status === 'running') {
      const elapsed = st.started ? (now - new Date(st.started).getTime()) / 1000 : null;
      const pr = name === 'cohort_graphs' ? status?.cohort_graphs_progress : undefined;
      return <>{pr && <>{pr.done + pr.failed} of {pr.total} cohorts{pr.failed ? ` (${pr.failed} failed)` : ''} · </>}
               {elapsed !== null && elapsed >= 0 ? `${fmtDuration(elapsed)} so far` : ''}</>;
    }
    const parts: string[] = [];
    if (st.duration_seconds !== undefined) parts.push(fmtDuration(st.duration_seconds));
    if (name === 'cohort_graphs' && st.detail?.done) parts.push(`${st.detail.done.length} cohorts`);
    if (name === 'vector_index' && st.detail?.points !== undefined) parts.push(`${st.detail.points} points`);
    return <>{parts.join(' · ')}{st.error && <span className="text-error block break-words">{st.error}</span>}</>;
  };

  return (
    <div className="card bg-base-200 shadow-md mt-6">
      <div className="card-body">
        <h2 className="card-title text-lg flex items-center gap-2">
          <RefreshCw size={18} /> Rebuild everything from source files
        </h2>
        <p className="text-sm text-base-content/70 mb-2">
          Rebuilds, in order, the studies graph from the cohorts spreadsheet, every cohort graph and the vector index
          from the current data dictionaries, and the explore page cache. Use it after a vocabulary or graph-model
          change, or when the stores have drifted from the files.
        </p>
        <div className="flex flex-wrap items-center gap-3">
          <button className="btn btn-primary btn-sm" onClick={start} disabled={starting || running}>
            {starting ? <span className="loading loading-spinner loading-sm"></span> : <RefreshCw size={14} />}
            Rebuild everything
          </button>
          {running && (
            <button className="btn btn-sm btn-outline" onClick={() => setOpen(true)}>
              <span className="loading loading-spinner loading-xs"></span> Running, show progress
            </button>
          )}
          {!running && status?.started && (
            <button className="btn btn-sm btn-ghost" onClick={() => setOpen(true)}>Details of the last run</button>
          )}
        </div>
        {error && <p className="text-sm text-error mt-2">{error}</p>}
        <div className="text-xs text-base-content/60 mt-2 space-y-0.5">
          {last ? <p>Last run: {runLine(last)}.</p>
                : !running && <p>No rebuild recorded yet.</p>}
          {lastComplete && lastComplete.started !== last?.started && <p>Last complete run: {runLine(lastComplete)}.</p>}
        </div>
      </div>

      {open && (
        <div className="modal modal-open" onClick={() => setOpen(false)}>
          <div className="modal-box max-w-xl" onClick={e => e.stopPropagation()}>
            <h3 className="font-bold text-lg mb-1">Rebuild everything</h3>
            <p className="text-sm text-base-content/70 mb-4">
              {running
                ? <>Started {fmtDateTime(status?.started)} · {status?.started
                    ? fmtDuration(Math.max(0, (now - new Date(status.started).getTime()) / 1000)) : ''} so far.
                    It keeps running if you close this window.</>
                : status?.finished
                  ? <>Finished {fmtDateTime(status.finished)}, took {fmtDuration(status.duration_seconds)}
                      {status.completed ? '; every step succeeded.' : <span className="text-error">; {status.error || 'did not complete'}.</span>}</>
                  : 'Starting…'}
            </p>
            <ul className="space-y-3">
              {REBUILD_STEPS.map(([name, label], i) => {
                const st = status?.steps?.[name];
                return (
                  <li key={name} className="flex items-start gap-3">
                    <span className="text-sm opacity-50 w-4 shrink-0">{i + 1}.</span>
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm">{label}</span>
                        {stepBadge(st)}
                      </div>
                      <div className="text-xs text-base-content/60">{stepDetail(name, st)}</div>
                    </div>
                  </li>
                );
              })}
            </ul>
            {last && last.started !== status?.started && (
              <p className="text-xs text-base-content/60 mt-4">Previous run: {runLine(last)}.</p>
            )}
            <div className="modal-action">
              <button className="btn btn-sm" onClick={() => setOpen(false)}>Close</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
