'use client';

import React, {useCallback, useEffect, useMemo, useState} from 'react';
import Head from 'next/head';
import {AlertTriangle, ChevronDown, ChevronRight, Download, RefreshCw, Search, Upload, X} from 'react-feather';
import {apiUrl} from '@/utils';
import AdminOnly from '@/components/AdminOnly';

// Admin page: the mapping cache, one row per mapping pair with the file the
// cache serves for it, and its previous versions (archived files) nested under
// it. Per pair an admin can upload another mapping file: the server counts the
// current and the new file, the admin compares and confirms, and only then is
// the current file archived (replaced_due_to_manual_upload/) and replaced.

interface FileStats {
  mappings?: number;
  source_variables?: number;
  target_variables?: number;
  harmonization_status?: Record<string, number>;
  error?: string;
}

interface CacheFile {
  path: string;
  filename: string;
  timestamp: number;
  size: number;
  stats?: FileStats;
  reason?: string;
  empty?: boolean;
  manual_upload?: {uploaded_by?: string; uploaded_at?: string; original_filename?: string};
  compute?: {compute_seconds?: number | null; approximate?: boolean; llm_calls?: number; llm_pairs?: number; model?: string} | null;
}

interface Pair {
  source: string;
  target: string;
  current: CacheFile | null;
  others: CacheFile[];
  archived: CacheFile[];
}

interface CacheListing {
  pairs: Pair[];
  unparsed: string[];
  archive_folders: Record<string, string>;
  output_dir_missing?: boolean;
}

interface Preview {
  source: string;
  target: string;
  uploaded_filename: string;
  uploaded_size: number;
  new: FileStats;
  current: CacheFile | null;
  columns: {missing: string[]; extra: string[]};
  stored_as: string;
}

const REASON_LABEL: Record<string, string> = {
  new_dictionary: 'new dictionary / graph / index',
  user_request: 'user re-compute',
  manual_upload: 'manual upload'
};

const REASON_STYLE: Record<string, string> = {
  new_dictionary: 'bg-sky-50 text-sky-800 border-sky-200',
  user_request: 'bg-red-50 text-red-800 border-red-200',
  manual_upload: 'bg-purple-50 text-purple-800 border-purple-200'
};

function fmtDate(ts: number): string {
  const d = new Date(ts * 1000);
  return d.toLocaleDateString('de-DE', {day: '2-digit', month: '2-digit', year: 'numeric'});
}

function fmtTime(ts: number): string {
  return new Date(ts * 1000).toLocaleTimeString('de-DE', {hour: '2-digit', minute: '2-digit'});
}

function fmtIsoDate(iso?: string): string {
  if (!iso) return '';
  const t = Date.parse(iso);
  return Number.isNaN(t) ? iso : `${fmtDate(t / 1000)} ${fmtTime(t / 1000)}`;
}

function fmtSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatComputeTime(seconds: number): string {
  const s = Math.round(seconds);
  if (s < 60) return `${s} s`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min`;
  return `${Math.floor(m / 60)} h ${m % 60} min`;
}

// Same rule as the server: both names present, at places that do not overlap.
function filenameNamesPair(filename: string, source: string, target: string): boolean {
  const name = filename.toLowerCase();
  const spans = (needle: string) => {
    const out: [number, number][] = [];
    let i = name.indexOf(needle);
    while (needle && i >= 0) {
      out.push([i, i + needle.length]);
      i = name.indexOf(needle, i + 1);
    }
    return out;
  };
  const a = spans(source.toLowerCase());
  const b = spans(target.toLowerCase());
  return a.some(x => b.some(y => x[1] <= y[0] || y[1] <= x[0]));
}

async function errorText(r: Response): Promise<string> {
  try {
    const d = await r.json();
    if (typeof d.detail === 'string') return d.detail;
    return JSON.stringify(d.detail ?? d);
  } catch {
    return `${r.status} ${r.statusText}`;
  }
}

async function downloadFile(path: string, filename: string) {
  const r = await fetch(`${apiUrl}/api/admin/mapping-cache/file?path=${encodeURIComponent(path)}`, {credentials: 'include'});
  if (!r.ok) throw new Error(await errorText(r));
  const blob = await r.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function StatCells({stats}: {stats?: FileStats}) {
  if (!stats) return <><td className="text-center text-gray-400">—</td><td className="text-center text-gray-400">—</td><td className="text-center text-gray-400">—</td></>;
  if (stats.error) return <td colSpan={3} className="text-red-700 text-xs">{stats.error}</td>;
  return (
    <>
      <td className="text-center tabular-nums">{stats.mappings ?? '—'}</td>
      <td className="text-center tabular-nums">{stats.source_variables ?? '—'}</td>
      <td className="text-center tabular-nums">{stats.target_variables ?? '—'}</td>
    </>
  );
}

function MappingCachePage() {
  const [listing, setListing] = useState<CacheListing | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState('');
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [uploadPair, setUploadPair] = useState<Pair | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [downloading, setDownloading] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const r = await fetch(`${apiUrl}/api/admin/mapping-cache`, {credentials: 'include'});
      if (!r.ok) throw new Error(await errorText(r));
      setListing(await r.json());
    } catch (e: any) {
      setError(`Could not load the mapping cache: ${e.message || e}`);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const pairs = useMemo(() => {
    const q = filter.trim().toLowerCase();
    const all = listing?.pairs || [];
    return q ? all.filter(p => p.source.includes(q) || p.target.includes(q)) : all;
  }, [listing, filter]);

  const key = (p: Pair) => `${p.source}→${p.target}`;
  const toggle = (k: string) =>
    setExpanded(prev => {
      const next = new Set(prev);
      if (next.has(k)) next.delete(k);
      else next.add(k);
      return next;
    });

  const onDownload = async (f: CacheFile) => {
    setDownloading(f.path);
    try {
      await downloadFile(f.path, f.filename);
    } catch (e: any) {
      setError(`Download failed: ${e.message || e}`);
    } finally {
      setDownloading(null);
    }
  };

  const downloadButton = (f: CacheFile) => (
    <button
      className="btn btn-ghost btn-xs gap-1 border border-dashed border-gray-400 text-gray-600"
      onClick={() => onDownload(f)}
      disabled={downloading === f.path}
      title="Download this file as CSV"
    >
      {downloading === f.path ? <span className="loading loading-spinner loading-xs" /> : <Download size={12} />} CSV
    </button>
  );

  const totalArchived = (listing?.pairs || []).reduce((n, p) => n + p.archived.length, 0);

  return (
    <div className="container mx-auto px-4 py-6 max-w-[96rem]">
      <Head>
        <title>Manage mapping cache</title>
      </Head>
      <div className="flex items-start justify-between gap-4 mb-4">
        <div>
          <h1 className="text-2xl font-semibold">Manage mapping cache</h1>
          <p className="text-sm text-gray-600 mt-1 max-w-3xl">
            Each mapping pair with the file the cache serves for it, and its previous versions underneath. A previous
            version is a file that was replaced: because an input (dictionary, cohort graph, vector index) changed,
            because a user re-computed the pair, or because an admin uploaded another file here.
          </p>
        </div>
        <button className="btn btn-sm btn-outline gap-1" onClick={load} disabled={loading}>
          {loading ? <span className="loading loading-spinner loading-xs" /> : <RefreshCw size={14} />} Refresh
        </button>
      </div>

      {notice && (
        <div className="alert alert-success text-sm mb-3 flex justify-between">
          <span>{notice}</span>
          <button className="btn btn-ghost btn-xs" onClick={() => setNotice(null)}><X size={14} /></button>
        </div>
      )}
      {error && (
        <div className="alert alert-error text-sm mb-3 flex justify-between">
          <span>{error}</span>
          <button className="btn btn-ghost btn-xs" onClick={() => setError(null)}><X size={14} /></button>
        </div>
      )}

      {listing?.output_dir_missing && (
        <div className="alert alert-warning text-sm mb-3">The mapping output folder does not exist yet: no mapping has been computed on this server.</div>
      )}

      <div className="flex items-center gap-3 mb-3">
        <label className="input input-sm input-bordered flex items-center gap-2 w-72">
          <Search size={14} className="text-gray-400" />
          <input className="grow" placeholder="Filter by cohort" value={filter} onChange={e => setFilter(e.target.value)} />
        </label>
        {listing && (
          <span className="text-xs text-gray-500">
            {listing.pairs.length} pairs, {totalArchived} previous versions
          </span>
        )}
        {listing && listing.pairs.some(p => p.archived.length + p.others.length > 0) && (
          <span className="flex gap-2 ml-auto">
            <button className="link link-primary text-xs" onClick={() => setExpanded(new Set(listing.pairs.map(key)))}>expand all</button>
            <button className="link link-primary text-xs" onClick={() => setExpanded(new Set())}>collapse all</button>
          </span>
        )}
      </div>

      {!listing && loading ? (
        <div className="flex items-center gap-2 py-8 justify-center text-sm">
          <span className="loading loading-spinner loading-sm" /> Reading the mapping cache…
        </div>
      ) : listing && pairs.length === 0 ? (
        <p className="text-sm text-gray-500 text-center py-6">{filter ? 'No pair matches the filter.' : 'No cached mapping pairs.'}</p>
      ) : listing ? (
        <div className="overflow-x-auto border rounded-lg">
          <table className="table table-sm w-full">
            <thead>
              <tr className="bg-base-200">
                <th className="w-8" />
                <th>Pair</th>
                <th>File</th>
                <th>Generated</th>
                <th className="text-center whitespace-nowrap">Mappings</th>
                <th className="text-center whitespace-nowrap" title="Distinct source variables in the file">Source vars</th>
                <th className="text-center whitespace-nowrap" title="Distinct target variables in the file">Target vars</th>
                <th>Origin</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {pairs.map(p => {
                const k = key(p);
                const open = expanded.has(k);
                const nested = p.others.length + p.archived.length;
                const c = p.current;
                return (
                  <React.Fragment key={k}>
                    <tr className="border-t border-base-300 hover:bg-base-100">
                      <td>
                        {nested > 0 && (
                          <button className="btn btn-ghost btn-xs px-1" onClick={() => toggle(k)} title={open ? 'Hide previous versions' : 'Show previous versions'}>
                            {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                          </button>
                        )}
                      </td>
                      <td className="font-medium whitespace-nowrap">
                        {p.source} → {p.target}
                        {nested > 0 && (
                          <button className="block text-[11px] font-normal text-gray-500 hover:underline" onClick={() => toggle(k)}>
                            {p.archived.length} previous version{p.archived.length === 1 ? '' : 's'}
                            {p.others.length > 0 ? `, ${p.others.length} other file${p.others.length === 1 ? '' : 's'}` : ''}
                          </button>
                        )}
                      </td>
                      {c ? (
                        <>
                          <td className="text-xs font-mono break-all max-w-[22rem]" title={`${c.filename} (${fmtSize(c.size)})`}>{c.filename}</td>
                          <td className="text-xs whitespace-nowrap">
                            {fmtDate(c.timestamp)} <span className="text-gray-400">{fmtTime(c.timestamp)}</span>
                          </td>
                          <StatCells stats={c.stats} />
                          <td className="text-xs">
                            {c.manual_upload ? (
                              <span title={c.manual_upload.original_filename ? `Uploaded file: ${c.manual_upload.original_filename}` : undefined}>
                                <span className={`badge badge-sm border ${REASON_STYLE.manual_upload}`}>uploaded</span>{' '}
                                by {c.manual_upload.uploaded_by || '?'}
                              </span>
                            ) : c.compute ? (
                              <span className="whitespace-nowrap" title={`${c.compute.llm_calls ?? '?'} LLM calls for ${c.compute.llm_pairs ?? '?'} variable pairs`}>
                                computed
                                {c.compute.compute_seconds != null && <> in {c.compute.approximate ? '≈ ' : ''}{formatComputeTime(c.compute.compute_seconds)}</>}
                              </span>
                            ) : (
                              <span className="text-gray-400">—</span>
                            )}
                          </td>
                        </>
                      ) : (
                        <td colSpan={6} className="text-xs text-gray-500 italic">No current file: the pair is computed again on its next mapping request, or you can upload one.</td>
                      )}
                      <td className="whitespace-nowrap">
                        <div className="flex gap-1">
                          {c && downloadButton(c)}
                          <button className="btn btn-xs btn-outline btn-primary gap-1" onClick={() => setUploadPair(p)} title="Replace the current file with another mapping file">
                            <Upload size={12} /> Upload
                          </button>
                        </div>
                      </td>
                    </tr>
                    {open && p.others.map(f => (
                      <tr key={f.path} className="bg-amber-50/40 text-gray-700">
                        <td />
                        <td className="text-xs pl-6 whitespace-nowrap">
                          <span className="badge badge-sm border bg-amber-50 text-amber-800 border-amber-200" title="In the cache folder but not the file the cache serves for this pair (an older run, another configuration, or empty)">
                            not served{f.empty ? ' (empty)' : ''}
                          </span>
                        </td>
                        <td className="text-xs font-mono break-all max-w-[22rem]">{f.filename}</td>
                        <td className="text-xs whitespace-nowrap">{fmtDate(f.timestamp)} <span className="text-gray-400">{fmtTime(f.timestamp)}</span></td>
                        <StatCells stats={f.stats} />
                        <td />
                        <td>{downloadButton(f)}</td>
                      </tr>
                    ))}
                    {open && p.archived.map(f => (
                      <tr key={f.path} className="bg-base-200/40 text-gray-700">
                        <td />
                        <td className="text-xs pl-6 whitespace-nowrap">
                          <span className="text-gray-400 mr-1">↳</span>
                          <span className={`badge badge-sm border ${REASON_STYLE[f.reason || ''] || ''}`} title={`Archived in ${listing.archive_folders[f.reason || ''] || '?'}/`}>
                            {REASON_LABEL[f.reason || ''] || f.reason}
                          </span>
                        </td>
                        <td className="text-xs font-mono break-all max-w-[22rem]" title={f.path}>{f.filename}</td>
                        <td className="text-xs whitespace-nowrap">{fmtDate(f.timestamp)} <span className="text-gray-400">{fmtTime(f.timestamp)}</span></td>
                        <StatCells stats={f.stats} />
                        <td />
                        <td>{downloadButton(f)}</td>
                      </tr>
                    ))}
                  </React.Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : null}

      {listing && listing.unparsed.length > 0 && (
        <details className="mt-4 text-xs text-gray-600">
          <summary className="cursor-pointer">{listing.unparsed.length} CSV file(s) whose name names no pair</summary>
          <ul className="list-disc ml-6 mt-1 font-mono">
            {listing.unparsed.map(f => <li key={f}>{f}</li>)}
          </ul>
        </details>
      )}

      {uploadPair && (
        <UploadDialog
          pair={uploadPair}
          onClose={() => setUploadPair(null)}
          onDone={msg => {
            setUploadPair(null);
            setNotice(msg);
            load();
          }}
        />
      )}
    </div>
  );
}

function UploadDialog({pair, onClose, onDone}: {pair: Pair; onClose: () => void; onDone: (msg: string) => void}) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [busy, setBusy] = useState<'preview' | 'confirm' | null>(null);
  const [error, setError] = useState<string | null>(null);

  const form = (f: File) => {
    const fd = new FormData();
    fd.append('source', pair.source);
    fd.append('target', pair.target);
    fd.append('file', f);
    return fd;
  };

  const pick = async (f: File | null) => {
    setFile(f);
    setPreview(null);
    setError(null);
    if (!f) return;
    if (!f.name.toLowerCase().endsWith('.csv')) {
      setError('The mapping file must be a .csv file.');
      return;
    }
    if (!filenameNamesPair(f.name, pair.source, pair.target)) {
      setError(`The file name "${f.name}" must contain both the source cohort name "${pair.source}" and the target cohort name "${pair.target}". Rename the file and pick it again.`);
      return;
    }
    setBusy('preview');
    try {
      const r = await fetch(`${apiUrl}/api/admin/mapping-cache/upload-preview`, {method: 'POST', credentials: 'include', body: form(f)});
      if (!r.ok) throw new Error(await errorText(r));
      setPreview(await r.json());
    } catch (e: any) {
      setError(e.message || String(e));
    } finally {
      setBusy(null);
    }
  };

  const confirm = async () => {
    if (!file || !preview) return;
    setBusy('confirm');
    setError(null);
    try {
      const fd = form(file);
      fd.append('expected_current', preview.current?.filename || '');
      if (preview.current) fd.append('expected_current_mtime', String(preview.current.timestamp));
      const r = await fetch(`${apiUrl}/api/admin/mapping-cache/upload-confirm`, {method: 'POST', credentials: 'include', body: fd});
      if (!r.ok) throw new Error(await errorText(r));
      const d = await r.json();
      const archived = (d.archived || []) as string[];
      onDone(
        `${pair.source} → ${pair.target}: ${file.name} is now the current file (stored as ${d.stored_as}).` +
          (archived.length ? ` Archived: ${archived.join(', ')}.` : '')
      );
    } catch (e: any) {
      setError(e.message || String(e));
      setBusy(null);
    }
  };

  const cur = preview?.current;
  const rows: {label: string; cur: React.ReactNode; nw: React.ReactNode; diff?: number | null}[] = preview
    ? [
        {label: 'File', cur: cur ? <span className="font-mono break-all">{cur.filename}</span> : <span className="text-gray-400">none</span>, nw: <span className="font-mono break-all">{preview.uploaded_filename}</span>},
        {label: 'Date', cur: cur ? `${fmtDate(cur.timestamp)} ${fmtTime(cur.timestamp)}` : '—', nw: `now (${fmtSize(preview.uploaded_size)})`},
        {label: 'Mappings', cur: cur?.stats?.mappings ?? '—', nw: preview.new.mappings, diff: cur?.stats?.mappings != null && preview.new.mappings != null ? preview.new.mappings - cur.stats.mappings : null},
        {label: 'Source variables', cur: cur?.stats?.source_variables ?? '—', nw: preview.new.source_variables, diff: cur?.stats?.source_variables != null && preview.new.source_variables != null ? preview.new.source_variables - cur.stats.source_variables : null},
        {label: 'Target variables', cur: cur?.stats?.target_variables ?? '—', nw: preview.new.target_variables, diff: cur?.stats?.target_variables != null && preview.new.target_variables != null ? preview.new.target_variables - cur.stats.target_variables : null}
      ]
    : [];

  const statuses = preview ? Array.from(new Set([...Object.keys(cur?.stats?.harmonization_status || {}), ...Object.keys(preview.new.harmonization_status || {})])).sort() : [];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4" onClick={busy ? undefined : onClose}>
      <div className="bg-base-100 rounded-lg shadow-xl w-full max-w-3xl max-h-[90vh] overflow-auto p-5" onClick={e => e.stopPropagation()}>
        <div className="flex justify-between items-start mb-3">
          <div>
            <h2 className="text-lg font-semibold">Upload a mapping file</h2>
            <p className="text-sm text-gray-600">{pair.source} → {pair.target}</p>
          </div>
          <button className="btn btn-ghost btn-sm btn-circle" onClick={onClose} disabled={busy === 'confirm'}><X size={16} /></button>
        </div>

        <p className="text-xs text-gray-600 mb-3">
          A CSV with one row per mapping and at least the columns <code>source</code> and <code>target</code>. Its name must contain
          both <strong>{pair.source}</strong> and <strong>{pair.target}</strong>. Nothing changes until you confirm.
        </p>

        <input
          type="file"
          accept=".csv,text/csv"
          className="file-input file-input-bordered file-input-sm w-full"
          onChange={e => pick(e.target.files?.[0] || null)}
          disabled={busy !== null}
        />

        {busy === 'preview' && (
          <div className="flex items-center gap-2 text-sm mt-3"><span className="loading loading-spinner loading-xs" /> Reading both files…</div>
        )}
        {error && <div className="alert alert-error text-sm mt-3">{error}</div>}

        {preview && (
          <div className="mt-4">
            <table className="table table-sm w-full border rounded">
              <thead>
                <tr className="bg-base-200">
                  <th className="w-40" />
                  <th>Current file</th>
                  <th>New file</th>
                </tr>
              </thead>
              <tbody>
                {rows.map(r => (
                  <tr key={r.label}>
                    <td className="font-medium text-xs">{r.label}</td>
                    <td className="text-xs tabular-nums">{r.cur}</td>
                    <td className="text-xs tabular-nums">
                      {r.nw}
                      {r.diff != null && r.diff !== 0 && (
                        <span className={`ml-2 ${r.diff > 0 ? 'text-green-700' : 'text-red-700'}`}>({r.diff > 0 ? '+' : ''}{r.diff})</span>
                      )}
                    </td>
                  </tr>
                ))}
                {statuses.map(s => (
                  <tr key={s} className="text-gray-500">
                    <td className="text-xs pl-6">{s}</td>
                    <td className="text-xs tabular-nums">{cur?.stats?.harmonization_status?.[s] ?? (cur ? 0 : '—')}</td>
                    <td className="text-xs tabular-nums">{preview.new.harmonization_status?.[s] ?? 0}</td>
                  </tr>
                ))}
              </tbody>
            </table>

            {(preview.columns.missing.length > 0 || preview.columns.extra.length > 0) && (
              <div className="alert alert-warning text-xs mt-3 flex items-start gap-2">
                <AlertTriangle size={16} className="shrink-0" />
                <div>
                  {preview.columns.missing.length > 0 && <div>Columns of the current file missing from the new one: {preview.columns.missing.join(', ')}</div>}
                  {preview.columns.extra.length > 0 && <div>Columns only in the new file: {preview.columns.extra.join(', ')}</div>}
                </div>
              </div>
            )}

            <p className="text-xs text-gray-600 mt-3">
              On confirm, {cur ? <>the current file is moved to <code>replaced_due_to_manual_upload/</code> and </> : null}
              the new file is stored as <code className="break-all">{preview.stored_as}</code>, the file the cache serves for this pair.
            </p>

            <div className="flex justify-end gap-2 mt-4">
              <button className="btn btn-sm" onClick={onClose} disabled={busy === 'confirm'}>Cancel</button>
              <button className="btn btn-sm btn-primary" onClick={confirm} disabled={busy !== null}>
                {busy === 'confirm' ? <span className="loading loading-spinner loading-xs" /> : null}
                {cur ? 'Archive current file and replace it' : 'Store as the current file'}
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default function MappingCachePageAdminOnly() {
  return (
    <AdminOnly>
      <MappingCachePage />
    </AdminOnly>
  );
}
