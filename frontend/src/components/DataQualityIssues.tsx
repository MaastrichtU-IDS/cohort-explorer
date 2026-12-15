'use client';

// The data quality issues of one cohort, as the Data Quality Dashboard
// (/data-quality) shows them and as a cohort's explore-page tab shows them:
// the cohort's files, how many variables have issues, a tag per issue type
// (found, checked and clean, or not checked), and the issues grouped by type,
// grouped by variable, or listed in full. The dashboard adds its cohort picker,
// sharing control and concept check through the slots of CohortIssuesView.

import React, {useCallback, useEffect, useMemo, useState} from 'react';
import {Download, FileText, Search, Table, X} from 'react-feather';
import {apiUrl} from '@/utils';
import VariableGraphModal from '@/components/VariableGraphModal';

export interface Issue {
  cohort: string;
  category: string;
  type: string;
  variable?: string | null;
  row?: number | null;
  message: string;
  reasons?: string[];
  level?: string | null;
  level_rank?: number | null;
  suspect_value?: number | null;
  median?: number | null;
  minimum?: number | null;
  maximum?: number | null;
  declared_missing?: string[];
  label?: string | null;
  // The variable's standard concept name and its visit, from the dictionary.
  concept_name?: string | null;
  visit_name?: string | null;
  in_dictionary?: boolean;
  units?: string | null;
  visits?: string | null;
  omop_id?: string | number | null;
  concept_code?: string | null;
  stale?: boolean;
  // "clean_room": found by the checks run inside the data clean room on the
  // full data, of a kind the dashboard's own checks did not find.
  source?: string | null;
  // Whether the variable has a distribution chart from the profiling.
  has_chart?: boolean;
  // A dictionary syntax issue: the upload validation would reject the dictionary.
  blocks_upload?: boolean;
  // An admin's judgment of the issue, kept against its key (see the backend).
  key?: string;
  judgment?: Judgment | null;
  judged_by?: string | null;
  judged_at?: string | null;
}

export type Judgment = 'addressed' | 'later' | 'not_an_issue';
// The judgments in the order of their buttons, and "not judged" for the filter.
export const JUDGMENT_ORDER: Judgment[] = ['addressed', 'later', 'not_an_issue'];
export const JUDGMENT_LABEL: Record<Judgment, string> = {
  addressed: 'Addressed',
  later: 'Consider again later',
  not_an_issue: 'Not an issue',
};
// A colour per judgment: done, pending, dismissed.
const JUDGMENT_ACTIVE: Record<Judgment, string> = {
  addressed: 'btn-success',
  later: 'btn-warning',
  not_an_issue: 'btn-neutral',
};
const JUDGMENT_DOT: Record<Judgment | 'none', string> = {
  addressed: 'bg-success',
  later: 'bg-warning',
  not_an_issue: 'bg-neutral',
  none: 'bg-base-content/25',
};
type JudgmentFilterKey = Judgment | 'none';
const JUDGMENT_FILTERS: {key: JudgmentFilterKey; label: string}[] = [
  {key: 'none', label: 'Not judged'},
  ...JUDGMENT_ORDER.map(j => ({key: j as JudgmentFilterKey, label: JUDGMENT_LABEL[j]})),
];

export interface IssueType {
  key: string;
  category: string;
  label: string;
  description: string;
  // Id in the data quality specification (S1 to S14, I1 to I6), where the type has one.
  spec?: string | null;
  // A short generic example, for the explanation on hover.
  example?: string | null;
  // Catch-alls and check failures: shown only when a cohort has some.
  occasional?: boolean;
  // Not the data owners' to fix (mappings, a failed check): unselected by default.
  not_for_owners?: boolean;
}

export const typeLabel = (t?: IssueType, fallback = '') =>
  t ? (t.spec ? `${t.spec}: ${t.label}` : t.label) : fallback;

// A faint shade per type, spread around the colour wheel so neighbouring types
// differ. Translucent, so it sits on the light and the dark theme alike.
export const typeShade = (index: number): React.CSSProperties => {
  const hue = Math.round((index * 137.508) % 360);
  return {
    backgroundColor: `hsla(${hue}, 65%, 55%, 0.14)`,
    borderColor: `hsla(${hue}, 55%, 50%, 0.45)`,
  };
};

export type TagState = 'found' | 'clean' | 'unchecked';

// One issue type as a filter chip: pressed (filled) when its issues are listed,
// outlined when they are hidden. Types with nothing found cannot be pressed.
// On hover or focus, a card with the definition and an example.
export const TypeTag = ({type, index, state, count, note, shown, onToggle, quiet = false}: {
  type: IssueType;
  index: number;
  state: TagState;
  count: number;
  note: string;
  shown: boolean;
  onToggle: () => void;
  // Smaller, for the explore page's tab.
  quiet?: boolean;
}) => {
  const [hover, setHover] = useState(false);
  const found = state === 'found';
  const look = found
    ? (shown ? 'cursor-pointer font-medium' : 'cursor-pointer border-dashed border-base-content/35 text-base-content/55 bg-transparent')
    : state === 'clean'
      ? 'cursor-default bg-base-200 border-base-300 text-base-content/50'
      : 'cursor-default border-dashed border-base-content/30 text-base-content/45';
  return (
    <div className="relative" onMouseEnter={() => setHover(true)} onMouseLeave={() => setHover(false)}>
      <button
        type="button"
        aria-pressed={found ? shown : undefined}
        aria-disabled={!found}
        onClick={() => { if (found) onToggle(); }}
        onFocus={() => setHover(true)}
        onBlur={() => setHover(false)}
        style={found && shown ? typeShade(index) : {}}
        className={`flex items-center rounded-full border transition focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 ${quiet ? 'gap-1.5 px-2 py-0.5 text-xs' : 'gap-2 px-3 py-1 text-sm'} ${look}`}
      >
        <span>{typeLabel(type)}</span>
        <span className={`text-xs tabular-nums ${found ? 'font-semibold' : ''}`}>{state === 'unchecked' ? '–' : count}</span>
      </button>
      {hover && (
        <div role="tooltip"
             className="absolute z-40 left-1/2 -translate-x-1/2 top-full mt-2 w-80 max-w-[85vw] rounded-lg border border-base-300 bg-base-100 p-3 shadow-lg text-left text-xs font-normal text-base-content">
          <div className="font-semibold text-sm mb-1">{typeLabel(type)}</div>
          <div className="mb-2">{type.description}</div>
          {type.example && (
            <div className="mb-2">
              <span className="text-base-content/60">Example: </span>
              <span className="font-mono">{type.example}</span>
            </div>
          )}
          <div className="text-base-content/70">
            {state === 'found' && `${count} found${note ? ` (${note})` : ''}. ${shown ? 'Click to hide them from the list.' : 'Click to list them.'}`}
            {state === 'clean' && `None found${note ? ` (${note})` : ''}.`}
            {state === 'unchecked' && `Not checked yet: ${note || 'no data to check against'}.`}
          </div>
        </div>
      )}
    </div>
  );
};

export interface Category {
  key: string;
  label: string;
  description: string;
}

export interface ConceptJob {
  running: boolean;
  started_at?: string | null;
  finished_at?: string | null;
  done: number;
  total: number;
  current?: string | null;
  error?: string | null;
  // A check of every cohort, started from the dashboard's home.
  full?: boolean;
  started_by?: string | null;
}

// The last check of every cohort: when it ran, who started it, how far it got.
export interface FullCheck {
  started_at?: string | null;
  finished_at?: string | null;
  by?: string | null;
  cohorts?: number | null;
  completed?: number | null;
  error?: string | null;
}

export interface Payload {
  generated_at: string;
  // True while a newer set of issues is being gathered in the background;
  // these are the last stored ones until then.
  updating?: boolean;
  // The explore-page payload names its one cohort.
  cohort?: string;
  cohorts: string[];
  cohorts_with_profiling: string[];
  // Per cohort: its dictionary, how many issues, how many variables they concern.
  cohort_summary?: Record<string, CohortSummary>;
  // The profiling notes files on disk, per cohort (only cohorts that have any).
  data_issues_files?: Record<string, DataIssuesFile[]>;
  categories: Category[];
  types: IssueType[];
  issues: Issue[];
  // cohort → type → whether it was checked, and a note (when, or why not).
  check_status?: Record<string, Record<string, {checked: boolean; note: string}>>;
  // Dashboard only: per cohort, whether its issues show on the explore page,
  // and which types.
  sharing?: Record<string, {enabled?: boolean; types?: string[]; updated_at?: string; updated_by?: string;
                            not_for_owners_confirmed?: boolean}>;
  // The judgments an admin can give an issue (key → label).
  judgments?: Record<string, string>;
  sources: {
    syntax: {checked_at?: string | null};
    concepts: {cohorts: Record<string, {checked_at?: string | null; stale?: boolean; status?: string}>; job: ConceptJob};
    values: {read_at?: string | null};
    last_full_check?: FullCheck | null;
  };
}

export const num = (v?: number | null): string => {
  if (v === null || v === undefined || Number.isNaN(v)) return '';
  return Number.isInteger(v) ? String(v) : v.toFixed(2);
};

export interface CohortSummary {
  issues: number;
  variables_with_issues: number;
  variables_total?: number | null;
  dictionary_file?: string | null;
  dictionary_uploaded_at?: string | null;
}

// dd.mm.yyyy, the date style used across the explorer.
export const fmtDay = (iso?: string | null): string => {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const p = (n: number) => String(n).padStart(2, '0');
  return `${p(d.getDate())}.${p(d.getMonth() + 1)}.${d.getFullYear()}`;
};

// The blue of the explorer's tags (cohort cards, profiling markers).
export const BLUE = {backgroundColor: '#dbeafe', color: '#1e3a8a', borderColor: '#bfdbfe'};

export interface DataIssuesFile {
  name: string;
  label: string;
  size: number;
  generated_at: string;
}

// dd.mm.yyyy hh:mm, the date style used across the explorer.
export const fmtDayFirst = (iso?: string | null): string => {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const p = (n: number) => String(n).padStart(2, '0');
  return `${p(d.getDate())}.${p(d.getMonth() + 1)}.${d.getFullYear()} ${p(d.getHours())}:${p(d.getMinutes())}`;
};

// A file's text in an overlay. Closes on Escape, on the backdrop or on the button.
export const FileOverlay = ({cohort, file, onClose}: {cohort: string; file: DataIssuesFile; onClose: () => void}) => {
  const [content, setContent] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    fetch(`${apiUrl}/api/data-quality/data-issues-files/${encodeURIComponent(cohort)}/${encodeURIComponent(file.name)}`,
          {credentials: 'include'})
      .then(async r => {
        if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
        return r.json();
      })
      .then(d => { if (live) setContent(d.content ?? ''); })
      .catch(e => { if (live) setError(e?.message || 'Could not load the file'); });
    return () => { live = false; };
  }, [cohort, file.name]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4" onClick={onClose}>
      <div className="bg-base-100 rounded-lg shadow-xl w-full max-w-5xl max-h-[85vh] flex flex-col"
           onClick={e => e.stopPropagation()} role="dialog" aria-modal="true">
        <div className="flex items-start gap-3 px-5 py-3 border-b border-base-300">
          <div className="flex-1 min-w-0">
            <div className="font-semibold">{cohort}: {file.label}</div>
            <div className="text-xs text-base-content/60">
              generated {fmtDayFirst(file.generated_at)}
            </div>
          </div>
          <button className="btn btn-ghost btn-sm btn-square" onClick={onClose} title="Close (Esc)">
            <X size={18} />
          </button>
        </div>
        <div className="overflow-auto px-5 py-4">
          {error ? (
            <div className="alert alert-error text-sm">{error}</div>
          ) : content === null ? (
            <div className="flex items-center gap-2 text-base-content/70">
              <span className="loading loading-spinner loading-sm" /> Loading…
            </div>
          ) : (
            <pre className="font-mono text-sm whitespace-pre-wrap break-words">{content || '(empty file)'}</pre>
          )}
        </div>
      </div>
    </div>
  );
};

// One variable's row of the current dictionary, every column as written, in an
// overlay. Closes on Escape, on the backdrop or on the button.
export const DictionaryRowOverlay = ({cohort, variable, onClose}: {cohort: string; variable: string; onClose: () => void}) => {
  const [row, setRow] = useState<{file: string; uploaded_at: string; row_number: number; columns: string[];
                                   values: Record<string, string>} | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    fetch(`${apiUrl}/api/data-quality/dictionary-row/${encodeURIComponent(cohort)}/${encodeURIComponent(variable)}`,
          {credentials: 'include'})
      .then(async r => {
        if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
        return r.json();
      })
      .then(d => { if (live) setRow(d); })
      .catch(e => { if (live) setError(e?.message || 'Could not load the dictionary row'); });
    return () => { live = false; };
  }, [cohort, variable]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4" onClick={onClose}>
      <div className="bg-base-100 rounded-lg shadow-xl w-full max-w-3xl max-h-[90vh] flex flex-col"
           onClick={e => e.stopPropagation()} role="dialog" aria-modal="true">
        <div className="flex items-start gap-3 px-5 py-3 border-b border-base-300">
          <div className="flex-1 min-w-0">
            <div className="font-semibold">{cohort}: dictionary row of <span className="font-mono">{variable}</span></div>
            {row && (
              <div className="text-xs text-base-content/60">
                row {row.row_number} of {row.file} · uploaded {fmtDay(row.uploaded_at)}
              </div>
            )}
          </div>
          <button className="btn btn-ghost btn-sm btn-square" onClick={onClose} title="Close (Esc)">
            <X size={18} />
          </button>
        </div>
        <div className="overflow-auto px-5 py-3">
          {error ? (
            <div className="alert alert-error text-sm">{error}</div>
          ) : !row ? (
            <div className="flex items-center gap-2 text-base-content/70">
              <span className="loading loading-spinner loading-sm" /> Loading…
            </div>
          ) : (
            <table className="table table-sm">
              <tbody>
                {row.columns.map(col => {
                  const value = row.values[col] ?? '';
                  return (
                    <tr key={col}>
                      <th className="align-top whitespace-nowrap text-xs font-semibold w-1/3">{col}</th>
                      <td className={`align-top text-sm whitespace-pre-wrap break-words ${value ? '' : 'text-base-content/40'}`}>
                        {value || '(empty)'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
};

export type DisplayMode = 'by-type' | 'by-variable' | 'list';

export const DISPLAY_MODES: {key: DisplayMode; label: string}[] = [
  {key: 'by-type', label: 'Group by issue type'},
  {key: 'by-variable', label: 'Group by variable'},
  {key: 'list', label: 'Expanded list'},
];


export function CohortIssuesView({data, cohort, quietTags = false, topRight, belowTop, picker, afterCard, defaultHiddenTypes,
                                  canJudge = false}: {
  data: Payload;
  cohort: string;
  // The dashboard: admins judge issues (addressed, consider again later, not an issue).
  canJudge?: boolean;
  // Types unticked when the view opens (the dashboard: those not meant for the data owners).
  defaultHiddenTypes?: string[];
  // Smaller, fainter tags (the explore page).
  quietTags?: boolean;
  // Slots for the dashboard: beside the file buttons, under them, between them
  // and the count, and under the card.
  topRight?: React.ReactNode;
  belowTop?: React.ReactNode;
  picker?: React.ReactNode;
  afterCard?: React.ReactNode;
}) {
  // Types the reader has unticked. Kept as the hidden set, so a type that first
  // appears after a refresh is shown.
  const [hiddenTypes, setHiddenTypes] = useState<Set<string>>(() => new Set(defaultHiddenTypes || []));
  const [query, setQuery] = useState('');
  const [mode, setMode] = useState<DisplayMode>('by-type');
  const [chartOf, setChartOf] = useState<Issue | null>(null);
  const [rowOf, setRowOf] = useState<string | null>(null);
  const [openFile, setOpenFile] = useState<DataIssuesFile | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);
  // Types with nothing found (checked and clean, or not checked) are folded away.
  const [showEmptyTypes, setShowEmptyTypes] = useState(false);
  // The judgments listed; all of them, and the issues not judged, to begin with.
  const [shownJudgments, setShownJudgments] = useState<Set<JudgmentFilterKey>>(
    () => new Set(JUDGMENT_FILTERS.map(f => f.key)));
  // Judgments given on this page since it loaded, by issue key, over the payload's.
  const [judged, setJudged] = useState<Record<string, {judgment: Judgment | null; by?: string | null; at?: string | null}>>({});
  const [judging, setJudging] = useState<string | null>(null);
  const [judgeError, setJudgeError] = useState<{key: string; message: string} | null>(null);

  const current = data.cohort_summary?.[cohort];

  const typeByKey = useMemo(() => {
    const m: Record<string, IssueType> = {};
    for (const t of data.types || []) m[t.key] = t;
    return m;
  }, [data]);

  const typeOrder = useMemo(() => {
    const m: Record<string, number> = {};
    (data.types || []).forEach((t, i) => { m[t.key] = i; });
    return m;
  }, [data]);

  const cohortIssues = useMemo(() => (data.issues || []).filter(i => i.cohort === cohort), [data, cohort]);

  const judgmentOf = useCallback((i: Issue): Judgment | null => {
    if (i.key && judged[i.key] !== undefined) return judged[i.key].judgment;
    return i.judgment || null;
  }, [judged]);

  const judge = async (i: Issue, judgment: Judgment | null) => {
    if (!i.key) return;
    const key = i.key;
    const previous = judged[key];
    setJudged(prev => ({...prev, [key]: {judgment, by: null, at: null}}));
    setJudging(key);
    setJudgeError(null);
    try {
      const r = await fetch(`${apiUrl}/api/data-quality/judgments`, {
        method: 'PUT', credentials: 'include',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({cohort: i.cohort, key, judgment, type: i.type, variable: i.variable || null}),
      });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
      const d = await r.json();
      setJudged(prev => ({...prev, [key]: {judgment: d.judgment || null, by: d.judged_by, at: d.judged_at}}));
    } catch (e: any) {
      setJudged(prev => {
        const next = {...prev};
        if (previous === undefined) delete next[key]; else next[key] = previous;
        return next;
      });
      setJudgeError({key, message: e?.message || 'Could not save the judgment'});
    } finally {
      setJudging(null);
    }
  };

  const typeCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const i of cohortIssues) counts[i.type] = (counts[i.type] || 0) + 1;
    return counts;
  }, [cohortIssues]);

  // Per type: found, checked and clean, or not checked.
  const tagInfo = useMemo(() => {
    const info: Record<string, {state: TagState; count: number; note: string}> = {};
    const status = data.check_status?.[cohort] || {};
    for (const t of data.types || []) {
      const count = typeCounts[t.key] || 0;
      const checked = !!status[t.key]?.checked;
      const state: TagState = count > 0 ? 'found' : checked ? 'clean' : 'unchecked';
      info[t.key] = {state, count, note: status[t.key]?.note || ''};
    }
    return info;
  }, [data, cohort, typeCounts]);

  const stateRank: Record<TagState, number> = {found: 0, clean: 1, unchecked: 2};

  // The tags of a category: every regular type, the occasional ones only when
  // they have findings; found first by count, then clean, then not checked.
  const tagsOf = useCallback((category: string) => (data.types || [])
    .filter(t => t.category === category && (!t.occasional || (typeCounts[t.key] || 0) > 0))
    .sort((a, b) => {
      const ia = tagInfo[a.key], ib = tagInfo[b.key];
      return stateRank[ia.state] - stateRank[ib.state] || ib.count - ia.count
        || (typeOrder[a.key] ?? 0) - (typeOrder[b.key] ?? 0);
    }), [data, typeCounts, tagInfo, typeOrder]);

  const summary = useMemo(() => {
    const regular = (data.types || []).filter(t => !t.occasional);
    const run = regular.filter(t => tagInfo[t.key]?.state !== 'unchecked').length;
    const found = (data.types || []).filter(t => tagInfo[t.key]?.state === 'found').length;
    return {run, found, notRun: regular.length - run};
  }, [data, tagInfo]);

  // Filtered by type and search, before the judgment filter: what the judgment
  // chips count.
  const beforeJudgment = useMemo(() => {
    let items = cohortIssues.filter(i => !hiddenTypes.has(i.type));
    const q = query.trim().toLowerCase();
    if (q) {
      items = items.filter(i =>
        (i.variable || '').toLowerCase().includes(q) ||
        (i.label || '').toLowerCase().includes(q) ||
        (i.concept_name || '').toLowerCase().includes(q) ||
        i.message.toLowerCase().includes(q)
      );
    }
    return items;
  }, [cohortIssues, hiddenTypes, query]);

  const judgmentCounts = useMemo(() => {
    const counts: Record<JudgmentFilterKey, number> = {none: 0, addressed: 0, later: 0, not_an_issue: 0};
    for (const i of beforeJudgment) counts[judgmentOf(i) || 'none'] += 1;
    return counts;
  }, [beforeJudgment, judgmentOf]);

  const visible = useMemo(
    () => beforeJudgment.filter(i => shownJudgments.has(judgmentOf(i) || 'none')),
    [beforeJudgment, shownJudgments, judgmentOf]);

  // The judgment filter is offered where judgments can be given or some were.
  const anyJudged = canJudge || cohortIssues.some(i => judgmentOf(i));

  // Group by issue type: the most frequent first, then in specification order;
  // within a type by variable.
  const byType = useMemo(() => {
    const groups = new Map<string, Issue[]>();
    for (const i of visible) {
      if (!groups.has(i.type)) groups.set(i.type, []);
      groups.get(i.type)!.push(i);
    }
    return [...groups.entries()]
      .sort((a, b) => b[1].length - a[1].length || (typeOrder[a[0]] ?? 0) - (typeOrder[b[0]] ?? 0))
      .map(([type, items]) => ({
        type,
        items: [...items].sort((x, y) => (x.variable || '').toLowerCase().localeCompare((y.variable || '').toLowerCase())),
      }));
  }, [visible, typeOrder]);

  // Group by variable: the variables with the most issues first; issues that
  // name no variable come last, as one group.
  const byVariable = useMemo(() => {
    const groups = new Map<string, Issue[]>();
    for (const i of visible) {
      const key = i.variable ? i.variable.toLowerCase() : '';
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key)!.push(i);
    }
    return [...groups.entries()]
      .map(([key, items]) => ({
        key,
        items: [...items].sort((x, y) => (typeOrder[x.type] ?? 0) - (typeOrder[y.type] ?? 0)),
      }))
      .sort((a, b) => (a.key === '' ? 1 : 0) - (b.key === '' ? 1 : 0)
        || b.items.length - a.items.length || a.key.localeCompare(b.key));
  }, [visible, typeOrder]);

  const toggleType = (key: string) => setHiddenTypes(prev => {
    const next = new Set(prev);
    if (next.has(key)) next.delete(key); else next.add(key);
    return next;
  });

  // Show or hide the found types of one group, of every group, or of every group
  // but one ("only this group").
  const setCategoryShown = (category: string, shown: boolean) => setHiddenTypes(prev => {
    const next = new Set(prev);
    for (const t of data.types || []) {
      if (t.category !== category || !typeCounts[t.key]) continue;
      if (shown) next.delete(t.key); else next.add(t.key);
    }
    return next;
  });
  const setAllShown = (shown: boolean) =>
    setHiddenTypes(shown ? new Set() : new Set((data.types || []).filter(t => typeCounts[t.key]).map(t => t.key)));
  const showOnlyCategory = (category: string) =>
    setHiddenTypes(new Set((data.types || []).filter(t => t.category !== category && typeCounts[t.key]).map(t => t.key)));

  const emptyTypeCount = useMemo(
    () => (data.types || []).filter(t => !t.occasional && tagInfo[t.key]?.state !== 'found').length,
    [data, tagInfo]);

  const toggleJudgmentShown = (key: JudgmentFilterKey) => setShownJudgments(prev => {
    const next = new Set(prev);
    if (next.has(key)) next.delete(key); else next.add(key);
    return next;
  });

  const downloadDictionary = async () => {
    setDownloadError(null);
    try {
      const r = await fetch(`${apiUrl}/api/data-quality/dictionary/${encodeURIComponent(cohort)}`, {credentials: 'include'});
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
      const blob = await r.blob();
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = current?.dictionary_file || `${cohort}_datadictionary.csv`;
      a.click();
      URL.revokeObjectURL(a.href);
    } catch (e: any) {
      setDownloadError(e?.message || 'Could not download the dictionary');
    }
  };

  const downloadCsv = () => {
    const header = ['cohort', 'category', 'type', 'variable', 'dictionary_row', 'label', 'concept_name', 'visit',
      'blocks_dictionary_upload', 'message', 'judgment', 'judged_by', 'judged_at'];
    const esc = (v: any) => `"${String(v ?? '').replace(/"/g, '""')}"`;
    const lines = [header.join(',')].concat(visible.map(i => [
      i.cohort, i.category, typeLabel(typeByKey[i.type], i.type), i.variable, i.row, i.label, i.concept_name,
      i.visit_name || i.visits, i.blocks_upload ? 'yes' : '', i.message,
      judgmentOf(i) ? JUDGMENT_LABEL[judgmentOf(i)!] : '',
      i.key && judged[i.key] ? judged[i.key].by : i.judged_by,
      i.key && judged[i.key] ? judged[i.key].at : i.judged_at,
    ].map(esc).join(',')));
    const blob = new Blob([lines.join('\n')], {type: 'text/csv'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `data-issues-${cohort}-${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  // --- pieces of a row ------------------------------------------------------

  const typeBadge = (type: string) => {
    const t = typeByKey[type];
    return (
      <span className="badge badge-sm border whitespace-nowrap" style={typeShade(typeOrder[type] ?? 0)} title={t?.description}>
        {typeLabel(t, type)}
      </span>
    );
  };

  const whatCell = (i: Issue) => (
    <>
      {i.reasons && i.reasons.length ? (
        <>
          {i.suspect_value !== null && i.suspect_value !== undefined && (
            <div className="mb-1">
              Suspect value <span className="font-mono font-semibold">{num(i.suspect_value)}</span>
              <span className="text-base-content/50">
                {' '}· median {num(i.median)} · range {num(i.minimum)} to {num(i.maximum)}
                {i.declared_missing && i.declared_missing.length > 0 && ` · declared missing ${i.declared_missing.join(' | ')}`}
              </span>
            </div>
          )}
          <ul className="list-disc list-inside space-y-0.5">
            {i.reasons.map((r, k) => <li key={k}>{r}</li>)}
          </ul>
        </>
      ) : (
        <span className="whitespace-pre-wrap">{i.message}</span>
      )}
      {(i.stale || i.source === 'clean_room') && (
        <div className="mt-1 flex flex-wrap gap-1">
          {i.source === 'clean_room' && (
            <span className="badge badge-info badge-xs"
                  title="Found by the checks run inside the data clean room on the full data; the rows and values are those of the data file. Full list in data_quality_report.txt.">
              found in the clean room
            </span>
          )}
          {i.stale && <span className="badge badge-warning badge-xs">dictionary changed since this was checked</span>}
        </div>
      )}
      {i.blocks_upload && (
        <div className="mt-1 text-[11px] text-base-content/60">Would block a new upload of the dictionary.</div>
      )}
    </>
  );

  // The admin's judgment: three buttons (the one given is filled; clicking it
  // again clears it), or, where judging is not offered, the judgment as a label.
  function judgmentControls(i: Issue) {
    const current = judgmentOf(i);
    const by = i.key && judged[i.key] ? judged[i.key].by : i.judged_by;
    const at = i.key && judged[i.key] ? judged[i.key].at : i.judged_at;
    if (!canJudge || !i.key) {
      return current ? (
        <div className="mt-2">
          <span className="inline-flex items-center gap-1.5 text-[11px] text-base-content/70">
            <span className={`inline-block w-2 h-2 rounded-full ${JUDGMENT_DOT[current]}`} aria-hidden="true" />
            {JUDGMENT_LABEL[current]}
          </span>
        </div>
      ) : null;
    }
    return (
      <div className="mt-3 flex flex-wrap items-center gap-1.5" role="group" aria-label="Judge this issue">
        {JUDGMENT_ORDER.map(j => {
          const active = current === j;
          return (
            <button key={j} type="button" aria-pressed={active} disabled={judging === i.key}
                    onClick={() => judge(i, active ? null : j)}
                    title={active ? 'Click again to clear the judgment' : `Mark as "${JUDGMENT_LABEL[j]}"`}
                    className={`btn btn-xs font-normal ${active ? JUDGMENT_ACTIVE[j] : 'btn-ghost border border-base-300'}`}>
              {JUDGMENT_LABEL[j]}
            </button>
          );
        })}
        {judging === i.key && <span className="loading loading-spinner loading-xs" />}
        {current && by && <span className="basis-full text-[11px] text-base-content/50">{JUDGMENT_LABEL[current]} by {by}{at ? `, ${fmtDayFirst(at)}` : ''}</span>}
        {judgeError?.key === i.key && <span className="text-error text-[11px]">{judgeError.message}</span>}
      </div>
    );
  }

  // A variable: name and row, its label, standard concept name, visit and
  // units, the chart button (or a note that it has none), and its dictionary row.
  const variableCell = (i: Issue, withRow = true, withVisitAndUnits = true) => {
    if (!i.variable) {
      return <span className="text-xs text-base-content/50">{i.row ? `row ${i.row}` : 'whole dictionary or dataset'}</span>;
    }
    return (
      <div className="space-y-0.5">
        <div className="flex items-center gap-1.5 flex-wrap">
          <span className="font-mono text-xs font-semibold">{i.variable}</span>
          {withRow && i.row && <span className="text-xs text-base-content/50">row {i.row}</span>}
        </div>
        {i.label && <div className="text-xs" title={i.label}>{i.label}</div>}
        {i.concept_name && (
          <div className="text-xs text-base-content/60"><span className="text-base-content/45">Concept: </span>{i.concept_name}</div>
        )}
        {withVisitAndUnits && (i.visit_name || i.visits) && (
          <div className="text-xs text-base-content/60"><span className="text-base-content/45">Visit: </span>{i.visit_name || i.visits}</div>
        )}
        {withVisitAndUnits && i.units && <div className="text-xs text-base-content/45">{i.units}</div>}
        <div className="flex flex-nowrap items-center gap-1.5 pt-1 whitespace-nowrap">
          {i.has_chart ? (
            <button
              className="btn-sm rounded-lg bg-teal-50 border border-teal-200 hover:bg-teal-100 dark:bg-teal-900/30 dark:border-teal-700 inline-flex items-center gap-1.5 px-2"
              title="Summary statistics — click to view"
              onClick={() => setChartOf(i)}
            >
              <span className="text-xl leading-none">📊</span>
              <span className="text-xs font-medium text-teal-800 dark:text-teal-300">summary statistics</span>
            </button>
          ) : (
            <span className="text-[11px] text-base-content/50">This variable has no EDA information.</span>
          )}
          {i.in_dictionary && (
            <button className="btn btn-xs btn-outline gap-1 shrink-0" onClick={() => setRowOf(i.variable!)}
                    title="Show this variable's row of the metadata dictionary">
              <Table size={12} /> dictionary row
            </button>
          )}
        </div>
      </div>
    );
  };

  return (
    <>
      <div className="card bg-base-200 mb-5">
        <div className="card-body p-5 gap-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            {/* The cohort's files: the profiling notes and its dictionary. */}
            <div className="flex flex-wrap items-center gap-2">
              {(data.data_issues_files?.[cohort] || []).map(f => (
                <button key={f.name} className="btn btn-sm btn-outline gap-2 h-auto py-1.5" onClick={() => setOpenFile(f)}>
                  <FileText size={14} />
                  <span className="flex flex-col items-start leading-tight">
                    <span>{f.label}</span>
                    <span className="text-[11px] font-normal opacity-70">generated {fmtDayFirst(f.generated_at)}</span>
                  </span>
                </button>
              ))}
              {current?.dictionary_file && (
                <button className="btn btn-sm btn-outline gap-2 h-auto py-1.5" onClick={downloadDictionary}
                        title={current.dictionary_file}>
                  <Download size={14} />
                  <span className="flex flex-col items-start leading-tight">
                    <span>Download {cohort.length > 20 ? `${cohort.slice(0, 18)}...` : cohort}&apos;s Dictionary</span>
                    <span className="text-[11px] font-normal opacity-70">uploaded {fmtDayFirst(current.dictionary_uploaded_at)}</span>
                  </span>
                </button>
              )}
              {downloadError && <span className="text-error text-xs">{downloadError}</span>}
            </div>
            {topRight}
          </div>

          {picker}

          {current && (
            <div className="text-center text-base text-base-content/80">
              <span className="font-semibold text-base-content">{current.variables_with_issues}</span>
              {' '}of {current.variables_total ?? '—'} variables have issues
              <span className="text-base-content/60"> · {current.issues} issues in all</span>
            </div>
          )}

          {belowTop}

        </div>
      </div>

      {afterCard}

      {/* Filter the list: changes what this page lists, nothing else, and is not saved. */}
      <section aria-labelledby="filter-heading" className="rounded-lg border border-base-300 bg-base-100 p-4 mb-4 flex flex-col gap-3">
        <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
          <div>
            <h2 id="filter-heading" className={`font-semibold ${quietTags ? 'text-sm' : 'text-base'}`}>Filter the list</h2>
            <p className="text-xs text-base-content/60">
              Changes only what this page lists. {summary.run} checks run, {summary.found} found issues, {summary.notRun} not run yet.
            </p>
          </div>
          <div className="flex items-center gap-3 text-sm">
            <button className="link link-hover" onClick={() => setAllShown(true)}>Show all types</button>
            <button className="link link-hover" onClick={() => setAllShown(false)}>Hide all types</button>
          </div>
        </div>

        <div className="grid gap-x-5 gap-y-3 items-start" style={{gridTemplateColumns: 'minmax(9rem, max-content) 1fr'}}>
          {data.categories.map(cat => {
            const types = tagsOf(cat.key).filter(t => showEmptyTypes || tagInfo[t.key]?.state === 'found');
            if (!types.length) return null;
            const hasFound = types.some(t => tagInfo[t.key]?.state === 'found');
            return (
              <React.Fragment key={cat.key}>
                <div className="pt-1">
                  <div className={`font-semibold ${quietTags ? 'text-xs' : 'text-sm'}`} title={cat.description}>{cat.label}</div>
                  {hasFound && (
                    <div className="flex gap-2 text-xs text-base-content/70">
                      <button className="link link-hover" onClick={() => setCategoryShown(cat.key, true)}>all</button>
                      <button className="link link-hover" onClick={() => setCategoryShown(cat.key, false)}>none</button>
                      <button className="link link-hover" onClick={() => showOnlyCategory(cat.key)}
                              title={`List only the ${cat.label} issues`}>only this</button>
                    </div>
                  )}
                </div>
                <div className={`flex flex-wrap items-center ${quietTags ? 'gap-1.5' : 'gap-2'}`}>
                  {types.map(t => (
                    <TypeTag key={t.key} type={t} index={typeOrder[t.key] ?? 0} quiet={quietTags}
                             state={tagInfo[t.key].state} count={tagInfo[t.key].count} note={tagInfo[t.key].note}
                             shown={!hiddenTypes.has(t.key)} onToggle={() => toggleType(t.key)} />
                  ))}
                </div>
              </React.Fragment>
            );
          })}
        </div>
        {emptyTypeCount > 0 && (
          <button className="link link-hover text-xs text-base-content/70 self-start" aria-expanded={showEmptyTypes}
                  onClick={() => setShowEmptyTypes(v => !v)}>
            {showEmptyTypes ? 'Hide' : 'Show'} the {emptyTypeCount} issue {emptyTypeCount === 1 ? 'type' : 'types'} not found in {cohort}
          </button>
        )}

        {anyJudged && (
          <div className="flex flex-wrap items-center gap-2 pt-3 border-t border-base-300">
            <span className={`font-semibold mr-1 ${quietTags ? 'text-xs' : 'text-sm'}`}>Judgment</span>
            {JUDGMENT_FILTERS.map(f => {
              const on = shownJudgments.has(f.key);
              return (
                <button key={f.key} type="button" aria-pressed={on} onClick={() => toggleJudgmentShown(f.key)}
                        className={`flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs transition focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 ${on ? 'border-base-content/40 bg-base-200 font-medium' : 'border-dashed border-base-content/30 text-base-content/55'}`}>
                  <span className={`inline-block w-2 h-2 rounded-full ${JUDGMENT_DOT[f.key]}`} aria-hidden="true" />
                  {f.label}
                  <span className="tabular-nums font-semibold">{judgmentCounts[f.key]}</span>
                </button>
              );
            })}
            {shownJudgments.size < JUDGMENT_FILTERS.length && (
              <button className="link link-hover text-xs ml-1"
                      onClick={() => setShownJudgments(new Set(JUDGMENT_FILTERS.map(f => f.key)))}>show all</button>
            )}
          </div>
        )}

        <div className="flex flex-wrap items-end gap-3 pt-3 border-t border-base-300">
          <div className="join">
            {DISPLAY_MODES.map(m => (
              <button key={m.key} onClick={() => setMode(m.key)}
                      className={`btn btn-sm join-item ${mode === m.key ? 'btn-active btn-neutral' : ''}`}>
                {m.label}
              </button>
            ))}
          </div>
          <label className="form-control flex-1 min-w-60">
            <div className="relative">
              <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 opacity-50" />
              <input value={query} onChange={e => setQuery(e.target.value)}
                     placeholder="Search variable, label, concept or message"
                     aria-label="Search the issues"
                     className="input input-bordered input-sm w-full pl-8" />
            </div>
          </label>
          <button className="btn btn-ghost btn-sm" onClick={downloadCsv} disabled={!visible.length} title="Download the list as CSV">
            <Download size={16} />
          </button>
        </div>
      </section>

      <p className="text-xs text-base-content/60 mb-2">
        Showing {visible.length} of {cohortIssues.length} issues for {cohort}.
        {data.sources?.syntax?.checked_at && ` Dictionary checked ${fmtDayFirst(data.sources.syntax.checked_at.replace(' ', 'T'))}.`}
        {data.sources?.values?.read_at && ` Profiling read ${fmtDayFirst(data.sources.values.read_at)}.`}
      </p>

      {!cohortIssues.length ? (
        <div className="alert">No known issues for {cohort}.</div>
      ) : !visible.length ? (
        <div className="alert">Nothing to show with these filters.</div>
      ) : mode === 'by-type' ? (
        <div className="overflow-x-auto">
          <table className="table table-sm">
            <tbody>
              {byType.map(g => {
                const nVars = new Set(g.items.filter(i => i.variable).map(i => i.variable!.toLowerCase())).size;
                return (
                  <React.Fragment key={g.type}>
                    <tr className="bg-base-200 border-t-2 border-base-300">
                      <td colSpan={2} className="py-3">
                        <div className="flex flex-wrap items-center gap-3">
                          <span className="badge badge-lg border text-base font-semibold px-3 py-3 whitespace-nowrap"
                                style={typeShade(typeOrder[g.type] ?? 0)} title={typeByKey[g.type]?.description}>
                            {typeLabel(typeByKey[g.type], g.type)}
                          </span>
                          <span className="text-sm text-base-content/70">
                            {g.items.length} {g.items.length === 1 ? 'issue' : 'issues'}
                            {nVars ? ` · ${nVars} ${nVars === 1 ? 'variable' : 'variables'}` : ''}
                          </span>
                        </div>
                      </td>
                    </tr>
                    {g.items.map((i, idx) => (
                      <tr key={`${g.type}/${i.variable || ''}/${i.row || ''}/${idx}`}>
                        <td className="align-top pl-10 min-w-80">{variableCell(i, true, false)}{judgmentControls(i)}</td>
                        <td className="align-top text-xs max-w-2xl">{whatCell(i)}</td>
                      </tr>
                    ))}
                  </React.Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : mode === 'by-variable' ? (
        <div className="overflow-x-auto">
          <table className="table table-sm">
            <tbody>
              {byVariable.map(g => (
                <React.Fragment key={g.key || '(none)'}>
                  <tr className="bg-base-200">
                    <td colSpan={2} className="py-2">
                      {g.key ? (
                        <div className="flex flex-wrap items-start gap-4">
                          <div className="flex-1 min-w-64">{variableCell(g.items[0], false)}</div>
                          <span className="text-xs text-base-content/70">
                            {g.items.length} {g.items.length === 1 ? 'issue' : 'issues'}
                          </span>
                        </div>
                      ) : (
                        <span className="text-sm font-semibold">Whole dictionary or dataset
                          <span className="text-xs font-normal text-base-content/70"> · {g.items.length} {g.items.length === 1 ? 'issue' : 'issues'}</span>
                        </span>
                      )}
                    </td>
                  </tr>
                  {g.items.map((i, idx) => (
                    <tr key={`${g.key}/${i.type}/${idx}`}>
                      <td className="align-top pl-10 whitespace-nowrap">
                        {typeBadge(i.type)}
                        {i.row && <div className="text-xs text-base-content/50 mt-1">row {i.row}</div>}
                        {judgmentControls(i)}
                      </td>
                      <td className="align-top text-xs max-w-2xl">{whatCell(i)}</td>
                    </tr>
                  ))}
                </React.Fragment>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="table table-sm table-zebra">
            <thead>
              <tr>
                <th>Issue</th>
                <th>Variable</th>
                <th>What is wrong</th>
              </tr>
            </thead>
            <tbody>
              {visible.map((i, idx) => (
                <tr key={`${i.type}/${i.variable || ''}/${i.row || ''}/${idx}`}>
                  <td className="whitespace-nowrap align-top">{typeBadge(i.type)}{judgmentControls(i)}</td>
                  <td className="min-w-80 align-top">{variableCell(i)}</td>
                  <td className="max-w-2xl align-top text-xs">{whatCell(i)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {openFile && <FileOverlay cohort={cohort} file={openFile} onClose={() => setOpenFile(null)} />}
      {rowOf && <DictionaryRowOverlay cohort={cohort} variable={rowOf} onClose={() => setRowOf(null)} />}
      {chartOf && chartOf.variable && (
        <VariableGraphModal
          isOpen={true}
          cohortId={chartOf.cohort}
          variableName={chartOf.variable}
          variableLabel={chartOf.label || undefined}
          omopId={chartOf.omop_id !== null && chartOf.omop_id !== undefined ? String(chartOf.omop_id) : undefined}
          conceptCode={chartOf.concept_code || undefined}
          onClose={() => setChartOf(null)}
        />
      )}
    </>
  );
}

// A cohort's data quality tab on its explore-page card: the issue types an
// admin chose to share, for the platform admins and the cohort's owners only
// (the backend refuses everyone else), with quieter tags.
// Each cohort's tab result, kept while the page is open: going back to the tab
// shows it at once instead of asking the server again. A reload starts afresh.
const exploreTabResults = new Map<string, Payload>();

export function ExploreDataQualityTab({cohort}: {cohort: string}) {
  const [data, setData] = useState<Payload | null>(() => exploreTabResults.get(cohort) || null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    setError(null);
    const kept = exploreTabResults.get(cohort);
    if (kept) {
      setData(kept);
      return () => { live = false; };
    }
    setData(null);
    // 202: the issues are being gathered for the first time; ask again shortly.
    let timer: ReturnType<typeof setTimeout> | undefined;
    const get = () => {
      fetch(`${apiUrl}/api/cohort-data-quality/${encodeURIComponent(cohort)}`, {credentials: 'include'})
        .then(async r => {
          if (r.status === 202) { if (live) timer = setTimeout(get, 5000); return null; }
          if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
          return r.json();
        })
        .then(d => {
          if (!d) return;
          if (!d.updating) exploreTabResults.set(cohort, d);
          if (live) setData(d);
        })
        .catch(e => { if (live) setError(e?.message || 'Could not load the data quality issues'); });
    };
    get();
    return () => { live = false; if (timer) clearTimeout(timer); };
  }, [cohort]);

  return (
    <div className="px-2">
      <div className="alert border border-red-200 bg-red-50 text-red-900 dark:bg-red-950/30 dark:text-red-200 dark:border-red-900 mb-4 text-sm">
        Only the platform admins and the owners of {cohort} can see this page.
      </div>
      {error ? (
        <div className="alert alert-error text-sm">{error}</div>
      ) : !data ? (
        <div className="flex items-center gap-3 text-base-content/70 py-6">
          <span className="loading loading-spinner loading-md" /> <span>Gathering the issues…</span>
        </div>
      ) : (
        <CohortIssuesView data={data} cohort={data.cohort || cohort} quietTags />
      )}
    </div>
  );
}
