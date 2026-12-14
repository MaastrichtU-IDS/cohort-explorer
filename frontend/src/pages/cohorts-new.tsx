'use client';

// Explore page (new) — "Sentence", at /cohorts-new.
// Two ways to say what you need, switched with the big button on the right:
//   Criteria selection — a sentence, one criterion per line:
//     I am looking for a study focused on [ICD-10 term ▾]
//     with medication [phrase ▾]
//     that also records [phrase ▾]   (measurements, conditions, observations…: one cloud)
//     (+ adds a criterion; − removes one)
//   Free text description — a request typed as a sentence; the phrases the
//     browser recognises are highlighted and become criteria.
// Matching (components/explore-lab/sentenceEval.ts): label phrases, the
// variables' standard concepts and the OMOP hierarchy above them (backend
// /api/concept-expansion: "beta blocker" finds metoprolol through ATC C07A), and
// the study metadata. iCARE-AI (/api/chat/plan-search) is tried in the
// background: when its related terms and catalogue search would find more
// cohorts, a button offers to apply them; what only they find is shown as its
// own status (✦), each AI term with the cohorts it adds and a button to drop it.
// Each criterion shows how many cohorts meet it and how many more would match
// without it; each word-cloud item, how many cohorts would match with the other
// criteria. Results come in bands: every criterion met, one missing (named),
// some met. Cards show per-criterion status, the matching variables with how
// they were found, chart thumbnails, why a criterion is missing (no dictionary,
// not collected, maybe unmapped, not reported), and an upper bound of the
// participants with every selected variable. Cohorts go into an analysis basket (kept
// across searches), compared side by side and sent to the data clean room.

import React, {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import {flushSync} from 'react-dom';
import Head from 'next/head';
import Link from 'next/link';
import {BarChart2, Columns, Database, Edit3, Info, List, Minus, Plus, ShoppingCart, Users, X} from 'react-feather';
import {useCohorts} from '@/components/CohortsContext';
import {Cohort, Variable} from '@/types';
import {buildIcd10Tree, cohortIcd10Entries, cohortMatchesIcd10, Icd10Node, Icd10Tree} from '@/components/Icd10FilterTree';
import {COUNTRIES, DESIGN_LABEL, DesignKey, EXAMPLE_QUERIES, ParseResult, designOf, parseQuery, participants, yearOf} from '@/components/explore-lab/criteria';
import {DomainKey, Exclusions, NO_EXCLUSIONS, Phrase, PhraseHit, SOURCE_TEXT, SUB_DOMAINS, SubDomain, fetchExclusions, phraseVocabulary, rootKey} from '@/components/explore-lab/phrases';
import {findSpan, foldKey} from '@/components/explore-lab/fold';
import {AiResult, extraTerms, mergeAi, overlap, runAi} from '@/components/explore-lab/aiExpand';
import {HierMap, fetchHierarchy} from '@/components/explore-lab/hierarchy';
import {
  Active, CLOUD, Ctx, LINE, Line, LineEval, LineType, META, Result, SIZE_OPTIONS, Status, YEAR_OPTIONS,
  computeResults, countriesOf, evalLine, fmt, hierarchyTerms, isMet, isUnmapped, lineValueText, newLine, participantsBound,
  isGenericTerm, sentenceOf, textActives, unmappedShare, valueLabel,
} from '@/components/explore-lab/sentenceEval';
import VariableGraphModal from '@/components/VariableGraphModal';
import VariablesList from '@/components/VariablesList';
import LoginPrompt from '@/components/LoginPrompt';
import {loadEdaSummaryStats, variableKind} from '@/utils/variableStats';
import {parseAgeRange} from '@/utils/parseAgeRange';

const isoToDmy = (iso?: string | null) => { if (!iso) return ''; const [y, m, d] = iso.split('-'); return y && m && d ? `${d}.${m}.${y}` : iso; };
const SHORTLIST_KEY = 'explore-v5-shortlist';
const STATUS_CLS: Record<Status, string> = {met: 'bg-emerald-500', ai: 'bg-violet-500', partial: 'bg-amber-400', missed: 'bg-base-300'};
const STATUS_WORD: Record<Status, string> = {met: 'matches', ai: 'matches only through iCARE-AI', partial: 'partly', missed: 'no match'};

interface CritCount { met: number; gain: number; aiAdds: Record<string, number>; }

/** The AI terms per sentence line, without the dropped ones ("<line id>|<term>"). */
function lineAiWithout(all: Record<string, string[]>, drop: Set<string>): Record<string, string[]> {
  const out: Record<string, string[]> = {};
  Object.entries(all).forEach(([id, ts]) => { out[id] = ts.filter(t => !drop.has(`${id}|${t}`)); });
  return out;
}

/** The active criteria: the filled sentence lines, or those read from the free text. */
function buildActives(mode: 'criteria' | 'text', lines: Line[], tree: Icd10Tree, ctx: Ctx, parsed: ParseResult, removed: Set<string>,
                      drop: Set<string>, lineAi: Record<string, string[]>): Active[] {
  if (mode === 'text') return textActives(parsed, ctx, removed, drop, []);
  return lines.filter(l => l.values.length).map(l => ({
    id: l.id, short: LINE[l.type].short, text: lineValueText(l, tree), aiTerms: lineAi[l.id] || [], variableBased: !!CLOUD[l.type],
    ev: (c: Cohort) => evalLine(c, l, ctx, lineAi[l.id] || []),
  }));
}

export default function CohortsV5() {
  const {cohortsData, isLoading, userEmail, dataCleanRoom, setDataCleanRoom} = useCohorts();
  // null: not signed in (the cohorts could not be loaded). The criteria stay; the results ask to log in.
  const signedOut = userEmail === null;
  const cohorts: Record<string, Cohort> = useMemo(() => cohortsData || {}, [cohortsData]);
  const all = useMemo(() => Object.values(cohorts), [cohorts]);
  const tree = useMemo(() => buildIcd10Tree(all), [all]);

  const [mode, setMode] = useState<'criteria' | 'text'>('criteria');
  const [lines, setLines] = useState<Line[]>(() => [newLine('icd'), newLine('records')]);
  const [freeText, setFreeText] = useState('');
  const [removed, setRemoved] = useState<Set<string>>(new Set());
  const [rejected, setRejected] = useState<Set<string>>(new Set());
  const [help, setHelp] = useState<Help | null>(null);
  const [adding, setAdding] = useState(false);
  // iCARE-AI's expansion is tried in the background; it applies only once the user asks for it.
  const [aiApplied, setAiApplied] = useState(false);
  const [aiRes, setAiRes] = useState<{criteria: AiResult | null; text: AiResult | null}>({criteria: null, text: null});
  const [aiState, setAiState] = useState<{busy: boolean; error?: string}>({busy: false});
  const [hier, setHier] = useState<HierMap>({});
  const [hierAvailable, setHierAvailable] = useState<boolean | null>(null);
  const [exclusions, setExclusions] = useState<Exclusions>(NO_EXCLUSIONS);
  const [showNone, setShowNone] = useState(false);
  const [overlay, setOverlay] = useState<string | null>(null);
  const [comparing, setComparing] = useState(false);
  const [graph, setGraph] = useState<{cohortId: string; name: string} | null>(null);
  const [detail, setDetail] = useState<{cohortId: string; name: string} | null>(null);
  const [stats, setStats] = useState<Record<string, Set<string> | 'loading'>>({});
  const [shortlist, setShortlist] = useState<string[]>([]);
  const [shortlistLoaded, setShortlistLoaded] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [noDictNotice, setNoDictNotice] = useState<string | null>(null);
  const latestQ = useRef('');

  useEffect(() => { fetchExclusions().then(setExclusions); }, []);
  useEffect(() => {
    try { setShortlist(JSON.parse(localStorage.getItem(SHORTLIST_KEY) || '[]')); } catch { /* ignore */ }
    setShortlistLoaded(true);
  }, []);
  useEffect(() => { if (shortlistLoaded) localStorage.setItem(SHORTLIST_KEY, JSON.stringify(shortlist)); }, [shortlist, shortlistLoaded]);
  useEffect(() => {
    if (!noDictNotice) return;
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') setNoDictNotice(null); };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  }, [noDictNotice]);
  useEffect(() => { if (!toast) return; const t = setTimeout(() => setToast(null), 5000); return () => clearTimeout(t); }, [toast]);

  const parsed = useMemo(() => parseQuery(freeText), [freeText]);

  // iCARE-AI expansion, a moment after the request stops changing.
  const question = mode === 'text' ? freeText.trim() : sentenceOf(lines, tree);
  useEffect(() => {
    latestQ.current = question;
    if (question.length < 8 || aiRes[mode]?.question === question) return;
    const m = mode;
    const t = setTimeout(() => {
      setAiState({busy: true});
      runAi(question)
        .then(r => { if (latestQ.current === question) { setAiRes(prev => ({...prev, [m]: r})); setAiState({busy: false}); } })
        .catch(e => { if (latestQ.current === question) setAiState({busy: false, error: String(e?.message || e)}); });
    }, m === 'text' ? 1400 : 700);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [question, mode]);
  const baseAi = !question ? null : aiRes[mode];
  // Free text: iCARE-AI's answer about the words the reader could not place,
  // asked for with "Ask AI for help with them?", joins the expansion.
  const helpAi = mode === 'text' && help && help.text === freeText ? help.res : null;
  const ai = useMemo(() => (helpAi ? mergeAi(baseAi, helpAi) : baseAi), [baseAi, helpAi]);
  const askHelp = (words: string[]) => {
    const text = freeText;
    setHelp({text, words, busy: true, res: null});
    runAi(`${text}\n\nThe words "${words.join('", "')}" in this request could not be turned into search criteria. Which criteria do they stand for? Give one concept per criterion.`)
      .then(res => setHelp(h => (h && h.text === text ? {...h, busy: false, res} : h)))
      .catch(e => setHelp(h => (h && h.text === text ? {...h, busy: false, error: String(e?.message || e)} : h)));
  };

  // Criteria mode: each AI concept widens the criterion it overlaps most, with
  // neither the criterion's own words nor generic terms (numbers, "age"…).
  // owner: the value of the criterion each term widens (it is shown after it, as "or …").
  const {lineAiAll, aiOwner} = useMemo(() => {
    const out: Record<string, string[]> = {};
    const owner: Record<string, Record<string, string>> = {};
    if (!ai || mode !== 'criteria') return {lineAiAll: out, aiOwner: owner};
    ai.concepts.forEach(con => {
      let best: Line | null = null, score = 0;
      lines.forEach(l => {
        if (!l.values.length || !(CLOUD[l.type] || l.type === 'keyword')) return;
        const s = overlap(con, l.values.map(valueLabel));
        if (s > score) { score = s; best = l; }
      });
      if (best) {
        const b = best as Line;
        const fresh = extraTerms(con, b.values.map(valueLabel)).filter(t => !isGenericTerm(t));
        out[b.id] = Array.from(new Set([...(out[b.id] || []), ...fresh]));
        let value = b.values[0], vs = -1;
        b.values.forEach(v => { const x = overlap(con, [valueLabel(v)]); if (x > vs) { vs = x; value = v; } });
        owner[b.id] = owner[b.id] || {};
        fresh.forEach(t => { if (!(t in owner[b.id])) owner[b.id][t] = value; });
      }
    });
    return {lineAiAll: out, aiOwner: owner};
  }, [ai, lines, mode]);
  const lineAi1 = useMemo(() => lineAiWithout(lineAiAll, rejected), [lineAiAll, rejected]);

  // Concept hierarchy for the terms in play.
  const hierTerms = useMemo(() => hierarchyTerms(mode, lines, parsed, lineAi1, ai && mode === 'text' ? ai.concepts.flatMap(c => c.terms) : []),
    [mode, lines, parsed, lineAi1, ai]);
  useEffect(() => {
    if (hierAvailable === false) return;
    const missing = hierTerms.filter(t => !(t in hier));
    if (!missing.length) return;
    const t = setTimeout(() => {
      fetchHierarchy(missing)
        .then(r => { if (r === null) setHierAvailable(false); else { setHierAvailable(true); setHier(h => ({...h, ...r})); } })
        .catch(() => setHierAvailable(false));
    }, 400);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hierTerms.join('|'), hierAvailable]);

  // exclusions: re-evaluate once the admins' word-cloud settings have loaded
  // (their merges apply to every match, see phrases.ts).
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const ctx: Ctx = useMemo(() => ({tree, ai, hier}), [tree, ai, hier, exclusions]);
  // Free text: the concepts iCARE-AI was asked about explicitly ("Ask AI for help
  // with them?") stay criteria; the background expansion only widens criteria.
  const helpIds = useMemo(() => new Set((helpAi?.concepts || []).map(c => `ai:${c.name.toLowerCase()}`)), [helpAi]);
  const keepExp = useCallback((as: Active[]) => (mode === 'text' ? as.filter(a => a.kind !== 'ai' || helpIds.has(a.id)) : as), [mode, helpIds]);
  // Pass 1: every AI term the user kept.
  const actives1: Active[] = useMemo(() => keepExp(buildActives(mode, lines, tree, ctx, parsed, removed, rejected, lineAi1)),
    [mode, lines, tree, ctx, parsed, removed, rejected, lineAi1, keepExp]);
  const results1 = useMemo(() => computeResults(all, actives1), [all, actives1]);
  // AI terms that would change no result are not used at all: a term counts when
  // it makes some cohort meet its criterion (for a criterion only iCARE-AI
  // found, when it finds something in some cohort).
  const ineffective = useMemo(() => {
    const out = new Set<string>();
    actives1.forEach(a => (a.aiTerms || []).forEach(t => {
      const n = a.kind === 'ai'
        ? results1.filter(r => r.evals[a.id].vars.some(v => v.phrase === t) || r.evals[a.id].meta.some(m => m.term === t)).length
        : results1.filter(r => r.evals[a.id].status === 'ai' && r.evals[a.id].vars.some(v => v.ai && v.phrase === t)).length;
      if (!n) out.add(`${a.id}|${t}`);
    }));
    return out;
  }, [actives1, results1]);
  const dropped = useMemo(() => new Set([...Array.from(rejected), ...Array.from(ineffective)]), [rejected, ineffective]);
  const lineAi = useMemo(() => (ineffective.size ? lineAiWithout(lineAiAll, dropped) : lineAi1), [ineffective, lineAiAll, dropped, lineAi1]);
  // Pass 2: without them.
  const activesExp: Active[] = useMemo(() => (ineffective.size ? keepExp(buildActives(mode, lines, tree, ctx, parsed, removed, dropped, lineAi)) : actives1),
    [ineffective, mode, lines, tree, ctx, parsed, removed, dropped, lineAi, actives1, keepExp]);
  const resultsExp = useMemo(() => (activesExp === actives1 ? results1 : computeResults(all, activesExp)), [all, activesExp, actives1, results1]);
  // Without the expansion (only what the user asked iCARE-AI about explicitly).
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const ctxBase: Ctx = useMemo(() => ({tree, ai: helpAi, hier}), [tree, helpAi, hier, exclusions]);
  const activesBase: Active[] = useMemo(() => buildActives(mode, lines, tree, ctxBase, parsed, removed, rejected, {}), [mode, lines, tree, ctxBase, parsed, removed, rejected]);
  const resultsBase = useMemo(() => computeResults(all, activesBase), [all, activesBase]);
  // What the expansion would add: cohorts meeting every criterion, and cohorts meeting more of them.
  const expansion = useMemo(() => {
    const metOf = (rs: Result[]) => new Map(rs.map(r => [r.c.cohort_id, Object.values(r.evals).filter(e => isMet(e.status)).length]));
    const before = metOf(resultsBase), after = metOf(resultsExp);
    const full = (rs: Result[]) => rs.filter(r => r.band === 'full').length;
    const moreFull = full(resultsExp) - full(resultsBase);
    const moreMet = Array.from(after.entries()).filter(([id, n]) => n > (before.get(id) ?? 0)).length;
    // Per criterion, each related term with the cohorts that meet it only through that term.
    const terms = activesExp.filter(a => (a.aiTerms || []).length).map(a => ({
      text: a.text,
      terms: a.aiTerms || [],
      adds: Object.fromEntries((a.aiTerms || []).map(t => [t, resultsExp.filter(r => r.evals[a.id].status === 'ai' && r.evals[a.id].vars.some(v => v.ai && v.phrase === t)).length])),
    }));
    // Cohorts that meet a criterion only through iCARE-AI's catalogue search (no related term).
    const bySearch = activesExp.reduce((n, a) => n + resultsExp.filter(r => r.evals[a.id].status === 'ai' && !r.evals[a.id].vars.some(v => v.ai && (a.aiTerms || []).includes(v.phrase))).length, 0);
    return {moreFull, moreMet, useful: !!baseAi && activesBase.length > 0 && (moreFull > 0 || moreMet > 0), terms, bySearch};
  }, [resultsBase, resultsExp, activesExp, activesBase, baseAi]);
  // The terms iCARE-AI proposed, per criterion, before those that change nothing were left out.
  const tried = useMemo(() => actives1.filter(a => (a.aiTerms || []).length).map(a => `${a.text}: ${(a.aiTerms || []).join(', ')}`), [actives1]);
  const applied = aiApplied && expansion.useful;
  const actives = applied ? activesExp : activesBase;
  const results = applied ? resultsExp : resultsBase;
  const userRejected = (id: string) => (lineAiAll[id] || []).filter(t => rejected.has(`${id}|${t}`)).length;

  const fullCount = results.filter(r => r.band === 'full').length;
  const critCounts = useMemo(() => {
    const per: Record<string, CritCount> = {};
    actives.forEach(a => {
      const othersOk = results.filter(r => actives.every(b => b.id === a.id || isMet(r.evals[b.id].status))).length;
      const aiAdds: Record<string, number> = {};
      (a.aiTerms || []).forEach(t => { aiAdds[t] = results.filter(r => r.evals[a.id].status === 'ai' && r.evals[a.id].vars.some(v => v.ai && v.phrase === t)).length; });
      per[a.id] = {met: results.filter(r => isMet(r.evals[a.id].status)).length, gain: othersOk - fullCount, aiAdds};
    });
    return per;
  }, [results, actives, fullCount]);
  // Cohorts meeting every criterion but the given one (for the word-cloud counts).
  const poolWithout = (id: string): Set<string> | null =>
    actives.some(a => a.id !== id) ? new Set(results.filter(r => actives.every(b => b.id === id || isMet(r.evals[b.id].status))).map(r => r.c.cohort_id)) : null;

  // Animate the cards to their new places when the criteria change.
  const change = (fn: () => void) => {
    const reduce = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    const doc = document as any;
    if (!reduce && doc.startViewTransition) doc.startViewTransition(() => flushSync(fn));
    else fn();
  };
  const setLine = (l: Line) => change(() => setLines(ls => ls.map(x => (x.id === l.id ? l : x))));
  const removeLine = (id: string) => change(() => setLines(ls => ls.filter(x => x.id !== id)));
  const reject = (activeId: string, term: string) => change(() => setRejected(s => new Set(s).add(`${activeId}|${term}`)));
  const restoreTerms = (activeId: string) => change(() => setRejected(s => new Set(Array.from(s).filter(k => !k.startsWith(`${activeId}|`)))));

  // Which matched variables have summary statistics (and a chart).
  useEffect(() => {
    results.forEach(r => {
      const id = r.c.cohort_id;
      const needed = shortlist.includes(id) || (actives.length && r.band !== 'none' && Object.values(r.evals).some(e => e.vars.length));
      if (!needed || !r.c.eda_version || stats[id]) return;
      setStats(s => ({...s, [id]: 'loading'}));
      loadEdaSummaryStats(id).then(m => setStats(s => ({...s, [id]: new Set(Object.keys(m))})));
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [results, shortlist]);

  const hasStats = (cohortId: string, name: string) => { const s = stats[cohortId]; return s instanceof Set && s.has(name.toLowerCase().trim()); };
  const openVar = (cohortId: string, name: string) => (hasStats(cohortId, name) ? setGraph({cohortId, name}) : setDetail({cohortId, name}));
  // Both modes: criteria lines keep their kinds but lose their values; the
  // description, removed chips, AI term choices and leftover help are reset.
  const clearCriteria = () => change(() => {
    if (mode === 'criteria') setLines(ls => ls.map(l => ({...l, values: [], mode: 'any'})));
    else { setFreeText(''); setRemoved(new Set()); setHelp(null); }
    setRejected(new Set());
  });
  const togglePin = (id: string) => setShortlist(s => (s.includes(id) ? s.filter(x => x !== id) : [...s, id]));

  const createDcr = () => {
    const dcr = {...(dataCleanRoom?.cohorts || {})};
    let nCohorts = 0;
    const skipped: string[] = [];
    shortlist.forEach(id => {
      const r = results.find(x => x.c.cohort_id === id);
      if (!r || !Object.keys(r.c.variables || {}).length) { skipped.push(id); return; }
      const names = new Set<string>(dcr[id] || []);
      const matched = Object.values(r.evals).flatMap(e => e.vars.map(v => v.name));
      (matched.length ? matched : Object.keys(r.c.variables)).forEach(n => names.add(n));
      dcr[id] = Array.from(names); nCohorts++;
    });
    const updated = {...dataCleanRoom, cohorts: dcr};
    setDataCleanRoom(updated);
    sessionStorage.setItem('dataCleanRoom', JSON.stringify(updated));
    if (skipped.length) setToast(`Not added, no data dictionary: ${skipped.join(', ')}.`);
    // The wizard lives in the navigation bar; its button opens it with the
    // cohorts just added (after this render, so it sees them).
    if (nCohorts) setTimeout(() => document.getElementById('dcr-button')?.click(), 0);
  };

  const byBand = (b: Result['band']) => results.filter(r => r.band === b);
  // The cohorts that miss one criterion, by the criterion they miss.
  const missOne = actives.map(a => [a, results.filter(r => r.band === 'near' && r.missing[0] === a.id).length] as const).filter(([, n]) => n > 0);
  // Each kind of criterion once: a line takes several values, joined by "or" or "and".
  const unusedTypes = (Object.keys(LINE) as LineType[]).filter(t => !lines.some(l => l.type === t));
  const overlayResult = overlay ? results.find(r => r.c.cohort_id === overlay) : null;
  const cardProps = (r: Result) => ({
    r, actives, stats: stats[r.c.cohort_id], hasStats: (name: string) => hasStats(r.c.cohort_id, name), pinned: shortlist.includes(r.c.cohort_id),
    // A cohort without a data dictionary has no variables to analyse: it can be
    // found, but not put in the basket (taking one out still works).
    onPin: () => (!shortlist.includes(r.c.cohort_id) && !Object.keys(r.c.variables || {}).length ? setNoDictNotice(r.c.cohort_id) : togglePin(r.c.cohort_id)),
    onOpen: () => setOverlay(r.c.cohort_id),
    onVar: (name: string) => openVar(r.c.cohort_id, name), onChart: (name: string) => setGraph({cohortId: r.c.cohort_id, name}),
  });

  return (
    <main className="lab5 min-h-screen bg-base-200">
      <Head><title>Explore cohorts</title></Head>

      <section className="max-w-[110rem] mx-auto px-6 pt-8 pb-6" aria-label="Search">
        <div className="flex flex-col-reverse lg:flex-row gap-6 items-start">
          <div className="flex-1 flex justify-center min-w-0 w-full">
            <div className="w-fit max-w-full min-w-[min(42rem,100%)]">
              {mode === 'criteria' ? (
                <>
                  <div className="lab5-sentence flex flex-col gap-1">
                    {lines.map((l, i) => (
                      <div key={l.id} className="flex items-start gap-4">
                        <div className="lab5-gutter pt-1">
                          <button type="button" className="lab5-minus" aria-label={`Remove the criterion “${i === 0 ? LINE[l.type].first : LINE[l.type].next}”`} title="Remove this criterion" onClick={() => removeLine(l.id)}>
                            <Minus size={20} />
                          </button>
                        </div>
                        <SentenceLine line={l} first={i === 0} cohorts={cohorts} tree={tree} exclusions={exclusions} onChange={setLine}
                                      count={critCounts[l.id]} nCohorts={all.length} hasOthers={actives.some(a => a.id !== l.id)}
                                      aiTerms={applied ? lineAi[l.id] || [] : []} aiOwner={aiOwner[l.id] || {}} rejectedCount={applied ? userRejected(l.id) : 0}
                                      onReject={t => reject(l.id, t)} onRestore={() => restoreTerms(l.id)} pool={() => poolWithout(l.id)} />
                      </div>
                    ))}
                    {lines.length === 0 && <div className="flex items-center gap-4"><div className="lab5-gutter" /><span className="opacity-60">I am looking for a study…</span></div>}
                  </div>
                  {unusedTypes.length > 0 && <div className="relative mt-3 flex items-center gap-4">
                    <div className="lab5-gutter">
                      <button type="button" className="lab5-plus" aria-label="Add a criterion" aria-expanded={adding && unusedTypes.length > 0} onClick={() => setAdding(!adding)}><Plus size={26} /></button>
                    </div>
                    <span className="text-sm opacity-60">{adding ? 'Choose the kind of criterion to add' : 'Add a criterion'}</span>
                    {adding && (
                      <Popover onClose={() => setAdding(false)} className="top-14 left-0 w-80">
                        <ul className="menu menu-sm p-1">
                          {unusedTypes.map(t => (
                            <li key={t}>
                              <button type="button" onClick={() => { change(() => setLines(ls => [...ls, newLine(t)])); setAdding(false); }}>
                                <span className="font-medium">{LINE[t].menu}</span>
                                <span className="opacity-50 text-xs ml-auto">…{lines.length ? LINE[t].next : LINE[t].first}</span>
                              </button>
                            </li>
                          ))}
                        </ul>
                      </Popover>
                    )}
                  </div>}
                </>
              ) : (
                <FreeText text={freeText} setText={setFreeText} parsed={parsed} actives={actives} counts={critCounts} nCohorts={all.length}
                          onRemove={id => change(() => setRemoved(prev => new Set(prev).add(id)))}
                          onRestore={() => setRemoved(new Set())} removedCount={removed.size}
                          help={help && help.text === freeText ? help : null} onAskHelp={askHelp}
                          onReject={reject} />
              )}

              <AiExpansion busy={aiState.busy} error={aiState.error} hasCriteria={!signedOut && activesBase.length > 0} hasAnswer={!!baseAi}
                           expansion={expansion} tried={tried} applied={applied} onApply={() => change(() => setAiApplied(true))} onUndo={() => change(() => setAiApplied(false))} />
              {hierAvailable === false && <p className="mt-1 opacity-50 text-xs">Concept-hierarchy matching is unavailable on this server.</p>}
            </div>
          </div>

          <div className="lab5-switch" role="radiogroup" aria-label="How to describe the cohorts">
            <button type="button" role="radio" aria-checked={mode === 'text'} onClick={() => change(() => setMode('text'))}><Edit3 size={20} /> Free text description</button>
            <button type="button" role="radio" aria-checked={mode === 'criteria'} onClick={() => change(() => setMode('criteria'))}><List size={20} /> Criteria selection</button>
          </div>
        </div>
      </section>

      {(mode === 'criteria' ? actives.length > 0 : freeText.trim() !== '') && (
        <div className="flex justify-center px-6 pb-6">
          <button type="button" className="btn btn-outline btn-error btn-wide gap-2 bg-base-100" onClick={clearCriteria}>
            <X size={18} /> Clear criteria
          </button>
        </div>
      )}

      {/* Results */}
      {signedOut ? <LoginPrompt /> : (
      <section className="max-w-[110rem] mx-auto px-6 pb-32">
        <div className="mb-2 text-sm" aria-live="polite">
          {isLoading && !all.length ? (
            <div className="flex flex-col items-center justify-center gap-3 py-20 opacity-70" role="status">
              <span className="loading loading-spinner loading-lg text-primary" aria-hidden />
              <span className="text-base">Loading cohorts…</span>
            </div>
          ) : actives.length === 0 ? (
            <span><b>{all.length}</b> cohorts. {mode === 'criteria' ? 'Fill in a criterion above to narrow them down.' : 'Describe what you need above to narrow them down.'}</span>
          ) : (
            <span>
              <b>{fullCount}</b> {fullCount === 1 ? 'cohort meets' : 'cohorts meet'} every criterion, <b>{byBand('near').length}</b> miss one
              {missOne.length > 0 && <>{' '}({missOne.map(([a, n], i) => <React.Fragment key={a.id}>{i > 0 && ', '}<b>{n}</b> miss <span title={`${a.short}: ${a.text}`}>“{a.text}”</span></React.Fragment>)})</>}
              , <b>{byBand('some').length}</b> meet some.
            </span>
          )}
        </div>

        {actives.length === 0 ? (
          <div className="lab5-grid mt-4">{results.map(r => <CohortCard key={r.c.cohort_id} {...cardProps(r)} />)}</div>
        ) : (
          <>
            <BandSection title="Meet every criterion" rows={byBand('full')} empty="No cohort meets every criterion. The cohorts below miss one or more; each card names what is missing." render={r => <CohortCard key={r.c.cohort_id} {...cardProps(r)} />} />
            <BandSection title="Miss one criterion" hint="the missing criterion is named on each card" rows={byBand('near')} render={r => <CohortCard key={r.c.cohort_id} {...cardProps(r)} />} />
            <BandSection title="Meet some criteria" rows={byBand('some')} render={r => <CohortCard key={r.c.cohort_id} {...cardProps(r)} />} />
            {byBand('none').length > 0 && (
              <div className="mt-8">
                <button type="button" className="text-sm link link-hover opacity-70" onClick={() => setShowNone(!showNone)}>
                  {showNone ? 'Hide' : 'Show'} the {byBand('none').length} cohorts that meet no criterion
                </button>
                {showNone && <div className="lab5-grid mt-4 opacity-60">{byBand('none').map(r => <CohortCard key={r.c.cohort_id} {...cardProps(r)} />)}</div>}
              </div>
            )}
          </>
        )}
      </section>
      )}

      {shortlist.length > 0 && !signedOut && (
        <ShortlistTray ids={shortlist} onRemove={togglePin} onClear={() => setShortlist([])} onCompare={() => setComparing(true)} onDcr={createDcr} />
      )}
      {noDictNotice && (
        <div className="modal modal-open" role="alertdialog" aria-modal="true" aria-labelledby="nodict-title" onClick={() => setNoDictNotice(null)}>
          <div className="modal-box max-w-md" onClick={e => e.stopPropagation()}>
            <h3 id="nodict-title" className="font-semibold text-lg flex items-center gap-2"><ShoppingCart size={18} /> {noDictNotice} can’t be added yet</h3>
            <p className="mt-3 text-sm leading-relaxed">
              The owners of this study have not uploaded its data dictionary, so there are no variables to analyse and it cannot currently be added to an analysis.
              You can still open the study to read its description and contacts.
            </p>
            <div className="modal-action">
              <button type="button" className="btn btn-ghost" onClick={() => { setOverlay(noDictNotice); setNoDictNotice(null); }}>Open the study</button>
              <button type="button" className="btn btn-primary" autoFocus onClick={() => setNoDictNotice(null)}>OK</button>
            </div>
          </div>
        </div>
      )}
      {toast && <div className="toast toast-center toast-top z-50"><div className="alert alert-success text-sm max-w-xl">{toast}</div></div>}

      {comparing && (
        <CompareView rows={shortlist.map(id => results.find(r => r.c.cohort_id === id)).filter(Boolean) as Result[]} actives={actives}
                     hasStats={hasStats} onVar={openVar} onClose={() => setComparing(false)} onOpen={id => { setComparing(false); setOverlay(id); }} onRemove={togglePin} />
      )}
      {overlayResult && <StudyOverlay r={overlayResult} actives={actives} onClose={() => setOverlay(null)} onVar={name => openVar(overlayResult.c.cohort_id, name)} hasStats={name => hasStats(overlayResult.c.cohort_id, name)} />}
      {graph && (
        <VariableGraphModal isOpen cohortId={graph.cohortId} variableName={graph.name}
                            variableLabel={cohorts[graph.cohortId]?.variables?.[graph.name]?.var_label}
                            omopId={cohorts[graph.cohortId]?.variables?.[graph.name]?.omop_id}
                            conceptCode={cohorts[graph.cohortId]?.variables?.[graph.name]?.concept_code}
                            onClose={() => setGraph(null)} />
      )}
      {detail && cohorts[detail.cohortId]?.variables?.[detail.name] && (
        <VariableDetail cohortId={detail.cohortId} name={detail.name} v={cohorts[detail.cohortId].variables[detail.name]} onClose={() => setDetail(null)} />
      )}

      <style jsx global>{`
        .lab5 {
          --hl-design: #e5dcff; --hl-size: #ffe39b; --hl-period: #cbe6ff; --hl-morbidity: #ffd0da; --hl-variable: #bdeed6;
          --hl-age: #ffd9bd; --hl-country: #d9e1ff; --hl-text: #e6e6e6; --hl-resource: #c9eff2; --hl-ai: #a78bfa;
        }
        html[data-theme='dark'] .lab5 {
          --hl-design: rgba(160,130,255,.32); --hl-size: rgba(255,200,60,.30); --hl-period: rgba(90,170,255,.30); --hl-morbidity: rgba(255,110,140,.30);
          --hl-variable: rgba(60,210,150,.28); --hl-age: rgba(255,150,80,.30); --hl-country: rgba(120,140,255,.30); --hl-text: rgba(200,200,200,.22); --hl-resource: rgba(70,200,210,.28); --hl-ai: rgba(167,139,250,.7);
        }
        .lab5-sentence { font-size: clamp(1.25rem, 2.4vw, 1.85rem); line-height: 1.6; font-weight: 300; letter-spacing: -0.01em; }
        .lab5-line { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0 .4em; }
        .lab5-blank { font-weight: 500; color: oklch(var(--p)); border-bottom: 2px solid currentColor; padding: 0 .1em; text-align: left; }
        .lab5-blank[data-empty='1'] { color: inherit; opacity: .45; border-bottom-style: dashed; font-weight: 300; }
        .lab5-blank:hover { opacity: 1; }
        .lab5-conj { font-weight: 400; opacity: .75; border-bottom: 1px dotted currentColor; line-height: 1.2; }
        .lab5-conj:hover { opacity: 1; color: oklch(var(--p)); }
        .lab5-or { font-weight: 300; opacity: .6; }
        .lab5-aiterm { position: relative; font-weight: 500; color: #7c3aed; border-bottom: 2px dotted currentColor; padding: 0 .1em; cursor: help; }
        html[data-theme='dark'] .lab5-aiterm { color: #c4b5fd; }
        .lab5-aix { position: absolute; top: -.55em; right: -.7em; width: 1.1rem; height: 1.1rem; border-radius: 999px; display: grid; place-items: center;
          background: oklch(var(--b1)); color: oklch(var(--bc)); box-shadow: 0 1px 3px rgba(0,0,0,.2); opacity: 0; transition: opacity .15s; cursor: pointer; }
        .lab5-aiterm:hover .lab5-aix, .lab5-aix:focus-visible { opacity: 1; }
        .lab5-stack { display: grid; grid-template-columns: auto 1fr; column-gap: .4em; align-items: baseline; }
        .lab5 button:focus-visible, .lab5-card:focus-visible { outline: 2px solid oklch(var(--p)); outline-offset: 3px; }
        .lab5-gutter { width: 52px; flex-shrink: 0; display: flex; justify-content: center; }
        .lab5-plus { width: 52px; height: 52px; border-radius: 999px; display: grid; place-items: center; background: oklch(var(--p)); color: oklch(var(--pc)); box-shadow: 0 2px 8px rgba(0,0,0,.15); }
        .lab5-plus:hover { transform: scale(1.04); }
        .lab5-minus { width: 40px; height: 40px; border-radius: 999px; display: grid; place-items: center; background: oklch(var(--b3)); color: oklch(var(--bc)); box-shadow: 0 1px 4px rgba(0,0,0,.12); transition: background .15s, color .15s; }
        .lab5-minus:hover { background: oklch(var(--er)); color: oklch(var(--erc)); }
        .lab5-switch { display: flex; flex-direction: column; gap: 6px; padding: 6px; border-radius: 18px; background: oklch(var(--b1)); box-shadow: 0 1px 6px rgba(0,0,0,.08); flex-shrink: 0; }
        .lab5-switch button { display: flex; align-items: center; gap: 10px; padding: 14px 20px; border-radius: 13px; font-size: 1.05rem; font-weight: 500; white-space: nowrap; }
        .lab5-switch button[aria-checked='true'] { background: oklch(var(--p)); color: oklch(var(--pc)); }
        .lab5-switch button[aria-checked='false'] { opacity: .7; }
        .lab5-switch button[aria-checked='false']:hover { opacity: 1; background: oklch(var(--b2)); }
        @media (max-width: 1023px) { .lab5-switch { flex-direction: row; align-self: center; } .lab5-switch button { padding: 10px 14px; font-size: .95rem; } }
        .lab5-grid { display: grid; gap: 1.25rem; grid-template-columns: repeat(auto-fill, minmax(min(100%, 27rem), 1fr)); }
        .lab5-composer { position: relative; border-bottom: 2px solid oklch(var(--bc) / .8); padding-bottom: 6px; }
        .lab5-type { font-size: clamp(1.2rem, 2vw, 1.6rem); line-height: 1.5; font-family: inherit; letter-spacing: -0.01em; white-space: pre-wrap; overflow-wrap: break-word; padding: 0; margin: 0; }
        .lab5-mirror { min-height: 4.5em; color: transparent; }
        .lab5-input { position: absolute; inset: 0 0 6px 0; width: 100%; height: calc(100% - 6px); resize: none; background: transparent; border: 0; outline: none; overflow: hidden; caret-color: oklch(var(--p)); }
        .lab5-input::placeholder { opacity: .45; }
        ::view-transition-group(*) { animation-duration: .35s; }
      `}</style>
    </main>
  );
}

// ---------------------------------------------------------- shared bits

interface Expansion { moreFull: number; moreMet: number; useful: boolean; terms: {text: string; terms: string[]; adds: Record<string, number>}[]; bySearch: number; }

/** iCARE-AI's query expansion, tried in the background: a button when it would
 * find more cohorts (with what it adds), a quiet line when it would not (the
 * terms it tried on hover), and, once applied, what it changed and Undo. */
function AiExpansion({busy, error, hasCriteria, hasAnswer, expansion, tried, applied, onApply, onUndo}: {
  busy: boolean; error?: string; hasCriteria: boolean; hasAnswer: boolean; expansion: Expansion; tried: string[]; applied: boolean; onApply: () => void; onUndo: () => void;
}) {
  if (!hasCriteria) return null;
  const {moreFull, moreMet, terms} = expansion;
  const gain = moreFull > 0 ? `${moreFull} more cohort${moreFull === 1 ? '' : 's'} meet${moreFull === 1 ? 's' : ''} every criterion`
    : `${moreMet} cohort${moreMet === 1 ? '' : 's'} meet${moreMet === 1 ? 's' : ''} more of your criteria`;
  // The hover: how the expansion works, term by term.
  const how = [
    'iCARE-AI would widen your criteria with these related terms (synonyms, narrower and related concepts), matched against variable labels, concepts and the concepts above them:',
    ...terms.map(t => `• ${t.text}: ${t.terms.map(x => `${x} (${t.adds[x] ? `adds ${t.adds[x]} cohort${t.adds[x] === 1 ? '' : 's'}` : 'finds more variables'})`).join(', ')}`),
    ...(expansion.bySearch ? [`• Its search of the variable catalogue (incl. variables sharing a standard code): ${expansion.bySearch} more criterion match${expansion.bySearch === 1 ? '' : 'es'}`] : []),
  ].join('\n');
  const details = terms.length
    ? terms.map(t => <span key={t.text} className="mr-3"><span className="opacity-70">{t.text}</span> + {t.terms.join(', ')}</span>)
    : <span>variables iCARE-AI&apos;s catalogue search finds for your criteria</span>;
  if (applied) {
    return (
      <div className="mt-4 text-sm" aria-live="polite">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-violet-700 dark:text-violet-300 font-medium cursor-help" title={how.replace('would widen', 'widens')}>✦ Criteria expanded by iCARE-AI: {gain}.</span>
          <button type="button" className="btn btn-xs btn-ghost border-base-300" onClick={onUndo}>Undo</button>
        </div>
        <div className="text-xs opacity-70 mt-0.5">Its terms are shown in your criteria (✦, hover them for what each adds; × removes one). What only the expansion finds is marked ✦.</div>
      </div>
    );
  }
  if (busy) return <p className="mt-4 text-xs opacity-50" aria-live="polite">✦ Checking whether iCARE-AI can widen your criteria…</p>;
  if (error) return <p className="mt-4 text-xs opacity-50" title={error}>✦ iCARE-AI could not be reached, so no expansion was tried.</p>;
  if (!hasAnswer) return null;
  if (expansion.useful) {
    return (
      <div className="mt-4" aria-live="polite">
        <button type="button" title={how} className="btn btn-sm gap-2 border-violet-300 bg-violet-50 text-violet-800 hover:bg-violet-100 hover:border-violet-400 dark:bg-violet-950 dark:text-violet-200 dark:border-violet-700" onClick={onApply}>
          ✦ Use AI to expand the criteria ({gain})
        </button>
        <div className="text-xs opacity-60 mt-1 max-w-2xl">It would add {details}</div>
      </div>
    );
  }
  return (
    <p className="mt-4 text-xs opacity-45 w-fit cursor-help" aria-live="polite"
       title={tried.length ? `iCARE-AI tried these related terms; none finds more cohorts:\n${tried.join('\n')}` : 'iCARE-AI proposed no related terms beyond your criteria, and its catalogue search found nothing more.'}>
      No useful AI expansion found
    </p>
  );
}

/** iCARE-AI's related terms for one criterion: each with the cohorts it adds, removable. */
function AiTerms({terms, adds, onReject, rejectedCount, onRestore, className = ''}: {
  terms: string[]; adds?: Record<string, number>; onReject: (t: string) => void; rejectedCount?: number; onRestore?: () => void; className?: string;
}) {
  if (!terms.length && !rejectedCount) return null;
  return (
    <div className={`flex flex-wrap items-center gap-1 text-xs ${className}`}>
      <span className="text-violet-600 dark:text-violet-400 font-medium" title="Related terms iCARE-AI added. What only they find is marked ✦ and counted apart.">✦ iCARE-AI also looks for</span>
      {terms.map(t => (
        <span key={t} className="inline-flex items-center gap-1 rounded-full border border-violet-300 dark:border-violet-700 pl-2 pr-0.5" title={`${adds?.[t] ?? 0} cohort${adds?.[t] === 1 ? ' meets' : 's meet'} this criterion only through “${t}”`}>
          {t}<span className="opacity-60 tabular-nums">adds {adds?.[t] ?? 0} cohort{adds?.[t] === 1 ? '' : 's'}</span>
          <button type="button" className="btn btn-ghost btn-xs btn-circle min-h-0 h-4 w-4" aria-label={`Stop looking for ${t}`} onClick={() => onReject(t)}><X size={10} /></button>
        </span>
      ))}
      {!!rejectedCount && onRestore && <button type="button" className="link link-hover opacity-60" onClick={onRestore}>restore {rejectedCount} removed</button>}
    </div>
  );
}

/** "12 of 62 cohorts meet it · removing it would add 3 full matches". */
function CountLine({count, nCohorts, hasOthers}: {count?: CritCount; nCohorts: number; hasOthers: boolean}) {
  if (!count) return null;
  return (
    <span className="text-xs opacity-60 tabular-nums">
      {count.met} of {nCohorts} cohorts meet it
      {hasOthers && (count.gain > 0
        ? <> · <span className="text-amber-700 dark:text-amber-400 opacity-100 font-medium" title="Cohorts that meet every other criterion but not this one">removing it would add {count.gain} full match{count.gain === 1 ? '' : 'es'}</span></>
        : <> · removing it would not add full matches</>)}
    </span>
  );
}

function BandSection({title, hint, rows, empty, render}: {title: string; hint?: string; rows: Result[]; empty?: string; render: (r: Result) => React.ReactNode}) {
  if (!rows.length && !empty) return null;
  return (
    <div className="mt-6">
      <h2 className="text-sm font-semibold mb-3">{title} <span className="font-normal opacity-60">· {rows.length}{hint ? ` · ${hint}` : ''}</span></h2>
      {rows.length ? <div className="lab5-grid">{rows.map(render)}</div> : <p className="text-sm opacity-60">{empty}</p>}
    </div>
  );
}

// --------------------------------------------------------- free text mode

const HL: Record<string, string> = {
  design: 'var(--hl-design)', size: 'var(--hl-size)', period: 'var(--hl-period)', morbidity: 'var(--hl-morbidity)', variable: 'var(--hl-variable)',
  age: 'var(--hl-age)', country: 'var(--hl-country)', text: 'var(--hl-text)', resource: 'var(--hl-resource)', ai: 'var(--hl-ai)',
};

interface Help { text: string; words: string[]; busy: boolean; res: AiResult | null; error?: string; }

/** The words of the description the reader could not turn into criteria, and
 * the offer to ask iCARE-AI about them. Its answer becomes criteria (dashed ✦
 * chips above) or widens existing ones, unless it would change no result. */
function Leftovers({words, help, actives, onAskHelp}: {words: string[]; help: Help | null; actives: Active[]; onAskHelp: (words: string[]) => void}) {
  const concepts = help?.res?.concepts || [];
  const said = concepts.flatMap(c => [c.name, ...c.terms]).join(' ').toLowerCase();
  const pending = help?.res ? words.filter(w => !said.includes(w.toLowerCase())) : words;
  const used = concepts.filter(c => actives.some(a => a.text === c.name || (a.aiTerms || []).some(t => c.terms.includes(t))));
  return (
    <div className="rounded-xl border border-dashed border-base-content/25 px-4 py-3 text-sm flex flex-col gap-2">
      {pending.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span>{help?.res ? 'iCARE-AI could not place these terms either:' : 'The following terms could not be translated into criteria:'}</span>
          {pending.map(w => <span key={w} className="badge badge-ghost">{w}</span>)}
        </div>
      )}
      {!help && (
        <button type="button" className="btn btn-sm btn-outline btn-primary w-fit gap-1" onClick={() => onAskHelp(words)}>✦ Ask AI for help with them?</button>
      )}
      {help?.busy && <span className="opacity-70">✦ iCARE-AI is looking at {help.words.length === 1 ? 'it' : 'them'}…</span>}
      {help?.error && (
        <span className="text-error">iCARE-AI is unavailable: {help.error} <button type="button" className="link ml-1" onClick={() => onAskHelp(words)}>Try again</button></span>
      )}
      {help?.res && (
        <span className="opacity-80">
          {used.length
            ? <>✦ iCARE-AI read {help.words.length === 1 ? 'it' : 'them'} as {used.map(c => `“${c.name}”`).join(', ')}, now among the criteria above.</>
            : concepts.length
              ? <>✦ iCARE-AI read {help.words.length === 1 ? 'it' : 'them'} as {concepts.map(c => `“${c.name}”`).join(', ')}, but that changes no result, so no criterion was added.</>
              : <>✦ iCARE-AI found no criterion in {help.words.length === 1 ? 'it' : 'them'}.</>}
        </span>
      )}
    </div>
  );
}

function FreeText({text, setText, parsed, actives, counts, nCohorts, onRemove, onRestore, removedCount, help, onAskHelp, onReject}: {
  text: string; setText: (t: string) => void; parsed: ParseResult; actives: Active[]; counts: Record<string, CritCount>; nCohorts: number;
  onRemove: (id: string) => void; onRestore: () => void; removedCount: number; help: Help | null; onAskHelp: (words: string[]) => void; onReject: (id: string, t: string) => void;
}) {
  // Focus the box once the mode-switch transition has run (autoFocus is lost in it).
  const box = useRef<HTMLTextAreaElement>(null);
  useEffect(() => { const t = setTimeout(() => box.current?.focus(), 400); return () => clearTimeout(t); }, []);
  const marks = useMemo(() => {
    const out: React.ReactNode[] = [];
    let i = 0;
    parsed.spans.forEach((s, k) => {
      if (s.start < i) return;
      if (s.start > i) out.push(text.slice(i, s.start));
      out.push(<mark key={k} style={{background: HL[s.kind], color: 'transparent', borderRadius: 4}}>{text.slice(s.start, s.end)}</mark>);
      i = s.end;
    });
    out.push(text.slice(i) + '​');
    return out;
  }, [parsed, text]);
  return (
    <div className="flex flex-col gap-3 max-w-[48rem]">
      <div className="text-lg opacity-70">Describe the cohorts you need</div>
      <div className="lab5-composer">
        <div aria-hidden className="lab5-type lab5-mirror">{marks}</div>
        <textarea ref={box} className="lab5-type lab5-input" value={text} spellCheck={false} aria-label="Describe the cohorts you need"
                  placeholder="e.g. heart-failure trials with more than 1000 patients, NT-proBNP at baseline and follow-up, on beta blockers"
                  onChange={e => setText(e.target.value)} />
      </div>
      {!text && (
        <div className="flex flex-col gap-1 text-sm">
          <span className="opacity-60">Start from an example</span>
          {EXAMPLE_QUERIES.map(q => <button key={q} type="button" className="text-left link link-hover text-primary" onClick={() => setText(q)}>{q}</button>)}
        </div>
      )}
      {actives.length > 0 && (
        <div className="flex flex-col gap-2" aria-label="Criteria read from your description">
          {actives.map(a => (
            <div key={a.id} className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <span className="inline-flex items-center gap-1.5 text-sm rounded-lg pl-2.5 pr-1 py-0.5"
                    style={{background: a.kind === 'ai' ? 'transparent' : HL[a.kind || 'text'], border: a.kind === 'ai' ? '1.5px dashed var(--hl-ai)' : '1.5px solid transparent'}}>
                <span className="text-xs opacity-60">{a.kind === 'ai' ? '✦ iCARE-AI' : a.short}</span>
                <span>{a.text}</span>
                <button type="button" className="btn btn-ghost btn-xs btn-circle min-h-0 h-5 w-5" aria-label={`Remove the criterion ${a.text}`} onClick={() => onRemove(a.id)}><X size={12} /></button>
              </span>
              <CountLine count={counts[a.id]} nCohorts={nCohorts} hasOthers={actives.length > 1} />
              {a.kind !== 'ai' && <AiTerms terms={a.aiTerms || []} adds={counts[a.id]?.aiAdds} onReject={t => onReject(a.id, t)} />}
              {a.kind === 'ai' && a.aiTerms && <span className="text-xs opacity-60">looks for {a.aiTerms.join(', ')}</span>}
            </div>
          ))}
          {removedCount > 0 && <button type="button" className="text-xs link link-hover opacity-60 w-fit" onClick={onRestore}>Restore removed criteria</button>}
        </div>
      )}
      {text && parsed.leftovers.length > 0 && <Leftovers words={parsed.leftovers.slice(0, 10)} help={help} actives={actives} onAskHelp={onAskHelp} />}
    </div>
  );
}

// ------------------------------------------------------ criteria mode

function SentenceLine({line, first, cohorts, tree, exclusions, onChange, count, nCohorts, hasOthers, aiTerms, aiOwner, rejectedCount, onReject, onRestore, pool}: {
  line: Line; first: boolean; cohorts: Record<string, Cohort>; tree: Icd10Tree; exclusions: Exclusions; onChange: (l: Line) => void;
  count?: CritCount; nCohorts: number; hasOthers: boolean; aiTerms: string[]; aiOwner: Record<string, string>; rejectedCount: number;
  onReject: (t: string) => void; onRestore: () => void; pool: () => Set<string> | null;
}) {
  const [open, setOpen] = useState(false);
  const def = LINE[line.type];
  const label = (v: string) => line.type === 'icd' ? (tree.nodes.get(v)?.label || tree.nodes.get(v)?.code || v)
    : line.type === 'design' ? DESIGN_LABEL[v as DesignKey] : line.type === 'size' ? fmt(+v) : valueLabel(v);
  const prefix = <>{first && <span>I am looking for a study</span>}<span>{first ? def.first : def.next}</span></>;
  const last = Math.max(0, line.values.length - 1);
  // Every value opens the menu of the criterion; the caret sits on the last one.
  const blank = (v: string | undefined, i: number) => (
    <button key={`b${i}`} type="button" className="lab5-blank justify-self-start" data-empty={v === undefined ? '1' : '0'} aria-haspopup="dialog" aria-expanded={open} onClick={() => setOpen(!open)}>
      {v === undefined ? def.blank : label(v)}{i === last && <> <span aria-hidden className="text-[.6em] align-middle">▾</span></>}
    </button>
  );
  // "or" / "and" between the values: click to switch the whole criterion.
  const conj = (
    <button type="button" className="lab5-conj" onClick={() => onChange({...line, mode: line.mode === 'all' ? 'any' : 'all'})}
            title={line.mode === 'all' ? 'Every one of these. Click for “or”: any one of them.' : 'Any one of these. Click for “and”: every one of them.'}>
      {line.mode === 'all' ? 'and' : 'or'}
    </button>
  );
  const stacked = line.mode === 'all' && line.values.length > 1;
  // iCARE-AI's terms (once its expansion is applied), each after the value it
  // widens, as "or ✦term": with "and", they stay on that value's line.
  const ownerOf = (t: string) => (line.values.includes(aiOwner[t]) ? aiOwner[t] : line.values[line.values.length - 1]);
  const aiAfter = (v: string) => aiTerms.filter(t => ownerOf(t) === v).map(t => {
    const n = count?.aiAdds?.[t] ?? 0;
    return (
      <React.Fragment key={`ai-${t}`}>
        <span className="lab5-or">or</span>
        <span className="lab5-aiterm" title={`Added by iCARE-AI as an alternative to “${label(v)}”: ${n} cohort${n === 1 ? ' meets' : 's meet'} this criterion only through “${t}”. What only it finds is marked ✦.`}>
          <span aria-hidden className="text-[.55em] align-middle mr-0.5">✦</span>{t}
          <button type="button" className="lab5-aix" aria-label={`Stop looking for ${t}`} title={`Stop looking for “${t}”`} onClick={() => onReject(t)}><X size={12} /></button>
        </span>
      </React.Fragment>
    );
  });
  const cell = (v: string | undefined, i: number) => (v === undefined ? blank(v, i) : <span key={`c${i}`} className="lab5-line">{blank(v, i)}{aiAfter(v)}</span>);
  return (
    <div className="flex flex-col">
      <div className="relative">
        {stacked ? (
          // "and": each further value on its own line, under the first one.
          <div className="lab5-stack">
            <span className="lab5-line">{prefix}</span>
            {cell(line.values[0], 0)}
            {line.values.slice(1).map((v, i) => (
              <React.Fragment key={v}>
                <span className="justify-self-end">{conj}</span>
                {cell(v, i + 1)}
              </React.Fragment>
            ))}
          </div>
        ) : (
          <div className="lab5-line">
            {prefix}
            {line.values.length ? line.values.map((v, i) => <React.Fragment key={v}>{i > 0 && conj}{blank(v, i)}{aiAfter(v)}</React.Fragment>) : blank(undefined, 0)}
            {line.type === 'size' && <span>participants</span>}
          </div>
        )}
        {open && (
          <Popover onClose={() => setOpen(false)} className="top-full mt-2 left-0 w-[min(46rem,92vw)]">
            <Picker line={line} cohorts={cohorts} tree={tree} exclusions={exclusions} pool={pool()} onChange={onChange} onDone={() => setOpen(false)} />
          </Popover>
        )}
      </div>
      {line.values.length > 0 && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 -mt-0.5 mb-1">
          <CountLine count={count} nCohorts={nCohorts} hasOthers={hasOthers} />
          {rejectedCount > 0 && <button type="button" className="text-xs link link-hover opacity-60" onClick={onRestore}>restore {rejectedCount} removed iCARE-AI term{rejectedCount === 1 ? '' : 's'}</button>}
        </div>
      )}
    </div>
  );
}

function Popover({children, onClose, className = ''}: {children: React.ReactNode; onClose: () => void; className?: string}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // Outside the popover and its trigger (the popover's parent holds both).
    const down = (e: MouseEvent) => { const host = ref.current?.parentElement || ref.current; if (host && !host.contains(e.target as Node)) onClose(); };
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    document.addEventListener('mousedown', down); document.addEventListener('keydown', key);
    return () => { document.removeEventListener('mousedown', down); document.removeEventListener('keydown', key); };
  }, [onClose]);
  return (
    <div ref={ref} role="dialog" className={`absolute z-30 bg-base-100 rounded-xl shadow-xl border border-base-300 text-base font-normal tracking-normal leading-normal ${className}`}>
      {children}
    </div>
  );
}

function Picker({line, cohorts, tree, exclusions, pool, onChange, onDone}: {line: Line; cohorts: Record<string, Cohort>; tree: Icd10Tree; exclusions: Exclusions; pool: Set<string> | null; onChange: (l: Line) => void; onDone: () => void}) {
  const def = LINE[line.type];
  // Picking a term closes the menu; taking one out (its × chip) leaves it open.
  const toggle = (v: string) => {
    if (def.single) { onChange({...line, values: line.values[0] === v ? [] : [v]}); onDone(); return; }
    const adding = !line.values.includes(v);
    onChange({...line, values: adding ? [...line.values, v] : line.values.filter(x => x !== v)});
    if (adding) onDone();
  };
  const domain = CLOUD[line.type];
  const cs = Object.values(cohorts);
  const inPool = (pred: (c: Cohort) => boolean) => (pool ? cs.filter(c => pool.has(c.cohort_id) && pred(c)).length : undefined);
  return (
    <div className="flex flex-col max-h-[72vh]">
      {pool && <div className="px-4 pt-3 text-xs opacity-60">→ N: how many cohorts would then meet every criterion</div>}
      {domain && <Cloud domain={domain} cohorts={cohorts} exclusions={exclusions[domain] || []} pool={pool} selected={line.values} onToggle={toggle} />}
      {line.type === 'icd' && <IcdList tree={tree} cohorts={cohorts} pool={pool} selected={line.values} onToggle={toggle} />}
      {line.type === 'design' && <OptionList options={(['rct', 'observational', 'other'] as DesignKey[]).map(d => [d, DESIGN_LABEL[d], cs.filter(c => designOf(c) === d).length, inPool(c => designOf(c) === d)])} selected={line.values} onToggle={toggle} />}
      {line.type === 'size' && <OptionList options={SIZE_OPTIONS.map(s => [s, `${fmt(+s)} participants`, cs.filter(c => (participants(c) || 0) >= +s).length, inPool(c => (participants(c) || 0) >= +s)])} selected={line.values} onToggle={toggle} />}
      {line.type === 'period' && <OptionList options={YEAR_OPTIONS.map(y => [y, y, cs.filter(c => (yearOf(c.study_start) || 0) >= +y).length, inPool(c => (yearOf(c.study_start) || 0) >= +y)])} selected={line.values} onToggle={toggle} />}
      {line.type === 'country' && <OptionList options={COUNTRIES.map(([l]) => [l, l, cs.filter(c => countriesOf(c).includes(l)).length, inPool(c => countriesOf(c).includes(l))] as [string, string, number, number | undefined]).filter(o => o[2] > 0)} selected={line.values} onToggle={toggle} />}
      {line.type === 'keyword' && <KeywordInput selected={line.values} onToggle={toggle} />}
      {!def.single && (
        <div className="flex items-center gap-3 border-t border-base-300 px-4 py-2 text-sm">
          {line.values.length > 1 && (
            <div className="join">
              {(['any', 'all'] as const).map(m => (
                <button key={m} type="button" className={`join-item btn btn-xs ${line.mode === m ? 'btn-primary' : 'btn-ghost'}`} onClick={() => onChange({...line, mode: m})}>
                  {m === 'any' ? 'Any of these' : 'All of these'}
                </button>
              ))}
            </div>
          )}
          {line.values.length > 0 && <button type="button" className="link link-hover opacity-70" onClick={() => onChange({...line, values: []})}>Clear this criterion</button>}
          <button type="button" className="btn btn-sm btn-primary ml-auto" onClick={onDone}>Done</button>
        </div>
      )}
    </div>
  );
}

function PoolBadge({n}: {n?: number}) {
  if (n === undefined) return null;
  return <span className={`ml-1 text-[0.62rem] font-semibold rounded px-1 ${n > 0 ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900 dark:text-emerald-200' : 'bg-base-200 opacity-60'}`} title={`${n} cohort${n === 1 ? '' : 's'} would then meet every criterion`}>→{n}</span>;
}

function OptionList({options, selected, onToggle}: {options: [string, string, number, number | undefined][]; selected: string[]; onToggle: (v: string) => void}) {
  return (
    <ul className="menu p-2">
      {options.map(([v, l, n, p]) => (
        <li key={v}>
          <button type="button" className={selected.includes(v) ? 'active' : ''} onClick={() => onToggle(v)}>
            {l}<span className="ml-auto opacity-60 text-xs">{n} {n === 1 ? 'study' : 'studies'}</span><PoolBadge n={p} />
          </button>
        </li>
      ))}
      {options.length === 0 && <li className="p-3 opacity-60">No cohort reports this.</li>}
    </ul>
  );
}

function KeywordInput({selected, onToggle}: {selected: string[]; onToggle: (v: string) => void}) {
  const [q, setQ] = useState('');
  return (
    <div className="p-4 flex flex-col gap-3">
      <input autoFocus className="input input-bordered input-sm" placeholder="Type a word or phrase and press Enter" value={q}
             onChange={e => setQ(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && q.trim()) { onToggle(q.trim()); setQ(''); } }} />
      <div className="flex flex-wrap gap-1">{selected.map(s => <button key={s} type="button" className="badge badge-primary gap-1" onClick={() => onToggle(s)}>{s} <X size={10} /></button>)}</div>
      <p className="text-xs opacity-60">Looked for in the study metadata (objective, outcomes, inclusion and exclusion criteria…), in every variable name and label, and in the concepts above the variables in the OMOP hierarchy.</p>
    </div>
  );
}

const wordsOf = (s: string) => s.toLowerCase().split(/[^a-z0-9äöüß\-]+/).filter(w => w.length >= 3);

/** Word cloud of the domain's phrases, value names and concept names, sized by
 * how many studies have each. Every way a term is written is one item (see
 * phrases.ts); standardized concept names look like buttons. Two colours: what
 * is in the selection (solid when selected, tinted when it shares a word with a
 * selected item), and the rest. The filter ignores case, punctuation and plurals. */
function Cloud({domain, cohorts, exclusions, pool, selected, onToggle}: {domain: DomainKey; cohorts: Record<string, Cohort>; exclusions: string[]; pool: Set<string> | null; selected: string[]; onToggle: (v: string) => void}) {
  const vocab = useMemo(() => phraseVocabulary(cohorts, domain, exclusions).filter(p => p.status === 'shown'), [cohorts, domain, exclusions]);
  const [q, setQ] = useState('');
  const [kind, setKind] = useState<'all' | '1' | '2' | '3' | 'concept'>('all');
  // Recorded data: narrow the cloud to the items of one OMOP domain (a picked
  // item still matches its variables in every domain).
  const [sub, setSub] = useState<SubDomain | 'all'>('all');
  const subCounts = useMemo(() => SUB_DOMAINS.map(d => [d, vocab.filter(p => p.subDomains[d]).length] as const).filter(([, n]) => n > 0), [vocab]);
  const shown = useMemo(() => {
    const d = q.trim().toLowerCase(), fq = foldKey(d);
    const f = vocab.filter(p => (kind === 'all' || (kind === 'concept' ? p.kind === 'concept' : p.kind !== 'concept' && String(p.words) === kind))
      && (sub === 'all' || !!p.subDomains[sub])
      && (!d || (fq && p.key.includes(fq)) || p.variants.some(v => v.text.toLowerCase().includes(d))));
    return f.slice(0, d ? 300 : 160).sort((a, b) => a.text.localeCompare(b.text));
  }, [vocab, q, kind, sub]);
  // A selected value: the text of the item when it was picked; one item per key.
  const selByKey = useMemo(() => new Map(selected.map(s => [rootKey(domain, foldKey(valueLabel(s))), s])), [selected, domain]);
  const selWords = useMemo(() => new Set(selected.flatMap(s => wordsOf(valueLabel(s)))), [selected]);
  const max = Math.max(2, ...vocab.map(p => p.cohorts));
  const scale = (p: Phrase) => Math.log(p.cohorts) / Math.log(max);
  const studies = (n: number) => `${n} stud${n === 1 ? 'y' : 'ies'}`;
  return (
    <>
      <div className="flex flex-wrap items-center gap-2 px-4 pt-4 pb-2">
        <input autoFocus className="input input-bordered input-sm flex-1 min-w-[12rem]" placeholder={`Filter ${vocab.length} words, phrases and concepts`} value={q} onChange={e => setQ(e.target.value)} />
        <div className="join">
          {([['all', 'All'], ['1', '1 word'], ['2', '2 words'], ['3', '3 words'], ['concept', 'Concepts']] as const).map(([k, l]) => (
            <button key={k} type="button" className={`join-item btn btn-xs ${kind === k ? 'btn-active' : 'btn-ghost'}`} onClick={() => setKind(k)}>{l}</button>
          ))}
        </div>
      </div>
      {domain === 'records' && subCounts.length > 1 && (
        <div className="flex flex-wrap items-center gap-1.5 px-4 pb-2" role="group" aria-label="OMOP domains">
          <span className="text-xs opacity-60 mr-1">Domain:</span>
          {([['all', vocab.length] as const, ...subCounts]).map(([d, n]) => (
            <button key={d} type="button" aria-pressed={sub === d} onClick={() => setSub(d)}
                    className={`btn btn-xs gap-1 ${sub === d ? 'btn-neutral' : 'btn-ghost border-base-300'}`}>
              {d === 'all' ? 'All' : d}<span className="font-normal opacity-70 tabular-nums">{n}</span>
            </button>
          ))}
        </div>
      )}
      {selected.length > 0 && (
        <div className="flex flex-wrap gap-1 px-4 pb-2">
          {selected.map(s => <button key={s} type="button" className="badge badge-primary gap-1" onClick={() => onToggle(s)}>{valueLabel(s)} <X size={10} /></button>)}
        </div>
      )}
      <div className="px-4 pb-4 overflow-y-auto flex flex-wrap gap-x-3 gap-y-1.5 items-baseline leading-tight">
        {shown.map(p => {
          const sel = selByKey.get(p.key);
          const on = sel !== undefined;
          const related = !on && wordsOf(p.text).some(w => selWords.has(w));
          const concept = p.kind === 'concept';
          const cls = on ? 'bg-primary text-primary-content border-primary'
            : related ? 'bg-primary/15 text-primary border-primary/40'
            : concept ? 'bg-base-200/70 text-base-content border-base-content/25 hover:bg-base-300' : 'text-base-content border-transparent hover:bg-base-200';
          const others = p.variants.filter(v => v.text !== p.text);
          const title = [
            `${concept ? 'Standardized concept' : 'Phrase'}: ${p.vars} variable${p.vars === 1 ? '' : 's'} in ${studies(p.cohorts)}`,
            `From the ${p.sources.map(x => SOURCE_TEXT[x]).join(', ')}`,
            domain === 'records' ? `Domains: ${SUB_DOMAINS.filter(d => p.subDomains[d]).map(d => `${d} ${p.subDomains[d]}`).join(', ')}` : '',
            others.length ? `Also written: ${others.slice(0, 8).map(v => `${v.text} (${studies(v.cohorts)})`).join(', ')}${others.length > 8 ? ` and ${others.length - 8} more` : ''}` : '',
          ].filter(Boolean).join('\n');
          const inPool = pool ? p.cohortIds.filter(id => pool.has(id)).length : undefined;
          return (
            <button key={p.key} type="button" onClick={() => onToggle(on ? sel : p.text)} aria-pressed={on} title={title}
                    className={`border transition-colors ${concept ? 'rounded-md px-1.5 py-0.5 shadow-sm' : 'rounded px-1'} ${cls}`}
                    style={{fontSize: `${0.8 + 0.7 * scale(p)}rem`, fontWeight: p.cohorts > 1 ? 500 : 400, opacity: on || related || concept ? 1 : 0.6 + 0.4 * scale(p)}}>
              <span>{p.text}</span>
              <span className="ml-1 text-[0.62rem] font-normal opacity-70 whitespace-nowrap">{p.vars} var{p.vars === 1 ? '' : 's'} in {studies(p.cohorts)}</span>
              <PoolBadge n={inPool} />
            </button>
          );
        })}
        {shown.length === 0 && <span className="opacity-60 text-sm">{vocab.length ? 'Nothing contains that.' : 'No cohort has variables in this domain yet.'}</span>}
      </div>
    </>
  );
}

function IcdList({tree, cohorts, pool, selected, onToggle}: {tree: Icd10Tree; cohorts: Record<string, Cohort>; pool: Set<string> | null; selected: string[]; onToggle: (v: string) => void}) {
  const [q, setQ] = useState('');
  const counts = useMemo(() => {
    const m = new Map<string, {all: number; pool?: number}>();
    const cs = Object.values(cohorts);
    tree.nodes.forEach(n => {
      const hit = cs.filter(c => cohortMatchesIcd10(c, new Set([n.key]), tree));
      m.set(n.key, {all: hit.length, pool: pool ? hit.filter(c => pool.has(c.cohort_id)).length : undefined});
    });
    return m;
  }, [tree, cohorts, pool]);
  const rows: [Icd10Node, number][] = [];
  const d = q.trim().toLowerCase();
  const matches = (n: Icd10Node): boolean => !d || `${n.label} ${n.code || ''}`.toLowerCase().includes(d) || n.children.some(matches);
  const walk = (n: Icd10Node, depth: number) => { if (!matches(n)) return; rows.push([n, depth]); n.children.forEach(c => walk(c, depth + 1)); };
  tree.roots.forEach(r => walk(r, 0));
  return (
    <>
      <div className="px-4 pt-4 pb-2"><input autoFocus className="input input-bordered input-sm w-full" placeholder="Filter the ICD-10 terms of the studies" value={q} onChange={e => setQ(e.target.value)} /></div>
      <ul className="px-2 pb-2 overflow-y-auto">
        {rows.map(([n, depth]) => {
          const on = selected.includes(n.key);
          const ct = counts.get(n.key);
          return (
            <li key={n.key}>
              <button type="button" onClick={() => onToggle(n.key)} aria-pressed={on}
                      className={`w-full flex items-baseline gap-2 text-left rounded px-2 py-1 text-sm ${on ? 'bg-primary text-primary-content' : 'hover:bg-base-200'} ${depth === 0 ? 'font-semibold mt-1' : ''}`}
                      style={{paddingLeft: 8 + depth * 14}}>
                <span>{n.label || n.code}</span>
                {n.code && n.label && <span className="opacity-50 text-xs">{n.code}</span>}
                <span className="ml-auto opacity-60 text-xs">{ct?.all} {ct?.all === 1 ? 'study' : 'studies'}</span><PoolBadge n={ct?.pool} />
              </button>
            </li>
          );
        })}
        {rows.length === 0 && <li className="p-3 opacity-60 text-sm">No ICD-10 term of the studies matches.</li>}
      </ul>
    </>
  );
}

// ------------------------------------------------------------------ cards

type InfoTab = 'objective' | 'morbidity' | 'criteria' | 'interventions' | 'outcomes';
const INFO_TABS: [InfoTab, string][] = [['objective', 'Objective'], ['morbidity', 'Morbidity'], ['criteria', 'Inclusion & exclusion'], ['interventions', 'Interventions'], ['outcomes', 'Outcomes']];

/** Has the cohort anything to show under this tab of its card? */
function infoHas(c: Cohort, t: InfoTab, icd: unknown[]): boolean {
  switch (t) {
    case 'objective': return has(c.study_objective);
    case 'morbidity': return has(c.morbidity) || icd.length > 0;
    case 'criteria': return [...INCLUSION, ...EXCLUSION].some(([f]) => has(c[f]));
    case 'interventions': return has(c.interventions) || has(c.comparator);
    case 'outcomes': return has(c.primary_outcome_spec) || has(c.secondary_outcome_spec);
  }
}

/** A row of tabs inside a card; clicking them does not open the study. */
function CardTabs<T extends string>({tabs, value, onChange, label, pills = false}: {
  tabs: {id: T; label: React.ReactNode; title?: string; disabled?: boolean}[]; value: T; onChange: (t: T) => void; label: string; pills?: boolean;
}) {
  return (
    <div role="tablist" aria-label={label} className={`flex flex-wrap ${pills ? 'gap-1' : 'gap-x-3 gap-y-0.5 border-b border-base-300'}`} onClick={e => e.stopPropagation()}>
      {tabs.map(t => {
        const on = t.id === value;
        return (
          <button key={t.id} type="button" role="tab" aria-selected={on} disabled={t.disabled} title={t.title} onClick={() => onChange(t.id)}
                  className={pills
                    ? `inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs border max-w-[12rem] ${on ? 'bg-base-content text-base-100 border-base-content' : 'border-base-300 hover:border-base-content/40'}`
                    : `text-xs py-1 -mb-px border-b-2 whitespace-nowrap ${on ? 'border-primary font-semibold' : 'border-transparent opacity-70 hover:opacity-100'} disabled:opacity-30 disabled:cursor-default`}>
            {t.label}
          </button>
        );
      })}
    </div>
  );
}

/** A study as a card: who and how many at the top, then tabs with what the
 * study is about, and, when there are criteria, tabs with how it meets each
 * (its matching variables and their charts; all of them at once by default). */
function CohortCard({r, actives, stats, hasStats, pinned, onPin, onOpen, onVar, onChart}: {
  r: Result; actives: Active[]; stats?: Set<string> | 'loading'; hasStats: (name: string) => boolean; pinned: boolean;
  onPin: () => void; onOpen: () => void; onVar: (name: string) => void; onChart: (name: string) => void;
}) {
  const c = r.c;
  const n = participants(c);
  const icd = cohortIcd10Entries(c);
  const nVars = Object.keys(c.variables || {}).length;
  const noDict = nVars === 0;
  const vtName = `card-${c.cohort_id.replace(/[^a-zA-Z0-9_-]/g, '_')}`;
  const border = !actives.length ? 'border-base-300' : r.band === 'full' ? (r.viaAi ? 'border-violet-400' : 'border-emerald-500') : r.band === 'near' ? 'border-amber-400' : 'border-base-300';
  const missingActive = r.band === 'near' ? actives.find(a => a.id === r.missing[0]) : undefined;
  const bound = actives.length ? participantsBound(r, actives) : null;
  const [info, setInfo] = useState<InfoTab>(() => INFO_TABS.find(([t]) => infoHas(c, t, icd))?.[0] || 'objective');
  const [crit, setCrit] = useState<string>('all');
  const critTab = crit === 'all' || actives.some(a => a.id === crit) ? crit : 'all';
  const shownActives = critTab === 'all' ? actives : actives.filter(a => a.id === critTab);
  const charted: PhraseHit[] = [];
  shownActives.forEach(a => r.evals[a.id].vars.forEach(v => { if (hasStats(v.name) && !charted.some(x => x.name === v.name)) charted.push(v); }));
  const years = [yearOf(c.study_start), yearOf(c.study_end)].some(Boolean) ? `${yearOf(c.study_start) ?? '?'}–${yearOf(c.study_end) ?? '…'}` : '';
  const tag = 'badge badge-sm bg-blue-100 text-blue-900 border-blue-200';

  return (
    <div role="button" tabIndex={0} onClick={onOpen} onKeyDown={e => { if (e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); onOpen(); } }}
         className={`lab5-card bg-base-100 rounded-2xl border-2 ${border} shadow-sm hover:shadow-md transition-shadow p-5 flex flex-col gap-3 cursor-pointer min-w-0 ${noDict ? 'opacity-55 grayscale' : ''}`}
         style={{viewTransitionName: vtName} as React.CSSProperties} aria-label={`${c.cohort_id}, open the study`}>
      {/* Who and how many */}
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="text-xl font-semibold leading-tight truncate">{c.cohort_id}</h3>
          <span className="badge badge-outline badge-sm mt-1 max-w-full truncate" title={c.institution}>{c.institution}</span>
        </div>
        <div className="flex items-start gap-2 shrink-0">
          {actives.length > 0 && (
            <div className="flex flex-col items-end max-w-[13rem]">
              <span className={`text-xs font-semibold text-right ${r.band === 'full' ? (r.viaAi ? 'text-violet-600' : 'text-emerald-600') : r.band === 'near' ? 'text-amber-600' : 'opacity-70'}`}>
                {r.band === 'full' ? (r.viaAi ? `Every criterion · ${r.viaAi} only via iCARE-AI` : 'Meets every criterion')
                  : r.band === 'near' && missingActive ? `Misses ${missingActive.short.toLowerCase()}: ${missingActive.text}`
                  : `${r.met} of ${actives.length} criteria`}
              </span>
              <span className="flex gap-0.5 mt-1">
                {actives.map(a => {
                  const s = r.evals[a.id].status;
                  return <span key={a.id} title={`${a.short}: ${a.text} — ${STATUS_WORD[s]}`} className={`w-5 h-1.5 rounded-full ${STATUS_CLS[s]}`} />;
                })}
              </span>
            </div>
          )}
          <button type="button" className={`btn btn-sm btn-circle ${pinned ? 'btn-primary' : 'btn-ghost opacity-50 hover:opacity-100'}`} aria-pressed={pinned}
                  aria-label={pinned ? `Remove ${c.cohort_id} from the analysis basket` : `Add ${c.cohort_id} to the analysis basket`} title={pinned ? 'In your analysis basket (click to take it out)' : 'Add to the analysis basket'}
                  onClick={e => { e.stopPropagation(); onPin(); }}>
            <ShoppingCart size={17} />
          </button>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm">
        <span className="inline-flex items-center gap-1.5" title="Participants"><Users size={14} className="opacity-60" /><b className="tabular-nums">{n ? fmt(n) : '–'}</b> participants</span>
        <span className="inline-flex items-center gap-1.5" title={noDict ? 'The owners have not uploaded the data dictionary' : 'Variables in the data dictionary'}>
          <Database size={14} className="opacity-60" />{noDict ? <span className="opacity-70">no data dictionary</span> : <><b className="tabular-nums">{fmt(nVars)}</b> variables</>}
        </span>
        {years && <span className="opacity-60 tabular-nums" title="Study period">{years}</span>}
        {c.study_design && <span className="badge badge-ghost badge-sm max-w-[14rem] truncate" title={`Study design: ${c.study_design}`}>{c.study_design}</span>}
        {(c.eda_version || c.shuffled_sample_generated_at) && (
          <span className="flex gap-1">
            {c.eda_version && <span className={tag}>variable profiling{c.eda_version === 'v1' ? ' v1' : ` ${c.eda_version}`}</span>}
            {c.shuffled_sample_generated_at && <span className={tag}>shuffled sample</span>}
          </span>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
        <SexDonut male={c.male_percentage} female={c.female_percentage} />
        <AgeScale raw={c.age_group_inclusion} />
      </div>

      {/* What the study is about */}
      <div>
        <CardTabs label="About the study" value={info} onChange={setInfo}
                  tabs={INFO_TABS.map(([t, l]) => ({id: t, label: l, disabled: !infoHas(c, t, icd), title: infoHas(c, t, icd) ? undefined : 'Not reported'}))} />
        <div className="h-28 overflow-y-auto pt-2 text-xs leading-relaxed cursor-auto" onClick={e => e.stopPropagation()}>
          {!infoHas(c, info, icd) ? <p className="opacity-60">Not reported.</p>
            : info === 'objective' ? <p>{c.study_objective}</p>
            : info === 'morbidity' ? (
              <>
                {has(c.morbidity) && <p className="mb-1.5">{c.morbidity}</p>}
                {icd.length > 0 && (
                  <div className="flex flex-wrap gap-1">
                    <span className="opacity-60 mr-1">ICD-10:</span>
                    {icd.map(e => <span key={e.key} className="badge badge-sm bg-amber-100 text-amber-800 border-amber-200">{e.term}{e.code ? ` · ${e.code}` : ''}</span>)}
                  </div>
                )}
              </>
            )
            : info === 'criteria' ? (
              <>
                {INCLUSION.some(([f]) => has(c[f])) && <><div className="font-semibold opacity-70 mb-0.5">Inclusion</div><Fields c={c} fields={INCLUSION} /></>}
                {EXCLUSION.some(([f]) => has(c[f])) && <><div className="font-semibold opacity-70 mt-2 mb-0.5">Exclusion</div><Fields c={c} fields={EXCLUSION} /></>}
              </>
            )
            : info === 'interventions' ? <Fields c={c} fields={[['interventions', 'Intervention'], ['comparator', 'Comparator']]} />
            : <Fields c={c} fields={[['primary_outcome_spec', 'Primary'], ['secondary_outcome_spec', 'Secondary']]} />}
        </div>
      </div>

      {/* How it meets the criteria */}
      {actives.length > 0 && (
        <div className="flex flex-col gap-2 border-t border-base-300 pt-3" onClick={e => e.stopPropagation()}>
          {bound && (
            <div className="text-xs rounded-lg bg-base-200 px-3 py-1.5" title={`${bound.parts.map(p => `${p.criterion}: ${p.variable}, ${fmt(p.count)} values`).join('\n')}${bound.capped ? '\nCapped at the number of participants.' : ''}\nThe best-recorded matching variable per criterion; the smallest of those counts. Fewer participants may have all of them together.`}>
              <span className="font-semibold">At most {fmt(bound.value)}</span> participants can have {bound.parts.length > 1 ? `all ${bound.parts.length} measures` : 'this measure'} recorded
            </div>
          )}
          {actives.length > 1 && (
            <CardTabs label="Your criteria" value={critTab} onChange={setCrit} pills
                      tabs={[{id: 'all', label: 'All criteria'}, ...actives.map(a => {
                        const s = r.evals[a.id].status;
                        return {id: a.id, title: `${a.short}: ${a.text} — ${STATUS_WORD[s]}`, label: <><span className={`w-2 h-2 rounded-full shrink-0 ${STATUS_CLS[s]}`} /><span className="truncate">{a.text}</span></>};
                      })]} />
          )}
          <div className="flex flex-col gap-2 text-sm cursor-auto">
            {shownActives.map(a => <Matches key={a.id} active={a} e={r.evals[a.id]} c={c} stats={stats} hasStats={hasStats} onVar={onVar} />)}
          </div>
          {charted.length > 0 && <Thumbs key={critTab} cohortId={c.cohort_id} vars={charted} onChart={onChart} />}
        </div>
      )}
    </div>
  );
}

/** Chart thumbnails of the matching variables that have summary statistics. */
function Thumbs({cohortId, vars, onChart}: {cohortId: string; vars: PhraseHit[]; onChart: (name: string) => void}) {
  const [failed, setFailed] = useState<Set<string>>(new Set());
  const [all, setAll] = useState(false);
  const ok = vars.filter(v => !failed.has(v.name));
  const shown = all ? ok : ok.slice(0, 6);
  if (!ok.length) return null;
  return (
    <div onClick={e => e.stopPropagation()}>
      <div className="text-xs font-semibold opacity-70 mb-1.5">Distributions of the matching variables</div>
      <div className="grid grid-cols-3 gap-2">
        {shown.map(v => (
          <button key={v.name} type="button" className="text-left rounded-lg border border-base-300 hover:border-primary bg-base-100 p-1 min-w-0" onClick={() => onChart(v.name)} title={`${v.name} — ${v.label}: open the chart`}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={`/api/variable-graph/${encodeURIComponent(cohortId)}/${encodeURIComponent(v.name.toLowerCase())}`} alt={`Distribution of ${v.label}`} loading="lazy"
                 className="w-full h-20 object-contain bg-white rounded" onError={() => setFailed(f => new Set(f).add(v.name))} />
            <div className="font-mono text-[10px] truncate mt-1">{v.name}</div>
            <div className="text-[10px] leading-tight opacity-70 line-clamp-2">{v.label}</div>
          </button>
        ))}
      </div>
      {ok.length > 6 && <button type="button" className="text-xs link link-hover opacity-70 mt-1" onClick={() => setAll(!all)}>{all ? 'Fewer charts' : `+${ok.length - 6} more charts`}</button>}
    </div>
  );
}

const HOW_MARK: Record<string, string> = {concept: '◆', hierarchy: '↳', ai: '✦'};

function Matches({active, e, c, stats, hasStats, onVar}: {active: Active; e: LineEval; c: Cohort; stats?: Set<string> | 'loading'; hasStats: (name: string) => boolean; onVar: (name: string) => void}) {
  const [all, setAll] = useState(false);
  const vars = all ? e.vars : e.vars.slice(0, 4);
  return (
    <div className={e.status === 'missed' ? 'opacity-60' : ''}>
      <div className="text-xs font-semibold flex gap-1 items-baseline">
        <span className={e.status === 'met' ? 'text-emerald-600' : e.status === 'ai' ? 'text-violet-600' : e.status === 'partial' ? 'text-amber-600' : ''}>{e.status === 'missed' ? '✕' : e.status === 'ai' ? '✦' : '✓'}</span>
        <span className="opacity-70">{active.short}</span>
        <span className="truncate">{active.text}</span>
        {e.status === 'ai' && <span className="font-normal text-violet-600 shrink-0">only through iCARE-AI</span>}
      </div>
      {e.status === 'missed' && e.reason && <div className="text-xs opacity-80 pl-3">{e.reason}</div>}
      {e.status !== 'missed' && e.meta.slice(0, 3).map((m, i) => (
        <div key={i} className="text-xs pl-3 leading-snug"><span className="opacity-60">{m.label}:</span> {m.term ? <Hl text={m.text} term={m.term} /> : m.text}</div>
      ))}
      {vars.map(v => {
        const st = hasStats(v.name);
        const unmapped = isUnmapped(c, v.name);
        const mark = v.how ? HOW_MARK[v.how] : undefined;
        return (
          <div key={v.name} className="flex items-center gap-1.5 pl-3 text-xs leading-snug">
            {mark && <span className={`shrink-0 ${v.how === 'ai' ? 'text-violet-600' : 'opacity-60'}`} title={v.why || (v.how === 'ai' ? `found through iCARE-AI's term “${v.phrase}”` : '')}>{mark}</span>}
            <code className="font-mono text-[11px] bg-base-200 rounded px-1 truncate max-w-[38%]" title={v.name}>{v.name}</code>
            <span className="truncate flex-1" title={`${v.label}${v.why ? `\nMatched because ${v.why}` : ''}`}><Hl text={v.label} term={v.phrase} /></span>
            {unmapped && <span className="shrink-0 opacity-60 underline decoration-dotted" title="This variable has no standard concept, so it was found by its label only">no concept</span>}
            {v.visitLabel && v.visitLabel !== '–' && <span className="opacity-50 shrink-0">{v.visitLabel}</span>}
            <button type="button" onClick={() => onVar(v.name)} className={`btn btn-ghost btn-xs px-1 min-h-0 h-5 shrink-0 ${st ? 'text-primary' : 'opacity-60'}`}
                    aria-label={st ? `Summary statistics of ${v.name}` : `Details of ${v.name} (no statistics)`}
                    title={st ? 'Summary statistics' : stats === 'loading' ? 'Checking for statistics… (details for now)' : c.eda_version ? 'No statistics for this variable: details' : 'This cohort has no statistics: details'}>
              {st ? <BarChart2 size={13} /> : <Info size={13} />}
            </button>
          </div>
        );
      })}
      {e.vars.length > 4 && <button type="button" className="text-xs link link-hover pl-3 opacity-70" onClick={() => setAll(!all)}>{all ? 'Fewer' : `+${e.vars.length - 4} more variables`}</button>}
    </div>
  );
}

const Hl = ({text, term}: {text: string; term: string}) => {
  const mark = (i: number, len: number) => <>{text.slice(0, i)}<mark className="bg-yellow-200 dark:bg-yellow-700 rounded px-0.5">{text.slice(i, i + len)}</mark>{text.slice(i + len)}</>;
  const span = term ? findSpan(text, term) : null;
  if (span) return mark(span[0], span[1] - span[0]);
  const w = wordsOf(term)[0];
  const j = w ? text.toLowerCase().indexOf(w) : -1;
  return j >= 0 ? mark(j, w.length) : <>{text}</>;
};

// --------------------------------------------------- analysis basket

function ShortlistTray({ids, onRemove, onClear, onCompare, onDcr}: {ids: string[]; onRemove: (id: string) => void; onClear: () => void; onCompare: () => void; onDcr: () => void}) {
  return (
    <div className="fixed bottom-4 left-1/2 -translate-x-1/2 z-30 bg-base-100 border-2 border-primary/60 ring-4 ring-base-content/5 shadow-[0_8px_30px_rgba(0,0,0,0.18)] rounded-2xl px-4 py-3 flex flex-wrap items-center gap-3 max-w-[min(64rem,95vw)]" role="region" aria-label="Analysis basket">
      <span className="text-sm font-semibold flex items-center gap-1.5"><ShoppingCart size={16} className="text-primary" /> Analysis basket</span>
      <div className="flex flex-wrap gap-1">
        {ids.map(id => (
          <span key={id} className="badge gap-1">{id}<button type="button" aria-label={`Remove ${id} from the analysis basket`} onClick={() => onRemove(id)}><X size={11} /></button></span>
        ))}
      </div>
      <div className="flex items-center gap-2 ml-auto">
        <button type="button" className="btn btn-sm btn-primary gap-1" disabled={ids.length < 2} onClick={onCompare} title={ids.length < 2 ? 'Put at least two cohorts in the basket to compare them' : 'Compare side by side'}><Columns size={14} /> Compare {ids.length}</button>
        <button type="button" className="btn btn-sm btn-outline btn-primary" onClick={onDcr} title="Put the cohorts in the basket (their matching variables, or all when there are no criteria) in a data clean room, and open the wizard">Create a Data Clean Room</button>
        <button type="button" className="btn btn-sm btn-ghost" onClick={onClear}>Clear</button>
      </div>
    </div>
  );
}

function CompareView({rows, actives, hasStats, onVar, onClose, onOpen, onRemove}: {
  rows: Result[]; actives: Active[]; hasStats: (cohortId: string, name: string) => boolean; onVar: (cohortId: string, name: string) => void;
  onClose: () => void; onOpen: (id: string) => void; onRemove: (id: string) => void;
}) {
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  }, [onClose]);
  const meta: [string, (c: Cohort) => React.ReactNode][] = [
    ['Institution', c => c.institution],
    ['Design', c => c.study_design || '—'],
    ['Participants', c => { const n = participants(c); return n ? fmt(n) : '—'; }],
    ['Study period', c => `${c.study_start || '?'} – ${c.study_end || (String(c.study_ongoing).toLowerCase().startsWith('y') ? 'ongoing' : '?')}`],
    ['Location', c => c.population_location || '—'],
    ['Sex', c => <SexDonut male={c.male_percentage} female={c.female_percentage} />],
    ['Age', c => <AgeScale raw={c.age_group_inclusion} />],
    ['Morbidity (ICD-10)', c => Array.from(new Set(cohortIcd10Entries(c).map(e => e.term))).join(', ') || c.morbidity || '—'],
    ['Data dictionary', c => { const n = Object.keys(c.variables || {}).length; return n ? `${fmt(n)} variables, ${Math.round((1 - unmappedShare(c)) * 100)}% mapped` : 'none uploaded'; }],
    ['Statistics', c => c.eda_version ? `variable profiling ${c.eda_version}${c.eda_updated_at ? ` (${isoToDmy(c.eda_updated_at)})` : ''}` : 'none'],
    ['Shuffled sample', c => c.shuffled_sample_generated_at ? isoToDmy(c.shuffled_sample_generated_at) : 'none'],
    ['Primary outcome', c => c.primary_outcome_spec || '—'],
    ['Contact', c => <span>{c.pi || c.administrator ? <>PI: {c.pi || c.administrator}<br /></> : null}{c.data_provider || c.study_contact_person ? <>Data: {c.data_provider || c.study_contact_person}{(c.data_provider_email || c.study_contact_person_email) && <> (<a className="link" href={`mailto:${c.data_provider_email || c.study_contact_person_email}`}>{c.data_provider_email || c.study_contact_person_email}</a>)</>}</> : null}{!c.pi && !c.administrator && !c.data_provider && !c.study_contact_person ? 'not given' : null}</span>],
  ];
  return (
    <div className="fixed inset-0 z-40 bg-black/40 flex items-start justify-center p-4 md:p-8" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-label="Compare the cohorts in the analysis basket" className="bg-base-100 rounded-2xl shadow-2xl w-full max-w-[110rem] max-h-full flex flex-col overflow-hidden" onClick={e => e.stopPropagation()}>
        <header className="flex items-center gap-4 px-6 py-4 border-b border-base-300">
          <h2 className="text-xl font-semibold">Compare {rows.length} cohorts</h2>
          {rows.length > 5 && <span className="text-xs opacity-60">Comparisons read best with five or fewer.</span>}
          <button type="button" className="btn btn-sm btn-circle ml-auto" aria-label="Close" onClick={onClose}>✕</button>
        </header>
        <div className="overflow-auto">
          <table className="table table-sm align-top">
            <thead className="sticky top-0 bg-base-100 z-10">
              <tr>
                <th className="w-44" />
                {rows.map(r => (
                  <th key={r.c.cohort_id} className="min-w-[16rem] align-top">
                    <div className="flex items-start gap-2">
                      <button type="button" className="text-base font-semibold link link-hover text-left" onClick={() => onOpen(r.c.cohort_id)}>{r.c.cohort_id}</button>
                      <button type="button" className="btn btn-ghost btn-xs btn-circle ml-auto" aria-label={`Remove ${r.c.cohort_id} from the comparison and the basket`} onClick={() => onRemove(r.c.cohort_id)}><X size={12} /></button>
                    </div>
                    {actives.length > 0 && <div className="flex gap-0.5 mt-1">{actives.map(a => <span key={a.id} className={`w-5 h-1.5 rounded-full ${STATUS_CLS[r.evals[a.id].status]}`} />)}</div>}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {actives.map(a => (
                <tr key={a.id} className="bg-base-200/40">
                  <th className="font-medium text-xs">{a.short}<div className="font-normal opacity-70">{a.text}</div></th>
                  {rows.map(r => {
                    const e = r.evals[a.id];
                    return (
                      <td key={r.c.cohort_id} className="text-xs">
                        <div className={`font-semibold ${e.status === 'met' ? 'text-emerald-600' : e.status === 'ai' ? 'text-violet-600' : e.status === 'partial' ? 'text-amber-600' : 'opacity-60'}`}>{STATUS_WORD[e.status]}</div>
                        {e.status === 'missed' && e.reason && <div className="opacity-70">{e.reason}</div>}
                        {e.meta.slice(0, 2).map((m, i) => <div key={i} className="opacity-80">{m.text}</div>)}
                        {e.vars.slice(0, 6).map(v => {
                          const vv = r.c.variables?.[v.name];
                          return (
                            <button key={v.name} type="button" className="block text-left hover:underline" onClick={() => onVar(r.c.cohort_id, v.name)} title={v.why || v.label}>
                              {v.how && HOW_MARK[v.how] ? `${HOW_MARK[v.how]} ` : ''}<code className="font-mono">{v.name}</code> {v.visitLabel !== '–' ? v.visitLabel : ''}
                              <span className="opacity-60">{vv?.units ? ` · ${vv.units}` : ''}{vv?.count ? ` · n=${fmt(Number(vv.count))}` : ''}</span>
                              {hasStats(r.c.cohort_id, v.name) && <BarChart2 size={11} className="inline ml-1 text-primary" />}
                            </button>
                          );
                        })}
                        {e.vars.length > 6 && <div className="opacity-60">+{e.vars.length - 6} more</div>}
                      </td>
                    );
                  })}
                </tr>
              ))}
              {actives.length > 0 && (
                <tr>
                  <th className="font-medium text-xs">Participants with all selected measures</th>
                  {rows.map(r => { const b = participantsBound(r, actives); return <td key={r.c.cohort_id} className="text-xs">{b ? `at most ${fmt(b.value)}` : '—'}</td>; })}
                </tr>
              )}
              {meta.map(([label, f]) => (
                <tr key={label}>
                  <th className="font-medium text-xs">{label}</th>
                  {rows.map(r => <td key={r.c.cohort_id} className="text-xs">{f(r.c)}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <footer className="px-6 py-3 border-t border-base-300 text-xs opacity-70">
          Data access goes through a data clean room: “Create a Data Clean Room” in the basket puts these cohorts in one and opens the wizard. <Link className="link" href="/dcrs">My DCRs</Link>
        </footer>
      </div>
    </div>
  );
}

// ------------------------------------------------- sex and age glyphs

function SexDonut({male, female}: {male: number | null; female: number | null}) {
  if (male == null && female == null) return <span className="text-xs opacity-50">Sex not reported</span>;
  const m = male ?? Math.max(0, 100 - (female || 0)), f = female ?? Math.max(0, 100 - m);
  const total = m + f || 1;
  const R = 30, r = 15, cx = 32, cy = 32;
  const pt = (a: number, rad: number) => [cx + rad * Math.sin(a), cy - rad * Math.cos(a)];
  const arc = (a0: number, a1: number) => {
    if (a1 - a0 >= 2 * Math.PI - 1e-6) a1 = a0 + 2 * Math.PI - 1e-4;
    const large = a1 - a0 > Math.PI ? 1 : 0;
    const [x0, y0] = pt(a0, R), [x1, y1] = pt(a1, R), [x2, y2] = pt(a1, r), [x3, y3] = pt(a0, r);
    return `M${x0},${y0} A${R},${R} 0 ${large} 1 ${x1},${y1} L${x2},${y2} A${r},${r} 0 ${large} 0 ${x3},${y3} Z`;
  };
  const am = (m / total) * 2 * Math.PI;
  return (
    <div className="flex items-center gap-2" title={`Male ${m}% · Female ${f}%`}>
      <svg width={64} height={64} viewBox="0 0 64 64" role="img" aria-label={`Male ${m}%, female ${f}%`}>
        {m > 0 && <path d={arc(0, am)} fill="#60a5fa" />}
        {f > 0 && <path d={arc(am, 2 * Math.PI)} fill="#f472b6" />}
        <text x={32} y={30} fontSize={9} textAnchor="middle" fill="#2563eb" fontWeight={700}>♂{Math.round(m)}</text>
        <text x={32} y={41} fontSize={9} textAnchor="middle" fill="#db2777" fontWeight={700}>♀{Math.round(f)}</text>
      </svg>
      <div className="text-xs leading-tight">
        <div><span className="inline-block w-2 h-2 rounded-full mr-1" style={{background: '#60a5fa'}} />Male <b>{m}%</b></div>
        <div><span className="inline-block w-2 h-2 rounded-full mr-1" style={{background: '#f472b6'}} />Female <b>{f}%</b></div>
      </div>
    </div>
  );
}

function AgeScale({raw}: {raw?: string | null}) {
  const p = parseAgeRange(raw);
  if (!p || (p.min === undefined && p.max === undefined)) return <span className="text-xs opacity-50">Age not reported</span>;
  const W = 200, H = 46, L = 8, Rr = W - 8;
  const x = (a: number) => L + (Math.max(0, Math.min(100, a)) / 100) * (Rr - L);
  const x1 = p.min !== undefined ? x(p.min) : L, x2 = p.max !== undefined ? x(p.max) : Rr;
  const fmtA = (a: number) => String(Math.round(a));
  return (
    <div className="flex flex-col" title={`Age inclusion: ${raw}`}>
      <span className="text-[10px] opacity-60 leading-none">Age</span>
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Ages ${p.min !== undefined ? fmtA(p.min) : 'any'} to ${p.max !== undefined ? fmtA(p.max) : 'any'}`}>
        <line x1={L} x2={Rr} y1={26} y2={26} stroke="currentColor" strokeOpacity={0.2} strokeWidth={2} />
        {[0, 20, 40, 60, 80, 100].map(t => (
          <g key={t}><line x1={x(t)} x2={x(t)} y1={23} y2={29} stroke="currentColor" strokeOpacity={0.3} /><text x={x(t)} y={41} fontSize={8} textAnchor="middle" fill="currentColor" opacity={0.5}>{t}</text></g>
        ))}
        <line x1={x1} x2={x2} y1={26} y2={26} stroke="#2563eb" strokeWidth={6} opacity={0.85} />
        {p.min !== undefined && <><line x1={x1} x2={x1} y1={18} y2={34} stroke="#1e3a8a" strokeWidth={2} /><text x={x1} y={13} fontSize={10} fontWeight={600} textAnchor="middle" fill="currentColor">{fmtA(p.min)}</text></>}
        {p.max !== undefined && <><line x1={x2} x2={x2} y1={18} y2={34} stroke="#1e3a8a" strokeWidth={2} /><text x={x2} y={13} fontSize={10} fontWeight={600} textAnchor="middle" fill="currentColor">{fmtA(p.max)}</text></>}
        {p.min === undefined && <text x={x1 + 2} y={13} fontSize={9} fill="currentColor" opacity={0.6}>up to</text>}
        {p.max === undefined && <text x={x2 - 2} y={13} fontSize={9} textAnchor="end" fill="currentColor" opacity={0.6}>and older</text>}
        {p.median !== undefined && <circle cx={x(p.median)} cy={26} r={4} fill="#1e3a8a" stroke="white" strokeWidth={1.5} />}
      </svg>
    </div>
  );
}

// --------------------------------------------------------- variable detail

function VariableDetail({cohortId, name, v, onClose}: {cohortId: string; name: string; v: Variable; onClose: () => void}) {
  const rows: [string, any][] = [
    ['Label', v.var_label], ['Kind', variableKind(v)], ['Type', v.var_type], ['Units', v.units], ['Min / max', v.min || v.max ? `${v.min ?? '?'} – ${v.max ?? '?'}` : ''],
    ['Values', v.count != null ? `${fmt(v.count)} recorded${v.na ? `, ${fmt(v.na)} missing` : ''}` : ''], ['Visit', v.visit_concept_name || v.visits],
    ['Concept', v.concept_name ? `${v.concept_name}${v.concept_code ? ` (${v.concept_code})` : ''}` : 'not mapped to a standard concept'], ['OMOP domain', v.omop_domain], ['Definition', v.definition], ['Formula', v.formula],
  ];
  return (
    <div className="modal modal-open" onClick={onClose}>
      <div className="modal-box max-w-xl" onClick={e => e.stopPropagation()}>
        <div className="flex justify-between items-start gap-4">
          <div><h3 className="font-bold text-lg">{name}</h3><p className="text-sm opacity-60">{cohortId} · no summary statistics available</p></div>
          <button type="button" className="btn btn-sm btn-circle" aria-label="Close" onClick={onClose}>✕</button>
        </div>
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm mt-4">
          {rows.filter(([, x]) => x !== undefined && x !== null && x !== '').map(([k, x]) => (
            <React.Fragment key={k}><dt className="opacity-60">{k}</dt><dd>{String(x)}</dd></React.Fragment>
          ))}
        </dl>
        {v.categories?.length > 0 && (
          <div className="mt-4">
            <div className="text-sm font-semibold mb-1">Categories</div>
            <ul className="text-sm grid grid-cols-[auto_1fr] gap-x-3">
              {v.categories.map(cat => <React.Fragment key={cat.value}><li className="font-mono opacity-70">{cat.value}</li><li>{cat.label}{cat.mapped_label ? <span className="opacity-50"> → {cat.mapped_label}</span> : null}</li></React.Fragment>)}
            </ul>
          </div>
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------- overlay

/** The study's variables at a glance, above its list: a button per OMOP domain
 * and a small chart of the visits they were recorded at. Both filter the list. */
function VariableFacets({c, domains, setDomains, visits, setVisits}: {
  c: Cohort; domains: Set<string>; setDomains: (s: Set<string>) => void; visits: Set<string>; setVisits: (s: Set<string>) => void;
}) {
  const [allVisits, setAllVisits] = useState(false);
  const vars = useMemo(() => Object.values(c.variables || {}), [c]);
  const domainCounts = useMemo(() => {
    const m = new Map<string, number>();
    vars.forEach(v => { if (v.omop_domain) m.set(v.omop_domain, (m.get(v.omop_domain) || 0) + 1); });
    return Array.from(m.entries()).sort((a, b) => b[1] - a[1]);
  }, [vars]);
  // Visits of the variables in the chosen domains, as the list filters them (the value as written).
  const visitCounts = useMemo(() => {
    const m = new Map<string, number>();
    vars.forEach(v => { if (!domains.size || domains.has(v.omop_domain)) { const k = v.visits ?? ''; m.set(k, (m.get(k) || 0) + 1); } });
    return Array.from(m.entries()).sort((a, b) => b[1] - a[1]);
  }, [vars, domains]);
  const toggle = (set: Set<string>, k: string, apply: (s: Set<string>) => void) => { const n = new Set(set); if (n.has(k)) n.delete(k); else n.add(k); apply(n); };
  const max = Math.max(1, ...visitCounts.map(([, n]) => n));
  const shownVisits = allVisits ? visitCounts : visitCounts.slice(0, 8);
  return (
    <div className="mb-4 flex flex-col gap-3">
      <div className="flex flex-wrap gap-1.5" role="group" aria-label="OMOP domains">
        <button type="button" className={`btn btn-xs ${domains.size === 0 ? 'btn-neutral' : 'btn-ghost border-base-300'}`} onClick={() => setDomains(new Set())}>All domains</button>
        {domainCounts.map(([d, n]) => (
          <button key={d} type="button" aria-pressed={domains.has(d)} className={`btn btn-xs gap-1 ${domains.has(d) ? 'btn-primary' : 'btn-ghost border-base-300'}`} onClick={() => toggle(domains, d, setDomains)}>
            {d}<span className="opacity-70 font-normal tabular-nums">{fmt(n)}</span>
          </button>
        ))}
      </div>
      {visitCounts.length > 0 && (
        <div className="max-w-2xl">
          <div className="text-xs font-semibold opacity-70 mb-1">Variables by visit{domains.size ? ` (${Array.from(domains).join(', ')})` : ''} <span className="font-normal opacity-70">· click a bar to filter</span></div>
          <div className="grid grid-cols-[minmax(6rem,14rem)_1fr_auto] gap-x-2 gap-y-0.5 items-center text-xs">
            {shownVisits.map(([k, n]) => {
              const on = visits.has(k);
              return (
                <button key={k || '—'} type="button" aria-pressed={on} onClick={() => toggle(visits, k, setVisits)} className={`contents group`} title={`${k.trim() || 'Not specified'}: ${fmt(n)} variable${n === 1 ? '' : 's'}`}>
                  <span className={`truncate text-left ${on ? 'font-semibold text-primary' : 'opacity-80 group-hover:opacity-100'}`}>{k.trim() || 'Not specified'}</span>
                  <span className="h-2.5 rounded-full bg-base-200 overflow-hidden"><span className={`block h-full rounded-full ${on ? 'bg-primary' : 'bg-violet-400 group-hover:bg-violet-500'}`} style={{width: `${(100 * n) / max}%`}} /></span>
                  <span className="tabular-nums opacity-70 text-right">{fmt(n)}</span>
                </button>
              );
            })}
          </div>
          {visitCounts.length > 8 && <button type="button" className="text-xs link link-hover opacity-70 mt-1" onClick={() => setAllVisits(!allVisits)}>{allVisits ? 'Fewer visits' : `+${visitCounts.length - 8} more visits`}</button>}
        </div>
      )}
    </div>
  );
}

const has = (x: unknown) => x !== undefined && x !== null && String(x).trim() !== '' && String(x).trim().toLowerCase() !== 'not applicable';

/** A titled block of the overview; rendered only when it has content. Blocks
 * flow into two balanced columns (CSS columns), so neither side stays empty. */
function Section({title, children}: {title: string; children: React.ReactNode}) {
  return (
    <section className="break-inside-avoid mb-6">
      <h3 className="text-xs font-semibold uppercase tracking-wide opacity-60 mb-1.5">{title}</h3>
      <div className="text-sm">{children}</div>
    </section>
  );
}

function Fields({c, fields}: {c: Cohort; fields: [keyof Cohort, string][]}) {
  const rows = fields.filter(([f]) => has(c[f]));
  if (!rows.length) return null;
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
      {rows.map(([f, label]) => (
        <React.Fragment key={String(f)}><dt className="opacity-60">{label}</dt><dd className="whitespace-pre-line">{String(c[f]).split(';').map(x => x.trim()).filter(Boolean).join('\n')}</dd></React.Fragment>
      ))}
    </dl>
  );
}

const INCLUSION: [keyof Cohort, string][] = [
  ['health_status_inclusion', 'Health status'], ['clinically_relevant_exposure_inclusion', 'Exposure'], ['age_group_inclusion', 'Age'],
  ['sex_inclusion', 'Sex'], ['bmi_range_inclusion', 'BMI'], ['use_of_medication_inclusion', 'Medication'], ['ethnicity_inclusion', 'Ethnicity'],
  ['hospital_patient_inclusion', 'Hospital patients'], ['family_status_inclusion', 'Family status'],
];
const EXCLUSION: [keyof Cohort, string][] = [
  ['health_status_exclusion', 'Health status'], ['clinically_relevant_exposure_exclusion', 'Exposure'], ['bmi_range_exclusion', 'BMI'],
  ['limited_life_expectancy_exclusion', 'Life expectancy'], ['need_for_surgery_exclusion', 'Need for surgery'], ['surgical_procedure_history_exclusion', 'Surgical history'],
];
const POPULATION: [keyof Cohort, string][] = [
  ['study_type', 'Study type'], ['study_population', 'Population'], ['study_participants', 'Participants'], ['race_ethnicity', 'Race / ethnicity'],
  ['enrolled_with_diabetes', 'Enrolled with diabetes'], ['enrolled_with_cvd', 'Enrolled with CVD'], ['part_of_study', 'Part of'],
];
const DATA: [keyof Cohort, string][] = [
  ['data_collection_frequency', 'Data collection'], ['dataset_format', 'Dataset format'], ['coding_system', 'Coding system'],
  ['language', 'Language'], ['anonymisation_technique', 'Anonymisation'], ['available_data_types', 'Data types'],
];

function StudyOverlay({r, actives, onClose, onVar, hasStats}: {r: Result; actives: Active[]; onClose: () => void; onVar: (name: string) => void; hasStats: (name: string) => boolean}) {
  const c = r.c;
  const nVars = Object.keys(c.variables || {}).length;
  const [tab, setTab] = useState<'overview' | 'variables'>('overview');
  const [q, setQ] = useState('');
  const [domains, setDomains] = useState<Set<string>>(new Set());
  const [types, setTypes] = useState<Set<string>>(new Set());
  const [cats, setCats] = useState<Set<string>>(new Set());
  const [visits, setVisits] = useState<Set<string>>(new Set());
  const resetFilters = () => { setDomains(new Set()); setTypes(new Set()); setCats(new Set()); setVisits(new Set()); };
  const filtering = q.trim() !== '' || domains.size + types.size + cats.size + visits.size > 0;
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    document.addEventListener('keydown', key);
    const prev = document.body.style.overflow; document.body.style.overflow = 'hidden';
    return () => { document.removeEventListener('keydown', key); document.body.style.overflow = prev; };
  }, [onClose]);
  const icd = cohortIcd10Entries(c);
  const bound = actives.length ? participantsBound(r, actives) : null;
  const n = participants(c);
  const terms = q.trim().split(/\s+/).filter(Boolean);
  const facts: [string, React.ReactNode][] = [
    ['Design', c.study_design || '—'],
    ['Participants', n ? fmt(n) : '—'],
    ['Study period', `${c.study_start || '?'} – ${c.study_end || (String(c.study_ongoing).toLowerCase().startsWith('y') ? 'ongoing' : '?')}`],
    ['Location', c.population_location || '—'],
    ['Data dictionary', nVars ? `${fmt(nVars)} variables` : 'not uploaded'],
  ];
  return (
    <div className="fixed inset-0 z-40 bg-black/40 flex items-start justify-center p-4 md:p-10" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-label={c.cohort_id} className="bg-base-100 rounded-2xl shadow-2xl w-full max-w-6xl max-h-full flex flex-col overflow-hidden" onClick={e => e.stopPropagation()}>
        <header className="flex items-start gap-4 px-6 pt-5 pb-3 border-b border-base-300">
          <div className="min-w-0">
            <h2 className="text-2xl font-semibold">{c.cohort_id}</h2>
            <p className="text-sm opacity-70">{c.institution}</p>
          </div>
          <div className="tabs tabs-boxed ml-auto">
            <button type="button" className={`tab ${tab === 'overview' ? 'tab-active' : ''}`} onClick={() => setTab('overview')}>Overview</button>
            <button type="button" className={`tab ${tab === 'variables' ? 'tab-active' : ''}`} onClick={() => setTab('variables')}>Variables ({fmt(nVars)})</button>
          </div>
          <button type="button" className="btn btn-sm btn-circle" aria-label="Close" onClick={onClose}>✕</button>
        </header>

        {tab === 'overview' && (
          <div className="overflow-y-auto px-6 py-5">
            {/* Key facts, across the full width */}
            <div className="grid gap-3 mb-6" style={{gridTemplateColumns: 'repeat(auto-fill, minmax(11rem, 1fr))'}}>
              {facts.map(([label, value]) => (
                <div key={label} className="rounded-xl bg-base-200 px-3 py-2">
                  <div className="text-[11px] opacity-60">{label}</div>
                  <div className="text-sm font-medium leading-snug">{value}</div>
                </div>
              ))}
              <div className="rounded-xl bg-base-200 px-3 py-2 flex items-center"><SexDonut male={c.male_percentage} female={c.female_percentage} /></div>
              <div className="rounded-xl bg-base-200 px-3 py-2 flex items-center"><AgeScale raw={c.age_group_inclusion} /></div>
            </div>

            <div className="md:columns-2 gap-10">
              {actives.length > 0 && (
                <Section title={r.band === 'full' ? 'Meets every criterion' : `Meets ${r.met} of ${actives.length} criteria`}>
                  {bound && <p className="mb-2"><b>At most {fmt(bound.value)}</b> participants can have {bound.parts.length > 1 ? `all ${bound.parts.length} selected measures` : 'the selected measure'} recorded.</p>}
                  <div className="flex flex-col gap-2">{actives.map(a => <Matches key={a.id} active={a} e={r.evals[a.id]} c={c} hasStats={hasStats} onVar={onVar} />)}</div>
                </Section>
              )}
              {(icd.length > 0 || has(c.morbidity)) && (
                <Section title="Morbidity">
                  {has(c.morbidity) && <p className="mb-1.5">{c.morbidity}</p>}
                  <div className="flex flex-wrap gap-1">{icd.map(e => <span key={e.key} className="badge badge-sm bg-amber-100 text-amber-800 border-amber-200">{e.term}{e.code ? ` · ${e.code}` : ''}</span>)}</div>
                </Section>
              )}
              {has(c.study_objective) && <Section title="Objective"><p className="leading-relaxed">{c.study_objective}</p></Section>}
              {(has(c.primary_outcome_spec) || has(c.secondary_outcome_spec)) && (
                <Section title="Outcomes"><Fields c={c} fields={[['primary_outcome_spec', 'Primary'], ['secondary_outcome_spec', 'Secondary']]} /></Section>
              )}
              {(has(c.interventions) || has(c.comparator)) && (
                <Section title="Interventions"><Fields c={c} fields={[['interventions', 'Intervention'], ['comparator', 'Comparator']]} /></Section>
              )}
              {INCLUSION.some(([f]) => has(c[f])) && <Section title="Inclusion criteria"><Fields c={c} fields={INCLUSION} /></Section>}
              {EXCLUSION.some(([f]) => has(c[f])) && <Section title="Exclusion criteria"><Fields c={c} fields={EXCLUSION} /></Section>}
              {POPULATION.some(([f]) => has(c[f])) && <Section title="Population"><Fields c={c} fields={POPULATION} /></Section>}
              {DATA.some(([f]) => has(c[f])) && <Section title="Data collection"><Fields c={c} fields={DATA} /></Section>}
              <Section title="Contacts">
                <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
                  {(c.pi || c.administrator) && <><dt className="opacity-60">PI</dt><dd>{c.pi || c.administrator}{(c.pi_email || c.administrator_email) && <> · <a className="link" href={`mailto:${c.pi_email || c.administrator_email}`}>{c.pi_email || c.administrator_email}</a></>}</dd></>}
                  {(c.data_provider || c.study_contact_person) && <><dt className="opacity-60">Data provider</dt><dd>{c.data_provider || c.study_contact_person}{(c.data_provider_email || c.study_contact_person_email) && <> · <a className="link" href={`mailto:${c.data_provider_email || c.study_contact_person_email}`}>{c.data_provider_email || c.study_contact_person_email}</a></>}</dd></>}
                  {!(c.pi || c.administrator || c.data_provider || c.study_contact_person) && <dd className="opacity-60 col-span-2">No contact given</dd>}
                </dl>
              </Section>
              <Section title="Files">
                <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
                  <dt className="opacity-60">Data dictionary</dt><dd>{c.dictionary_updated_at ? `updated ${isoToDmy(c.dictionary_updated_at)}` : nVars ? 'date not available' : 'not uploaded'}</dd>
                  <dt className="opacity-60">Variable profiling</dt><dd>{c.eda_version ? `${c.eda_version}${c.eda_updated_at ? `, ${isoToDmy(c.eda_updated_at)}` : ''}` : 'none'}</dd>
                  <dt className="opacity-60">Shuffled sample</dt><dd>{c.shuffled_sample_generated_at ? isoToDmy(c.shuffled_sample_generated_at) : 'none'}</dd>
                </dl>
              </Section>
              {(c.references || []).length > 0 && (
                <Section title="References">
                  <ul className="flex flex-col gap-0.5">{(c.references || []).map(ref => <li key={ref} className="truncate"><a className="link" href={ref} target="_blank" rel="noopener noreferrer">{ref}</a></li>)}</ul>
                </Section>
              )}
            </div>
          </div>
        )}

        {tab === 'variables' && (
          <div className="flex flex-col min-h-0 flex-1">
            <div className="flex items-center gap-2 px-6 py-3 border-b border-base-300 bg-base-100">
              <input autoFocus className="input input-bordered input-sm flex-1" placeholder="Search the variables: name, label, concept or category"
                     value={q} onChange={e => setQ(e.target.value)} aria-label="Search the variables" disabled={!nVars} />
              <button type="button" className="btn btn-sm" disabled={!filtering} onClick={() => { setQ(''); resetFilters(); }} title="Clear the search and every filter">Clear</button>
            </div>
            <div className="overflow-y-auto px-6 py-4">
              {nVars > 0 && <VariableFacets c={c} domains={domains} setDomains={setDomains} visits={visits} setVisits={setVisits} />}
              {nVars ? (
                <VariablesList cohortId={c.cohort_id}
                               searchFilters={{searchQuery: q, searchMode: 'and', searchTerms: terms, searchScope: 'variables'}}
                               selectedOMOPDomains={domains} selectedDataTypes={types} selectedCategoryTypes={cats} selectedVisitTypes={visits}
                               onOMOPDomainsChange={setDomains} onDataTypesChange={setTypes} onCategoryTypesChange={setCats} onVisitTypesChange={setVisits}
                               onResetFilters={resetFilters} />
              ) : (
                <p className="opacity-60 text-sm">This cohort has no data dictionary uploaded yet, so there are no variables to show.</p>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
