'use client';

// "Export PDF" for an iCARE-AI conversation: a button that opens a dialogue
// where the user picks which of the conversation's charts (the EDA graphs
// behind the 📊 markers in the answers) go into the file — a checkbox per
// chart with a small preview, plus select all / none — and then downloads the
// PDF (components/ai/conversationPdf.ts). Used for the conversation open on
// the AI page and for each past conversation; a past one is fetched when its
// button is clicked (`load`).
import React, {useMemo, useState} from 'react';
import {FileText, X} from 'react-feather';
import {ChatMessage, ConversationDetail} from './chatClient';
import {ConversationChart, collectCharts, conversationTitle, exportConversationPdf, fmtDayFirst} from './conversationPdf';
import {goToLogin} from '@/components/LoginPrompt';

type Source = {messages: ChatMessage[]; startedAt?: string | null};

function ChartOption({
  chart,
  checked,
  broken,
  onToggle,
  onBroken
}: {
  chart: ConversationChart;
  checked: boolean;
  broken: boolean;
  onToggle: () => void;
  onBroken: () => void;
}) {
  return (
    <label
      className={`flex items-center gap-3 rounded-xl border px-3 py-2 transition-colors ${
        broken
          ? 'border-base-300 opacity-60 cursor-not-allowed'
          : checked
            ? 'border-blue-300 bg-blue-50 cursor-pointer'
            : 'border-base-300 hover:border-blue-300 cursor-pointer'
      }`}
    >
      <input
        type="checkbox"
        className="checkbox checkbox-sm checkbox-primary"
        checked={checked && !broken}
        disabled={broken}
        onChange={onToggle}
      />
      <div className="w-28 h-16 shrink-0 rounded-md bg-white border border-base-200 flex items-center justify-center overflow-hidden">
        {broken ? (
          <span className="text-[10px] text-base-content/50 text-center px-1">Graph not available</span>
        ) : (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={chart.imageUrl}
            alt={`EDA graph of ${chart.varName}`}
            loading="lazy"
            className="max-w-full max-h-full object-contain"
            onError={onBroken}
          />
        )}
      </div>
      <div className="min-w-0">
        <div className="font-mono text-sm font-semibold truncate">{chart.varName}</div>
        <div className="text-xs text-base-content/60">{chart.cohortId}</div>
      </div>
    </label>
  );
}

function ExportDialog({source, title, onClose}: {source: Source; title?: string; onClose: () => void}) {
  const charts = useMemo(() => collectCharts(source.messages), [source.messages]);
  const [chosen, setChosen] = useState<Set<string>>(() => new Set(charts.map(c => c.key)));
  const [broken, setBroken] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [missing, setMissing] = useState<string[] | null>(null);
  const docTitle = title || conversationTitle(source.messages);

  const usable = charts.filter(c => !broken.has(c.key));
  const nChosen = usable.filter(c => chosen.has(c.key)).length;
  const toggle = (key: string) =>
    setChosen(prev => {
      const next = new Set(prev);
      next.has(key) ? next.delete(key) : next.add(key);
      return next;
    });

  const run = async () => {
    setBusy(true);
    setError(null);
    setMissing(null);
    try {
      const keys = new Set(usable.filter(c => chosen.has(c.key)).map(c => c.key));
      const res = await exportConversationPdf({messages: source.messages, title: docTitle, startedAt: source.startedAt, chosen: keys});
      if (res.missing.length) setMissing(res.missing);
      else onClose();
    } catch (err: any) {
      setError(err?.message || 'The PDF could not be created.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="fixed inset-0 z-[60] flex items-center justify-center p-4" onClick={busy ? undefined : onClose}>
      <div className="absolute inset-0 bg-black/40" />
      <div
        className="relative bg-base-100 rounded-2xl shadow-xl w-full max-w-xl max-h-[85vh] flex flex-col"
        onClick={e => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-label="Export the conversation as PDF"
      >
        <div className="flex items-start justify-between gap-3 px-5 pt-4 pb-3 border-b border-base-300">
          <div className="min-w-0">
            <h3 className="font-bold flex items-center gap-2">
              <FileText size={17} /> Export as PDF
            </h3>
            <p className="text-xs text-base-content/60 mt-0.5 truncate" title={docTitle}>
              {docTitle}
              {source.startedAt ? ` · ${fmtDayFirst(source.startedAt)}` : ''}
            </p>
          </div>
          <button className="btn btn-sm btn-ghost btn-circle" onClick={onClose} disabled={busy} aria-label="Close">
            <X size={18} />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-5 py-3">
          {charts.length === 0 ? (
            <p className="text-sm text-base-content/60 py-4">
              This conversation has no charts. The PDF holds every question and answer in order.
            </p>
          ) : (
            <>
              <div className="flex items-center justify-between mb-2">
                <span className="text-sm">
                  Charts to embed: <b>{nChosen}</b> of {usable.length}
                </span>
                <span className="flex gap-1">
                  <button
                    className="btn btn-xs btn-ghost"
                    onClick={() => setChosen(new Set(charts.map(c => c.key)))}
                    disabled={busy}
                  >
                    Select all
                  </button>
                  <button className="btn btn-xs btn-ghost" onClick={() => setChosen(new Set())} disabled={busy}>
                    Select none
                  </button>
                </span>
              </div>
              <p className="text-xs text-base-content/50 mb-3">
                Each chosen chart is placed where it first appears in the answers; the others are left out.
              </p>
              <div className="space-y-2">
                {charts.map(c => (
                  <ChartOption
                    key={c.key}
                    chart={c}
                    checked={chosen.has(c.key)}
                    broken={broken.has(c.key)}
                    onToggle={() => toggle(c.key)}
                    onBroken={() => setBroken(prev => new Set(prev).add(c.key))}
                  />
                ))}
              </div>
            </>
          )}
          {missing && (
            <div className="alert alert-warning text-sm mt-3">
              The PDF was saved, without these charts, which could not be loaded: {missing.join(', ')}.
            </div>
          )}
          {error && <div className="alert alert-error text-sm mt-3">{error}</div>}
        </div>

        <div className="flex justify-end gap-2 px-5 py-3 border-t border-base-300">
          <button className="btn btn-sm btn-ghost" onClick={onClose} disabled={busy}>
            {missing ? 'Close' : 'Cancel'}
          </button>
          <button
            className="btn btn-sm gap-2 bg-blue-100 text-blue-900 hover:bg-blue-200 border-blue-300"
            onClick={run}
            disabled={busy}
          >
            {busy ? <span className="loading loading-spinner loading-xs" /> : <FileText size={14} />}
            {busy ? 'Creating the PDF…' : 'Export PDF'}
          </button>
        </div>
      </div>
    </div>
  );
}

// The button. Either give the conversation (`messages`, `startedAt`) or a
// `load` that fetches it (past conversations), which may fail with a status.
export default function ExportConversationPdf({
  messages,
  startedAt,
  load,
  title,
  disabled,
  compact,
  className
}: {
  messages?: ChatMessage[];
  startedAt?: string | null;
  load?: () => Promise<ConversationDetail>;
  title?: string;
  disabled?: boolean;
  // Icon-only (for list rows).
  compact?: boolean;
  className?: string;
}) {
  const [source, setSource] = useState<Source | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [signedOut, setSignedOut] = useState(false);

  const open = async (e: React.MouseEvent) => {
    e.stopPropagation();
    setError(null);
    if (messages) {
      setSource({messages, startedAt});
      return;
    }
    if (!load) return;
    setLoading(true);
    try {
      const d = await load();
      setSource({messages: Array.isArray(d.messages) ? d.messages : [], startedAt: d.started_at});
    } catch (err: any) {
      if (err?.status === 401 || err?.status === 403) setSignedOut(true);
      else setError(err?.message || 'The conversation could not be loaded.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <button
        type="button"
        className={
          className ||
          (compact
            ? 'btn btn-ghost btn-xs btn-square text-base-content/50 hover:text-blue-900'
            : 'btn btn-sm btn-ghost gap-1.5')
        }
        title="Export this conversation as a PDF"
        aria-label="Export PDF"
        disabled={disabled || loading}
        onClick={open}
      >
        {loading ? <span className="loading loading-spinner loading-xs" /> : <FileText size={compact ? 14 : 15} />}
        {!compact && 'Export PDF'}
      </button>
      {(error || signedOut) && (
        <div
          className="fixed inset-0 z-[60] flex items-center justify-center p-4"
          onClick={e => {
            e.stopPropagation();
            setError(null);
            setSignedOut(false);
          }}
        >
          <div className="absolute inset-0 bg-black/40" />
          <div className="relative bg-base-100 rounded-2xl shadow-xl max-w-sm w-full p-5 text-sm" onClick={e => e.stopPropagation()}>
            {signedOut ? (
              <a
                href="#"
                className="text-red-500 underline underline-offset-2 hover:text-red-700"
                onClick={e => {
                  e.preventDefault();
                  goToLogin();
                }}
              >
                Your session has ended. Sign in again to export this conversation.
              </a>
            ) : (
              <p className="text-error">{error}</p>
            )}
            <div className="flex justify-end mt-4">
              <button
                className="btn btn-sm"
                onClick={() => {
                  setError(null);
                  setSignedOut(false);
                }}
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
      {source && <ExportDialog source={source} title={title} onClose={() => setSource(null)} />}
    </>
  );
}
