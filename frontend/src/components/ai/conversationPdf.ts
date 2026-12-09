// PDF export of an iCARE-AI conversation, generated in the browser.
//
// Why in the browser: the charts of a conversation are the original EDA graphs
// behind the 📊[cohort::variable] markers in the answers, and those PNGs are
// served by this Next.js app (/api/variable-graph), not by the backend; the
// rules that decide which markers are real charts (the turn's search results
// flagged the variable with an EDA) and how answers' markdown reads also live
// here. The open conversation may not be saved yet either. So the frontend
// already holds everything the file needs; the backend has no PDF stack.
//
// The library is pdfmake, pinned to an exact version in package.json and
// imported only when a PDF is made (it carries its fonts, ~1 MB). Its text is
// real text, so the PDF's text is selectable and searchable.
import {ChatMessage} from './chatClient';

// ---- Charts ----------------------------------------------------------------

export interface ConversationChart {
  key: string; // "cohort::var", lower-cased
  cohortId: string;
  varName: string;
  imageUrl: string;
  // Index of the message whose exported text first shows the chart.
  messageIndex: number;
}

const MARKER_RE = /📊\[([^\[\]\n]+?)::([^\[\]\n]+?)\]/g;
const chartKey = (c: string, v: string) => `${c.trim()}::${v.trim()}`.toLowerCase();

export function chartImageUrl(cohortId: string, varName: string): string {
  return `/api/variable-graph/${encodeURIComponent(cohortId.trim())}/${encodeURIComponent(varName.trim().toLowerCase())}`;
}

// Markers are trusted only for variables the turn's searches flagged with an
// EDA, exactly as the chat shows them (MessageList's validEda).
function validEdaKeys(messages: ChatMessage[]): Set<string> {
  const valid = new Set<string>();
  messages.forEach(m =>
    (m.searches || []).forEach(run =>
      run.cohorts.forEach(c =>
        (c.variables || []).forEach(v => {
          if (v.has_eda) valid.add(chartKey(c.cohort_id, v.var_name));
        })
      )
    )
  );
  return valid;
}

// The text a message contributes to the PDF: the detailed answer (the chat's
// default view), else its summary, else the plain content.
export function exportedText(m: ChatMessage): string {
  if (m.role === 'assistant' && !m.followup) return m.detailed || m.summary || m.content || '';
  return m.content || '';
}

const exportedMessages = (messages: ChatMessage[]) =>
  messages.map((m, i) => ({m, i})).filter(({m}) => m.role === 'user' || m.role === 'assistant');

// Every distinct chart of the conversation, in the order it first appears.
export function collectCharts(messages: ChatMessage[]): ConversationChart[] {
  const valid = validEdaKeys(messages);
  const seen = new Set<string>();
  const charts: ConversationChart[] = [];
  exportedMessages(messages).forEach(({m, i}) => {
    if (m.role !== 'assistant') return;
    for (const match of Array.from(exportedText(m).matchAll(MARKER_RE))) {
      const key = chartKey(match[1], match[2]);
      if (!valid.has(key) || seen.has(key)) continue;
      seen.add(key);
      const cohortId = match[1].trim();
      const varName = match[2].trim();
      charts.push({key, cohortId, varName, imageUrl: chartImageUrl(cohortId, varName), messageIndex: i});
    }
  });
  return charts;
}

// ---- Dates -----------------------------------------------------------------

const pad = (n: number) => String(n).padStart(2, '0');

// dd.mm.yyyy (and HH:MM), the explorer's day-first format.
export function fmtDayFirst(iso: string | null | undefined, withTime = true): string {
  if (!iso) return '';
  const d = new Date(iso);
  if (isNaN(d.getTime())) return iso;
  const day = `${pad(d.getDate())}.${pad(d.getMonth() + 1)}.${d.getFullYear()}`;
  return withTime ? `${day}, ${pad(d.getHours())}:${pad(d.getMinutes())}` : day;
}

export function conversationTitle(messages: ChatMessage[], fallback = 'iCARE-AI conversation'): string {
  const first = messages.find(m => m.role === 'user')?.content?.trim();
  if (!first) return fallback;
  const oneLine = first.replace(/\s+/g, ' ');
  return oneLine.length > 140 ? `${oneLine.slice(0, 137)}…` : oneLine;
}

// ---- Markdown → pdfmake ----------------------------------------------------

type Content = any;
type Inline = string | {text: any; bold?: boolean; italics?: boolean; style?: string; background?: string; color?: string};

// Roboto (pdfmake's font) has no emoji; leave them out rather than print boxes.
const cleanText = (s: string) =>
  s
    .replace(/[   ]/g, ' ')
    .replace(/<br\s*\/?>/gi, ' ')
    .replace(/[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{FE0F}\u{200D}]/gu, '');

type FigureRef = (cohortId: string, varName: string) => string | null;

// Inline markdown: `code`, **bold**, *italic* and chart markers (which become
// "[Fig. N]" for an embedded chart and disappear otherwise).
function inline(text: string, figureRef: FigureRef): Inline[] {
  const out: Inline[] = [];
  const re = /`([^`\n]+)`|\*\*([^*]+)\*\*|(^|[^*\w])\*([^*\n]+)\*(?![\w*])|📊\[([^\[\]\n]+?)::([^\[\]\n]+?)\]/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    let start = m.index;
    if (m[4] !== undefined) start += (m[3] || '').length; // italics: keep the char before the '*'
    if (start > last) out.push(cleanText(text.slice(last, start)));
    if (m[1] !== undefined) out.push({text: cleanText(m[1]), style: 'code', background: '#f1f5f9'});
    else if (m[2] !== undefined) out.push({text: inline(m[2], figureRef), bold: true});
    else if (m[4] !== undefined) out.push({text: inline(m[4], figureRef), italics: true});
    else {
      const ref = figureRef(m[5], m[6]);
      if (ref) out.push({text: ref, color: '#1d4ed8'});
    }
    last = re.lastIndex;
  }
  if (last < text.length) out.push(cleanText(text.slice(last)));
  return out.filter(x => (typeof x === 'string' ? x.length > 0 : true));
}

const isTableRow = (l: string) => /^\s*\|.*\|\s*$/.test(l);
const isTableSeparator = (l: string) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(l);
const splitRow = (l: string) =>
  l
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map(c => c.trim());

function tableBlock(rows: string[], figureRef: FigureRef): Content {
  const hasHeader = rows.length > 1 && isTableSeparator(rows[1]);
  const cells = rows.filter(r => !isTableSeparator(r)).map(splitRow);
  const cols = Math.max(...cells.map(r => r.length));
  const body = cells.map((r, ri) =>
    Array.from({length: cols}, (_x, ci) => ({
      text: inline(r[ci] || '', figureRef),
      bold: hasHeader && ri === 0,
      fillColor: hasHeader && ri === 0 ? '#eff6ff' : undefined,
      fontSize: 8.5
    }))
  );
  return {
    table: {headerRows: hasHeader ? 1 : 0, widths: Array(cols).fill('*'), body, dontBreakRows: true},
    layout: {
      hLineColor: () => '#cbd5e1',
      vLineColor: () => '#cbd5e1',
      hLineWidth: () => 0.5,
      vLineWidth: () => 0.5,
      paddingTop: () => 2,
      paddingBottom: () => 2
    },
    margin: [0, 3, 0, 6]
  };
}

// Block markdown, as the chat renders it: fenced code, tables, headings,
// bullet and numbered lists, paragraphs. `afterBlock` is called with the raw
// text of each block so charts can be placed right after the block that
// mentions them.
function markdownBlocks(text: string, figureRef: FigureRef, afterBlock: (raw: string) => Content[]): Content[] {
  const out: Content[] = [];
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  let list: {ordered: boolean; items: Content[]; raw: string} | null = null;
  let para: string[] = [];
  const flushPara = () => {
    if (!para.length) return;
    const raw = para.join('\n');
    out.push({text: inline(para.join('\n'), figureRef), margin: [0, 0, 0, 5]});
    out.push(...afterBlock(raw));
    para = [];
  };
  const flushList = () => {
    if (!list) return;
    out.push(
      list.ordered ? {ol: list.items, margin: [0, 0, 0, 5]} : {ul: list.items, margin: [0, 0, 0, 5]}
    );
    out.push(...afterBlock(list.raw));
    list = null;
  };
  const flush = () => {
    flushPara();
    flushList();
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fence = line.match(/^\s*```/);
    if (fence) {
      flush();
      const body: string[] = [];
      i++;
      while (i < lines.length && !/^\s*```/.test(lines[i])) body.push(lines[i++]);
      out.push({
        table: {widths: ['*'], body: [[{text: cleanText(body.join('\n')) || ' ', style: 'code', preserveLeadingSpaces: true}]]},
        layout: {
          fillColor: () => '#f1f5f9',
          hLineColor: () => '#cbd5e1',
          vLineColor: () => '#cbd5e1',
          hLineWidth: () => 0.5,
          vLineWidth: () => 0.5,
          paddingLeft: () => 6,
          paddingRight: () => 6,
          paddingTop: () => 4,
          paddingBottom: () => 4
        },
        margin: [0, 2, 0, 6]
      });
      continue;
    }
    if (isTableRow(line) && i + 1 < lines.length && (isTableRow(lines[i + 1]) || isTableSeparator(lines[i + 1]))) {
      flush();
      const block: string[] = [];
      while (i < lines.length && (isTableRow(lines[i]) || isTableSeparator(lines[i]))) block.push(lines[i++]);
      i--;
      out.push(tableBlock(block, figureRef));
      out.push(...afterBlock(block.join('\n')));
      continue;
    }
    const heading = line.match(/^\s*(#{1,6})\s+(.*)$/);
    if (heading) {
      flush();
      const level = heading[1].length;
      out.push({text: inline(heading[2], figureRef), style: level <= 2 ? 'h2' : 'h3'});
      out.push(...afterBlock(heading[2]));
      continue;
    }
    const bullet = line.match(/^(\s*)[-*+]\s+(.*)$/);
    const numbered = line.match(/^(\s*)\d+[.)]\s+(.*)$/);
    if (bullet || numbered) {
      flushPara();
      const ordered = !!numbered && !bullet;
      const content = (bullet || numbered)![2];
      if (list && list.ordered !== ordered) flushList();
      if (!list) list = {ordered, items: [], raw: ''};
      list.items.push({text: inline(content, figureRef), margin: [0, 0, 0, 1.5]});
      list.raw += `${content}\n`;
      continue;
    }
    if (line.trim() === '') {
      flush();
      continue;
    }
    // A continuation line of a list item stays in that item.
    if (list && /^\s{2,}\S/.test(line)) {
      const lastItem = list.items[list.items.length - 1];
      lastItem.text = [...lastItem.text, ' ', ...inline(line.trim(), figureRef)];
      list.raw += `${line}\n`;
      continue;
    }
    flushList();
    para.push(line.trim());
  }
  flush();
  return out;
}

// ---- Images ----------------------------------------------------------------

export interface LoadedImage {
  dataUrl: string;
  width: number;
  height: number;
}

export async function loadChartImage(url: string): Promise<LoadedImage | null> {
  try {
    const res = await fetch(url, {credentials: 'include'});
    if (!res.ok) return null;
    const blob = await res.blob();
    if (!/^image\/(png|jpe?g)/.test(blob.type)) return null;
    const dataUrl: string = await new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(String(r.result));
      r.onerror = () => reject(r.error);
      r.readAsDataURL(blob);
    });
    const size: {width: number; height: number} = await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve({width: img.naturalWidth, height: img.naturalHeight});
      img.onerror = () => reject(new Error('image'));
      img.src = dataUrl;
    });
    return {dataUrl, ...size};
  } catch {
    return null;
  }
}

// ---- The document ----------------------------------------------------------

const PAGE_WIDTH = 515; // A4 width minus 40pt margins
const MAX_IMG_HEIGHT = 420;

export async function exportConversationPdf(opts: {
  messages: ChatMessage[];
  title?: string;
  startedAt?: string | null;
  // Charts to embed (keys from collectCharts); every other chart is left out.
  chosen: Set<string>;
}): Promise<{missing: string[]}> {
  const {messages, chosen} = opts;
  const title = opts.title || conversationTitle(messages);
  const charts = collectCharts(messages).filter(c => chosen.has(c.key));

  // Fetch the chosen charts; ones that can't be loaded are reported back.
  const images = new Map<string, LoadedImage>();
  const missing: string[] = [];
  await Promise.all(
    charts.map(async c => {
      const img = await loadChartImage(c.imageUrl);
      if (img) images.set(c.key, img);
      else missing.push(`${c.varName} (${c.cohortId})`);
    })
  );
  const docDefinition = buildDocDefinition({messages, title, startedAt: opts.startedAt, charts, images});

  const pdfMakeMod: any = await import('pdfmake/build/pdfmake');
  const fontsMod: any = await import('pdfmake/build/vfs_fonts');
  const pdfMake = pdfMakeMod.default || pdfMakeMod;
  const fonts = fontsMod.default || fontsMod;
  pdfMake.vfs = fonts?.pdfMake?.vfs || fonts?.vfs || fonts;

  const day = fmtDayFirst(opts.startedAt || new Date().toISOString(), false) || 'conversation';
  await new Promise<void>(resolve => {
    pdfMake.createPdf(docDefinition).download(`iCARE-AI conversation ${day}.pdf`, () => resolve());
  });
  return {missing};
}

// The pdfmake document: title and dates, then each question and answer in
// order, with the loaded charts placed after the block that first mentions them.
export function buildDocDefinition(opts: {
  messages: ChatMessage[];
  title: string;
  startedAt?: string | null;
  charts: ConversationChart[];
  images: Map<string, LoadedImage>;
}): any {
  const {messages, title, charts, images} = opts;
  const embedded = charts.filter(c => images.has(c.key));
  const figNo = new Map(embedded.map((c, i) => [c.key, i + 1]));
  const placed = new Set<string>();

  const figureRef: FigureRef = (c, v) => {
    const n = figNo.get(chartKey(c, v));
    return n ? `[Fig. ${n}]` : null;
  };
  // A chart goes right after the first block (paragraph, list, table…) that mentions it.
  const afterBlock = (raw: string): Content[] => {
    const figs: Content[] = [];
    for (const match of Array.from(raw.matchAll(MARKER_RE))) {
      const key = chartKey(match[1], match[2]);
      const img = images.get(key);
      if (!img || placed.has(key)) continue;
      placed.add(key);
      const w0 = img.width * 0.75; // px → pt
      const h0 = img.height * 0.75;
      const scale = Math.min(1, PAGE_WIDTH / w0, MAX_IMG_HEIGHT / h0);
      figs.push({
        stack: [
          {image: img.dataUrl, width: w0 * scale, height: h0 * scale, alignment: 'center'},
          {
            text: `Fig. ${figNo.get(key)}: EDA graph of ${match[2].trim()} (${match[1].trim()})`,
            style: 'caption'
          }
        ],
        unbreakable: true,
        margin: [0, 4, 0, 8]
      });
    }
    return figs;
  };

  const content: Content[] = [
    {text: title, style: 'title'},
    {
      text: [
        'iCARE-AI conversation',
        opts.startedAt ? ` · started ${fmtDayFirst(opts.startedAt)}` : '',
        ` · exported ${fmtDayFirst(new Date().toISOString())}`
      ].join(''),
      style: 'meta'
    },
    {canvas: [{type: 'line', x1: 0, y1: 0, x2: PAGE_WIDTH, y2: 0, lineWidth: 0.5, lineColor: '#cbd5e1'}], margin: [0, 4, 0, 10]}
  ];

  let q = 0;
  exportedMessages(messages).forEach(({m}) => {
    const text = exportedText(m).trim();
    if (!text) return;
    if (m.role === 'user') {
      q++;
      content.push({text: `Question ${q}`, style: 'qLabel'});
      content.push({
        table: {widths: ['*'], body: [[{text: cleanText(text), margin: [2, 2, 2, 2]}]]},
        layout: {fillColor: () => '#eff6ff', hLineWidth: () => 0, vLineWidth: () => 0, paddingLeft: () => 8, paddingRight: () => 8, paddingTop: () => 5, paddingBottom: () => 5},
        margin: [0, 0, 0, 8]
      });
      return;
    }
    const label = m.followup
      ? 'Follow-up based on summary statistics'
      : m.clarify
        ? 'Request for disambiguation'
        : 'Answer';
    content.push({text: label, style: 'aLabel'});
    content.push(...markdownBlocks(text, figureRef, afterBlock));
    content.push({text: '', margin: [0, 0, 0, 8]});
  });

  return {
    pageSize: 'A4',
    pageMargins: [40, 40, 40, 50],
    info: {title, creator: 'iCARE4CVD cohort explorer', subject: 'iCARE-AI conversation'},
    content,
    footer: (page: number, pages: number) => ({
      text: `${title.length > 80 ? title.slice(0, 77) + '…' : title} · page ${page} of ${pages}`,
      alignment: 'center',
      fontSize: 7.5,
      color: '#94a3b8',
      margin: [40, 15, 40, 0]
    }),
    defaultStyle: {font: 'Roboto', fontSize: 9.5, lineHeight: 1.25, color: '#1e293b'},
    styles: {
      title: {fontSize: 16, bold: true, margin: [0, 0, 0, 4]},
      meta: {fontSize: 8.5, color: '#64748b'},
      qLabel: {fontSize: 8, bold: true, color: '#1e3a8a', margin: [0, 6, 0, 2]},
      aLabel: {fontSize: 8, bold: true, color: '#475569', margin: [0, 2, 0, 3]},
      h2: {fontSize: 11.5, bold: true, margin: [0, 6, 0, 3]},
      h3: {fontSize: 10.5, bold: true, margin: [0, 5, 0, 2]},
      code: {fontSize: 8.5, color: '#0f172a'},
      caption: {fontSize: 8, italics: true, color: '#64748b', alignment: 'center', margin: [0, 3, 0, 0]}
    }
  };
}
