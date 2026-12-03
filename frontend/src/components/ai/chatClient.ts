// Shared client + helpers for the experimental AI chat pages.
import {apiUrl} from '@/utils';
import {Cohort} from '@/types';

export type Role = 'user' | 'assistant' | 'system';

export interface ChatMessage {
  role: Role;
  content: string;
  // Assistant turns are answered twice — once briefly, once in depth — and the
  // bubble lets the user toggle between the two variants.
  summary?: string;
  detailed?: string;
  // Catalog searches run for this turn (planning round): rendered as a
  // dedicated search panel above the assistant's answer.
  searches?: SearchRun[];
  searchTerms?: string[];
  searchConcepts?: SearchConcept[];
  searchIntersection?: IntersectionRow[] | null;
  // The user opened this answer's Summary tab at least once (Detailed is the
  // default view); stored with the conversation history.
  summaryViewed?: boolean;
  // Code-explanation sessions: the script lines [first, last] the user had
  // selected when asking this question.
  codeLines?: [number, number];
  // The planning round failed (endpoint error or server-side search error):
  // shown as a small note so failures are visible instead of silent.
  searchError?: string;
  // Disambiguation turn: the planner found the question ambiguous and this
  // reply only asks which reading is meant (shown with its own pink tag).
  clarify?: boolean;
  // EDA follow-up bubble: an extra answer grounded in the selected variables'
  // distribution profiles (shown with its own tag).
  followup?: boolean;
  // Which variant the bubble should show by default. Set to 'summary' on the
  // main answer when a statistics follow-up arrives (the concrete numbers land
  // in the follow-up, so the main bubble collapses to its summary); the user
  // can still toggle manually.
  preferredVariant?: 'summary' | 'detailed';
  // Live progress of the turn while it is being answered (planning, reading
  // the catalog data, writing). Display only - never saved with the history.
  progress?: ProgressStep[];
}

export type ProgressState = 'pending' | 'active' | 'done' | 'failed';

export interface ProgressStep {
  key: string;
  label: string;
  state: ProgressState;
  // One-line summary of what the step is doing or found.
  detail?: string;
  startedAt?: number;
  endedAt?: number;
}

// What the backend put into one request's context (X-Chat-Context header).
export interface ContextInfo {
  mode?: string;
  cohorts?: number;
  variables?: number;
  detail?: 'labels' | 'names' | 'none';
  search_cohorts?: number;
  related_variables?: number;
  equivalent_clusters?: number;
  approx_tokens?: number;
}

// ---- Catalog search (the chat's search tool) --------------------------------

export interface SearchVariable {
  var_name: string;
  var_label?: string;
  concept_name?: string;
  omop_domain?: string;
  var_type?: string;
  units?: string;
  visits?: string;
  categorical?: boolean;
  // The variable has an EDA entry (and usually a distribution graph): the UI
  // shows a clickable chart icon opening the EDA overlay.
  has_eda?: boolean;
  // Matched through a shared standard code rather than the search text itself
  // (e.g. BB_3M counts as a beta blocker via ATC:C07A).
  via_code?: boolean;
  matched_code?: string;
  equivalents?: {cohort_id: string; var_name: string}[];
}

export interface SearchCohort {
  cohort_id: string;
  matches: number;
  text_matches?: number;
  code_matches?: number;
  in_selection?: boolean;
  // Top cohort whose variable list goes into the model's context; the panel
  // shows every cohort's (capped) list on click regardless.
  detailed?: boolean;
  variables: SearchVariable[];
}

export interface SearchRun {
  term: string;
  total_matches: number;
  cohorts_matched: number;
  // Standard codes that pulled equivalent variables into the results
  // (display = code + name for the model; name = what the panel shows).
  codes?: {code: string; display: string; name?: string}[];
  cohorts: SearchCohort[];
}

// A concept groups the terms that stand for one criterion of the question
// (e.g. "beta blockers" = beta blocker, bisoprolol, ...). When a question has
// several criteria, the server also computes which cohorts match EVERY concept.
export interface SearchConcept {
  name: string;
  terms: string[];
  cohorts: Record<string, number>;
}

export interface IntersectionRow {
  cohort_id: string;
  per_concept: Record<string, number>;
}

export interface SearchPayload {
  runs: SearchRun[];
  concepts?: SearchConcept[];
  intersection?: IntersectionRow[] | null;
}

// Planning round: the model proposes search terms for the question; the server
// runs them through the catalog search and returns the structured results.
export async function planSearch(
  question: string,
  cohortIds: string[],
  history: ChatMessage[]
): Promise<{
  needed: boolean;
  terms: string[];
  searches: SearchRun[];
  concepts?: SearchConcept[];
  intersection?: IntersectionRow[] | null;
  interpretations?: string[];
}> {
  const res = await fetch(`${apiUrl}/api/chat/plan-search`, {
    method: 'POST',
    credentials: 'include',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      question,
      cohort_ids: cohortIds,
      history: history.map(m => ({role: m.role, content: m.role === 'assistant' ? m.detailed || m.content : m.content}))
    })
  });
  if (!res.ok) throw new Error(`Search planning failed (${res.status})`);
  const j = await res.json();
  if (j.error) throw new Error(String(j.error));
  return {
    needed: !!j.needed,
    terms: j.terms || [],
    searches: Array.isArray(j.searches) ? j.searches : [],
    concepts: Array.isArray(j.concepts) ? j.concepts : undefined,
    intersection: Array.isArray(j.intersection) ? j.intersection : null,
    interpretations: Array.isArray(j.interpretations) ? j.interpretations : []
  };
}

// One retry on failure: the first call after a deploy can hit a cold model.
export async function planSearchWithRetry(question: string, cohortIds: string[], history: ChatMessage[]) {
  try {
    return await planSearch(question, cohortIds, history);
  } catch {
    return await planSearch(question, cohortIds, history);
  }
}

// EDA follow-up round: after the main answer, ask the server whether the
// profiled variables among the search matches can turn the answer into
// concrete numbers. When needed, `context` holds the selected variables'
// profiles, ready to be passed back as `edaContext` for one extra bubble.
export async function fetchEdaFollowup(
  question: string,
  payload: SearchPayload,
  cohortIds: string[],
  signal?: AbortSignal
): Promise<{needed: boolean; context?: string; focus?: string; variables?: {cohort_id: string; var_name: string}[]}> {
  const res = await fetch(`${apiUrl}/api/chat/eda-followup`, {
    method: 'POST',
    credentials: 'include',
    headers: {'Content-Type': 'application/json'},
    signal,
    body: JSON.stringify({question, search_results: payload, cohort_ids: cohortIds})
  });
  if (!res.ok) throw new Error(`EDA follow-up failed (${res.status})`);
  return res.json();
}

export type AnswerStyle = 'summary' | 'detailed';

export interface ChatConfig {
  enabled: boolean;
  model: string;
}

export interface SendOptions {
  messages: ChatMessage[];
  cohortIds: string[];
  focus?: string;
  // Optional overrides: replace the server's default instructions and/or the
  // server-built cohort context with client-supplied text. Used by layouts
  // that give the user direct control over what the model sees.
  systemPrompt?: string;
  contextOverride?: string;
  // Answer style: the backend appends a matching instruction (short summary vs
  // in-depth). Omit for the default, unconstrained style.
  style?: AnswerStyle;
  // Structured results of the planning round's catalog searches (runs plus the
  // concept grouping and cross-concept intersection): injected into the model's
  // context server-side, identical to what the search panel shows.
  searchResults?: SearchPayload;
  // EDA follow-up turn: the profile block from /api/chat/eda-followup; the
  // server switches into EDA FOLLOW-UP MODE and grounds the reply in it.
  edaContext?: string;
  // Summary variant: the finished detailed answer to condense. The server then
  // asks for a summary OF THIS TEXT instead of a fresh answer, so the two
  // variants stay consistent.
  summarizeText?: string;
  // Disambiguation turn: the readings the planner found. The server then asks
  // for a short clarifying reply instead of a full answer.
  clarifyInterpretations?: string[];
  onChunk: (delta: string) => void;
  // Called once the response starts, with what the backend put into the context.
  onContext?: (info: ContextInfo) => void;
  signal?: AbortSignal;
}

// Fetch whether the backend chat proxy is configured + the default model.
export async function fetchChatConfig(): Promise<ChatConfig> {
  try {
    const res = await fetch(`${apiUrl}/api/chat/config`, {credentials: 'include'});
    if (!res.ok) return {enabled: false, model: ''};
    return await res.json();
  } catch {
    return {enabled: false, model: ''};
  }
}

// Stream a completion. Reads the plain-text chunked body and forwards deltas.
export async function streamChat(opts: SendOptions): Promise<void> {
  const res = await fetch(`${apiUrl}/api/chat/stream`, {
    method: 'POST',
    credentials: 'include',
    headers: {'Content-Type': 'application/json'},
    signal: opts.signal,
    body: JSON.stringify({
      messages: opts.messages,
      cohort_ids: opts.cohortIds,
      focus: opts.focus || null,
      system_prompt: opts.systemPrompt || null,
      context: opts.contextOverride || null,
      style: opts.style || null,
      search_results: opts.searchResults && opts.searchResults.runs.length > 0 ? opts.searchResults : null,
      clarify_interpretations: opts.clarifyInterpretations && opts.clarifyInterpretations.length >= 2 ? opts.clarifyInterpretations : null,
      eda_context: opts.edaContext || null,
      summarize_text: opts.summarizeText || null
    })
  });

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const j = await res.json();
      detail = j.detail || detail;
    } catch {
      /* body was not JSON */
    }
    throw new Error(detail);
  }
  if (opts.onContext) {
    try {
      const raw = res.headers.get('X-Chat-Context');
      if (raw) opts.onContext(JSON.parse(raw));
    } catch {
      /* header missing or malformed: progress just shows less detail */
    }
  }
  if (!res.body) {
    const text = await res.text();
    opts.onChunk(text);
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  // eslint-disable-next-line no-constant-condition
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    opts.onChunk(decoder.decode(value, {stream: true}));
  }
}

// ---- Conversation starters (model-generated pool, served by the backend) ----
// Admin-managed via /ai/starters; the chat landing page shows a random sample.

export interface ConversationStarter {
  text: string;
  kind: 'interesting' | 'basic';
  // Up to 3 keyword themes this starter belongs to (from the grouping pass).
  keywords?: string[];
}

export async function fetchConversationStarters(n = 6): Promise<ConversationStarter[]> {
  try {
    const res = await fetch(`${apiUrl}/api/chat/conversation-starters?n=${n}`, {credentials: 'include'});
    if (!res.ok) return [];
    const j = await res.json();
    return Array.isArray(j.starters) ? j.starters : [];
  } catch {
    return [];
  }
}

// Thematic keyword groups derived from the starter pool. Shown as the next
// selection after "Formulate Research Questions" in Guided Exploration.
export interface StarterKeyword {
  keyword: string;
  count: number;
  questions: string[];
}

export async function fetchStarterKeywords(): Promise<StarterKeyword[]> {
  try {
    const res = await fetch(`${apiUrl}/api/chat/starter-keywords`, {credentials: 'include'});
    if (!res.ok) return [];
    const j = await res.json();
    return Array.isArray(j.keywords) ? j.keywords : [];
  } catch {
    return [];
  }
}

// ---- Admin management of the starter pool (used by /ai/starters) ------------

export interface StarterPoolEntry extends ConversationStarter {
  generated_at?: string;
  model?: string;
  direction?: string;
}

export interface StarterManageData {
  chat_enabled: boolean;
  model: string;
  starters: StarterPoolEntry[];
  keywords: StarterKeyword[];
  keywords_meta: {generated_at?: string; model?: string; pool_size?: number};
}

async function adminPost(path: string, body?: object): Promise<any> {
  const res = await fetch(`${apiUrl}${path}`, {
    method: 'POST',
    credentials: 'include',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {})
  });
  if (!res.ok) {
    const j = await res.json().catch(() => ({}));
    throw new Error(j.detail || `Request failed (${res.status})`);
  }
  return res.json();
}

export async function adminFetchStarterPool(): Promise<StarterManageData> {
  const res = await fetch(`${apiUrl}/api/chat/starters/manage`, {credentials: 'include'});
  if (!res.ok) {
    const j = await res.json().catch(() => ({}));
    throw new Error(j.detail || `Request failed (${res.status})`);
  }
  return res.json();
}

export const adminGenerateStarters = (direction: string) =>
  adminPost('/api/chat/starters/generate', {direction: direction.trim() || null});

export const adminRegroupStarters = () => adminPost('/api/chat/starters/regroup');

export const adminAddStarter = (text: string, kind: 'interesting' | 'basic') =>
  adminPost('/api/chat/starters/add', {text, kind});

export const adminDeleteStarters = (texts: string[]) =>
  adminPost('/api/chat/starters/delete', {texts});

export interface ContextDiagnostics {
  sizes: {
    n_cohorts: number;
    n_variables: number;
    n_distinct_concepts: number;
    current_catalog_context_tokens: number;
    concept_index_tokens: number;
    full_detail_tokens: number;
  };
  model_info: {max_input_tokens?: number; max_tokens?: number; max_output_tokens?: number} | null;
  model_info_error?: string;
  window_probe?: {approx_tokens: number; ok: boolean; error?: string}[];
}

// Bare model connectivity test: no catalog context, one-word request, lists
// the proxy's models and tries a plain + a streamed completion.
export interface ChatPingStep { ok: boolean; error?: string; reply?: string; ms?: number; names?: string[];
  count?: number; configured_model_listed?: boolean; finish_reason?: string | null; chunks?: number }
export interface ChatPing {
  ok?: boolean;
  error?: string;
  settings: { chat_enabled: boolean; base_url: string; model: string; api_key: string };
  models?: ChatPingStep;
  completion?: ChatPingStep;
  stream?: ChatPingStep;
}
export const adminChatPing = (): Promise<ChatPing> => adminPost('/api/chat/ping');

export const adminContextDiagnostics = (probeWindow: boolean): Promise<ContextDiagnostics> =>
  adminPost('/api/chat/starters/context-diagnostics', {probe_window: probeWindow});

// ---- Context helpers driven by the client-side cohort cache ----------------

export interface CohortBrief {
  id: string;
  variableCount: number;
  studyType?: string;
  participants?: string;
  population?: string;
}

const isMeaningful = (v: any): boolean => {
  if (v === undefined || v === null) return false;
  const t = String(v).trim().toLowerCase();
  return t !== '' && !['na', 'n/a', 'nan', 'none', 'null', '-', '--'].includes(t);
};

export function toBriefs(cohortsData: {[id: string]: Cohort}): CohortBrief[] {
  return Object.values(cohortsData || {})
    .map(c => ({
      id: c.cohort_id,
      variableCount: Object.keys(c.variables || {}).length,
      studyType: isMeaningful(c.study_type) ? c.study_type : undefined,
      participants: isMeaningful(c.study_participants) ? c.study_participants : undefined,
      population: isMeaningful(c.study_population) ? c.study_population : undefined
    }))
    .sort((a, b) => b.variableCount - a.variableCount || a.id.localeCompare(b.id));
}

// Build a set of guided suggestion prompts from the current selection.
export function buildSuggestions(cohortsData: {[id: string]: Cohort}, selected: string[]): string[] {
  const ids = selected.filter(id => cohortsData[id]);
  if (ids.length === 0) {
    return [
      'Which cohorts have the most variables available?',
      'Which cohorts focus on diabetes or cardiovascular disease?',
      'Help me choose cohorts to compare blood pressure over time.',
      'Give me an overview of what this cohort catalog contains.'
    ];
  }
  if (ids.length === 1) {
    const c = cohortsData[ids[0]];
    return [
      `Summarize the ${c.cohort_id} cohort in a few bullet points.`,
      `What kinds of variables does ${c.cohort_id} collect?`,
      `List the measurements in ${c.cohort_id} related to blood pressure or cholesterol.`,
      `What is the study population and design of ${c.cohort_id}?`
    ];
  }
  const [a, b] = ids;
  return [
    `Compare the ${a} and ${b} cohorts: design, population and size.`,
    `Which variables are shared across the selected cohorts?`,
    `Where do the selected cohorts differ most in what they measure?`,
    `Suggest a research question these cohorts could answer together.`
  ];
}

// ---- Cross-cohort mapping availability --------------------------------------
// For each pair of selected cohorts, the backend reports whether a cached
// mapping file exists (the assistant grounds cross-cohort answers in it) or
// not (the chat shows a "generate the mapping" button).

export interface MappingPairStatus {
  source: string;
  target: string;
  cached: boolean;
  filename: string | null;
  generated_at?: string;
}

export async function fetchMappingStatus(cohortIds: string[]): Promise<MappingPairStatus[]> {
  if (cohortIds.length < 2) return [];
  const res = await fetch(
    `${apiUrl}/api/chat/mapping-status?cohort_ids=${encodeURIComponent(cohortIds.join(','))}`,
    {credentials: 'include'}
  );
  if (!res.ok) throw new Error(`Failed to check mapping status (${res.status})`);
  const data = await res.json();
  return data.pairs || [];
}

// Generate the mapping for one pair via the same endpoint the mapping page
// uses. Slow (can take minutes): callers should show a progress state.
export async function generateMappingPair(source: string, target: string): Promise<void> {
  const res = await fetch(`${apiUrl}/api/generate-mapping`, {
    method: 'POST',
    credentials: 'include',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({source_study: source, target_studies: [[target, false]]})
  });
  if (!res.ok) {
    let detail = `Mapping generation failed (${res.status})`;
    try {
      const j = await res.json();
      detail = j.detail || j.error || detail;
    } catch {
      /* body was not JSON */
    }
    throw new Error(detail);
  }
}

// ---- Conversation history ---------------------------------------------------
// The client upserts the full transcript after each completed turn; the backend
// (src/ai_history.py) derives usage metrics. Each user sees their own history;
// admins can request scope='all'.

// 'code_explanation': a session from My DCRs explaining a compute node's script;
// its entry_context holds {source, dcr_id, dcr_title, node_name}.
export type ArrivalPath = 'chat' | 'intention_cards' | 'code_explanation';

// A conversation as returned by the list endpoint (metrics + preview, no full
// transcript). The detail endpoint returns the same shape plus `messages`.
export interface ConversationSummary {
  id: string;
  user_id: string;
  arrival_path: ArrivalPath | string;
  model: string;
  started_at: string;
  created_at: string;
  updated_at: string;
  duration_seconds: number | null;
  message_count: number;
  user_message_count: number;
  assistant_message_count: number;
  user_chars: number;
  assistant_chars: number;
  preview: string;
  entry_context: Record<string, any>;
}

export interface ConversationDetail extends ConversationSummary {
  messages: ChatMessage[];
}

export interface HistoryPage {
  total: number;
  limit: number;
  offset: number;
  scope: 'own' | 'all';
  items: ConversationSummary[];
}

export interface UsageSummary {
  scope: 'own' | 'all';
  conversations: number;
  messages: number;
  user_messages: number;
  assistant_messages: number;
  users: number;
  avg_messages: number | null;
  avg_duration_seconds: number | null;
  user_chars: number;
  assistant_chars: number;
  by_path: Record<string, number>;
  by_day: {day: string; count: number}[];
  top_users: {user_id: string; conversations: number}[];
}

export interface SaveConversationPayload {
  conversationId: string;
  startedAt: string;
  arrivalPath: ArrivalPath;
  entryContext?: Record<string, any>;
  model?: string;
  messages: ChatMessage[];
}

// Persist (upsert) a conversation. Fire-and-forget from the caller's view:
// failures are logged, never surfaced, so history never breaks the chat.
export async function saveConversation(payload: SaveConversationPayload): Promise<void> {
  try {
    await fetch(`${apiUrl}/api/chat/history`, {
      method: 'POST',
      credentials: 'include',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        conversation_id: payload.conversationId,
        started_at: payload.startedAt,
        arrival_path: payload.arrivalPath,
        entry_context: payload.entryContext || {},
        model: payload.model || null,
        messages: payload.messages,
        summary_clicked: payload.messages.some(m => (m as ChatMessage).summaryViewed) || false
      })
    });
  } catch (err) {
    // Non-fatal: the conversation continues even if history can't be saved.
    // eslint-disable-next-line no-console
    console.warn('Failed to save conversation history', err);
  }
}

export async function fetchHistory(params?: {
  scope?: 'own' | 'all';
  path?: string;
  // Leave out conversations that arrived by this path.
  excludePath?: string;
  // Only conversations held with this exact model (e.g. the currently
  // configured one, so the list matches what the user would resume into).
  model?: string;
  search?: string;
  minMessages?: number;
  maxMessages?: number;
  limit?: number;
  offset?: number;
}): Promise<HistoryPage> {
  const q = new URLSearchParams();
  if (params?.scope) q.set('scope', params.scope);
  if (params?.path) q.set('path', params.path);
  if (params?.excludePath) q.set('exclude_path', params.excludePath);
  if (params?.model) q.set('model', params.model);
  if (params?.search) q.set('search', params.search);
  if (params?.minMessages != null) q.set('min_messages', String(params.minMessages));
  if (params?.maxMessages != null) q.set('max_messages', String(params.maxMessages));
  if (params?.limit != null) q.set('limit', String(params.limit));
  if (params?.offset != null) q.set('offset', String(params.offset));
  const res = await fetch(`${apiUrl}/api/chat/history?${q.toString()}`, {credentials: 'include'});
  if (!res.ok) throw new Error(`Failed to load history (${res.status})`);
  return await res.json();
}

export async function fetchConversation(id: string): Promise<ConversationDetail> {
  const res = await fetch(`${apiUrl}/api/chat/history/${encodeURIComponent(id)}`, {
    credentials: 'include'
  });
  if (!res.ok) {
    // The status rides along so callers can tell an ended session (401/403).
    const err: Error & {status?: number} = new Error(`Failed to load conversation (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return await res.json();
}

export async function fetchUsageSummary(scope: 'own' | 'all' = 'own'): Promise<UsageSummary> {
  const res = await fetch(`${apiUrl}/api/chat/history/summary?scope=${scope}`, {
    credentials: 'include'
  });
  if (!res.ok) throw new Error(`Failed to load usage summary (${res.status})`);
  return await res.json();
}

// ---- Code explanations (My DCRs) --------------------------------------------

export interface NodeScript {
  dcr_id: string;
  dcr_title: string;
  node_name: string;
  node_type: string;
  dependencies: string[];
  script: string;
  line_count: number;
  // Lines that write a file ('output'), print ('print') or pick out rows ('rows').
  hints: {line: number; kind: 'output' | 'print' | 'rows'}[];
  // Calls into packages outside the standard environment, and file names that
  // sound like patient-level tables (computed by the server, not the model).
  external: {
    external_modules: {module: string; line: number}[];
    external_call_lines: number[];
    sensitive_names: {line: number; name: string}[];
  };
  // Fixed Markdown warning when the script depends on code that is not visible
  // (empty when it does not).
  external_notice: string;
}

export async function fetchNodeScript(dcrId: string, nodeName: string): Promise<NodeScript> {
  const res = await fetch(
    `${apiUrl}/my-dcrs/${encodeURIComponent(dcrId)}/nodes/${encodeURIComponent(nodeName)}/script`,
    {credentials: 'include'}
  );
  if (!res.ok) {
    let detail = `Could not load the script (${res.status})`;
    try {
      detail = (await res.json()).detail || detail;
    } catch {
      /* body was not JSON */
    }
    throw new Error(detail);
  }
  return await res.json();
}

// Stream an explanation of the node's script. User messages may carry
// `codeLines: [first, last]` (the lines the reader selected); `selectedLines`
// is the selection of the latest turn.
export async function streamCodeExplanation(opts: {
  dcrId: string;
  nodeName: string;
  messages: ChatMessage[];
  selectedLines?: [number, number] | null;
  overview?: boolean;
  onChunk: (delta: string) => void;
  signal?: AbortSignal;
}): Promise<void> {
  const res = await fetch(`${apiUrl}/api/chat/code-explain/stream`, {
    method: 'POST',
    credentials: 'include',
    headers: {'Content-Type': 'application/json'},
    signal: opts.signal,
    body: JSON.stringify({
      dcr_id: opts.dcrId,
      node_name: opts.nodeName,
      messages: opts.messages.map(m => ({role: m.role, content: m.content, codeLines: m.codeLines})),
      selected_lines: opts.selectedLines || null,
      overview: !!opts.overview
    })
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      detail = (await res.json()).detail || detail;
    } catch {
      /* body was not JSON */
    }
    throw new Error(detail);
  }
  if (!res.body) {
    opts.onChunk(await res.text());
    return;
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  // eslint-disable-next-line no-constant-condition
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    opts.onChunk(decoder.decode(value, {stream: true}));
  }
}


// ---- Room-level explanation (backend: src/code_explain_room.py) ----

export type RoomNodeKind =
  | 'cohort_data'
  | 'dictionary'
  | 'shuffled'
  | 'mapping'
  | 'python'
  | 'r'
  | 'airlock'
  | 'environment'
  | 'other';

export interface RoomNode {
  name: string;
  type: string;
  kind: RoomNodeKind;
  dependencies: string[];
  runners: number;
  logs: string[];
  environment?: string;
  quota_bytes?: number;
  external_packages?: string[];
  writes?: number;
  prints?: boolean;
  // Output file names the script mentions (f-string parts shown as {...}); directories end with '/'.
  outputs?: string[];
  // Kinds of files the script writes, from its write calls (names may be computed at run time).
  output_kinds?: string[];
  // The script calls an external package, which writes its own files into the output folder.
  external_writes?: boolean;
  // Data nodes only: whether a dataset has been published to the node; null when unknown.
  provisioned?: boolean | null;
  provisioned_by?: string | null;
  provisioned_at?: number | null;
}

export interface RoomExit {
  node: string;
  kind: 'airlock' | 'runnable';
  shows_output_of?: string | null;
  quota_bytes?: number | null;
  viewers?: number;
  runners?: number;
  logs?: string[];
  feeds?: string[];
}

export interface RoomOverview {
  dcr_id: string;
  title: string;
  description: string;
  cohorts: string[];
  participants: number;
  nodes: RoomNode[];
  edges: {from: string; to: string}[];
  exits: RoomExit[];
  provisioning: {known: boolean; data_nodes: number; provisioned: number};
}

export async function fetchRoomOverview(dcrId: string): Promise<RoomOverview> {
  const res = await fetch(`${apiUrl}/my-dcrs/${encodeURIComponent(dcrId)}/overview`, {credentials: 'include'});
  if (!res.ok) {
    let detail = `Could not load the room structure (${res.status})`;
    try {
      detail = (await res.json()).detail || detail;
    } catch {
      /* body was not JSON */
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function streamRoomExplanation(opts: {
  dcrId: string;
  messages: ChatMessage[];
  overview?: boolean;
  // When set: the explanation focuses on this node's inputs and outputs (its full script is given to the model).
  focusNode?: string | null;
  onChunk: (delta: string) => void;
  signal?: AbortSignal;
}): Promise<void> {
  const res = await fetch(`${apiUrl}/api/chat/code-explain/room/stream`, {
    method: 'POST',
    credentials: 'include',
    headers: {'Content-Type': 'application/json'},
    signal: opts.signal,
    body: JSON.stringify({
      dcr_id: opts.dcrId,
      messages: opts.messages.map(m => ({role: m.role, content: m.content})),
      overview: !!opts.overview,
      focus_node: opts.focusNode || null
    })
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      detail = (await res.json()).detail || detail;
    } catch {
      /* body was not JSON */
    }
    throw new Error(detail);
  }
  if (!res.body) {
    opts.onChunk(await res.text());
    return;
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  // eslint-disable-next-line no-constant-condition
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    opts.onChunk(decoder.decode(value, {stream: true}));
  }
}
