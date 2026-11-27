import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowUp,
  ArrowUpRight,
  AudioLines,
  Database,
  FileArchive,
  FileText,
  Globe,
  Image as ImageIcon,
  Paperclip,
  Play,
  RotateCcw,
  Search,
  SlidersHorizontal,
  ThumbsDown,
  ThumbsUp,
  WifiOff,
  X,
} from "lucide-react";

type ActionName =
  | "RETRIEVE_LOCAL_MEMORY"
  | "SEARCH_WEB_AND_STORE"
  | "VERIFY_ACROSS_SOURCES";

interface SourceItem {
  title: string;
  url: string;
  domain: string;
  reliability_score: number;
  relevance_score: number;
  provider: string;
}

interface RewardBreakdown {
  quality_reward: number;
  consensus_reward: number;
  cache_speed_bonus: number;
  latency_penalty: number;
  miss_penalty: number;
  feedback_delta: number;
  total: number;
}

interface EpisodeRecord {
  id?: number;
  episode_id?: number;
  timestamp?: number;
  query?: string;
  query_text?: string;
  resolved_query?: string;
  context_topic?: string | null;
  action: ActionName;
  answer?: string;
  answer_preview?: string;
  sources: SourceItem[];
  cache_hit: boolean;
  latency_ms: number;
  confidence: number;
  consensus_score: number;
  reward: number;
  reward_breakdown: RewardBreakdown;
  feedback?: number;
  offline_mode?: boolean;
  offline_fallback?: boolean;
}

interface MemoryRecord {
  id: number;
  query_text: string;
  answer_text: string;
  url: string;
  domain: string;
  title: string;
  reliability_score: number;
  access_count: number;
}

interface AgentStats {
  total_memories: number;
  avg_memory_reliability: number;
  total_memory_accesses: number;
  total_episodes: number;
  avg_reward: number;
  avg_latency_ms: number;
  cache_hit_rate: number;
}

interface PolicyWeightSummary {
  pulls: number;
  weights: Record<string, number>;
}

interface AgentStateResponse {
  stats: AgentStats;
  policy_weights: Record<ActionName, PolicyWeightSummary>;
  memories: MemoryRecord[];
  episodes: EpisodeRecord[];
}

interface ZipEntryInfo {
  path: string;
  size_bytes: number;
  note: string;
}

interface FileAnalysisResult {
  filename: string;
  kind: "image" | "zip" | "text" | "binary";
  size_human: string;
  sha256: string;
  latency_ms: number;
  ingested: boolean;
  episode_id: number | null;
  summary: string;
  metadata: Record<string, unknown>;
  keywords: Array<{ term: string; count: number }>;
  symbols: string[];
  entries: ZipEntryInfo[];
  previewUrl?: string | null;
}

interface ChatItem {
  id: string;
  query: string;
  episode?: EpisodeRecord;
  fileAnalysis?: FileAnalysisResult;
}

const ACTION_LABELS: Record<ActionName, string> = {
  RETRIEVE_LOCAL_MEMORY: "Local Memory",
  SEARCH_WEB_AND_STORE: "Web Search",
  VERIFY_ACROSS_SOURCES: "Deep Search",
};

const FEATURE_LABELS: Record<string, string> = {
  max_memory_sim: "Cache Similarity",
  mean_top3_reliability: "Source Trust",
  memory_freshness: "Freshness",
  freshness_or_verify_signal: "Verify Signal",
  query_complexity: "Complexity",
  local_hit_density: "Hit Density",
  historical_feedback_score: "Feedback Prior",
  bias: "Bias",
};

const FEATURE_KEYS = Object.keys(FEATURE_LABELS);

function getEpisodeId(ep: EpisodeRecord): number {
  return ep.episode_id ?? ep.id ?? 0;
}

function getEpisodeQuery(ep: EpisodeRecord): string {
  return ep.query ?? ep.query_text ?? "";
}

function getEpisodeAnswer(ep: EpisodeRecord): string {
  return ep.answer ?? ep.answer_preview ?? "";
}

function ZapIcon() {
  return (
    <svg
      viewBox="0 0 64 56"
      className="h-11 w-12 text-white drop-shadow-sm"
      fill="none"
      aria-hidden="true"
    >
      <path
        d="M32 4C16.536 4 4 14.297 4 27c0 7.058 3.86 13.383 9.95 17.614-.322 3.314-1.483 6.536-3.268 9.017 4.74-.62 9.57-2.297 13.46-4.782C26.647 49.585 29.277 50 32 50c15.464 0 28-10.297 28-23S47.464 4 32 4Z"
        fill="currentColor"
      />
      <rect x="13" y="16.5" width="38" height="21" rx="10.5" fill="#063e9c" />
      <circle cx="24.5" cy="27" r="4.2" fill="currentColor" />
      <circle cx="39.5" cy="27" r="4.2" fill="currentColor" />
    </svg>
  );
}

const OFFLINE_CACHE_KEY = "ardai_offline_cache_v1";

function searchLocalOfflineCache(query: string, cachedState: AgentStateResponse | null): EpisodeRecord | null {
  if (!cachedState) return null;
  const qWords = query
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter((w) => w.length >= 2);
  if (qWords.length === 0) return null;

  let bestScore = 0;
  let bestAnswer = "";
  let bestSources: SourceItem[] = [];

  for (const mem of cachedState.memories ?? []) {
    const text = `${mem.query_text} ${mem.title} ${mem.answer_text}`.toLowerCase();
    const hits = qWords.filter((w) => text.includes(w)).length;
    const score = hits / qWords.length;
    if (score > bestScore && score >= 0.35) {
      bestScore = score;
      bestAnswer = mem.answer_text;
      bestSources = [
        {
          title: mem.title,
          url: mem.url,
          domain: mem.domain,
          reliability_score: mem.reliability_score,
          relevance_score: Number(score.toFixed(2)),
          provider: "browser_offline_cache",
        },
      ];
    }
  }

  for (const ep of cachedState.episodes ?? []) {
    const text = `${ep.query_text ?? ""} ${ep.resolved_query ?? ""} ${ep.answer_preview ?? ""}`.toLowerCase();
    const hits = qWords.filter((w) => text.includes(w)).length;
    const score = hits / qWords.length;
    if (score > bestScore && score >= 0.35) {
      bestScore = score;
      bestAnswer = ep.answer_preview ?? ep.answer ?? "";
      bestSources = ep.sources ?? [];
    }
  }

  if (!bestAnswer) return null;
  return {
    episode_id: Date.now(),
    query: query,
    resolved_query: query,
    action: "RETRIEVE_LOCAL_MEMORY",
    answer: bestAnswer,
    sources: bestSources,
    cache_hit: true,
    offline_mode: true,
    offline_fallback: true,
    latency_ms: 0.8,
    confidence: Number(Math.min(0.95, 0.5 + 0.45 * bestScore).toFixed(2)),
    consensus_score: 0.75,
    reward: 1.25,
    reward_breakdown: {
      quality_reward: 0.55,
      consensus_reward: 0.25,
      cache_speed_bonus: 0.32,
      latency_penalty: 0,
      miss_penalty: 0,
      feedback_delta: 0,
      total: 1.12,
    },
  };
}

export default function App() {
  const [agentState, setAgentState] = useState<AgentStateResponse | null>(null);
  const [chatItems, setChatItems] = useState<ChatItem[]>([]);
  const [query, setQuery] = useState("");
  const [searchMode, setSearchMode] = useState<"AUTO" | "SEARCH_WEB_AND_STORE" | "VERIFY_ACROSS_SOURCES">("AUTO");
  const [offlineMode, setOfflineMode] = useState<boolean>(
    typeof navigator !== "undefined" ? !navigator.onLine : false
  );
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [filePreviewUrl, setFilePreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [runningDemo, setRunningDemo] = useState(false);
  const [listening, setListening] = useState(false);
  const [feedbackBusyId, setFeedbackBusyId] = useState<number | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [memorySearch, setMemorySearch] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const hydratedOnceRef = useRef(false);

  useEffect(() => {
    const onOffline = () => setOfflineMode(true);
    const onOnline = () => setOfflineMode(false);
    window.addEventListener("offline", onOffline);
    window.addEventListener("online", onOnline);
    return () => {
      window.removeEventListener("offline", onOffline);
      window.removeEventListener("online", onOnline);
    };
  }, []);

  const fetchState = useCallback(async () => {
    try {
      const res = await fetch("/api/state");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data: AgentStateResponse = await res.json();
      setAgentState(data);
      try {
        localStorage.setItem(OFFLINE_CACHE_KEY, JSON.stringify(data));
      } catch {
        // Ignore storage quota errors
      }
      if (!hydratedOnceRef.current && Array.isArray(data.episodes) && data.episodes.length > 0) {
        hydratedOnceRef.current = true;
        const chronological = [...data.episodes].slice(0, 20).reverse();
        setChatItems(
          chronological.map((ep) => ({
            id: `ep-${getEpisodeId(ep)}`,
            query: getEpisodeQuery(ep),
            episode: ep,
          }))
        );
      }
    } catch (err) {
      try {
        const cachedRaw = localStorage.getItem(OFFLINE_CACHE_KEY);
        if (cachedRaw) {
          const cached: AgentStateResponse = JSON.parse(cachedRaw);
          setAgentState(cached);
          if (!hydratedOnceRef.current && Array.isArray(cached.episodes) && cached.episodes.length > 0) {
            hydratedOnceRef.current = true;
            const chronological = [...cached.episodes].slice(0, 20).reverse();
            setChatItems(
              chronological.map((ep) => ({
                id: `ep-${getEpisodeId(ep)}`,
                query: getEpisodeQuery(ep),
                episode: ep,
              }))
            );
          }
          return;
        }
      } catch {
        // Ignore cache parse error
      }
      setErrorMsg(err instanceof Error ? err.message : "Failed to load agent state");
    }
  }, []);

  useEffect(() => {
    fetchState();
  }, [fetchState]);

  useEffect(() => {
    if (chatItems.length > 0) {
      bottomRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [chatItems]);

  const handleSelectFile = (file: File | null) => {
    if (filePreviewUrl) {
      URL.revokeObjectURL(filePreviewUrl);
      setFilePreviewUrl(null);
    }
    setSelectedFile(file);
    if (file && file.type.startsWith("image/")) {
      setFilePreviewUrl(URL.createObjectURL(file));
    }
  };

  const handleSubmit = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const trimmed = query.trim();
    if (!trimmed && !selectedFile) return;

    setErrorMsg(null);
    setSubmitting(true);

    try {
      if (selectedFile) {
        if (selectedFile.size > 15 * 1024 * 1024) {
          throw new Error("File size exceeds 15 MB limit.");
        }
        const arrayBuf = await selectedFile.arrayBuffer();
        const bytes = new Uint8Array(arrayBuf);
        let binary = "";
        const chunkSize = 0x8000;
        for (let i = 0; i < bytes.length; i += chunkSize) {
          binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
        }
        const contentBase64 = btoa(binary);
        const res = await fetch("/api/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filename: selectedFile.name,
            contentBase64,
            question: trimmed,
            ingest: true,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "File analysis failed");

        const analysis: FileAnalysisResult = {
          ...data,
          previewUrl: filePreviewUrl,
        };
        setChatItems((prev) => [
          ...prev,
          {
            id: `file-${Date.now()}`,
            query: trimmed || `Analyze ${selectedFile.name}`,
            fileAnalysis: analysis,
          },
        ]);
        setSelectedFile(null);
        setFilePreviewUrl(null);
        setQuery("");
        await fetchState();
      } else {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query: trimmed,
            action: searchMode === "AUTO" ? undefined : searchMode,
            explore: !offlineMode,
            offline: offlineMode,
          }),
        });
        const data: EpisodeRecord = await res.json();
        if (!res.ok) throw new Error((data as unknown as { error?: string }).error || "Query failed");

        setChatItems((prev) => [
          ...prev,
          {
            id: `ep-${getEpisodeId(data)}-${Date.now()}`,
            query: trimmed,
            episode: data,
          },
        ]);
        setQuery("");
        await fetchState();
      }
    } catch (err) {
      if (!selectedFile && trimmed) {
        const offlineHit = searchLocalOfflineCache(trimmed, agentState);
        if (offlineHit) {
          setChatItems((prev) => [
            ...prev,
            {
              id: `offline-${Date.now()}`,
              query: trimmed,
              episode: offlineHit,
            },
          ]);
          setQuery("");
          setSubmitting(false);
          return;
        }
      }
      setErrorMsg(err instanceof Error ? err.message : "Request failed");
    } finally {
      setSubmitting(false);
    }
  };

  const handleFeedback = async (episodeId: number, rating: 1 | -1) => {
    if (!episodeId) return;
    setErrorMsg(null);
    setFeedbackBusyId(episodeId);
    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ episode_id: episodeId, rating }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Feedback failed");

      setChatItems((prev) =>
        prev.map((item) => {
          if (!item.episode || getEpisodeId(item.episode) !== episodeId) return item;
          return {
            ...item,
            episode: {
              ...item.episode,
              feedback: rating,
              reward: data.updated_reward,
              reward_breakdown: data.reward_breakdown,
            },
          };
        })
      );
      await fetchState();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to record feedback");
    } finally {
      setFeedbackBusyId(null);
    }
  };

  const handleRunDemo = async () => {
    setErrorMsg(null);
    setRunningDemo(true);
    try {
      const res = await fetch("/api/demo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reset: true }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Demo failed");
      if (Array.isArray(data.episodes)) {
        const items: ChatItem[] = data.episodes.map((ep: EpisodeRecord, idx: number) => ({
          id: `demo-${getEpisodeId(ep)}-${idx}`,
          query: getEpisodeQuery(ep),
          episode: ep,
        }));
        setChatItems(items);
      }
      await fetchState();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Learning demo failed");
    } finally {
      setRunningDemo(false);
    }
  };

  const handleReset = async () => {
    setErrorMsg(null);
    try {
      const res = await fetch("/api/reset", { method: "POST" });
      if (!res.ok) throw new Error("Reset failed");
      setChatItems([]);
      await fetchState();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Reset failed");
    }
  };

  const handleVoiceOrPrompt = () => {
    const SpeechRec =
      (window as unknown as { SpeechRecognition?: new () => unknown; webkitSpeechRecognition?: new () => unknown })
        .SpeechRecognition ||
      (window as unknown as { webkitSpeechRecognition?: new () => unknown }).webkitSpeechRecognition;

    if (!SpeechRec) {
      // Graceful fallback: cycle through helpful example prompts
      const samples = [
        "What is Write-Ahead Logging in SQLite?",
        "Explain LinUCB contextual bandit algorithm",
        "What is BM25 ranking in information retrieval?",
        "Compare Python asyncio vs threading",
      ];
      const next = samples[(samples.indexOf(query) + 1) % samples.length];
      setQuery(next);
      return;
    }

    try {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const rec = new (SpeechRec as any)();
      rec.lang = "en-US";
      rec.interimResults = false;
      setListening(true);
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      rec.onresult = (event: any) => {
        const transcript = event?.results?.[0]?.[0]?.transcript ?? "";
        if (transcript) setQuery((prev) => (prev ? `${prev} ${transcript}` : transcript));
      };
      rec.onerror = () => setListening(false);
      rec.onend = () => setListening(false);
      rec.start();
    } catch {
      setListening(false);
    }
  };

  const stats = agentState?.stats;
  const memories = agentState?.memories ?? [];
  const filteredMemories = useMemo(() => {
    const q = memorySearch.trim().toLowerCase();
    if (!q) return memories;
    return memories.filter(
      (m) =>
        m.query_text.toLowerCase().includes(q) ||
        m.answer_text.toLowerCase().includes(q) ||
        m.domain.toLowerCase().includes(q)
    );
  }, [memories, memorySearch]);

  const hasConversation = chatItems.length > 0;

  return (
    <div
      className="relative flex min-h-screen flex-col text-white"
      onDragOver={(e) => {
        e.preventDefault();
        setDragActive(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragActive(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragActive(false);
        const file = e.dataTransfer.files?.[0] ?? null;
        if (file) handleSelectFile(file);
      }}
    >
      {/* Subtle Top-Right Controls for RL Memory & Policy Drawer */}
      <header className="flex items-center justify-between px-6 py-4">
        <button
          type="button"
          onClick={() => setChatItems([])}
          className="font-display text-sm font-semibold tracking-tight text-white/90 hover:text-white transition-colors cursor-pointer"
        >
          Arda&apos;i · RL Agent
        </button>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={handleRunDemo}
            disabled={runningDemo || submitting}
            className="inline-flex items-center gap-1.5 rounded-full border border-white/25 bg-white/10 px-3.5 py-1.5 text-xs font-medium text-white backdrop-blur-md transition-colors hover:bg-white/20 disabled:opacity-50 cursor-pointer"
          >
            <Play className="h-3 w-3" />
            {runningDemo ? "Running Demo..." : "Run RL Demo"}
          </button>
          <button
            type="button"
            onClick={() => setDrawerOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-full border border-white/25 bg-white/10 px-3.5 py-1.5 text-xs font-medium text-white backdrop-blur-md transition-colors hover:bg-white/20 cursor-pointer"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Memory &amp; RL ({stats?.total_memories ?? 0})
          </button>
        </div>
      </header>

      {/* Main Centered Stage */}
      <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col justify-center px-4 pb-10">
        {errorMsg && (
          <div className="mb-4 flex items-center justify-between rounded-2xl border border-red-300/40 bg-red-950/50 px-4 py-2.5 text-xs text-red-100 backdrop-blur-md">
            <span>{errorMsg}</span>
            <button
              type="button"
              onClick={() => setErrorMsg(null)}
              className="font-medium underline cursor-pointer"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Hero Heading matching the Zap screenshot */}
        <div
          className={`flex flex-col items-center text-center transition-all duration-300 ${
            hasConversation ? "mb-6 pt-2" : "mb-8"
          }`}
        >
          <ZapIcon />
          <h1 className="mt-4 font-display text-3xl font-bold tracking-tight text-white">
            Hi, I&apos;m Arda&apos;i.
          </h1>
          <p className="mt-1.5 text-base text-white/85">
            How can I help you today?
          </p>
        </div>

        {/* Conversation & Analysis Stream (appears smoothly once user interacts) */}
        {hasConversation && (
          <div className="mb-6 max-h-[48vh] space-y-4 overflow-y-auto pr-1">
            {chatItems.map((item) => (
              <div
                key={item.id}
                className="rounded-3xl border border-white/25 bg-white/10 p-5 backdrop-blur-xl shadow-lg space-y-3"
              >
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <div className="text-sm font-semibold text-white">{item.query}</div>
                    {item.episode?.context_topic && item.episode?.resolved_query && (
                      <div className="mt-0.5 font-mono text-[10px] text-cyan-200/85">
                        Remembered context: {item.episode.context_topic} → &quot;{item.episode.resolved_query}&quot;
                      </div>
                    )}
                  </div>
                  {item.episode && (
                    <div className="shrink-0 font-mono text-[11px] text-white/80 tabular-nums">
                      {ACTION_LABELS[item.episode.action]} · {item.episode.latency_ms.toFixed(1)}ms ·{" "}
                      <span className={item.episode.reward >= 0 ? "text-emerald-300" : "text-red-300"}>
                        R {item.episode.reward >= 0 ? "+" : ""}
                        {item.episode.reward.toFixed(2)}
                      </span>
                    </div>
                  )}
                  {item.fileAnalysis && (
                    <div className="shrink-0 font-mono text-[11px] text-emerald-200 tabular-nums">
                      {item.fileAnalysis.kind.toUpperCase()} · {item.fileAnalysis.size_human} ·{" "}
                      {item.fileAnalysis.latency_ms.toFixed(1)}ms
                    </div>
                  )}
                </div>

                {/* Episode Answer */}
                {item.episode && (
                  <>
                    <p className="whitespace-pre-line text-sm leading-relaxed text-white/90">
                      {getEpisodeAnswer(item.episode)}
                    </p>

                    <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                      <div className="flex flex-wrap gap-2">
                        {item.episode.sources.slice(0, 3).map((src, idx) => (
                          <a
                            key={`${src.url}-${idx}`}
                            href={src.url}
                            target="_blank"
                            rel="noreferrer"
                            className="inline-flex items-center gap-1 rounded-full border border-white/25 bg-white/10 px-3 py-1 text-[11px] text-white/90 hover:bg-white/20 transition-colors"
                          >
                            <span className="truncate max-w-[160px]">{src.domain}</span>
                            <ArrowUpRight className="h-3 w-3 shrink-0" />
                          </a>
                        ))}
                      </div>

                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          disabled={feedbackBusyId === getEpisodeId(item.episode)}
                          onClick={() => handleFeedback(getEpisodeId(item.episode!), 1)}
                          className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-xs transition-colors cursor-pointer ${
                            item.episode.feedback === 1
                              ? "border-emerald-300 bg-emerald-400/25 text-white"
                              : "border-white/25 bg-white/10 text-white/85 hover:bg-white/20"
                          }`}
                        >
                          <ThumbsUp className="h-3 w-3" />
                        </button>
                        <button
                          type="button"
                          disabled={feedbackBusyId === getEpisodeId(item.episode)}
                          onClick={() => handleFeedback(getEpisodeId(item.episode!), -1)}
                          className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-xs transition-colors cursor-pointer ${
                            item.episode.feedback === -1
                              ? "border-red-300 bg-red-400/25 text-white"
                              : "border-white/25 bg-white/10 text-white/85 hover:bg-white/20"
                          }`}
                        >
                          <ThumbsDown className="h-3 w-3" />
                        </button>
                      </div>
                    </div>
                  </>
                )}

                {/* File / Image / ZIP Analysis */}
                {item.fileAnalysis && (
                  <div className="space-y-2.5">
                    <div className="flex flex-col gap-3 sm:flex-row">
                      {item.fileAnalysis.previewUrl && item.fileAnalysis.kind === "image" && (
                        <img
                          src={item.fileAnalysis.previewUrl}
                          alt={item.fileAnalysis.filename}
                          className="h-24 w-32 shrink-0 rounded-xl border border-white/25 object-cover"
                        />
                      )}
                      <div className="space-y-1.5 text-sm leading-relaxed text-white/90">
                        <p>{item.fileAnalysis.summary}</p>
                        {item.fileAnalysis.keywords.length > 0 && (
                          <div className="font-mono text-xs text-white/75">
                            Keywords:{" "}
                            {item.fileAnalysis.keywords
                              .slice(0, 8)
                              .map((k) => k.term)
                              .join(" · ")}
                          </div>
                        )}
                      </div>
                    </div>

                    {item.fileAnalysis.entries.length > 0 && (
                      <div className="max-h-28 overflow-y-auto rounded-2xl border border-white/20 bg-black/20 p-3 font-mono text-[11px] space-y-1">
                        {item.fileAnalysis.entries.slice(0, 25).map((entry) => (
                          <div key={entry.path} className="flex items-center justify-between gap-2 text-white/85">
                            <span className="truncate">{entry.path}</span>
                            <span className="shrink-0 text-white/60">
                              {entry.note ? `${entry.note} · ` : ""}
                              {(entry.size_bytes / 1024).toFixed(1)} KB
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            ))}
            <div ref={bottomRef} />
          </div>
        )}

        {/* Frosted-Glass Prompt Composer Box matching image_bc0219ef.png */}
        <form
          onSubmit={handleSubmit}
          className={`relative rounded-[28px] border bg-white/10 p-5 backdrop-blur-2xl shadow-[0_20px_50px_rgba(0,10,45,0.35)] transition-all ${
            dragActive ? "border-emerald-300 bg-white/15" : "border-white/30"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".zip,.png,.jpg,.jpeg,.gif,.webp,.bmp,.svg,.txt,.md,.csv,.tsv,.json,.py,.ts,.tsx,.js,.jsx,.html,.xml,.yaml,.yml,.sql,.log"
            onChange={(e) => handleSelectFile(e.target.files?.[0] ?? null)}
            className="hidden"
          />

          {/* Attached File / Image / ZIP Chip */}
          {selectedFile && (
            <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-white/30 bg-white/15 px-3 py-1 text-xs text-white">
              {selectedFile.name.toLowerCase().endsWith(".zip") ? (
                <FileArchive className="h-3.5 w-3.5" />
              ) : selectedFile.type.startsWith("image/") ? (
                <ImageIcon className="h-3.5 w-3.5" />
              ) : (
                <FileText className="h-3.5 w-3.5" />
              )}
              <span className="max-w-[240px] truncate">{selectedFile.name}</span>
              <span className="text-white/70 font-mono">
                ({(selectedFile.size / 1024).toFixed(1)} KB)
              </span>
              <button
                type="button"
                onClick={() => handleSelectFile(null)}
                className="rounded-full p-0.5 hover:bg-white/20 cursor-pointer"
                aria-label="Remove attachment"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          )}

          <textarea
            rows={2}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit();
              }
            }}
            placeholder={
              selectedFile
                ? `Ask about ${selectedFile.name} or press send to analyze...`
                : "Ask anything..."
            }
            className="w-full resize-none bg-transparent text-lg text-white placeholder:text-white/70 focus:outline-none"
          />

          {/* Bottom Action Row matching the exact buttons & icons in image_bc0219ef.png */}
          <div className="mt-4 flex items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2.5">
              {/* Attachment Paperclip Circle Button */}
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                title="Upload file, image, or ZIP archive"
                aria-label="Upload file, image, or ZIP archive"
                className="flex h-10 w-10 items-center justify-center rounded-full border border-white/30 bg-white/10 text-white transition-colors hover:bg-white/20 cursor-pointer"
              >
                <Paperclip className="h-4 w-4" />
              </button>

              {/* Deep search Pill Button (maps to VERIFY_ACROSS_SOURCES) */}
              <button
                type="button"
                onClick={() =>
                  setSearchMode((prev) =>
                    prev === "VERIFY_ACROSS_SOURCES" ? "AUTO" : "VERIFY_ACROSS_SOURCES"
                  )
                }
                className={`inline-flex h-10 items-center gap-2 rounded-full border px-4 text-sm font-medium transition-colors cursor-pointer whitespace-nowrap ${
                  searchMode === "VERIFY_ACROSS_SOURCES"
                    ? "border-white bg-white/25 text-white"
                    : "border-white/30 bg-white/10 text-white/95 hover:bg-white/20"
                }`}
              >
                <Search className="h-4 w-4" />
                Deep search
              </button>

              {/* Search Pill Button (maps to SEARCH_WEB_AND_STORE) */}
              <button
                type="button"
                onClick={() => {
                  setOfflineMode(false);
                  setSearchMode((prev) =>
                    prev === "SEARCH_WEB_AND_STORE" ? "AUTO" : "SEARCH_WEB_AND_STORE"
                  );
                }}
                className={`inline-flex h-10 items-center gap-2 rounded-full border px-4 text-sm font-medium transition-colors cursor-pointer whitespace-nowrap ${
                  !offlineMode && searchMode === "SEARCH_WEB_AND_STORE"
                    ? "border-white bg-white/25 text-white"
                    : "border-white/30 bg-white/10 text-white/95 hover:bg-white/20"
                }`}
              >
                <Globe className="h-4 w-4" />
                Search
              </button>

              {/* Offline Mode Pill Button */}
              <button
                type="button"
                onClick={() => setOfflineMode((prev) => !prev)}
                title="Use saved SQLite conversations & memories without external web requests"
                className={`inline-flex h-10 items-center gap-2 rounded-full border px-4 text-sm font-medium transition-colors cursor-pointer whitespace-nowrap ${
                  offlineMode
                    ? "border-emerald-300 bg-emerald-400/25 text-white"
                    : "border-white/30 bg-white/10 text-white/95 hover:bg-white/20"
                }`}
              >
                <WifiOff className="h-4 w-4" />
                Offline
              </button>
            </div>

            <div className="flex items-center gap-2.5 shrink-0">
              {/* Voice / Quick Prompt Circle Button */}
              <button
                type="button"
                onClick={handleVoiceOrPrompt}
                title={listening ? "Listening..." : "Voice input or sample prompt"}
                aria-label="Voice input or sample prompt"
                className={`flex h-10 w-10 items-center justify-center rounded-full border transition-colors cursor-pointer ${
                  listening
                    ? "border-emerald-300 bg-emerald-400/30 text-white"
                    : "border-white/30 bg-white/15 text-white hover:bg-white/25"
                }`}
              >
                <AudioLines className="h-4 w-4" />
              </button>

              {/* Green Up-Arrow Submit Button */}
              <button
                type="submit"
                disabled={submitting || (!query.trim() && !selectedFile)}
                aria-label="Submit"
                className="flex h-10 w-10 items-center justify-center rounded-full bg-[#4ADE80] text-[#05338f] shadow-md transition-transform hover:scale-105 hover:bg-[#5ce88e] disabled:opacity-50 disabled:hover:scale-100 cursor-pointer"
              >
                <ArrowUp className="h-5 w-5 stroke-[2.4]" />
              </button>
            </div>
          </div>
        </form>
      </main>

      {/* Slide-Over RL Memory & LinUCB Policy Drawer */}
      {drawerOpen && (
        <div className="fixed inset-0 z-40 flex justify-end bg-black/45 backdrop-blur-sm">
          <div className="flex h-full w-full max-w-lg flex-col border-l border-white/20 bg-[#051a52]/95 p-6 text-white shadow-2xl overflow-y-auto">
            <div className="flex items-center justify-between border-b border-white/15 pb-4">
              <div>
                <h2 className="font-display text-lg font-bold">SQLite Memory &amp; LinUCB Policy</h2>
                <p className="text-xs text-white/70">
                  Local contextual bandit state · Zero external LLM APIs
                </p>
              </div>
              <button
                type="button"
                onClick={() => setDrawerOpen(false)}
                className="rounded-full border border-white/20 p-1.5 hover:bg-white/15 cursor-pointer"
                aria-label="Close drawer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Stats Grid */}
            <div className="mt-4 grid grid-cols-2 gap-3 font-mono tabular-nums">
              <div className="rounded-2xl border border-white/15 bg-white/10 p-3">
                <div className="text-[11px] text-white/70">Total Episodes</div>
                <div className="mt-0.5 text-lg font-bold">{stats?.total_episodes ?? 0}</div>
              </div>
              <div className="rounded-2xl border border-white/15 bg-white/10 p-3">
                <div className="text-[11px] text-white/70">Cache Hit Rate</div>
                <div className="mt-0.5 text-lg font-bold text-emerald-300">
                  {((stats?.cache_hit_rate ?? 0) * 100).toFixed(1)}%
                </div>
              </div>
              <div className="rounded-2xl border border-white/15 bg-white/10 p-3">
                <div className="text-[11px] text-white/70">Mean Reward</div>
                <div className="mt-0.5 text-lg font-bold">
                  {(stats?.avg_reward ?? 0) >= 0 ? "+" : ""}
                  {(stats?.avg_reward ?? 0).toFixed(3)}
                </div>
              </div>
              <div className="rounded-2xl border border-white/15 bg-white/10 p-3">
                <div className="text-[11px] text-white/70">Mean Latency</div>
                <div className="mt-0.5 text-lg font-bold">
                  {(stats?.avg_latency_ms ?? 0).toFixed(1)} ms
                </div>
              </div>
            </div>

            {/* Learned LinUCB Policy Weights */}
            <div className="mt-5">
              <h3 className="text-xs font-semibold tracking-wider text-white/80 uppercase">
                LinUCB Feature Weights (theta)
              </h3>
              <div className="mt-2 overflow-x-auto rounded-2xl border border-white/15 bg-white/5 p-3">
                <table className="w-full text-left text-[11px] font-mono tabular-nums">
                  <thead>
                    <tr className="border-b border-white/15 text-white/70">
                      <th className="py-1.5 pr-2 font-sans font-medium">Feature</th>
                      <th className="py-1.5 px-2 text-right">Local</th>
                      <th className="py-1.5 px-2 text-right">Web</th>
                      <th className="py-1.5 pl-2 text-right">Deep</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/10">
                    {FEATURE_KEYS.map((fk) => (
                      <tr key={fk}>
                        <td className="py-1.5 pr-2 font-sans text-white/90">
                          {FEATURE_LABELS[fk]}
                        </td>
                        {(
                          [
                            "RETRIEVE_LOCAL_MEMORY",
                            "SEARCH_WEB_AND_STORE",
                            "VERIFY_ACROSS_SOURCES",
                          ] as ActionName[]
                        ).map((act) => {
                          const w = agentState?.policy_weights?.[act]?.weights?.[fk] ?? 0;
                          return (
                            <td
                              key={act}
                              className={`py-1.5 px-2 text-right ${
                                w > 0.05 ? "text-emerald-300" : w < -0.05 ? "text-pink-300" : "text-white/75"
                              }`}
                            >
                              {w >= 0 ? "+" : ""}
                              {w.toFixed(2)}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* SQLite Knowledge Base Search */}
            <div className="mt-5 flex-1 space-y-2.5">
              <div className="flex items-center justify-between">
                <h3 className="inline-flex items-center gap-1.5 text-xs font-semibold tracking-wider text-white/80 uppercase">
                  <Database className="h-3.5 w-3.5" />
                  SQLite Memory ({filteredMemories.length})
                </h3>
                <button
                  type="button"
                  onClick={handleReset}
                  className="inline-flex items-center gap-1 text-xs text-white/75 hover:text-white cursor-pointer"
                >
                  <RotateCcw className="h-3 w-3" />
                  Reset DB
                </button>
              </div>

              <input
                type="search"
                value={memorySearch}
                onChange={(e) => setMemorySearch(e.target.value)}
                placeholder="Search stored facts or domains..."
                className="w-full rounded-full border border-white/25 bg-white/10 px-4 py-2 text-xs text-white placeholder:text-white/60 focus:border-white/50 focus:outline-none"
              />

              <div className="space-y-2 max-h-60 overflow-y-auto pr-1">
                {filteredMemories.length === 0 ? (
                  <p className="py-4 text-center text-xs text-white/60">No stored memories yet.</p>
                ) : (
                  filteredMemories.map((mem) => (
                    <div
                      key={mem.id}
                      className="rounded-2xl border border-white/15 bg-white/10 p-3 text-xs space-y-1"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <button
                          type="button"
                          onClick={() => {
                            setQuery(mem.query_text);
                            setDrawerOpen(false);
                          }}
                          className="font-semibold text-white hover:underline text-left truncate cursor-pointer"
                        >
                          {mem.query_text}
                        </button>
                        <span className="shrink-0 font-mono text-[10px] text-emerald-300">
                          {mem.reliability_score.toFixed(2)}
                        </span>
                      </div>
                      <p className="text-white/80 line-clamp-2">{mem.answer_text}</p>
                      <div className="font-mono text-[10px] text-white/60">
                        {mem.domain} · {mem.access_count} hits
                      </div>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
