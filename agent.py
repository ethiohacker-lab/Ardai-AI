"""Self-contained Web-Grounded RL Agent (no external LLM APIs) with CLI demo & JSON interface."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from memory import MemoryStore, tokenize
from file_analyzer import analyze_file
from rl_policy import (
    Action,
    LinUCBPolicy,
    StateFeatures,
    compute_reward,
    extract_state_features,
)
from web_search import (
    WebSourceResult,
    compute_consensus,
    search_web,
    synthesize_answer,
)


META_FOLLOWUP_TOKENS = frozenset({
    "command", "commands", "example", "examples", "flag", "flags", "option",
    "options", "syntax", "usage", "detail", "details", "feature", "features",
    "pro", "pros", "con", "cons", "advantage", "advantages", "disadvantage",
    "disadvantages", "tutorial", "guide", "step", "steps", "more", "list",
    "summary", "overview", "difference", "differences", "alternative",
    "alternatives", "format", "formats", "parameter", "parameters", "use",
    "used", "works", "work",
})

PRONOUN_TOKENS = frozenset({"it", "its", "this", "that", "they", "them", "those", "these"})


class WebGroundedRLAgent:
    """Contextual-bandit AI agent combining persistent SQLite memory and live web grounding."""

    def __init__(
        self,
        db_path: str = "agent_memory.db",
        alpha: float = 0.45,
        search_timeout: float = 5.0,
    ) -> None:
        self.store = MemoryStore(db_path=db_path)
        self.policy = LinUCBPolicy(store=self.store, alpha=alpha)
        self.search_timeout = search_timeout

    def close(self) -> None:
        self.store.close()

    def _resolve_conversational_query(self, raw_query: str) -> Tuple[str, Optional[str]]:
        """Resolve underspecified follow-up queries ('give me commands', 'how does it work?') against SQLite episode history."""
        q_lower = raw_query.lower().strip()
        raw_words = re.findall(r"[a-z0-9']+", q_lower)
        content_tokens = tokenize(raw_query)

        has_pronoun = any(w in PRONOUN_TOKENS for w in raw_words)
        starts_continuation = bool(
            re.match(
                r"^(give me|show me|list|what about|how about|tell me more|explain more|more on|and what|also|how does it|what are its)\b",
                q_lower,
            )
        )
        all_meta = bool(content_tokens) and all(t in META_FOLLOWUP_TOKENS for t in content_tokens)

        if not (has_pronoun or starts_continuation or all_meta):
            return raw_query, None

        recent = self.store.list_episodes(limit=6)
        topic: Optional[str] = None
        for ep in recent:
            candidate = str(ep.get("resolved_query") or ep.get("query_text") or "").strip()
            if not candidate:
                continue
            cand_toks = [t for t in tokenize(candidate) if t not in META_FOLLOWUP_TOKENS]
            if cand_toks:
                topic = " ".join(cand_toks[:4])
                break

        if not topic:
            return raw_query, None

        # Avoid duplicating topic if already present
        if all(t in content_tokens for t in topic.split()):
            return raw_query, None

        # Replace pronouns or prepend topic cleanly
        cleaned_followup = re.sub(
            r"\b(it|its|this|that|they|them|those|these)\b",
            topic,
            raw_query,
            flags=re.IGNORECASE,
        )
        if cleaned_followup == raw_query:
            suffix = " ".join(content_tokens) if content_tokens else raw_query
            resolved = f"{topic} {suffix}".strip()
        else:
            resolved = cleaned_followup.strip()
        return resolved, topic

    @staticmethod
    def _match_agent_identity(raw_query: str) -> Optional[str]:
        """Answer direct identity, greeting, and capability questions directly as Arda'i."""
        q_norm = re.sub(r"[^a-z0-9\s']", " ", raw_query.lower()).strip()
        q_norm = " ".join(q_norm.split())

        if q_norm in {"hi", "hello", "hey", "hi arda'i", "hello arda'i", "hey arda'i"}:
            return (
                "Hello! I'm Arda'i, a self-contained Reinforcement Learning and web-grounded AI agent. "
                "Ask me any question, click Deep search for multi-source verification, or attach a file, image, or ZIP archive to analyze."
            )

        if re.search(
            r"\b(what is your name|what's your name|whats your name|who are you|tell me about yourself|introduce yourself)\b",
            q_norm,
        ):
            return (
                "I'm Arda'i, a local Reinforcement Learning AI agent powered by a LinUCB contextual bandit "
                "and persistent SQLite memory—running completely without external LLM API keys. "
                "I learn when to answer fast from local memory, search live web sources, or verify facts across multiple domains, "
                "and I can also analyze uploaded files, images, and ZIP archives locally."
            )

        if re.search(
            r"\b(what can you do|how do you work|your capabilities|help me understand you)\b",
            q_norm,
        ):
            return (
                "I combine three RL-selected retrieval strategies—fast SQLite BM25 memory, live multi-source web search, "
                "and cross-domain consensus verification—while updating my LinUCB policy weights from latency, consensus, "
                "and your +1/-1 feedback. You can also upload text, code, CSV, JSON, image, or ZIP files for local analysis."
            )
        return None

    def ask(
        self,
        query: str,
        force_action: Optional[Action] = None,
        explore: bool = True,
        offline: bool = False,
    ) -> Dict[str, Any]:
        """Run one full RL episode: Observe State -> Select Action -> Act -> Reward -> Update Policy."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query must not be empty.")

        start_ns = time.perf_counter_ns()
        identity_reply = self._match_agent_identity(clean_query)
        if identity_reply is not None:
            latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 2)
            state = extract_state_features(clean_query, [])
            action = Action.RETRIEVE_LOCAL_MEMORY
            action_scores = self.policy.score_actions(state, explore=explore)
            reward_breakdown = compute_reward(
                action=action,
                confidence=0.98,
                consensus_score=1.0,
                latency_ms=latency_ms,
                cache_hit=True,
                memory_miss=False,
                feedback_rating=0,
            )
            episode_id = self.store.record_episode(
                query_text=clean_query,
                resolved_query=clean_query,
                state_vector=state.to_vector(),
                action=action.value,
                reward=reward_breakdown.total,
                reward_breakdown=reward_breakdown.to_dict(),
                latency_ms=latency_ms,
                cache_hit=True,
                confidence=0.98,
                consensus_score=1.0,
                answer_preview=identity_reply,
                sources=[],
            )
            return {
                "episode_id": episode_id,
                "query": clean_query,
                "resolved_query": clean_query,
                "context_topic": None,
                "action": action.value,
                "answer": identity_reply,
                "sources": [],
                "cache_hit": True,
                "memory_miss": False,
                "offline_mode": offline,
                "offline_fallback": False,
                "latency_ms": latency_ms,
                "confidence": 0.98,
                "consensus_score": 1.0,
                "reward": round(reward_breakdown.total, 4),
                "reward_breakdown": reward_breakdown.to_dict(),
                "state": state.to_dict(),
                "action_scores": action_scores,
            }

        effective_query, context_topic = self._resolve_conversational_query(clean_query)

        # 1. Observe State: probe local memory using resolved query
        local_matches = self.store.retrieve(effective_query, top_k=5, record_access=False)
        state = extract_state_features(effective_query, local_matches)

        # 2. Policy selects discrete action (constrained to local memory when offline=True)
        if offline:
            action = Action.RETRIEVE_LOCAL_MEMORY
            action_scores = self.policy.score_actions(state, explore=False)
        elif force_action is not None:
            action = force_action
            action_scores = self.policy.score_actions(state, explore=explore)
        else:
            action, action_scores = self.policy.select_action(state, explore=explore)

        # 3. Execute selected action
        cache_hit = False
        memory_miss = False
        offline_fallback = False
        confidence = 0.0
        consensus_score = 0.0
        answer = ""
        sources: List[Dict[str, Any]] = []

        def _retrieve_offline_answer(min_sim: float) -> bool:
            nonlocal cache_hit, confidence, consensus_score, answer, sources
            if local_matches and local_matches[0].similarity >= min_sim:
                self.store.retrieve(effective_query, top_k=3, record_access=True)
                best = local_matches[0]
                cache_hit = True
                confidence = round(
                    min(0.98, 0.65 * best.similarity + 0.35 * best.entry.reliability_score),
                    4,
                )
                consensus_score = best.entry.consensus_score
                answer = best.entry.answer_text
                seen_urls: set[str] = set()
                for m in local_matches[:4]:
                    if m.similarity >= max(0.22, min_sim - 0.12) and m.entry.url not in seen_urls:
                        seen_urls.add(m.entry.url)
                        sources.append(
                            {
                                "title": m.entry.title,
                                "url": m.entry.url,
                                "domain": m.entry.domain,
                                "reliability_score": round(m.entry.reliability_score, 4),
                                "relevance_score": round(m.similarity, 4),
                                "provider": "sqlite_memory",
                            }
                        )
                return True

            # Fallback to saved conversation episodes if no memory entry crossed min_sim
            if offline or min_sim <= 0.35:
                ep_hits = self.store.search_episodes(effective_query, top_k=3)
                if ep_hits and float(ep_hits[0].get("match_score", 0.0)) >= 0.45:
                    best_ep = ep_hits[0]
                    cache_hit = True
                    confidence = round(min(0.85, float(best_ep.get("match_score", 0.5)) * 0.9), 4)
                    consensus_score = float(best_ep.get("consensus_score", 0.5))
                    answer = str(best_ep.get("answer_preview") or "")
                    sources = list(best_ep.get("sources") or [])[:3]
                    return bool(answer)
            return False

        if action == Action.RETRIEVE_LOCAL_MEMORY:
            threshold = 0.28 if offline else 0.58
            if not _retrieve_offline_answer(threshold):
                memory_miss = True
                confidence = 0.12
                consensus_score = 0.0
                if offline:
                    recent_mems = self.store.list_memories(limit=5)
                    topics = ", ".join(m["query_text"] for m in recent_mems[:4])
                    answer = (
                        "Offline mode is active and no saved conversation or local SQLite memory matched this query."
                        + (f" Saved offline topics include: {topics}." if topics else "")
                    )
                else:
                    answer = (
                        "No sufficiently confident local memory matched this query yet. "
                        "RL policy received a miss penalty and will favor web retrieval next time."
                    )

        elif action == Action.SEARCH_WEB_AND_STORE:
            web_results = search_web(
                effective_query,
                max_results=5,
                timeout=self.search_timeout,
                deep_verify=False,
            )
            if web_results:
                answer = synthesize_answer(effective_query, web_results, max_sentences=3)
                consensus_score = compute_consensus(effective_query, web_results)
                top = web_results[0]
                confidence = round(
                    min(0.96, 0.50 * top.relevance_score + 0.35 * top.reliability_score + 0.15 * consensus_score),
                    4,
                )
                self._persist_web_results(effective_query, answer, web_results, consensus_score)
                sources = [self._source_dict(r) for r in web_results[:4]]
            elif _retrieve_offline_answer(0.28):
                offline_fallback = True
            else:
                confidence = 0.15
                consensus_score = 0.0
                answer = "Web search is unavailable or timed out, and no matching offline memory was found yet."

        elif action == Action.VERIFY_ACROSS_SOURCES:
            web_results = search_web(
                effective_query,
                max_results=6,
                timeout=self.search_timeout + 1.0,
                deep_verify=True,
            )
            if web_results:
                verified = self._select_diverse_sources(web_results, max_sources=4)
                answer = synthesize_answer(effective_query, verified, max_sentences=3)
                consensus_score = compute_consensus(effective_query, verified)
                avg_rel = sum(r.relevance_score for r in verified) / len(verified)
                avg_trust = sum(r.reliability_score for r in verified) / len(verified)
                confidence = round(
                    min(0.99, 0.40 * avg_rel + 0.30 * avg_trust + 0.30 * consensus_score),
                    4,
                )
                self._persist_web_results(effective_query, answer, verified, consensus_score)
                sources = [self._source_dict(r) for r in verified]
            elif _retrieve_offline_answer(0.28):
                offline_fallback = True
            else:
                confidence = 0.15
                consensus_score = 0.0
                answer = "Cross-source verification is unavailable or timed out, and no matching offline memory was found."

        latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 2)

        # 4. Compute reward and update RL policy weights
        reward_breakdown = compute_reward(
            action=action,
            confidence=confidence,
            consensus_score=consensus_score,
            latency_ms=latency_ms,
            cache_hit=cache_hit,
            memory_miss=memory_miss,
            feedback_rating=0,
        )
        self.policy.update(state, action, reward_breakdown.total)

        episode_id = self.store.record_episode(
            query_text=clean_query,
            resolved_query=effective_query,
            state_vector=state.to_vector(),
            action=action.value,
            reward=reward_breakdown.total,
            reward_breakdown=reward_breakdown.to_dict(),
            latency_ms=latency_ms,
            cache_hit=cache_hit,
            confidence=confidence,
            consensus_score=consensus_score,
            answer_preview=answer,
            sources=sources,
        )

        return {
            "episode_id": episode_id,
            "query": clean_query,
            "resolved_query": effective_query,
            "context_topic": context_topic,
            "action": action.value,
            "answer": answer,
            "sources": sources,
            "cache_hit": cache_hit,
            "memory_miss": memory_miss,
            "offline_mode": offline,
            "offline_fallback": offline_fallback,
            "latency_ms": latency_ms,
            "confidence": confidence,
            "consensus_score": consensus_score,
            "reward": round(reward_breakdown.total, 4),
            "reward_breakdown": reward_breakdown.to_dict(),
            "state": state.to_dict(),
            "action_scores": action_scores,
        }

    def apply_feedback(self, episode_id: int, rating: int) -> Dict[str, Any]:
        """Apply explicit user feedback (+1 or -1) and update LinUCB weights retroactively."""
        if rating not in (-1, 1):
            raise ValueError("Rating must be +1 or -1.")

        episode = self.store.get_episode(episode_id)
        if not episode:
            raise ValueError(f"Episode {episode_id} not found.")

        old_feedback = int(episode["feedback"])
        action = Action(episode["action"])
        breakdown = compute_reward(
            action=action,
            confidence=float(episode["confidence"]),
            consensus_score=float(episode["consensus_score"]),
            latency_ms=float(episode["latency_ms"]),
            cache_hit=bool(episode["cache_hit"]),
            memory_miss=float(episode["reward_breakdown"].get("miss_penalty", 0.0)) < 0,
            feedback_rating=rating,
        )

        old_fb_delta = float(episode["reward_breakdown"].get("feedback_delta", 0.0))
        delta_diff = breakdown.feedback_delta - old_fb_delta

        if old_feedback != rating and abs(delta_diff) > 1e-6:
            self.policy.apply_feedback_delta(episode["state"], action, delta_diff)
            self.store.update_episode_feedback(
                episode_id, rating, breakdown.total, breakdown.to_dict()
            )

        return {
            "episode_id": episode_id,
            "feedback": rating,
            "updated_reward": round(breakdown.total, 4),
            "reward_breakdown": breakdown.to_dict(),
            "policy_weights": self.policy.get_weights_summary(),
        }

    def _persist_web_results(
        self,
        query: str,
        synthesized_answer: str,
        results: List[WebSourceResult],
        consensus_score: float,
    ) -> None:
        domains = {r.domain for r in results}
        for res in results[:5]:
            self.store.upsert_memory(
                query_text=query,
                answer_text=synthesized_answer,
                snippet=res.snippet,
                url=res.url,
                domain=res.domain,
                title=res.title,
                reliability_score=res.reliability_score,
                source_count=len(domains),
                consensus_score=consensus_score,
            )

    @staticmethod
    def _select_diverse_sources(results: List[WebSourceResult], max_sources: int = 4) -> List[WebSourceResult]:
        chosen: List[WebSourceResult] = []
        seen_domains: set[str] = set()
        for res in results:
            if res.domain not in seen_domains:
                chosen.append(res)
                seen_domains.add(res.domain)
            if len(chosen) >= max_sources:
                return chosen
        for res in results:
            if res not in chosen:
                chosen.append(res)
            if len(chosen) >= max_sources:
                break
        return chosen

    @staticmethod
    def _source_dict(res: WebSourceResult) -> Dict[str, Any]:
        return {
            "title": res.title,
            "url": res.url,
            "domain": res.domain,
            "reliability_score": round(res.reliability_score, 4),
            "relevance_score": round(res.relevance_score, 4),
            "provider": res.provider,
        }


def run_learning_demo(agent: WebGroundedRLAgent, reset_first: bool = True) -> Dict[str, Any]:
    """Demonstrate multi-run RL adaptation: cold web grounding -> fast cache exploitation -> feedback tuning."""
    if reset_first:
        agent.store.reset()
        agent.policy.reset()

    curriculum = [
        # Round 1: Cold-start queries (novel facts + cross-source verification)
        ("What is Write-Ahead Logging in SQLite?", 1),
        ("Explain LinUCB contextual bandit algorithm", 1),
        ("What is BM25 ranking in information retrieval?", 1),
        # Round 2: Repeat & paraphrased queries (agent learns to exploit RETRIEVE_LOCAL_MEMORY)
        ("What is Write-Ahead Logging in SQLite?", 1),
        ("Explain LinUCB contextual bandit", 1),
        ("How does BM25 ranking work?", 1),
        # Round 3: Cross-source verification query + repeat fast cache pass
        ("Compare and verify Python asyncio vs threading", 1),
        ("What is Write-Ahead Logging in SQLite?", 1),
        ("Compare Python asyncio vs threading", 1),
    ]

    episodes: List[Dict[str, Any]] = []
    running_rewards: List[float] = []

    for idx, (query, simulated_feedback) in enumerate(curriculum, start=1):
        res = agent.ask(query)
        # Apply user feedback after high-confidence hits so policy updates reflect real utility
        if not res["memory_miss"] and res["confidence"] >= 0.45:
            fb_res = agent.apply_feedback(res["episode_id"], simulated_feedback)
            res["reward"] = fb_res["updated_reward"]
            res["feedback"] = simulated_feedback
        else:
            res["feedback"] = 0

        running_rewards.append(res["reward"])
        res["round_index"] = idx
        res["cumulative_avg_reward"] = round(sum(running_rewards) / len(running_rewards), 4)
        episodes.append(res)

    return {
        "episodes": episodes,
        "stats": agent.store.get_stats(),
        "policy_weights": agent.policy.get_weights_summary(),
    }


def _print_episode_human(res: Dict[str, Any]) -> None:
    print(f"\n[Episode #{res['episode_id']}] Query: {res['query']}")
    print(
        f"  Action: {res['action']} | Cache Hit: {res['cache_hit']} | "
        f"Latency: {res['latency_ms']:.1f}ms | Confidence: {res['confidence']:.2f} | "
        f"Consensus: {res['consensus_score']:.2f} | Reward: {res['reward']:+.3f}"
    )
    print(f"  Answer: {res['answer']}")
    if res["sources"]:
        print("  Sources:")
        for src in res["sources"][:3]:
            print(f"    - {src['title']} ({src['domain']}, trust={src['reliability_score']:.2f}) -> {src['url']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Self-contained RL & Web-Grounded Memory AI Agent (No External LLM APIs)"
    )
    parser.add_argument("--db", default="agent_memory.db", help="SQLite database file path")
    parser.add_argument("--query", "-q", type=str, help="Ask a single question")
    parser.add_argument(
        "--action",
        choices=[a.value for a in Action],
        default=None,
        help="Optional forced action (default: LinUCB RL policy)",
    )
    parser.add_argument("--no-explore", action="store_true", help="Disable UCB exploration bonus")
    parser.add_argument("--offline", action="store_true", help="Force offline mode (SQLite memory & past conversations only)")
    parser.add_argument("--alpha", type=float, default=0.45, help="LinUCB exploration coefficient")
    parser.add_argument("--analyze", type=str, help="Analyze a local file, image, or ZIP archive")
    parser.add_argument("--filename", type=str, default="", help="Original uploaded filename")
    parser.add_argument("--question", type=str, default="", help="Optional question about the uploaded file")
    parser.add_argument("--no-ingest", action="store_true", help="Do not store analyzed file in SQLite memory")
    parser.add_argument("--feedback", nargs=2, metavar=("EPISODE_ID", "RATING"), help="Apply +1 or -1 feedback")
    parser.add_argument("--demo", action="store_true", help="Run multi-round RL learning benchmark")
    parser.add_argument("--no-reset", action="store_true", help="Keep existing DB when running --demo")
    parser.add_argument("--stats", action="store_true", help="Print memory & RL policy statistics")
    parser.add_argument("--state", action="store_true", help="Dump full dashboard state (stats, weights, memories, episodes)")
    parser.add_argument("--reset", action="store_true", help="Reset SQLite memories, episodes, and RL weights")
    parser.add_argument("--interactive", action="store_true", help="Start interactive CLI loop")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args()

    agent = WebGroundedRLAgent(db_path=args.db, alpha=args.alpha)
    try:
        if args.analyze:
            out = analyze_file(
                file_path=args.analyze,
                original_name=args.filename,
                question=args.question,
                store=agent.store,
                ingest=not args.no_ingest,
            )
            print(json.dumps(out, indent=2) if args.json else out["summary"])
            return

        if args.reset:
            agent.store.reset()
            agent.policy.reset()
            out = {"status": "reset", "stats": agent.store.get_stats()}
            print(json.dumps(out, indent=2) if args.json else "Memory and RL policy weights reset.")
            return

        if args.feedback:
            ep_id = int(args.feedback[0])
            rating = int(args.feedback[1])
            out = agent.apply_feedback(ep_id, rating)
            print(json.dumps(out, indent=2) if args.json else f"Applied feedback {rating:+d} to episode #{ep_id}.")
            return

        if args.demo:
            out = run_learning_demo(agent, reset_first=not args.no_reset)
            if args.json:
                print(json.dumps(out, indent=2))
            else:
                print("=== Multi-Run RL Learning Demo (No LLM API Keys) ===")
                for ep in out["episodes"]:
                    _print_episode_human(ep)
                print("\n=== Summary ===")
                print(json.dumps(out["stats"], indent=2))
            return

        if args.state:
            out = {
                "stats": agent.store.get_stats(),
                "policy_weights": agent.policy.get_weights_summary(),
                "memories": agent.store.list_memories(limit=100),
                "episodes": agent.store.list_episodes(limit=100),
            }
            print(json.dumps(out, indent=2))
            return

        if args.stats:
            out = {
                "stats": agent.store.get_stats(),
                "policy_weights": agent.policy.get_weights_summary(),
            }
            print(json.dumps(out, indent=2))
            return

        if args.query:
            forced = Action(args.action) if args.action else None
            res = agent.ask(args.query, force_action=forced, explore=not args.no_explore, offline=args.offline)
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                _print_episode_human(res)
            return

        if args.interactive:
            print("RL Web-Grounded Agent (type 'exit' to quit, '+1' / '-1' after an answer to give feedback)")
            last_ep_id: Optional[int] = None
            while True:
                try:
                    line = input("\nQuery> ").strip()
                except EOFError:
                    break
                if not line or line.lower() in {"exit", "quit"}:
                    break
                if line in {"+1", "-1"} and last_ep_id is not None:
                    fb = agent.apply_feedback(last_ep_id, int(line))
                    print(f"Feedback recorded. Updated reward: {fb['updated_reward']:+.3f}")
                    continue
                res = agent.ask(line)
                last_ep_id = res["episode_id"]
                _print_episode_human(res)
            return

        # Default behavior if invoked with no flags: run the learning demo
        out = run_learning_demo(agent, reset_first=True)
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print("=== Multi-Run RL Learning Demo (No LLM API Keys) ===")
            for ep in out["episodes"]:
                _print_episode_human(ep)
            print("\n=== Final Policy & Memory Stats ===")
            print(json.dumps(out["stats"], indent=2))

    except Exception as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
        else:
            print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        agent.close()


if __name__ == "__main__":
    main()
