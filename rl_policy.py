"""Contextual Bandit Reinforcement Learning policy (LinUCB) with SQLite persistence."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from memory import MemoryMatch, MemoryStore

try:
    import numpy as np  # type: ignore
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


class Action(str, Enum):
    RETRIEVE_LOCAL_MEMORY = "RETRIEVE_LOCAL_MEMORY"
    SEARCH_WEB_AND_STORE = "SEARCH_WEB_AND_STORE"
    VERIFY_ACROSS_SOURCES = "VERIFY_ACROSS_SOURCES"


FEATURE_NAMES: Tuple[str, ...] = (
    "bias",
    "max_memory_sim",
    "mean_top3_reliability",
    "memory_freshness",
    "query_complexity",
    "freshness_or_verify_signal",
    "local_hit_density",
    "historical_feedback_score",
)

STATE_DIM = len(FEATURE_NAMES)


@dataclass
class StateFeatures:
    bias: float
    max_memory_sim: float
    mean_top3_reliability: float
    memory_freshness: float
    query_complexity: float
    freshness_or_verify_signal: float
    local_hit_density: float
    historical_feedback_score: float

    def to_vector(self) -> List[float]:
        return [
            self.bias,
            self.max_memory_sim,
            self.mean_top3_reliability,
            self.memory_freshness,
            self.query_complexity,
            self.freshness_or_verify_signal,
            self.local_hit_density,
            self.historical_feedback_score,
        ]

    def to_dict(self) -> Dict[str, float]:
        return {name: round(val, 4) for name, val in zip(FEATURE_NAMES, self.to_vector())}


@dataclass
class RewardBreakdown:
    quality_reward: float
    consensus_reward: float
    cache_speed_bonus: float
    latency_penalty: float
    miss_penalty: float
    feedback_delta: float
    total: float

    def to_dict(self) -> Dict[str, float]:
        return {k: round(float(v), 4) for k, v in asdict(self).items()}


def extract_state_features(query: str, matches: List[MemoryMatch]) -> StateFeatures:
    """Build normalized 8D context vector from the query and local memory probe."""
    q_lower = query.lower()
    words = re.findall(r"[a-z0-9]+", q_lower)
    complexity = min(1.0, len(words) / 14.0)

    verify_cues = (
        "latest", "current", "recent", "2025", "2026", "compare", "versus",
        "vs", "verify", "proof", "source", "benchmark", "accurate", "why",
    )
    has_verify_signal = 1.0 if any(cue in q_lower for cue in verify_cues) else 0.0

    if not matches:
        return StateFeatures(
            bias=1.0,
            max_memory_sim=0.0,
            mean_top3_reliability=0.0,
            memory_freshness=0.0,
            query_complexity=complexity,
            freshness_or_verify_signal=has_verify_signal,
            local_hit_density=0.0,
            historical_feedback_score=0.5,
        )

    top3 = matches[:3]
    max_sim = max(m.similarity for m in matches)
    mean_rel = sum(m.entry.reliability_score for m in top3) / len(top3)
    top_freshness = matches[0].freshness
    hit_density = sum(1 for m in matches if m.similarity >= 0.55) / max(1, len(matches))
    hist_fb = sum(m.feedback_ratio for m in top3) / len(top3)

    return StateFeatures(
        bias=1.0,
        max_memory_sim=max(0.0, min(1.0, max_sim)),
        mean_top3_reliability=max(0.0, min(1.0, mean_rel)),
        memory_freshness=max(0.0, min(1.0, top_freshness)),
        query_complexity=complexity,
        freshness_or_verify_signal=has_verify_signal,
        local_hit_density=max(0.0, min(1.0, hit_density)),
        historical_feedback_score=max(0.0, min(1.0, hist_fb)),
    )


def compute_reward(
    action: Action,
    confidence: float,
    consensus_score: float,
    latency_ms: float,
    cache_hit: bool,
    memory_miss: bool = False,
    feedback_rating: int = 0,
) -> RewardBreakdown:
    """Compute multi-objective RL reward combining accuracy, consensus, speed, and feedback."""
    quality_reward = 0.65 * max(0.0, min(1.0, confidence))
    consensus_reward = 0.35 * max(0.0, min(1.0, consensus_score))
    cache_speed_bonus = 0.32 if (cache_hit and confidence >= 0.55) else 0.0
    latency_penalty = -min(0.45, 0.06 * (max(0.0, latency_ms) / 1000.0))
    miss_penalty = -0.55 if (action == Action.RETRIEVE_LOCAL_MEMORY and memory_miss) else 0.0

    if feedback_rating > 0:
        feedback_delta = 0.60
    elif feedback_rating < 0:
        feedback_delta = -0.75
    else:
        feedback_delta = 0.0

    total = (
        quality_reward
        + consensus_reward
        + cache_speed_bonus
        + latency_penalty
        + miss_penalty
        + feedback_delta
    )
    return RewardBreakdown(
        quality_reward=quality_reward,
        consensus_reward=consensus_reward,
        cache_speed_bonus=cache_speed_bonus,
        latency_penalty=latency_penalty,
        miss_penalty=miss_penalty,
        feedback_delta=feedback_delta,
        total=total,
    )


# --- Pure-Python linear algebra helpers (used when numpy is unavailable) ---

def _identity(n: int, scale: float = 1.0) -> List[List[float]]:
    return [[scale if i == j else 0.0 for j in range(n)] for i in range(n)]


def _mat_inv(matrix: List[List[float]]) -> List[List[float]]:
    """Exact Gauss-Jordan matrix inverse for small symmetric positive-definite matrices."""
    if HAS_NUMPY:
        inv = np.linalg.inv(np.array(matrix, dtype=float))
        return inv.tolist()

    n = len(matrix)
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(matrix)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            aug[pivot_row][col] = 1e-6
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        for j in range(2 * n):
            aug[col][j] /= pivot

        for r in range(n):
            if r != col and abs(aug[r][col]) > 1e-15:
                factor = aug[r][col]
                for j in range(2 * n):
                    aug[r][j] -= factor * aug[col][j]

    return [row[n:] for row in aug]


def _mat_vec(matrix: List[List[float]], vec: List[float]) -> List[float]:
    return [sum(row[j] * vec[j] for j in range(len(vec))) for row in matrix]


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class LinUCBPolicy:
    """Disjoint LinUCB contextual bandit policy with persistent SQLite weights."""

    POLICY_KEY = "linucb_v1"

    def __init__(
        self,
        store: MemoryStore,
        alpha: float = 0.45,
        ridge_lambda: float = 1.0,
    ) -> None:
        self.store = store
        self.alpha = float(alpha)
        self.ridge_lambda = float(ridge_lambda)
        self.A: Dict[str, List[List[float]]] = {}
        self.b: Dict[str, List[float]] = {}
        self.counts: Dict[str, int] = {}
        self._load_or_init()

    def _init_priors(self) -> None:
        """Initialize weakly informative priors so cold-start exploration is sensible yet adaptable."""
        self.A = {a.value: _identity(STATE_DIM, self.ridge_lambda) for a in Action}
        self.b = {a.value: [0.0] * STATE_DIM for a in Action}
        self.counts = {a.value: 0 for a in Action}

        # Mild prior: encourage local retrieval only when memory similarity is genuinely high,
        # and give web search / verification clean initial footing on unseen queries.
        self.b[Action.RETRIEVE_LOCAL_MEMORY.value][0] = -0.25
        self.b[Action.RETRIEVE_LOCAL_MEMORY.value][1] = 1.15
        self.b[Action.RETRIEVE_LOCAL_MEMORY.value][2] = 0.35
        self.b[Action.SEARCH_WEB_AND_STORE.value][0] = 0.42
        self.b[Action.SEARCH_WEB_AND_STORE.value][1] = -0.25
        self.b[Action.VERIFY_ACROSS_SOURCES.value][0] = 0.32
        self.b[Action.VERIFY_ACROSS_SOURCES.value][5] = 0.50

    def _load_or_init(self) -> None:
        saved = self.store.load_policy_state(self.POLICY_KEY)
        if not saved:
            self._init_priors()
            self.save()
            return
        try:
            self.A = saved["A"]
            self.b = saved["b"]
            self.counts = saved["counts"]
            for a in Action:
                if a.value not in self.A:
                    self.A[a.value] = _identity(STATE_DIM, self.ridge_lambda)
                if a.value not in self.b:
                    self.b[a.value] = [0.0] * STATE_DIM
                if a.value not in self.counts:
                    self.counts[a.value] = 0
        except (KeyError, TypeError):
            self._init_priors()
            self.save()

    def reset(self) -> None:
        self._init_priors()
        self.save()

    def save(self) -> None:
        self.store.save_policy_state(
            self.POLICY_KEY,
            {"A": self.A, "b": self.b, "counts": self.counts, "alpha": self.alpha},
        )

    def score_actions(self, state: StateFeatures, explore: bool = True) -> Dict[str, Dict[str, float]]:
        """Evaluate expected reward and UCB exploration bonus for every discrete action."""
        x = state.to_vector()
        scores: Dict[str, Dict[str, float]] = {}

        for action in Action:
            key = action.value
            a_inv = _mat_inv(self.A[key])
            theta = _mat_vec(a_inv, self.b[key])
            expected = _dot(theta, x)
            ax = _mat_vec(a_inv, x)
            uncertainty = math.sqrt(max(0.0, _dot(x, ax)))
            bonus = (self.alpha * uncertainty) if explore else 0.0
            ucb = expected + bonus
            scores[key] = {
                "expected_reward": round(expected, 4),
                "exploration_bonus": round(bonus, 4),
                "ucb_score": round(ucb, 4),
                "pulls": float(self.counts.get(key, 0)),
            }
        return scores

    def select_action(
        self,
        state: StateFeatures,
        explore: bool = True,
        allowed_actions: Optional[List[Action]] = None,
    ) -> Tuple[Action, Dict[str, Dict[str, float]]]:
        """Select the action maximizing theta^T x + alpha * sqrt(x^T A^-1 x)."""
        scores = self.score_actions(state, explore=explore)
        candidates = allowed_actions or list(Action)
        best_action = max(candidates, key=lambda a: scores[a.value]["ucb_score"])
        return best_action, scores

    def update(self, state: StateFeatures, action: Action, reward: float, count_pull: bool = True) -> None:
        """Ridge regression online update: A_a <- A_a + x x^T, b_a <- b_a + r x."""
        x = state.to_vector()
        key = action.value
        a_mat = self.A[key]
        b_vec = self.b[key]

        for i in range(STATE_DIM):
            b_vec[i] += reward * x[i]
            for j in range(STATE_DIM):
                a_mat[i][j] += x[i] * x[j]

        if count_pull:
            self.counts[key] = self.counts.get(key, 0) + 1
        self.save()

    def apply_feedback_delta(self, state_vector: List[float], action: Action, reward_delta: float) -> None:
        """Retroactively adjust b_a when user provides +1 / -1 feedback (A_a already holds x x^T)."""
        key = action.value
        b_vec = self.b[key]
        for i in range(min(STATE_DIM, len(state_vector))):
            b_vec[i] += reward_delta * state_vector[i]
        self.save()

    def get_weights_summary(self) -> Dict[str, Any]:
        """Return learned theta weight vectors per action for inspection."""
        summary: Dict[str, Any] = {}
        for action in Action:
            key = action.value
            a_inv = _mat_inv(self.A[key])
            theta = _mat_vec(a_inv, self.b[key])
            summary[key] = {
                "pulls": self.counts.get(key, 0),
                "weights": {
                    fname: round(w, 4) for fname, w in zip(FEATURE_NAMES, theta)
                },
            }
        return summary
