"""Shared game engine, policy, and replay contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .. import canonical_hash


@dataclass(frozen=True)
class Action:
    """Immutable game action across Spleef and Chess."""

    kind: str
    value: Any = None

    def to_dict(self) -> dict[str, Any]:
        val = list(self.value) if isinstance(self.value, tuple) else self.value
        return {"kind": self.kind, "value": val}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Action:
        val = payload.get("value")
        if isinstance(val, list):
            val = tuple(val)
        return cls(kind=str(payload["kind"]), value=val)


@dataclass(frozen=True)
class GameState:
    """Base immutable state container. Subclasses must remain copy-safe."""

    turn_player: int
    ply: int
    side: int
    opening_id: str = "default"

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def state_hash(self) -> str:
        return canonical_hash(self.to_dict())


@runtime_checkable
class Policy(Protocol):
    """Executable frozen policy artifact."""

    id: str

    def act(self, state: GameState, player: int, game: Game, rng: np.random.Generator) -> Action: ...

    def policy_hash(self) -> str: ...

    def to_payload(self) -> dict[str, Any]: ...


class SoftmaxFeaturePolicy:
    """Differentiable softmax policy over game.action_features(state, player, action).

    Used as the shared Phase-0 cold-start baseline (weights = 0, tau = 1.0) and as a
    parametric strategy representation for gradient, MCMC, evolutionary, and search learners.
    """

    def __init__(self, weights: np.ndarray | list[float], tau: float = 1.0, policy_id: str = "softmax_features"):
        if tau <= 0:
            raise ValueError("tau must be positive")
        self.weights = np.asarray(weights, dtype=np.float64).copy()
        self.tau = float(tau)
        self.id = policy_id

    def action_probs(self, state: GameState, player: int, game: Game) -> tuple[list[Action], np.ndarray]:
        legal = game.legal_actions(state, player)
        if not legal:
            raise ValueError("No legal actions available")
        if len(legal) == 1:
            return legal, np.array([1.0], dtype=np.float64)
        feats = np.stack([game.action_features(state, player, a) for a in legal], axis=0)
        logits = (feats @ self.weights) / self.tau
        logits = logits - np.max(logits)
        exp_logits = np.exp(logits)
        probs = exp_logits / np.sum(exp_logits)
        return legal, probs

    def act_with_prob(
        self, state: GameState, player: int, game: Game, rng: np.random.Generator
    ) -> tuple[Action, float]:
        legal, probs = self.action_probs(state, player, game)
        idx = int(rng.choice(len(legal), p=probs))
        return legal[idx], float(probs[idx])

    def act(self, state: GameState, player: int, game: Game, rng: np.random.Generator) -> Action:
        action, _ = self.act_with_prob(state, player, game, rng)
        return action

    def to_payload(self) -> dict[str, Any]:
        return {
            "type": "softmax_features",
            "id": self.id,
            "tau": round(self.tau, 8),
            "weights": [round(float(x), 8) for x in self.weights.tolist()],
        }

    def policy_hash(self) -> str:
        return canonical_hash(self.to_payload())

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> SoftmaxFeaturePolicy:
        return cls(
            weights=np.asarray(payload["weights"], dtype=np.float64),
            tau=float(payload.get("tau", 1.0)),
            policy_id=str(payload.get("id", "softmax_features")),
        )


class MixturePolicy:
    """Frozen stochastic mixture over a finite dictionary of sub-policies."""

    def __init__(
        self,
        policies: dict[str, Policy],
        probs: dict[str, float] | np.ndarray,
        policy_id: str = "mixture",
        per_match_sample: bool = True,
    ):
        self.policies = dict(policies)
        self.names = sorted(self.policies.keys())
        if isinstance(probs, dict):
            vec = np.array([float(probs[k]) for k in self.names], dtype=np.float64)
        else:
            vec = np.asarray(probs, dtype=np.float64).copy()
        total = float(np.sum(vec))
        if total <= 0 or np.any(vec < 0) or not np.isfinite(total):
            raise ValueError("Mixture probabilities must be finite, non-negative, and sum to > 0")
        self.probs = vec if abs(total - 1.0) <= 1e-12 else (vec / total)
        self.id = policy_id
        self.per_match_sample = per_match_sample

    def sample_arm(self, rng: np.random.Generator) -> tuple[str, Policy]:
        idx = int(rng.choice(len(self.names), p=self.probs))
        name = self.names[idx]
        return name, self.policies[name]

    def act(self, state: GameState, player: int, game: Game, rng: np.random.Generator) -> Action:
        _, sub = self.sample_arm(rng)
        return sub.act(state, player, game, rng)

    def to_payload(self) -> dict[str, Any]:
        return {
            "type": "mixture",
            "id": self.id,
            "per_match_sample": self.per_match_sample,
            "arms": {
                name: {
                    "prob": float(p),
                    "policy": self.policies[name].to_payload(),
                }
                for name, p in zip(self.names, self.probs)
            },
        }

    def policy_hash(self) -> str:
        return canonical_hash(self.to_payload())


class Game(ABC):
    """Abstract game engine shared by Spleef and Chess."""

    name: str
    action_feature_dim: int

    @abstractmethod
    def initial_state(self, seed: int, side: int = 0, opening: dict[str, Any] | None = None) -> GameState:
        """Create initial state. player=0 is always learner; side=0 moves first, side=1 moves second."""

    @abstractmethod
    def legal_actions(self, state: GameState, player: int) -> list[Action]:
        """Return deterministically ordered legal actions for `player`."""

    @abstractmethod
    def step(self, state: GameState, action: Action, player: int | None = None) -> tuple[GameState, dict[str, Any]]:
        """Validate action, transition immutably, and return (next_state, delta_info)."""

    @abstractmethod
    def terminal(self, state: GameState) -> str | None:
        """Return termination reason string if terminal, else None."""

    @abstractmethod
    def reward(self, state: GameState, player: int) -> float:
        """Return terminal payoff in {0.0, 0.5, 1.0} from `player`'s perspective."""

    @abstractmethod
    def observe(self, state: GameState, player: int) -> dict[str, Any]:
        """Return legal observation for `player`."""

    def clone(self, state: GameState) -> GameState:
        """States are immutable/copy-safe; subclasses may override if holding mutable structures."""
        return state

    @abstractmethod
    def serialize_state(self, state: GameState) -> dict[str, Any]:
        """Convert state to JSON-serializable dictionary."""

    @abstractmethod
    def deserialize_state(self, payload: dict[str, Any]) -> GameState:
        """Reconstruct GameState from serialized dictionary."""

    def state_hash(self, state: GameState) -> str:
        return state.state_hash()

    @abstractmethod
    def public_features(self, state: GameState, player: int) -> dict[str, float]:
        """Return documented public state features for `player`."""

    @abstractmethod
    def action_features(self, state: GameState, player: int, action: Action) -> np.ndarray:
        """Return fixed-length float64 feature vector for (state, player, action)."""

    @abstractmethod
    def public_tactics(self) -> dict[str, Policy]:
        """Return public baseline tactical policies accessible to all learners."""

    def common_baseline(self) -> SoftmaxFeaturePolicy:
        """Return the shared Phase-0 cold-start policy (zero-weight softmax over action features)."""
        return SoftmaxFeaturePolicy(
            weights=np.zeros(self.action_feature_dim, dtype=np.float64),
            tau=1.0,
            policy_id=f"{self.name}_common_baseline",
        )

    @abstractmethod
    def opening_pool(self, split: str) -> list[dict[str, Any]]:
        """Return deterministic openings for `split` ('train' or 'eval')."""

    def replay(self, initial_payload: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
        """Deterministically replay a serialized trajectory and verify hashes."""
        state = self.deserialize_state(initial_payload)
        for ev in events:
            actor = int(ev["actor"])
            if state.turn_player != actor:
                raise ValueError(f"Expected actor {state.turn_player}, got {actor} at turn {ev.get('turn')}")
            action = Action.from_dict(ev["action"])
            state, _ = self.step(state, action, player=actor)
            expected_hash = ev.get("state_hash")
            actual_hash = self.state_hash(state)
            if expected_hash is not None and actual_hash != expected_hash:
                raise ValueError(
                    f"Replay hash mismatch at turn {ev.get('turn')}: expected {expected_hash}, got {actual_hash}"
                )
        term = self.terminal(state)
        return {
            "final_state": state,
            "final_state_hash": self.state_hash(state),
            "terminal_reason": term,
            "score_player0": self.reward(state, 0) if term is not None else None,
        }


def play_match(
    game: Game,
    learner_policy: Policy,
    opponent_policy: Policy,
    seed: int,
    side: int = 0,
    opening: dict[str, Any] | None = None,
    learner_rng: np.random.Generator | None = None,
    opponent_rng: np.random.Generator | None = None,
    record_events: bool = True,
) -> dict[str, Any]:
    """Play one complete match between frozen learner_policy (player 0) and opponent_policy (player 1)."""
    l_rng = learner_rng if learner_rng is not None else np.random.default_rng(seed * 2 + 1)
    o_rng = opponent_rng if opponent_rng is not None else np.random.default_rng(seed * 2 + 2)

    # If a MixturePolicy uses per_match_sample=True, pick one arm for the duration of the match
    # and log its arm_id so MAB / SFP can read public arm outcomes if purchased.
    arm_id: str | None = None
    active_learner: Policy = learner_policy
    if isinstance(learner_policy, MixturePolicy) and learner_policy.per_match_sample:
        arm_id, active_learner = learner_policy.sample_arm(l_rng)

    state = game.initial_state(seed=seed, side=side, opening=opening)
    initial_payload = game.serialize_state(state)
    events: list[dict[str, Any]] = []
    learner_action_counts: dict[str, int] = {}
    opponent_action_counts: dict[str, int] = {}

    turn = 0
    while game.terminal(state) is None:
        actor = state.turn_player
        rng = l_rng if actor == 0 else o_rng
        policy = active_learner if actor == 0 else opponent_policy

        action_prob: float | None = None
        if isinstance(policy, SoftmaxFeaturePolicy):
            action, action_prob = policy.act_with_prob(state, actor, game, rng)
        else:
            action = policy.act(state, actor, game, rng)

        counts = learner_action_counts if actor == 0 else opponent_action_counts
        counts[action.kind] = counts.get(action.kind, 0) + 1

        next_state, delta = game.step(state, action, player=actor)
        if record_events:
            events.append(
                {
                    "turn": turn,
                    "actor": actor,
                    "action": action.to_dict(),
                    "action_prob": action_prob,
                    "delta": delta,
                    "state_hash": game.state_hash(next_state),
                }
            )
        state = next_state
        turn += 1

    term_reason = game.terminal(state) or "unknown"
    score = float(game.reward(state, 0))
    outcome = "win" if score == 1.0 else ("draw" if score == 0.5 else "loss")
    terminal_features = game.public_features(state, 0)

    return {
        "game": game.name,
        "seed": seed,
        "side": side,
        "opening_id": state.opening_id,
        "policy_hash": learner_policy.policy_hash(),
        "opponent_hash": opponent_policy.policy_hash(),
        "arm_id": arm_id,
        "outcome": outcome,
        "score": score,
        "turns": turn,
        "termination_reason": term_reason,
        "final_state_hash": game.state_hash(state),
        "initial_state": initial_payload,
        "events": events,
        "learner_action_counts": learner_action_counts,
        "opponent_action_counts": opponent_action_counts,
        "terminal_features": terminal_features,
    }
