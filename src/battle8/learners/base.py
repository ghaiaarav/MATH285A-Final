"""Learner, DataMarket, Budget, and Simulation contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from ..games.base import Action, Game, GameState, Policy


class BudgetExhausted(Exception):
    """Raised when an operation would exceed the adaptation window budget."""


@dataclass
class AlgorithmEvent:
    """Structured event logged by learners during adaptation for exhibition & debugging."""

    event_type: str
    payload: dict[str, Any]
    elapsed_s: float = 0.0
    charged_s: float = 0.0
    event_index: int = 0


@dataclass
class AdaptResult:
    """Summary returned from Learner.adapt()."""

    policy: Policy
    events: list[AlgorithmEvent] = field(default_factory=list)
    optimizer_steps: int = 0
    timed_out: bool = False
    notes: str = ""


class BudgetProtocol(Protocol):
    def remaining_seconds(self) -> float: ...
    def elapsed_active_seconds(self) -> float: ...
    def charged_data_seconds(self) -> float: ...
    def effective_seconds(self) -> float: ...
    def check(self, extra_virtual_s: float = 0.0, work_units: float = 0.0) -> None: ...
    def commit(self, policy: Policy, step_count: int = 0) -> None: ...
    def log_event(self, event_type: str, payload: dict[str, Any]) -> None: ...


class DataMarketProtocol(Protocol):
    def available_match_ids(self) -> list[str]: ...
    def allowed_tiers(self) -> tuple[str, ...]: ...
    def quote(self, tier: str, count: int | None = None, match_ids: list[str] | None = None) -> float: ...
    def purchase_batch_summary(self) -> dict[str, Any]: ...
    def purchase_game_summaries(self, match_ids: list[str] | None = None) -> list[dict[str, Any]]: ...
    def purchase_action_summaries(self, match_ids: list[str] | None = None) -> list[dict[str, Any]]: ...
    def purchase_trajectories(self, match_ids: list[str] | None = None) -> list[dict[str, Any]]: ...


class SimulatorAccessProtocol(Protocol):
    def simulate(
        self,
        policy: Policy,
        opponent_model: Policy | None = None,
        seed: int = 0,
        n: int = 10,
        paired_sides: bool = True,
        oracle_rollout: bool = False,
    ) -> dict[str, Any]: ...


class Learner(ABC):
    """Base contract for all eight competing stochastic learning systems."""

    id: str
    name: str
    color: str

    @abstractmethod
    def initialize(
        self,
        game: Game,
        baseline_policy: Policy,
        rng: np.random.Generator,
        config: dict[str, Any],
    ) -> None:
        """Initialize Phase-0 state from the shared baseline policy (no private opponent data)."""

    @abstractmethod
    def act(self, state: GameState, player: int, game: Game, rng: np.random.Generator) -> Action:
        """Select a legal action using the currently deployed frozen policy."""

    @abstractmethod
    def adapt(
        self,
        market: DataMarketProtocol,
        budget: BudgetProtocol,
        sim: SimulatorAccessProtocol,
        rng: np.random.Generator,
    ) -> AdaptResult:
        """Run one adaptation cycle within the budget, committing atomic candidate policies."""

    @abstractmethod
    def current_policy(self) -> Policy:
        """Return the current frozen executable Policy artifact."""

    @abstractmethod
    def checkpoint(self) -> dict[str, Any]:
        """Serialize internal + deployed learner state for cross-phase persistence / worker handoff."""

    @abstractmethod
    def restore(self, payload: dict[str, Any], game: Game) -> Policy:
        """Restore learner state and deployed policy from checkpoint payload."""
