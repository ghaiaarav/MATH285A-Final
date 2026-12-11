"""Strong fixed depth-limited tactical & search benchmark opponent for 11x11 Spleef."""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import canonical_hash
from ..games.base import Action, Game
from ..games.spleef import SpleefGame, SpleefState, component_size, manhattan, neighbors


class SpleefStrongOpponent:
    """Fixed alpha-beta + tactical exploration opponent for 11x11 Spleef."""

    def __init__(self, depth: int = 2, eps: float = 0.20):
        if depth < 1:
            raise ValueError("depth must be >= 1")
        if not 0.0 <= eps <= 1.0:
            raise ValueError("eps must be in [0, 1]")
        self.depth = int(depth)
        self.eps = float(eps)
        self.id = f"spleef_strong_d{self.depth}_e{int(round(self.eps * 100))}"

    def _evaluate(self, state: SpleefState, root_player: int, game: SpleefGame) -> float:
        term = game.terminal(state)
        if term is not None:
            r = game.reward(state, root_player)
            if r == 1.0:
                return 1000.0 - state.ply
            if r == 0.0:
                return -1000.0 + state.ply
            return 0.0

        here = state.positions[root_player]
        opp = state.positions[1 - root_player]
        self_comp = component_size(state.solid, here, limit=40)
        opp_comp = component_size(state.solid, opp, limit=40)
        self_deg = sum(n in state.solid and n != opp for n in neighbors(here))
        opp_deg = sum(n in state.solid and n != here for n in neighbors(opp))
        dist = manhattan(here, opp)

        # Favor larger reachable territory, higher mobility, shrinking the board, and closing in.
        score = 5.0 * (self_comp - opp_comp) + 4.5 * (self_deg - opp_deg) - 1.8 * dist - 0.15 * len(state.solid)
        if self_deg <= 1:
            score -= 22.0
        if opp_deg <= 1:
            score += 22.0
        if dist == 1 and state.turn_player == root_player:
            score += 80.0
        elif dist == 1:
            score -= 55.0
        return float(score)

    def _ordered_actions(self, state: SpleefState, actor: int, game: SpleefGame, top_k: int = 8) -> list[Action]:
        legal = game.legal_actions(state, actor)
        opp = state.positions[1 - actor]
        here = state.positions[actor]

        def priority(a: Action) -> tuple:
            if a.kind == "break" and a.value == opp:
                return (0, 0)
            if a.kind == "break":
                return (1, manhattan(a.value, opp))
            if a.kind == "move":
                d_opp = manhattan(a.value, opp)
                risk = 1 if d_opp == 1 else 0
                return (2 if risk == 0 else 4, d_opp - manhattan(here, opp))
            return (5, 0)

        candidates = [a for a in legal if a.kind != "wait"] or legal
        return sorted(candidates, key=priority)[:top_k]

    def _alphabeta(
        self,
        state: SpleefState,
        depth: int,
        alpha: float,
        beta: float,
        root_player: int,
        game: SpleefGame,
    ) -> float:
        if depth == 0 or game.terminal(state) is not None:
            return self._evaluate(state, root_player, game)

        actor = state.turn_player
        actions = self._ordered_actions(state, actor, game, top_k=5)
        maximizing = actor == root_player

        if maximizing:
            val = -1e9
            for a in actions:
                nxt, _ = game.step(state, a, player=actor)
                val = max(val, self._alphabeta(nxt, depth - 1, alpha, beta, root_player, game))
                alpha = max(alpha, val)
                if beta <= alpha:
                    break
            return val
        else:
            val = 1e9
            for a in actions:
                nxt, _ = game.step(state, a, player=actor)
                val = min(val, self._alphabeta(nxt, depth - 1, alpha, beta, root_player, game))
                beta = min(beta, val)
                if beta <= alpha:
                    break
            return val

    def act(self, state: SpleefState, player: int, game: Game, rng: np.random.Generator) -> Action:
        assert isinstance(game, SpleefGame)
        legal = game.legal_actions(state, player)
        opp = state.positions[1 - player]
        for a in legal:
            if a.kind == "break" and a.value == opp:
                return a

        if self.eps > 0.0 and len(legal) > 1 and float(rng.random()) < self.eps:
            safe = [a for a in legal if not (a.kind == "move" and manhattan(a.value, opp) == 1)]
            pool = safe if safe else legal
            return pool[int(rng.integers(len(pool)))]

        actions = self._ordered_actions(state, player, game, top_k=6)
        best_val = -1e9
        best_actions: list[Action] = []
        alpha, beta = -1e9, 1e9
        for a in actions:
            nxt, _ = game.step(state, a, player=player)
            val = self._alphabeta(nxt, self.depth - 1, alpha, beta, player, game)
            if val > best_val + 1e-9:
                best_val = val
                best_actions = [a]
            elif abs(val - best_val) <= 1e-9:
                best_actions.append(a)
            alpha = max(alpha, best_val)
        return best_actions[int(rng.integers(len(best_actions)))]

    def to_payload(self) -> dict[str, Any]:
        return {"type": "spleef_strong_opponent", "id": self.id, "depth": self.depth, "eps": self.eps}

    def policy_hash(self) -> str:
        return canonical_hash(self.to_payload())


def make_spleef_opponent(depth: int = 2, eps: float = 0.20) -> SpleefStrongOpponent:
    return SpleefStrongOpponent(depth=depth, eps=eps)
