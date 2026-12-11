"""Fixed benchmark opponent registry."""

from __future__ import annotations

from ..games.base import Game, Policy
from .spleef import make_spleef_opponent


def make_opponent(game_name: str, game: Game, config: dict | None = None) -> Policy:
    cfg = config or {}
    if game_name == "spleef":
        spleef_cfg = cfg.get("spleef", cfg)
        return make_spleef_opponent(depth=int(spleef_cfg.get("opponent_depth", 2)))
    if game_name == "chess":
        try:
            from .chess import make_chess_opponent
        except ImportError as exc:
            raise ImportError(
                "Chess opponent is not available yet (owned by Track B in src/battle8/opponents/chess.py)"
            ) from exc
        chess_cfg = cfg.get("chess", cfg)
        return make_chess_opponent(chess_cfg)
    raise ValueError(f"Unknown game for opponent: {game_name!r}")
