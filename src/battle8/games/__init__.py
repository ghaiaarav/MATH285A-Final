"""Game registry."""

from __future__ import annotations

from .base import Game
from .spleef import SpleefGame


def make_game(name: str, config: dict | None = None) -> Game:
    cfg = config or {}
    if name == "spleef":
        spleef_cfg = cfg.get("spleef", cfg)
        return SpleefGame(
            size=int(spleef_cfg.get("size", 11)),
            max_plies=int(spleef_cfg.get("max_plies", 150)),
            layout=str(spleef_cfg.get("layout", "solid_11")),
        )
    if name == "chess":
        try:
            from .chess import ChessGame
        except ImportError as exc:
            raise ImportError(
                "ChessGame is not available yet (owned by Track B in src/battle8/games/chess.py)"
            ) from exc
        chess_cfg = cfg.get("chess", cfg)
        return ChessGame(max_plies=int(chess_cfg.get("max_plies", 160)))
    raise ValueError(f"Unknown game: {name!r}")


def available_games() -> list[str]:
    games = ["spleef"]
    try:
        from . import chess  # noqa: F401
        games.append("chess")
    except ImportError:
        pass
    return games
