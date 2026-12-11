"""Standard chess with public, paired opening positions and UCI actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import chess
import numpy as np

from .base import Action, Game, GameState, SoftmaxFeaturePolicy


# All lines contain four plies, so White moves first after each opening.
_OPENINGS = {
    "train": {
        "open_game": "e2e4 e7e5 g1f3 b8c6",
        "queens_gambit": "d2d4 d7d5 c2c4 e7e6",
        "caro_kann": "e2e4 c7c6 d2d4 d7d5",
        "english": "c2c4 e7e5 b1c3 g8f6",
    },
    "eval": {
        "sicilian": "e2e4 c7c5 g1f3 d7d6",
        "french": "e2e4 e7e6 d2d4 d7d5",
        "kings_indian": "d2d4 g8f6 c2c4 g7g6",
        "reti": "g1f3 d7d5 c2c4 d5c4",
    },
}
_PIECE_VALUES = (0, 1, 3.2, 3.3, 5, 9, 0)
_CENTER = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
_BASELINE_WEIGHTS = (4.0, 5.0, 0.25, 0.35, 4.5, 0.45, 0.3, 3.0)


def opening_pool(split: str) -> list[dict]:
    """Return independent records. Evaluation lines are reserved for the runner."""
    try:
        lines = _OPENINGS[split]
    except KeyError as exc:
        raise ValueError(f"Unknown chess opening split {split!r}") from exc
    return [{"opening_id": name, "uci_moves": line.split()} for name, line in lines.items()]


@dataclass(frozen=True, eq=False)
class ChessState(GameState):
    _board: chess.Board = field(kw_only=True, repr=False, compare=False)
    max_plies: int = field(kw_only=True)

    @property
    def learner_color(self) -> str:
        return "white" if self.side == 0 else "black"

    @property
    def board(self) -> chess.Board:
        """A private copy for callers running mutable push/pop search."""
        return self._board.copy()

    def __eq__(self, other):
        if not isinstance(other, ChessState):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self):
        return int(self.state_hash(), 16)

    def to_dict(self) -> dict:
        return {
            "fen": self._board.fen(en_passant="fen"),
            "root_fen": self._board.root().fen(en_passant="fen"),
            "move_history_uci": [move.uci() for move in self._board.move_stack],
            "ply": self.ply,
            "learner_color": self.learner_color,
            "opening_id": self.opening_id,
            "max_plies": self.max_plies,
        }

    @cached_property
    def result(self) -> tuple[str | None, int | None]:
        board = self._board.copy(stack=False)
        outcome = board.outcome(claim_draw=False)
        if outcome is not None:
            reason = {
                chess.Termination.CHECKMATE: "checkmate",
                chess.Termination.STALEMATE: "stalemate",
                chess.Termination.INSUFFICIENT_MATERIAL: "insufficient_material",
                chess.Termination.SEVENTYFIVE_MOVES: "fifty_move",
            }[outcome.termination]
            winner = None if outcome.winner is None else int(not outcome.winner) ^ self.side
            return reason, winner
        # Automatically honor claims that are available *in the current position*.
        # Prospective claims would require a separate action in the policy interface.
        if board.is_fifty_moves():
            return "fifty_move", None
        if len(self._board.move_stack) >= 8 and board.halfmove_clock >= 8 and self.board.is_repetition(3):
            return "repetition", None
        if self.ply >= self.max_plies:
            return "max_plies", None
        return None, None


class ChessGame(Game):
    name = "chess"
    action_feature_dim = len(_BASELINE_WEIGHTS)

    def __init__(self, config: dict | None = None, *, max_plies: int | None = None):
        self.max_plies = int((config or {}).get("max_plies", 160) if max_plies is None else max_plies)
        if self.max_plies < 1:
            raise ValueError("max_plies must be positive")

    def initial_state(self, seed: int, side: int = 0, opening: dict | None = None) -> ChessState:
        if side not in (0, 1):
            raise ValueError("side must be 0 or 1")
        if opening is None:
            pool = opening_pool("train")
            opening = pool[int(np.random.default_rng(seed).integers(len(pool)))]
        board = chess.Board(opening.get("fen", chess.STARTING_FEN))
        if not board.is_valid():
            raise ValueError("Invalid standard chess opening FEN")
        opening_moves = opening.get("uci_moves", ())
        for uci in opening_moves:
            if not board.parse_uci(uci):
                raise ValueError("Null moves are invalid in standard chess")
            board.push_uci(uci)
        return ChessState(int(not board.turn) ^ side, 0, side, opening.get("opening_id", "custom"),
                          _board=board, max_plies=self.max_plies)

    @staticmethod
    def opening_pool(split: str) -> list[dict]:
        return opening_pool(split)

    def legal_actions(self, state: ChessState, player: int) -> list[Action]:
        if player != state.turn_player or self.terminal(state):
            return []
        return [Action("uci", uci) for uci in sorted(move.uci() for move in state._board.legal_moves)]

    def step(self, state: ChessState, action: Action, player: int | None = None) -> tuple[ChessState, dict]:
        if self.terminal(state):
            raise ValueError("Cannot continue a terminal chess game")
        if player is not None and player != state.turn_player:
            raise ValueError("Wrong chess actor")
        if action.kind != "uci" or not isinstance(action.value, str):
            raise ValueError("Chess actions require kind 'uci' and a string value")
        board = state.board
        move = board.parse_uci(action.value)
        if not move or move.uci() != action.value:
            raise ValueError(f"Invalid UCI move {action.value!r}")
        metadata = {"uci": action.value, "san": board.san(move), "capture": board.is_capture(move)}
        board.push(move)
        metadata["fen"] = board.fen(en_passant="fen")
        return ChessState(1 - state.turn_player, state.ply + 1, state.side, state.opening_id,
                          _board=board, max_plies=state.max_plies), metadata

    def terminal(self, state: ChessState) -> str | None:
        return state.result[0]

    def reward(self, state: ChessState, player: int) -> float:
        reason, winner = state.result
        if player not in (0, 1) or reason is None:
            raise ValueError("Reward requires a terminal state and valid player")
        return 0.5 if winner is None else float(player == winner)

    def serialize_state(self, state: ChessState) -> dict:
        return state.to_dict()

    def deserialize_state(self, payload: dict) -> ChessState:
        side = {"white": 0, "black": 1}[payload["learner_color"]]
        moves = payload["move_history_uci"]
        ply = payload["ply"]
        cap = payload["max_plies"]
        if type(ply) is not int or type(cap) is not int or not 0 <= ply <= min(len(moves), cap) or cap < 1:
            raise ValueError("Invalid chess replay length")
        start = self.initial_state(0, side, {
            "opening_id": payload["opening_id"], "fen": payload["root_fen"],
            "uci_moves": moves[:len(moves) - ply],
        })
        state = ChessState(start.turn_player, 0, side, start.opening_id, _board=start._board, max_plies=cap)
        for action in moves[len(moves) - ply:]:
            state, _ = self.step(state, Action("uci", action))
        if self.serialize_state(state) != payload:
            raise ValueError("Chess state does not match its FEN and UCI history")
        return state

    def observe(self, state: ChessState, player: int) -> dict:
        return {**self.serialize_state(state), "turn_player": state.turn_player,
                "legal_actions": [action.to_dict() for action in self.legal_actions(state, player)],
                "features": self.public_features(state, player)}

    def public_features(self, state: ChessState, player: int) -> dict[str, float]:
        board = state._board
        color = (player == state.side)
        material = sum(value * (len(board.pieces(piece, color)) - len(board.pieces(piece, not color)))
                       for piece, value in enumerate(_PIECE_VALUES) if value)
        return {
            "material_delta": float(material),
            "center_occupancy_delta": float((board.occupied_co[color] & _CENTER).bit_count()
                                            - (board.occupied_co[not color] & _CENTER).bit_count()),
            "legal_mobility": float(len(self.legal_actions(state, player))),
            "in_check": float(board.turn == color and board.is_check()),
        }

    def common_baseline(self) -> SoftmaxFeaturePolicy:
        return SoftmaxFeaturePolicy(_BASELINE_WEIGHTS, tau=0.85, policy_id="chess_common_baseline")

    def public_tactics(self) -> dict[str, SoftmaxFeaturePolicy]:
        weights = {
            "greedy_material": (9, 6, 0.1, 0.1, 8, 0.2, 0.2, 2),
            "center_tempo": (4, 6, 0.7, 1.3, 5, 0.3, 0.9, 3),
            "king_safety_solid": (3, 9, 0.2, 0.2, 6, 1.3, 0.3, 2),
        }
        return {name: SoftmaxFeaturePolicy(values, tau=0.65, policy_id=name)
                for name, values in weights.items()}

    def action_features(self, state: ChessState, player: int, action: Action) -> np.ndarray:
        if player != state.turn_player:
            raise ValueError("Chess action features require the actor's perspective")
        board = state._board
        move = chess.Move.from_uci(action.value)
        piece = board.piece_type_at(move.from_square)
        if piece is None:
            raise ValueError("Action starts on an empty square")
        # A stackless copy prevents feature extraction from altering replay history.
        probe = board.copy(stack=False)
        capture = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        castle = board.is_castling(move)
        actor = board.turn
        probe.push(move)
        attacked = probe.is_attacked_by(not actor, move.to_square)
        piece_after = move.promotion or piece
        supported = probe.is_attacked_by(actor, move.to_square)
        return np.array([
            _PIECE_VALUES[capture or 0] / 9,
            -_PIECE_VALUES[piece_after] / 9 if attacked else 0,
            float(probe.is_check()),
            (chess.BB_SQUARES[move.to_square] & _CENTER != 0),
            (_PIECE_VALUES[piece_after] - _PIECE_VALUES[piece]) / 9,
            float(castle),
            (len(probe.attacks(move.to_square) & chess.SquareSet(_CENTER))) / 4,
            float(attacked and supported) * _PIECE_VALUES[piece_after] / 9,
        ], dtype=np.float64)
