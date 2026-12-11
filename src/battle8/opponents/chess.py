"""Fixed chess benchmark. Iterative alpha-beta with a shared hard node cap."""

from dataclasses import dataclass

import chess

from .. import canonical_hash
from ..games.base import Action


_VALUES = (0, 100, 320, 335, 500, 950, 0)
_MATE = 100_000


def _evaluate(board: chess.Board) -> int:
    score = 0
    for square, piece in board.piece_map().items():
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        advance = rank if piece.color else 7 - rank
        center = 14 - abs(2 * file - 7) - abs(2 * rank - 7)
        position = {
            chess.PAWN: 6 * advance + center,
            chess.KNIGHT: 4 * center,
            chess.BISHOP: 2 * center + 3 * advance,
            chess.ROOK: 14 if advance == 6 else 0,
            chess.QUEEN: center,
            chess.KING: -4 * center if board.queens else 3 * center,
        }[piece.piece_type]
        value = _VALUES[piece.piece_type] + position
        score += value if piece.color == board.turn else -value
    return score


def _ordered(board: chess.Board, moves: list[chess.Move], preferred=None) -> list[chess.Move]:
    def priority(move):
        victim = board.piece_type_at(move.to_square) or (chess.PAWN if board.is_en_passant(move) else 0)
        attacker = board.piece_type_at(move.from_square)
        tactical = 10 * _VALUES[victim] - (_VALUES[attacker] if victim else 0)
        tactical += 10 * _VALUES[move.promotion or 0]
        return move != preferred, -tactical, move.uci()

    return sorted(moves, key=priority)


class _NodeLimit(Exception):
    pass


@dataclass
class _Search:
    remaining: int
    quiescence: int
    ply_left: int

    def visit(self) -> None:
        if self.remaining == 0:
            raise _NodeLimit
        self.remaining -= 1

    def negamax(self, board: chess.Board, depth: int, alpha: int, beta: int, ply: int) -> int:
        self.visit()
        moves = list(board.legal_moves)
        checked = board.is_check()
        if not moves:
            return ply - _MATE if checked else 0
        if (ply >= self.ply_left or board.is_insufficient_material() or board.halfmove_clock >= 100
                or (board.halfmove_clock >= 8 and board.is_repetition(3))):
            return 0
        if depth <= 0:
            if depth <= -self.quiescence:
                return _evaluate(board)
            if not checked:
                standing = _evaluate(board)
                if standing >= beta:
                    return standing
                alpha = max(alpha, standing)
                moves = [move for move in moves if move.promotion or board.is_capture(move)]
        for move in _ordered(board, moves):
            board.push(move)
            try:
                value = -self.negamax(board, depth - 1, -beta, -alpha, ply + 1)
            finally:
                board.pop()
            if value >= beta:
                return value
            alpha = max(alpha, value)
        return alpha


@dataclass(frozen=True)
class ChessOpponent:
    node_cap: int
    max_depth: int
    quiescence_depth: int
    id = "chess_fixed_alphabeta"

    def search(self, state) -> tuple[Action, int]:
        """Return the frozen move and number of visited nodes, including roots."""
        if state.result[0] is not None:
            raise ValueError("Cannot search a terminal position")
        board = state.board
        moves = _ordered(board, list(board.legal_moves))
        best = moves[0]
        search = _Search(self.node_cap, self.quiescence_depth, state.max_plies - state.ply)
        if len(moves) == 1:
            return Action("uci", best.uci()), 1
        for depth in range(1, self.max_depth + 1):
            try:
                search.visit()
                alpha, selected = -_MATE, best
                for move in _ordered(board, moves, preferred=best):
                    board.push(move)
                    try:
                        value = -search.negamax(board, depth - 1, -_MATE, -alpha, 1)
                    finally:
                        board.pop()
                    if value > alpha:
                        alpha, selected = value, move
                    # At depth one, a completed part of the root is still useful
                    # when the cap is too small to visit all legal moves.
                    if depth == 1:
                        best = selected
                best = selected
                if alpha >= _MATE - 1:
                    break
            except _NodeLimit:
                break
        return Action("uci", best.uci()), self.node_cap - search.remaining

    def act(self, state, player, game, rng) -> Action:
        if player != state.turn_player:
            raise ValueError("Wrong chess actor")
        return self.search(state)[0]

    def to_payload(self) -> dict:
        return {"type": self.id, "version": 1, "library_version": chess.__version__,
                "node_cap": self.node_cap, "max_depth": self.max_depth, "quiescence_depth": self.quiescence_depth}

    def policy_hash(self) -> str:
        return canonical_hash(self.to_payload())


def make_chess_opponent(config: dict) -> ChessOpponent:
    cap = int(config.get("opponent_nodes", 150))
    depth = int(config.get("opponent_depth", 6))
    quiescence = int(config.get("opponent_quiescence", 2))
    if cap < 1 or depth < 1 or quiescence < 0:
        raise ValueError("Invalid chess search settings")
    return ChessOpponent(cap, depth, quiescence)
