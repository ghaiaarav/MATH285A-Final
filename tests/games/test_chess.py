import numpy as np
import pytest

from battle8.games.base import Action, play_match
from battle8.games.chess import ChessGame
from battle8.opponents.chess import make_chess_opponent


def advance(game, state, *moves):
    for move in moves:
        state, _ = game.step(state, Action("uci", move), state.turn_player)
    return state


def test_opening_pairing_sorted_legal_and_copy_safe():
    game = ChessGame()
    train = game.opening_pool("train")
    eval_openings = game.opening_pool("eval")
    assert len(train) >= 4 and len(eval_openings) >= 4
    assert not ({tuple(row["uci_moves"]) for row in train} & {tuple(row["uci_moves"]) for row in eval_openings})
    white = game.initial_state(3, 0, opening=train[0])
    black = game.initial_state(3, 1, opening=train[0])
    assert white.board.fen() == black.board.fen()
    assert (white.turn_player, black.turn_player) == (0, 1)
    actions = game.legal_actions(black, 1)
    assert [a.value for a in actions] == sorted(a.value for a in actions)
    assert game.legal_actions(black, 0) == []
    previous = black.state_hash()
    black.board.clear()
    successor, _ = game.step(black, actions[0])
    assert black.state_hash() == previous != successor.state_hash()
    assert game.deserialize_state(game.serialize_state(successor)).state_hash() == successor.state_hash()
    with pytest.raises(ValueError):
        game.step(black, Action("uci", "a1a8"))
    with pytest.raises(ValueError):
        game.step(black, actions[0], player=0)


@pytest.mark.parametrize(("fen", "move", "square", "piece"), [
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1", "f1", "R"),
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", "d6", "P"),
    ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q", "a8", "Q"),
])
def test_castling_en_passant_and_promotion(fen, move, square, piece):
    import chess
    game = ChessGame()
    state = game.initial_state(0, opening={"fen": fen})
    state = advance(game, state, move)
    assert state.board.piece_at(chess.parse_square(square)).symbol() == piece
    if move == "e5d6":
        assert state.board.piece_at(chess.D5) is None


def test_mate_and_draw_rules_and_repetition_round_trip():
    game = ChessGame()
    state = game.initial_state(0, side=1, opening={"uci_moves": []})
    mate = advance(game, state, "f2f3", "e7e5", "g2g4", "d8h4")
    assert game.terminal(mate) == "checkmate"
    assert [game.reward(mate, player) for player in (0, 1)] == [1.0, 0.0]
    repeated = advance(game, state, *("g1f3", "g8f6", "f3g1", "f6g8") * 2)
    assert game.terminal(repeated) == "repetition"
    assert game.terminal(game.deserialize_state(repeated.to_dict())) == "repetition"
    for fen, reason in [
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "stalemate"),
        ("7k/8/6K1/8/8/8/8/8 w - - 0 1", "insufficient_material"),
        ("7k/8/6K1/8/8/8/8/R7 w - - 100 51", "fifty_move"),
    ]:
        result = game.initial_state(0, opening={"fen": fen})
        assert game.terminal(result) == reason
        assert game.reward(result, 0) == game.reward(result, 1) == 0.5


def test_features_benchmark_and_full_replay():
    game = ChessGame(max_plies=8)
    state = game.initial_state(17)
    for action in game.legal_actions(state, state.turn_player):
        features = game.action_features(state, state.turn_player, action)
        assert features.shape == (game.action_feature_dim,) and np.isfinite(features).all()
    assert len(game.public_tactics()) >= 3
    benchmark = make_chess_opponent({"opponent_nodes": 90})
    move, nodes = benchmark.search(state)
    assert 0 < nodes <= 90 and move in game.legal_actions(state, state.turn_player)
    assert benchmark.act(state, state.turn_player, game, np.random.default_rng(2026)) == move
    mate_state = ChessGame().initial_state(0, opening={"uci_moves": ["f2f3", "e7e5", "g2g4"]})
    powerful = make_chess_opponent({"opponent_nodes": 150})
    assert powerful.search(mate_state)[0].value == "d8h4"
    record = play_match(game, game.common_baseline(), benchmark, 1)
    result = game.replay(record["initial_state"], record["events"])
    assert result["final_state_hash"] == record["final_state_hash"]
    assert result["score_player0"] == record["score"]
    assert result["terminal_reason"] == "max_plies"
