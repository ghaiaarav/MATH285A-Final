"""Small simultaneous-tick, single-layer Spleef-inspired arena."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
import random
from typing import Protocol

Cell = tuple[int, int]
DIRECTIONS: tuple[Cell, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass(frozen=True)
class Config:
    size: int = 7
    max_ticks: int = 40
    snowball_cap: int = 2
    snowball_min_range: int = 2
    snowball_max_range: int = 4
    layout: str = "solid"
    cutoff_connectivity: bool = False


@dataclass(frozen=True)
class Action:
    kind: str  # move, shovel, throw, wait
    target: Cell | None = None


WAIT = Action("wait")


@dataclass(frozen=True)
class State:
    solid: frozenset[Cell]
    positions: tuple[Cell, Cell]
    inventory: tuple[int, int] = (0, 0)
    alive: tuple[bool, bool] = (True, True)
    tick: int = 0


class Policy(Protocol):
    id: str

    def choose(self, state: State, player: int, config: Config, rng: random.Random) -> Action: ...


def initial_state(config: Config, row: int | None = None) -> State:
    if config.size < 5 or config.size % 2 != 1:
        raise ValueError("size must be odd and at least 5")
    center = config.size // 2
    row = center if row is None else row
    if not 0 <= row < config.size:
        raise ValueError("starting row outside board")
    floor = {(x, y) for x in range(config.size) for y in range(config.size)}
    positions = ((1, row), (config.size - 2, row))
    if config.layout == "bridges" and config.size == 7:
        floor -= {(3, y) for y in (0, 2, 3, 4, 6)}
        positions = ((1, row), (5, 6 - row))
    elif config.layout == "channels" and config.size == 7:
        floor -= {(x, y) for x in (2, 4) for y in (0, 1, 3, 5, 6)}
        positions = ((1, row), (5, 6 - row))
    elif config.layout != "solid":
        raise ValueError("bridges and channels require a 7 by 7 board")
    return State(frozenset(floor), positions)


def distance(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def neighbors(cell: Cell) -> tuple[Cell, ...]:
    return tuple((cell[0] + dx, cell[1] + dy) for dx, dy in DIRECTIONS)


def legal_actions(state: State, player: int, config: Config) -> list[Action]:
    if not state.alive[player]:
        return [WAIT]
    here = state.positions[player]
    actions = [WAIT]
    actions += [Action("move", cell) for cell in neighbors(here) if cell in state.solid]
    actions += [Action("shovel", cell) for cell in neighbors(here) if cell in state.solid]
    if state.inventory[player] > 0:
        actions += [Action("throw", cell) for cell in sorted(state.solid)
                    if config.snowball_min_range <= distance(here, cell) <= config.snowball_max_range]
    return actions


def step(state: State, actions: tuple[Action, Action], config: Config) -> tuple[State, dict]:
    """Validate against the pre-tick board, remove tiles, then move, then fall.

    Illegal actions become waits. Both agents can remove the same tile; each successful
    shovel earns one ball even if the opponent removed that tile in the same tick.
    Moves to the same destination bounce both agents back to their old positions.
    Swapping positions is allowed. A bounced agent can fall if its old tile was removed.
    """
    legal = (set(legal_actions(state, 0, config)), set(legal_actions(state, 1, config)))
    applied = tuple(actions[p] if actions[p] in legal[p] else WAIT for p in (0, 1))
    removed = {a.target for a in applied if a.kind in ("shovel", "throw")}
    solid = state.solid - removed
    inventory = list(state.inventory)
    for p, action in enumerate(applied):
        if action.kind == "shovel":
            inventory[p] = min(config.snowball_cap, inventory[p] + 1)
        elif action.kind == "throw":
            inventory[p] -= 1
    positions = list(state.positions)
    for p, action in enumerate(applied):
        if action.kind == "move":
            positions[p] = action.target
    collision = positions[0] == positions[1] and state.alive[0] and state.alive[1]
    if collision:
        positions = list(state.positions)
    alive = tuple(state.alive[p] and positions[p] in solid for p in (0, 1))
    next_state = State(frozenset(solid), tuple(positions), tuple(inventory), alive, state.tick + 1)
    event = {
        "requested": [action_dict(a) for a in actions],
        "applied": [action_dict(a) for a in applied],
        "illegal": [actions[p] != applied[p] for p in (0, 1)],
        "removed": [list(cell) for cell in sorted(removed)],
        "collision": collision,
        "positions": [list(cell) for cell in positions],
        "inventory": inventory,
        "alive": list(alive),
    }
    return next_state, event


def terminal(state: State, config: Config) -> str | None:
    if not all(state.alive):
        return "double_fall" if not any(state.alive) else "fall"
    if state.tick >= config.max_ticks:
        return "timeout"
    return None


def action_dict(action: Action) -> dict:
    return {"kind": action.kind, "target": list(action.target) if action.target else None}


def play(left: Policy, right: Policy, seed: int, config: Config = Config(), *,
         on_start: Callable[[dict], None] | None = None,
         on_turn: Callable[[dict], None] | None = None) -> dict:
    rng = random.Random(seed)
    # Same row for both players; the seed varies starting row and policy tie breaks.
    state = initial_state(config, rng.choice((config.size // 2 - 1, config.size // 2, config.size // 2 + 1)))
    start = {"solid": [list(c) for c in sorted(state.solid)],
             "positions": [list(c) for c in state.positions], "inventory": [0, 0]}
    if on_start:
        on_start(start)
    trace = []
    while terminal(state, config) is None:
        actions = (left.choose(state, 0, config, rng), right.choose(state, 1, config, rng))
        state, event = step(state, actions, config)
        event["tick"] = state.tick
        trace.append(event)
        if on_turn:
            on_turn(event)
    score = int(state.alive[0]) - int(state.alive[1])
    return {"seed": seed, "config": vars(config), "policies": [left.id, right.id],
            "start": start, "trace": trace, "terminal": terminal(state, config),
            "score_left": score}
