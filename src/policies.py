"""Three board-reactive policies using the arena's common action interface."""

from __future__ import annotations

from collections import deque
import random

from .spleef_game import Action, Cell, Config, State, distance, legal_actions, neighbors, WAIT


def pick_best(items: list[Action], score, rng: random.Random) -> Action:
    scored = [(score(action), action) for action in items]
    best = max(value for value, _ in scored)
    return rng.choice([action for value, action in scored if value == best])


def component_size(solid: frozenset[Cell] | set[Cell], start: Cell) -> int:
    seen = {start}
    todo = deque([start])
    while todo:
        for cell in neighbors(todo.popleft()):
            if cell in solid and cell not in seen:
                seen.add(cell)
                todo.append(cell)
    return len(seen)


def safe_shovels(state: State, player: int, config: Config) -> list[Action]:
    here = state.positions[player]
    enemy = state.positions[1 - player]
    shovels = [a for a in legal_actions(state, player, config) if a.kind == "shovel"
               and a.target != enemy]
    # Avoid destroying the only neighboring escape tile.
    return [a for a in shovels if sum(n in state.solid - {a.target} for n in neighbors(here)) >= 2]


class Pressure:
    id = "pressure"

    def choose(self, state: State, player: int, config: Config, rng: random.Random) -> Action:
        here, enemy = state.positions[player], state.positions[1 - player]
        legal = legal_actions(state, player, config)
        direct = [a for a in legal if a.target == enemy and a.kind in ("shovel", "throw")]
        if direct:
            return direct[0]
        gap = distance(here, enemy)
        if gap <= config.snowball_max_range and not state.inventory[player]:
            shovels = safe_shovels(state, player, config)
            if shovels:
                return pick_best(shovels, lambda a: distance(a.target, enemy), rng)
        moves = [a for a in legal if a.kind == "move" and a.target != enemy]
        if moves:
            return pick_best(moves, lambda a: (-distance(a.target, enemy),
                component_size(state.solid, a.target)), rng)
        return WAIT


class Cutoff:
    id = "cutoff"

    def choose(self, state: State, player: int, config: Config, rng: random.Random) -> Action:
        here, enemy = state.positions[player], state.positions[1 - player]
        legal = legal_actions(state, player, config)
        # Cut the escape side of the opponent's local neighborhood. Unlike Pressure,
        # this policy does not aim at the occupied tile unless adjacent and trapped.
        attack = [a for a in legal if a.kind in ("shovel", "throw")
                  and a.target in neighbors(enemy) and a.target != here]
        if config.cutoff_connectivity:
            # Search all attackable tiles. A bridge can be several steps from the
            # opponent. A tile that leaves their region unchanged is a low priority.
            before = component_size(state.solid, enemy)
            cuts = []
            for action in legal:
                if action.kind not in ("shovel", "throw") or action.target in (here, enemy):
                    continue
                after = component_size(state.solid - {action.target}, enemy)
                if before - after > 1:
                    cuts.append((action, before - after))
            if cuts:
                losses = dict(cuts)
                return pick_best(list(losses), lambda a: (losses[a], -distance(a.target, enemy)), rng)
            direct = [a for a in legal if a.target == enemy and a.kind in ("shovel", "throw")]
            if direct:
                return direct[0]
        if attack:
            return pick_best(attack, lambda a: (distance(a.target, here),
                -component_size(state.solid - {a.target}, enemy)), rng)
        if not state.inventory[player] and distance(here, enemy) <= config.snowball_max_range + 1:
            shovels = safe_shovels(state, player, config)
            if shovels:
                return pick_best(shovels, lambda a: distance(a.target, enemy), rng)
        moves = [a for a in legal if a.kind == "move" and a.target != enemy]
        if moves:
            return pick_best(moves, lambda a: (-distance(a.target, enemy),
                component_size(state.solid, a.target)), rng)
        direct = [a for a in legal if a.target == enemy and a.kind in ("shovel", "throw")]
        return direct[0] if direct else WAIT


class Survival:
    id = "survival"

    def choose(self, state: State, player: int, config: Config, rng: random.Random) -> Action:
        here, enemy = state.positions[player], state.positions[1 - player]
        legal = legal_actions(state, player, config)
        # Fire only when the target is in range and threatened; otherwise preserve
        # separation and connected space. Shoveling a rear tile supplies ammo.
        shots = [a for a in legal if a.kind == "throw" and a.target == enemy]
        if shots and distance(here, enemy) <= 3:
            return shots[0]
        if not state.inventory[player] and distance(here, enemy) <= 4:
            shovels = safe_shovels(state, player, config)
            if shovels:
                return pick_best(shovels, lambda a: (distance(a.target, enemy),
                    component_size(state.solid - {a.target}, here)), rng)
        moves = [a for a in legal if a.kind == "move" and a.target != enemy]
        if moves:
            return pick_best(moves, lambda a: (component_size(state.solid, a.target),
                distance(a.target, enemy),
                sum(n in state.solid for n in neighbors(a.target))), rng)
        return WAIT


POLICIES = (Pressure(), Cutoff(), Survival())
