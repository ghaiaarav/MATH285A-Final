"""Build a Java 1.21.11 exhibition datapack from a validated export."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from battle8.export import load_exhibition


ROOT = "data/battle8/function/"
META = {"pack": {"min_format": [94, 1], "max_format": [94, 1], "description": "Battle of the Eight"}}
X, Y, Z = 512, 101, 512
VIEWER = "@a[tag=b8_viewer]"
TICKS = 20
PIECES = {
    "p": ("iron_block", 0.35, 0.42),
    "n": ("copper_block", 0.55, 0.72),
    "b": ("gold_block", 0.42, 0.88),
    "r": ("iron_block", 0.67, 0.67),
    "q": ("amethyst_block", 0.50, 1.10),
    "k": ("diamond_block", 0.65, 1.23),
}
METHOD_BLOCKS = {
    "sfp": "blue_concrete", "sa": "orange_concrete", "ga": "green_concrete", "sgd": "cyan_concrete",
    "mc": "purple_concrete", "mh": "magenta_concrete", "cem": "yellow_concrete", "mab": "lime_concrete",
}
METHODS = {
    "sfp": ("SFP", "Estimate opponent habits and choose a response."),
    "sa": ("SA", "Cool a search that sometimes accepts weaker proposals."),
    "ga": ("GA", "Select parents, recombine weights, and mutate children."),
    "sgd": ("SGD", "Use trajectory returns to estimate a policy gradient."),
    "mc": ("MC", "Compare candidate policies using simulated samples."),
    "mh": ("MH", "Sample policies using a fixed target distribution."),
    "cem": ("CEM", "Fit a search distribution to high-scoring samples."),
    "mab": ("MAB", "Allocate matches between competing policies."),
}
FEATURED_EVENTS = {
    "sfp": "belief_update", "sa": "proposal", "ga": "generation", "sgd": "gradient_step",
    "mc": "rollout_result", "mh": "chain_sample", "cem": "elite_update", "mab": "arm_update",
}


def _component(text, color="white", **extra):
    return json.dumps({"text": text, "color": color, **extra}, ensure_ascii=True, separators=(",", ":"))


def _position(x, y, z):
    return f"{x:g} {y:g} {z:g}"


def _transformation(width, height, depth):
    return (f"transformation:{{translation:[0f,0f,0f],scale:[{width:g}f,{height:g}f,{depth:g}f],"
            "left_rotation:[0f,0f,0f,1f],right_rotation:[0f,0f,0f,1f]}")


def _block(x, y, z, block, tag, width=1, height=1, depth=1, glide=0):
    return (f"summon minecraft:block_display {_position(x, y, z)} "
            f'{{Tags:["b8_display","{tag}"],block_state:{{Name:"minecraft:{block}"}},'
            f"teleport_duration:{glide},{_transformation(width, height, depth)}}}")


def _label(x, y, z, text, tag, color="white", size=1.5):
    return (f"summon minecraft:text_display {_position(x, y, z)} "
            f'{{Tags:["b8_display","{tag}"],billboard:"center",line_width:340,text:{_component(text, color)},'
            f"shadow:1b,background:0,{_transformation(size, size, size)}}}")


def _kill(tag):
    return f"kill @e[tag={tag}]"


def _camera(x, y, z, pitch, target=VIEWER):
    return f"tp {target} {_position(x, y, z)} 180 {pitch}"


def _title(text, color="white"):
    return f"title {VIEWER} actionbar {_component(text, color)}"


def _link(label, function):
    click = {"action": "run_command", "command": f"/function battle8:{function}"}
    return f'tellraw @s {_component(label, "aqua", click_event=click)}'


def _on_board(command):
    return command.replace('"b8_display",', '"b8_display","b8_board",', 1)


def _chess_piece(offset, square, piece, identity, spawn):
    x, z = square
    material, width, height = PIECES[piece.lower()]
    block = "quartz_block" if piece.isupper() else "polished_blackstone"
    px, pz = offset + x + (1 - width) / 2, Z + z + (1 - width) / 2
    tag = f"b8_piece_{identity}"
    if spawn:
        return [_on_board(command) for command in (
            _block(px, Y + 0.25, pz, block, tag + "_base", width, height, width, glide=5),
            _block(px, Y + 0.25 + height, pz, material, tag + "_top", width, 0.12, width, glide=5),
            _label(offset + x + 0.5, Y + 0.55 + height, Z + z + 0.5, piece.upper(), tag + "_label",
                   "white" if piece.isupper() else "gold", 0.6).replace("shadow:1b", "teleport_duration:5,shadow:1b"),
        )]
    return [f"tp @e[tag={tag}_{part},limit=1] {_position(*position)}" for part, position in (
        ("base", (px, Y + 0.25, pz)), ("top", (px, Y + 0.25 + height, pz)),
        ("label", (offset + x + 0.5, Y + 0.55 + height, Z + z + 0.5)),
    )]


def _square(uci):
    return ord(uci[0]) - ord("a"), 8 - int(uci[1])


def _chess_frame(offset, previous, pieces, uci, serial):
    def remove(identity):
        return [_kill(f"b8_piece_{identity}_{part}") for part in ("base", "top", "label")]

    remaining = dict(previous)
    commands = []
    result = {}
    moves = {}
    if uci:
        origin, dest = _square(uci[:2]), _square(uci[2:4])
        moves[dest] = origin
        if previous[origin][0].lower() == "k" and abs(origin[0] - dest[0]) == 2:
            rook_file, rook_dest = (7, 5) if dest[0] > origin[0] else (0, 3)
            moves[rook_dest, dest[1]] = (rook_file, dest[1])
    for square, piece in sorted(pieces.items()):
        origin = moves.get(square, square)
        old = remaining.pop(origin, None)
        if old is None or piece != old[0]:
            if old is not None:
                commands.extend(remove(old[1]))
            identity = serial
            serial += 1
            commands.extend(_chess_piece(offset, square, piece, identity, spawn=True))
        else:
            identity = old[1]
            if origin != square:
                commands.extend(_chess_piece(offset, square, piece, identity, spawn=False))
        result[square] = (piece, identity)
    for _, identity in remaining.values():
        commands.extend(remove(identity))
    return commands, result, serial


def board_cells(game, frame):
    """Shared coordinate system for in-game and offline rendering."""
    if game == "spleef":
        return frame["size"], {tuple(point): "snow" for point in frame["solid"]}, {
            tuple(point): str(index) for index, point in enumerate(frame["positions"]) if frame["alive"][index]
        }
    tiles, pieces = {}, {}
    for z, row in enumerate(frame["fen"].split()[0].split("/")):
        x = 0
        for code in row:
            if code.isdigit():
                x += int(code)
            else:
                pieces[x, z] = code
                x += 1
    for z in range(8):
        for x in range(8):
            tiles[x, z] = "light" if (x + z) % 2 == 0 else "dark"
    return 8, tiles, pieces


def result_panels(exhibition):
    groups = {}
    for row in exhibition["summary_series"]:
        groups.setdefault((row["game"], row["condition"]), []).append(row)
    panels = {}
    for key, rows in sorted(groups.items()):
        phase = max(row["phase"] for row in rows)
        panels[key] = sorted((row for row in rows if row["phase"] == phase),
                             key=lambda row: (-row["mean_score"], row["learner"]))
    return panels


@dataclass(frozen=True)
class Scene:
    commands: list[str]
    duration: int


def _replay_scenes(meta, record, frames):
    game = record["game"]
    offset = X + (28 if game == "chess" else 0)
    size, tiles, _ = board_cells(game, frames[0])
    beginning = [_kill("b8_board"), _camera(offset + size / 2, Y + 12, Z + size + 6, 42),
                 _label(offset + size / 2, Y + 2, Z - 0.5, f"{game.title()} replay", "b8_board", "aqua", 2)]
    for (x, z), tile in sorted(tiles.items()):
        block = {"snow": "snow_block", "light": "smooth_quartz", "dark": "polished_deepslate"}[tile]
        beginning.append(_on_board(_block(offset + x, Y, Z + z, block, f"b8_tile_{x}_{z}", height=0.25)))
    if game == "chess":
        for index in range(8):
            beginning.append(_label(offset + index + 0.5, Y + 0.3, Z + 8.25,
                                    "abcdefgh"[index], "b8_board", size=0.7))
            beginning.append(_label(offset - 0.25, Y + 0.3, Z + index + 0.5,
                                    str(8 - index), "b8_board", size=0.7))
    scenes = []
    chess_pieces, serial = {}, 0
    for index, frame in enumerate(frames):
        _, solid, people = board_cells(game, frame)
        commands = beginning.copy() if index == 0 else []
        if game == "spleef":
            for x, z in sorted(tiles.keys() - solid.keys()):
                commands.append(_kill(f"b8_tile_{x}_{z}"))
            tiles = solid
            for player, (x, z) in enumerate(frame["positions"]):
                tag = f"b8_player_{player}"
                height = Y + 0.25 if frame["alive"][player] else Y - 3
                color = ("cyan_concrete", "orange_concrete")[player]
                if index == 0:
                    commands.append(_on_board(_block(offset + x + 0.22, height, Z + z + 0.22, color, tag,
                                                     0.56, 0.85, 0.56, glide=5)))
                else:
                    commands.append(f"tp @e[tag={tag},limit=1] {_position(offset+x+0.22, height, Z+z+0.22)}")
        else:
            move = record["events"][index - 1]["action"]["value"] if index else None
            transitions, chess_pieces, serial = _chess_frame(offset, chess_pieces, people, move, serial)
            commands.extend(transitions)
        label = f"{game.title()} · {meta['learner'].upper()} · phase {meta['phase']} · {index}/{len(frames) - 1}"
        if index:
            action = record["events"][index - 1]["action"]
            label += f" · {action['value'] if action['kind'] == 'uci' else action['kind']}"
        if index == len(frames) - 1:
            label += f" · Learner {meta['outcome']} ({meta['score']:g})"
            commands.append(_label(offset + size / 2, Y + 2.8, Z + size,
                                   f"Learner {meta['outcome']} · {record['terminal_reason']}", "b8_board", "gold"))
        commands.append(_title(label))
        scenes.append(Scene(commands, 45 if index in (0, len(frames) - 1) else (9 if game == "chess" else 12)))
    return scenes


def _hall(exhibition):
    commands = [_kill("b8_hall"), _label(X + 17, Y + 4, Z + 24, "Battle of the Eight", "b8_hall", "aqua", 3),
                _label(X + 17, Y + 2.5, Z + 24, exhibition["run_id"], "b8_hall")]
    for index, (learner, (name, explanation)) in enumerate(METHODS.items()):
        x, z = X + 5 + (index % 4) * 8, Z + 16 + (index // 4) * 19
        commands += [
            _block(x - 1.5, Y - 0.8, z - 1.5, "polished_deepslate", "b8_hall", 3, 0.6, 3),
            _block(x - 0.65, Y, z - 0.65, METHOD_BLOCKS[learner], "b8_hall", 1.3, 0.9, 1.3),
            _label(x, Y + 1.75, z, name, "b8_hall", size=2.2),
            _label(x, Y + 1.20, z + 1.1, explanation, "b8_hall", size=0.9),
        ]
        trace = exhibition["algorithm_traces"].get(learner, [])
        caption = "No trace in this run"
        if trace:
            counts = {}
            for event in trace:
                name = event["event_type"]
                counts[name] = counts.get(name, 0) + 1
            caption = "Recorded excerpt · " + " · ".join(f"{name} {n}" for name, n in counts.items())
        commands.append(_label(x, Y + 0.65, z + 1.1, caption, "b8_hall", "gray", 0.75))
    return commands


def trace_card(learner, event):
    payload = event["payload"]
    kind = event["event_type"]
    if kind == "belief_update" and "belief" in payload:
        return "Opponent belief", list(payload["belief"].items()), f"{payload['summaries_used']} observed summaries"
    if kind == "rollout_result" and learner == "mc" and "candidate_id" in payload:
        return "Estimated score", [("Mean", payload["mean_score"])], (
            f"Candidate {payload['candidate_id']} · {payload['n_total']} rollouts"
        )
    if kind == "chain_sample" and "f_hat" in payload:
        return "Sampled strategy", [("Model score", payload["f_hat"])], f"Chain sample {payload['sample_idx']}"
    if kind == "arm_update" and "allocation" in payload:
        return "Next-batch arm probabilities", list(payload["allocation"].items()), "Frozen before the next batch"
    if kind == "proposal" and {"score", "proposed_score", "temperature"} <= payload.keys():
        return "Rollout score", [("Current", payload["score"]), ("Proposal", payload["proposed_score"])], (
            f"Temperature {payload['temperature']:.3f} · acceptance {payload['accept_probability']:.0%}"
        )
    if kind == "generation" and isinstance(payload.get("fitness"), list):
        return "Population fitness", [(f"Member {i}", value) for i, value in enumerate(payload["fitness"])], (
            f"Generation {payload['generation']} · elite member {payload['elite']}"
        )
    if kind == "gradient_step":
        delta = payload["delta"]
        return "Weight change", [(str(i), value) for i, value in enumerate(delta)], (
            f"Gradient norm {payload['gradient_norm']:.3g} · {payload['trajectories']} trajectories"
        )
    if kind == "elite_update":
        return "Latent variance", [(str(i), value) for i, value in enumerate(payload["variance"])], (
            f"Round {payload['generation']} · {len(payload['elite'])} elite samples"
        )
    values = [(key.replace("_", " "), value) for key, value in payload.items()
              if isinstance(value, (int, float)) and not isinstance(value, bool)][:6]
    return kind.replace("_", " ").capitalize(), values, f"Recorded {learner.upper()} event {event['event_index']}"


def featured_trace(exhibition, learner):
    trace = exhibition["algorithm_traces"].get(learner, [])
    preferred = [event for event in trace if event["event_type"] == FEATURED_EVENTS[learner]]
    return preferred[:3] or trace[:1]


def _lab_scenes(exhibition, learner):
    stage = featured_trace(exhibition, learner)
    x, z = X + 14, Z + 42
    intro = [_kill("b8_trace"), _camera(X + 18, Y + 4, Z + 48, 18),
             _label(x + 3, Y + 5, z, METHODS[learner][0], "b8_trace", "aqua", 2.2)]
    if not stage:
        return [Scene([*intro, _label(x + 3, Y + 3.8, z, "No recorded update trace", "b8_trace")], 55)]
    scenes = []
    for event in stage:
        heading, values, note = trace_card(learner, event)
        commands = [*intro, _label(x + 3, Y + 4.3, z, heading, "b8_trace"),
                    _label(x + 3, Y + 3.6, z, note, "b8_trace", "gray", 0.9),
                    _title(f"{event['game'].title()} · {event['condition']} · phase {event['phase']}")]
        largest = max((abs(value) for _, value in values), default=0)
        bounded = {"Rollout score", "Population fitness", "Opponent belief", "Estimated score",
                   "Sampled strategy", "Next-batch arm probabilities"}
        scale = 1 if heading in bounded else max(largest, 1e-9)
        for index, (label, value) in enumerate(values):
            px = x - 1 + index * 1.2
            height = 1.6 * abs(value) / scale
            if height > 0.001:
                commands.append(_block(px - 0.25, Y + 1 - (height if value < 0 else 0), z,
                                       METHOD_BLOCKS[learner], "b8_trace", 0.5, height, 0.45))
            commands.append(_label(px, Y + 2.9, z, f"{value:.3g}", "b8_trace", size=0.85))
            commands.append(_label(px, Y + 0.78, z + 0.5, label, "b8_trace", size=0.7))
        scenes.append(Scene(commands, 70))
    return scenes


def _result_panel(key, rows):
    game, condition = key
    x, z = X + 12, Z + 52
    commands = [_kill("b8_results"),
                _label(x + 6, Y + 6.5, z, f"{game.title()} · {condition} · phase {rows[0]['phase']}", "b8_results", "aqua", 2.1),
                _label(x + 6, Y + 5.7, z, "Held-out score · win 1 · draw ½", "b8_results", size=1.0),
                _block(x - 0.7, Y, z, "iron_block", "b8_results", 0.04, 5, 0.04)]
    for height in (0, 0.5, 1):
        commands.append(_label(x - 1.25, Y + 5 * height, z, f"{height:.0%}", "b8_results", size=0.8))
    for index, row in enumerate(rows):
        learner, score = row["learner"], row["mean_score"]
        cx = x + index * 1.7
        if score > 0:
            commands.append(_block(cx - 0.4, Y, z, METHOD_BLOCKS.get(learner, "iron_block"),
                                   "b8_results", 0.8, 5 * score, 0.55))
        bottom, top = row["ci_low"], row["ci_high"]
        if top > bottom:
            commands.append(_block(cx - 0.025, Y + 5 * bottom, z + 0.58, "white_concrete",
                                   "b8_results", 0.05, 5 * (top - bottom), 0.06))
        commands.append(_label(cx, Y + 5 * score + 0.36, z + 0.63,
                               f"{score:.0%} · n={row['n_replicates']}", "b8_results", size=0.85))
        commands.append(_label(cx, Y - 0.25, z + 0.63, learner.upper(), "b8_results", size=1.05))
    return commands


def build_pack(exhibition_path, trajectories_path, output):
    exhibition, replays = load_exhibition(exhibition_path, trajectories_path)
    contents = {
        "pack.mcmeta": json.dumps(META),
        "data/minecraft/tags/function/load.json": '{"values":["battle8:load"]}',
        "data/minecraft/tags/function/tick.json": '{"values":["battle8:tick"]}',
    }

    def add(name, commands):
        contents[ROOT + name + ".mcfunction"] = "\n".join(commands) + "\n"

    add("load", ["scoreboard objectives add b8_clock dummy", "function battle8:stop"])
    add("stop", ["scoreboard players set #playing b8_clock 0", _kill("b8_board"), _kill("b8_trace")])
    add("pause", ["scoreboard players set #playing b8_clock 0"])
    add("resume", ["execute if score #remaining b8_clock matches 0.. run scoreboard players set #playing b8_clock 1"])
    add("skip", ["function battle8:stop", "execute as " + VIEWER + " run function battle8:hall"])
    add("reset", ["function battle8:skip", _kill("b8_hall"), _kill("b8_results"), "function battle8:build_hall"])
    add("prepare", [f"forceload add {X} {Z} {X+42} {Z+57}",
                    f"fill {X-1} {Y-2} {Z+11} {X+41} {Y-2} {Z+55} minecraft:polished_deepslate",
                    f"fill {X+16} {Y-2} {Z+11} {X+18} {Y-2} {Z+55} minecraft:smooth_quartz",
                    "function battle8:build_hall"])
    add("build_hall", _hall(exhibition))
    menu = [_link("▶ Start cinematic", "start"), _link("Pause", "pause"), _link("Resume", "resume"),
            _link("Skip", "skip"), _link("Reset exhibition", "reset")]
    add("hall", ["function battle8:prepare", "tag @s remove b8_viewer", "gamemode creative @s",
                 f"tp @s {X+17} {Y} {Z+29} 180 10", "function battle8:menu"])
    add("tick", ["execute if score #playing b8_clock matches 1 if score #remaining b8_clock matches 1.. "
                 "run scoreboard players remove #remaining b8_clock 1",
                 "execute if score #playing b8_clock matches 1 if score #remaining b8_clock matches 0 "
                 "run function battle8:dispatch"])
    panels = list(result_panels(exhibition).items())
    for index, (key, rows) in enumerate(panels):
        game, condition = key
        add(f"results/{index}", _result_panel(key, rows))
        add(f"condition/{index}", [f"function battle8:results/{index}", _camera(X + 18, Y + 4, Z + 58, 15, "@s")])
        menu.append(_link(f"Results · {game.title()} · {condition}", f"condition/{index}"))
    for game in ("spleef", "chess"):
        first = next((index for index, (key, _) in enumerate(panels) if key[0] == game), None)
        if first is not None:
            add(f"game/{game}", [f"function battle8:condition/{first}"])
    opening = Scene(["function battle8:prepare", _camera(X + 17, Y + 5, Z + 32, 13),
                     _title(f"Battle of the Eight · {exhibition['run_id']}", "aqua")], 85)
    featured = set()
    tour = [opening]
    dispatch = []

    def timeline(route, frames):
        add(f"play/{route}", ["function battle8:stop", "function battle8:prepare", "tag @s add b8_viewer",
                             "gamemode spectator @s", f"scoreboard players set #route b8_clock {route}",
                             "scoreboard players set #frame b8_clock 0", "scoreboard players set #remaining b8_clock 0",
                             "scoreboard players set #playing b8_clock 1", "function battle8:dispatch"])
        commands = []
        for index, scene in enumerate(frames):
            function = f"frame/{route}/{index}"
            add(function, [*scene.commands, f"scoreboard players set #remaining b8_clock {scene.duration}"])
            commands.append(f"execute if score #frame b8_clock matches {index} run function battle8:{function}")
        commands.extend([f"execute if score #frame b8_clock matches {len(frames)}.. run function battle8:skip",
                         "scoreboard players add #frame b8_clock 1"])
        add(f"route/{route}", commands)
        dispatch.append(f"execute if score #route b8_clock matches {route} run function battle8:route/{route}")

    for index, meta in enumerate(exhibition["selected_replays"]):
        record, frames = replays[meta["match_id"]]
        scenes = _replay_scenes(meta, record, frames)
        timeline(index + 1, scenes)
        add(f"replay/{index}", [f"function battle8:play/{index + 1}"])
        add(f"replay/{meta['game']}/{meta['outcome']}", [f"function battle8:replay/{index}"])
        menu.append(_link(f"Replay · {meta['game'].title()} · {meta['outcome']}", f"replay/{index}"))
        if meta["game"] not in featured:
            featured.add(meta["game"])
            tour += scenes
    tour.append(Scene([_kill("b8_board"), _camera(X + 18, Y + 5, Z + 40, 21),
                       _title("Learning lab · Eight different update rules", "aqua")], 80))
    for learner in METHODS:
        scenes = _lab_scenes(exhibition, learner)
        if exhibition["algorithm_traces"].get(learner):
            tour.extend(scenes[:2])
        commands = [command.replace(VIEWER, "@s") for command in scenes[0].commands]
        add(f"lab/{learner}", ["function battle8:prepare", *commands])
        menu.append(_link(f"Learning lab · {learner.upper()}", f"lab/{learner}"))
    for index, (key, _) in enumerate(panels):
        tour.append(Scene([_kill("b8_trace"), f"function battle8:results/{index}", _camera(X + 18, Y + 5, Z + 62, 19),
                           _title(f"Held-out results · {key[0].title()} · {key[1]}", "aqua")], 95))
    if not panels:
        tour.append(Scene([_title("No held-out scores in this export", "gold")], 65))
    timeline(0, tour)
    add("start", ["function battle8:play/0"])
    add("menu", menu)
    add("dispatch", dispatch)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for filename, content in sorted(contents.items()):
            archive.writestr(filename, content)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exhibition", type=Path)
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(build_pack(args.exhibition, args.trajectories, args.output))


if __name__ == "__main__":
    main()
