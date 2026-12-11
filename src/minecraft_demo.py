"""Render the simulator in Minecraft Java 1.21.11, live or from a data pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import queue
import subprocess
import threading
import time
import zipfile

from .learning import TACTICS, minimax, payoff_table
from .policies import POLICIES
from .spleef_game import Config, play
from .tournament import opponents, series

FLOOR_Y = 100
AGENTS = ("math285_blue", "math285_orange")
COLORS = ("blue", "orange")
WATCH = ["gamemode spectator @s", "tp @s 3.5 110 12.5 180 46"]
NAMES = {"pressure": "Pressure", "cutoff": "Cut-off", "survival": "Survival"}


def message(text, color="white", target="actionbar"):
    component = json.dumps({"text": text, "color": color}, ensure_ascii=True)
    return f"title @a {target} {component}"


def cell_pos(cell, y):
    return f"{cell[0]} {y} {cell[1]}"


def display_pos(cell, alive=True):
    return f"{cell[0] + 0.5} {FLOOR_Y + (1 if alive else -3)} {cell[1] + 0.5}"


def selector(tag):
    return f"@e[type=minecraft:block_display,tag={tag},limit=1]"


def start_commands(start, title, policies, note):
    commands = ["kill @e[type=minecraft:block_display,tag=math285_agent]",
                "fill 0 100 0 6 100 6 minecraft:air",
                "fill 0 96 0 6 96 6 minecraft:light_blue_stained_glass"]
    commands += [f"setblock {cell_pos(cell, FLOOR_Y)} minecraft:snow_block" for cell in start["solid"]]
    for tag, color, cell in zip(AGENTS, COLORS, start["positions"]):
        nbt = (f'{{Tags:["math285_agent","{tag}"],block_state:{{Name:"minecraft:{color}_concrete"}},'
               'teleport_duration:4,transformation:{translation:[-0.34f,0f,-0.34f],'
               'left_rotation:[0f,0f,0f,1f],scale:[0.68f,1.05f,0.68f],right_rotation:[0f,0f,0f,1f]}}')
        commands.append(f"summon minecraft:block_display {display_pos(cell)} {nbt}")
    label = f"Blue: {NAMES[policies[0]]}  |  Orange: {NAMES[policies[1]]}"
    commands += [message(label, "white", "subtitle"), message(title, "aqua", "title"), message(note)]
    return commands


def tick_commands(event, label):
    commands = [f"setblock {cell_pos(cell, FLOOR_Y)} minecraft:air" for cell in event["removed"]]
    for tag, cell, alive in zip(AGENTS, event["positions"], event["alive"]):
        commands.append(f"tp {selector(tag)} {display_pos(cell, alive)}")
    a, b = (action["kind"] for action in event["applied"])
    left, right = event["inventory"]
    commands.append(message(f"{label}  |  Turn {event['tick']}  |  Blue {a} ({left})  /  Orange {b} ({right})"))
    return commands


def result_commands(trace, row_side, label, practice_score):
    score = trace["score_left"]
    outcome = "Blue wins" if score == 1 else "Orange wins" if score == -1 else "Draw"
    reason = {"fall": "One agent fell", "double_fall": "Both agents fell", "timeout": "Time ran out"}[trace["terminal"]]
    row_color = COLORS[row_side].title()
    return [message(f"{label}: {outcome}", "aqua", "title"),
            message(f"{reason}  |  Practice score for row agent: {practice_score:+d}", "white", "subtitle"),
            message(f"Row agent was {row_color}")]


def run_demo(args, emit):
    calibration = payoff_table(args.calibration)
    p, q, _ = minimax(calibration)
    config = Config(**json.loads(args.calibration.read_text(encoding="utf-8"))["config"])
    opponent = dict(opponents()).get(args.opponent)
    modes = (args.method, "adaptive" if opponent is None else "fixed")
    practice_score = 0
    games = []
    emit(["forceload add 0 0 6 6", "time set noon", "weather clear"], 10)
    for index, bout in enumerate(series(calibration, (p, q), modes, (None, opponent), args.budget, args.seed)):
        label = f"Practice {index + 1}/{args.budget}" if index < args.budget else "Final match"
        left, right = (POLICIES[t] for t in bout.tactics)
        if bout.row_side == 1:
            left, right = right, left
        ids = (left.id, right.id)
        name = COLORS[bout.row_side].title()
        probs = " / ".join(f"{x:.0%}" for x in bout.probabilities[0])
        note = f"{name} is row agent  |  Row odds (P / C / S): {probs}"
        match = play(left, right, bout.seed, config,
                     on_start=lambda start: emit(start_commands(start, label, ids, note), 32),
                     on_turn=lambda event: emit(tick_commands(event, label), args.pace))
        if index < args.budget:
            practice_score += match["score_left"] * (1 - 2 * bout.row_side)
        emit(result_commands(match, bout.row_side, label, practice_score), 45)
        games.append({"label": label, "row_side": bout.row_side, "practice_score": practice_score,
                      "probabilities": [m.tolist() for m in bout.probabilities], "match": match})
    return games


def write_pack(path, frames):
    base = "data/math285/function/"
    metadata = {"pack": {"min_format": [94, 1], "max_format": [94, 1],
                         "description": "MATH 285A | Spleef practice and final"}}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as pack:
        pack.writestr("pack.mcmeta", json.dumps(metadata))
        pack.writestr("data/minecraft/tags/function/load.json", '{"values":["math285:load"]}')
        pack.writestr(base + "load.mcfunction", "scoreboard objectives add math285_frame dummy\n")
        pack.writestr(base + "watch.mcfunction", "\n".join(WATCH) + "\n")
        pack.writestr(base + "replay.mcfunction", "schedule clear math285:next\n"
                      "scoreboard players set #frame math285_frame 0\nfunction math285:next\n")
        dispatch = []
        for index, (commands, delay) in enumerate(frames):
            if index + 1 < len(frames):
                commands = commands + [f"schedule function math285:next {delay}t replace"]
            function = f"frame/{index}"
            pack.writestr(base + function + ".mcfunction", "\n".join(commands) + "\n")
            dispatch.append(f"execute if score #frame math285_frame matches {index} run function math285:{function}")
        dispatch.append("scoreboard players add #frame math285_frame 1")
        pack.writestr(base + "next.mcfunction", "\n".join(dispatch) + "\n")


class LocalServer:
    """Own a vanilla Java process and feed commands over its standard input."""

    def __init__(self, java, jar, directory):
        self.messages = queue.Queue()
        self.process = subprocess.Popen([str(java.resolve()), "-Xmx1G", "-jar", str(jar.resolve()), "nogui"],
                                        cwd=directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            line = line.rstrip()
            print(line, flush=True)
            self.messages.put(line)
        self.messages.put(None)

    def send(self, commands):
        if self.process.poll() is not None:
            raise RuntimeError("Minecraft server exited")
        self.process.stdin.write("\n".join(commands) + "\n")
        self.process.stdin.flush()

    def wait_for(self, marker, timeout=90):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                line = self.messages.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                break
            if line is None:
                raise RuntimeError(f"Minecraft server exited before {marker!r}")
            if marker in line:
                return
        raise TimeoutError(f"Minecraft server did not report {marker!r}")

    def close(self):
        if self.process.poll() is not None:
            return
        try:
            self.send(["stop"])
            self.process.wait(timeout=25)
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            self.process.terminate()
            self.process.wait(timeout=10)


def board_check(trace, marker="MATH285_BOARD_OK"):
    solid = set(map(tuple, trace["start"]["solid"]))
    final = trace["trace"][-1]
    for event in trace["trace"]:
        solid.difference_update(map(tuple, event["removed"]))
    checks = []
    for x in range(trace["config"]["size"]):
        for z in range(trace["config"]["size"]):
            block = "snow_block" if (x, z) in solid else "air"
            checks.append(f"if block {x} {FLOOR_Y} {z} minecraft:{block}")
    for cell, alive, tag in zip(final["positions"], final["alive"], AGENTS):
        x, height, z = display_pos(cell, alive).split()
        checks.append(f"positioned {x} {height} {z} if entity @e[tag={tag},distance=..0.01]")
    return f"execute in minecraft:overworld {' '.join(checks)} run say {marker}"


def verify_match(server, trace):
    server.send([board_check(trace)])
    server.wait_for("[Server] MATH285_BOARD_OK", timeout=15)


def live(args):
    if not args.java or not args.jar or not args.server_dir:
        raise ValueError("live mode needs --java, --jar, and --server-dir")
    if not 1 <= args.port <= 65535:
        raise ValueError("invalid server port")
    eula = args.server_dir / "eula.txt"
    if not eula.is_file() or "eula=true" not in eula.read_text().splitlines():
        raise ValueError("Add eula=true to your demo server directory after reading https://www.minecraft.net/eula")
    properties = args.server_dir / "server.properties"
    properties.write_text(f"server-ip=127.0.0.1\nserver-port={args.port}\nlevel-name=math285-world\n"
                          "level-type=minecraft:flat\ngamemode=spectator\npause-when-empty-seconds=-1\n"
                          "view-distance=3\nsimulation-distance=3\nspawn-protection=0\n", encoding="ascii")
    server = LocalServer(args.java, args.jar, args.server_dir)
    try:
        server.wait_for('For help, type "help"')
        server.send(["execute in minecraft:overworld run forceload add 0 0 6 6"])
        for _ in range(10):
            server.send(["execute in minecraft:overworld if loaded 0 100 0 run say MATH285_READY"])
            try:
                server.wait_for("[Server] MATH285_READY", timeout=1)
                break
            except TimeoutError:
                continue
        else:
            raise RuntimeError("demo arena chunk did not load")
        if not args.headless:
            input(f"Join 127.0.0.1:{args.port} in Minecraft Java 1.21.11, then press Enter here. ")
            server.send(["execute in minecraft:overworld as @a run " + command for command in WATCH])

        def emit(commands, delay):
            server.send([f"execute in minecraft:overworld run {command}" for command in commands])
            time.sleep(0.1 if args.headless else delay / 20)

        games = run_demo(args, emit)
        verify_match(server, games[-1]["match"])
        if not args.headless:
            input("Final board verified. Press Enter here to stop the demo server. ")
        return games
    finally:
        server.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pack", "live"))
    parser.add_argument("--calibration", type=Path, default=Path("results/calibration/matchups.json"))
    parser.add_argument("--output", type=Path, default=Path("demo"))
    parser.add_argument("--seed", type=int, default=730000)
    parser.add_argument("--budget", type=int, choices=(0, 1, 3, 5), default=3)
    parser.add_argument("--pace", type=int, choices=range(1, 41), default=8)
    parser.add_argument("--method", choices=("adaptive", "static", "recent"), default="adaptive")
    parser.add_argument("--opponent", choices=(*dict(opponents()), "adaptive"), default="strong_pressure")
    parser.add_argument("--java", type=Path)
    parser.add_argument("--jar", type=Path)
    parser.add_argument("--server-dir", type=Path)
    parser.add_argument("--port", type=int, default=25581)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "pack":
        frames = []
        games = run_demo(args, lambda commands, delay: frames.append((commands, delay)))
        write_pack(args.output / "math285-replay.zip", frames)
    else:
        games = live(args)
    (args.output / f"{args.mode}-series.json").write_text(json.dumps(games, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
