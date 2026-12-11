"""Execute the exhibition in a disposable Minecraft 1.21.11 GameTest world."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import mkdtemp
from zipfile import ZipFile

from battle8.export import load_exhibition
from minecraft.exhibition import META, PIECES, X, Y, Z, _replay_scenes, board_cells, build_pack


def _check_board(game, frame):
    size, tiles, pieces = board_cells(game, frame)
    commands = []
    if game == "spleef":
        for x in range(size):
            for z in range(size):
                condition = "unless" if (x, z) in tiles else "if"
                commands.append(f"execute {condition} entity @e[tag=b8_tile_{x}_{z}] "
                                "run scoreboard players add #errors b8_clock 1")
        for player, (x, z) in enumerate(frame["positions"]):
            height = Y + 0.25 if frame["alive"][player] else Y - 3
            commands.append(f"execute positioned {X + x + 0.22} {height} {Z + z + 0.22} "
                            f"unless entity @e[tag=b8_player_{player},distance=..0.04] "
                            "run scoreboard players add #errors b8_clock 1")
    else:
        for (x, z), piece in pieces.items():
            _, width, _ = PIECES[piece.lower()]
            px = X + 28 + x + (1 - width) / 2
            pz = Z + z + (1 - width) / 2
            material = "quartz_block" if piece.isupper() else "polished_blackstone"
            commands.append(f"execute positioned {px} {Y + 0.25} {pz} unless entity "
                            f'@e[tag=b8_board,distance=..0.015,nbt={{block_state:{{Name:"minecraft:{material}"}}}}] '
                            "run scoreboard players add #errors b8_clock 1")
        for z in range(8):
            for x in range(8):
                if (x, z) not in pieces:
                    commands.append(f"execute positioned {X+28+x+0.5} {Y+0.25} {Z+z+0.5} if entity "
                                    "@e[tag=b8_board,type=minecraft:block_display,distance=..0.5,y=101.25,dy=0] "
                                    "run scoreboard players add #errors b8_clock 1")
    return commands


def verify(exhibition, trajectories, java, jar, scratch):
    payload, replays = load_exhibition(exhibition, trajectories)
    scratch.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix="track-b-gametest-", dir=scratch)).resolve()
    packs = work / "packs"
    packs.mkdir()
    build_pack(exhibition, trajectories, packs / "exhibition.zip")
    inject = {}
    start = ["scoreboard players set #errors b8_clock 0", "function battle8:prepare"]
    games = set()
    start_at = 60
    for index, meta in enumerate(payload["selected_replays"]):
        game = meta["game"]
        if game in games:
            continue
        games.add(game)
        record, frames = replays[meta["match_id"]]
        scenes = _replay_scenes(meta, record, frames)
        start.append(f"schedule function battle8test:begin_{game} {start_at}t")
        finish = sum(scene.duration for scene in scenes[:-1]) + 8
        inject[f"begin_{game}"] = [
            f"function battle8:play/{index + 1}", "function battle8:pause",
            f"schedule function battle8test:resume_{game} 8t",
        ]
        inject[f"resume_{game}"] = [
            "execute unless score #frame b8_clock matches 1 run scoreboard players add #errors b8_clock 1",
            "function battle8:resume",
            f"schedule function battle8test:check_{game} {finish}t",
        ]
        inject[f"check_{game}"] = [
            *_check_board(game, frames[-1]), "function battle8:reset",
            "execute if entity @e[tag=b8_board] run scoreboard players add #errors b8_clock 1",
            f"say BATTLE8_CHECKED_{game.upper()}",
        ]
        start_at += finish + 30
    if games != {"spleef", "chess"}:
        raise ValueError("The GameTest requires a validated replay from each game")
    start.append(f"schedule function battle8test:done {start_at}t")
    inject["start"] = start
    inject["done"] = [
        "execute if score #errors b8_clock matches 0 run say BATTLE8_EXHIBITION_OK",
        "scoreboard players get #errors b8_clock",
    ]
    with ZipFile(packs / "verification.zip", "w") as archive:
        archive.writestr("pack.mcmeta", json.dumps(META))
        archive.writestr("data/minecraft/tags/function/load.json", '{"values":["battle8test:load"]}')
        archive.writestr("data/battle8test/function/load.mcfunction", "schedule function battle8test:start 12t\n")
        for name, commands in inject.items():
            archive.writestr(f"data/battle8test/function/{name}.mcfunction", "\n".join(commands) + "\n")
        archive.writestr("data/battle8test/test_instance/clock.json", json.dumps({
            "type": "minecraft:function", "environment": "minecraft:default", "function": "minecraft:always_pass",
            "max_ticks": 1, "required": True, "setup_ticks": start_at + 50, "structure": "minecraft:empty",
        }))
    # Reuse read-only Mojang libraries through well-known launcher paths when available.
    cached = jar.resolve().parent / "server"
    for directory in ("libraries", "versions"):
        if (cached / directory).is_dir():
            shutil.copytree(cached / directory, work / directory)
    result = subprocess.run([str(java.resolve()), "-DbundlerMainClass=net.minecraft.gametest.Main", "-Xmx1G",
                             "-jar", str(jar.resolve()), "--packs", str(packs), "--universe", str(work / "world"),
                             "--tests", "battle8test:clock"], cwd=work, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=180)
    log = result.stdout + result.stderr
    (work / "verification.log").write_text(log, encoding="utf-8")
    markers = ("BATTLE8_CHECKED_CHESS", "BATTLE8_CHECKED_SPLEEF", "BATTLE8_EXHIBITION_OK")
    if result.returncode or "Failed to load function" in log or not all(marker in log for marker in markers):
        raise RuntimeError(f"GameTest failed. See {work / 'verification.log'}")
    for marker in markers:
        print(marker)
    print(f"GameTest log: {work / 'verification.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exhibition", type=Path)
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("--java", type=Path, required=True)
    parser.add_argument("--jar", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("tmp/minecraft"))
    args = parser.parse_args()
    verify(args.exhibition, args.trajectories, args.java, args.jar, args.scratch)


if __name__ == "__main__":
    main()
