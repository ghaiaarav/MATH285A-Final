"""Optional Minecraft 1.21.11 GameTest that executes the packaged replay."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

from src.minecraft_demo import board_check


def verify(java: Path, jar: Path, demo: Path):
    scratch = Path("tmp/minecraft").resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="replay-test-", dir=scratch))
    packs = run / "packs"
    packs.mkdir()
    cached_launcher = scratch / "server"
    cwd = cached_launcher if (cached_launcher / "versions").is_dir() else run
    replay = demo / "math285-replay.zip"
    shutil.copy2(replay, packs)
    final = json.loads((demo / "pack-series.json").read_text(encoding="utf-8"))[-1]["match"]
    with zipfile.ZipFile(replay) as pack:
        metadata = pack.read("pack.mcmeta")
        commands = "\n".join(pack.read(name).decode() for name in pack.namelist() if "/frame/" in name)
    elapsed = sum(int(delay) for delay in re.findall(r"schedule function math285:next (\d+)t", commands))
    marker = "MATH285_REPLAY_VERIFIED"
    with zipfile.ZipFile(packs / "verification-driver.zip", "w") as pack:
        pack.writestr("pack.mcmeta", metadata)
        pack.writestr("data/minecraft/tags/function/load.json", '{"values":["verify285:load"]}')
        pack.writestr("data/verify285/function/load.mcfunction",
                      f"schedule function verify285:begin 10t\nschedule function verify285:check {elapsed + 40}t\n")
        pack.writestr("data/verify285/function/begin.mcfunction", "function math285:replay\n")
        pack.writestr("data/verify285/function/check.mcfunction", board_check(final, marker) + "\n")
        # Keep the disposable GameTest world alive long enough for replay and assertion.
        pack.writestr("data/verify285/test_instance/replay_clock.json", json.dumps({
            "type": "minecraft:function", "environment": "minecraft:default", "function": "minecraft:always_pass",
            "max_ticks": 1, "required": True, "setup_ticks": elapsed + 80, "structure": "minecraft:empty"}))
    result = subprocess.run([str(java.resolve()), "-DbundlerMainClass=net.minecraft.gametest.Main", "-Xmx1G",
                             "-jar", str(jar.resolve()), "--packs", str(packs), "--universe", str(run / "world"),
                             "--tests", "verify285:replay_clock"], cwd=cwd, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=150)
    log = result.stdout + result.stderr
    (run / "verification.log").write_text(log, encoding="utf-8")
    print(log)
    if result.returncode or marker not in log or "Failed to load function" in log:
        raise SystemExit(f"Minecraft replay failed verification. See {run / 'verification.log'}")
    print(f"Replay final board and agents matched the Python trace. See {run / 'verification.log'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", type=Path, required=True)
    parser.add_argument("--jar", type=Path, required=True)
    parser.add_argument("--demo", type=Path, default=Path("demo"))
    args = parser.parse_args()
    verify(args.java, args.jar, args.demo)
