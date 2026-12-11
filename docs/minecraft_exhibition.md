# Minecraft Java 1.21.11 Exhibition & Offline Video Guide

Minecraft is strictly the **visualization and interactive replay frontend** for *Battle of the Eight*—all matches, budgets, and evaluations run headlessly in Python (`battle8`), and `minecraft/exhibition.py` + `media/offline.py` consume only schema-validated `exhibition.json` and `trajectories.jsonl.gz` exports.

## 1. Requirements
- **Minecraft Edition:** Java Edition **1.21.11** (datapack `min_format` / `max_format`: `[94, 1]`).
- **Java Runtime:** Java 21 (for running Mojang's official `server-1.21.11.jar` / `net.minecraft.gametest.Main`).
- **RAM Recommendation:** `1 GB`–`2 GB` (`-Xmx1G` passes headless GameTest; `2 GB+` recommended for local client + spectator fly-through).
- **Offline Fallback (no Minecraft install needed):** Python `Pillow` + `imageio-ffmpeg` (or system `ffmpeg`).

## 2. Build & Install the Datapack (Single-Player or Local Server)
1. Validate and export a completed run:
   ```powershell
   python -m battle8 export --run runs/<run_id> --target minecraft
   ```
2. Build the exhibition datapack ZIP:
   ```powershell
   python -m minecraft.exhibition runs/<run_id>/exhibition.json runs/<run_id>/trajectories.jsonl.gz minecraft/battle8-<run_id>.zip
   ```
3. Copy `minecraft/battle8-<run_id>.zip` into your Minecraft 1.21.11 Creative/Superflat save's `datapacks/` folder (`%APPDATA%\.minecraft\saves\<WorldName>\datapacks\`), then reopen the world or run `/reload`.

## 3. In-Game Controls & Commands
Once loaded in-world (coordinates centered around `512 101 512`, chunks automatically force-loaded):
- `/function battle8:hall` — Teleport to the Grand Arrival Hall with all 8 algorithm pedestals and clickable chat menu.
- `/function battle8:start` — Launch the scripted spectator cinematic tour (arrival → Spleef & Chess verified replays → Learning Lab traces → Results Amphitheater).
- `/function battle8:pause` / `/function battle8:resume` — Pause or resume the cinematic clock (`b8_clock`).
- `/function battle8:skip` — Stop playback and return viewers to the Arrival Hall.
- `/function battle8:reset` — Clear display entities and rebuild the exhibition hall cleanly (idempotent recovery).
- `/function battle8:replay/spleef/<win|draw|loss>` or `/function battle8:replay/chess/<win|draw|loss>` — Jump to a verified match replay (for available outcomes in that export).
- `/function battle8:game/spleef` / `/function battle8:game/chess` / `/function battle8:condition/<index>` — Switch the Results Amphitheater panel.
- `/function battle8:lab/<sfp|sa|ga|sgd|mc|mh|cem|mab>` — Inspect recorded adaptation trace bars for an individual method.

## 4. Automated Headless Minecraft 1.21.11 Verification
`minecraft/verify.py` boots a disposable Minecraft 1.21.11 GameTest server, plays the exported Spleef and Chess replays tick-by-tick, and asserts exact in-world entity alignment (`#errors == 0`) for every tile, player, and chess piece against `trajectories.jsonl.gz`:
```powershell
python -m minecraft.verify runs/<run_id>/exhibition.json runs/<run_id>/trajectories.jsonl.gz --java <PATH_TO_JAVA21> --jar <PATH_TO_1_21_11_SERVER_JAR>
```

## 5. Offline 1080p MP4 & Still Renderer (Fallback / Slides)
```powershell
python -m media.offline runs/<run_id>/exhibition.json runs/<run_id>/trajectories.jsonl.gz media/<run_id>
```
This outputs `battle8-offline.mp4` (`1920x1080`, 24 fps, H.264) plus `01-arrival.png`, `02-spleef.png`, `02-chess.png`, per-learner `03-lab-<learner>.png` cards, and per-panel `04-results-*.png` stills.
