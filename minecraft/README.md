# Battle of the Eight in Minecraft

The exhibition uses Minecraft Java Edition 1.21.11 and a generated datapack.
It shows recorded simulations from an exported experiment run. `media/offline.py` can also render an offline 1080p MP4 showing the same run's game records, update traces, and final scores.

The pack uses format 94.1. [Minecraft Java Edition 1.21.11 release notes](https://www.minecraft.net/en-us/article/minecraft-java-edition-1-21-11)

## Play the exhibition

1. Create a fresh Creative world with commands enabled. The pack builds and
   modifies terrain around the exhibition at approximately `(512, 101, 512)`.
2. Build the datapack ZIP locally (see **Rebuild from the export** below) and copy `minecraft/battle8-<run_id>.zip` into that world's `datapacks` folder. Leave it zipped.
3. Reopen the world or run `/reload`, then run `/function battle8:hall`. The
   chat menu links to the cinematic, replays, lab exhibits, and results.

| Command | Action |
|---|---|
| `/function battle8:start` | Start the recorded tour |
| `/function battle8:pause` or `/function battle8:resume` | Pause or continue at the current scene |
| `/function battle8:skip` | Return to the hall in Creative mode |
| `/function battle8:reset` | Clear replay entities and rebuild exhibit displays |
| `/function battle8:game/spleef` or `/function battle8:game/chess` | Show final scores for the selected game |
| `/function battle8:lab/sfp` | Show a recorded update for SFP, or use another learner ID from the hall menu |

The chat menu exposes the replay outcomes and conditions present in the export.
The pack works locally with recorded data.

## Rebuild from the export

Follow the setup at the top of the [project README](../README.md), then run
these commands from the repository root.

~~~sh
python -m battle8 export --run runs/standard_replicates
python -m minecraft.exhibition runs/standard_replicates/exhibition.json runs/standard_replicates/trajectories.jsonl.gz minecraft/battle8-standard-replicates.zip
python -m media.offline runs/standard_replicates/exhibition.json runs/standard_replicates/trajectories.jsonl.gz media/standard_replicates
~~~

The headless verifier takes a Java 21 runtime and the Mojang 1.21.11 server
JAR. It checks a replay from each game, including pause, resume, terminal
board state, and reset.

~~~sh
python -m minecraft.verify runs/standard_replicates/exhibition.json runs/standard_replicates/trajectories.jsonl.gz --java path/to/java --jar path/to/server-1.21.11.jar
~~~

The MP4 is a 1080p rendering of the export. It opens in a local video player.
