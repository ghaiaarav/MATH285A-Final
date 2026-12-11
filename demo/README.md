    q# Minecraft Java 1.21.11 demo

The blue and orange agents use the Python simulator's decisions. The snow blocks, movement, falls, and final result show the same state in a Minecraft Java world.

## Single-player replay

1. Launch Minecraft **Java Edition 1.21.11**. Create a new creative world with commands enabled. A superflat world works well.
2. In the save's `datapacks` directory, place `math285-replay.zip` as a ZIP. Create the directory if needed. On a default Windows install the save is inside `%APPDATA%\.minecraft\saves`.
3. Reopen the world or run `/reload`. Run `/function math285:watch`, then `/function math285:replay`.

The match resets when replay starts. The action bar shows each agent's current action and snowballs in parentheses. The defaults replay three practice bouts and the final. To generate a new replay, run `python -m src.minecraft_demo pack --seed 730000 --budget 3 --opponent strong_pressure` from the project root. `--opponent adaptive` lets both agents learn.

The bundled replay passed Minecraft Java 1.21.11's GameTest check. It ran the practice series and final, then verified all 49 floor cells and both agent positions against the Python trace. To repeat it, run `python -m tests.verify_minecraft --java PATH_TO_JAVA --jar PATH_TO_SERVER_JAR`.

## Live demo

Use a local Java 21 runtime and Mojang's [1.21.11 server JAR](https://www.minecraft.net/en-us/article/minecraft-java-edition-1-21-11). Create a dedicated demo server folder and, after accepting the [Minecraft EULA](https://www.minecraft.net/eula), put a line `eula=true` in its `eula.txt` file.

```powershell
python -m src.minecraft_demo live --java 'C:\path\to\java.exe' --jar 'C:\path\to\server.jar' --server-dir 'tmp\minecraft\server'
```

Join `127.0.0.1:25581` from Minecraft's Multiplayer screen and press Enter in the terminal to start the practice series. The final board is checked against the saved trace. Press Enter again to stop the local server. Choose a different seed, opponent, or budget using the same options as the replay. Add `--headless` to run the series and check the board directly on a local server without a client.
