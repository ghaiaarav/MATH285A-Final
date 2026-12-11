# Dome preview

This Minecraft Java 1.21.11 preview shows the full 6-tick Practice 1 bout (Cut-off vs. Pressure) inside the dome arena, the decisive snowball impact, the learner's belief and strategy update, and the recorded random draw for Practice 2. Blue is the learner and orange is the opponent.

Use a Java world with commands enabled. Copy `math285-dome-prototype.zip` into its `datapacks` folder, then reopen the world (or run `/reload`) so Minecraft loads the prototype's separate `dome:stage` dimension. Run `/function dome:watch` and `/function dome:replay`.

- `/function dome:replay` plays all 6 ticks of Practice 1 (with live ammo counts and simultaneous movement/snowball flight), then zooms to the board for the belief update and 31.3% random draw.
- `/function dome:inspect` rebuilds the arena just before tick 6 and freezes with the cyan throw arc, gold target corners, and orange step markers visible.
- `/function dome:compare` shows what the same 31.3% random number picks before and after learning.
- `/function dome:noise` shows a second recorded seed (`730003`): an opponent playing Survival 70% of the time happens to show Cut-off once, shifting the learner toward Pressure and lowering its expected score.
- `/function dome:matrix` displays the calibrated 3x3 payoff table (`M[i,j]`) behind the expected-score calculation.
- `/function dome:top` opens the overhead view and `/function dome:board` opens the board view.
- `/function dome:hold` stops the current sequence. `/function dome:exit` returns to the original arena's spectator position.

Rebuild the pack with `python -m src.dome_prototype` from the project root.
