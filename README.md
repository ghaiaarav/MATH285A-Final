# Battle of the Eight

Battle of the Eight compares eight stochastic learning systems in 11×11 Spleef
and chess. Each system starts with the same policy for its game. It plays
frozen batches against a fixed benchmark, then spends a bounded adaptation
window on data purchases, simulated games, or optimization. Held-out matches
measure the resulting policy. A win scores 1, a draw 0.5, and a loss 0.

## Reproduce the experiment

From the repository root, use Python 3.11 or later and an editable install so
the command can locate the repository's schemas.

```sh
python -m pip install -e ".[dev,media]"
python -m pytest -q
python -m battle8 status
python -m battle8 run --config configs/standard_replicates.yaml --run-id standard_replicates
python -m battle8 analyze --run runs/standard_replicates
python -m battle8 export --run runs/standard_replicates
```

Use a new run ID to collect a fresh wall-clock result. The `configs/standard_replicates.yaml`
configuration uses three replicates, two updates, eight paired-side training
games per batch, and eight held-out games per checkpoint per replicate. Its
5-second window uses standard retrieval prices. The larger design in
`configs/main.yaml` uses different chess benchmark settings and expands the
training horizon, sample sizes, and time/price grid. The single-replicate
`configs/smoke.yaml` checks the pipeline.

Run manifests record the full configuration, benchmark and baseline hashes,
hardware, and completed phases. Analysis recomputes the summary from raw held-out
match rows. Note that the wall-clock protocol can produce different update counts
under different machine loads; set `OPENBLAS_NUM_THREADS=1` and
`OMP_NUM_THREADS=1` to keep BLAS/OpenMP single-threaded during adaptation.

For the recorded Windows dependency versions, add
`-c configs/reference-constraints.txt` to the install command. This constrains
the direct packages and the chess rules engine. It leaves platform-specific
transitive packages to pip.

- [Algorithm cards](docs/algorithms/) and [engineering decisions](DECISIONS.md)
- [Minecraft setup and controls](minecraft/README.md) and [exhibition guide](docs/minecraft_exhibition.md)
- [Chess rules library and GPL-3.0-or-later terms](https://github.com/niklasf/python-chess)

## Earlier MATH 285A project

The original experiment below uses a separate simulator and result set.

How much does it help to adapt to an opponent after only a few bouts? This project uses a small Spleef-inspired simulator, three reactive tactics, and a finite practice budget. The first arena favored Survival. The revised channels arena supported testing a fixed mix, a gradual learner, and a learner that counters only the last observed tactic. An optional Minecraft Java demo displays the simulation.

## Run

Use Python 3.11+ and install the packages for the learning experiment and report. The arena and matchup calculator use the standard library.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python -m src.matchups --layout channels --cutoff-connectivity --replicates 320 --seed 410000 --output results/calibration
python -m src.matchups --layout channels --cutoff-connectivity --replicates 320 --seed 510000 --output results/holdout
python -m src.tournament --trials 500 --seed 730000
python -m src.report
```

The matchup command writes `bouts.csv`, `matchups.csv`, `matchups.json`, `matchups.svg`, and `representative_traces.json` in each output directory. The row tactic plays once on each side for each seed. The second self-play game uses seed offset 1,000,000. The reversed off-diagonal cells share the same games, with scores reversed. The tournament writes the raw final bouts, summary statistics, and example practice histories under `results/tournament/`.

The [Minecraft instructions](demo/README.md) cover generating the data pack replay and running the local live demo.

## Exact arena rules

- A 7×7 board starts from a fixed layout. The original layout was completely solid. The revised channels layout has gaps in columns 2 and 4 with passages on rows 2 and 4, using zero-based coordinates. Spawn positions are at columns 1 and 5, with three possible starting rows. The revised maps put the spawn positions opposite each other under a 180° turn. A bout has at most 40 simultaneous ticks.
- Each agent chooses one action from the same legal list: move one orthogonal step to a currently solid tile, shovel an orthogonally adjacent solid tile, throw a snowball at a solid tile at **Manhattan distance 2–4**, or wait. Throws require at least one snowball. There is **no line-of-sight restriction**; terrain is a floor, not a projectile barrier.
- A successful shovel earns one snowball, up to capacity 2. A throw consumes one. Both actions remove the target tile. Both choices are checked against the **pre-tick** state. An illegal action becomes wait and is recorded.
- Remove both targeted tiles first, then apply both moves. Agents attempting to move to the same destination both stay in place; position swaps are allowed. Any agent occupying a removed tile falls, including an agent whose attempted move bounced. One fall gives the survivor a win; simultaneous falls and the 40-tick limit are draws.
- A trace contains the seed, starting board, tactic IDs, every requested/applied action, removals, positions, inventories, and terminal reason. Re-running the same seed and policies reproduces the trace and outcome.

These mechanics are deliberately discrete and simplified; they are not a faithful Hypixel or Minecraft Spleef ruleset.

## Tactics

Each tactic reads the current board and selects a legal action each tick. The tactic ID is chosen before a bout. Random tie breaks are seeded.

- **Pressure:** shovel or throw directly at the opponent's occupied tile when possible; otherwise gain ammunition or close distance.
- **Cut-off:** the original policy removes a neighboring escape tile. With `--cutoff-connectivity` it first looks for a legal removal that separates a region from the opponent, preferring the removal that costs the opponent the most reachable ground. If there is no cut it can take a direct shot, remove a nearby exit, gain ammunition, or approach.
- **Survival:** preserve connected ground, maintain separation, and use a snowball against the occupied tile when an opponent comes within distance 3.

These are intentionally simple policies. In particular, Survival often cycles between safe tiles. Cut-off has little to isolate on a fully solid board.

## Original arena

Scores are from the row tactic's perspective: +1 win, 0 draw, −1 loss. The entries are simulated outcomes, not a hard-coded payoff table. `W/D/L` gives raw game counts.

| Row vs column | Pressure | Cut-off | Survival |
|---|---:|---:|---:|
| Pressure | +0.000 (0/160/0) | +1.000 (160/0/0) | −1.000 (0/0/160) |
| Cut-off | −1.000 (0/0/160) | −0.019 (52/53/55) | −0.787 (16/2/142) |
| Survival | +1.000 (160/0/0) | +0.787 (142/2/16) | +0.000 (0/160/0) |

The CSV includes raw counts, sample standard deviation, paired-seed standard error, draw rate, side-specific means, and a conservative distribution-free 95% Hoeffding interval for each paired-seed mean. The original results used 80 seeds per ordered pair and side. Rerun with `python -m src.matchups --replicates 80 --seed 2852026 --output results/original-rerun`. The heatmap is written to `results/matchups.svg`.

Survival beats both other tactics and draws against itself in every sampled bout. Pressure beats Cut-off every time, but all Pressure mirror matches end in simultaneous falls. All Survival mirror matches time out. For example, in the saved Pressure-versus-Survival trace at seed 2852026, Pressure shoots the opponent's old tile on tick 2 as Survival moves away. Survival shoots Pressure's tile on tick 7. Against Cut-off, Pressure's direct tick-2 shot beats Cut-off's attack on an empty neighboring tile.

## Revised arena and practice experiment

Two layouts were piloted with 24 paired seeds per cell, each with the original and revised Cut-off. The channels layout with revised Cut-off was selected because different opponents favored different responses. The bridge layout with the original policy was also checked on a separate sample. The channels holdout mean payoff for Pressure against Cut-off was +0.758, Survival against Pressure +0.722, and Cut-off against Survival +0.103. The last edge has the most uncertainty and draws were common.

The fixed mix is a pair of minimax strategies estimated from the three-tactic calibration table. The gradual learner updates beliefs using observed opponent tactic IDs and draws its next tactic from a softmax of expected scores. The latest-only method responds to a single observed ID. At zero practice bouts all three use the same baseline mix for their role. For known evaluator-side fixed mixes, the exact history calculation sums over every possible practice history and scores it using the holdout table.

The exact calculation at three practice bouts gave gradual-learning gains of about +0.353 against 70% Pressure, +0.234 against 70% Cut-off, and −0.013 against 70% Survival. In 500 paired final-bout trials, the corresponding estimated gains were +0.360, +0.222, and −0.002. The exact history averages are conditional on measured payoffs. The final-bout intervals describe simulation noise conditional on the calibrated policies.
