# Engineering Decisions Log — Battle of the Eight

This file records delegated engineering defaults, rule clarifications, and scope decisions per `Battle_of_the_Eight_Handoff.md` (Sections 1, 4–6, 13).

## 1. Unified Player & Side Convention
- Across both Spleef and Chess, `player = 0` is always the **learner** and `player = 1` is always the **fixed benchmark opponent**.
- `side = 0` assigns `player = 0` to move first (Left/Blue in Spleef, White in Chess).
- `side = 1` assigns `player = 1` to move first (Left/Blue in Spleef, White in Chess), with `player = 0` moving second (Right/Orange in Spleef, Black in Chess).
- All training batches (`B = 1000` default) and held-out evaluations (`200` default) strictly alternate/pair `side = 0` and `side = 1` on paired seeds/openings.
- Payoff `reward(state, player)` is `{0.0, 0.5, 1.0}` for `{loss, draw, win}`.

## 2. Spleef 11×11 Rules (`src/battle8/games/spleef.py`)
- **Board:** 11×11 single-layer snow floor over void (`(0..10, 0..10)`), symmetric spawns `(2, row)` and `(8, 10 - row)` with `train` `row in {2, 3, 5, 7, 8}` and held-out `eval` `row in {1, 4, 5, 6, 9}` (paired across `side=0/1`). To prevent trivial stalemates and create rich cut-off geometry, a configurable `"pillars"` or `"channels11"` / `"solid"` layout is supported; default is `"solid_11"` with verified symmetry and non-degenerate benchmark pilot (to be confirmed in Stage B pilot).
- **Turn Structure:** Alternating turn-based (`Battle_of_the_Eight_Handoff.md` §5.2: "alternating is easiest for deterministic replays"). Each turn, the active player chooses one legal action:
  1. `move(to)`: move 1 orthogonal step onto an intact unoccupied tile; the departed tile crumbles immediately behind the player (preventing infinite 3×3 loops and making area cutoffs decisive).
  2. `break(tile)`: remove an orthogonally adjacent intact tile (cannot break own current tile; breaking the tile directly under an adjacent opponent is allowed and immediately causes that opponent to fall!).
  3. `wait`: only legal when a player has zero valid moves or breaks (stranded on a 1×1 island), causing the tile under them to collapse.
- **Termination:**
  - Player falls off removed/collapsed tile -> survivor wins (`1.0`).
  - Turn/ply limit `max_plies = 150` -> draw (`0.5`).
- **Fixed Strong Opponent (`src/battle8/opponents/spleef.py`):** Fixed 2-ply alpha-beta tactical search (`eps=0.20` seeded safe-action exploration, depth=2) scoring immediate kill/danger, reachable connected component differential (`component_size`), mobility, and board shrinkage, with frozen `policy_hash()`. Piloted separation: `0.000` (cold-start baseline), `0.125–0.250` (public single-rule tactics), `0.625` (strong learned 8-D feature policy).
- **Public Features & Common Baseline:** `action_features(state, player, action)` returns an 8-D bounded feature vector (`immediate_kill`, `opp_component_loss`, `self_component_ratio`, `distance_delta`, `self_escape_count`, `opp_escape_reduction`, `center_proximity`, `step_into_danger`). `common_baseline()` is a shared `SoftmaxFeaturePolicy` with zero weights (`w = 0`, uniform legal softmax, exposing exact `action_probs()`).

## 3. Chess Rules & Benchmark (`src/battle8/games/chess.py`, `src/battle8/opponents/chess.py`)
- Implemented via `python-chess` (MIT/GPLv3-compatible? Note: `python-chess` is GPL-3.0+; record license in README/LICENSE inventory).
- Supports castling, promotion, en passant, checkmate, stalemate, automatic threefold/fivefold repetition & 75-move/50-move draws, insufficient material, and `max_plies = 160` truncation draw.
- Public opening pools: disjoint `train` (2–4 ply balanced openings) and held-out `eval` openings; learners never see `eval` openings during `adapt()`.
- Fixed benchmark opponent: deterministic node-capped alpha-beta search with move ordering and piece-square/mobility/king-safety evaluation (plus optional Stockfish adapter if binary is explicitly supplied and pinned). Node limit gives hardware-independent tactical strength vs. wall-clock search.
- **Pilot Calibration (`opponent_nodes = 15`):** A development-only probe across `nodes in {12, 15, 18, 25, 35, 50, 100, 150}` showed that `nodes >= 50` caused complete saturation (`0.000` across baseline and public tactics; `0.000` across all 8 learners in `smoke_all8`). Setting `opponent_nodes = 15` (`max_plies = 160`) achieves clear separation (`0.212` baseline, `0.287–0.338` public tactics, `0.537` strong feature probe) at ~95 ms/game single-core (~20 ms/game across 10 match workers). Frozen before running pilot/main experiments.

## 4. Data Market & Budget Enforcement (`src/battle8/data_market.py`, `src/battle8/budget.py`)
- **Virtual Cost + Active Wall-Clock Accounting (No Double Charging):**
  - Purchasing data tiers adds `virtual_cost = price_multiplier * (base_cost + per_record_cost * count)` to `charged_data_seconds` *without sleeping*.
  - Real computation (processing purchased records, running hypothetical `simulate()` rollouts, updating policy weights/distributions) consumes monotonic `time.perf_counter()` elapsed `active_seconds`.
  - Total effective consumption: `effective_seconds = active_seconds + charged_data_seconds`.
  - Before any purchase, simulation batch, or optimization step, `BudgetLedger.check(additional_virtual_cost=0.0)` raises `BudgetExhausted` if `effective_seconds + additional_virtual_cost > budget_seconds`.
- **Hard Isolation / Timeout:**
  - In `runner.py`, adaptation runs in a worker process (`multiprocessing` spawn/context) with a hard wall timeout (`remaining_wall_allowance + grace_seconds`). If cooperative budget checks miss a long step, the runner terminates the worker and falls back to the last valid atomic `committed` checkpoint on disk (or previous phase policy `h_k` if none was committed).
- **Work-Budget Mode (Optional Complement):**
  - Config flag `work_budget_mode: true` enforces deterministic work units (records read + simulated plies + optimizer steps) instead of physical wall clock for exact cross-machine reproducibility; runs in this mode are explicitly tagged `budget_mode="work"` in `manifest.json` and `updates.csv`.
- **Data Tiers:**
  - `batch_summary` (`0.02 s`): W/D/L, mean score, mean/std turns, side breakdown.
  - `game_summaries` (`0.05 s + 0.0001 s/game`): per-game `match_id`, `side`, `score`, `turns`, `terminal_reason`, `opening_id`, public terminal features.
  - `action_summaries` (`0.08 s + 0.0003 s/game`): public action-type frequencies & feature aggregates per game (no raw move sequence).
  - `full_trajectories` (`0.05 s + 0.004 s/game`): full initial state, move-by-move actions, action probabilities (if stored), and terminal score.
  - Re-requesting already-purchased `(tier, match_id)` returns cached data at `0.0` virtual retrieval cost while still charging active CPU time. Selection predicates cannot inspect unpurchased fields.

## 5. Common Cold-Start Policy & Phase 0
- Every learner begins Phase 0 with the exact same `game.common_baseline()` (`SoftmaxFeaturePolicy(weights=0)`, identical `policy_hash()`).
- Private learner state starts empty at Phase 0. No learner receives opponent parameters, opponent RNG, or evaluation seeds.
- Within a batch of `B` games, the deployed policy is frozen and its `policy_hash()` is verified before and after the batch.

## 6. Reproducible Parallelism & Trajectory Archival (`src/battle8/runner.py`, `evaluate.py`)
- **Uncontended Adaptation vs. Parallel Frozen Gameplay:** Because frozen batch gameplay (`B` games) and held-out evaluation (`eval_games`) use deterministic per-match seeds and are not inside the learner adaptation budget window, `runner.py` parallelizes frozen match execution across `match_workers` (default up to 8–10 cores) when `n >= 16`. During every `Learner.adapt()` window, no match-pool tasks run, ensuring uncontended single-process CPU timing across all eight learners.
- **Trajectory Disk Archival:** During training batches, `DataMarket` always receives 100% of `B` match trajectories in memory. On disk, `trajectories.jsonl.gz` archives all matches when `n <= 20` (for full smoke/unit verification) and up to `save_eval_trajectories = 16` / `save_train_trajectories = 16` representative matches per unit on larger runs (prioritizing win/draw/loss diversity and balanced sides), while logging 100% of matches in `matches.csv`.

## 7. Reduced standard-condition comparison

- The existing `smoke_all8` run was a single-replicate integration check. Chess scores were zero at all checkpoints for all eight learners under its 150-node benchmark.
- Before the repeated run, the common chess policy and three public tactics each played eight games per cap on training openings, with both colors for every opening and seeds starting at 84100. All four policies lost all games at both 150 and 60 nodes. At 35 nodes, `greedy_material` and `center_tempo` each recorded two draws and six losses. The common start and `king_safety_solid` still lost every game. The 35-node cap was then fixed for `standard_replicates`. The larger study configs retain their original settings.
- Run `standard_replicates` uses both games, eight learners, three replicates, two updates, eight paired-side training games per update, and eight held-out games per checkpoint. This keeps the 5-second wall-clock window and standard information prices while reducing the training horizon and match counts. Only one time and price combination is measured. Its full batch of trajectories costs 0.082 seconds under the standard schedule.
- Worker isolation uses Python spawn. In the restricted Windows environment, opening a named pipe returned WinError 5. The benchmark and isolation tests ran with approval outside that sandbox using the same worker implementation.
- The runner checks candidate commits cooperatively and allows grace before a hard worker stop. It logs effective time and timeout status. Its current match loop does not enforce the `max_move_ms` field from older configs. The chess benchmark retains its deterministic node cap.
- The report generator uses summary rows checked against raw games. Exploratory paired change intervals resample final-minus-initial differences at the replicate level. The run provides no evidence for effects of changing time or price.
- The first three-replicate attempt saw edits to the runner and learner files while new adaptation processes were being spawned. Its artifacts are preserved under `runs/_diagnostic_source_changed`. The reported run started from a fixed copy of the engine, schemas, and configuration. Its eight-game groups are below the threshold of 16 for parallel match play. Adaptation remains sequential, with BLAS and OpenMP thread limits set to 1.
