# Algorithm Card: Multi-Armed Bandit (`mab`) — Teal

## Plain-Language Intuition
Treat a finite portfolio of complete policies as bandit arms, buy cheap outcome summaries tagged with which arm played each match, update arm score estimates using UCB1, and freeze the exploration/exploitation mix for the next batch.

## Mathematical Update
For arms $i \in \{1,\dots,K\}$ ($K \le 8$) with pull counts $n_i$ and sample mean payoffs $Q_i \in [0, 1]$:
- Batch update from acquired `game_summaries` (matching `arm_id`):
  $$n_i \leftarrow n_i + 1, \qquad Q_i \leftarrow Q_i + \frac{R - Q_i}{n_i}.$$
- UCB1 index ($T = \sum_j n_j$):
  $$U_i = \begin{cases} 1 + c\sqrt{\ln(T+1)} & \text{if } n_i = 0, \\ Q_i + c\sqrt{\frac{\ln(T+1)}{n_i}} & \text{if } n_i > 0. \end{cases}$$
- Frozen batch allocation $p_i$ reserves $\varepsilon$ uniform exploration probability and concentrates $1-\varepsilon$ on unpulled arms (if any) or softmax over $U_i / 0.15$.

## Representation
Frozen `MixturePolicy` (`per_match_sample=True`) over $K \le 8$ executable policies (`baseline`, `public_tactics()`, plus `greedy_kill`/`area_mobility` in Spleef and `tactical_sharp`/`solid_positional` in Chess).

## Data Tiers & Selection Policy
Explicitly exploits `game_summaries` (`0.05 s + 0.0001 s/game` — very cheap!), using up to 75% of remaining budget to ingest as many `(arm_id, score)` records as possible without buying trajectories. Falls back to `sim.simulate()` if `game_summaries` is unavailable or budget remains.

## Model Assumptions & Limitations
- Assumes arm payoffs are stationary against the fixed opponent across phases.
- No within-batch updates: the frozen arm distribution is held fixed throughout all $B$ games of the batch.
- Limited to the expressive power of its finite arm portfolio ($K \le 8$).

## Budget Allocation Rule
Up to 75% of remaining budget for `game_summaries`, committing immediately after ingesting data if any summaries matched. Remaining compute is spent sampling unpulled or top-UCB arms in `sim.simulate()`, stopping cleanly when remaining time drops below reserve plus the maximum observed rollout duration.

## Hyperparameters
- `ucb_c = 0.6`, `explore_floor = 0.12`.

## Pseudocode
```text
Purchase affordable game_summaries (arm_id, score)
For each summary with known arm_id:
    n[arm] += 1; Q[arm] += (score - Q[arm]) / n[arm]
While remaining_budget > reserve:
    Pick argmax_i UCB1(i), run sim.simulate(arm_i), update n[i], Q[i]
Compute frozen MixturePolicy probs from UCB1 + explore_floor; commit
```

## Logged Trace Fields
`arm_update` (`phase`, `from_data`, `counts`, `means`, `ucb`, `allocation`), `commit`.

## Tests
`tests/learners/test_sfp_mc_mh_mab.py`: cold-start priority for unpulled arms, exact incremental mean updates on synthetic `arm_id` summaries, exploration/exploitation shift toward superior arm, and checkpoint/restore round-trip.
