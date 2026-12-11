# Algorithm Card: Stochastic Fictitious Play (`sfp`) — Blue

## Plain-Language Intuition
Observe how often the opponent behaves like each known tactical archetype, maintain a smoothed belief rather than overreacting to small samples, and play a probabilistic best response against that belief.

## Mathematical Update
For finite opponent archetype set $j \in \{1,\dots,K_O\}$ and response library $i \in \{1,\dots,K_R\}$:
1. Smooth empirical belief from acquired summaries:
   $$b_j = \frac{n_j + \alpha_j}{\sum_{m=1}^{K_O}(n_m + \alpha_m)}, \quad \alpha_j = \frac{\text{prior\_strength}}{K_O}.$$
2. Maintain empirical payoff estimates $A_{ij} = \frac{S_{ij}}{N_{ij}}$ via budgeted simulations against public opponent archetypes.
3. Expected response payoff $u_i = \sum_j A_{ij} b_j$ and smoothed stochastic best response:
   $$p^{\text{BR}}_i = \frac{\exp((u_i - \max_k u_k)/\tau)}{\sum_k \exp((u_k - \max_m u_m)/\tau)}, \quad p^{\text{new}} = (1-\gamma)p^{\text{old}} + \gamma p^{\text{BR}}.$$

## Representation
Frozen `MixturePolicy` over a finite library of executable policies (`baseline`, `public_tactics()`, plus game-appropriate parameterized feature policies: `tactical_hunter` and `area_denier` in Spleef; `tactical_sharp` and `solid_positional` in Chess), sampled once per match (`per_match_sample=True`).

## Data Tiers & Selection Policy
Purchases up to 45% of remaining budget in `action_summaries` (randomly subsampled if needed to fit the budget), falling back to `batch_summary` when `action_summaries` is unaffordable or disabled.

## Model Assumptions & Limitations
- Infers opponent archetype counts from public action-type frequencies (`break`/`capture`, `move`/`quiet`) and terminal features; does not observe hidden opponent search weights or internal RNG.
- Payoff matrix $A_{ij}$ is estimated against public opponent archetypes rather than the hidden true benchmark, creating model-mismatch bias if the benchmark acts unlike any single public archetype.

## Budget Allocation Rule
Reserves at least 8% of budget (`>= 0.04 s`) plus the maximum observed `sim.simulate()` duration for clean stopping, committing an initial mixture right after belief update and every 2 rollouts thereafter.

## Hyperparameters
- `tau = 0.25` (best-response softmax temperature)
- `prior_strength = 4.0` (Dirichlet pseudocount total)
- `blend = 0.7` (smoothing weight toward new best response)

## Pseudocode
```text
Purchase affordable action_summaries -> infer soft opponent archetype counts dn
Update belief b <- (n + dn + alpha) / sum(n + dn + alpha)
While remaining_budget > reserve:
    Pick archetype j (ordered by b_j) and response i
    Run budgeted rollouts -> update S[i,j], N[i,j]
    Recompute u = (S/N) @ b, softmax BR, blend p, commit MixturePolicy
```

## Logged Trace Fields
`belief_update` (`phase`, `summaries_used`, `belief`), `rollout_result` (`arm`, `opp_archetype`, `n`, `mean_score`), `commit` (`policy_hash`, `optimizer_steps`).

## Tests
`tests/learners/test_sfp_mc_mh_mab.py`: probability normalization, belief shift under simulated aggressive vs defensive action summaries, checkpoint/restore round-trip, and full `adapt()` under tight budget.
