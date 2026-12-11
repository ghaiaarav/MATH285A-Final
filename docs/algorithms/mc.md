# Algorithm Card: Monte Carlo Search (`mc`) — Purple

## Plain-Language Intuition
Sample candidate strategy parameter vectors around the current best policy, allocate more simulated games to promising candidates via successive halving, and verify the finalist with fresh rollouts before adopting it.

## Mathematical Update
For each candidate $h_i$ evaluated over $m_i$ independent paired-side simulated matches:
$$\hat{f}(h_i) = \frac{1}{m_i} \sum_{j=1}^{m_i} R_{ij}, \quad \widehat{\mathrm{SE}}(h_i) = \frac{s_i}{\sqrt{m_i}}.$$
Candidates are pruned via successive halving (retaining top $\lceil |\mathcal{C}|/2 \rceil$ candidates and doubling $m_i$ each round). Final comparison between the surviving candidate and current incumbent uses fresh independent validation rollouts to reduce winner's-curse selection bias.

## Representation
`SoftmaxFeaturePolicy(weights, tau=0.5)` over `game.action_features(state, player, action)` ($d = 8$ for Spleef).

## Data Tiers & Selection Policy
Purchases only `batch_summary` (`0.02 s`, when `< 20%` of remaining budget) to gauge empirical win rate and select an explicit public surrogate opponent (`cutoff` if struggling, else `pressure`). Spends almost its entire budget on internal simulation.

## Model Assumptions & Limitations
- Surrogate opponent (`cutoff`/`pressure`) may differ from the true benchmark, so simulated payoff $\hat{f}(h_i)$ is a proxy objective rather than ground truth.
- Local Gaussian perturbations with finite budget explore only a local neighborhood of the incumbent.

## Budget Allocation Rule
Minimal data purchase (`batch_summary`), followed by successive halving rounds (`m = 2, 4, 6`) tracking measured per-call simulation cost so rounds halt cleanly before hitting the 15% reserve (ranking evaluated candidates even if interrupted mid-round), then fresh confirmation rollouts (`n = 2` or `4` depending on remaining time).

## Hyperparameters
- `n_candidates = 10`, `sigma = 0.9 / sqrt(phase)`, `tau = 0.5`.

## Pseudocode
```text
Optionally buy batch_summary -> choose public surrogate opponent
Sample N candidate weight vectors around incumbent
While |active| > 1 and budget > reserve:
    Simulate m rollouts per active candidate -> log mean_score and SE
    Keep top half, double m, commit best candidate atomically
Run fresh paired validation rollouts vs incumbent; commit winner
```

## Logged Trace Fields
`rollout_result` (`round`, `candidate_id`, `n_total`, `mean_score`, `se`), `commit` (`policy_hash`, `optimizer_steps`).

## Tests
`tests/learners/test_sfp_mc_mh_mab.py`: seeded rollout reproducibility, selection of superior candidate on deterministic proxy, checkpoint/restore round-trip, and budget timeout safety.
