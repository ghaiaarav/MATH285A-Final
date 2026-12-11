# Algorithm Card: Metropolis-Hastings (`mh`) — Magenta

## Plain-Language Intuition
Run a fixed-temperature Markov chain over strategy parameters that favors higher-scoring policies while occasionally accepting sideways or slightly worse moves, then deploy an ensemble of post-burn-in chain samples.

## Mathematical Update
Within a single adaptation epoch, fix an opponent surrogate and common rollout seed bank `epoch_seed` so the estimated score $\hat{f}(w)$ is deterministic and cached, yielding a well-defined stationary target:
$$p(w) \propto \exp(\beta \hat{f}(w))\, p_0(w), \quad \log p_0(w) = -\frac{1}{2\sigma_0^2}\|w\|_2^2.$$
Propose $w' \sim \mathcal{N}(w, \sigma_{\text{prop}}^2 I)$ (symmetric proposal, $q(w'|w) = q(w|w')$). Accept with log probability:
$$\log \alpha(w, w') = \min\big(0,\, \beta(\hat{f}(w') - \hat{f}(w)) + \log p_0(w') - \log p_0(w)\big).$$
Unlike Simulated Annealing (`sa`), $\beta$ remains constant within the epoch rather than cooling to infinity.

## Representation
Chain operates over `SoftmaxFeaturePolicy` weight vectors ($w \in [-6, 6]^d$); the deployed policy is a uniform `MixturePolicy` over the last $\le 6$ post-burn-in chain samples (`per_match_sample=True`).

## Data Tiers & Selection Policy
Purchases up to 25 `action_summaries` (if $\le 25\%$ of remaining budget) to pick the closest public opponent surrogate, or falls back to `batch_summary`.

## Model Assumptions & Limitations
- Freezing rollout seeds makes the chain target deterministic for that epoch, avoiding the pseudo-marginal mixing pitfalls of naive reward resampling, at the cost of common-seed approximation error.
- Short adaptation windows (`1s`–`5s`) allow only short chains; post-burn-in samples are approximate and need not have converged to the stationary distribution.

## Budget Allocation Rule
Small summary acquisition up front, then continuous MH proposals (`eval_n = 2` when budget $\le 1.5\text{ s}$, `4` otherwise, fixed throughout the epoch) tracking measured evaluation duration so the chain halts cleanly before hitting the 8% safety reserve and commits its post-burn-in `MixturePolicy`.

## Hyperparameters
- `beta = 8.0`, `prior_sigma = 2.5`, `proposal_sigma = 0.65`, `tau = 0.5`, `burn_in = 3`.

## Pseudocode
```text
Buy small action_summaries -> pick frozen surrogate opponent & epoch_seed
Initialize cache f_hat(w) using common rollout seeds
For step = 1, 2, ... while budget remains:
    Propose w' = clip(w + N(0, proposal_sigma^2 I), -6, 6)
    Compute log_ratio = beta*(f_hat(w') - f_hat(w)) + log_p0(w') - log_p0(w)
    Accept with probability min(1, exp(log_ratio))
    If step > burn_in: record post-burn-in sample
Deploy uniform MixturePolicy over recent post-burn-in samples
```

## Logged Trace Fields
`accept` / `reject` (`step`, `log_ratio`, `f_hat`, `accept_rate`), `chain_sample` (`sample_idx`, `f_hat`), `commit`.

## Tests
`tests/learners/test_sfp_mc_mh_mab.py`: stationary distribution test on a known 2-state discrete target, log-ratio acceptance correctness, cache determinism, and budget enforcement.
