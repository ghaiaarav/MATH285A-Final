# Stochastic policy gradient

The learner uses terminal payoffs to estimate how a small change in its frozen
stochastic policy would change expected reward. It deploys the shared baseline
at phase zero and uses the same softmax feature encoder in every phase.

For legal action features `φ(s,a)` and temperature `τ`, the analytic
score function is
`grad log π(a|s) = (φ(s,a) - Σb π(b|s) φ(s,b)) / τ`.
Multiply its sum over learner turns by terminal score minus the fixed
action-independent baseline 0.5. Average over complete processed matches.
Cap the gradient's Euclidean norm at 4, and use step size 0.08 for one update
on the sampled batch. This is stochastic gradient ascent on payoff.

```text
randomly order available training IDs without reading their outcomes
buy up to 32 complete trajectories using up to 30% of remaining budget
replay and verify logged learner probabilities under the deployed policy
aggregate complete trajectory gradients while time permits
commit one softmax update
```

The learner uses only paid full trajectories from the current batch and performs
no simulations. The prior remains deployed when the information tier is disabled
or too expensive. The learner preserves its updated weights across windows and
never repeats optimization on the same purchased data. Variable-length games
produce variable-size score sums, and terminal credit assignment can have high
variance. Gradients remain exact for the implemented softmax likelihood and
sampled action features. The trace includes behavior hash, mean observed return,
trajectory and decision counts, gradient vector and norm, delta, purchases,
and commit. Tests compare against numerical derivatives, check normalization and
the single-legal-action case, and verify a paid on-policy update.
