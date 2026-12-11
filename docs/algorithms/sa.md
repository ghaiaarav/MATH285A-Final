# Simulated annealing

A local search walks through shared softmax action-feature weights. It sometimes
accepts a weaker candidate, which lets the search move through a low-scoring
region before cooling. The deployed artifact starts at the game's common policy.

At each window, use a fresh seed for a fixed panel of four simulated games
arranged in color or side pairs. Score the incumbent, then propose
`w' = reflect(w + ε)` with independent Gaussian noise `εᵢ ∼ N(0, 0.8²)`.
Reflection into `[-16, 16]` preserves symmetry
because the wrapped normal density is even. Accept with
`min(1, exp((f(w') - f(w))/T))`. The current search point can continue across
phases, and the best evaluated policy stays deployed. Start each update at
temperature 0.25, multiply by 0.90 per proposal, floor at 0.015.

```text
evaluate deployed and current points on the seed panel
while the budget and 24-proposal cap permit:
    propose, evaluate, and accept or reject
    atomically commit the best evaluated policy
    save the current point and cool
```

The learner spends the window on simulation and buys no market records.
The public common baseline serves as the opponent model. Scores can be noisy,
and a fixed panel can be overfit within a window. A previously deployed score
is re-estimated on the new panel. Simulated score is a proxy for benchmark
performance. The trace records proposal coordinates, current and proposed
scores, temperature, acceptance probability, seed, sample count, the actual
accept/reject decision, and commits. Tests cover folding, acceptance, cooling,
timeout fallback, and checkpoint restore.
