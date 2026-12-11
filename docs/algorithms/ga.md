# Genetic algorithm

A population explores different shared softmax weight vectors. Large differences
between parents can combine through crossover. The deployed policy begins at the
common game baseline, around which the learner initializes its first population.

Rank candidates by mean terminal score over four paired, seed-matched simulations
against the public common baseline. Keep the best population member as an elite.
Each of two parents is the highest-scoring member among three sampled without
replacement. Independently inherit each coordinate from either parent with equal
probability. Mutate each coordinate with probability 0.35 using additive normal
noise with standard deviation 1 and reflect the offspring into ([-16,16]).

```text
evaluate the deployed incumbent on the window's fixed seed panel
repeat for up to six generations:
    evaluate the current population of six
    commit each strict improvement as soon as its panel completes
    copy the elite and generate five children
    save the new population
```

All fitness uses budgeted simulation. The learner buys no market records. Cached
panel scores are local to one window. On interruption the strongest completed
policy is available for deployment, and the last complete population remains
available for future adaptation. Small panels, simulation bias, and ties can
limit selection pressure. Events capture member fitness and sample counts, elite
indices, generation, parents, mutated coordinates, child weights, and commits.
Tests exercise seeded crossover/mutation, tournament behavior, elitism, and
simulation accounting.
