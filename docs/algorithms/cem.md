# Cross-entropy method

This learner adapts a probability distribution that generates shared softmax
feature weights. It starts with the game baseline and centers a diagonal Gaussian
over latent coordinates near that policy. A candidate with latent coordinates
`z` deploys weights `w = 16 tanh(z / 16)`.

Draw eight vectors per round. Estimate each candidate's mean score in four paired
rollouts against the public common baseline, using the same seed panel throughout
the window. Select the top quarter (at least two). Calculate elite first and
second raw moments. Blend each moment toward the elite estimate by `α = 0.6`,
then recover variance with a floor of 0.04. The initial standard deviation is 1.

```text
evaluate the deployed incumbent on the fixed seed panel
for up to six rounds within budget:
    sample and evaluate latent vectors
    commit strict improvements after complete panels
    after a full round, update and save elite moments
```

The learner buys no market records. Incumbent scores are re-estimated in every
window. A partial round can improve the deployed policy. Only complete rounds
update the distribution. The Gaussian models each dimension independently, and
model bias and small-panel ties can weaken distribution updates. Candidate events
include latent vectors, fitness, sample counts and seeds. Elite events contain
sample indices, threshold, mean, and variance. Tests check elite moments, the
variance floor, budgeted simulation, and checkpoint persistence.
