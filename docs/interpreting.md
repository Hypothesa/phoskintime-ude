# Interpreting results

A ranking is a list of hypotheses, not a list of causes.

## Reactions that cannot be told apart

If two reactions move the same state in opposite directions, the data may only
determine their ratio. In the package's recovery test, dephosphorylation of one site
is made three times faster. Training then reports that reaction **and** its
phosphorylation, with mean factors of about 1.8 and 0.6: the ratio is 3, the split
between the two is not identified.

So read reverse pairs, and chains of reactions, together.

## Questions to ask

1. **Did the misfit fall at all?** Look at `train_relative_misfit` in `summary.json`.
2. **Does it generalise?** Use `--holdout-times`. A correction that only improves the
   training points is fitting noise.
3. **Is it stable?** Repeat with other `--seed` and `--penalty` values. Trust what
   survives.
4. **Is it biology?** Changes in \(\theta^\star\), the data or the network can all move
   the ranking.

## Using it

Propose a mechanism change for the reaction (a new regulator, saturation, a different
rate law), refit in PhosKinTime, and see whether the correction shrinks.
