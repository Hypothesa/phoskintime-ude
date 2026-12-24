# Method

## The corrected model

PhosKinTime's model is a reaction network \(\dot x = N\,v(x,t;\theta)\), with
stoichiometric matrix \(N\). Its parameters are fitted: \(\theta=\theta^\star\). For a
chosen set of reactions \(\mathcal R\),

\[
\dot x = \sum_{r\notin\mathcal R} N_{\cdot r}\, v_r(x,t;\theta^\star)
       + \sum_{r\in\mathcal R} N_{\cdot r}\, v_r(x,t;\theta^\star)\, e^{g_r(x,t)},
\]

\[
g(x,t) = b\,\tanh\Bigl(\mathrm{MLP}_\phi\bigl([x/s,\; t/T]\bigr)\Bigr),
\]

where \(s\) holds the largest value of each state along the fitted trajectory, \(T\)
is the last measurement time and \(b\) is the bound (default 3, so a rate changes by
at most a factor \(e^3\approx 20\)).

Why on the rates and not on \(\dot x\):

- the stoichiometry is kept, so conserved totals stay conserved;
- a rate cannot change sign;
- a correction belongs to a named reaction, not to a state.

The last layer of the network starts at zero, so before training the model is exactly
the fitted one.

## Loss

With predictions \(\hat y_i\), measurements \(y_i\) and PEtab noise values
\(\sigma_i\) over the training set, the **misfit** of the normal case is
\(M = \sum_i (y_i-\hat y_i)^2 / 2\sigma_i^2\) (Laplace: \(\sum_i |y_i-\hat y_i|/\sigma_i\)).

\[
\mathcal L(\phi) = \frac{M(\phi)}{M(0)} \;+\; \lambda\;\overline{g^2}
\]

Dividing by the fitted model's misfit \(M(0)\) makes \(\lambda\) independent of how the
noise values are scaled: PhosKinTime's export folds its objective weights into
\(\sigma\). \(\lambda\) (default 0.1) is the share of the original misfit that an RMS
log-multiplier of one costs.

## Numerics

The SBML model is translated to JAX by
[sbmlode](https://github.com/matthiaskoenig/sbmlode) and integrated with Diffrax
(`kvaerno3`, implicit, by default). Gradients are taken through the solve with
recursive checkpointing. Training is Adam with gradient clipping; the weights with the
lowest loss are kept.

To translate, three things are added to the SBML model in memory: a multiplier on each
rate law, the PEtab observables and noise formulas as assigned values, and, for the
mRNA reference event PhosKinTime writes, a replay of the stored value after the solve.
A PEtab parameter that a formula names but the SBML does not define, such as the
estimated noise `sigma_<modality>` of a `log_fc_gaussian` run, is added as a constant
with its fitted `nominalValue`: like every other fitted parameter, it does not move.
