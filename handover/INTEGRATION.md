# Integration notes for the phoskintime agent

phoskintime is described to this hand-over as SBML/roadrunner-based, with a SymPy
formula language, named parameters and format-2 mechanism files. **Its code was not
read while preparing this document**, so check every statement about phoskintime
against it. A neural term cannot be written as SBML.

The options below are for you and the owner to decide between. Model details are
in [SPEC.md](SPEC.md).

## Read this first: three facts that constrain every option

1. **The mechanistic model is not phoskintime's.** Both hybrids wrap the
   mechanistic right-hand side in `src/phoscrosstalk_hybrid/core/mechanisms.py`.
   Its fitted parameters, state variables and latent rates have no automatic
   counterpart in a phoskintime mechanism. Trained weights and `theta` do not
   transfer.
2. **The inputs are derived from the data being fitted.** `s_prod(t)` is built
   from the observed phosphosite matrix (kinase-site weights times the data), and
   `k_act(t)` from the observed mRNA. A fit to those same time courses is partly
   driven by them. It is not evidence of forecasting ability, and it cannot be used
   to predict a new condition without that condition's data.
3. **Nothing here is validated.** The tests show the refactor reproduces the old
   code on small synthetic inputs. No full training on real data was run.

## State mapping

| phoscrosstalk state | Size | Meaning | phoskintime concept to map to |
|---|---|---|---|
| `R` (`R_rna`) | K | latent mRNA / transcription | mRNA |
| `S` | K | protein signalling state, 0 to 1 | activated protein, if the mechanism has one |
| `A` | K | protein abundance | protein |
| `Kdyn` | M | kinase activity | kinase drive (there an input or a state) |
| `p` | N | phosphosite occupancy | phosphosite |

The vector is `[R(K), S(K), A(K), Kdyn(M), p(N)]`, length `3K + M + N`. Proteins,
kinases and sites are ordered as the loaders return them. Kinases map to proteins
through `kin_to_prot_idx` (-1 if the kinase is not a model protein).

## Option (a): a JAX/diffrax path for hybrid models only

Build `f_mech` from phoskintime's compiled model (SymPy can generate JAX code) and
add the neural term from this hand-over around it.

- **Needs from phoskintime:** state ordering; rate laws as SymPy expressions with
  stoichiometry; parameters by name with bounds, scale (log or linear) and fitted or
  fixed flags; initial conditions; observable expressions and their mapping to data
  columns; the kinase-drive input as a function of time (how `[[inputs]]` are
  interpolated); conservation laws; events or dose switches; solver tolerances.
- **Gate:** with the neural term set to zero, trajectories must match roadrunner
  within a stated tolerance, on several parameter vectors. Do this before any
  training.
- **Gains:** true hybrid models, trained jointly, with feedback from state to the
  correction (UDE).
- **Breaks:** a second simulator to keep in parity; SBML export of the fitted
  hybrid; reuse of phoskintime's fit, profiles and bundles unless they are
  adapted. Features roadrunner handles for you (events, stiffness, conserved
  moieties) must be handled again. The kept code uses Tsit5, an explicit solver,
  with a solver switch only on the UDE side.
- **Cost:** the largest of the three.

## Option (b): distil latent rates into time functions

Evaluate the learned rates on a dense grid and write them as table or spline
`[[inputs]]`. The result stays SBML-compatible and works with fit, profiles and
bundles.

- **Sound for the neural-ODE model only.** Its learned `k_hat(t)` and `s_hat(t)`
  depend on time alone (time and the two prior rates, which are functions of time),
  so tabulating them loses only interpolation accuracy. The priors are piecewise
  constant by default, so the learned rates can jump at observation times; a smooth
  spline will not reproduce those jumps.
- **Not sound for the UDE.** `g_phi(x, t)` depends on the state. Freezing it along
  the fitted trajectory drops the feedback, so perturbations, doses or knockouts
  give meaningless results.
- **Needs from phoskintime:** which of its quantities play the role of `k_act`
  (activation of the signalling state) and `s_prod` (protein synthesis), their
  units, and the `[[inputs]]` table or spline format. Without that mapping the
  distilled curves have nothing to attach to.
- **Export:** `neural_latent_rates.tsv` holds rates on observation grids only. For a
  dense grid, load the bundle and evaluate the networks on features built from the
  same prior functions.
- **Breaks:** the inputs are condition-specific; uncertainty from training is lost;
  refitting phoskintime parameters afterwards changes what the rates mean.
- **Gate:** re-simulate with the tabulated inputs and compare with the hybrid
  trajectory, under phoscrosstalk's mechanism, before moving to phoskintime's.

## Option (c): use the UDE as a diagnostic only

Train the correction, look where `g_phi` is large (by state and time), and turn
that into proposed mechanism changes which are then fitted as ordinary mechanisms.

- **Needs from phoskintime:** the same compiled-model inputs as (a) if the
  correction is to be trained against phoskintime's mechanism; nothing if you only
  read the residual outputs produced here (which then describe phoscrosstalk's
  mechanism).
- **Caveat:** `theta` and `g_phi` are trained together, starting from the middle of
  the parameter bounds rather than a mechanistic fit, so the correction is
  confounded with parameter error. A diagnostic run should freeze `theta` at a
  converged mechanistic fit and train `g_phi` alone. **That mode is not
  implemented.** Also read the regulariser quirk in SPEC.md before interpreting
  magnitudes.
- **Gains:** fitted models stay SBML and interpretable.
- **Breaks:** nothing in phoskintime. It gives hypotheses, not a predictive model.

## Comparison

| | (a) JAX path | (b) distilled inputs | (c) diagnostic |
|---|---|---|---|
| Stays SBML | no | yes | yes |
| Works with fit, profiles, bundles | needs work | yes | yes |
| Predicts perturbations | possible, unproven | no | not applicable |
| Applies to UDE / neural ODE | both | neural ODE only | UDE |
| Effort | high | low to medium | low, plus the frozen-`theta` mode |

The owner's standing rule for phoskintime is no PINNs and numerical ODE
integration. Both models integrate the ODE in every training loss, so neither is a
PINN. A neural term is still a change of model class, which is the owner's call.
