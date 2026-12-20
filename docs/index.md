# PhosCrosstalk

Two hybrid mechanistic–neural ODE models of phosphorylation dynamics, handed over to
PhosKinTime. Both start from the same mechanistic system

\[
\dot{x}(t) = f_{\text{mech}}\bigl(x(t), \theta, t;\; k_{\text{act}}(t),\, s_{\text{prod}}(t)\bigr)
\]

and differ in **where the neural network enters**.

| | Neural latent-rate ODE (`node`) | Universal differential equation (`ude`) |
|---|---|---|
| Right-hand side | \(f_{\text{mech}}(x,\theta,t;\hat k_\phi(t), \hat s_\phi(t))\) | \(f_{\text{mech}}(x,\theta,t) + g_\phi(x,t)\) |
| Network replaces or adds | replaces two forcing functions | adds a correction to every state |
| Network depends on state | no | yes |
| Mechanistic parameters | frozen, or refined jointly | fitted jointly with \(\phi\) |
| Theory | [Neural latent-rate ODE](theory/neural-ode.md) | [Universal differential equation](theory/ude.md) |

```mermaid
flowchart LR
  D[Time series and networks] --> R["Forcings k_act(t), s_prod(t)"]
  R --> F["Mechanistic ODE f_mech"]
  F --> N["node: networks replace the forcings"]
  F --> U["ude: network adds g_φ(x,t)"]
  N --> S[Differentiable solve and loss]
  U --> S
  S --> H[Hand-over to PhosKinTime]
```

!!! warning "Not validated"
    Tests show the reference implementation reproduces the earlier code on small
    synthetic inputs. No training on experimental measurements was run.

!!! note "About the name PINN"
    The model formerly called "PINN" has no physics-informed residual loss. Every
    training loss integrates the ODE, so it is a universal differential equation.
