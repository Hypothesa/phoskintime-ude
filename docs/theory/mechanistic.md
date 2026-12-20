# Mechanistic model

Source: `core/mechanisms.py::make_rhs`. Throughout, \(\varepsilon=10^{-8}\),
\(\sigma\) is the logistic function and

\[
[z]_+ = \tfrac12\Bigl(z+\sqrt{z^2+10^{-12}}\Bigr) - \tfrac12 10^{-6},
\qquad
\nu(X)_i = \sqrt{\Bigl(\sum_j |X_{ij}|\Bigr)^2+\varepsilon^2}.
\]

## Inputs

| Symbol | Shape | Meaning |
|---|---|---|
| \(C_g, C_l\) | \(N\times N\) | inter- and intra-protein site coupling |
| \(W\) | \(N\times M\) | kinase–site weights (`K_site_kin`) |
| \(B\) | \(M\times N\) | substrate feedback (code name `R`) |
| \(L_\alpha\) | \(M\times M\) | kinase-graph Laplacian |
| \(\pi(n)\), \(\rho(m)\) | | protein of site \(n\), protein of kinase \(m\) |
| \(r\in\{0,1\}^K\), \(r^K\in\{0,1\}^M\) | | receptor masks |

## Shared quantities

\[
\begin{aligned}
u(t) &= \sigma(t/0.1) &&\text{receptor stimulus}\\
q &= \frac{[p]_+}{1+[p]_+} &&\text{bounded occupancy}\\
c &= \tanh\!\Bigl(\beta_g\,\frac{C_g q}{\nu(C_g)} + \beta_l\,\frac{C_l q}{\nu(C_l)}\Bigr) &&\text{crosstalk}\\
\bar q_i &= \frac{\sum_{\pi(n)=i} q_n}{\sqrt{n_i^2+\varepsilon^2}},\quad
\bar c_i = \frac{\sum_{\pi(n)=i} c_n}{\sqrt{n_i^2+\varepsilon^2}} &&\text{per protein}\\
h &= \gamma_{Sp}\,\bar q + \bar c + r\,u(t)
\end{aligned}
\]

where \(n_i\) is the number of sites of protein \(i\). Write
\(k=[k_{\text{act}}(t)]_+\) and \(s=[s_{\text{prod}}(t)]_+\).

## Equations

### mRNA

\[
\dot R = \varrho\,\bigl(e^{\lambda\tanh h} - R\bigr),\qquad
\varrho=\sqrt{[k_{\text{deact}}]_+[d_{\text{deg}}]_+ + \varepsilon},
\]

\[
\lambda=\max\!\Bigl(\tfrac12\log\frac{\max_i k^+_i+\varepsilon}{\min_i k^+_i+\varepsilon},\;
\frac{g}{1+g}\Bigr),
\]

\[
k^+=[k]_++\varepsilon,\qquad
g=\sqrt{\tfrac13(\gamma_{Sp}^2+\gamma_{AS}^2+\gamma_{Kn}^2)+\varepsilon}.
\]

### Signalling state and abundance

\[
\dot S = k\,\sigma(h)\,(1-S) - k_{\text{deact}}S,
\qquad
\dot A = \Bigl[s\,\bigl(1+\tfrac12\tanh(\gamma_{AS}(S-\tfrac12))\bigr)\Bigr]_+ - d_{\text{deg}}A.
\]

### Kinase activity

\[
U_m = \frac{(B q)_m}{\nu(B)_m} - \gamma_{Kn}\frac{(L_\alpha K^{\text{dyn}})_m}{\nu(L_\alpha)_m}
      + \gamma_{AS}\,S_{\rho(m)} + r^K_m u(t),
\]

\[
\dot K^{\text{dyn}}_m = \kappa^{+}_m\bigl(b_m + (1-b_m)\,\sigma(U_m)\bigr)\bigl(1-K^{\text{dyn}}_m\bigr)
 - \kappa^{-}_m K^{\text{dyn}}_m .
\]

The \(S_{\rho(m)}\) term is zero for a kinase that is not a model protein. The basal
floor \(b\) depends on the parameters and the network support:

\[
e=\frac{\kappa^+}{\kappa^++\kappa^-+\varepsilon},\quad
b_{\min}=\max\bigl(10^{-6},\tfrac14 Q_{0.1}(e)\bigr),\quad
b_{\max}=\min\bigl(\max(b_{\min}+\varepsilon,\tfrac34 Q_{0.9}(e)),\,0.95\bigr),
\]

\[
\omega_m=\sum_n|W_{nm}|+\sum_n|B_{mn}|,\qquad
\bar\omega_r=\frac1M\sum_m r^K_m\,\omega_m \;\;(\text{or }\bar\omega\text{ if no receptor kinase}),
\]

\[
\Delta=\min\Bigl((b_{\max}-b_{\min})\frac{\bar\omega_r}{\bar\omega+\varepsilon},\,b_{\max}\Bigr),\qquad
w=\omega+\Delta\, r^K,\qquad
b=b_{\min}+(b_{\max}-b_{\min})\frac{w}{\max w+\varepsilon}.
\]

### Phosphosites

\[
k^{\text{on}} = \Bigl[\frac{W(\alpha\odot K^{\text{dyn}})}{\nu(W)}\Bigr]_+,\qquad
a_n=\Bigl[\frac{A_{\pi(n)}}{A_{\max}+\varepsilon}\Bigr]_+,
\]

\[
v_n=\Bigl[k^{\text{on}}_n\, e^{c_n}\,\Gamma_n\,(1+\tfrac12 a_n)\Bigr]_+,\qquad
\dot p_n = \frac{v_n}{1+v_n} - k^{\text{off}}_n\,[p_n]_+ .
\]

The gate \(\Gamma_n\) selects the phosphorylation mechanism:

=== "Distributive (`dist`)"

    \[\Gamma_n = 1\]

=== "Sequential (`seq`)"

    \[\Gamma_n=\frac{q_{n^-}}{0.1+q_{n^-}+\varepsilon}\,(1-q_n),
    \qquad \Gamma_n = 1-q_n \text{ for a first site}\]

    \(n^-\) is the previous data row of the same protein, not the previous residue
    position.

=== "Random (`rand`)"

    \[\Gamma_n=\frac{1}{1+\bar q_{\pi(n)}}\]

## Parameters

\(\theta\in\mathbb{R}^{2K+2+3M+N+4}\). Positive rates are stored as logarithms,
clipped to \([-20,10]\) before exponentiation.

| Block | Size | Transform | Default bounds (natural scale) |
|---|---|---|---|
| \(k_{\text{deact}}\) | \(K\) | \(\exp\) | \([10^{-5}, 2]\) |
| \(d_{\text{deg}}\) | \(K\) | \(\exp\) | \([10^{-5}, 0.5]\) |
| \(\beta_g,\beta_l\) | \(1,1\) | \(\exp\) | \([10^{-5}, 3]\) |
| \(\alpha\) | \(M\) | \(\exp\) | \([0.01, 10]\) |
| \(\kappa^+,\kappa^-\) | \(M,M\) | \(\exp\) | \([10^{-5}, 3]\) |
| \(k^{\text{off}}\) | \(N\) | \(\exp\) | \([10^{-5}, 5]\) |
| \(\gamma_{Sp},\gamma_{AS},\gamma_{Ap},\gamma_{Kn}\) | 4 | \(2\tanh(\cdot)\) | raw value in \([-g_{\max}, g_{\max}]\) |

\(\gamma_{Ap}\) is decoded but not used. \(g_{\max}\) is 2 with the default
configuration and 3 if `create_bounds` is called without a bounds section.

## Structural consequences

- \(R\) feeds back into no other state, so mRNA data constrain the rest only through
  shared parameters and \(k_{\text{act}}\).
- \(s_{\text{prod}}\) acts only on \(A\), and \(A\) acts on \(p\) only through
  \(1+\tfrac12 a\).
- \(u(0)=\tfrac12\): the receptor stimulus is half on at time zero.

## Forcing functions

The rates are built from data by `core/derived_rates.py`. A raw drive \(z(t)\)
(TF-weighted mRNA for \(k_{\text{act}}\); kinase-weighted phosphosite signal for
\(s_{\text{prod}}\)) is interpolated and passed through a transfer function. The
bounded transfer, with \(w=z/(1+|z|)\), basal level \(b_0\) and scale \(a\), is

\[
\tau(z)=\begin{cases} b_0\Bigl(1+a\,\dfrac{w}{1+w+10^{-6}}\Bigr), & w\ge 0,\\[2ex]
\dfrac{b_0}{1+a|w|+10^{-6}}, & w<0.\end{cases}
\]

!!! warning "Circularity"
    \(s_{\text{prod}}(t)\) is computed from the phosphosite series that is also
    fitted. A good fit is therefore not a prediction from independent inputs.
