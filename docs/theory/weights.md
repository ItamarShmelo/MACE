# Spectral weights

The weight $w(E, T)$ is the spectrum assumed inside an incident group. Only its
shape within the group matters, because the
[group matrix](multigroup.md) divides by $D_g = \int_g w\,dE$. The code is in
[weight_function.cpp](../../src/compton_multigroup/weight_function.cpp).

Below, $x = E/(kT)$, and $x_{lo} = E_g/(kT)$ is the lower boundary of the group that
contains $E$.

## Definitions

| Class | $w$ |
|---|---|
| `UniformWeightFunction` | $1$ |
| `CappedPlanckWeightFunction` | $x^3/(e^x - 1)$ for $x < x_{cap}$, constant above |
| `CappedWienWeightFunction` | $x^3e^{-x}$ for $x < x_{cap}$, constant above |
| `WienWeightFunction` | $x^3e^{-(x - x_{lo})}$ |
| `PlanckWeightFunction` | three cases, below |

The constants above the cap make $w$ continuous: $x_{cap}^3/(e^{x_{cap}} - 1)$ and
$x_{cap}^3e^{-x_{cap}}$. Its slope jumps there.

**Shifted weights.** $x^3e^{-x}$ underflows at large $x$. `WienWeightFunction` and
`PlanckWeightFunction` multiply it by $e^{x_{lo}}$, which is constant in a group and
cancels in $w/D_g$. Their values are thus not comparable between groups. They need
the group boundaries, and these must be the same as those of the matrix.
Nothing checks this. A mismatch gives wrong cross sections without an error.

**`PlanckWeightFunction`:**

| Group and energy | $w$ |
|---|---|
| $x < x_{cap}$ | $x^3/(e^x - 1)$ |
| $x \ge x_{cap}$, in a group that contains $x_{cap}$ ($x_{lo} < x_{cap}$) | $x^3e^{-x}$ |
| $x \ge x_{cap}$, in a group above it ($x_{lo} \ge x_{cap}$) | $x^3e^{-(x - x_{lo})}$ |

At $x_{cap}$ the weight jumps by the factor $1 - e^{-x_{cap}}$, which is 1.4e-11
below 1 for $x_{cap} = 25$.

**Which one to choose.** The capped weights give photons far above the cap a flat
spectrum, and the kink at the cap limits the accuracy of the one group that
contains it. In the revision notes of the MACE paper that group was wrong by
1.9e-3 in $\sigma$ for $x_{cap} = 25$ and $kT = 1$ keV, with a group from 20 to
40 keV. A group boundary at the cap or a shifted weight avoids this.

## Normalization

`compute_denominator(E_left, E_right, T)` returns $D = kT\int w\,dx$ in closed form.

**Planck:** $\int_{x_1}^{x_2} x^3/(e^x - 1)\,dx = (\pi^4/15)\,P(x_1, x_2)$. $P$ is the
normalized Planck integral from the external library `planck_integral`. According to
[known_limitations.md](../../known_limitations.md) its relative error reaches
3.3e-5 for $x$ near 1.5 to 2.5, and is below about 1e-6 elsewhere in $[1, 5]$. The
error goes directly into $\sigma$.

**Wien:** $\mathcal W(x_2) - \mathcal W(x_1)$, where

$$
\begin{aligned}
\mathcal W(x) &= 6 - e^{-x}(x^3 + 3x^2 + 6x + 6) \\
&= x^4 \sum_{n=0}^\infty \frac{(-x)^n}{(n+4)\,n!} \qquad \text{(used for } x \le 0.1\text{)}
\end{aligned}
$$

The second form avoids the cancellation of the first at small $x$.

**Shifted Wien:** with $\delta = x_2 - x_1$ and $I_n = \int_0^\delta t^n e^{-t}\,dt$,

$$
\int_{x_1}^{x_2} x^3 e^{-(x-x_1)}\, dx = x_1^3 I_0 + 3x_1^2 I_1 + 3x_1 I_2 + I_3
$$

The $I_n$ switch to a Taylor series at $\delta = 0.1$, for the same reason.

## Temperature derivatives

At fixed $E$, $dx/dT = -x/T$, so

| Weight | $\partial\ln w/\partial T$ |
|---|---|
| Planck | $-\left(3 - x/(1 - e^{-x})\right)/T$ |
| Wien | $-(3 - x)/T$ |
| shifted Wien | $-(3 - x + x_{lo})/T$ |
| uniform, and above a cap | $0$ |

For every weight that is a function of $E/T$ alone, which includes the capped
weights and a Planck group that contains $x_{cap}$,

$$
\frac{dD}{dT} = \frac{D + E_1 w(E_1) - E_2 w(E_2)}{T}
$$

For a capped weight with $E_1 < E_{cap} < E_2$, where $E_{cap} = x_{cap}kT$, the flat
part $w_0(E_2 - E_{cap})$ of $D$ is combined with $-E_2w_0$. With $D_c$, the part of
$D$ below the cap,

$$
\frac{dD}{dT} = \frac{D_c + E_1 w(E_1) - E_{cap}\, w_0}{T}
$$

For the shifted weight

$$
\frac{dD}{dT} = \frac{D(1 - x_1) + E_1 x_1^3 - E_2 x_2^3 e^{-\delta}}{T}
$$

The extra term comes from the shift, which depends on $T$. It cancels in
$\partial p/\partial T$ together with the $x_{lo}$ in $\partial\ln w/\partial T$.

## Peak

`peak_energy(T)` returns $2.821439372122078893\,kT$ for the Planck weights, $3\,kT$
for the Wien weights and `None` for the uniform weight. The integrator puts a
panel boundary there. For the shifted weights it is the maximum of the
unshifted spectrum.

## What was checked

Checked for these docs with $x_{cap} = 5$, $kT = 4$ keV and the groups 1–8, 8–60 and
60–200 keV, which cover all cases:

- $D$ equals the numerical integral of $w$ to 2e-15 for the Wien weights and to 1e-5
  for the Planck weights, within the error of `planck_integral` quoted above.
- $\partial w/\partial T$ and $dD/dT$ agree with central differences at $kT = 3.7$,
  4.3 and 9 keV, to the accuracy of the differences. For Planck groups near $x = 2$
  the differences show the error of `planck_integral` again (up to 4e-5).

<!-- documents: src/compton_multigroup/weight_function.cpp, src/compton_multigroup/weight_function.hpp; at: 0820449 -->
