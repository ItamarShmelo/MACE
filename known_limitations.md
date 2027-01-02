# Known limitations

MACE uses fixed-order Gauss–Legendre rules on panels placed around the
features of the kernel. It does not estimate its own quadrature error, so the
default settings are not converged in every regime. This file lists the cases
we know about, how large the effect is, and what to do about each one.
Planned fixes are in [`todo.md`](todo.md).

All numbers were measured with MACE `e542f1b` on a 128-group geometric grid
from 1e-5 to 300 keV, 100 equal bins in xi = cos(theta), and temperatures from
1e3 to 1e9 K. Errors are relative to |sigma| over entries above 1% of their
row maximum unless stated otherwise. A "row" is one incoming group summed over
outgoing groups and angle bins.

## Quadrature defaults

### E-panel order (`e_panel_order`, default 16)

The incoming-energy integral needs a higher order than the default whenever
the integrand varies on a scale much smaller than the group:

- **Planck and Wien weights in groups many kT wide (fixed).** These weights fall
  like exp(-E/kT), so all the weight of such a group lies in a thin strip at its
  lower edge. The points were spread over the whole group and missed it, and whole
  rows came out wrong. The E integral now ends 25 kT above the lower edge if the
  weight there is below 1e-8 of its value at the edge
  (`E_upper_limit` in `compton_multigroup_deterministic.cpp`). Over 25 kT, 16
  points integrate exp(-E/kT) to rounding, and 1e-11 of the weight lies beyond.
  Largest error of a row total, Planck weight, 128-group grid from 6 eV to 300 keV,
  one angle bin, order 16, compared with order 64:

  | T [K] | before | now |
  |---|---|---|
  | 1e4 | 100% | 1e-4 (limit of the comparison) |
  | 1e5 | 50% | 8e-8 |
  | 1e6 | 6% | 5e-8 |
  | 1e7 | 3e-8 | 3e-8 |

  The former workaround, `e_panel_order` 64 to 128, cost 4 to 8 times more.
  Entries that come only from the upper part of such a group, such as
  scattering to the next higher group, are lost. They are below 1e-11 of the row.

- **Cold temperatures, any weight.** Near-diagonal, high-energy entries are
  recoil dominated and need many E points. Uniform weight, maximum error
  compared with order 128:

  | T [K] | order 16 | order 32 | order 64 |
  |---|---|---|---|
  | 1e3 | 0.19 | 6.3e-2 | 1.3e-2 |
  | 9e3 | 7.2e-2 | — | 1.1e-3 |
  | 8.0e4 | 8.6e-3 | — | 1.3e-6 |
  | 1.1e6 | 2.4e-3 (vs 64) | — | — |
  | 1.4e8 | 2.6e-8 (vs 64) | — | — |

  Row sums are good to ~5e-7 even at order 16; the error sits in individual
  entries.

  Whether this matters depends on E/kT. Whole matrices at the default order,
  uniform weight, up to 300 keV (fine groups, 14% wide) or 500 keV (wide groups,
  70% wide), 8 bins, `ComptonKernelSolver`, compared with order 32 and panels at the
  points where the Compton line crosses a group edge. "Moved" is the largest
  part of a row that ends up in the wrong entry:

  | T [K] | groups | max error | moved | errors above 1e-4 start at |
  |---|---|---|---|---|
  | 1e4 | fine | 7e-3 | 8e-4 | 3.5 keV (4000 kT) |
  | 1e4 | wide | 0.1 | 8e-3 | 2.4 keV (2800 kT) |
  | 1e5 | fine | 2e-4 | 1e-5 | 134 keV (15000 kT) |
  | 1e5 | wide | 2e-2 | 1e-3 | 7 keV (800 kT) |
  | 1e6 | fine | 3e-6 | 5e-7 | none |
  | 1e6 | wide | 8e-4 | 6e-5 | 172 keV (2000 kT) |
  | 1e7, 1e8 | both | 5e-6 | 4e-8 | none |

  Groups below 25 kT are right to 5e-6 in all of these. With 100 bins the
  errors start lower: 2e-3 at 1e6 K and 140 to 310 kT (Wien weight, 31 of 1003
  entries above 1e-4). Panels at the crossings fix this, but make cold matrices
  up to 1.8 times slower. They were left out because the error only concerns
  photons far harder than the material is hot.

**What to do:** keep the default unless single entries matter for photons with
E >> kT in cold material. There, raise `e_panel_order` until the entries stop
changing. Cost grows linearly with the order.
The published MACE tables use 128 below 8e4 K and 64 above.

The xi orders (`xi_order`, `xi_tail_order`) are converged at their defaults:
doubling them changes results by at most 1e-6.

## Most forward angle bin at cold temperatures

For each angle bin, the E' integral is split into panels around the Compton
ridge. The panels cover a window that ends at the maximum over the bin of
E'_c(xi) + k sigma(xi), with E'_c the cold Compton energy, sigma the ridge
width (`ridge_thermal_width`) and k = `ep_k_cut` (default 5). In the most
forward bin this maximum lies inside the bin, at
$1 - \xi = k^2 kT m_ec^2/(2E^2)$ and about $k^2 kT/2$ above $E$ (`max_peak_plus_k_widths` in
`compton_multigroup_deterministic.cpp`).

**What this replaced.** The window used to end at the larger value at the two
edges of the bin. The most forward bin ends at xi = 1 - 1e-10, where the width
is almost zero, so for cold gas and high energies the window ended at E' = E. The photons
scattered to just above E then fell into one coarse panel. This began when the
recoil shift across the bin exceeded `ep_k_cut` widths, R > 5, with

$$
R \approx E \sqrt{\frac{1 - \xi_{lo}}{2\, kT\, m_e c^2}}
$$

With 100 equal bins, R = 5 at E ~ 10 keV for 1e3 K, 33 keV for 1e4 K and
105 keV for 1e5 K. Above that, 96% to 100% of the scattering to E' > E in this
bin was lost, which is 2% of the bin at R = 5 and 0.06% at R = 30. A larger
`ep_k_cut`, higher E' orders or a narrower forward bin are no longer needed for
this; the end point was corrected because each of those only moved the problem
to a larger R, at a higher cost.

**What remains.** Error of the part above E at fixed E, most forward of 100
bins, default settings, against the same integral summed over narrow pieces:

| T [K] | E [keV] | R | before | now |
|---|---|---|---|---|
| 1e3 | 11 | 5 | 100% | 3e-6 |
| 1e3 | 60 | 29 | 98% | 5e-6 |
| 1e3 | 134 | 64 | 96% | 3e-4 |
| 1e4 | 48 | 7 | 99% | 3e-6 |
| 1e4 | 200 | 30 | 98% | 1e-6 |

- For R well above 30 the ridge below E is under-resolved as well (3e-4 at
  134 keV and 1e3 K).
- The g -> g+1 elements of this bin come only from the last few kT of group g.
  They still need a higher `e_panel_order` (see above): for a uniform weight at
  1e4 K and 35 to 78 keV they are 50% to 80% too small at the default order.
- The published MACE tables (128 groups up to 300 keV, 100 bins) were computed
  before this fix, with `ep_k_cut=15` and E' orders 96 below 9e5 K. Compared
  with `ep_k_cut=30` and E' orders 192 at 1e3 K and 9e3 K, their row totals
  are within 3e-5 and their entries within 0.18% of the row maximum.

## Planck normalisation

`PlanckWeightFunction.compute_denominator` uses the external
`planck_integral` library. For groups with a width ratio of 1.14, its
relative error is up to 3.3e-5 for x_lo in [1.5, 2.5], up to ~1e-6 elsewhere
in [1, 5], and below ~2e-9 outside that range. The error enters Planck sigma
and dsigma/dT in those groups directly. `d_denominator_dT` is exact given
that denominator.

## Pointwise kernel derivative

As documented in `compton_kernel_series_solver.hpp`: for $\tau\max(\alpha_+,\alpha_-)$
between about 0.025 and the series threshold, about 1% of `dsigma_E_dT` points carry
errors above 1e-7, up to 2.5e-3, reported in `estimated_rel_error`. The effect on group
matrices is at most ~1e-7 of the row maximum. This applies to
`ComptonKernelSeriesSolver`. `ComptonKernelSolver` replaces such values by Eq.
(38) when both energies are below $m_ec^2$ and Eq. (38) reports a smaller error.
Before, Eq. (38) also had to report an error below 1e-7, which kept
`dsigma_E_dT` values of the series with errors up to 1.1e-5. Above $m_ec^2$ the
limitation remains.

**The derivative can fail.** In rare cases all solvers can return
`dsigma_E_dT` = 0 with both errors equal to 1, although $\Sigma_E$ is right. With
$\rho_- \approx 0$, every second term of the asymptotic series is much smaller than its
neighbors. The size $\max(|T_n|, |T_{n+1}|)$ then rises, stays the same, and rises
again. The sum stops only if it rises twice in a row, so it runs to `n_max` and fails,
in double and in double-double.

- *Where:* 25 of 114 million random points with
  $0.01<\tau\max(\alpha_+,\alpha_-)<0.035$, of which 21 million had an energy above
  $m_ec^2$. In all 25, both energies were above $m_ec^2$,
  $\tau\max(\alpha_+,\alpha_-)>0.029$ and $|\rho_-|<0.02$. $\Sigma_E$ never failed.
  Among the derivatives that did not fail, the largest reported error was 4.5e-2.
- *Size of what is lost:* $|T \partial\Sigma_E/\partial T|$ was at most
  $0.26 \Sigma_E$. The group matrices count a failed value as 0. The effect on them has
  not been measured.
- *Example:* $\gamma=1.91983144$, $\gamma'=1.60142035$, $\xi=0.991846407$,
  $\tau=0.531545999$. The power series in double gives the derivative to 1.5e-10.
- `ComptonKernelSolver` and `ComptonKernelSeriesSolver` fail at the same points. Eq. (38)
  does not help, because it needs energies below $m_ec^2$. At the example
  `ComptonKernelApproximateSolver` fails too.
- The former rule, which looked at one term, failed at the example as well.

**What to do:** check for `estimated_abs_error` = 1. For such a point use
`ComptonPowerSeries`. A fix is planned in [`todo.md`](todo.md).

## Truncation of the asymptotic series

The asymptotic series diverges, so the sum is cut where its terms are smallest, and
that size is the reported error. The size at $n$ is $\max(|T_n|, |T_{n+1}|)$.

**What this replaced.** The size used to be $|T_n|$ alone. Near the upper end of the
range, $\tau\max(\alpha_+,\alpha_-) > 0.025$, one term can be small by chance. The sum
was then cut there, and the error was far larger than reported. In 5.9 million random
points with $0.005<\tau\max(\alpha_+,\alpha_-)<0.035$ and both energies below
$m_ec^2$, 165 values of $\Sigma_E$ and 3556 of $\partial\Sigma_E/\partial T$ from
`ComptonKernelSeriesSolver` were off by more than 1e-6 with less than 1e-7 reported (at most
2.8e-4 and 1.3e-3). `ComptonKernelSolver` accepts the series by the same estimate
and had 63 and 3556.

With two terms there is no such point in the same sample, and no error above 1e-7 is
more than ten times the reported one. The reference was `ComptonKernelRational`.
50-digit integrals confirm it at the points that moved. Changing only the place of the
cut, and not the test that stops the sum, left errors up to 1.3e-4 in the derivative.
The regression points are `SMALL_TERM_POINTS` in `tests/test_kernel_accuracy.py`.

## Accepted double power series

`ComptonKernelSeriesSolver` accepts its double power series when the series reports
a relative error below 1e-7. That estimate is too small at some points where
$P_+ - P_-$ cancels. Among 10,000 random points compared with
50-digit integrals, 18 `sigma_E` and 52 `dsigma_E_dT` values were off by more
than 1e-7 (at most 1.4e-6), and 17 and 46 of them reported less.
`ComptonKernelSolver` had 0 and 9 such points (at most 8.2e-7). These
numbers are from before both values were computed together. Now a double
result is accepted only if both values report an error below 1e-7, so
`sigma_E` goes to double-double more often.

The cancellation also magnifies last-digit changes in the inputs of the
series. A code change that is neutral on average therefore still moves
individual points across 1e-7.

## Section 5 rational kernel

`ComptonKernelRational` requires both photon energies below $m_ec^2$.
This keeps the arguments of the fitted square roots nonnegative and the
Taylor series convergent. Its error estimate is heuristic. A small
derivative can have a large relative error even when the cross section
is well resolved.

`ComptonKernelSolver`, the default, uses the
asymptotic series below $\tau\max(\alpha_+,\alpha_-)=0.035$, except where that
series reports a relative error of $10^{-7}$ or more and Eq. (38) a smaller one.
At hotter points it selects between the double power series and Eq. (38), always
the same one for $\Sigma_E$ and $\partial\Sigma_E/\partial T$. There it does not
compare the reported errors: where $P_+ - P_-$ cancels the power series reports too
small an error, and choosing by it gave derivatives that were off by up to 3e-6.
Outside the fit's energy range only the double power series is available there.
The solver returns the final error estimate without a double-double power-series
retry. Check `estimated_rel_error` near derivative zeros. In a seeded sample one
of 64,522 hot derivatives had a relative error above $10^{-7}$. Its error was
$1.91\times10^{-7}$ relative to the derivative and $9.15\times10^{-12}$ relative
to $\Sigma_E/T$. Above $m_ec^2$, 13 of 2.4 million hot derivatives had one, all next to
a zero of the derivative. The largest was $3.8\times10^{-5}$, or $2\times10^{-11}$
relative to $\Sigma_E/T$. The error there was up to 34 times the reported one.
The cold derivative and matrix quadrature limitations above
still apply.

## Monte Carlo derivatives

The Monte Carlo $d\sigma/dT$ is compared with the deterministic result at one
temperature only. `TestAgainstDeterministic` in `tests/test_monte_carlo.py` does this
for all five weights at $kT=10$ keV, with two groups between 1 and 10 keV and two
angle bins. The scatter between 32 seeds is the tolerance. Other temperatures and
wider grids have not been compared.

## Silent failure modes

- **Weight boundaries.** `WienWeightFunction` and `PlanckWeightFunction` take
  `group_boundaries`, which must equal the kernel's
  `energy_group_boundaries`. Nothing checks this; a mismatch gives wrong cross
  sections without any error.
- **No convergence warning.** Results never report that a setting is too low
  for the regime. Check by doubling the relevant order (or halving the angle
  bin width) and comparing.

## Floating-point traps

With `feenableexcept(FE_OVERFLOW)` in the host code, the first kernel evaluation at a
temperature between about 1.2e8 and 3e9 K stops with SIGFPE. The reason is a check
inside Boost's `cyl_bessel_k(2, x)` that overflows for $x > 2$. `scaled_K2` calls it for
$x = m_ec^2/kT < 50$. The values are correct, and without traps nothing happens. Seen
with Boost 1.84 (issue #4).

**What to do:** turn the trap off around calls to MACE.

## Cost and runtime behaviour

- `compute_sigma_and_dsigma_dT` always computes both matrices. A caller who
  needs only sigma pays 1.2 to 1.5 times the time of a sigma-only sweep. On 16
  cores, 128 groups by 100 bins, the hottest Wien/Planck temperatures took
  about a day each at `e_panel_order=64`. That was with three sweeps without a
  cutoff, on slower kernels.
- **The cutoff of dsigma/dT.** `cutoff_ratio` (default 1e-8) skips the same
  groups in both matrices. Going outward from the diagonal, a direction ends
  after the first group whose sigma, summed over angles, is below
  `cutoff_ratio` times the diagonal. The former `compute_dsigma_dT_matrix` had
  no cutoff and computed every group. The test uses sigma because sigma has no
  sign changes and falls steadily away from the diagonal, while dsigma/dT
  crosses zero, so one small element does not mean that the next ones are
  small. For 32 groups at 0.1 to 500 keV the skipped part is at most 4e-9 of
  the sum of |dsigma/dT| over a row (1e-8 for 96 groups), and at most 4e-7
  within one angle bin. Single skipped elements are exactly zero, so use
  `cutoff_ratio=None` where their relative accuracy matters.
- The bindings do not release the GIL, so run parallel computations as
  separate processes.
- Every matrix call appends to `logs/compton_multigroup_<pid>.log` in the current
  directory; this cannot be turned off.
