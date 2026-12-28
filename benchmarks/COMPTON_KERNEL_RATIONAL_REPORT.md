# Kershaw Section 5 kernel

## When to use the hybrid solver

`ComptonKernelHybridSolver` is an opt-in alternative to
`ComptonKernelSolver` for deterministic matrices and point evaluations.
The main opportunity for speedup is at small photon energies in a hot
plasma, where cancellation often forces the standard solver to rerun the
power series in double-double precision. A single ordinary double-precision
power series can be faster when it is accurate enough. In the four-group
benchmark the three-way solver took 452 ms for a full-order matrix at
100 keV, compared with 1,342 ms for the standard solver. Cold workloads
still favor the standard solver.

## Numerical method

The implementation follows Section 5 of [Kershaw, Prasad and Beason
(1986)](https://doi.org/10.1016/0022-4073(86)90050-6), Eqs. (19)–(38).
Write $p=\gamma\gamma'$, $a=1-\xi$, $\epsilon=(\gamma+\gamma')/2$,
$\zeta_j=\Delta-\omega z_j$ and $c_j=2z_j/[16(z_j-1)]$.
The order-15 rational fit has 16 poles. Pairing complex conjugates leaves
eight evaluations per point. With $K=\Sigma_E/\Sigma_0$, Eq. (38a) gives

$$
K=\frac{2\tau p}{q}+4\,\mathrm{Re}\sum_{\mathrm{Im}\,z_j>0}c_j
\left[\left(p-\frac{2}{a}\right)S_j
-\frac{\omega z_j}{a\zeta_j}T_j+\frac{2}{pa^2}U_j\right].
$$

This expression combines the fitted boundary term with the two integrals
before summation. Inserting the exact boundary term separately would spoil
the cancellation. Order 15 follows the paper and limits the fractional
error of the inverse-square-root fit to about $1.13\times10^{-12}$ for
nonnegative arguments. The complete kernel can amplify that error.

### Scaled complex exponential integrals

The real continued fraction used by the power series assumes a positive
real input. It is evaluated by the recurrences of its convergents, with one
division at the end. The modified Lentz form used before divided twice per
term; its stopping rule and tolerances were kept, and the accuracy is the
same ([step 10](PERFORMANCE_REPORT_STEPS.md)).

For $A_m(z)=e^z E_m(z)$ with $\mathrm{Re}\,z>0$, orders 1 to 17,
the new evaluator uses three regions.

- For $\mathrm{Re}\,z<1$ and $|z|<3$, expand $E_1$ about its logarithmic
  singularity and recur upward. The small radius limits the amplification
  of rounding errors.
- For $|z|\ge128$, evaluate six levels of the existing continued fraction
  backward. Large arguments make the fraction converge quickly and this
  form avoids squaring large partial-fraction denominators.
- Elsewhere use a fixed 24-node rational approximation. It replaces an
  iterative complex division at every continued-fraction level with a
  sum of real divisions. All orders share the nodes.

The table follows from the integral

$$
A_m(z)=\frac{1}{(m-1)!}\int_0^\infty
\frac{e^{-t}t^{m-1}}{t+z}\,dt.
$$

Gaussian quadrature for the modified weight $e^{-t}/(t+4)^{24}$, with
$(t+4)^{24}$ absorbed into the stored weights, matches moments at both
$z=4$ and infinity. The shift places the expansion point in the range
frequent in the hot branch. The order and switching points were chosen
to keep errors near binary64 rounding levels on the reference samples.
The maximum relative error against the 32 complex reference values was
$1.57\times10^{-14}$.

### Cancellation and derivatives

Use the closed forms (38e–g) with matching shifts in both factors of
$A_2((\zeta_j\pm\epsilon)/\tau)$. If any contribution to $S_j,T_j,U_j$
is at least $2^{10}$ times the magnitude of its result, switch that pole
to the Taylor series (38b–d). For $|r|=|\epsilon/\zeta_j|\le1/32$, go
straight to the Taylor series. Here $U_j$ starts at $r^3$ while the
subtracted terms scale as $r$, so this shortcut avoids two expensive
shifted evaluations.

Truncate when the first omitted power relative to the leading power of
$U_j$ is at most $2\times10^{-14}$. For $|r|\le0.1$ this needs at most
eight terms. A request for a larger Taylor argument raises a numerical
failure. For
$|\zeta_j/\tau|<6$ seed the recurrence at order 2. Otherwise seed it at
the highest required order and recur backward to avoid growing roundoff
by factors of $|\zeta_j/\tau|/m$.

Differentiate both forms at fixed photon energies and angle using
$\tau\partial_\tau A_m(x)=1-(x+m-1)A_m(x)$ for $x=y/\tau$. Include the
normalization derivative through

$$
\partial_T\Sigma_E=\frac{\Sigma_0}{T}
\left[\tau\partial_\tau K+
\left(\frac{\lambda_+-K_1(1/\tau)/K_2(1/\tau)}{\tau}-3\right)K\right].
$$

The existing multigroup driver also differentiates the spectral weight
and group normalization. The timings below include all three passes for
the full derivative.

### Dispatch and error estimates

The original Section 5 solver at `5165f76` tried Eq. (38) at every hot
point within the fitted energy range. A relative error estimate of
$10^{-7}$ or more triggered a double-double power-series retry. The
three-way solver removes this retry and uses a short double power series
where it can save work. Cross sections must be nonnegative. Derivatives
may have either sign.

1. **Asymptotic series.** Below $\tau\max(\alpha_+,\alpha_-)=0.035$,
   keep the standard solver's double and double-double asymptotic series.
   If the result reports a relative error of $10^{-7}$ or more and both
   energies are below $m_ec^2$, use Eq. (38) instead, provided that it
   reports an error below $10^{-7}$. Otherwise keep the series.

   *Why Eq. (38) replaces some series values.* Previously the solver
   returned the double-double series whatever error it reported up to 0.5.
   That series misses $10^{-7}$ in two places. For
   $\tau\max(\alpha_+,\alpha_-)$ between about 0.025 and the threshold it
   diverges before it is accurate enough, which more digits cannot repair.
   At very small $pa/\tau^2$ (below about $10^{-6}$, very soft photons) its
   terms cancel by more than double-double can hold. Eq. (38) has neither
   problem. On the 643,024-point accuracy set of the
   [performance study](PERFORMANCE_REPORT_STEPS.md) this changes 121 cross
   sections and 546 derivatives. All of them are closer to 50-digit
   integrals of Eq. (11a). The largest error falls from $3.9\times10^{-6}$ to
   $9.3\times10^{-11}$ for the cross section and from $1.7\times10^{-5}$ to
   $2.8\times10^{-9}$ for the derivative. Another 46
   derivatives keep the series, because Eq. (38) reports an error of
   $10^{-7}$ or more there. Their largest error is $1.1\times10^{-5}$ with
   either method. Using Eq. (38) wherever the *double* series fails was also
   tried. The extra points it changes were already accurate to
   $3\times10^{-7}$ in a sample of 3,000, and cold matrices became 21–29%
   slower. The tables below predate this rule.
2. **Double power series.** Inside the fit's domain, try this series when
   $pa\ge0.005$ and the larger Poisson mean
   $y_-=(1/\alpha_{-}-\rho_-)/(2\tau)\le2$. Require a finite value with
   estimated relative error below $3\times10^{-10}$. If either photon
   energy reaches $m_ec^2$, the fit is unavailable. Such hot points use
   the double power series alone and return its error estimate.
3. **Kershaw rational approximation.** Use Eq. (38) for the remaining
   points, including failed power-series checks within the fitted domain.
   Return its error estimate even near a derivative zero.

The power-series coefficients include $2/(pa^2)$. Small $pa$ magnifies
cancellation in the difference of the two sums. Large $y_-$ increases
the number of terms. In a timing sweep with the default power-series
truncation tolerance, double precision usually won for $y_-\le2$.
Around $y_-=6$ its median advantage disappeared. The cutoff of two
leaves room for dispatch and the tighter `eps_rel=1e-10` used here.
This replaces the default `1e-8` to reduce rejections from the tail
estimate. The separate $3\times10^{-10}$ check allows for roundoff
that the estimator can understate. With that check and $y_-\le2$,
raising the $pa$ floor from 0.001 to 0.005 raised the derivative
acceptance rate from 78% to 96% in the seeded sweep. Skipping likely
rejections saves the cost of computing both methods. These empirical
thresholds apply only to `ComptonKernelHybridSolver`.

The error estimate allows $2\times10^{-10}$ relative error for the fit
and $2\times10^{-12}$ times the sum of absolute pole contributions and
the leading term for binary64 arithmetic and Taylor truncation. These
empirical margins cover the direct integration samples. The derivative
propagates both contributions through the normalization, allowing for
cancellation with the differentiated pole sum. These are heuristic
estimates. The direct evaluator reports the number of conjugate pairs
plus Taylor terms in `terms_used`. Underflow of the prefactor returns zero.

If the final evaluation fails, the solver follows the standard failure
convention and returns zero with both error fields set to one.
`verbose=True` enables warnings. Direct `ComptonKernelRational` calls
raise exceptions on invalid inputs, including out-of-domain energies.

## Verification

`tests/test_kernel_rational.py` checks individual special functions,
the pole decomposition, the two forms of Eq. (38), their analytic
derivatives, dispatch, vectorization, detailed balance and complete
matrices. Eight 90-decimal-digit integrations of the unfitted Eq. (11a)
and its thermal moment give maximum relative errors of
$5.07\times10^{-11}$ for the cross section and $7.13\times10^{-11}$
for its derivative. This includes photon energies near $10^{-7}m_ec^2$
where even the double-double power series can lose digits.

The tests read precomputed values. Regenerate them with Python and
`mpmath` when changing the math. The second command prints the quadrature
table for comparison with `complex_ehat` in
`src/compton_common/compton_common.hpp`.

```bash
python3 benchmarks/generate_rational_references.py
python3 benchmarks/generate_rational_references.py --rule
```

## Benchmark results

The Release benchmark took 41.9 seconds after compilation on an Intel
Core Ultra 7 255U with GCC 14.2, C++23, `-O3 -DNDEBUG` and OpenMP.
The main thread ran on CPU 0 with CPUs 2, 4 and 6 for the parallel case.
Each comparison warms up both methods and alternates their order. Times
are medians of seven samples, reduced to three for the two longest matrix
cases. Short point batches are repeated to target 40 ms per pair. Speedup
is the baseline median divided by the candidate median. Timings depend on
CPU frequency, load and compiler settings.

### Point evaluations

The shared 3,024-point grid covers nine temperatures from 0.01 to
100 keV, six incident energy ratios, eight scattering angles and seven
outgoing energies around the recoil line. The solver kept 2,241 points
on the asymptotic branch. At 118 hot points outside the fit it used
the double power series. Their maximum relative errors were 1.95e-11
for the cross section and 4.21e-11 for the derivative.

Of the 665 hot points inside the fit, 179 cross sections and 167
derivatives used the double power series. The other 486 cross sections
and 498 derivatives used Eq. (38). The two derivative points that
triggered retries in the original solver stayed below the 1e-7 target
with Eq. (38) alone.

| Operation | Baseline | Candidate | Points | Baseline ns | Candidate ns | Speedup |
|---|---|---|---:|---:|---:|---:|
| Cross section | Direct rational | Double power series | 179 selected | 1,232 | 972 | 1.27× |
| Cross section | Direct rational | Three-way solver | 665 eligible | 1,476 | 1,491 | 0.99× |
| Cross section | Standard solver | Three-way solver | 665 eligible | 7,156 | 1,404 | 5.10× |
| Cross section | Standard solver | Three-way solver | 3,024 total | 3,884 | 2,470 | 1.57× |
| Derivative | Direct rational | Double power series | 167 selected | 1,472 | 1,214 | 1.21× |
| Derivative | Direct rational | Three-way solver | 665 eligible | 1,658 | 1,624 | 1.02× |
| Derivative | Standard solver | Three-way solver | 665 eligible | 7,948 | 1,330 | 5.98× |
| Derivative | Standard solver | Three-way solver | 3,024 total | 3,278 | 2,026 | 1.62× |

The direct comparisons isolate the cost of each method. Dispatch,
including any rejected power series, absorbs much of the savings on
the complete 665-point set. The table below gives relative errors on
those points against the double-double power series at `eps_rel=1e-13`.
Raw double uses `eps_rel=1e-10` without any selection criteria.

| Operation | Method | Median | 95th percentile | Maximum |
|---|---|---:|---:|---:|
| Cross section | Raw double | 3.58e-10 | 7.02e-3 | 4.11e-1 |
| Cross section | Standard solver | 7.88e-12 | 1.75e-9 | 2.30e-7 |
| Cross section | Direct rational | 3.03e-12 | 5.14e-11 | 6.36e-11 |
| Cross section | Three-way solver | 1.85e-12 | 5.14e-11 | 1.16e-10 |
| Derivative | Raw double | 5.91e-9 | 6.74e-2 | 7.92 |
| Derivative | Standard solver | 1.37e-11 | 7.07e-9 | 4.72e-7 |
| Derivative | Direct rational | 1.90e-12 | 1.27e-10 | 9.46e-9 |
| Derivative | Three-way solver | 3.52e-12 | 1.59e-10 | 9.46e-9 |

### Wider accuracy check

The benchmark also draws 100,000 points using MT19937 with seed 23034.
It samples $\log_{10}\gamma$ uniformly from $-2.4$ to $0.3$,
$\log_{10}\tau$ from $-1.8$ to $0$, $\xi$ from $-1$ to $1$, and a
recoil-line offset $u$ from $-6$ to $6$. The outgoing energy is
$\gamma'=\gamma\exp(u\sqrt{2\tau a})/(1+\gamma a)$. The check excludes
asymptotic points and reference magnitudes below $10^{-280}$.

The maximum relative error was $1.58\times10^{-9}$ for 64,529 cross
sections. One of 64,522 derivatives exceeded $10^{-7}$. Its relative
error of $1.91\times10^{-7}$ was below its reported estimate of
$1.00\times10^{-5}$. At this near-zero derivative, the absolute error
scaled by $T/\Sigma_E$ was $9.15\times10^{-12}$. This point is covered
by `test_error_estimate_at_small_derivative`. The relative accuracy goal
is empirical and can fail near a zero.

### Multigroup matrices

The four groups have edges 0.1, 1, 10, 100 and 1000 keV. All runs use
four angle bins, no group cutoff and a constant multiplier. The short
cases set all five quadrature orders to 8. The full-order case uses the
existing benchmark's angular orders 24 and 16, both outgoing-energy
orders 24 and incident panel order 8. The Planck weight has a cap of 25.

| Matrix | kT (keV) | Threads | Standard ms | Three-way ms | Speedup | Relative L1 | Max significant cell |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 1 | 1 | 73.77 | 79.04 | 0.93× | 0 | 0 |
| Uniform | 25 | 1 | 103.13 | 84.94 | 1.21× | 1.74e-11 | 2.14e-10 |
| Uniform | 50 | 1 | 172.17 | 80.88 | 2.13× | 7.85e-11 | 2.91e-10 |
| Uniform | 100 | 1 | 226.59 | 89.85 | 2.52× | 4.16e-11 | 2.23e-10 |
| Uniform | 200 | 1 | 250.62 | 63.59 | 3.94× | 2.68e-11 | 2.02e-10 |
| Planck | 100 | 1 | 205.19 | 80.68 | 2.54× | 4.30e-11 | 2.02e-10 |
| Full Planck derivative | 100 | 1 | 542.52 | 215.39 | 2.52× | 5.59e-11 | 2.83e-9 |
| Uniform, full order | 100 | 1 | 1,341.71 | 452.37 | 2.97× | 5.32e-11 | 3.00e-10 |
| Uniform | 100 | 4 | 64.40 | 22.21 | 2.90× | 4.16e-11 | 2.23e-10 |

The error columns compare the hybrid solver with
`ComptonKernelSolver(power_series_self_tol=0.0)`, forcing double-double
evaluation in the power-series branch with the same integration nodes.
Relative L1 divides the sum of absolute differences by the sum of absolute
reference values. Significant cells exceed $10^{-8}$ of the maximum
absolute reference entry. Across the same matrices the standard solver's
largest significant-cell error was $1.51\times10^{-8}$. The largest
difference between the two production solvers was $1.57\times10^{-8}$.
These comparisons isolate differences in kernel evaluation. Shared cold
branch and integration errors, including those described in
[known limitations](../known_limitations.md), are outside this comparison.

At 1 keV the solvers give identical results. Across three timing runs
the three-way solver took 2–7% longer there. At 50, 100 and 200 keV the
single-threaded order-eight uniform speedups ranged from 2.03–2.13×,
2.52–3.02× and 3.28–3.94× respectively. The table gives the final run.
The first run used the operating system's default thread placement.
The other two used the CPU assignments above.

### Comparison with the previous Section 5 solver

To isolate the benefit of adding the double power series, two additional
runs compared the three-way solver with the dispatcher from `5165f76`.
The previous dispatcher used the same pole evaluator, the standard
solver outside the fit, and a double-double retry for rejected rational
results. Both dispatchers ran in one executable with the CPU assignments
above. Each speedup is the previous median divided by the new median,
using 11 alternating trials per case and five at full order.

| Matrix | kT (keV) | Threads | Run 1 | Run 2 |
|---|---:|---:|---:|---:|
| Uniform | 1 | 1 | 1.055× | 1.084× |
| Uniform | 25 | 1 | 0.945× | 0.997× |
| Uniform | 50 | 1 | 0.957× | 0.989× |
| Uniform | 100 | 1 | 0.997× | 0.991× |
| Uniform | 200 | 1 | 0.986× | 0.997× |
| Planck | 100 | 1 | 0.972× | 0.984× |
| Full Planck derivative | 100 | 1 | 1.018× | 1.010× |
| Uniform, full order | 100 | 1 | 1.086× | 1.039× |
| Uniform | 100 | 4 | 0.827× | 1.020× |

At full order and 100 keV the three-way solver reduced the median
from 528 to 486 ms and from 468 to 451 ms. The short single-threaded
hot cross-section cases ran slightly slower. The parallel result
varied substantially. Most of the gain over the standard solver comes
from using Eq. (38) where that solver needs double-double arithmetic.

## Reproduction

Configure with the usual project dependencies and run the optional target.
The process timeout below enforces a five-minute limit after compilation.
The reported CPU placement used `OMP_PROC_BIND=TRUE` and
`OMP_PLACES='{0},{2},{4},{6}'`. Adjust these to the available processors.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCOMPTON_BUILD_BENCHMARKS=ON
cmake --build build --target compton_rational_benchmark -j 4
OMP_NUM_THREADS=4 timeout 300s build/compton_rational_benchmark
uv run pytest -q tests/test_kernel_rational.py
```
