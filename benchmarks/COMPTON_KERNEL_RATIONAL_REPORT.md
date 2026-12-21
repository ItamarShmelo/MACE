# Kershaw Section 5 kernel

## When to use the rational solver

`ComptonKernelRationalSolver` is an opt-in alternative to
`ComptonKernelSolver` for deterministic matrices and point evaluations.
The main opportunity for speedup is at small photon energies in a hot
plasma, where cancellation often forces the standard solver to rerun the
power series in double-double precision. A single ordinary double-precision
power series can be faster when it is accurate enough.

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
real input. For $A_m(z)=e^z E_m(z)$ with $\mathrm{Re}\,z>0$, orders 1 to 17,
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
failure so the adaptive solver can use the standard path. For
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

The adaptive solver retains the standard branch below
$\tau\max(\alpha_+,\alpha_-)=0.035$ and whenever either photon energy
reaches $m_ec^2$. In the remaining region it accepts a finite rational
result with estimated relative error below $10^{-7}$ and requires a
nonnegative cross section. Derivatives may have either sign.

The error estimate allows $2\times10^{-10}$ relative error for the fit
and $2\times10^{-12}$ times the sum of absolute pole contributions and
the leading term for binary64 arithmetic and Taylor truncation. These
empirical margins cover the direct integration samples. The derivative
propagates both contributions through the normalization, allowing for
cancellation with the differentiated pole sum. These are heuristic
estimates. The direct evaluator reports the number of conjugate pairs
plus Taylor terms in `terms_used`. Underflow of the prefactor returns zero.

A rejected rational value is retried with the double-double power
series at `eps_rel=1e-13`. This matters near derivative zeros where the
ordinary double power series can also lose digits. The standard solver
handles failed retries and numerical exceptions. `ComptonKernelRational`
itself has no fallback and rejects energies outside its domain.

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
table for comparison with `complex_expint.cpp`.

```bash
python3 benchmarks/generate_rational_references.py
python3 benchmarks/generate_rational_references.py --rule
```

## Benchmark results

The Release benchmark took 31.7 seconds after compilation on an Intel
Core Ultra 7 255U with GCC 14.2, C++23, `-O3 -DNDEBUG` and OpenMP.
Each comparison warms up both methods and alternates their order. Times
are medians of seven samples, reduced to three for the two longest matrix
cases. Short point batches are repeated to target 40 ms per pair. Speedup
is the baseline median divided by the rational median. Timings depend on
CPU frequency, load and compiler settings.

### Point evaluations

The shared 3,024-point grid covers nine temperatures from 0.01 to
100 keV, six incident energy ratios, eight scattering angles and seven
outgoing energies around the recoil line. Of these, 665 points qualify
for Eq. (38). The adaptive solver accepted all 665 cross sections and
663 derivatives. Two derivatives (0.30%) triggered a double-double retry.

| Operation | Comparison | Baseline ns | Rational ns | Speedup |
|---|---|---:|---:|---:|
| Cross section | Raw double, eligible | 730 | 1,030 | 0.71× |
| Cross section | Raw double-double, eligible | 11,694 | 1,314 | 8.90× |
| Cross section | Standard solver, eligible | 7,927 | 1,676 | 4.73× |
| Cross section | Standard solver, full grid | 3,151 | 1,861 | 1.69× |
| Derivative | Raw double, eligible | 1,218 | 1,453 | 0.84× |
| Derivative | Raw double-double, eligible | 12,303 | 1,258 | 9.78× |
| Derivative | Standard solver, eligible | 7,401 | 1,334 | 5.55× |
| Derivative | Standard solver, full grid | 3,574 | 2,126 | 1.68× |

Raw comparisons time `ComptonPowerSeries` against `ComptonKernelRational`.
Solver comparisons include all dispatch and fallback costs. The following
relative errors use the double-double power series with `eps_rel=1e-13`
as the reference on the 665 eligible points. The raw double path alone
exceeds the accuracy target, so its timing is useful for cost analysis
only.

| Operation | Method | Median | 95th percentile | Maximum |
|---|---|---:|---:|---:|
| Cross section | Raw double | 4.92e-10 | 7.02e-3 | 4.11e-1 |
| Cross section | Standard solver | 7.88e-12 | 1.75e-9 | 2.30e-7 |
| Cross section | Rational, direct and adaptive | 3.03e-12 | 5.14e-11 | 6.36e-11 |
| Derivative | Raw double | 5.91e-9 | 6.74e-2 | 7.92 |
| Derivative | Standard solver | 1.37e-11 | 7.07e-9 | 4.72e-7 |
| Derivative | Direct rational | 1.90e-12 | 1.27e-10 | 9.46e-9 |
| Derivative | Rational solver | 1.70e-12 | 1.22e-10 | 5.67e-10 |

### Multigroup matrices

The four groups have edges 0.1, 1, 10, 100 and 1000 keV. All runs use
four angle bins, no group cutoff and a constant multiplier. The short
cases set all five quadrature orders to 8. The full-order case uses the
existing benchmark's angular orders 24 and 16, both outgoing-energy
orders 24 and incident panel order 8. The Planck weight has a cap of 25.

| Matrix | kT (keV) | Threads | Standard ms | Rational ms | Speedup | Relative L1 | Max significant cell |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 1 | 1 | 71.24 | 73.32 | 0.97× | 0 | 0 |
| Uniform | 25 | 1 | 73.81 | 60.54 | 1.22× | 1.25e-11 | 7.38e-11 |
| Uniform | 50 | 1 | 116.46 | 55.15 | 2.11× | 6.43e-11 | 1.80e-10 |
| Uniform | 100 | 1 | 156.34 | 59.73 | 2.62× | 3.25e-11 | 1.37e-10 |
| Uniform | 200 | 1 | 156.55 | 50.14 | 3.12× | 2.10e-11 | 1.24e-10 |
| Planck | 100 | 1 | 128.09 | 52.86 | 2.42× | 3.76e-11 | 1.45e-10 |
| Full Planck derivative | 100 | 1 | 536.58 | 207.91 | 2.58× | 7.02e-11 | 2.70e-9 |
| Uniform, full order | 100 | 1 | 1,189.12 | 455.31 | 2.61× | 4.17e-11 | 1.66e-10 |
| Uniform | 100 | 4 | 63.39 | 24.19 | 2.62× | 3.25e-11 | 1.37e-10 |

The error columns compare the rational solver with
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

At 1 keV the solvers give identical results and the extra dispatch costs
about 3% in this run. Use the standard solver for cold-only workloads.
For the tested hot matrices the Section 5 solver met the $10^{-7}$
accuracy target and reduced runtime by a factor of 2.1 to 3.1 at 50–200 keV.

## Reproduction

Configure with the usual project dependencies and run the optional target.
The process timeout below enforces a five-minute limit after compilation.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCOMPTON_BUILD_BENCHMARKS=ON
cmake --build build --target compton_rational_benchmark -j 4
OMP_NUM_THREADS=4 timeout 300s build/compton_rational_benchmark
uv run pytest -q tests/test_kernel_rational.py
```
