# Performance of the MACE fast paths, step by step

This report follows branch `perf/step-by-step`, where the optimizations of
[PERFORMANCE_REPORT.md](PERFORMANCE_REPORT.md) are applied again one at a
time, each reviewed before it is committed. Each step gets a section here in
the same commit: the problem, the measurement that showed it, the change, and
the result.

The original report stays as it was. It records the first pass, including the
attempts that failed. All results below were measured again on this branch;
where the two reports differ, this one describes the branch.

The code being made faster is `ComptonKernelHybridSolver` ("hybrid"),
`ComptonKernelSolver` ("standard") and the deterministic multigroup driver.
The baseline is commit `e66b4f5`.

## Summary

Original code: `e66b4f5`. Final code: step 20, `fe7b5c1`. Each was built with the default
flags of its time: portable for the original, `-march=native` for the final code. Every time is
for σ *and* dσ/dT: two function calls in the original code, one in the final code.
Intel Xeon Gold 6534, GCC 15.1.

**In short:** 7 to 13 times faster on one thread, and 9 to 32 times on 16 threads. The
kernels are at least as accurate as before. Some matrices that were badly wrong at the default
settings are now right.

### Speed

16 threads, default quadrature orders, 8 angle bins, Planck weight, hybrid solver unless
noted:

| Matrix | Original (s) | Final (s) | Faster by |
|---|---:|---:|---:|
| 16 groups, 0.1–1000 keV, kT = 1 keV | 4.22 | 0.245 | 17× |
| 16 groups, kT = 10 keV | 6.02 | 0.421 | 14× |
| 16 groups, kT = 100 keV | 10.2 | 1.09 | 9× |
| 32 groups, kT = 1 keV | 12.6 | 0.615 | 20× |
| 32 groups, kT = 10 keV | 19.9 | 1.28 | 16× |
| 32 groups, kT = 100 keV | 37.0 | 3.97 | 9× |
| 32 groups, kT = 100 keV, standard solver | 118 | 8.35 | 14× |
| 80 groups, 6 eV–300 keV, 1e4 K | 82.4 | 2.59 | 32× |
| 80 groups, 1e6 K | 51.7 | 1.83 | 28× |
| 80 groups, 1e7 K | 90.6 | 2.99 | 30× |

One thread, the small matrices of step 1 (4 groups, 4 angle bins, no cutoff):

| Matrix | Hybrid: original (ms) | Final (ms) | Faster by | Standard: original (ms) | Final (ms) | Faster by |
|---|---:|---:|---:|---:|---:|---:|
| `m1_uniform_0.01` | 223 | 31.5 | 7.1× | 220 | 31.5 | 7.0× |
| `m1_uniform_1` | 286 | 33.1 | 8.6× | 283 | 33.0 | 8.6× |
| `m1_uniform_25` | 269 | 24.7 | 10.9× | 326 | 27.7 | 11.8× |
| `m1_uniform_100` | 251 | 29.2 | 8.6× | 620 | 49.6 | 12.5× |
| `m1_uniform_200` | 193 | 25.4 | 7.6× | 629 | 51.2 | 12.3× |
| `m1_planck_100` | 245 | 28.7 | 8.5× | 560 | 45.5 | 12.3× |
| `m1_full_100` | 2049 | 237 | 8.6× | 5346 | 417 | 12.8× |

- The factors come from faster kernels (steps 2 to 10), one sweep instead of four
  (steps 13 and 14), better use of the threads (steps 11 and 17), and skipping negligible
  groups in dσ/dT too (step 14). The last one is why matrices with many groups gain most.
- `-march=native` adds little: on one thread a portable build of the final code takes between 4% less and 20%
  more time.
- A caller who needs only σ gains less, because the final code always computes both. For
  `m1_full_100` with the hybrid solver: 450 ms before, 237 ms now.
- Original times on 16 threads are single runs. The others are the median of three.

### Accuracy of the kernels

Relative error against 50-digit integrals. "Random" is 8,000 random points of the accuracy
set. "Hard" is the sample of 11,668 points from section 1.2, chosen to contain difficult
ones. Values below 1e-290 are left out.

| Points | Solver | Value | Original: above 1e-7 | largest | Final: above 1e-7 | largest |
|---|---|---|---:|---:|---:|---:|
| Random | hybrid | σ | 0 | 9.2e-8 | 0 | 5.6e-8 |
| | | dσ/dT | 10 | 1.7e-6 | 4 | 2.8e-7 |
| | standard | σ | 15 | 9.8e-7 | 5 | 3.1e-7 |
| | | dσ/dT | 30 | 1.7e-6 | 25 | 1.7e-6 |
| Hard | hybrid | σ | 16 | 3.9e-6 | 0 | 6.3e-8 |
| | | dσ/dT | 54 | 5.9e-6 | 37 | 5.9e-6 |
| | standard | σ | 21 | 3.9e-6 | 19 | 3.9e-6 |
| | | dσ/dT | 66 | 5.9e-6 | 62 | 5.9e-6 |

Median errors are 3e-12 to 6e-11 in both versions. The final values are those of the native
build; the portable build gives similar counts. No value of the full set of 643,024 points is NaN
or infinite.

`check_accuracy.sh` itself reports a failure for the final code: 5 dσ/dT points of the
hybrid solver, and the small timing matrices. Neither is a loss of accuracy. At the 5 points
the reference was wrong (section 14.6). The matrices changed by up to 7e-3
in the quadrature steps (16 and 20). With 4 very wide groups and order 8 they are not
converged in either version: the changes are at least 30 times smaller than their distance
from converged matrices.

**The check tool had a fault.** Its program ignored the `COMPTON_NATIVE` option, so from
step 13 on it always tested a portable build, also when asked for the native one. It follows
the option now, and the numbers above come from a native program. The timed
Python modules were native all along.

### Accuracy of whole matrices

Planck weight, default orders, 8 angle bins, hybrid solver, compared with E order 64 and
panels at the Compton-line crossings. The error is the largest one over elements of σ above 1% of
their row maximum:

| Groups | T [K] | Original: error | row total | Final: error | row total |
|---|---:|---:|---:|---:|---:|
| 16, 0.1–500 keV | 1e4 | 1 | 1 | ≤ 2e-4 | ≤ 2e-4 |
| | 1e5 | 5e-1 | 5e-1 | 2e-7 | 7e-9 |
| | 1e6 | 3e-1 | 8e-3 | 1e-7 | 6e-9 |
| | 1e7 | 3e-4 | 4e-6 | 3e-6 | 7e-9 |
| | 1e8 | 2e-8 | 3e-9 | 2e-8 | 3e-9 |
| 80, 6 eV–300 keV | 1e4 | 1 | 1 | ≤ 1e-4 | ≤ 1e-4 |
| | 1e6 | 8e-2 | 6e-2 | 1e-7 | 6e-9 |

The large errors of the original are in groups with E ≫ kT (step 20) and in the most forward
angle bin (step 16). At 1e4 K the reference itself is only good to about 1e-4.

**What is still inaccurate at the default settings:** single elements for photons with
E ≫ kT in cold material, up to 0.1 with a uniform weight at 1e4 K, and up to 2e-3 (σ) and
4e-2 (dσ/dT) with a Planck weight at 1e5 K and 100 angle bins. The row totals are right. See step 18 and
[known_limitations.md](../known_limitations.md).

## Status

"Original" is the section of the original report that a step comes from.

| Step | Change | Original | Status |
|---:|---|---|---|
| 1 | Measurement tools, accuracy check, baseline profile | 2, 3 | done |
| 2 | Cache the Bessel values that depend only on temperature | S1 | done |
| 3 | Inlined double-double arithmetic without repeated normalization | S2 | done |
| 4 | Form each product once in the asymptotic loop | S3 | done |
| 5 | Cheaper normalizing double-double constructor | S4 | dropped, step 3 does more |
| 6 | Compute the kinematics once per call | S5 | done |
| 7 | Stop zeroing the Ê table of every pole | S6 | done |
| 8 | Eq. (38) where the asymptotic series is inaccurate (accuracy, not speed) | S8, reduced | done, changes values |
| 9 | Inline the Taylor series into the pole loop | S9, simpler | done |
| 10 | Ê by convergents | S10 | done, changes values |
| 11 | OpenMP: smaller tasks, no idle waiting | 5, simpler | done |
| 12 | Compile for the local CPU by default | 6, simpler | done, changes values |
| 13 | Two passes instead of three for the full dσ/dT | S13, simpler | done |
| 14 | σ and dσ/dT in one sweep, with the cutoff | – | done, changes values and the interface |
| 15 | Release the Python GIL | – | dropped, no gain for a single Python thread |
| 16 | E′ window of the most forward angle bin (accuracy, not speed) | 7 (Q1), simpler | done, changes values |
| 17 | OpenMP: fewer tasks for many angle bins | – | done |
| 18 | E panels where the Compton line crosses a group edge | 7 (Q2) | dropped, matters only at E ≫ kT |
| 19 | Ridge sub-panels in narrow angle bins | 7 (Q3) | dropped, matters only near 1e3 K |
| 20 | End the E integral where a Planck or Wien weight has died out | 7 (Q4), simpler | done, changes values |
| 21 | Asymptotic series: one recurrence without divisions | – | done, changes values |
| 22 | Return zero at once where the prefactor σ₀ underflows | – | done |
| 23 | Compute Ψ and A± only where they are used | – | done |
| 24 | Double-double power series: convergence tests and error estimates in double | – | done |
| 25 | Rational kernel: sum the Taylor series of several poles together | – | only on the branch `perf/step-25-simd`, changes values |

### Matrix times so far

Serial, in milliseconds. A column is added when a step changes the times. From
step 12 on the times are for the native build. Matrices marked "–" were not timed
again because their code path did not change.
From step 14 on every matrix is σ and dσ/dT together, so compare that column with
the sum of the σ and dσ/dT columns before it.

| Matrix | Hybrid: baseline | step 2 | step 3 | step 4 | step 6 | step 7 | step 9 | step 10 | step 12 | step 13 | step 14 | Standard: baseline | step 2 | step 3 | step 4 | step 6 | step 7 | step 9 | step 10 | step 12 | step 13 | step 14 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `m1_uniform_0.01` | 53.7 | 52.4 | 30.2 | 29.3 | 24.8 | 24.8 | 25.0 | 24.7 | 24.2 | – | 31.0 | 52.9 | 52.2 | 29.7 | 28.6 | 24.9 | 24.8 | 24.8 | 24.7 | 24.4 | – | 31.1 |
| `m1_uniform_1` | 68.3 | 66.3 | 32.6 | 31.2 | 27.7 | 27.5 | 27.6 | 27.7 | 25.9 | 25.8 | 32.9 | 67.5 | 65.7 | 31.9 | 30.6 | 27.8 | 27.7 | 27.7 | 27.6 | 26.1 | 26.0 | 32.8 |
| `m1_uniform_25` | 59.3 | 41.5 | 25.8 | 24.9 | 22.5 | 22.3 | 21.6 | 20.0 | 18.5 | – | 25.2 | 71.2 | 53.3 | 28.8 | 28.1 | 26.9 | 26.7 | 26.8 | 22.3 | 20.2 | – | 27.8 |
| `m1_uniform_100` | 55.5 | 39.3 | 32.8 | 32.5 | 31.5 | 29.7 | 27.0 | 24.0 | 22.7 | – | 29.3 | 137.6 | 119.3 | 61.7 | 61.5 | 60.0 | 60.2 | 60.4 | 39.8 | 34.9 | – | 49.5 |
| `m1_uniform_200` | 42.8 | 32.2 | 28.4 | 28.2 | 27.8 | 25.4 | 22.3 | 21.1 | 19.8 | – | 25.5 | 139.6 | 126.5 | 61.4 | 61.2 | 60.5 | 60.9 | 60.4 | 41.1 | 35.5 | – | 51.3 |
| `m1_planck_100` | 53.9 | 37.6 | 32.0 | 31.8 | 30.7 | 29.0 | 26.7 | 23.3 | 22.0 | 21.9 | 28.8 | 123.5 | 105.5 | 55.8 | 55.7 | 54.7 | 54.5 | 54.5 | 36.0 | 31.9 | 31.8 | 45.4 |
| `m1_planck_dT_100` | 190.6 | 121.2 | 102.3 | 102.3 | 98.3 | 93.3 | 85.9 | 75.8 | 72.1 | 49.5 | 28.8 | 437.6 | 359.0 | 185.6 | 184.6 | 181.1 | 180.9 | 181.1 | 124.4 | 107.9 | 75.7 | 45.4 |
| `m1_full_100` | 449.9 | 311.5 | 268.3 | 266.2 | 258.2 | 242.6 | 218.6 | 193.9 | 180.2 | – | 236.4 | 1182.3 | 1023.7 | 521.9 | 519.3 | 509.8 | 510.0 | 511.2 | 331.7 | 286.8 | – | 416.0 |

## Step 1. Measurement tools and baseline

Before changing the code we need to know where the time goes, and we need a
check that fails when a change damages accuracy. This step adds both, in
`benchmarks/performance/`. It changes nothing in `src/`.

### 1.1 What is timed

A matrix element is

$$
\sigma_{g\to g',i}=\frac{2\pi\int_g dE\,w(E,T)\int_{g'}dE'
\int_{\xi_i}^{\xi_{i+1}}d\xi\;\Sigma_E(E,E',\xi,T)}{\int_g w(E,T)\,dE}.
$$

The quadrature nodes are fixed, so a matrix is a fixed number of kernel calls
and its time is close to calls × cost per call. For example, `m1_full_100`
makes 582,144 calls in 450 ms, or 0.77 µs per call.

All eight matrices use four groups with edges 0.1, 1, 10, 100 and 1000 keV,
four angle bins and no cutoff. The last number in a name is kT in keV.

| Matrix | Weight | Gauss–Legendre orders |
|---|---|---|
| `m1_uniform_<kT>`, kT = 0.01, 1, 25, 100, 200 | uniform | 8 everywhere |
| `m1_planck_100` | Planck | 8 everywhere |
| `m1_planck_dT_100` (full dσ/dT) | Planck | 8 everywhere |
| `m1_full_100` | uniform | ξ 24, ξ tails 16, E′ 24, E 8 |

The temperatures are chosen so that every branch of the solvers is used, from
the asymptotic series (cold) to the power series and the rational kernel
(hot). A larger case with 16 or 32 groups and the default orders is kept for
the final numbers and for OpenMP.

Matrices are computed through the Python module, as a user would. Each time
is the median of five runs after a warm-up, on one core of a dedicated node
(Intel Xeon Gold 6534, 2 × 8 cores, GCC 15.1). `node.sh` finds the running
`no-shell` Slurm job and takes a lock, so two measurements never overlap.

```bash
perf=benchmarks/performance
$perf/node.sh $perf/build_tree.sh baseline     # e66b4f5
$perf/node.sh $perf/build_tree.sh current      # working tree
$perf/node.sh $perf/run_suite.sh baseline <label> 1 5 m1_uniform_1 m1_full_100
```

**Noise.** Two builds of the same code were timed one after the other. All
16 times agree within 0.38%, so a difference above about 1% is real.

### 1.2 The accuracy check

`check_accuracy.sh` compares σ and dσ/dT of both solvers with the baseline at
643,024 points:

* 440,000 points that matrix calculations requested,
* 200,000 random points and a 3,024-point grid, with E′ placed around the
  cold Compton line in units of its thermal width.

At each point the reference `ref` is the baseline value of whichever solver
reports the smaller relative error, and `err_ref` is that error.

1. If the value moved by at most 1e-10 (relative), the point passes.
2. Otherwise it passes if |new − ref| / |ref| ≤ 1e-7 + `err_ref`.
3. The baseline can miss this limit too, mostly in the standard solver's
   double power series, which is accepted up to an estimated error of 1e-7.
   Last-bit changes move such points across the limit in both directions. A
   step therefore passes if the number of moved points outside the limit
   grows by at most 1% and the worst one is at most twice as far away. Any
   NaN fails.

It then compares the eight matrices of both solvers. A cell above 1e-8 of the
largest one may change by at most 1e-6, against a target of 1e-4. This shows
that a matrix did not change; it does not show that its quadrature is
converged.

#### Why the solvers are their own reference

The original report chose a reference by a vote between two double-double
series, with the 256-node quadrature as referee. The quadrature is not a
reliable referee. Its error estimate is |I₂₅₆ − I₁₂₈|, which tests whether
the nodes are converged. The kernel is Σ = Σ₀ (Ψ + I), and when Ψ ≈ −I
rounding dominates the result. Both rules share most of that rounding error,
so it drops out of the difference:

```text
one point of the set     quadrature 3.587e-07 (reported error 0)
                         exact      3.350e-13
                         hybrid     3.350e-13
```

To measure this, the original Eq. (11a) integral was computed with 50 digits
at 11,668 points. The sample deliberately contains many difficult points, so
these counts are not overall rates.

| | σ | dσ/dT |
|---|---:|---:|
| Quadrature trusted (reported error below 1e-6) | 7,125 | 6,318 |
| – of these, wrong by more than 1e-6 | 1,182 | 1,174 |
| Asymptotic series rejected by the quadrature | 943 | 995 |
| – of these, the series was right to 1e-7 | 942 | 994 |

The two solvers passed the same test. No value in the full set is NaN or
infinite, and the solvers differ from each other by at most 5.5e-6 (σ) and
1.3e-5 (dσ/dT). Against the exact sample:

| True relative error | Hybrid σ | Hybrid dσ/dT | Standard σ | Standard dσ/dT |
|---|---:|---:|---:|---:|
| Median | 2e-11 | 2e-11 | 5e-11 | 6e-11 |
| Largest | 3.9e-6 | 5.9e-6 | 3.9e-6 | 5.9e-6 |
| Points above 1e-7 | 16 | 54 | 21 | 66 |

The reported errors are occasionally too small, so a new value that is *more*
accurate than the baseline can be flagged. A failure means that the listed
points must be looked at, not that the new value is wrong.

#### Testing the check

| Change to the baseline values | Hybrid | Standard |
|---|---|---|
| None | pass | pass |
| One σ value wrong by 3e-7 | fail | fail |
| One σ value NaN | fail | fail |
| Every σ value wrong by 5e-8 | pass | fail |

The last row is inside the 1e-7 target. The standard solver still fails it
because many of its values are already near the limit.

### 1.3 Where the time goes

**Cost per branch.** The recorded calls of a matrix are split by the branch
that handles them, and each group is timed separately.

```bash
$perf/node.sh $perf/time_branches.sh baseline m1_uniform_1 m1_full_100
```

| Matrix, solver | Branch | Calls | ns per call | Share of time |
|---|---|---:|---:|---:|
| `m1_uniform_1`, hybrid | asymptotic, double | 144,488 | 106 | 23% |
| | asymptotic, double-double | 25,296 | 2,009 | **77%** |
| `m1_full_100`, hybrid | asymptotic, double | 178,212 | 378 | 15% |
| | asymptotic, double-double | 23,373 | 3,263 | 17% |
| | power series, double | 183,991 | 599 | 24% |
| | rational, Eq. (38) | 196,568 | 1,016 | **44%** |
| `m1_full_100`, standard | asymptotic, double | 178,212 | 355 | 5% |
| | asymptotic, double-double | 23,373 | 3,246 | 6% |
| | power series, double | 296,307 | 600 | 15% |
| | power series, double-double | 84,252 | 10,159 | **73%** |

The branch costs add up to 454 ms for `m1_full_100` with the hybrid solver,
and the whole matrix takes 450 ms. The time is in the kernels, not in the
driver.

The original report gives 979 ns for Eq. (38), 4% less than here, on the same
node and with the same computed values. The cause was not found. Steps are
compared with the baseline measured on this branch, so it does not affect
them.

**Hotspots.** `perf` samples where the processor spends its time
(names shortened):

```bash
OMP_NUM_THREADS=1 taskset -c 2 perf record -q -F 5000 -o out.data \
    build/perf/baseline-harness/compton_points time \
    --in build/perf/data/rec_m1_full_100.bin --solver hybrid --reps 2
perf report -i out.data --no-children --sort symbol --stdio
```

```text
=== hybrid, m1_uniform_1
    36.40%  ComptonKernelAsymptoticSeries::asymptotic_series<DoubleDouble>
    15.69%  DoubleDouble::operator*
    10.09%  ComptonKernelAsymptoticSeries::sigma_E
     8.16%  compute_params<double>
     4.46%  sigma0_E
=== hybrid, m1_full_100
    25.63%  ComptonKernelRational::pole_taylor_series<false>
    13.92%  boost::math::detail::bessel_kn<long double>
     8.76%  ehat<double>
     7.51%  ComptonKernelAsymptoticSeries::asymptotic_series<DoubleDouble>
     5.81%  __expl_finite
     5.68%  ComptonKernelRational::evaluate<false>
     3.98%  boost::math::detail::bessel_k1_imp<long double>
     3.91%  ComptonPowerSeries::sigma_E
     3.88%  boost::math::detail::bessel_k0_imp<long double>
=== standard, m1_full_100
    17.35%  DoubleDouble::operator*
    14.53%  ehat<DoubleDouble>
     8.34%  ComptonPowerSeries::power_series<DoubleDouble>
     7.66%  DoubleDouble::operator+
     7.25%  ehat<double>
     6.07%  boost::math::detail::bessel_kn<long double>
     5.96%  DoubleDouble::operator/
```

**Call counts.** `callgrind` counts calls exactly. Per kernel evaluation of
`m1_full_100`, on 20,000 of its points:

| Function | Hybrid | Standard |
|---|---:|---:|
| `compute_params<double>` | 2.004 | 2.000 |
| `bessel_kn<long double>` | 1.040 | 1.185 |
| `DoubleDouble::operator*` | 4.768 | 73.294 |
| `DoubleDouble::operator+` | 1.241 | 37.760 |

### 1.4 What this tells us to do

* **A Bessel function of the temperature alone is computed on every call.** A
  matrix has one temperature. The four Bessel and exponential entries above
  are 28% of the hybrid's time at 100 keV. This is step 2.
* **The double-double operators are real function calls,** not inlined
  arithmetic, although each is only a few instructions long (step 3).
* **The kinematics are computed twice per call** (step 6).
* **At 1 keV, 15% of the calls take 77% of the time** in the double-double
  asymptotic series, so avoiding it matters more than speeding it up (step 8).
* **Eq. (38) is the largest cost of the hybrid at 100 keV** (steps 7, 9
  and 10).

### 1.5 Result

No source file changes, so times and values are those of the baseline. The
check passes on the unchanged code: all points and all 16 matrices are
bit-identical.

## Step 2. Cache the temperature-only Bessel values

*Original report: S1. Values: bit-identical.*

### 2.1 Problem

Every kernel value has the prefactor

$$
\Sigma_0=\frac{r_e^2\,m_ec^2}{4E^2\tau}\;
\frac{e^{-(\lambda_+-1)/\tau}}{\tilde K_2(1/\tau)},
\qquad \tilde K_2(x)=e^{x}K_2(x),
$$

and every derivative also needs κ(τ) = K₁(1/τ) / K₂(1/τ). Both Bessel terms
depend only on τ, and a matrix has a single temperature. The baseline still
computes them on every call: `callgrind` counts 1.04 calls of `bessel_kn` per
hybrid evaluation, and `perf` puts 28% of the hybrid's time at 100 keV in the
Bessel functions and their exponential (Section 1.3).

They are expensive because Boost evaluates them in `long double`. This
happens only for 1/τ < 50, that is kT above about 10 keV. Colder than that,
`scaled_K2` uses a short Hankel series, so little gain is expected there.

### 2.2 Change

In `src/compton_common/compton_common.hpp`, each thread keeps two small
caches inside the functions that use them: `K2Cache` for K̃₂ and `KappaCache`
for κ. Each holds the last τ and its value. A call with the same τ returns the
stored number; any other τ computes it as before, with the same expression.

* **One entry per cache is enough,** because a matrix uses one temperature.
* **They are per thread** (`thread_local`), so OpenMP threads need no lock.
* **Validity is a flag.** The first pass marked an empty entry with
  τ = NaN. With `-ffast-math` the compiler may assume that `NaN != tau` is
  false, and the cache then returned its initial zero.

### 2.3 Result

Calls of `bessel_kn` for 40,000 evaluations: 41,598 before with the hybrid
and 47,418 with the standard solver, **1** after with either.

| Matrix, solver | Branch | Before (ns) | After (ns) |
|---|---|---:|---:|
| `m1_uniform_1`, hybrid | asymptotic, double | 106 | 96 |
| | asymptotic, double-double | 2,009 | 1,990 |
| `m1_full_100`, hybrid | asymptotic, double | 378 | 154 |
| | asymptotic, double-double | 3,263 | 2,801 |
| | power series, double | 599 | 367 |
| | rational, Eq. (38) | 1,016 | 783 |
| `m1_full_100`, standard | power series, double-double | 10,159 | 9,697 |

At 100 keV each evaluation of the prefactor saves about 230 ns. The
double-double branches save twice that, because the double-precision series is
tried first and computes the prefactor too.

Speedup of the whole matrix, with the baseline timed again the same day:

| Matrix | Hybrid | Standard |
|---|---:|---:|
| `m1_uniform_0.01` | 1.02× | 1.01× |
| `m1_uniform_1` | 1.03× | 1.03× |
| `m1_uniform_25` | 1.42× | 1.34× |
| `m1_uniform_100` | 1.41× | 1.15× |
| `m1_uniform_200` | 1.33× | 1.10× |
| `m1_planck_100` | 1.43× | 1.17× |
| `m1_planck_dT_100` | 1.57× | 1.22× |
| `m1_full_100` | 1.44× | 1.15× |

The derivative matrix gains most, because it also needed K₁. The standard
solver gains less at 100 keV, because its time is mostly in the
double-double power series.

**When the temperature changes on every call** the cache never helps. On
100,000 random hot points, each with its own temperature, the hybrid takes
722 → 720 ns per σ and 1,089 → 1,083 ns per dσ/dT. The cache
costs nothing measurable.

### 2.4 Checks

* Accuracy check: all 643,024 points and all 16 matrices bit-identical.
* The snapshot tests `test_rational_bit_exact.py` and
  `test_refactor_bit_exact.py` pass (24 tests) against snapshots made from
  the baseline build. The snapshots stored in `tests/refactor_snapshots/`
  (not tracked by git) come from another version of the code: the untouched
  baseline fails 16 of these tests against them.
* All other tests pass.

## Step 3. Faster double-double arithmetic

*Original report: S2, extended. Values: bit-identical.*

### 3.1 Problem

A double-double number stores a value as upper + lower, two doubles that
together hold about 32 digits. The series fall back to it when cancellation
makes a double too inaccurate. Step 1 showed that this fallback takes 77% of
the time at 1 keV, and 73% for the standard solver at 100 keV. It also showed
the library's operators as separate functions, with 73 calls of `operator*`
per evaluation in the standard solver.

A product of two such numbers needs very little arithmetic:

```text
r = x.upper * y.upper                          leading part
e = fma(x.upper, y.upper, -r)                  its exact rounding error
e = e + (x.upper * y.lower + x.lower * y.upper)
result = (r + e, e - ((r + e) - r))            normalize
```

The library does more. It builds every intermediate pair with a constructor
that tests both numbers for NaN and for infinity and then normalizes the pair
again. This happens twice per operation, although the pair is already
normalized.

### 3.2 Change

`src/utilities/double_double.hpp` replaces the library with a port of the
parts that MACE uses. The formulas are the same. Two things differ:

* every function is always inlined;
* the four basic operations (`two_sum`, `two_sum_quick`, `two_difference`,
  `two_product`) return their pair directly, without the constructor.

For a normalized pair the second normalization returns the same two numbers,
so finite results do not change. The library is no longer downloaded by CMake.

### 3.3 Why both parts are needed

Each variant was built on top of step 2 and timed on the recorded
double-double calls (ns per call):

| Branch | Library | Inlined only | Inlined, cheaper constructor | Inlined, no constructor |
|---|---:|---:|---:|---:|
| asymptotic, 1 keV | 1,987 | 2,145 | 1,547 | **638** |
| asymptotic, 100 keV | 2,797 | 2,952 | 2,186 | **906** |
| power series, 100 keV | 9,701 | 9,447 | 8,072 | **4,233** |

Inlining alone makes the asymptotic series slower, because it copies all the
NaN and infinity tests into the loop. The third variant is what the original
report did in S2 and S4: it kept the constructor and made it cheaper. The
last one was not tried there. It makes step 5 of the plan unnecessary.

`perf stat` for the double-double power series, per call:

| | Step 2 | Step 3 |
|---|---:|---:|
| Instructions | 137,000 | 52,400 |
| Branches | 22,700 | 5,550 |
| Cycles | 40,600 | 17,900 |

`perf` for the standard solver on `m1_full_100`. The operators no longer
appear, because they are inlined into the series and `ehat<DoubleDouble>`:

```text
step 2                                  step 3
20.00%  DoubleDouble::operator*         36.10%  ehat<DoubleDouble>
16.60%  ehat<DoubleDouble>              17.06%  ehat<double>
 9.27%  power_series<DoubleDouble>      14.87%  power_series<DoubleDouble>
 9.01%  DoubleDouble::operator+          6.64%  ComptonPowerSeries::sigma_E
 8.55%  ehat<double>                     4.29%  param_exp
 7.20%  DoubleDouble::operator/          3.38%  fma@plt
46.8%   all DoubleDouble operators       0%     all DoubleDouble operators
```

`ehat<double>` does no double-double arithmetic. Its share doubles only
because the whole run takes half as long.

### 3.4 Result

The committed version keeps the library's constructor where MACE calls it
directly. It is up to 3% slower on these branches than the best variant above.

| Matrix, solver | Branch | Step 2 (ns) | Step 3 (ns) |
|---|---|---:|---:|
| `m1_uniform_1`, hybrid | asymptotic, double-double | 1,990 | 653 |
| `m1_full_100`, hybrid | asymptotic, double-double | 2,801 | 930 |
| `m1_full_100`, standard | power series, double-double | 9,697 | 4,269 |

Speedup of the whole matrix over step 2:

| Matrix | Hybrid | Standard |
|---|---:|---:|
| `m1_uniform_0.01` | 1.74× | 1.76× |
| `m1_uniform_1` | 2.03× | 2.06× |
| `m1_uniform_25` | 1.61× | 1.85× |
| `m1_uniform_100` | 1.20× | 1.93× |
| `m1_uniform_200` | 1.13× | 2.06× |
| `m1_planck_100` | 1.18× | 1.89× |
| `m1_planck_dT_100` | 1.18× | 1.93× |
| `m1_full_100` | 1.16× | 1.96× |

The standard solver gains most at high temperature, where it relies on the
double-double power series. The hybrid uses Eq. (38) there instead.

At 1 keV the double-double fallback still takes 57% of the time. At
100 keV the hybrid now spends 44% in `pole_taylor_series`, part of Eq. (38).

### 3.5 Checks

* The port was compared with the library on 80 million random pairs of
  numbers, for every operation used. The pairs include near-total
  cancellation and values that overflow. All finite results are
  bit-identical, and a result is non-finite in one exactly when it is
  non-finite in the other.
* Accuracy check: all 643,024 points and all 16 matrices bit-identical.
* The snapshot tests pass against baseline snapshots, and all other tests
  pass.
* The header must not be compiled with `-ffast-math`, which would remove the
  rounding errors that it computes. This was already true of the library, but
  nothing enforced it. Now an `#error` stops the build under `-ffast-math`,
  `-Ofast` and an active `-fassociative-math`.

## Step 4. Form each product once in the asymptotic loop

*Original report: S3, extended. Values: bit-identical.*

### 4.1 Problem

At 1 keV the double-double asymptotic series is still the largest cost
(Section 3.4). Each term of its loop uses products such as
$(-\tau\alpha_\pm)^{n+1}P_n(\zeta_\pm)$ twice: once in the sum, and once
more to estimate the rounding error of the sum. The code computed them both
times. The compiler merges such repeats in double, but not all of them in
double-double.

The loop also converted small integers such as n + 1 and 2n + 3 to
double-double. Their lower half is zero, but it still went through every
multiplication and division.

### 4.2 Change

In `compton_kernel_asymptotic_series.cpp`, for the value and the derivative:

* each product is computed once, stored, and used in both places;
* the small integers stay `double`, where they are exact;
* in the derivative, (λ₊ − κ)/τ² is computed once before the loop.

### 4.3 Result

Double-double asymptotic calls (ns per call). "Products once" is the change
of the original report; the last column adds the other two points.

| | Step 3 | Products once | Step 4 |
|---|---:|---:|---:|
| σ, 1 keV | 653 | 609 | 603 |
| σ, 100 keV | 931 | 861 | 850 |
| dσ/dT, 1 keV | 731 | 678 | 667 |
| dσ/dT, 100 keV | 1,059 | 987 | 970 |

The gain is 8–9%. The original report measured 25% for this step, because its
double-double operations were still expensive; step 3 has already removed
most of that cost. The double series does not change (within 1%), as
expected.

Matrices at 25 keV and below are 1.02–1.05× faster. At 100 and 200 keV the
change is below 1%, because the double-double asymptotic series is a small
part of the time there.

### 4.4 Checks

Accuracy check: all 643,024 points and all 16 matrices bit-identical. The
snapshot tests and all other tests pass.

## Step 6. Compute the kinematics once per call

*Original report: S5, with a simpler design. Values: bit-identical.*

### 6.1 Problem

Every kernel method starts from the same quantities, computed from
(γ, γ′, ξ, τ): λ₊, ρ±, α±, ω², a. The solver needs α± to choose a method, so
it computed them, chose a method, and passed on only (E, E′, ξ, T). The
method then checked the inputs again and computed the same quantities a
second time. Callgrind, 40,000 evaluations of `m1_full_100` points:

| Calls per evaluation | Step 4 | Step 6 |
|---|---:|---:|
| Double kinematics, hybrid | 2.004 | 1.000 |
| Double kinematics, standard | 2.000 | 1.000 |

(Counted in copies of both versions in which the compiler may not inline
`compute_params`. Inlined calls are invisible to callgrind.)

One evaluation of the kinematics is a few square roots and divisions. That is
small next to a rational kernel call (760 ns), but not next to a double
asymptotic call (86 ns), which is the most frequent method in cold matrices.

### 6.2 Change

* A new struct, `KernelParams`, holds everything one evaluation needs: the
  inputs (E, E′, ξ, T), their dimensionless forms (γ, γ′, τ), and the
  kinematics. The kinematics stay in their own struct, `KershawParams`, as a
  member.
* `make_kernel_params` checks the inputs and computes the kinematics.
* Each solver builds the struct once and passes only that to its method
  choice and to the double methods. The two series and the rational kernel
  take it through `sigma_E_from_params` and `dsigma_E_dT_from_params`.
* The hybrid solver used to hand asymptotic points to the public function of
  the standard solver, which started again from the beginning. It now calls
  the standard solver's method choice directly.
* The hybrid solver had a shortcut that recognized some asymptotic points
  without computing the kinematics. They are now needed in any case, so the
  shortcut is removed.

The double-double series still computes its own kinematics in double-double,
because the double ones are not accurate enough for it.

The original commit passed an optional pointer through a second set of
functions, where "null" meant "not computed yet". This version has no
optional state, and is also faster (6.3).

### 6.3 Result

Hybrid solver, ns per call:

| Method | Matrix | σ: step 4 | original S5 | step 6 | dσ/dT: step 4 | step 6 |
|---|---|---:|---:|---:|---:|---:|
| Asymptotic, double | `m1_uniform_1` | 86 | 86 | 77 | 91 | 81 |
| Asymptotic, double | `m1_full_100` | 140 | 122 | 114 | 153 | 126 |
| Power series, double (short) | `m1_full_100` | 369 | 347 | 351 | 429 | 408 |
| Rational, Eq. (38) | `m1_full_100` | 763 | 762 | 766 | 941 | 944 |

The rational kernel does not change, because it already received the
kinematics.

Matrices, three alternating rounds (ms, median of the rounds; the original S5
is from a separate run of the same kind):

| Matrix | Hybrid: step 4 | original S5 | step 6 | Standard: step 4 | original S5 | step 6 |
|---|---:|---:|---:|---:|---:|---:|
| `m1_uniform_0.01` | 29.2 | 27.5 | 24.8 | 28.5 | 27.3 | 24.9 |
| `m1_uniform_1` | 31.2 | 29.7 | 27.7 | 30.4 | 29.4 | 27.8 |
| `m1_uniform_25` | 24.8 | 23.2 | 22.6 | 28.0 | 27.6 | 26.8 |
| `m1_uniform_100` | 32.3 | 32.0 | 31.5 | 61.2 | 60.7 | 60.0 |

The hybrid solver gains 1.13–1.18× at 1 keV and below, 1.10× at 25 keV, and
1.01–1.04× at 100 and 200 keV, where slower methods dominate.

Against the same change with separate arguments instead of the struct, the
five hybrid methods timed are within 1.5%.

### 6.4 Checks

Accuracy check: all 643,024 points and all 16 matrices bit-identical. The
snapshot tests and all other tests pass. 192 calls with an invalid or extreme
argument (NaN, infinite, zero, negative, |ξ| ≥ 1, very small, very large)
return the same results as before.

## Step 7. Stop zeroing the Ê table of every pole

*Original report: S6, with a simpler implementation. Values: bit-identical.*

### 7.1 Problem

Eq. (38) sums over eight poles. Where the closed form of S, T and U cancels,
they come from a Taylor series that needs Ê₂(x), Ê₃(x), … up to order 17 at
most. The code computes the needed orders by recurrence and keeps them in a
small local table of 18 complex numbers.

That table was set to zero every time it was created, up to eight times per
kernel call, although every entry is written before it is read.
`perf annotate` of the Taylor series, on the rational points of `m1_full_100`:

```text
    5.30 :   4499d3: rep stos %rax,%es:(%rdi)
```

`rep stos` is the processor's block-fill instruction. It runs from microcode
and has a start-up cost each time, so it is a poor choice for 288 bytes.
Leaving out the `{}` does not help: `std::complex` sets itself to zero in any
case.

### 7.2 Change

The table is now `static thread_local`: each thread zeroes it once and then
reuses it. The original commit avoided the zeroing with a small class around a
`union`. Both were timed (7.3), and the simpler one was kept.

### 7.3 Result

The same points with `perf stat`, before and after:

```text
            cycles          instructions     microcode operations   ns per call
step 6      6,936,530,163   17,133,130,255   982,537,904            766.6
step 7      5,142,155,985   16,867,542,167       632,962            567.5
```

The `rep stos` is gone. The kernel is 1.35× faster in this harness, but only
part of that reaches the matrices. The harness is an executable, and the
matrices run through the Python module, a shared library that is compiled
differently. With the `union` class the harness showed 671 ns, yet the
matrices are equally fast or slightly faster (ms, median of three alternating
rounds, hybrid solver):

| Matrix | Step 6 | `union` class | `thread_local` |
|---|---:|---:|---:|
| `m1_uniform_100` | 31.5 | 29.5 | 29.8 |
| `m1_uniform_200` | 27.8 | 25.1 | 25.5 |
| `m1_planck_dT_100` | 98.6 | 92.8 | 93.3 |
| `m1_full_100` | 258.5 | 240.3 | 242.4 |

Hybrid matrices at 100 and 200 keV are 1.05–1.09× faster. The standard solver
does not use Eq. (38), so its times do not change.

### 7.4 Checks

Accuracy check: all 643,024 points and all 16 matrices bit-identical. The
snapshot tests and all other tests pass.

## Step 8. Eq. (38) where the asymptotic series is inaccurate

*Original report: S8, reduced to its accuracy part; S7 is dropped. Values:
667 points of the hybrid solver change, all towards the exact value. The
standard solver is bit-identical.*

### 8.1 The original step no longer pays

At cold points the double asymptotic series fails where its terms cancel, and
the solvers repeat it in double-double. The original step used Eq. (38) there
instead, because it was cheaper. Steps 3 and 4 have since halved the cost of
the double-double series. Ported to the current code, the original step gives
(σ, ns per call at the points where the double series fails, including the
failed double attempt):

| | Before step 3 | Now | With Eq. (38) |
|---|---:|---:|---:|
| 1 keV | 1,988 | 587 | 763 |
| 100 keV | 2,796 | 812 | 685 |

and for the hybrid matrices (ms, median of three alternating rounds):

| Matrix | Now | With Eq. (38) |
|---|---:|---:|
| `m1_uniform_0.01` | 24.9 | 30.1 |
| `m1_uniform_1` | 27.6 | 35.5 |
| `m1_uniform_25` | 22.3 | 21.5 |
| `m1_uniform_100` | 29.7 | 29.9 |
| `m1_full_100` | 242.6 | 242.9 |

Steps 9 and 10 make Eq. (38) faster. The finished code of the first pass,
which contains all of them, is still only 1.02–1.05× faster than the current
code at 1 keV and below, and its dσ/dT calls there are slower (712 against
650 ns). So the speed part is dropped. S7, which only made Eq. (38) faster at
cold points, goes with it.

### 8.2 The accuracy problem

The original step also corrected wrong values, and that is worth keeping. The
double-double series was accepted up to a reported error of 0.5, and it
misses 1e-7 in two places:

* **Near the threshold**, τ·max(α₊, α₋) between about 0.025 and 0.035. The
  series diverges: its terms shrink, then grow again. If they start to grow
  before 1e-7 is reached, more digits do not help.
* **At very small γγ′a/τ²** (below about 1e-6, very soft photons). The terms
  cancel by more than double-double can hold.

In both cases the series reports the problem in its error estimate.

### 8.3 Change

If the asymptotic result reports a relative error of 1e-7 or more, the hybrid
solver evaluates Eq. (38) and uses it if that reports an error below 1e-7.
Everything else keeps its value.

### 8.4 Result

All changed points of the accuracy set, compared with 50-digit integrals of
the original kernel, Eq. (11a):

| | σ | dσ/dT |
|---|---:|---:|
| Points changed (of 643,024) | 121 | 546 |
| – closer to the exact value | 121 | 546 |
| Largest error, before | 3.9e-6 | 1.7e-5 |
| Largest error, after | 9.3e-11 | 2.8e-9 |
| Points wrong by more than 1e-7, before | 32 | 357 |
| Points wrong by more than 1e-7, after | 0 | 0 |

Another 46 derivatives report an error of 1e-7 or more with both methods and
keep the series value. Their largest error is 1.1e-5 either way.

Matrices change by at most 3e-11 of a significant cell, because these points
are rare in them (at most 0.2% of the recorded nodes, at 25 keV). Matrix times
are unchanged within 0.5%.

### 8.5 Checks

The accuracy check flags 65 dσ/dT points, as expected: its reference is the
old value, and all 65 are among the corrected points above. σ passes. With
this step accepted, the new values become the reference for later steps. Five
of the 24 snapshot tests compare hybrid values bit by bit and differ for the
same reason. All other tests pass, including four new ones that compare the
corrected points with exact values.

`check_accuracy.sh` always returned exit code 0, even when its log said that
a check had failed. This is fixed. The earlier steps are not affected: their
logs report a pass, and every value was bit-identical.

## Step 9. Inline the Taylor series into the pole loop

*Original report: S9, replaced by a much smaller change. Values: bit-identical.*

### 9.1 Problem

Eq. (38) handles its eight poles in a loop, and for most of them it calls the
function that sums the Taylor series. At 200 keV that function takes about
half of the matrix time (`perf record`, `m1_uniform_200`, hybrid solver,
through Python):

```text
48.21%  ComptonKernelRational::pole_taylor_series<false>
 8.12%  ehat<double>
 8.05%  ComptonKernelRational::evaluate<false>
```

Part of that time is spent waiting. A complex number is two 8-byte halves. The
code writes the halves separately, but GCC reads the number back as one
16-byte value. If the read follows shortly after the writes, the processor
cannot pass two writes on to one larger read, and it waits until both have
reached the cache. The counter for this event is `ld_blocks.store_forward`.

Sampling on that event shows where it happens (`perf record -e
ld_blocks.store_forward`, each sample assigned to the 16-byte read before it):

| Read | Share |
|---|---:|
| Ê table, in the sum of the Taylor series | 64% |
| ζ, at the start of `pole_taylor_series` | 11% |
| Other complex values, in the loop over the poles | 18% |

The first row in the assembly: the recurrence writes an entry of the table,
and the sum reads it shortly afterwards.

```text
7a804:  movsd  %xmm1,0x38(%rdx)      write one half
7a809:  movsd  %xmm6,0x30(%rdx)      write the other half
...
7a898:  movapd 0x20(%rdx),%xmm1      read both halves at once
```

### 9.2 Change

`pole_taylor_series` and `pole_terms` are marked
`[[gnu::always_inline]] inline`, so the compiler puts their code inside the
loop over the poles. GCC then reads the halves separately, as they were
written:

```text
89d35:  movsd  %xmm1,0x38(%rsi)      write one half
89d3a:  movsd  %xmm2,0x30(%rsi)      write the other half
...
89dda:  movsd  0x20(%r15),%xmm0      read one half
89de0:  movsd  0x28(%r15),%xmm1      read the other half
```

The mathematics and the order of the operations are the same.

To test that these reads are the cause, step 8 was also built without inlining
but with `-fno-tree-slp-vectorize` for this file, which stops GCC from joining
the halves (`m1_uniform_200`, 60 repetitions):

| Version | Cycles | Blocked reads | `m1_uniform_200` | `m1_full_100` |
|---|---:|---:|---:|---:|
| Step 8 | 6.50e9 | 46.4e6 | 25.5 ms | 243.0 ms |
| Step 8 with the flag | 5.72e9 | 3.7e6 | 22.1 ms | 218.3 ms |
| Step 9 (inline) | 5.73e9 | 0.06e6 | 22.3 ms | 218.6 ms |
| Step 9 with the flag | 5.72e9 | 1.5e6 | 22.2 ms | 218.4 ms |

The flag alone gives the same gain, so the gain comes from the reads and not
from saving the function call. Inlining was kept because the flag would also
turn off useful vector code in this file, which may matter with a newer target
architecture (step 12). How GCC reads the values is its own choice, so another
compiler or version may behave differently.

### 9.3 Result

`perf stat` for the same matrix, 60 repetitions:

```text
                                step 8           step 9
cycles                          6,504,454,510    5,727,306,128
instructions                   17,199,676,981   16,997,462,867
ld_blocks.store_forward            46,362,591           58,745
exe_activity.bound_on_loads       758,199,906      353,970,674
```

The instruction count is nearly the same (−1%), but the blocked reads are gone
and the cycles spent waiting for reads are halved. The run takes 12% fewer
cycles. In the profile, the Taylor series is now part of `evaluate`: 48.5%
together, against 56.3% for the two before.

The original S9 split the loop into stages (first set up all poles, then sum
all series), with about 110 more lines of code. It was timed next to smaller
versions (ms, median of three alternating rounds, hybrid solver):

| Version | Lines (+/−) | `m1_uniform_100` | `m1_uniform_200` | `m1_planck_dT_100` | `m1_full_100` |
|---|---:|---:|---:|---:|---:|
| Step 8 | | 29.7 | 25.6 | 93.6 | 242.6 |
| Inline (this step) | +6/−2 | 27.1 | 22.2 | 85.6 | 218.7 |
| Inline, and compute 1/ζ once | +16/−12 | 26.7 | 21.8 | 84.9 | 215.1 |
| Inline, and two loops with plain arrays | +57/−14 | 27.6 | 22.3 | 87.0 | 222.2 |
| Original S9 | +173/−61 | 26.5 | 20.9 | 84.1 | 213.4 |

Inlining gives most of the gain: 24 of the original's 29 ms on
`m1_full_100`. Splitting the loop in two without the rest of the original's
machinery is no better than inlining alone.

Hybrid matrices are 1.09–1.14× faster at 100 and 200 keV and 1.03× faster at
25 keV. The colder ones and the standard solver do not use Eq. (38), and their
times change by less than 1%.

### 9.4 Checks

Accuracy check: all 643,024 points and all 16 matrices bit-identical to
step 8. The 24 snapshot tests and all other tests pass.

## Step 10. Ê by the convergents of its continued fraction

*Original report: S10. Values: change at rounding level.*

### 10.1 Problem

The power series needs the scaled exponential integral
Ê_m(x) = eˣ E_m(x), which `ehat` computes from a continued fraction:

$$
\hat E_m(x)=\cfrac{1}{b_0+\cfrac{a_1}{b_1+\cfrac{a_2}{b_2+\cdots}}},\qquad
b_j=x+m+2j,\quad a_j=-(m+j-1)\,j .
$$

It is the largest single cost of the standard solver and the second largest
of the hybrid solver (`perf record`, `m1_full_100`, after step 9):

```text
standard   27.52%  ehat<DoubleDouble>
           16.76%  ehat<double>
            8.89%  dd_abs
hybrid     34.44%  ComptonKernelRational::evaluate<false>
           18.06%  ehat<double>
```

The code used the modified Lentz method. Each new term multiplies the result
by C·D, and both C and D need a division that waits for the division of the
previous term. Division is the slowest basic operation, and in double-double
it is several operations long. In double-double the stopping test also called
`dd_abs` for every term.

### 10.2 Change

The fraction cut off after term j is a ratio A_j/B_j, called a convergent.
Numerator and denominator follow the same recurrence:

$$
A_j=b_jA_{j-1}+a_jA_{j-2},\qquad B_j=b_jB_{j-1}+a_jB_{j-2}.
$$

A term now needs multiplications and additions only, and there is one
division at the end, Ê = B/A. Two details:

* **Stopping rule.** Lentz stops when the result changes by less than a
  tolerance, |f_j/f_{j−1} − 1| < tol with f_j = A_j/B_j. The rule and the
  tolerances are the same as before. The change is available without a
  division or a cancelling subtraction, because
  |A_jB_{j−1} − A_{j−1}B_j| = |a_1a_2⋯a_j|. The test becomes
  |a_1⋯a_j| < tol · A_{j−1}B_j.
* **Range.** A and B grow like factorials. When A passes 2²⁵⁶, all four
  numbers are multiplied by 2⁻²⁵⁶, which is exact.

The same code serves double and double-double. Unlike Lentz's method it
overflows for x above about 1e154. The kernels do not come near such values.

### 10.3 Result

`m1_full_100`, 10 repetitions. "Divider active" counts the cycles in which
the division unit is busy:

```text
                    standard                          hybrid
                    step 9           step 10          step 9           step 10
cycles              23,714,089,370   15,470,187,837   10,275,957,452   9,153,205,107
instructions        68,123,802,031   55,643,585,724   31,129,108,507   30,673,127,815
divider active       8,585,430,939    3,725,366,017    4,915,075,502   3,878,313,801

ehat<DoubleDouble>           27.5%            21.4%
ehat<double>                 16.8%             9.3%            18.1%            7.6%
```

The percentages are of a smaller total: `ehat<double>` takes 64% fewer cycles
in the standard solver and 62% fewer in the hybrid, and `ehat<DoubleDouble>`
takes 49% fewer.

Steed's method is another standard way to evaluate a continued fraction. It
needs one division per term and no rescaling. Matrix times (ms, median of
three alternating rounds):

| Matrix | Standard: step 9 | Steed | convergents | Hybrid: step 9 | Steed | convergents |
|---|---:|---:|---:|---:|---:|---:|
| `m1_uniform_25` | 26.7 | 25.1 | 22.1 | 21.5 | 20.8 | 19.9 |
| `m1_uniform_100` | 60.2 | 54.0 | 39.7 | 26.9 | 25.9 | 23.9 |
| `m1_uniform_200` | 60.4 | 55.1 | 41.1 | 22.2 | 21.8 | 20.9 |
| `m1_full_100` | 510.6 | 456.0 | 331.5 | 218.6 | 208.2 | 193.7 |

With the convergents, standard matrices at 100 and 200 keV are 1.46–1.54×
faster and hybrid ones 1.06–1.15×. At 25 keV the factors are 1.20 and 1.08.
The colder matrices do not use the power series and change by about 2% or
less.

### 10.4 Accuracy

**Ê itself.** Relative error at 3,000 random points (m from 1 to 400, x up to
1e5), against 60-digit values:

| | Double: median | 99% | max | Double-double: median | 99% | max |
|---|---:|---:|---:|---:|---:|---:|
| Lentz (before) | 1.9e-16 | 1.0e-13 | 2.7e-13 | 3.2e-32 | 1.9e-29 | 5.6e-29 |
| Convergents | 1.7e-16 | 9.8e-14 | 3.4e-13 | 2.6e-32 | 2.2e-29 | 9.2e-29 |

At two of the points both versions fail to converge and throw, as before.

**The kernels.** The accuracy check passes for both solvers. Points that
moved by more than 1e-10, out of 643,024:

| | Moved | Largest move | Outside the limit, before → after |
|---|---:|---:|---:|
| Hybrid σ | 710 | 7.5e-10 | 0 → 0 |
| Hybrid dσ/dT | 1,671 | 4.4e-8 | 0 → 0 |
| Standard σ | 34,403 | 8.3e-7 | 604 → 582 |
| Standard dσ/dT | 39,296 | 2.4e-6 | 1,122 → 1,127 |

The standard solver moves more because it accepts its double power series up
to an estimated error of 1e-7. There P₊ and P₋ nearly cancel, and that
magnifies a change in the last digit of Ê. To see whether the new values are
worse, 5,000 of the moved points of each kind were compared with 50-digit
integrals of the original kernel:

| Standard solver | Closer to exact | Median error | 99% | Above 1e-7 |
|---|---:|---:|---:|---:|
| σ | 51.2% | 8.2e-10 → 8.2e-10 | 1.5e-7 → 1.3e-7 | 82 → 72 |
| dσ/dT | 50.4% | 1.0e-9 → 1.1e-9 | 2.8e-7 → 2.3e-7 | 143 → 124 |

Half of the points improve and half get worse, so this is rounding noise and
not a loss of accuracy.

**The limit of the standard solver.** The same comparison at 10,000 random
points of the whole set shows how often a solver is off by more than 1e-7:

| | Before | After | Largest error, after |
|---|---:|---:|---:|
| Standard σ | 21 | 18 | 1.1e-6 |
| Standard dσ/dT | 54 | 52 | 1.4e-6 |
| Hybrid σ | 0 | 0 | 5.2e-8 |
| Hybrid dσ/dT | 9 | 9 | 8.2e-7 |

Nearly all of these points report an error below 1e-7. This was so before the
step, but it was not documented; `known_limitations.md` now says so.

**Matrices.** The largest change of a significant cell is 8e-12 (hybrid) and
1.6e-8 (standard), against a target of 1e-4.

### 10.5 Checks

All 1,089 tests pass, and the three OpenMP tests. Five of the 24 snapshot
tests compare hybrid values bit by bit and differ, as expected. With this
step accepted, the new values become the reference for later steps.

## Step 11. OpenMP: smaller tasks, no idle waiting

*Original report: section 5 (O1–O3), replaced by one simpler change. Values:
bit-identical, for every number of threads.*

### 11.1 Problem

Time of `m1_full_100` on more threads, before this step:

| Threads | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid (ms) | 193.7 | 98.2 | 51.4 | 28.6 | 22.4 | 21.6 |
| Standard (ms) | 331.9 | 167.0 | 105.5 | 59.8 | 49.4 | 49.5 |

Sixteen threads give a speedup of only 9.0 and 6.7, and the last four threads
add almost nothing.

To see why, the benchmark program got a `trace` command. It wraps the solver
and records which thread evaluates which part of the matrix, and when. The
library itself is not changed for this. `trace_summary.py` at 16 threads:

```text
                                       hybrid      standard
total time                             24.7 ms     50.1 ms
work, summed over the threads         216.0 ms    359.6 ms
threads busy on average                 8.8         7.2
serial chain of the slowest group      24.6 ms     50.0 ms
largest bin (g, g', angle)             14.4 ms     27.3 ms
largest E node of a bin                 1.2 ms      4.5 ms
```

There are two separate causes.

**1. A chain of large tasks.** The smallest task was one bin (g, g′, angle).
For each incoming group g, the target groups g′ are done one after another,
because the cutoff may stop the sequence. Each g′ waits for its slowest angle
bin, and the sum of these waits is the "serial chain". The matrix took exactly
as long as the longest chain. More threads cannot shorten that.

**2. Threads that wait instead of working.** The timeline of eight threads
(standard solver; one character is 1.5 ms, the digit is the incoming group, a
dot is idle):

```text
before                                              after
0  ......................................    0%     000000000011111300000000311111.   100%
1  222222222222222222333333311311111111..   96%     000000000000111300000000311111.   100%
2  00000000000033333233000000000000.00...   91%     11111111111111111111111111111..    96%
3  11111111111111111111111111111111111...   94%     222222222222222222222003311111.   100%
4  0000000000000000000000000000.....00...   80%     000000000001111300000000311110.   100%
5  00000000000033332330000000000011111111  100%     333333333333333333333333333333.    99%
6  0000000000000111111100000000000000000.   98%     0000000000..000000000000000000.    91%
7  3333333333333....33..3333333311111111.   80%     000000000000111300000000311111.   100%
```

Thread 0 did nothing at all. With GCC's OpenMP runtime, a thread that waits at
the end of a `taskloop` only runs tasks of that same loop (`GOMP_taskgroup_end`
in `libgomp/task.c`), while a thread at a barrier runs any task. Thread 0 creates the tasks for the groups
and then waits at the end of that loop. Once all groups had started, it had
nothing left that it was allowed to run. Threads 4 and 7 lose time in the same
way, waiting at the end of the loop over angle bins.

### 11.2 Change

* **Smaller tasks.** A bin is an integral over E, and its E nodes are
  independent. Each (angle bin, E node) pair is now a task. The largest one
  takes 1.2 ms (hybrid) or 4.5 ms (standard), instead of 14 and 27 ms, so
  the chain of target groups is short.
* **One flat loop.** The E nodes are the same for every angle bin, so one loop
  covers angle bins and nodes together. A thread that waits for the target
  group can now help with any of its nodes.
* **`parallel for schedule(dynamic, 1)`** for the loop over incoming groups,
  instead of a `taskloop`. No thread creates these groups as tasks and waits
  for them. A thread that finds no further group goes to the barrier at the end
  of the loop, where it may run any task.

The first version kept the `taskloop` and added `nogroup`, which also lets the
creating thread go to the barrier. It is as fast, but it fails with few
threads: GCC runs a whole `taskloop` on one thread if it would bring the queue
above 64 tasks per thread. With more groups than that, and an inner loop that
is also over the limit, nothing ran in parallel. Two threads, 16 angle bins,
low orders (seconds):

| Groups | Step 10 | `taskloop nogroup` | `parallel for` (this step) |
|---:|---:|---:|---:|
| 120 | 0.92 | 0.91 | 0.92 |
| 136 | 1.20 | 2.54 | 1.13 |

A `parallel for` does not queue the groups, so the limit does not apply to
them.

The E quadrature chooses its nodes from the group edges and the temperature,
never from the values of the integrand. So the code runs the quadrature once
to collect the nodes, evaluates them in parallel, and runs it again with the
computed values. The sums are formed in the same order as before, and the
result does not depend on the number of threads.

In the code: `determine_E_nodes` collects the nodes,
`evaluate_integrand_at_E_nodes` is the parallel loop, and
`integrate_E_from_node_values` is the quadrature of the computed values.
`compute_group_pair` combines them for one (g, g′).
`compute_matrix_impl` keeps the loop over g and the walk over the target
groups.

### 11.3 Result

`m1_full_100`, median of three alternating rounds:

| Threads | Hybrid: before | after | speedup over 1 thread | Standard: before | after | speedup over 1 thread |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 193.7 | 193.8 | 1.0 | 331.9 | 331.6 | 1.0 |
| 2 | 98.2 | 97.6 | 2.0 | 167.0 | 166.7 | 2.0 |
| 4 | 51.4 | 49.5 | 3.9 | 105.5 | 84.9 | 3.9 |
| 8 | 28.6 | 25.5 | 7.6 | 59.8 | 43.7 | 7.6 |
| 12 | 22.4 | 17.4 | 11.1 | 49.4 | 29.6 | 11.2 |
| 16 | 21.6 | 13.3 | 14.6 | 49.5 | 22.5 | 14.7 |

In the trace, 15.5 (hybrid) and 15.4 (standard) of the 16 threads are now
busy on average.

Other small matrices at 16 threads (ms):

| Matrix | Solver | Before | After | Faster by |
|---|---|---:|---:|---:|
| `m1_uniform_1` | hybrid | 4.8 | 3.0 | 1.6× |
| `m1_uniform_100` | hybrid | 3.4 | 2.3 | 1.5× |
| `m1_uniform_100` | standard | 6.4 | 3.4 | 1.9× |
| `m1_planck_dT_100` | hybrid | 10.6 | 7.1 | 1.5× |
| `m1_planck_dT_100` | standard | 22.3 | 10.4 | 2.1× |

Matrices with 16 or 32 groups and 8 angle bins, at 16 threads (seconds; best of
two runs, the original code ran once):

| Matrix | Solver | Original code | Step 10 | Step 11 | This step | All steps |
|---|---|---:|---:|---:|---:|---:|
| `m2g32_sigma_1` | hybrid | 1.73 | 0.640 | 0.609 | 1.05× | 2.8× |
| | standard | 1.71 | 0.637 | 0.608 | 1.05× | 2.8× |
| `m2g32_sigma_100` | hybrid | 7.23 | 3.34 | 3.28 | 1.02× | 2.2× |
| | standard | 25.0 | 6.71 | 6.67 | 1.01× | 3.8× |
| `m2g16_dT_100` | hybrid | 8.36 | 3.43 | 3.19 | 1.07× | 2.6× |
| | standard | 27.0 | 7.20 | 6.47 | 1.11× | 4.2× |

With this many groups there were already enough tasks, so this step adds
little. The gain comes from the faster kernels of the earlier steps.

Still larger matrices do not change (seconds, 16 threads):

| Matrix | Solver | Step 10 | Step 11 |
|---|---|---:|---:|
| `m2g64_sigma_1` | hybrid | 1.50 | 1.48 |
| `m2g64_sigma_100` | hybrid | 12.51 | 12.42 |
| | standard | 25.67 | 25.75 |
| `m2g64_dT_100` | hybrid | 47.41 | 46.95 |
| `m2g128_sigma_1` | hybrid | 4.54 | 4.52 |
| `m2g128_sigma_100` | hybrid | 48.44 | 48.21 |
| | standard | 100.39 | 100.33 |
| `m2g256_sigma_1` | hybrid | 15.20 | 15.19 |
| `m2g256_sigma_100` | hybrid | 190.8 | 190.5 |

`m2g64_sigma_100` (hybrid) takes 198.1 s on one thread, so 16 threads are
15.9× faster.

How much each of the two changes gives, measured with the `nogroup` version
(ms; two values are two rounds that differed):

| Matrix | Threads | Solver | Before | Only `nogroup` | Only E-node tasks | Both |
|---|---:|---|---:|---:|---:|---:|
| `m1_full_100` | 16 | hybrid | 21.5 | 21.5 | 14.0 | 13.2 |
| | 16 | standard | 49.4 | 49.4 | 23.9 | 22.3 |
| | 8 | hybrid | 28.3–30.5 | 28.2 | 26.0 | 25.5 |
| | 8 | standard | 54.2 | 50.2 | 45.5–48.9 | 43.7 |
| `m2g16_dT_100` | 16 | standard | 7,217 | 6,827 | 6,880 | 6,493 |

On 16 threads the small matrix gains about 90% or more from the E-node tasks.
`nogroup` alone frees a thread, but there is no task for it: at most
4 groups × 4 angle bins = 16 tasks exist at a time, and each g′ waits for its
slowest one.

The original report used three changes. All variants were timed here, for
`m1_full_100` at 16 threads (ms):

| Version | Hybrid | Standard |
|---|---:|---:|
| Before | 21.6 | 49.5 |
| O1: all bins of a group in one loop when there is no cutoff | 18.7 | 34.1 |
| O1, O2 and O3 (the original) | 14.5 | 26.0 |
| O3 alone: E nodes as tasks inside each bin | 15.1 | 25.9 |
| O3 alone, with `nogroup` | 14.6 | 24.9 |
| Flat loop with `nogroup` | 13.3 | 22.5 |
| Flat loop with `parallel for` over the groups (this step) | 13.2 | 22.3 |

Once the tasks are small, O1 and O2 are not needed. With all three,
`m2g32_sigma_1` was also 6–7% slower than before. The version kept here is
faster than the original.

### 11.4 Checks

Accuracy check: all 643,024 points and all 16 matrices bit-identical to
step 10. All matrices timed above have the same checksum for every version
and number of threads. The 24 snapshot tests and all other tests pass,
including the one that compares the matrix for 1 and 4 threads bit by bit.
Serial times are unchanged, so the table at the top gets no new column.

## Step 12. Compile for the local CPU by default

This step changes no code in `src/`, only the compiler flags. It also repairs
two tests that the new flag exposed.

### 12.1 Problem

Until now the build ran on any x86-64 CPU, so the compiler could only use
instructions from 2003. A fused multiply-add, `x*y + z` with one rounding, is
not among them. The double-double product needs it to get the rounding error
of `x*y`:

```cpp
r = x * y;
e = std::fma(x, y, -r);
```

In that portable build every `std::fma` is a call to the C library. The call
stub alone takes (`perf record`, one thread):

| Matrix | Solver | `fma@plt` |
|---|---|---:|
| `m1_uniform_1` | hybrid | 4.3% |
| `m1_uniform_100` | hybrid | 0.9% |
| `m1_uniform_100` | standard | 5.6% |

The binary has 325 such calls. The time inside the library function comes on
top of this.

### 12.2 Change

With `-march=native` the compiler may use every instruction of the CPU it runs
on, including FMA. `CMakeLists.txt` now sets it by default:

```cmake
option(COMPTON_NATIVE "Compile for the CPU of this machine" ON)
if(COMPTON_NATIVE)
    add_compile_options(-march=native)
endif()
```

The binary then has no call to `fma` and about 1,400 FMA instructions.
`-C cmake.define.COMPTON_NATIVE=OFF` gives the portable build of before.

- **The build belongs to one type of CPU.** A build made on a newer node can
  stop with an illegal instruction on an older one.
- **It does not build on the benchmark node with the system assembler.** There
  `native` means `sapphirerapids`, and GCC 15.1 emits half-precision
  instructions (`vmovw`) that binutils 2.35.2 does not know. It needs a newer
  assembler or `-C cmake.define.CMAKE_CXX_FLAGS=-mno-avx512fp16`. On the login
  node (`icelake-server`) it builds without any extra flag.
- `benchmarks/performance/build_tree.sh` uses `COMPTON_NATIVE=OFF`. The
  reference values of the accuracy check come from a portable build, so later
  steps can still be compared bit by bit.

The original kept the portable build as the default and added an option
`COMPTON_TARGET_ARCH` together with `-ffp-contract=off`, see 12.4.

### 12.3 Result

The times were measured on the benchmark node, so all `native` columns are with
`-mno-avx512fp16`.

One thread, median of three rounds. Repeated runs differ by up to 2.5%:

| Matrix | Hybrid: portable (ms) | native (ms) | Change | Standard: portable (ms) | native (ms) | Change |
|---|---:|---:|---:|---:|---:|---:|
| `m1_uniform_0.01` | 25.0 | 24.2 | −3% | 25.0 | 24.4 | −2% |
| `m1_uniform_1` | 27.7 | 25.9 | −6% | 27.7 | 26.1 | −6% |
| `m1_uniform_25` | 20.1 | 18.5 | −8% | 22.3 | 20.2 | −10% |
| `m1_uniform_100` | 24.2 | 22.7 | −6% | 39.9 | 34.9 | −13% |
| `m1_uniform_200` | 21.2 | 19.8 | −6% | 41.3 | 35.5 | −14% |
| `m1_planck_100` | 23.4 | 22.0 | −6% | 36.3 | 31.9 | −12% |
| `m1_planck_dT_100` | 76.5 | 72.1 | −6% | 124.6 | 107.9 | −13% |
| `m1_full_100` | 193.6 | 180.2 | −7% | 331.8 | 286.8 | −14% |

At 16 threads:

| Matrix | Hybrid: portable (ms) | native (ms) | Change | Standard: portable (ms) | native (ms) | Change |
|---|---:|---:|---:|---:|---:|---:|
| `m2g32_sigma_1` | 608 | 577 | −5% | 619 | 584 | −6% |
| `m2g16_sigma_100` | 903 | 821 | −9% | 1789 | 1520 | −15% |

`perf stat`, cycles and instructions in units of 10⁹:

| Matrix | Solver | Cycles: portable | native | Instructions: portable | native |
|---|---|---:|---:|---:|---:|
| `m1_uniform_1` | hybrid | 6.91 | 6.44 | 22.77 | 14.72 |
| `m1_uniform_100` | hybrid | 6.03 | 5.62 | 19.61 | 14.43 |
| `m1_uniform_100` | standard | 6.73 | 5.87 | 23.36 | 13.78 |

Other targets, change from the portable build on one thread:

| Matrix | Solver | native | native without AVX-512 | `x86-64-v3` | `x86-64-v4` |
|---|---|---:|---:|---:|---:|
| `m1_uniform_1` | hybrid | −7% | −4% | −14% | −5% |
| | standard | −6% | −4% | −14% | −5% |
| `m1_uniform_25` | hybrid | −8% | −4% | −11% | +3% |
| | standard | −9% | −8% | −13% | −8% |
| `m1_uniform_100` | hybrid | −6% | −6% | −8% | +24% |
| | standard | −13% | −11% | −14% | −12% |
| `m1_uniform_200` | hybrid | −6% | −6% | −8% | +29% |
| | standard | −14% | −12% | −15% | −14% |
| `m1_full_100` | hybrid | −7% | −7% | −9% | +24% |
| | standard | −14% | −11% | −15% | −13% |

- **`x86-64-v3`** (AVX2 and FMA, no AVX-512) is 1–8 percentage points faster
  than `native` on this node, and runs on every CPU since about 2015.
  `native` was chosen because the difference is small and it adapts to the
  CPU by itself.
- **`x86-64-v4`** (AVX-512) slows the hybrid solver down by about 25% at
  100–200 keV. It executes fewer instructions but needs more cycles. The extra
  time is in the rational approximation and in the complex Ê. I did not find
  the reason. `native` does not have this problem.

`-ffast-math` stays excluded. It allows the compiler to reorder sums, which
destroys the double-double arithmetic, and `double_double.hpp` refuses to
compile with it.

### 12.4 Accuracy

In the native build the compiler also turns
ordinary `x*y + z` expressions into one FMA (contraction). This saves a
rounding, so results change in the last digits. `-ffp-contract=off` forbids it
and gives results bit-identical to the portable build, but then the hybrid
solver gains nothing at 100–200 keV (−1% to +3%).

For the native build the accuracy check passes.
Compared with the portable build, over 643,024 points per solver and operation:

| Solver | Operation | Points that moved by more than 1e-10 | Largest change | Points outside the tolerance: portable | native |
|---|---|---:|---:|---:|---:|
| hybrid | σ | 9,082 | 8.6e-8 | 0 | 0 |
| hybrid | dσ/dT | 10,007 | 5.6e-7 | 6 | 6 |
| standard | σ | 42,590 | 1.8e-6 | 641 | 478 |
| standard | dσ/dT | 49,194 | 2.1e-6 | 1587 | 1447 |

The largest change of a significant matrix element is 7.4e-8, far below the
target of 1e-4.

### 12.5 Two tests that compared rounding noise

With the native build two tests failed, `TestFullDerivative::test_fd[Wien-1.0]`
and `TestShiftedWeightKernelMatrix::test_dsigma_dT_vs_fd[Wien-1.0]`, both with
a 30% error. They compare dσ/dT with a finite difference,
(σ(T+h) − σ(T−h)) / 2h with h = 10⁻⁵ T.

The derivative is right and the finite difference is wrong. The failing row is
the lowest group at 1 keV, where σ barely depends on T:
T·(dσ/dT)/σ = −1.3e-4. Between T−h and T+h, σ changes by a relative 2.7e-9.
The computed σ itself carries rounding errors of about 1e-9, so most of the
digits of the difference are noise. dσ/dT differs by at most 1.2e-9 between
the two builds.

The portable build has the same 30% error. The tests did not see it because
they skip rows below 1e-35, and there both values of this row were just below
(7.7e-36 and 9.99e-36). In the native build the finite difference became
1.10e-35, so the row was compared.

Largest row error over both weight functions of `test_fd`, at 1 keV and with no
row skipped:

| h / T | Portable | native |
|---:|---:|---:|
| 1e-2 | 5.9e-4 | 5.9e-4 |
| 3e-3 | 5.4e-4 | 5.4e-4 |
| 1e-3 | 3.3e-3 | 5.4e-4 |
| 1e-4 | 6.4e-3 | 1.2e-2 |
| 1e-5 (before) | 2.3e-1 | 3.0e-1 |

Both tests now use h = 3·10⁻³ T and skip only rows below 1e-40, so this row is
compared in every build. The tolerance of 5e-3 is unchanged. At the new step
the largest error in either test, at 1, 10 and 100 keV, is 5.4e-4.

### 12.6 Checks

| Build | Passed | Skipped | Failed | OpenMP tests |
|---|---:|---:|---:|---:|
| portable | 1,089 | 66 | 0 | 3 passed |
| native | 1,097 | 58 | 0 | 3 passed |

The 8 tests that are no longer skipped compare with the direct quadrature.
They skip when the quadrature's own error estimate is too large, and rounding
moves that estimate across the limit.

The 24 snapshot tests compare bit by bit with files that a portable build wrote.
The portable build passes all of them. The native build fails most of them, as it
must when rounding changes. The files are not in the repository, so without
them these tests are skipped. For a native build they have to be written again.

The tests of the native build were run on two builds: one made on the benchmark
node with `-mno-avx512fp16` and one made on the login node with the defaults.

## Step 13. Two passes instead of three for the full dσ/dT

### 13.1 Problem

`compute_dsigma_dT_matrix` differentiates

σ = (2π/D) ∫ w(E,T) K(E,T) dE, with D = ∫ w(E,T) dE,

where K is the kernel integrated over E′ and ξ. It computed three matrices, one
for each term of the quotient rule:

1. ∂K/∂T with the weight w,
2. K with the weight w · ∂ln w/∂T,
3. K with the weight w, which is then multiplied by (dD/dT)/D.

Terms 2 and 3 evaluate the same K at the same points. Calls counted with
`callgrind` for one `m1_planck_dT_100`:

| Function | Calls | Distinct points | Instructions, hybrid | Instructions, standard |
|---|---:|---:|---:|---:|
| `sigma_E` | 133,632 | 66,816 | 615 M | 1028 M |
| `dsigma_E_dT` | 66,816 | 66,816 | 400 M | 757 M |

One of the two `sigma_E` passes is 30% (hybrid) and 28% (standard) of the whole
computation, so removing it should give a factor of about 1.4.

### 13.2 Change

Write σ with the normalized weight p = w/D. The product rule has two terms:

σ = 2π ∫ p K dE

dσ/dT = 2π ∫ (p · ∂K/∂T + ∂p/∂T · K) dE, with
∂p/∂T = p · (∂ln w/∂T − (dD/dT)/D)

∂p/∂T depends only on E and the group. The second term is therefore an ordinary
σ matrix with another weight, and terms 2 and 3 become one pass.

In the code, `compute_matrix_impl` now takes the weight as an argument, in the
same way as it takes the kernel function: `weight_at_E_nodes` or
`weight_derivative_at_E_nodes`. The weights are computed once per group. Before,
∂ln w/∂T was evaluated at every (E, E′, ξ) point, 66,816 times instead of 48.
The class `WeightDerivMultiplier` and the loop that combined the three matrices
are gone.

The original kept terms 2 and 3 apart and let one pass return two matrices
through an optional output argument in three functions.

### 13.3 Result

One thread and 16 threads, median of three rounds (`m2g16_dT_100`: two):

| Matrix | Build | Threads | Hybrid: before (ms) | after (ms) | Faster by | Standard: before (ms) | after (ms) | Faster by |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `m1_planck_dT_100` | native | 1 | 72.1 | 49.5 | 1.46× | 107.9 | 75.7 | 1.43× |
| | portable | 1 | 76.3 | 52.5 | 1.45× | 124.4 | 87.7 | 1.42× |
| | native | 16 | 6.8 | 4.6 | 1.48× | 9.2 | 6.4 | 1.44× |
| | portable | 16 | 7.1 | 4.8 | 1.47× | 10.3 | 7.1 | 1.44× |
| `m2g16_dT_100` | portable | 16 | 3235 | 2199 | 1.47× | 6465 | 4590 | 1.41× |

`callgrind` after the change: 66,816 calls of `sigma_E` and 66,816 of
`dsigma_E_dT`. σ matrices do not change in time.

One pass is possible in principle, because `sigma_E` and `dsigma_E_dT` share
much of their work. It needs a kernel function that returns both, which is a
larger change in every solver. It stays in `todo.md`.

### 13.4 Accuracy

The kernels and all σ matrices are bit-identical to step 12. The full dσ/dT
changes by rounding, because the sums are formed in another order. Largest
relative change of an element larger than 1e-3 of the matrix maximum, for 7
groups from 0.1 to 300 keV, 4 angle bins and T = 0.1, 1, 10 and 100 keV:

| Weight | Hybrid | Standard |
|---|---:|---:|
| uniform | 0 | 0 |
| capped Planck | 1.0e-13 | 1.4e-13 |
| capped Wien | 2.1e-13 | 2.1e-13 |
| Planck | 4.1e-13 | 4.1e-13 |
| Wien | 4.1e-13 | 4.1e-13 |

Over all elements, the change is at most 1.2e-14 of the sum of the absolute
values in its row.

### 13.5 Checks

The accuracy check passes, and so do all tests: portable 1,089 passed and 66
skipped, native 1,097 passed and 58 skipped, 3 OpenMP tests each. These include
the finite-difference tests of the full dσ/dT from step 12. `clang-tidy` has no
findings. Of the 24 snapshot tests 23 pass. The other one contains full dσ/dT
matrices, where 50 numbers changed by at most 9e-15.

## Step 14. σ and dσ/dT in one sweep, with the cutoff

### 14.1 Problem

After step 13 the full dσ/dT takes two sweeps over the quadrature points, one
with ∂Σ_E/∂T and one with Σ_E. A caller who also needs σ pays for a third one.
All three visit the same points. Calls counted with `callgrind` for σ and dσ/dT
of the `m1_planck` matrix at 100 keV (portable build):

| Function | Calls | Distinct points | Instructions, hybrid | Instructions, standard |
|---|---:|---:|---:|---:|
| `sigma_E` | 133,632 | 66,816 | 615 M | 1028 M |
| `dsigma_E_dT` | 66,816 | 66,816 | 400 M | 757 M |

Every method for ∂Σ_E/∂T already sums the series of Σ_E on the way. For example,
term n of the asymptotic series for ∂Σ_E/∂T is term n of Σ_E times
(λ₊ − κ)/τ² + (n − 2)/τ. So one evaluation can return both values.

`compute_dsigma_dT_matrix` also had no cutoff and computed every pair of groups.

### 14.2 Change

One function replaces `compute_sigma_matrix`, `compute_dsigma_dT_matrix` and
`compute_kernel_derivative_contribution` of `ComptonMultigroupKernel`:

```python
sigma, dsigma_dT = multigroup.compute_sigma_and_dsigma_dT(kernel, num_angle_bins=4, T=T)
```

**Matrices.** With the kernel K integrated over E′ and ξ, and p = w/D,

σ = 2π ∫ p K dE

dσ/dT = 2π ∫ (p · ∂K/∂T + ∂p/∂T · K) dE

The integrals over ξ, E′ and E now sum the pair (Σ_E, ∂Σ_E/∂T). The nodes depend
only on E, T and the group, not on the integrand, so both values can share them.
At each E node K and ∂K/∂T are combined with the two weights of step 13.

**Kernels.** The solvers have a new function `sigma_E_and_dsigma_E_dT`. The
rational kernel and both series each had one loop for Σ_E and a second one for
∂Σ_E/∂T. Each now has one loop that always computes both. `sigma_E` and
`dsigma_E_dT` still exist and return one of the two values.

The solvers choose the method once for both values. A series in double precision is
accepted only if both reported errors are below the tolerance. Otherwise both
values go to the next method: double-double in the standard solver, Eq. (38) in
the hybrid one. The one exception is the asymptotic series of the hybrid solver.
If it misses its tolerance, Eq. (38) is evaluated too, and each value is taken from
the method that reports the smaller error.

**Cutoff.** `cutoff_ratio` (default 1e-8) now applies to both matrices. Going
outward from the diagonal, a direction ends after the first group whose σ, summed
over angles, is below `cutoff_ratio` times the diagonal. The test uses σ because
dσ/dT changes sign: one small element does not mean that the next ones are small.

### 14.3 What the cutoff loses

Measured before the change with 32 groups from 0.1 to 1000 keV, Planck and uniform
weights. In all ten matrices σ falls steadily away from the diagonal once it is
below 1e-3 of it.

| T (keV) | 0.1 | 1 | 10 | 100 | 500 |
|---|---:|---:|---:|---:|---:|
| Group pairs computed | 16–17% | 21–22% | 38% | 73% | 92% |

The skipped part of dσ/dT is at most 4e-9 of the sum of |dσ/dT| over the row (1e-8
for 96 groups), and at most 4e-7 within one angle bin. The goal for matrices is
1e-4.

### 14.4 Result

Native build, 16 threads, 8 angle bins, default quadrature orders, median of three
alternating rounds, in milliseconds. "Before" is commit `d30d381`, where σ uses
the cutoff and dσ/dT does not.

| Groups | T (keV) | Solver | Before: σ | Before: dσ/dT | Now: both | Both, faster by | Only dσ/dT needed, faster by | Only σ needed, slower by |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | 1 | hybrid | 255 | 994 | 332 | 3.8× | 3.0× | 1.30× |
| |  | standard | 255 | 968 | 331 | 3.7× | 2.9× | 1.30× |
| 16 | 10 | hybrid | 330 | 1024 | 442 | 3.1× | 2.3× | 1.34× |
| |  | standard | 348 | 1028 | 441 | 3.1× | 2.3× | 1.27× |
| 16 | 100 | hybrid | 821 | 2062 | 1087 | 2.7× | 1.9× | 1.32× |
| |  | standard | 1503 | 3826 | 2237 | 2.4× | 1.7× | 1.49× |
| 32 | 1 | hybrid | 576 | 3024 | 722 | 5.0× | 4.2× | 1.25× |
| |  | standard | 586 | 3073 | 733 | 5.0× | 4.2× | 1.25× |
| 32 | 10 | hybrid | 947 | 3546 | 1295 | 3.5× | 2.7× | 1.37× |
| |  | standard | 955 | 3563 | 1271 | 3.6× | 2.8× | 1.33× |
| 32 | 100 | hybrid | 2978 | 7722 | 3953 | 2.7× | 2.0× | 1.33× |
| |  | standard | 5598 | 14564 | 8355 | 2.4× | 1.7× | 1.49× |

The single sweep alone, with `cutoff_ratio=None` in both versions, gives 2.2–2.5×
in all of these cases (one round for the new version). The rest is the cutoff, which
helps most in cold matrices.

On one thread (`m1_planck`, no cutoff):

| T (keV) | Solver | Before: σ | Before: dσ/dT | Now: both | Faster by |
|---:|---|---:|---:|---:|---:|
| 1 | hybrid | 27.3 | 56.6 | 35.0 | 2.40× |
| | standard | 27.6 | 56.9 | 34.8 | 2.43× |
| 100 | hybrid | 21.9 | 49.5 | 28.8 | 2.48× |
| | standard | 31.6 | 75.6 | 45.4 | 2.36× |

`callgrind` after the change: 66,816 kernel calls with 422 M instructions (hybrid)
and 800 M (standard). That is 5–6% more than `dsigma_E_dT` alone, and 42% (hybrid)
and 45% (standard) of the three sweeps before.

Time per point on one core for the points of `m1_planck_100`, portable build:

| Solver | Before: `sigma_E` (ns) | Before: `dsigma_E_dT` (ns) | Before: both (ns) | Now: any of the three (ns) |
|---|---:|---:|---:|---:|
| hybrid | 327 | 407 | 733 | 418 |
| standard | 521 | 748 | 1269 | 779 |

A caller who only needs `sigma_E` pays for both values: 1.3× (hybrid) and 1.5×
(standard) of the time before.

### 14.5 What went wrong on the way

**Order of the panels.** The first version gave wrong matrices although all
kernel values were right. `integrate_E` added its panels as `left + middle +
right`, and the integral over stored node values relies on the panels being
visited in this order. C++ does not fix the order in which the operands of `+`
are evaluated. For `double`, GCC went from left to right. For the pair type,
whose `+` is a function call, it went from right to left. The panels are now
added in separate statements, so the order no longer depends on the compiler.

**Too much bookkeeping.** An earlier version could compute Σ_E, ∂Σ_E/∂T or both,
and ended, accepted and retried each value on its own. That kept all values
bit-identical to step 13 and single `sigma_E` calls cheap. But the matrices always need
both values, and they are not faster with it. It was removed.

**Choosing by the reported error at hot points.** For the hot points, too, we tried
to take each value from the method with the smaller reported error. This gave 22
derivatives with errors above 1e-7, up to 3e-6, because the power series reports too
small an error where P₊ − P₋ cancels. At hot points both values therefore come from
the same method.

### 14.6 Accuracy

Values are no longer bit-identical to step 13, because the method is now chosen for
both values together, and so is the number of terms in the power series. At the
643,024 accuracy points (portable build):

| Solver | Value | Bit-identical | Moved by more than 1e-10 |
|---|---|---:|---:|
| hybrid | Σ_E | 582,250 | 656 |
| | ∂Σ_E/∂T | 643,001 | 23 |
| standard | Σ_E | 488,797 | 36,580 |
| | ∂Σ_E/∂T | 643,016 | 8 |

The moved points were compared with 50-digit integrals, all of them except for Σ_E
of the standard solver, where 699 were sampled:

| Solver | Value | Points checked | Largest error before | Largest error now |
|---|---|---:|---:|---:|
| hybrid | Σ_E | 643 | 7.5e-8 | 4.9e-9 |
| | ∂Σ_E/∂T | 23 | 1.1e-5 | 1.3e-8 |
| standard | Σ_E | 699 | 2.3e-6 | 6.5e-8 |
| | ∂Σ_E/∂T | 8 | 7.6e-8 | 2.8e-10 |

So no checked point has an error above 1e-7 now. In the standard solver 13 sampled
points became slightly worse, up to 6.5e-8. The first row leaves out 13 values
between 1e-305 and 1e-290, next to the underflow limit, whose errors fell from at
most 3e-4 to 5e-12.

The accuracy check reports 5 new points outside the tolerance, all ∂Σ_E/∂T of the
hybrid solver. Its reference there is the old value, and the old value was wrong:
the errors against the 50-digit integrals fell from up to 9.3e-6 to below 5e-9. For Σ_E of
the standard solver the number of points outside fell from 669 to 53.

**Matrices.** The largest change of any element above 1e-3 of the matrix maximum is
1.7e-8. For 7 groups from 0.1 to 300 keV, 4 angle bins, five weight functions,
T = 0.1, 1, 10 and 100 keV and no cutoff, σ changes by at most 8.8e-9 and dσ/dT by
at most 5.4e-9. The goal for matrices is 1e-4.

### 14.7 Checks

All tests pass: portable 1,094 passed and 66 skipped, native 1,102 passed and 58
skipped, 3 OpenMP tests each. The OpenMP test now compares both matrices on 1 and 4
threads, bit by bit. `clang-tidy` has no findings.

New tests check that the joint kernel call returns the values of the separate
calls, that both matrices skip the same groups, that the computed elements do not
change with the cutoff, and that less than 1e-7 of a row is lost. The test that
compared the full derivative with `compute_kernel_derivative_contribution` for a
uniform weight now compares it with a finite difference of σ. The test that dσ/dT
ignores the cutoff is gone, and so is the snapshot of
`compute_kernel_derivative_contribution`. The test that a rejected power series sends
one value to Eq. (38) now expects both values to go there.

Of the remaining 23 snapshot tests 15 pass. The other 8 compare matrices and
hybrid kernel results bit by bit with step 10. Their matrix elements differ by
at most 1e-8 and their Σ_E values by at most 2.4e-8. Of the 11,097 ∂Σ_E/∂T
values 5 differ, by at most 8.9e-7. That one had an error of 8.9e-7 before and
has 1e-11 now.

## Step 15. Release the Python GIL (dropped)

MACE is meant to be called from a single Python thread, and parallel
computations belong in separate processes. Releasing the GIL would only help
several Python threads. It was tried and works, but a single matrix, or a loop
over temperatures, does not get faster (16 matrices of 4 groups: 805 ms before,
807 ms after), because OpenMP already uses all cores. Nothing was changed.

## Step 16. E′ window of the most forward angle bin

The original report changed the quadrature in four ways (Q1 to Q4), all to make
the default settings accurate. Here they are separate steps. This is the first.

### 16.1 Problem

For one incoming energy E and one angle bin, the integral over E′ puts its points
in a window around the Compton ridge. At an angle ξ the ridge is centred at the
cold Compton energy E′_c(ξ) with thermal width σ(ξ), and the window should cover
E′_c ± kσ for every ξ of the bin (k = `ep_k_cut` = 5).

The upper end was taken as the larger value at the two *edges* of the bin. With
u = 1 − ξ, γ = E/mc² and τ = kT/mc², near the forward direction

$$
E'_c + k\sigma \approx E\left(1 - \gamma u + k\sqrt{2\tau u}\right).
$$

This rises from E at u = 0, because the width grows like √u, and falls later
because of the recoil. The maximum is inside the bin when the bin is wide enough,
and then both edges miss it: the window ends at E, the value at ξ = 1. (The code
ends the last bin at ξ = 1 − 1e-10, where the width is a fraction of a meV.)

The measurement: integral of Σ_E over the most forward of 100 bins at fixed E, for
E′ from E to 1.14 E, against the same integral summed over 40 or more narrow
pieces (`d754b77`):

```
T[K]    E[keV]     R    error above E   (E' orders 96)   error below E
  1e+03      8     3.8      -1.2e-04      -3.6e-05       2.4e-08   up/total 3.5e-02
  1e+03     11     5.2      -1.0e+00      -5.5e-01      -5.4e-08   up/total 1.8e-02
  1e+03     30    14.3      -9.9e-01      -9.8e-01       1.5e-08   up/total 2.5e-03
  1e+03    134    63.9      -9.6e-01      -9.6e-01       3.0e-04   up/total 1.2e-04
  1e+04     35     5.3      -1.0e+00      -1.2e-02      -5.5e-08   up/total 1.8e-02
  1e+04    200    30.1      -9.8e-01      -9.0e-01       9.2e-06   up/total 5.6e-04
  1e+06    300     4.5      -8.7e-04      -3.4e-08       1.3e-08   up/total 2.5e-02
```

R is the recoil shift across the bin in thermal widths. Above R = 5 nearly all of
the scattering to E′ > E is lost, and E′ orders of 96 instead of 24 often do not
help, because the points are in the wrong place. The part below E is fine. "up/total" is the
share of the bin that lies above E.

### 16.2 Change

The old upper end is Eq. (4.19) of the paper (arXiv:2610.25117), which assumes that
the maximum is at an edge of the bin. In general it is not:

$$
\max_{\xi\in[\xi_{lo},\,\xi_{hi}]}\left(E'_c(\xi) + k\sigma(\xi)\right) \ne
\max\left(E'_c(\xi_{lo}) + k\sigma(\xi_{lo}),\; E'_c(\xi_{hi}) + k\sigma(\xi_{hi})\right).
$$

`max_peak_plus_k_widths` computes the left side. The formula above has a single maximum, at

$$
u^* = \frac{k^2\tau}{2\gamma^2},
$$

so the maximum over a bin is at u\*, or at the edge nearest to it if u\* is outside
the bin. One evaluation is enough. In the forward bin of cold gas the window then
ends about k²kT/2 above E.

The formula is approximate, so u\* is too. Comparison with a fine search over E from
0.01 to 1500 keV and 1 to 1000 bins, largest miss of the window end in units of the
largest thermal width in the bin:

| T [K] | edges only (old) | u\*, or the nearest edge |
|---:|---:|---:|
| 1e3 to 1e5 | 1.28 | 0.005 |
| 1e6 | 1.41 | 0.04 |
| 1e7 | 1.88 | 0.25 |
| 1e8 | 2.71 | 1.18 |
| 1e9 | 3.58 | 2.69 |

It is accurate where the problem occurs. In hot gas it is less so, but there the
matrices are accurate already (16.3).

Other versions tried, with the largest error of one E′ group in one angle bin at
fixed E, relative to the total of that bin (26 combinations of T, E and 8 or 100
bins):

| Window end | Largest error | Why |
|---|---:|---|
| edges of the bin (old) | 1e-2 | misses the maximum in the forward bin |
| largest value over the edges of *all* bins | 2e-1 | still E for the forward bin, and too high for the others |
| maximum over all angles, for every bin | 2e-1 | right for the forward bin, too high for the others |
| u\* and both edges | 3e-4 | |
| **u\*, or the nearest edge** | 3e-4 | same errors, simplest |

In a bin away from ξ = 1 the ridge lies well below E, up to 2e4 thermal widths. A
window that reaches up to E spreads its points over that empty range.

### 16.3 Result

The same integrals after the change:

```
T[K]    E[keV]     R    error above E   (E' orders 96)   error below E
  1e+03      8     3.8      -4.2e-06      -1.1e-06       2.4e-08   up/total 3.5e-02
  1e+03     11     5.2      -3.1e-06      -2.0e-06      -5.4e-08   up/total 1.8e-02
  1e+03     30    14.3      -4.2e-06      -3.7e-06       1.5e-08   up/total 2.5e-03
  1e+03    134    63.9      -3.4e-04      -3.0e-04       3.0e-04   up/total 1.2e-04
  1e+04     35     5.3      -3.2e-06      -6.6e-09      -5.5e-08   up/total 1.8e-02
  1e+04    200    30.1      -1.1e-06      -1.3e-06       9.2e-06   up/total 5.6e-04
  1e+06    300     4.5       2.2e-07      -4.7e-08       1.3e-08   up/total 2.5e-02
```

Whole matrices, against the converged references of the original study (6 groups,
100 bins, uniform weight; g→g and g→g+1 are elements of the most forward bin):

| Slice | E panels, E′ orders | g→g, before | after | g→g+1, before | after | row total, before | after |
|---|---|---:|---:|---:|---:|---:|---:|
| 1e4 K, 35–78 keV | default (16, 24) | 1.3e-2 | 8.4e-6 | 1 | 0.8 | 4.3e-4 | 2.7e-7 |
| 1e4 K, 35–78 keV | 48, 48 | 4.9e-3 | 9.3e-8 | 1 | 8e-5 | 1.6e-4 | 1.6e-9 |
| 1e3 K, 102–229 keV | default | 9.5e-4 | 1.0e-3 | 1 | 1 | 2.1e-5 | 2.2e-5 |
| 1e3 K, 102–229 keV | 48, 48 | 2.4e-4 | 1.1e-4 | 1 | 0.5 | 1.4e-5 | 6.7e-7 |

- At 1e4 K the diagonal and the row totals are now right with the default orders.
- The g→g+1 elements come only from the last few kT below the edge between the
  groups. They need E panels there, which is step 18.
- At 1e3 K the default orders are still limited by other errors, which steps 18
  and 19 address.

`quad_study.py` compares all 18 reference matrices (16 slices; two also have a
dσ/dT reference). With the default orders, the largest error over elements above
1% of their row maximum does not change in any of them, to the two digits printed.
In the cold slices it is still set by the E panels (up to 7.6e-2, and 100% for the
Planck weight at 1e3 K). In the slices at 1e7 K and above it is 5.7e-6 or less,
also with a window that the formula places less exactly. The times do not change.

### 16.4 A problem found on the way: 100 angle bins use few cores

The slices took 3 to 4 times longer than in the original study. One slice of 6 groups
takes 9.88 s on 1 thread and 1.77 s on 16, only 5.6 times faster. The
cause is step 11: a group pair with 100 bins creates about 4800 tasks, and GCC's
runtime runs all tasks of a loop on the calling thread when more than 64 per thread
would be waiting. The benchmarks of step 11 had at most 8 bins and did not show it. It does
not affect the values. Step 17 fixes it.

### 16.5 Checks

- New test `TestForwardBinUpscatter` in `tests/test_ridge_helpers.py`: the
  integral above E equals the sum over narrow pieces to 2e-5. It fails on `d754b77`,
  where the integral is about 100 times too small.
- All tests pass: 1097 passed and 66 skipped on the portable build, 1105 and 58 on
  the native build, and 3 OpenMP tests on each. The snapshot tests are not included;
  they compare with values from before steps that changed them.
- No compiler warnings. `clang-tidy`, `clang-format` and `ruff` report nothing.

## Step 17. OpenMP: fewer tasks for many angle bins

Not in the original report. It corrects step 11.

### 17.1 Problem

With 100 angle bins, a slice of 6 groups keeps only 5 to 6 of 16 threads busy
(`570f45e`, native build, hybrid solver; busy threads = CPU time / wall time):

```
case               seconds  busy threads
planck_80_1_1e7      1.290   1.2      one group
planck_112_6_1e8     1.762   5.6      six groups
wien_104_6_1e6       1.338   4.9
planck_96_6_1e5      3.537   5.3
```

That is one thread per incoming group. The angle bins and E nodes do not run in
parallel at all.

Since step 11, each (angle bin, E node) pair is a task: 100 bins × 48 nodes = 4800
tasks for one group pair. GCC's runtime does not queue a `taskloop` that would bring
the number of waiting tasks above 64 per thread. It runs the whole loop on the
calling thread instead. On 16 threads the limit is 1024.

A single incoming group shows it directly, because then only one loop exists at a
time. The same build, with only the number of tasks changed:

```
tasks   seconds  busy threads
   64     0.108  12.5
  256     0.085  15.6
 1024     0.081  16.1
 1025     1.279   1.1
 4800     1.280   1.0
```

One task more than the limit makes it 16 times slower. The benchmarks of step 11 had
at most 8 angle bins and did not reach the limit on 16 threads.

### 17.2 Change

```diff
-#pragma omp taskloop grainsize(1) collapse(2) default(shared)
+#pragma omp taskloop num_tasks(constants::TASKS_PER_GROUP_PAIR) collapse(2) default(shared)
```

with `TASKS_PER_GROUP_PAIR = 64`. Each task is now a range of consecutive pairs, 75
of them for 100 bins and 48 nodes.

Why 64: a thread is in one `taskloop` at a time, so with n threads at most n loops
wait at once. With 64 tasks each they stay within 64 n, for any number of threads.
A higher number balances a single group a little better (0.085 s with 256 tasks
instead of 0.108 s), but then several groups together can exceed the limit.

### 17.3 Result

Slices at 16 threads (seconds, in brackets the busy threads):

| Case | Groups | Angle bins | Before | After | Faster by |
|---|---:|---:|---:|---:|---:|
| `planck_80_1_1e7` | 1 | 100 | 1.290 (1.2) | 0.109 (12.2) | 11.8× |
| `planck_112_6_1e8` | 6 | 100 | 1.762 (5.6) | 0.630 (15.9) | 2.8× |
| `wien_104_6_1e6` | 6 | 100 | 1.338 (4.9) | 0.411 (15.9) | 3.3× |
| `planck_96_6_1e5` | 6 | 100 | 3.537 (5.3) | 1.186 (15.8) | 3.0× |
| `planck_96_32_1e8` | 32 | 100 | 13.02 (12.7) | 10.41 (15.9) | 1.25× |
| `planck_0_128_1e6` | 128 | 100 | 51.60 (14.6) | 47.38 (15.9) | 1.09× |
| `planck_0_128_1e8` | 128 | 100 | 223.6 (15.8) | 221.6 (15.9) | 1.01× |
| `planck_96_6_1e5_16` | 6 | 16 | 0.222 (14.5) | 0.196 (15.9) | 1.13× |
| `planck_80_6_1e7_8` | 6 | 8 | 0.224 (16.0) | 0.226 (16.0) | same |
| `planck_96_6_1e5_4` | 6 | 4 | 0.056 (16.0) | 0.056 (15.9) | same |
| `planck_96_6_1e5_1` | 6 | 1 | 0.022 (15.9) | 0.022 (15.8) | same |
| `uniform_96_16_1e9_8` | 16 | 8 | 1.774 (16.0) | 1.775 (16.0) | same |

The gain is large when there are fewer incoming groups than threads. With 128 groups
the threads were busy with one group each, and only the last groups ran alone. The
cases with 100 bins ran once, the others three times (best).

The limit is lower with fewer threads. `planck_96_6_1e5_16` (16 bins) is 1.5× faster
on 8 threads (0.586 to 0.390 s) and 1.25× on 4 (0.967 to 0.776 s). It is unchanged on
2 threads, and so are the cases with 4 and 8 bins on 2, 4 and 8 threads (within 4%).
On 1 thread the time does not change (0.872 and 0.346 s for two cases).

### 17.4 Checks

- All 12 matrix pairs above are bit-identical before and after, σ and dσ/dT, and one
  is also identical between 1 and 16 threads.
- All tests pass on the portable and the native build: 1801 each, and 2 OpenMP tests
  each. No test checks the speed.
- No compiler warnings. `clang-tidy`, `clang-format` and `ruff` report nothing.

## Step 18. E panels where the Compton line crosses a group edge (dropped)

**Problem.** In cold gas a photon of energy E scattered by a given angle comes out at
almost exactly one E′. As E moves through its group, that E′ leaves the outgoing group,
and the integrand over E drops to zero within a few thermal widths. No E panel has an
edge there. At 1e4 K, 35 to 78 keV and 100 bins, 830 of 1021 significant elements are
wrong by more than 1e-4, up to 7e-2.

**What was tried.** Panel edges on both sides of each crossing. That slice then has
errors of 7e-8, and the other cold slices improve as well. The crossings depend on the
outgoing group and the angle bin, so the bins can no longer share E points. Cold
matrices took up to 1.8× longer, and the loop over E had to be rewritten.

**Where the error matters.** Whole matrices, uniform weight, default orders, `b9fc787`,
native build, hybrid solver. "Fine" is the 128-group grid from 6 eV to 300 keV (groups
14% wide), "wide" is 16 groups from 0.1 to 500 keV (70% wide), both with 8 bins. The
error is over elements above 1% of their row maximum. "Moved" is the largest part of a
row that ends up in the wrong element.

| T [K] | Groups | Error | Moved | Errors above 1e-4 start at | Error with the panels |
|---:|---|---:|---:|---|---:|
| 1e4 | fine | 7e-3 | 8e-4 | 3.5 keV (4000 kT) | 3e-8 |
| 1e4 | wide | 1e-1 | 8e-3 | 2.4 keV (2800 kT) | 4e-9 |
| 1e5 | fine | 2e-4 | 1e-5 | 134 keV (15000 kT) | 3e-8 |
| 1e5 | wide | 2e-2 | 1e-3 | 7 keV (800 kT) | 8e-8 |
| 1e6 | fine | 3e-6 | 5e-7 | none | 4e-8 |
| 1e6 | wide | 8e-4 | 6e-5 | 172 keV (2000 kT) | 2e-8 |
| 1e7, 1e8 | both | ≤ 5e-6 | ≤ 4e-8 | none | ≤ 5e-8 |

The row totals are right to 1e-5 in all cases, and groups below 25 kT to 5e-6. The large
errors concern only photons far harder than the material is hot.

**Decision.** Dropped: a large change and slower cold matrices for a case that is rarely
needed. `known_limitations.md` has the table. The original version is commit `a67f3d5`.

## Step 19. Ridge sub-panels in narrow angle bins (dropped)

This would have improved the E′ integral of narrow bins near 1e3 K, where the ridge moves
over many thermal widths within one bin. Without step 18 the E panels limit the accuracy
there (8e-2 at 1e3 K, 102 to 229 keV, 100 bins), and with step 18 what is left is 9e-4 in 4 of
746 elements. Dropped for the same reason as step 18. The original version is commit
`b6d3273`.

## Step 20. End the E integral where the weight has died out

### 20.1 Problem

Planck and Wien weights fall like exp(−E/kT). In a group many kT wide all the weight
lies in a strip of a few kT at the lower edge. Cold material makes every group wide in
this sense: a group from 100 to 114 keV is 16 kT wide at 1e7 K and 16000 kT at 1e4 K.

The 16 points of an E panel are spread over the panel and mostly miss the strip, while
the normalization ∫w dE is computed exactly. So the whole row comes out wrong, up to a
σ of almost zero, without a warning. Whole matrices at the default order (`b9fc787`),
Planck weight, compared with order 64; grids as in step 18, "fine" with one angle bin:

| T [K] | Groups | Error | Row total | Errors above 1% start at |
|---:|---|---:|---:|---|
| 1e4 | fine | 1 | 1 | 12 keV (14000 kT) |
| 1e4 | wide | 1 | 1 | 12 keV (14000 kT) |
| 1e5 | fine | 5e-1 | 5e-1 | 46 keV (5300 kT) |
| 1e5 | wide | 5e-1 | 5e-1 | 60 keV (6900 kT) |
| 1e6 | fine | 7e-2 | 6e-2 | 89 keV (1000 kT) |
| 1e6 | wide | 8e-3 | 7e-3 | none |
| 1e7, 1e8 | both | ≤ 3e-6 | ≤ 3e-8 | none |

The Wien weight gives the same numbers.

### 20.2 Change

`E_upper_limit` ends the E integral at E_lo + 25 kT if the weight there is below 1e-8 of
its value at E_lo. Otherwise, and always for a uniform weight, the integral covers the
whole group. The normalization still covers the whole group; the part cut off is
1e-11 of it.

Why 25 kT, for one panel of 16 points on exp(−E/kT):

| Length | Error of the panel | Weight cut off |
|---:|---:|---:|
| 20 kT | 2e-15 | 2e-9 |
| 30 kT | 3e-12 | 9e-14 |
| 40 kT | 8e-10 | 4e-18 |
| 60 kT | 6e-7 | 9e-27 |

In whole matrices 25, 35 and 45 kT give the same accuracy to within a factor of about
30, all below 3e-6 where the reference is good enough to tell. The case in 20.3 that gets worse prefers
25 kT (2e-3, against 9e-3 and 7e-3).

The original Q4 instead added up to eight panels near the lower edge, which made these
slices about 4× slower.

### 20.3 Result

| T [K] | Groups | Error, before | after | Seconds, before | after |
|---:|---|---:|---:|---:|---:|
| 1e4 | fine | 1 | 1e-7 | 0.52 | 0.35 |
| 1e4 | wide | 1 | ≤ 2e-4 | 0.52 | 0.29 |
| 1e5 | fine | 5e-1 | 1e-7 | 0.60 | 0.45 |
| 1e5 | wide | 5e-1 | 2e-7 | 0.52 | 0.37 |
| 1e6 | fine | 7e-2 | 2e-7 | 0.29 | 0.26 |
| 1e6 | wide | 8e-3 | 1e-7 | 0.62 | 0.51 |
| 1e7, 1e8 | both | ≤ 3e-6 | ≤ 3e-6 | | same or less |

At 1e4 K order 64 is itself only good to 1e-4. The fine grid was compared with order 128 there; the
wide grid was not, so its 2e-4 is an upper bound.

The reference slices of 6 groups and 100 bins that change:

| Slice | Error, before | after | Seconds, before | after |
|---|---:|---:|---:|---:|
| `planck_120_6_1e3` | 1 | 7e-5 | 1.98 | 0.63 |
| `wien_96_6_1e4` | 6e-3 | 2e-5 | 1.14 | 0.37 |
| `wien_104_6_1e6` | 2e-3 | 1e-3 | 0.41 | 0.41 |
| `planck_96_6_1e5` | 4e-4 | **2e-3** | 1.19 | 0.39 |
| `planck_96_6_1e5`, dσ/dT | 9e-3 | **4e-2** | | |
| `planck_96_6_1e5_16` | 4e-7 | 5e-6 | 0.20 | 0.07 |

`planck_96_6_1e5` gets worse: 16 of 957 elements are wrong by more than 1e-4, before it was 12. This
is the error of step 18 in the last forward bins, where the new points happen to lie less well. The
row totals stay right to 4e-10.

Elements that come only from the upper part of a group, such as g→g+1, are lost where the
group is cut. They are at most 6e-12 of their row in the matrices from 1e6 to 1e8 K.

### 20.4 Checks

- New test `TestGroupsWideInKT` in `tests/test_multigroup.py`: Planck and Wien weights in
  groups of 200 to 300 kT agree with order 128 to 1e-6. It fails on step 17 (1.4e-3).
- All tests pass on the portable and the native build: 1803 each, and 2 OpenMP tests each.
  A Wien 1e6 K matrix is bit-identical on 1 and 16 threads.
- The uniform slices and those at 1e7 K and above keep their errors and times.
- No compiler warnings. `clang-tidy`, `clang-format` and `ruff` report nothing.

## Step 21. Asymptotic series: one recurrence without divisions

### 21.1 Problem

Steps 21 and later come from a new profile of the final code of step 20, on matrices
with the default orders: Planck weight, 8 groups from 0.1 to 1000 keV, 8 angle bins, one thread,
native build (`bench_matrix.py`, cases `m2g8_both_<kT>`):

```text
=== kT = 1 keV, hybrid
    40.67%  asymptotic_series<DoubleDouble>
    23.02%  asymptotic_series<double>
    13.04%  compute_params<DoubleDouble>
     6.12%  compute_params<double>
=== kT = 10 keV, hybrid
    36.13%  asymptotic_series<DoubleDouble>
    31.79%  asymptotic_series<double>
     8.37%  compute_params<DoubleDouble>
     6.08%  compute_params<double>
=== kT = 100 keV, hybrid
    48.87%  ComptonKernelRational::evaluate
     8.33%  complex_ehat
     6.03%  power_series<double>
     5.90%  asymptotic_series<double>
     5.09%  asymptotic_series<DoubleDouble>
=== kT = 100 keV, standard
    31.95%  power_series<DoubleDouble>
    21.30%  ehat<DoubleDouble>
     8.92%  power_series<double>
     8.78%  dd_abs
     6.58%  param_exp<DoubleDouble>
```

The processor executes 2.5 to 2.75 instructions per cycle and has almost no cache misses,
so what helps is fewer operations.

At kT = 1 keV, 26% of the calls need double-double. They cost 626 ns each, against 111 ns
in double, and so take two thirds of the time. The series is short, usually 6 terms. The cost is
in each term: for each of the two signs the loop updated a power (−τα)ⁿ⁺¹ and a Legendre
polynomial, and multiplied them with n! and with each other. It also made four divisions.

### 21.2 Change

`ScaledLegendre` holds the product that the series needs, for each sign:

$$
L_n = n!\,(-\tau\alpha)^{n+1}P_n(\zeta),\qquad
L_{n+1} = (2n+1)\,(-\tau\alpha\zeta)\,L_n - n^2(\tau\alpha)^2L_{n-1},\qquad L_0=-\tau\alpha .
$$

This is the Legendre recurrence (n+1)Pₙ₊₁ = (2n+1)ζPₙ − nPₙ₋₁ multiplied by
n! (−τα)ⁿ⁺². The division by n+1 cancels against the factorial. A term of the series becomes

$$
T_n = \left(G-\frac{n+1}{a}\right)\left(L^-_n-L^+_n\right)
+c_-L^-_{n+1}-c_+L^+_{n+1},\qquad
c_\pm=-\frac{\eta_\pm}{\tau\alpha_\pm}=-\frac{1}{\tau a}\left(\rho_\pm\pm\frac{s}{a}\right),
$$

because the factor α in η± cancels. Each term needs Lₙ and Lₙ₊₁, so `ScaledLegendre` holds
both, and the loop advances it once at its end. It is the same series, summed in the same order and stopped by the
same tests. As before, the two signs are subtracted before the multiplication by the large G.

1/τ and 1/a are computed once, so the loop has no division left. The clamp of ζ to
[−1, 1] is gone: |ζ| can exceed 1 only by a rounding error, which the recurrence does not
amplify noticeably in the few terms used.

### 21.3 Result

Time per call on one core, for recorded calls of three matrices (hybrid solver, native build):

| kT (keV) | Precision | Before (ns) | After (ns) | Less time |
|---:|---|---:|---:|---:|
| 1 | double | 112 | 97 | 13% |
| | double-double | 626 | 503 | 20% |
| 10 | double | 142 | 119 | 16% |
| | double-double | 839 | 650 | 22% |
| 100 | double | 188 | 153 | 19% |
| | double-double | 1024 | 783 | 24% |

Whole matrices, σ and dσ/dT:

| Matrix | Threads | Before (s) | After (s) | Less time |
|---|---:|---:|---:|---:|
| 8 groups, kT = 1 keV | 1 | 4.05 | 3.30 | 18% |
| 8 groups, kT = 10 keV | 1 | 2.28 | 1.81 | 21% |
| 8 groups, kT = 100 keV | 1 | 5.01 | 4.88 | 3% |
| 32 groups, kT = 1 keV | 16 | 0.615 | 0.502 | 18% |
| 32 groups, kT = 10 keV | 16 | 1.279 | 1.000 | 22% |
| 32 groups, kT = 100 keV | 16 | 3.95 | 3.87 | 2% |
| 80 groups up to 300 keV, 1e6 K | 16 | 1.83 | 1.47 | 19% |

### 21.4 Accuracy

At the 643,024 accuracy points, 2,496 values of σ and 2,938 of dσ/dT moved by more than
1e-10. The largest changes are 2.3e-9 and 3.4e-8. No value failed that did not fail before.

Errors against 50-digit integrals, asymptotic points of the hard sample, hybrid solver:

| Value | Precision | Points | Median, before | after | 99%, before | after | Above 1e-7, before | after |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| σ | double | 3,486 | 1.2e-10 | 1.2e-10 | 2.0e-8 | 2.0e-8 | 0 | 0 |
| | double-double | 5,554 | 1.1e-11 | 1.1e-11 | 6.4e-9 | 6.4e-9 | 0 | 0 |
| dσ/dT | double | 3,482 | 1.5e-10 | 1.5e-10 | 4.3e-8 | 4.2e-8 | 18 | 18 |
| | double-double | 5,558 | 2.2e-11 | 2.2e-11 | 1.3e-8 | 1.3e-8 | 19 | 19 |

The largest change of a significant matrix element (above 1e-8 of the maximum) is 3.5e-10,
in the six matrices with 8 and 32 groups.

### 21.5 Checks

All tests pass on the portable and the native build: 1803 each, and 2 OpenMP tests each. No
compiler warnings. `clang-tidy` and `clang-format` report nothing.

## Step 22. Return zero at once where the prefactor underflows

### 22.1 Problem

Every kernel value is a sum times the prefactor

$$
\sigma_0\propto\frac{e^{-(\lambda_+-1)/\tau}}{\tau\,\tilde K_2(1/\tau)} .
$$

Far from the Compton line, λ₊ − 1 is many times τ. Beyond about 700 τ the exponential is
smaller than any `double` and σ₀ is exactly 0. The asymptotic series still summed all its terms and then
multiplied them by 0. The rational kernel already returned early in this case.

Recorded calls of the matrices with 8 groups and a Planck weight:

| kT (keV) | Calls with σ₀ = 0 |
|---:|---:|
| 1 | 14.4% |
| 10 | 1.9% |
| 100 | 0.7% |

All of them are in the asymptotic series in double.

The power series does not need the test. The solvers use it only where
τ·max(α₊, α₋) ≥ 0.035, which limits the exponent to

$$
\frac{\lambda_+-1}{\tau}\le\frac{(\lambda_+-1)\max(\alpha_+,\alpha_-)}{0.035} .
$$

With α₊ ≤ 1/(λ₊ + γ) and α₋ ≤ 1/(λ₊ − γ′), this is below 1/0.035 ≈ 29 if γ′ < 1. In a scan of
1.5 million power-series points per energy limit, the exponent stayed below 125 up to 1 MeV. The
prefactor underflowed only above 2 MeV, in 0.4% of the points up to 10 MeV. The result is correct there
too: a finite sum times 0.

### 22.2 Change

- `asymptotic_series` returns zeros if σ₀ is 0, like the rational kernel.
- `dd_abs` is always inlined, like the rest of the double-double arithmetic.

The second change is needed for the first. With the early return alone, GCC no longer inlined
`dd_abs` in the Python module, and the profile showed it as a new entry:

```text
kT = 10 keV       before                early return only
time              1.811 s               1.859 s
dd_abs            (inlined)             4.85%
```

Inlining alone, without the early return, changes nothing (3.306 s against 3.310 s at 1 keV).

The other `dd_` and `param_` helpers stay as they are. Forcing them inline as well was slower with the
standard solver (8 groups, one thread):

| Matrix | `dd_abs` only (s) | + `param_abs`, `param_sqrt` | + all helpers |
|---|---:|---:|---:|
| hybrid, 1 keV | 3.245 | −0.6% | −0.6% |
| hybrid, 10 keV | 1.832 | −0.4% | −0.3% |
| hybrid, 100 keV | 4.882 | −0.5% | −0.4% |
| standard, 100 keV | 9.524 | +2.3% | +3.8% |

### 22.3 Result

A call with σ₀ = 0 takes 46 ns instead of 98 ns. What is left are the parameters and the
exponential. The other calls in double at 1 keV take 98.2 instead of 96.7 ns.

σ and dσ/dT, hybrid solver, native build:

| Matrix | Threads | Before (s) | After (s) | Change |
|---|---:|---:|---:|---:|
| 16 groups up to 500 keV, uniform weight, 1e5 K | 16 | 0.457 | 0.374 | −18% |
| 16 groups up to 500 keV, Planck weight, 1e5 K | 16 | 0.303 | 0.262 | −14% |
| 16 groups up to 500 keV, uniform weight, 1e6 K | 16 | 0.511 | 0.464 | −9% |
| 16 groups up to 500 keV, Planck weight, 1e6 K | 16 | 0.415 | 0.389 | −6% |
| 80 groups up to 300 keV, 1e6 K | 16 | 1.475 | 1.474 | 0% |
| 8 groups, kT = 1 keV | 1 | 3.304 | 3.242 | −2% |
| 8 groups, kT = 10 keV | 1 | 1.809 | 1.831 | +1% |
| 8 groups, kT = 100 keV | 1 | 4.882 | 4.899 | 0% |
| 32 groups, kT = 1 keV | 16 | 0.503 | 0.507 | +1% |
| 32 groups, kT = 10 keV | 16 | 0.997 | 1.011 | +1% |

Cold matrices with wide groups gain, because many of their calls are far from the line. Warm matrices
have few zeros and lose about 1%. Marking the branch `[[unlikely]]` does not change that
(1.830 s at 10 keV).

### 22.4 Accuracy and checks

All values and error estimates at the 643,024 accuracy points are the same with both solvers, and so are all the
matrices above. Only `terms_used` differs: it is 0 where σ₀ = 0.

All tests pass on the portable and the native build: 1803 each, and 2 OpenMP tests each. No
compiler warnings. `clang-tidy` and `clang-format` report nothing.

## Step 23. Compute Ψ and A± only where they are used

### 23.1 Problem

`compute_params` derives all kinematic parameters of a call. In the profile of step 22 at kT = 1 keV
(8 groups, one thread) it is third and fourth:

```text
30.83%  asymptotic_series<DoubleDouble>
20.51%  asymptotic_series<double>
16.14%  compute_params<DoubleDouble>
 7.38%  compute_params<double>
```

Three of its results are not used by every method:

| Parameter | Asymptotic | Rational | Power series | Quadrature |
|---|:-:|:-:|:-:|:-:|
| G | yes | – | yes | yes |
| A₊, A₋, Ψ | – | – | yes | yes |

`perf annotate` gives the share of each instruction, and `addr2line` the source line it comes from.
The lines of A± and Ψ in the double-double version:

```text
share  div+sqrt  source line
 1.4%     2     T const s_over_tau_a2 = p.s / (tau_t * a2);
 0.5%     0     p.A_plus = p.G - s_over_tau_a2;
 1.8%     0     p.A_minus = p.G + s_over_tau_a2;
 6.3%     2     p.Psi = two * tau_t * gamma_t * gamma_p_t / p.q +
 4.5%     2             p.s / a2 * (p.alpha_plus + p.alpha_minus) +
 8.3%     2             (p.rho_plus * p.alpha_plus - p.rho_minus * p.alpha_minus) / p.a;
22.8%     8     together, of 28 divisions and 4 square roots in the function
```

In the version for `double` the same lines have 44% of the samples.

### 23.2 Change

- Ψ is a function of its own, `Psi_Kershaw`. The power series and the quadrature call it.
- Both compute A± = G ∓ s/(τa²) where they need them.
- What is left in `compute_params` does not depend on the temperature, so it has no `tau` argument.

The formulas are the same.

### 23.3 Result

The double-double version has 20 divisions instead of 28. Time per call, hybrid solver unless noted:

| Call | Before (ns) | After (ns) |
|---|---:|---:|
| asymptotic, double-double, 1 keV | 497 | 470 |
| asymptotic, double, 1 keV | 88 | 90 |
| rational, 100 keV | 682 | 676 |
| power series, double, 100 keV | 249 | 253 |
| power series, double-double, 100 keV, standard | 3191 | 3195 |

The profile predicts the gain in double-double: `compute_params` takes about 120 ns per call, and
22.8% of that is 27 ns. In `double` the 44% did not turn into a gain. The samples of an instruction
include the time it waits for its inputs, here the square roots of α±, which are still needed. Without
that wait, the few divisions probably overlap with other work.

σ and dσ/dT, native build:

| Matrix | Threads | Before (s) | After (s) | Less time |
|---|---:|---:|---:|---:|
| 8 groups, 1 keV | 1 | 3.244 | 3.121 | 3.8% |
| 8 groups, 10 keV | 1 | 1.833 | 1.791 | 2.3% |
| 8 groups, 100 keV | 1 | 4.880 | 4.828 | 1.1% |
| 8 groups, 100 keV, standard solver | 1 | 9.523 | 9.485 | 0.4% |
| 32 groups, 1 keV | 16 | 0.508 | 0.491 | 3.3% |
| 32 groups, 10 keV | 16 | 1.012 | 0.989 | 2.3% |
| 32 groups, 100 keV | 16 | 3.865 | 3.831 | 0.9% |
| 80 groups up to 300 keV, 1e6 K | 16 | 1.479 | 1.409 | 4.7% |
| 16 groups up to 500 keV, 1e5 K | 16 | 0.263 | 0.250 | 4.8% |

### 23.4 Accuracy and checks

All values at the 643,024 accuracy points are bit-identical with both solvers, and so are 6,000 random points
of the quadrature in both of its forms. The matrices are bit-identical, except those of the hybrid solver at 100 keV,
where some elements change by rounding: at most 1.3e-15 in σ and 3.3e-14 in dσ/dT.

All tests pass on the portable and the native build: 1803 each, and 2 OpenMP tests each. No
compiler warnings. `clang-tidy` and `clang-format` report nothing.

## Step 24. Convergence tests of the double-double power series in double

### 24.1 Problem

With the standard solver at kT = 100 keV, 24% of the calls need the power series in double-double, at 3.2 µs
each. The profile (8 groups, one thread, after step 23):

```text
35.00%  power_series<DoubleDouble>
21.73%  ehat<DoubleDouble>
 9.28%  power_series<double>
 7.28%  param_exp<DoubleDouble>
 6.51%  ehat<double>
 6.25%  param_abs<DoubleDouble>
```

The lines of `power_series<DoubleDouble>` that decide when to stop and how large the error is, with their share
of the function (from `perf annotate` and `addr2line`, as in step 23):

```text
share  div   source line
 1.8%   0    sums.P_diff_change = param_abs(t_plus - t_minus);
 1.9%   0    sums.P_term_mag = param_abs(t_plus) + param_abs(t_minus);
 1.2%   0    sums.dP_diff_change = param_abs(dt_plus - dt_minus);
 1.7%   0    sums.dP_term_mag = param_abs(dt_plus) + param_abs(dt_minus);
 4.8%   4    sigma_change = sums.P_diff_change / (param_abs(normalized) + EPS_TINY);
 3.2%   4    dsigma_change = (sums.dP_diff_change + ...) / (param_abs(deriv_normalized) + EPS_TINY);
 2.1%   0    small = n >= n_min_ && sigma_change < eps_rel_ && dsigma_change < eps_rel_;
 4.2%   0    amp_plus = amp_plus * x_plus * inv_np1;  if (amp_plus < ...)   (and amp_minus)
 3.3%  18    sigma_result(...), dsigma_dtau_result(...)
24.2%        together
```

`param_abs` adds to that. Its samples are counted separately, because it is a function call.
These numbers are only compared with a tolerance, so 32 digits are of no use.

### 24.2 Change

The sums and every difference that can cancel stay in double-double. Their result is converted to `double`
before its size is taken:

- `abs_to_double(x)` is |x| in `double`. It replaces `param_abs` in this file.
- The changes per term, the convergence tests and the error estimates are `double`.
- So is `amp`, which estimates how much the recurrence of Ê has amplified the rounding error and only decides
  when to compute Ê afresh.

### 24.3 Result

| Call | Before (ns) | After (ns) | Less time |
|---|---:|---:|---:|
| power series, double-double | 3199 | 2527 | 21% |
| power series, double | 261 | 261 | 0% |

σ and dσ/dT, native build:

| Matrix | Solver | Threads | Before (s) | After (s) | Change |
|---|---|---:|---:|---:|---:|
| 8 groups, 100 keV | standard | 1 | 9.486 | 8.122 | −14% |
| 32 groups, 100 keV | standard | 16 | 8.153 | 6.920 | −15% |
| 32 groups, 10 keV | standard | 16 | 0.969 | 0.976 | +1% |
| 8 groups, 1 keV | hybrid | 1 | 3.120 | 3.105 | −0.5% |
| 8 groups, 10 keV | hybrid | 1 | 1.791 | 1.786 | −0.3% |
| 8 groups, 100 keV | hybrid | 1 | 4.825 | 4.849 | +0.5% |

The hybrid solver uses the power series only in double, so it does not gain.

### 24.4 Accuracy and checks

At the 643,024 accuracy points, all values and the number of terms are identical with both solvers. The error
estimates of the double-double series change in the last digit (4.4e-16). The matrices are
bit-identical, except the hybrid matrix at 100 keV, where some elements change by rounding (at most 6.4e-15).

All tests pass on the portable and the native build: 1803 each, and 2 OpenMP tests each. No
compiler warnings. `clang-tidy` and `clang-format` report nothing.

## Step 25. Sum the Taylor series of several poles together

### 25.1 Problem

At kT = 100 keV the hybrid solver spends 68% of the time in the rational kernel and the functions it calls
(8 groups, one thread, after step 24):

```text
50.19%  ComptonKernelRational::evaluate      (83% of it in the line that calls pole_terms)
 8.88%  complex_ehat
 6.10%  power_series<double>
 4.93%  ehat<double>
 4.70%  ComptonKernelRational::pole_closed_form
 2.94%  complex_ehat (second copy)
 1.73%  reciprocal
```

Eq. (38) is a sum over eight poles, and the loop computes them one after another. A vector register holds
2 numbers (SSE2, the portable build), 4 (AVX2) or 8 (AVX-512, the benchmark node). To use it, the poles must need
the same operations. Each pole takes one of two paths: the Taylor series in ε/ζ if |ε/ζ| ≤ 1/32, otherwise
the closed form. In 126,887 recorded calls of this matrix:

| Poles that use the series | Calls |
|---|---:|
| all 8 | 83% |
| none | 12% |
| 1 to 7 | 5% |

The series poles sum 3 to 6 terms, mostly 4 or 5, and nearly always use the same recurrence and the same formula
for Ê.

### 25.2 Change

- `ComplexSimd` (`src/utilities/complex_simd.hpp`) holds one complex number per pole and has the operators of
  `std::complex`. It is built on `std::experimental::native_simd`, which has the width of the processor.
- The Taylor series and the Padé formula of Ê are templates over the complex type. There is one copy of the
  formulas, for one pole or for several.
- `evaluate` takes the poles in groups of one register. If all poles of a group use the series
  (`use_common_series`), they are summed together, otherwise one by one as before.

All poles of a group sum as many terms as the one that needs the most. This only adds terms that
are below the tolerance of 2e-14.

The complex product must be inlined (`always_inline`). Otherwise GCC makes it a function call that passes its
arguments through memory, and the matrix takes 3.22 s instead of 2.99 s.

### 25.3 Result

Time per call of the rational kernel, recorded calls at 100 keV:

| Build | Poles at once | Before (ns) | After (ns) |
|---|---:|---:|---:|
| native, benchmark node | 8 | 678 | 321 |
| portable | 2 | 742 | 447 |

σ and dσ/dT, hybrid solver:

| Matrix | Build | Threads | Before (s) | After (s) | Less time |
|---|---|---:|---:|---:|---:|
| 8 groups, 100 keV | native | 1 | 4.864 | 2.992 | 38% |
| 32 groups, 100 keV | native | 16 | 3.839 | 2.243 | 42% |
| 8 groups, 100 keV | portable | 1 | 5.125 | 3.601 | 30% |
| 8 groups, 10 keV | native | 1 | 1.787 | 1.786 | 0% |
| 8 groups, 1 keV | native | 1 | 3.110 | 3.106 | 0% |

The two colder matrices hardly use this kernel. The standard solver never does.

### 25.4 Accuracy

At the 643,024 accuracy points, σ changes by at most 1.3e-13. dσ/dT changes by more than 1e-12 at 29
points and by at most 2.4e-10. Errors against 50-digit integrals, for the points of the rational kernel:

| Value | Sample | Points | Median, before | after | 99%, before | after | Largest, before | after |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| σ | random | 1,834 | 6.2e-12 | 6.2e-12 | 6.1e-11 | 6.1e-11 | 7.0e-11 | 7.0e-11 |
| σ | hard | 1,287 | 7.2e-12 | 7.2e-12 | 6.4e-11 | 6.4e-11 | 7.0e-11 | 7.0e-11 |
| dσ/dT | random | 1,848 | 6.9e-12 | 6.9e-12 | 3.0e-10 | 3.0e-10 | 9.7e-9 | 9.7e-9 |
| dσ/dT | hard | 1,298 | 7.6e-12 | 7.6e-12 | 2.3e-10 | 2.3e-10 | 1.6e-8 | 1.6e-8 |

The portable build has the same errors. Significant matrix elements change by at most 3.4e-13.

### 25.5 Checks

All tests pass on the portable and the native build: 1803 each, and 2 OpenMP tests each. No
compiler warnings. `clang-tidy` and `clang-format` report nothing.

The closed form is not vectorized. In a prototype that would have saved another 13% of the kernel time (283 to
245 ns), but it needs the cancellation test for each pole.
