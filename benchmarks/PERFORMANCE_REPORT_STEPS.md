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

## Status

"Original" is the section of the original report that a step comes from.

| Step | Change | Original | Status |
|---:|---|---|---|
| 1 | Measurement tools, accuracy check, baseline profile | 2, 3 | done |
| 2 | Cache the Bessel values that depend only on temperature | S1 | next |
| 3 | Inlined double-double arithmetic | S2 | |
| 4 | Form each product once in the asymptotic loop | S3 | |
| 5 | Cheaper normalizing double-double constructor | S4 | |
| 6 | Compute the kinematics once per call | S5 | |
| 7 | Stop zeroing the Ê table of every pole | S6 | |
| 8 | Eq. (38) where the double asymptotic series fails | S7, S8 | changes values |
| 9 | Set up all poles together | S9 | |
| 10 | Ê by convergents | S10 | changes values |
| 11 | OpenMP: task trace, then the three scheduling changes | 5 | |
| 12 | Optional target architecture | 6 | |
| 13 | Two passes instead of three for the full dσ/dT | S13 | |
| 14 | Release the Python GIL | – | |
| 15 | Quadrature defaults | 7 | changes values |

### Matrix times so far

Serial, in milliseconds. A column is added when a step changes the times.

| Matrix | Hybrid, baseline | Standard, baseline |
|---|---:|---:|
| `m1_uniform_0.01` | 53.7 | 52.9 |
| `m1_uniform_1` | 68.3 | 67.5 |
| `m1_uniform_25` | 59.3 | 71.2 |
| `m1_uniform_100` | 55.5 | 137.6 |
| `m1_uniform_200` | 42.8 | 139.6 |
| `m1_planck_100` | 53.9 | 123.5 |
| `m1_planck_dT_100` | 190.6 | 437.6 |
| `m1_full_100` | 449.9 | 1182.3 |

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
  arithmetic, although each is only a few instructions long (steps 3 to 5).
* **The kinematics are computed twice per call** (step 6).
* **At 1 keV, 15% of the calls take 77% of the time** in the double-double
  asymptotic series, so avoiding it matters more than speeding it up (step 8).
* **Eq. (38) is the largest cost of the hybrid at 100 keV** (steps 7, 9
  and 10).

### 1.5 Result

No source file changes, so times and values are those of the baseline. The
check passes on the unchanged code: all points and all 16 matrices are
bit-identical.
