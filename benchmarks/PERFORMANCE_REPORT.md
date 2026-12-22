# Performance study of the MACE fast paths

This report documents how `ComptonKernelHybridSolver`, `ComptonKernelSolver`
and the deterministic multigroup driver were made faster on branch
`perf/fast-paths` (from `feature/kershaw-rational-kernel`, `e66b4f5`). It is
written as a lab notebook: every attempt is listed, including the ones that
failed, with the measurement that motivated it, the command that produced the
measurement, and the reason it was kept or dropped.

## 1. Summary

All numbers are medians on one dedicated node (Intel Xeon Gold 6534,
2 × 8 cores, GCC 15.1, Release build exactly as the Python package builds it:
`-O3 -flto=auto`). "Serial" means one thread pinned to one core.

**Serial, four-group matrices (M1, 4 angle bins), milliseconds:**

| Matrix | kT (keV) | Hybrid before | Hybrid after | Speedup | Standard before | Standard after | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| uniform, orders 8 | 0.01 | 53.6 | 24.4 | 2.20× | 52.7 | 37.6 | 1.40× |
| uniform, orders 8 | 1 | 68.1 | 26.7 | 2.55× | 67.5 | 45.2 | 1.49× |
| uniform, orders 8 | 25 | 59.0 | 17.4 | 3.39× | 71.1 | 35.6 | 2.00× |
| uniform, orders 8 | 100 | 55.4 | 22.3 | 2.48× | 137.5 | 73.6 | 1.87× |
| uniform, orders 8 | 200 | 42.8 | 19.2 | 2.23× | 139.7 | 80.1 | 1.74× |
| Planck, orders 8 | 100 | 53.8 | 22.0 | 2.45× | 123.4 | 65.3 | 1.89× |
| Planck, full dσ/dT | 100 | 190.8 | 50.2 | 3.80× | 437.0 | 164.5 | 2.66× |
| uniform, full order | 100 | 449.6 | 179.9 | 2.50× | 1181.5 | 627.0 | 1.88× |

**Parallel, M1 full order at 100 keV:** 16 threads went from 53.2 to
13.7 ms (hybrid) and from 177.8 to 50.0 ms (standard). Against the serial
baseline that is 32.8× and 23.6×. The parallel efficiency at 16 threads
rose from 8.4× to 13.1× (hybrid) and from 6.6× to 12.6× (standard).

**Larger matrices (M2: 32 or 16 log-spaced groups, 0.1–1000 keV, default
quadrature, 8 angle bins), seconds at 16 threads:**

| Matrix | Hybrid before | Hybrid after | Standard before | Standard after |
|---|---:|---:|---:|---:|
| 32 groups σ, 100 keV | 7.24 | 3.12 (2.3×) | 25.11 | 13.88 (1.8×) |
| 32 groups σ, 1 keV | 1.73 | 0.66 (2.6×) | 1.75 | 1.12 (1.6×) |
| 16 groups dσ/dT, 100 keV | 8.08 | 2.15 (3.8×) | 26.86 | 10.00 (2.7×) |

M2 already scaled well before this work (14–16× at 16 threads), so its gain
is the serial one; details in [Section 5.4](#54-results).

**Accuracy.** No step made any result less accurate on the 643,024-point
accuracy set (Section 2.4). `ComptonKernelSolver` results are bit-identical up
through step S9; S10 changes them at the noise level of its own double
power series. `ComptonKernelHybridSolver` became *more* accurate: points above
a relative error of 1e-7 fell from 28 to 12 (σ) and from 554 to 183 (dσ/dT).
Benchmark matrices changed by at most 1.9e-8 of a significant cell (standard)
and 8.8e-10 (hybrid). Results remain bitwise independent of the thread count.

**What made the difference** (ranked by effect):

1. *Removing redundant work the profile exposed*: a temperature-only Bessel
   function evaluated in long double on every call (S1), kinematics computed
   two or three times per call (S5), a per-pole reciprocal computed twice and
   a per-pole table zeroed on every call (S6, S9).
2. *A better algorithm for the same quantity*: the continued fraction of Ê
   by convergents instead of Lentz's method (S10), and Kershaw's Eq. (38) in
   place of the double-double asymptotic series where the double series
   cancels (S8).
3. *Making the hardware's job easier*: double-double arithmetic without
   classification branches (S4), duplicate products merged (S3), and
   independent dependency chains overlapped (S9).
4. *Removing serial chains from the OpenMP task graph* (O1–O3), and one of
   the three passes of every full-derivative matrix (S13).

**Quadrature (Section 7).** With the nodes no longer fixed, the default
orders turned out to be far from the 1e-4 target in cold and large-x regimes
(errors up to 7.6e-2, and 100% for Planck at x ~ 1e6). Panels placed at the
features (crossing panels, decay breaks, ridge sub-panels, and an E′ window
that covers the forward bin) bring all 18 test slices within 7e-5 at
the default orders. Cold matrices cost about 2× the old defaults, and are
15–17× cheaper than the settings of the published tables.

The figure below shows the serial speedup after each kept step.

![Serial speedup per step](performance/figures/steps_m1.svg)

## 2. Method

### 2.1 Hardware, software and builds

| | |
|---|---|
| Node | `d25g73` (Slurm job 10733511, exclusive), Intel Xeon Gold 6534, 2 sockets × 8 cores, no SMT, 2 NUMA nodes (even/odd CPUs), up to 4.2 GHz, 62 GB |
| Second node | `d25g74` (job 10733720, exclusive, same model) for untimed work: accuracy runs, reference values, pytest, builds of experiments |
| Compiler | GCC 15.1.0, binutils 2.35.2 (RHEL 9), CMake 3.29, Boost 1.84 |
| Python | 3.12.1 in a separate venv (`build/perf/pyenv`), so the project `.venv` was not touched |
| Tools | `perf` 5.14 (user-mode counting and sampling work with `perf_event_paranoid=3`), `valgrind` 3.26 (callgrind), `objdump` |

Two build details matter for every number in this report.

* **The Python modules are LTO builds; the old benchmark executables were
  not.** `pybind11_add_module` adds `-flto=auto -fno-fat-lto-objects
  -fvisibility=hidden`, but only for `CMAKE_BUILD_TYPE=Release`. The existing
  `benchmarks/benchmark_rational.cpp` executables were built without LTO, so
  their timings are not those of the code that Python runs. The harness here
  compiles the kernel sources with `-flto=auto` as well.
* **pybind11 strips the Release modules**, so `perf` could not resolve a
  single symbol in them. `RelWithDebInfo` keeps symbols but silently drops
  pybind11's LTO, so it builds different code. The builds here use
  `Release` with `-g` and `-DCMAKE_STRIP=/usr/bin/true`, which keeps the
  exact production code generation and the symbols.

```text
$ grep -o "flto=auto" build/perf/baseline/CMakeFiles/_compton_differential_cross_section.dir/link.txt
flto=auto
$ nm -C build/perf/baseline/_compton_differential_cross_section*.so | grep -c " [tT] "   # stripped: "no symbols"; unstripped:
852
```

`benchmarks/performance/build_tree.sh <tree>` builds one source tree into
`build/perf/<tree>/` (modules plus an importable `pkg/compton_matrix`) and
`build/perf/<tree>-harness/` (the point harness). The baseline and every kept
step are separate git worktrees (`build/perf/<tree>-src`), so any two states
can be timed side by side.

### 2.2 Node discipline

* Every timing and profiling run goes through
  `benchmarks/performance/node.sh`, i.e.
  `srun --jobid=10733511 --overlap -n1 -c 16 flock build/perf/node.lock …`.
  Only one measurement runs at a time; builds take the lock too.
* Serial runs are pinned with `taskset -c 2` and `OMP_NUM_THREADS=1`.
  Parallel runs use `OMP_PLACES=cores OMP_PROC_BIND=close`.
* Untimed work runs on the second node through `aux.sh` (no lock).
* The compute nodes have no network. The two FetchContent dependencies were
  cloned once on the login node into `build/perf/deps/` and passed as
  `FETCHCONTENT_SOURCE_DIR_*`.

Two pitfalls of this setup cost time and are worth knowing:

* **NFS attribute caching made `make` skip a fresh edit.** Sources are edited
  on the login node and built on a compute node. `make` only `stat()`s files,
  and NFS may serve cached attributes for up to a minute, so one header edit
  looked older than its object file. The step "had no effect" until
  `objdump -l` showed line numbers that no longer matched the source.
  `build_tree.sh` now reads every source before building: opening a file
  revalidates it (close-to-open consistency).
* **The login node's `/tmp` is not the compute node's `/tmp`.** Scratch
  scripts live in `build/perf/scratch/`.

### 2.3 Workloads and timing

| Name | Definition | Use |
|---|---|---|
| M1 | Four groups with edges 0.1, 1, 10, 100, 1000 keV, 4 angle bins, no cutoff (the existing `benchmark_rational.cpp` case): uniform weight at 0.01, 1, 25, 100, 200 keV with all orders 8; Planck σ and full dσ/dT at 100 keV; uniform at full order (24/16/24/24/8) at 100 keV | fast iteration |
| M2 | 32 log-spaced groups from 0.1 to 1000 keV, default quadrature (48/48/24/24/16) and cutoff 1e-8, 8 angle bins, Planck weight (cap 25), σ at 1 and 100 keV; full dσ/dT with 16 groups at 100 keV (no cutoff, three passes) | final numbers, OpenMP |
| Recorded nodes | every (E, E′, ξ, T) that a matrix computation hands to the kernel, recorded by a `RecordingSolver` subclass (all 582,144 calls of M1 full order; every 400th–500th call of M2) | point-kernel timing, profiles, accuracy set |

Matrices are timed through the compiled Python modules
(`bench_matrix.py`, one C++ call per matrix, so Python overhead is
negligible). Point kernels are timed by `compton_points time` on the recorded
nodes, in their recorded order and through a virtual call, as from the
driver. Per-branch costs use the recorded nodes split by the branch that each
solver dispatches them to (`compton_points classify`, `split_branches.py`).

**Noise floor.** The baseline was timed twice and an identical second tree
once, five repetitions each:

```text
case               solver     base_a    cur_a   base_b  spread(med)  minmax-within
m1_uniform_1       hybrid      68.14    68.19    68.08    0.2%        0.4%
m1_uniform_100     standard   137.46   137.52   137.54    0.1%        0.2%
m1_full_100        hybrid     449.59   449.55   449.41    0.0%        0.1%
...                                                (all 16 cases <= 0.3%)
```

Differences above about 1% are real; this node is very quiet.

### 2.4 Accuracy contract and how it evolved

Every step was checked by `check_accuracy.sh <label>`, which

1. evaluates σ and dσ/dT of both solvers at 643,024 points: the 3,024-point
   grid of `point_grid.hpp`, the 100,000 hot points of `benchmark_rational.cpp`,
   100,000 "wide" points (kT from 5 eV to 511 keV, E from 1e-3 to 1e3 kT), and
   up to 40,000 recorded nodes of each of the 11 recorded matrices;
2. compares them with the baseline (`compare_accuracy.py`);
3. computes all eight M1 matrices and compares them with the baseline
   (`compare_matrices.py`).

A point passes if new and baseline agree within 1e-10, or otherwise if the
new error against an independent reference is at most max(1e-7, baseline
error). Matrices must stay within ~1e-8 of a significant cell (entries above
1e-8 of the peak); 1e-6 is the hard stop. Each step is labelled bit-exact or
"numerics changed"; bit-exact steps also pass the existing
`test_rational_bit_exact.py` / `test_refactor_bit_exact.py` snapshots.

The *references* turned out to be the hard part, and the tool changed twice
because of what it found:

* **No double-double reference is reliable everywhere.** Deep in the
  asymptotic regime the DD power series stalls with a tiny self-error and a
  wrong value. In one case it returned a *negative* cross section with a
  self-error of 4e-11:
  ```text
  i=114665 base=2.290062e-15 power=-2.776792e-11(4e-11) asym=2.290062e-15(2e-09) quad=2.673304e-09(2e-01)
  ```
  Near the asymptotic threshold, on the other hand, the divergent DD
  asymptotic series is truncation-limited and sometimes reports a small
  error anyway:
  ```text
  base_hybrid (DD asym)  dsigma=-5.274645671174e-26 (est 5.6e-10)
  rational Eq. (38)      dsigma=-5.274646230859e-26 (est 1.4e-09)
  ref DD power, 1e-13    dsigma=-5.274646230745e-26 (est 9.0e-14)   <- tau*alpha = 0.032
  ```
  References are therefore *voted*: candidates are the DD power and DD
  asymptotic series at `eps_rel=1e-13` with self-error < 1e-9, the DD power
  series is no candidate deep in the asymptotic regime (τ·max α < 0.01), a
  256-node quadrature (independent, ~1e-7) vetoes a candidate it contradicts
  by more than 1e-5 and breaks ties. Points without a trustworthy reference
  are reported as "unverified".
* **Pointwise "never worse" is too strict for noisy methods.** The standard
  solver accepts its double power series up to a self-error of 1e-7; the
  P₊ − P₋ cancellation amplifies a last-bit change of its inputs to that
  level. Step S10 moved 0.2% of its points across 1e-7 in *both*
  directions. The tool therefore also compares the error distribution over
  the changed points (number above 1e-7, 99th percentile, median, share
  improved) and accepts a step whose distribution does not get worse.

## 3. Baseline profile

### 3.1 Where the kernel calls go

![Share of kernel calls per branch](performance/figures/regimes.svg)

At 1 keV and below every call is in the asymptotic regime, but **8–15% fall
back to the double-double asymptotic series**. At 100 keV the standard
solver sends 12–24% of its calls to the double-double power series. The
hybrid solver avoids that series but still uses DD for 4–6% of its calls.

### 3.2 Cost per branch

Serial ns per kernel call on the recorded nodes (`time_branches.sh`):

| Branch | 1 keV | 100 keV full order |
|---|---:|---:|
| asymptotic, double (both solvers) | 106 | 378 |
| asymptotic, DD fallback (both solvers) | 2,010 | 3,265 |
| hybrid: short double power series | — | 600 |
| hybrid: rational Eq. (38) | — | 979 |
| standard: double power series | — | 599 |
| standard: DD power series | — | 10,178 |

Multiplying shares by costs: **at 1 keV the DD fallback takes 77% of the
time** (25,296 calls × 2.0 µs of 66 ms). At 100 keV the hybrid spends 43% in
Eq. (38), and the standard solver 73% in the DD power series.

Why does the double asymptotic series cost 378 ns at 100 keV but 106 ns at
1 keV? The profile answers it.

### 3.3 Hotspots (perf)

```bash
OMP_NUM_THREADS=1 taskset -c 2 perf record -q -F 5000 -o base_m1_full_100_hybrid.data \
    build/perf/baseline-harness/compton_points time --in rec_m1_full_100.bin --solver hybrid --reps 2
perf report -i base_m1_full_100_hybrid.data --no-children --sort symbol --stdio
```

```text
=== hybrid, M1 full order, 100 keV
    24.95%  compton::ComptonKernelRational::pole_taylor_series<false>(std::complex<double>, double, double)
    13.52%  long double boost::math::detail::bessel_kn<long double, policy<...>>(int, long double, ...)
     9.19%  double compton::ehat<double>(int, double const&, double, int) [clone .constprop.0]
     8.21%  compton::ComptonKernelAsymptoticSeries::asymptotic_series<doubledouble::DoubleDouble>
     5.59%  __expl_finite
     5.45%  compton::ComptonKernelHybridSolver::sigma_E(double, double, double, double) const
     4.01%  compton::KershawParams<double> compton::compute_params<double>(double, double, double, double)
     3.91%  long double boost::math::detail::bessel_k1_imp<long double>(...)
     3.73%  long double boost::math::detail::bessel_k0_imp<long double>(...)
=== hybrid, M1 uniform, 1 keV
    38.21%  compton::ComptonKernelAsymptoticSeries::asymptotic_series<doubledouble::DoubleDouble>
    15.62%  doubledouble::DoubleDouble::operator*(doubledouble::DoubleDouble const&) const [clone .isra.0]
    13.93%  compton::ComptonKernelAsymptoticSeries::sigma_E(double, double, double, double) const
     7.31%  compton::KershawParams<double> compton::compute_params<double>(double, double, double, double)
     3.23%  doubledouble::DoubleDouble::operator+(doubledouble::DoubleDouble const&) const [clone .isra.0]
     2.38%  doubledouble::DoubleDouble::operator/(doubledouble::DoubleDouble const&) const [clone .isra.0]
```

Three things stand out:

* **27% in Boost's Bessel functions, in `long double`** (`bessel_kn`,
  `bessel_k0/k1_imp`, `__expl_finite`). This is `scaled_K2(1/τ)` in the
  prefactor σ₀, a function of the temperature alone, evaluated on every call.
  For 1/τ ≥ 50 (cold) it uses a cheap Hankel series, which is why the cold
  branches are fast: this is the 378 vs 106 ns.
* **The double-double operators are out-of-line functions** (`[clone
  .isra.0]`), not inlined arithmetic.
* `compute_params` appears in every profile.

### 3.4 Exact counts (callgrind)

Sampling shows *where* time goes; callgrind counts *how often* things happen.
On 20,000 recorded nodes (evaluated twice):

```bash
valgrind --tool=callgrind --callgrind-out-file=cg_base_m1_full_100_hybrid.out \
    compton_points time --in slice_m1_full_100.bin --solver hybrid --reps 1
python benchmarks/performance/callgrind_calls.py cg_base_m1_full_100_hybrid.out 20000 'bessel|compute_params|...'
```

```text
=== hybrid                                calls per kernel evaluation
     2.004/pt  compton::compute_params<double>(double, double, double, double)
     1.040/pt  boost::math::detail::bessel_kn<long double, policy...>
     1.040/pt  boost::math::detail::bessel_k0_imp / bessel_k1_imp
     2.080/pt  __expl_finite
     4.768/pt  doubledouble::DoubleDouble::operator*(...) [clone .isra.0]
=== standard
    73.294/pt  doubledouble::DoubleDouble::operator*
    37.760/pt  doubledouble::DoubleDouble::operator+
    18.347/pt  doubledouble::DoubleDouble::operator/
     2.000/pt  compute_params<double>
     1.185/pt  bessel_kn
```

So the kinematics are computed twice per call on average (three times on the
hybrid's asymptotic path: the hybrid's dispatch, the standard dispatch and
the series), and the temperature-only Bessel function once per call.

### 3.5 The driver is not the problem

```text
$ perf report --sort dso   (Python matrix run, M1 full order, hybrid)
    87.52%  _compton_differential_cross_section.cpython-312-x86_64-linux-gnu.so
     7.71%  libm.so.6
     3.86%  libpython3.12.so.1.0        (interpreter start-up)
     0.40%  _compton_multigroup.cpython-312-x86_64-linux-gnu.so
```

The multigroup driver (quadrature, weights, virtual calls) is 0.4% of the
time, so the planned driver micro-optimizations (S8 in the plan) were not
pursued.

## 4. Serial optimizations, in order

The cumulative effect per branch (official runs on `d25g73`, ns per call):

| Branch | base | S1 | S2 | S3 | S4 | S5 | S6 | S8 | final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 keV asymptotic, double | 106 | 96 | 82 | 82 | 82 | 90 | 87 | 75 | 76 |
| 1 keV asymptotic, DD fallback | 2010 | 1988 | 2155 | 1650 | 1223 | 1228 | 1224 | 782 | 554 |
| 100 keV asymptotic, double | 378 | 152 | 126 | 126 | 126 | 124 | 123 | 116 | 115 |
| 100 keV asymptotic, DD fallback | 3265 | 2796 | 2954 | 2228 | 1678 | 1667 | 1667 | 712 | 587 |
| 100 keV short power series (hybrid) | 600 | 369 | 360 | 360 | 359 | 347 | 347 | 347 | 209 |
| 100 keV rational Eq. (38) | 979 | 753 | 668 | 668 | 666 | 672 | 561 | 567 | 521 |
| 100 keV standard: double power series | 599 | 369 | 359 | 359 | 358 | 361 | 360 | 359 | 226 |
| 100 keV standard: DD power series | 10178 | 9688 | 9479 | 9475 | 8080 | 8079 | 8076 | 8074 | 5890 |

![Cost of each branch, before and after](performance/figures/branch_costs.svg)

### S1. Cache the temperature-only Bessel values (kept, bit-exact)

*Evidence:* 27% of the hot hybrid profile in Boost's long-double Bessel
functions; 1.04 calls per kernel evaluation (callgrind).

*Change:* `scaled_K2_of_inverse_tau(τ)` and `kappa_ratio(τ)` keep the last
value per thread (`thread_local`), computed by the same expression.

*Result:* hot branches 23–60% faster (asymptotic double 378 → 152 ns,
power series 600 → 369 ns, Eq. (38) 979 → 753 ns); cold branches unchanged,
as predicted (the Hankel path was already cheap). Matrices at 25–100 keV
1.16–1.58× faster.

*Later fix (S12):* the cache marked an empty entry with a NaN key. Under
`-ffinite-math-only` the compiler may treat `NaN != tau` as false, and in the
fast-math experiment (Section 6) the cache returned its initial zero, so every
hybrid value became +∞. A ten-line reproducer shows it:

```text
$ g++ -O3 nan_cache.cpp && ./a.out           -> 4
$ g++ -O3 -ffast-math nan_cache.cpp && ./a.out -> 0
```

Validity is now an explicit flag.

### S2. Replace the doubledouble library by an inlined port (kept as a base for S4)

*Evidence:* DD operators as separate out-of-line functions (`operator*
[clone .isra.0]` 15.6% at 1 keV) and `fma@plt` calls.

*Change:* `src/utilities/double_double.hpp`, a line-by-line port of the
pinned library (MIT) with every function `[[gnu::always_inline]]`. Same
operations in the same order: bit-identical.

*Result — negative on its own:* the DD asymptotic series got 8% *slower*
(1988 → 2155 ns at 1 keV); the DD power series 2% faster. Inlining every DD
operation, each with two copies of the constructor's NaN/Inf branches, bloated
the loop. A controlled comparison on the second node (on top of S3):

| DD branch | library | port, `inline` | port, `always_inline` | fast ctor, `inline` | fast ctor, `always_inline` |
|---|---:|---:|---:|---:|---:|
| cold DD asymptotic | 1534 | 1535 | 1650 | 1247 | **1226** |
| hot DD asymptotic | 2110 | 2115 | 2227 | 1713 | **1679** |
| standard DD power series | 9678 | 9655 | 9479 | 8214 | **8085** |

The port with plain `inline` is as fast as the library (it is the same code);
`always_inline` only pays once the constructor is cheap (S4).

### S3. Form each product once in the asymptotic loop (kept, bit-exact)

*Evidence:* reading the loop: `power_plus * Pp_n` and `eta * power * P'`
were formed twice per term, once for the sums and once for the roundoff
magnitudes, and the Legendre recurrence built 2n+3, n+1, n+2 with DD
operations. In double the compiler merges such repeats; across out-of-line
DD calls it cannot.

*Result:* DD asymptotic −25% (2155 → 1650 ns at 1 keV, 2954 → 2228 ns at
100 keV). Matrices at 1 keV 16% faster.

### S4. Test the sum first in the normalizing constructor (kept, bit-exact)

*Evidence:* every DD result passes through `DoubleDouble(x, y)`, which
classifies both inputs (`isnan`, `isnan`, `isinf`, `isinf`) and then
renormalizes.

*Change:* compute `x + y` first; if it is finite, both inputs were finite and
the library takes its normal path, so one predictable branch replaces four.
The original logic moved to a cold function.

*Result:* DD asymptotic −26% (1650 → 1223 ns), DD power series −15%
(9475 → 8080 ns). 1 keV matrices 19% faster.

*Tried and dropped:* making the cold path a `[[gnu::const]]` function so the
compiler could remove unused DD computations, and `-fno-math-errno` for the
same reason: < 1% (the DD kinematics function is not inlined, so dead-code
elimination never applied).

### S5. Compute the kinematics once per call (kept, bit-exact)

*Evidence:* `compute_params<double>` 2.0 calls per kernel evaluation;
`assert_parameters` in every series.

*Change:* the series gain `sigma_E_from_params`; `ComptonKernelSolver` gains
protected `sigma_E_impl(…, KershawParams const*)`, validates once and passes
the parameters to every backend; the hybrid passes its own. Invalid inputs
still end in the `{0, 1, 1, 0}` failure result; the full pytest suite
(1112 tests) passes.

*Result:* matrices −0.3 to −5% (hybrid), −0.4 to −2% (standard). Curiously
the cold double asymptotic branch itself got 10% slower (82 → 90 ns) while
every other branch got faster: the refactored call path changed inlining in
that hot function. The net effect is still positive at matrix level.

### S6. Stop zeroing the Ê table of every pole (kept, bit-exact)

*Evidence:* `perf annotate` of `pole_taylor_series`:

```text
    5.12 :   473ad2: rep stos %rax,%es:(%rdi)    // compton_kernel_rational.cpp:167
   45.91 complex:1729                            // std::complex operator*=
```

`std::complex` value-initializes, so the local `std::array` of 18 complex
orders was zeroed (`rep stos`) for each of 8 poles on every call, though only
orders written first are read.

*Result:* Eq. (38) 672 → 561 ns (−17%), much more than the 5% of samples on
the instruction suggested (`rep stos` has a start-up cost per invocation).
Matrices at 100–200 keV 6–8% faster.

*Tried and dropped:* `-fcx-limited-range` to remove the C99 Annex G NaN
checks of complex multiplication: no effect (667 vs 671 ns).

### S7 + S8. Eq. (38) where the double asymptotic series fails (kept, numerics changed)

*Question:* the DD fallback (77% of cold time) happens where the double
asymptotic series cancels. Where is that?

```text
== m1_uniform_1 (tau=1.96e-3): asym_double=144488 asym_dd=25296
   gamma/tau    double [1.5e-01 2.8e+01 9.9e+02]  dd [ 0.11   0.569 16.7 ]   (5/50/95%)
   |g'-g|/g     double [2.8e-02 8.3e-01 3.5e+02]  dd [1.6e-06 2.9e-01 3.9e+00]
   a=1-xi       double [0.01  0.99  1.95]          dd [1.0e-10 5.5e-01 1.80]
   gg'a/tau^2   double [3.2e-01 2.7e+02 3.1e+05]  dd [5.1e-09 8.7e-02 8.5e-01]
```

It happens at small γγ′a/τ² (near-elastic and forward nodes), which is the
cancellation that Eq. (38) removes with its Taylor series in ε/ζ.

*S7 (enabling):* at cold temperatures Eq. (38) was itself slow, and perf
showed why:

```text
    45.32%  __divdc3
    40.71%  compton::ComptonKernelRational::pole_taylor_series<false>(...)
```

Every pole's seed uses the |z| ≥ 128 continued fraction, which divided a
double by a complex: libgcc's `__divdc3`. The first fix "did nothing", which
turned out to be the stale NFS build of Section 2.2; `objdump` located the
call sites:

```bash
objdump -d --no-show-raw-insn -C compton_points | awk '/^[0-9a-f]+ <.*>:$/{fn=$0} /call.*__divdc3/{print fn}' | sort | uniq -c
objdump -d -l ... | awk '/^\/.*:[0-9]+/{loc=$0} /call.*__divdc3/{print loc}'   # -> compton_common.hpp:354
```

(`perf script` segfaults on DWARF call graphs from this LTO build, so call
graphs were not usable.) Dividing as a·w̄/|w|² (|w| ≥ 128 guaranteed) took
Eq. (38) at those nodes from 976 to 740 ns (second node). It changed no
hybrid result at the time, since the hybrid did not yet use Eq. (38) there,
and changed standalone `ComptonKernelRational` values by at most two ulps of Ê
(snapshots: 6e-14 relative in σ, 4e-10 in a derivative near a zero).

*S8:* for γ, γ′ < 1 the hybrid now tries the double asymptotic series, then
Eq. (38) if valid with an estimated error < 1e-7, then the DD series. The
estimate of Eq. (38) is heuristic and can be optimistic by up to 350×, so the
1e-7 test sends the near-zero derivatives that it flags (estimates 1e-2) back
to DD.

*Result:* DD-fallback nodes 1224 → 782 ns (1 keV) and 1667 → 712 ns
(100 keV); cold matrices 1.24–1.29× faster, 100 keV matrices 1.1×. *Accuracy improved*: on the changed
points the worst σ error fell from 2.8e-7 to 2.3e-7, the worst dσ/dT error
from 1.7e-5 to 4.6e-6 (the asymptotic truncation near the threshold), and
1,500 changed points without a trustworthy reference changed by a median
4e-10 (max 3.9e-6, in the 10 eV corner where the old value itself reports
1e-5). Documented in `COMPTON_KERNEL_RATIONAL_REPORT.md`,
`known_limitations.md`, the hybrid header and the README.

### S9. Set up and seed all poles together (kept, bit-exact)

*Evidence:* at cold temperatures Eq. (38) was latency-bound in the seed (a
chain of dependent divisions per pole) and the recurrences; the eight poles
are independent.

*First attempt — dropped:* staging every phase (set-up, seeds, recurrences,
sums) across poles: −15% at 1 keV but **+8% at 100 keV**. `perf stat`
explained it:

```text
s8       2,806,787,315 cycles   9,028,665,316 instructions   3.22 IPC
staged   3,025,844,323 cycles  10,195,254,981 instructions   3.37 IPC
```

At 100 keV the kernel already ran at 3.2 instructions per cycle; it is
throughput-bound, and staging added 13% instructions for little IPC gain.

*Kept version:* stage only the set-up and the seeds (where cold runs wait on
latency), keep each pole's recurrence and sums together, and pass 1/ζ — which
`evaluate()` forms for the T coefficient anyway — to the Taylor series instead
of forming it again (8 divisions per call; the baseline did this too).
Matrices: −25% at 1 keV, −13% at 100 keV (full order), −19% at 200 keV.

### S10. Ê by convergents instead of Lentz's method (kept, numerics changed)

*Evidence:* `ehat<double>` was 65% of a power-series node; per node ~3.4
calls and ~42 continued-fraction terms, each term two divisions that wait on
each other.

*Change:* the same continued fraction evaluated through its convergents
A_j/B_j (three-term recurrences, one multiply-add per term, one division at
the end). Lentz's stopping rule |f_j/f_{j−1} − 1| < tol is kept through the
determinant identity |A_jB_{j−1} − A_{j−1}B_j| = |a_j|·|…|_{j−1}; exact
power-of-two rescaling keeps A and B in range. The same code serves DD.

*Result:* hybrid power series −35 to −41%, standard double power series −37%,
standard DD power series −27%; 100 keV matrices 1.13× (hybrid) and 1.36×
(standard) faster.

*Accuracy:* hybrid pointwise pass. The standard solver failed the pointwise
test at 0.2% of its points, but its error distribution did not get worse:

| solver, op | changed & verified | > 1e-7 before → after | p99 before → after | improved at |
|---|---:|---:|---:|---:|
| standard σ | 162,823 | 606 → 585 | 4.29e-8 → 3.92e-8 | 50.4% |
| standard dσ/dT | 207,710 | 1,180 → 1,166 | 5.21e-8 → 5.10e-8 | 50.3% |
| hybrid σ | 85,095 | 0 → 0 | 1.26e-10 → 1.23e-10 | 50.2% |
| hybrid dσ/dT | 124,172 | 0 → 0 | 3.46e-10 → 3.38e-10 | 50.3% |

This is what led to the distribution criterion of Section 2.4 and to a new
entry in `known_limitations.md`: before and after, 0.16% of the standard
solver's σ and 0.37% of its dσ/dT exceed 1e-7 while mostly reporting less.

### S13. Two passes instead of three for the full derivative (kept, numerics at rounding level)

*Evidence:* `compute_dsigma_dT_matrix` integrated the kernel derivative, then
σ with the multiplier m·∂ln w/∂T, then σ with m: three full passes, two of
them evaluating `sigma_E` at identical nodes.

*Change:* ∂ln w/∂T depends on E alone, so the weight-derivative term is the σ
matrix with w(E,T) ∂ln w/∂T in place of w(E,T). The σ pass now forms both: it
replays the stored E-node values (Section 5.3) a second time, each multiplied
by ∂ln w/∂T(E). The factor now multiplies the inner E′ × ξ integral instead of
every ξ term, which changes the rounding of that term only: the M1 dσ/dT
matrices moved by at most 5e-14 of a significant cell; all other matrices are
bit-identical.

*Result (A/B in one session):*

| Matrix | Hybrid | Standard |
|---|---:|---:|
| M1 Planck dσ/dT, serial | 73.0 → 50.1 ms (1.46×) | 247.8 → 165.0 ms (1.50×) |
| M2 dσ/dT (16 groups), 16 threads | 3.09 → 2.15 s (1.44×) | 13.94 → 10.00 s (1.39×) |
| M2 dσ/dT, serial | 47.2 → 32.8 s (1.44×) | 207.9 → 149.1 s (1.39×) |

(The S12 standard M1 dσ/dT time in this session, 247.8 ms, is 7% above the
230.6 ms of the earlier suite run; the A/B pairs were measured back to back.)

### Other attempts that were dropped

| Attempt | Measurement | Why dropped |
|---|---|---|
| Reciprocal of n+2 off the Legendre chain (double asymptotic) | −2.4% (1 keV) / −5% (100 keV) on the branch, −1.2..1.5% on matrices | not worth a numerics change |
| Split the Padé loop so its 24 divisions vectorize (bit-exact) | vectorized (`divpd`), 520 → 525 ns | divisions were not the bottleneck |
| Per-file `-fassociative-math` for Eq. (38) | −4% rational nodes, +2.5% cold, −2% stream | marginal, numerics change |
| Hardware FMA for the DD multiply (`-mfma`, measured in isolation) | DD branches −6 to −9% | kept only as the opt-in `COMPTON_TARGET_ARCH` (Section 6) |

## 5. OpenMP

### 5.1 Before: scaling stops at 12 threads

```bash
benchmarks/performance/run_scaling.sh s10 s10_m1full m1_full_100 5 1 2 4 8 12 16
```

| Threads | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| hybrid (ms) | 181.4 | 92.5 | 47.7 | 28.0 | 22.7 | 22.6 |
| standard (ms) | 629.0 | 335.8 | 217.5 | 120.9 | 105.0 | 105.2 |

### 5.2 Diagnosis with a task trace

A task timeline (`src/utilities/task_trace.hpp`, compiled only into the
harness with `-DCOMPTON_TASK_TRACE`; `compton_points trace`) records each
(g, gp, angle) bin's thread, start and end:

```text
== hybrid, 16 threads: tasks 64 wall 21.3 ms total work 179.0 ms -> mean busy threads 8.40
   g=0: work    37.4 ms, serial-gp critical path    11.9 ms
   g=3: work    60.4 ms, serial-gp critical path    21.3 ms
== standard, 16 threads: wall 104.0 ms, total work 628.4 ms -> mean busy threads 6.05
   g=0: work   334.6 ms, serial-gp critical path   103.8 ms
   largest tasks (ms, g, gp, angle): [(57.6, 0, 0, 3), (45.8, 1, 1, 3), ...]
```

The wall time equals the serial gp chain of the slowest incoming group,
exactly: the gp loop ran one target group at a time (each waiting for its
angle tasks) **even without a cutoff**, where the groups are independent.

![Task timeline](performance/figures/trace_m1_hybrid.svg)

### 5.3 Changes (O1–O3, bit-identical across thread counts)

* **O1** Without a cutoff (M1, and every pass of `compute_dsigma_dT_matrix`),
  all (gp, angle) bins of a group are one `taskloop collapse(2)`.
* **O2** With a cutoff, the rightward and leftward expansions are concurrent
  tasks; each still stops at the same group, so the cutoff decisions are
  unchanged.
* **O3** After O1 the wall time equalled the largest single bin (12.8 ms
  hybrid, 57.6 ms standard). Each bin now evaluates its E-quadrature nodes
  as tasks without duplicating any quadrature logic: the quadrature runs once
  with an integrand that only records the nodes, the nodes are evaluated in
  parallel, and the quadrature runs again with an integrand that returns the
  stored values in call order. Every sum is formed exactly as before, so the
  matrices are bit-identical and `test_openmp.py` (bitwise across thread
  counts) passes. The serial time is unchanged (181.4 vs 181.4 ms).

### 5.4 Results

M1 full order, 100 keV, ms (speedup over one thread of the same build):

| Threads | baseline hybrid | final hybrid | baseline standard | final standard |
|---:|---:|---:|---:|---:|
| 1 | 449.7 | 180.3 | 1181.3 | 628.4 |
| 2 | 228.1 | 90.9 | 593.5 | 335.1 |
| 4 | 116.3 | 46.3 | 392.0 | 207.3 |
| 8 | 65.0 | 24.8 | 203.9 | 94.0 |
| 12 | 53.1 | 18.5 | 177.7 | 62.4 |
| 16 | 53.2 (8.4×) | **13.7 (13.1×)** | 177.8 (6.6×) | **50.0 (12.6×)** |

![Thread scaling M1](performance/figures/scaling_m1.svg)

M2 (32 groups with cutoff; 16 groups for dσ/dT), seconds:

| Matrix | Solver | Serial before | Serial after | Speedup | 16 threads before | 16 threads after | Speedup | After, 16 vs 1 thread |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 32 groups σ, 100 keV | hybrid | 110.5 | 47.3 | 2.33× | 7.24 | 3.12 | 2.32× | 15.2× |
| 32 groups σ, 100 keV | standard | 394.3 | 215.7 | 1.83× | 25.11 | 13.88 | 1.81× | 15.5× |
| 32 groups σ, 1 keV | hybrid | 25.2 | 9.25 | 2.72× | 1.73 | 0.66 | 2.62× | 14.0× |
| 32 groups σ, 1 keV | standard | 25.0 | 16.4 | 1.52× | 1.75 | 1.12 | 1.56× | 14.7× |
| 16 groups dσ/dT, 100 keV | hybrid | 123.2 | 47.2 | 2.61× | 8.08 | 3.10 | 2.61× | 15.2× |
| 16 groups dσ/dT, 100 keV | standard | 382.8 | 207.9 | 1.84× | 26.86 | 13.98 | 1.92× | 14.9× |
| 16 groups dσ/dT, 100 keV, with S13 | hybrid | 123.2 | 32.8 | 3.76× | 8.08 | 2.15 | 3.76× | 15.3× |
| 16 groups dσ/dT, 100 keV, with S13 | standard | 382.8 | 149.1 | 2.57× | 26.86 | 10.00 | 2.69× | 14.9× |

The baseline at 16 threads was already 14.0–15.7× faster than its serial
run. All M2 matrices are bitwise identical between 1 and 16 threads, before
and after; final against baseline they differ by at most 5.1e-10 of a
significant cell (hybrid) and 1.9e-8 (standard, the S10 noise of its double
power series).

![Thread scaling M2, 100 keV](performance/figures/scaling_m2g32_sigma_100.svg)

M2 has many independent tasks (32 incoming groups × 8 angle bins), so it
scaled well before the task-graph change, and the change neither helped nor
hurt it (15.5× vs 15.2× at 16 threads for the hybrid at 100 keV, single
runs); its gain is the serial one.

The remaining inefficiency at 16 threads (13.1× rather than 16×) is idle
time, not extra work: from 1 to 16 threads the total cycle count of the
process doubles (4.8e9 → 9.9e9, hybrid) while instructions grow by only 15%
(`cycles_total`, `instructions_total` in `scaling_s12_m1full.jsonl`), the
signature of threads spinning or waiting at the end of the task graph. The
clock frequency was not measured separately.

## 6. Compiler flags

Second node, same session, ns per kernel call on the full recorded streams;
all variants built from the same source (S11):

| Variant | hybrid 1 keV | hybrid 100 keV | standard 1 keV | standard 100 keV | Accuracy |
|---|---:|---:|---:|---:|---|
| default (portable) | 146.4 | 306.4 | 254.8 | 1074.7 | reference |
| `-fno-math-errno -fno-trapping-math -fno-signed-zeros` | +1.5% | +1.2% | +3.4% | +6.5% | bit-identical |
| `-march=x86-64-v3 -ffp-contract=off` | −3.8% | −0.8% | −9.1% | −8.5% | bit-identical |
| `-march=x86-64-v4 -ffp-contract=off` | +18% | +27% | −7.5% | −8.0% | — |
| `-march=native -mno-avx512fp16 -ffp-contract=off` | +11% | +16% | −6.1% | −7.7% | — |
| `-march=native -mno-avx512fp16` (FMA contraction on) | +1.9% | +8.2% | −6.5% | −8.3% | changed, distribution ok |
| `-ffast-math` | +124% | +18% | −68% | −60% | **broken** |

* **x86-64-v3** gives hardware FMA in the DD multiply (the portable build
  calls libm's `fma` through the PLT). It is bit-identical and became the
  opt-in `-DCOMPTON_TARGET_ARCH=x86-64-v3`; the default build stays portable.
* **AVX-512 targets slowed the hybrid solver** by 16–27%; not pursued.
* **`-march=native` does not build** with the system assembler: GCC 15 emits
  AVX512-FP16 instructions (`vmovw`) that binutils 2.35 does not know
  (`Error: no such instruction: 'vmovw %eax,%xmm0'`); `-mno-avx512fp16`
  works around it.
* **Full `-ffast-math` breaks both solvers**, and its "speedup" of the
  standard solver is the speed of wrong answers: 548,082 of 639,207 verified
  σ values off by more than 1e-7 and 14% NaN; the hybrid returned +∞ at 94%
  of the points. Three independent reasons: `-fassociative-math` turns the
  double-double error terms into zero (`two_sum_quick`'s `y - (r - x)`),
  `-ffinite-math-only` folds the `std::isfinite` checks that dispatch relies
  on, and it broke the NaN-keyed cache of S1. Building only the DD code
  without fast-math does not rescue it, because the safe sub-flags already
  gave no gain and per-file reassociation for Eq. (38) gave ±2%.

## 7. Quadrature (Phase 5)

Sections 4–6 kept the quadrature nodes fixed. This phase asked the other
question: are the default orders right for the 1e-4 matrix target? They were
not. In the cold regimes they were wrong well beyond 1e-4, and the published
settings bought the accuracy back with orders up to 128 at about 30× the
cost. The fix
was panel placement, not orders: three new kinds of panels and one window
fix make the defaults accurate everywhere we tested. Cold matrices cost about
twice what the old defaults cost.

### 7.1 Method

`benchmarks/performance/quad_study.py` computes one σ (or dσ/dT) matrix for
a named case and configuration and stores it with its wall time:

```bash
# <weight>_<first group>_<groups>_<T in K>[_<bins>][_dT], 128-group grid 1e-5..300 keV, 100 bins
benchmarks/performance/run_quad.sh <tree> 16 <out dir> planck_96_6_1e5 default published_cold ref '{"e_panel_order": 32}'
python benchmarks/performance/final_quad_table.py <before dir> <after dir> <ref dir>[:<ref dir>] <case>...
```

* **Cases:** 18 six-group slices of the grid of `known_limitations.md`, chosen
  to cover each regime: uniform, Planck and Wien weights from 1e3 to 1e9 K,
  100, 16, 8, 4 and 1 angle bins, and dσ/dT at 1e5 and 1e7 K. Two slices sit
  at large x = E/kT (Planck at 1e3 K above 100 keV, x ~ 1e6; Wien at 1e4 K,
  x ~ 5e3).
* **References:** every order raised (`ref`: ξ 96/96, E′ 192 with
  `ep_k_cut=30`, E panels 256), 1–26 minutes per case on 16 threads, on the
  second node. The references were computed with the window fix (Q1 below),
  which changes the converged answer in the forward bin. The two large-x
  slices got a second reference with the decay breaks (Q4); the two agree to
  6.6e-6 (Planck) and 2.2e-10 (Wien).
* **Measures:** the largest error over entries above 1% of their row maximum
  (`entry_1pct`, the number quoted below), the same over entries above 1e-4
  of the row maximum, and the error of row totals.
* **Timing:** default configurations on the dedicated node, 16 threads, one
  run per case (small cases have ±30% noise).

### 7.2 Where the old defaults failed

One-parameter sweeps (`run_sweep.sh`, everything else raised) showed two
separate problems:

| Slice | E panels 16 | 32 | 48 | E′ orders 24 | 32 |
|---|---:|---:|---:|---:|---:|
| uniform 1e3 K, 102–229 keV | 8e-2 | 1e-2 | 9e-3 | 4e-3 | 4e-3 |
| uniform 1e4 K, 35–78 keV | 7e-2 | 1e-2 | 1e-3 | 2e-4 | 2e-4 |
| Planck 1e4 K, 55–123 eV | 7e-4 | 1e-7 | 1e-7 | 6e-7 | 2e-7 |
| Planck 1e5 K, 4–9 keV | 4e-4 | 8e-8 | 9e-8 | 4e-8 | 6e-8 |
| Wien 1e6 K, 12–27 keV | 2e-3 | 9e-8 | 9e-8 | 5e-8 | 7e-8 |

1. **The most forward bin** (`known_limitations.md`, R > `ep_k_cut`): the E′
   window ended at E′ = E, so the near-forward upscatter fell into one coarse
   panel. No E′ order fixes a missing window, hence the 4e-3 floor.
2. **The E integral converged slowly** in cold near-diagonal bins, still
   1e-2 at order 48. Locating the largest errors showed kinks in the E
   integrand at energies where the cold Compton line of a bin edge crosses an
   edge of the outgoing group (E′_c(E, ξ) = E′).

### 7.3 Changes, in order

**Q1. Window to the ridge envelope.** `ridge_upper_envelope` returns the
maximum of E′_c(ξ) + kσ(ξ) over the bin. It uses the edge values (unchanged
expressions, so ordinary bins are bit-identical) plus candidates around the
stationary point u* = k²τ/(2γ²), where the envelope peaks inside the most
forward bin (about E + k²kT/2).

**Q2. Crossing panels.** `e_panel_breaks` adds ±`e_boundary_k` thermal widths
around each crossing E = E′/(1 − γ′u) for E′ ∈ {E′_lo, E′_hi} and ξ ∈ {ξ_lo,
ξ_hi}, with dE = (1 + γu)² dE′ for the width. The E panels then converged
at order 8–12 (`run_esweep.sh`; with E′ 48, ξ 48/48):

| Slice | n = 4 | 6 | 8 | 12 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| uniform 1e3 K | 2e-3 | 2e-4 | 7e-5 | 7e-5 | 7e-5 | 7e-5 |
| uniform 1e4 K | 1e-2 | 1e-3 | 7e-5 | 2e-6 | 1e-6 | 1e-7 |
| Planck 1e5 K | 5e-1 | 7e-2 | 4e-3 | 2e-6 | 9e-8 | 9e-8 |
| Wien 1e6 K | 8e-1 | 2e-1 | 3e-2 | 1e-4 | 9e-8 | 9e-8 |
| Planck 1e7 K | 4e-2 | 2e-3 | 3e-5 | 9e-8 | 9e-8 | 9e-8 |

The default of 16 stays; 12 would fail the Wien slice.

**Sweeps around the new panels** (`run_sweep2.sh`, E panels 16) settled the
other orders:

* ξ core: 48 needed for 1e-6 (32: up to 3e-6, 24: 1e-5, 16: 3e-4).
* ξ tails: 12 suffices (1e-6), 8 gives 3e-5.
* E′ window k from 4 to 10: no effect any more (all within 1e-6).
* E′ orders: 24 is enough except on the 1e3 K slice (24: 9e-4, 32: 1e-4,
  48: 7e-5), where the ridge sweeps ~110 thermal widths across the forward
  bin.

**Q3. Ridge sub-panels in narrow bins.** Rather than raising the E′ orders
everywhere, `integrate_ridge_span` splits a ridge region wider than 16
thermal widths into panels of 16 widths (at most 64), only in bins narrower
than 0.25 in ξ. Wide bins average over many angles and are smooth; splitting
them by the backscatter width only added cost. The 1e3 K slice went from
9e-4 to 6.8e-5 at the default E′ 24.

**Q4. Decay breaks for large x.** The two large-x slices were still wrong:
Planck at 1e3 K by 100% and Wien at 1e4 K by 9.2e-4. The Wien weight, and
the Planck weight above its cap, fall by e per kT from the lower group edge,
so nearly all the weight sits within a few tens of kT of E_lo. A panel many
kT wide integrates that decay badly. The Gauss–Legendre error on exp(−as)
over one panel, a in decay lengths, shows how badly:

| GL order | a = 16 | 32 | 48 | 64 | 96 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4e-6 | 2e-3 | 2e-2 | 8e-2 | 3e-1 | 5e-1 | 9e-1 |
| 16 | 2e-15 | 1e-11 | 2e-8 | 2e-6 | 2e-4 | 2e-3 | 1e-1 |
| 32 | 2e-15 | 4e-15 | 8e-15 | 1e-14 | 2e-14 | 8e-13 | 1e-6 |

The fix adds breaks at E_lo + kT/2, kT, 2kT, …, 64 kT when the weight falls by
more than e^30 across the group. The gating took four tries, each run on all
18 cases:

The Wien 1e4 K column is measured against an E-panel-order-64 run of the
same code, which isolates the E-panel error (orders 32 and 64 agree there to
1e-8):

| Version | Planck 1e5 K | Wien 1e6 K | Wien 1e4 K error | Verdict |
|---|---|---|---:|---|
| none (Q3) | — | — | 9.2e-4 | |
| breaks in every decaying group | 2.2× slower, changed 6e-9 | — | 1.6e-9 | cost without gain where panels were already narrow |
| only if the first panel > 32 kT | 1.06×, changed 1e-10 | 2.2× slower, changed 3e-10 | 2.2e-4 | 32 kT is far inside what GL-16 resolves |
| only if the first panel > the rule's width (46 kT) | unchanged | unchanged | 2.2e-4 | misses a wide later panel |
| **every panel wider than the rule's width** | unchanged (≤1e-15) | unchanged | **4.5e-8** | kept |

The rule's width is computed in the constructor from the configured E-panel
rule: the largest a at which it integrates exp(−as) to 1e-8 relative (1.4 at
order 4, 10 at 8, 46 at 16, 107 at 24, 190 at 32). The relative error does
not depend on where the panel starts, so the same test applies to every
panel. The third version's 2.2e-4 was traced by listing the worst entries:
all g → g−1, one bin per group pair (u from 0.35 to 0.8). There the first
panel was narrower than
46 kT, so the gate did not fire, while a later panel still inside the decay
was wider than GL-16 resolves (the fourth version splits it). Against the
order-256 references, the final Wien 1e4 K error is 1.8e-5, which comes from
the default inner orders, not from the E panels.

**Rejected: cheaper ξ orders.** A fixed cheaper set (ξ 24/12 with E′ 24,
candidate B) halved the time and kept σ matrices with 100 bins within 3e-5
from 1e4 K up. It gave 3e-3 on dσ/dT at 1e7 K (defaults: 2.6e-6) and 2e-4
on a single bin at 1e9 K (defaults: 6e-6). Orders chosen from the bin width
(24/12 in narrow bins) showed the same dσ/dT regression (3.3e-3). The
defaults stay at ξ 48/48.

### 7.4 Result

Old defaults (S13) against the final defaults, both against the references:

| Case | old time | old error | new time | new error |
|---|---:|---:|---:|---:|
| uniform 1e3 K, 102–229 keV | 1.48 s | 7.6e-2 | 2.67 s | 6.8e-5 |
| uniform 1e4 K, 35–78 keV | 1.00 s | 6.8e-2 | 1.96 s | 1.1e-6 |
| Planck 1e4 K, 55–123 eV | 3.51 s | 7.4e-4 | 7.66 s | 5.9e-7 |
| Planck 1e5 K, 4–9 keV | 0.83 s | 3.7e-4 | 1.70 s | 6.2e-8 |
| Wien 1e6 K, 12–27 keV | 0.30 s | 1.9e-3 | 0.50 s | 4.2e-8 |
| Planck 1e7 K, 0.5–1 keV | 2.79 s | 3.6e-7 | 2.91 s | 1.6e-8 |
| Planck 1e8 K, 35–78 keV | 0.44 s | 5.0e-8 | 0.63 s | 5.0e-8 |
| uniform 1e9 K, 4–9 keV | 2.44 s | 7.6e-8 | 2.63 s | 7.6e-8 |
| Planck 1e5 K, 16 bins | 0.15 s | 3.9e-7 | 0.29 s | 2.4e-8 |
| uniform 1e9 K, 16 bins | 0.41 s | 2.2e-8 | 0.42 s | 2.1e-8 |
| Planck 1e7 K, 8 bins | 0.24 s | 1.8e-8 | 0.26 s | 1.8e-8 |
| Planck 1e5 K, 4 bins | 0.05 s | 5.4e-8 | 0.10 s | 7.7e-8 |
| uniform 1e4 K, 1 bin | 0.03 s | 7.1e-4 | 0.06 s | 2.1e-5 |
| uniform 1e9 K, 1 bin | 0.03 s | 5.7e-6 | 0.04 s | 5.7e-6 |
| Planck 1e5 K, dσ/dT | 2.67 s | 8.8e-3 | 4.70 s | 8.2e-7 |
| Planck 1e7 K, dσ/dT | 6.53 s | 2.6e-6 | 6.80 s | 2.7e-6 |
| Planck 1e3 K, 102–229 keV (x ~ 1e6) | 1.39 s | 1.0 | 6.33 s | 6.6e-5 |
| Wien 1e4 K, 4–9 keV (x ~ 5e3) | 0.81 s | 5.5e-3 | 3.04 s | 1.8e-5 |

Every case is now within 1e-4 (worst 6.8e-5); before, 9 of 18 were not.
Cold cases cost 1.7–2.2× more, the two large-x cases 3.8–4.6×, and 1e7 K
and above are unchanged. Against the settings of the published tables
(measured with the Q1 code):

| Case | published | time | error | new default | error |
|---|---|---:|---:|---:|---:|
| uniform 1e3 K | cold (E 128, E′ 96, k 15) | 41.9 s | 6.0e-4 | 2.67 s | 6.8e-5 |
| uniform 1e4 K | cold | 32.6 s | 4.4e-8 | 1.96 s | 1.1e-6 |
| Planck 1e4 K | cold | 114.7 s | 3.7e-9 | 7.66 s | 5.9e-7 |
| Planck 1e5 K | cold | 27.2 s | 2.6e-8 | 1.70 s | 6.2e-8 |
| Wien 1e6 K | hot (E 64) | 1.1 s | 4.6e-8 | 0.50 s | 4.2e-8 |
| Planck 1e7 K | hot | 11.0 s | 1.6e-8 | 2.91 s | 1.6e-8 |
| Planck 1e8 K | hot | 1.9 s | 5.2e-8 | 0.63 s | 5.0e-8 |
| uniform 1e9 K | hot | 9.6 s | 7.6e-8 | 2.63 s | 7.6e-8 |

The new defaults are 15–17× faster than the cold settings and 2.2–3.8×
faster than the hot ones. They are less over-resolved, but within the 1e-4
target, and more accurate where the published window was too short.

**Tests.** The full suite passes on the final build (1112 passed,
66 skipped, `test_openmp` included). The bit-exact snapshot tests had to be
regenerated: their order-8 matrices moved by up to 1.6e-2 of a row maximum.
That move is well inside the order-8 error: against converged results, the
old and new order-8 snapshots are off by the same 1e-2 to 3e-1.

**Raised orders at x ~ 1e6 (resolved).** An earlier version of this section
reported that E-panel orders 32 and 64 put the most forward bin of g → g−1
on the Planck 1e3 K slice off by 89% and 12% of the row maximum, while
orders 16 and 256 agreed. Those two runs came from the Q4 version before
its final gate (the row "only if the first panel > the rule's width" of
the gating table), and were compared with order 16 on the final code. In
that version the crossing panel [E_lo, E_lo + 0.04 kT] of exactly these
entries is the first panel, which is narrow, so no decay breaks were
added. The next panel then spans 0.04 to
3224 kT in one piece, and its first node lies at 17, 4.4 and 1.1 kT for
orders 16, 32 and 64. The integrand F(E) is flat there (it changes by 3e-4
over the first 2 kT; `compute_Ep_xi_integral_sigma` at the E nodes), so each
run recovers the fraction of the weight its nodes see. That fraction follows
from the panels alone and matches the stored entries:

| order | predicted fraction | stored entry / reference |
|---|---:|---:|
| 16 | 0.0387 | 0.0387 |
| 32 | 0.1708 | 0.1708 |
| 64 | 0.9577 | 0.9577 |

GL-256 follows the decay over 12164 kT, more than the 3224-kT panel, so it
needed no breaks.

Rerun on the final code, orders 24–128 agree with order 16 to 1.5e-6 on all
18 slices (entries above 1% of the row maximum), and the error against the
references does not change with the order:

| slice | orders run | largest difference to order 16 | error vs reference, all orders |
|---|---|---:|---|
| Planck 1e3 K, x ~ 1e6 | 24, 32, 48, 64, 128 | 1.5e-6 | 6.4–6.6e-5 |
| Wien 1e4 K, x ~ 5e3 | 24, 32, 48, 64, 128 | 5.0e-8 | 1.8e-5 |
| uniform 1e3 K | 24, 32, 48, 64, 128 | 2.0e-8 | 6.8e-5 |
| the other 15 | 32, 64 | 1.2e-6 | within 1.2e-6 of order 16's |

**Where the Planck 1e3 K error sits.** Its 6.6e-5 is on the slice's first
row (group 120). The largest entry of that row, its g → g−1 forward bin,
falls outside the slice, so the in-slice row maximum is the g → g forward
bin, 2300× smaller. The five complete rows are within 0.6–4e-6. Above
1e-4 of the row maximum, the worst entry is the g → g forward bin of a
complete row (group 125, 1.1e-4 of its row maximum), at 1.8e-3. It depends on the ξ orders, not on
the E order. With ξ 96/96 alone it is at 2.9e-4, while E′ 192 alone leaves
it at 1.9e-3. Raising `ep_k_cut` to 30 without raising the E′ orders
spreads the 24 points thinner and makes the slice worse (1.5e-2), so the
window and the E′ orders must be raised together.

## 8. Lessons

* **Measure the branch, not just the total.** Recording the real matrix nodes
  and splitting them by dispatch branch turned "the kernel is slow" into "8–15%
  of the calls take 77% of the time".
* **Count with callgrind, sample with perf.** perf showed *where*; callgrind's
  exact call counts (2.0 kinematics, 1.04 Bessel evaluations per call) showed
  *redundant* work, which is the cheapest kind to remove.
* **Know whether code is latency- or throughput-bound before changing it.**
  The same restructuring (S9) was 15% faster where the kernel waited on a
  division chain and 8% slower where it already ran at 3.2 IPC.
* **Inlining is not free.** Forcing inlining of branchy DD operations made the
  hot loop slower; removing the branches first made the same inlining pay.
* **`perf annotate` finds the non-obvious.** `rep stos` (value-initialized
  `std::complex`) and `__divdc3` (complex division) were each worth 17–45% of a
  kernel and visible nowhere in the source.
* **Distrust references.** Both double-double series return wrong values with
  confident error estimates somewhere; an independent third method and a vote
  were needed.
* **A pointwise accuracy gate needs a distribution check** when the method
  amplifies rounding: any change moves some points across the threshold.
* **Know your build.** LTO only in Release, stripped modules, `RelWithDebInfo`
  dropping LTO, stale NFS attributes and an assembler older than the compiler
  each produced a misleading measurement once.
* **Keep parallel results deterministic cheaply**: compute values in
  parallel, sum them in a fixed order (here by replaying the quadrature).
* **Fix quadrature with panels, not orders.** Every cold and large-x error in
  Section 7 came from one localized feature (a window edge, a kink, a decay
  over a few kT). A panel at the feature fixed it at the default order.
  Raising the order everywhere cost 15–30× and still left some of them.
* **Find the worst entries before guessing.** Listing the largest errors by
  (g, g′, bin) pointed straight at the crossings (Q2) and at the missed
  second panel (Q4). Each time, the aggregate error alone had suggested a
  different cause.
* **Gate a refinement on the quantity it fixes.** The decay breaks were
  needed exactly where a panel is wider than its rule can follow, a number
  the rule itself provides. Fixed thresholds were either too eager (2.2×
  cost) or missed cases.
* **Run convergence checks on the code you keep.** The "raised-order
  anomaly" of Section 7.4 was a pair of runs on an intermediate version
  compared with order 16 on the final one. Six minutes of reruns on the final
  code removed it. Predicting the stored values from the panel layout, to four
  digits, confirmed the cause before anything was rerun.

## 9. What is left

* Eq. (38) is now 50–60% of the hybrid's time at every temperature, and runs
  at high IPC at 100 keV; further gains need fewer operations per pole.
* The standard solver is still dominated by double-double arithmetic: the DD
  asymptotic series and DD kinematics when cold, the DD power series, DD Ê and
  DD exp when hot.
* `compute_dsigma_dT_matrix` still makes two passes (S13 removed the third).
  A combined σ + ∂σ/∂T kernel call, which the rational and power-series
  derivatives nearly provide already, could remove most of the second; the
  hybrid chooses the method for σ and ∂σ/∂T independently, so this needs care.
* Quadrature: the cold slices now cost about twice the old defaults; the
  ridge sub-panels and crossing panels are the place to look for savings,
  since the orders themselves are near their minimum.

## 10. Reproduction

```bash
# once, on the login node (network): dependencies and the venv
git worktree add --detach build/perf/baseline-src e66b4f5
git clone https://github.com/WarrenWeckesser/doubledouble build/perf/deps/doubledouble   # 3db2c17
git clone git@github.com:menahemkrief/planck_integral build/perf/deps/current/planck_integral
uv venv -p python3.12 build/perf/pyenv && VIRTUAL_ENV=build/perf/pyenv uv pip install pybind11 scikit-build-core numpy scipy pytest matplotlib mpmath

# builds (on a compute node)
benchmarks/performance/node.sh benchmarks/performance/build_tree.sh baseline
benchmarks/performance/node.sh benchmarks/performance/build_tree.sh current

# accuracy set and references (second node)
compton_points gen --set grid|hot|wide --out ...; compton_points record --case ... --stride ...
python benchmarks/performance/compare_accuracy.py make-set build/perf/data
compton_points classify / eval --solver hybrid|standard|dd_power|dd_asym|quad256 ...
benchmarks/performance/aux.sh benchmarks/performance/check_accuracy.sh <label> [tree] [previous]

# timings and figures
benchmarks/performance/node.sh benchmarks/performance/run_final.sh <final tree>
python benchmarks/performance/plot_performance.py

# quadrature (Section 7): references on the second node, defaults timed on the first
benchmarks/performance/aux.sh benchmarks/performance/run_quad.sh <tree> 16 <ref dir> <case> ref
benchmarks/performance/node.sh benchmarks/performance/run_quad.sh <tree> 16 <out dir> <case> default
benchmarks/performance/aux.sh benchmarks/performance/run_sweep2.sh <tree> <out dir> <case>...   # also run_sweep.sh, run_esweep.sh
python benchmarks/performance/sweep2_table.py <out dir> <ref dir> <case>...
python benchmarks/performance/final_quad_table.py <before> <after> <ref dir>[:<ref dir>] <case>...
# E-order self-convergence (Section 7.4): raised orders against order 16
benchmarks/performance/node.sh benchmarks/performance/run_quad.sh <tree> 16 <out dir> <case> '{"e_panel_order": 32}' '{"e_panel_order": 64}'
python benchmarks/performance/quad_study.py compare <order-16 npz> <out dir>/<case>__*.npz
```

All raw logs are in `build/perf/logs/` (JSON lines per run, traces as CSV),
profiles in `build/perf/profiles/`; both are gitignored.
