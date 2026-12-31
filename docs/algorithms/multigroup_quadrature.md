# Multigroup quadrature

`ComptonMultigroupKernel` evaluates the [group integrals](../theory/multigroup.md)
with nested Gauss–Legendre rules. The integrand has narrow peaks whose position
and width are known. The code cuts each integration range into panels around
them and uses a fixed number of points per panel. Nothing is refined adaptively,
and no error is reported. Convergence is checked by raising the orders.

The code is
[compton_multigroup_deterministic.cpp](../../src/compton_multigroup/compton_multigroup_deterministic/compton_multigroup_deterministic.cpp).
The settings are fields of
[`MGIntegrationConfig`](../api/multigroup.md#mgintegrationconfig).

## Structure

```
for each incident group g:                          (OpenMP, dynamic)
    nodes E and weights w, D*dp/dT                  panels in E
    for g' = g, g+1, ... then g-1, g-2, ...         until the cutoff
        for each angle bin and each node E:         (OpenMP tasks)
            integrate over E'                       panels in E'
                integrate f*Sigma_E and
                f*dSigma_E/dT over xi               panels in xi
        sigma, dsigma/dT = 2*pi/D * sums over the nodes E
```

The nodes $E$ are the same for all $g'$ and all angle bins. Every point gives
$\Sigma_E$ and $\partial\Sigma_E/\partial T$ from a single call of the kernel.

## Panel rules

Three rules integrate a panel $[a, b]$ with $N$ points:

| Rule | Substitution | Points are dense near |
|---|---|---|
| GL | $x$ linear | neither end |
| log | $x = e^u$, $u$ from $\ln a$ to $\ln b$ | $a$ |
| rlog | $x = a + b - e^u$, $u$ from $\ln a$ to $\ln b$ | $b$ |

They are `legendre_integrate`, `log_legendre_integrate` and
`rlog_legendre_integrate` in [gauss_legendre.hpp](../../src/utilities/gauss_legendre.hpp).

## Angle integral

`integrate_xi_bin`, for fixed $E$, $E'$ and a bin $[\xi_{lo}, \xi_{hi}]$. With the
[peak position and width](../theory/kernel.md#properties)

$$
d = \frac{|\gamma'-\gamma|}{\gamma\gamma'}, \qquad \xi_{pk} = 1 - d, \qquad
\sigma_\xi = \frac{\sqrt{\tau\,|\gamma'-\gamma|\,(2 + |\gamma'-\gamma|)}}{\gamma\gamma'}
$$

1. **Peak at the forward end.** If $d \le \sigma_\xi$, and in addition
   $\sigma_\xi \le 0.1$ or $|\gamma'-\gamma|/\gamma \le 0.1$, the kernel rises steeply
   towards $\xi = 1$. One rlog rule covers the bin, in the variable
   $t = \xi - \xi_{lo}$ from $10^{-14}(\xi_{hi} - \xi_{lo})$ to $\xi_{hi} - \xi_{lo}$
   (`endpoint_localized_xi`; 0.1 is `XI_ENDPOINT_EPS`).
2. **Peak outside the bin.** If $[\xi_{pk} - 5\sigma_\xi, \xi_{pk} + 5\sigma_\xi]$ does
   not reach into the bin, one GL rule covers it.
3. **Peak inside.** The part of that window inside the bin gets a GL rule of
   order `xi_order`. Each remaining side gets one of order `xi_tail_order`,
   unless it is shorter than 1e-14 of the bin.

Defaults: both orders 48, window `xi_peak_k` = 5.

*Why.*

- Without $d \le \sigma_\xi$, step 1 was also used for energetic photons in cool gas,
  whose peak lies well below $\xi = 1$. The rule missed it, and the integral could
  come out 98% too low (commit 407d49c).
- The alternative $|\gamma'-\gamma|/\gamma \le 0.1$ in step 1 once applied only above
  $kT = 0.511$ keV. Below, GL rules left errors of
  1e-6 to 2e-5 in whole matrices (commit dcf7720).
- `xi_tail_order` was 16. In the top groups at 1 keV this left 11% error in the
  derivative. The error stops improving at 48 (commit 6949cb1).
- The end of the last bin, $\xi = 1 - 10^{-10}$ (`XI_UPPER_EPS`), and the window of 5
  widths have no recorded reason; see [below](#settings-that-still-need-a-study).

The numbers are from the revision notes of the MACE paper.

## Scattered-energy integral

`integrate_Ep_ridge`, for fixed $E$, the group $[E'_{lo}, E'_{hi}]$ and the angle bin.
As a function of $E'$ and $\xi$ the kernel is a ridge along the cold Compton line
$E'_c(\xi)$ with the width $\sigma_{E'}(\xi)$. Over the bin the ridge extends from the
center $c_{lo} = E'_c(\xi_{lo})$, with the width $\sigma_{lo} = \sigma_{E'}(\xi_{lo})$,
to the center $c_{hi} = E'_c(\xi_{hi})$, with the width
$\sigma_{hi} = \sigma_{E'}(\xi_{hi})$.

The main interval $[m_{lo}, m_{hi}]$ is that range plus 5 widths (`ep_k_cut`), cut to
the group:

$$
m_{lo} = c_{lo} - 5\sigma_{lo}, \qquad
m_{hi} = \max_{\xi\,\in\,\text{bin}}\left[E'_c(\xi) + 5\sigma_{E'}(\xi)\right]
$$

The maximum is taken at $1 - \xi = 5^2\tau/(2\gamma^2)$, or at the nearest edge of the
bin if this angle is outside. The formula holds near $\xi = 1$, where the maximum can
lie inside the bin.

There are three cases, tested in this order.

**A. Narrow forward feature.** If $\sigma_{lo}/\sigma_{hi} > 10$, and the interval
$[c_{hi} - 5\sigma_{hi}, c_{hi} + 5\sigma_{hi}]$ reaches into the main interval, this
interval (the core) gets its own panel. It happens in the most forward bin, where
$\sigma_{E'} \to 0$.

| Panel | Rule | Order |
|---|---|---|
| $E'_{lo}$ to $m_{lo}$ | rlog | `ep_edge_order` |
| $m_{lo}$ to the core | GL | `ep_edge_order` |
| core, $c_{hi} \pm 5\sigma_{hi}$ | GL | 8, fixed |
| core to $m_{hi}$ | GL | `ep_interior_order` |
| $m_{hi}$ to $E'_{hi}$ | log if $E'_{hi}/m_{hi} > 2$, else GL | `ep_edge_order` |

**B. Ridge outside the group** ($m_{lo} \ge m_{hi}$ after cutting). One rule of
order `ep_edge_order` for the whole group: rlog if $E'_{hi} \le c_{lo}$, otherwise log
if $E'_{hi}/E'_{lo} > 2$, otherwise GL.

**C. Otherwise.** The tails on both sides are as in case A. The main interval is
split at $c_{lo} + 2\sigma_{lo}$ and $c_{hi} - 2\sigma_{hi}$ (`ep_k_in` = 2) into edge,
interior and edge panels, with the orders `ep_edge_order` and `ep_interior_order`. If
the two points are in the wrong order, one panel of order `ep_interior_order` covers
the main interval.

Default for both orders: 24. Empty panels are skipped everywhere.

*Why.*

- 5 widths: $e^{-12.5} \approx$ 4e-6 of the peak remains outside, and the tail panels
  cover that.
- Edge panels contain the steepest fall of the integrand (design notes at commit
  9d27888).
- Case A: a single panel over several keV cannot resolve a feature of about
  1e-3 eV. The result changed by 1–3% with the order. In the other bins
  $\sigma_{lo}/\sigma_{hi}$ is between 1 and 3 (same notes).
- $m_{hi}$ was the larger value of the two bin edges before commit 570f45e, and
  still is in the MACE paper. In cold gas that lost 96% to 100% of the photons
  scattered to $E' > E$ in the most forward bin
  ([known_limitations.md](../../known_limitations.md)).
- `ep_k_in` = 2, the ratio 10 and the order 8 of the core panel have no recorded
  reason; see [below](#settings-that-still-need-a-study).

## Incident-energy integral

`integrate_E`, over the incident group $[E_{lo}, E_{hi}]$.

1. **Upper limit.** If $E_{lo} + 25 kT < E_{hi}$ and the weight there is below 1e-8 of
   $w(E_{lo})$, the integral ends at $E_{lo} + 25 kT$. The normalization $D$ always
   covers the whole group.
2. **Boundary layers.** Panels of $5\sigma_{E'}(\xi = -1)$ at both ends
   (`e_boundary_k` = 5), if both fit.
3. **Weight peak.** The middle panel is split at `peak_energy(T)` if that lies
   inside.
4. **Rule per panel**, order `e_panel_order` = 16: GL if $b/a \le 2$
   (`log_e_panel_ratio`). Otherwise log if $w(a) \ge w(b)$, else rlog.

*Why.*

- Step 1: over $25 kT$, 16 points integrate $e^{-E/kT}$ to rounding, and 1e-11 of the
  weight lies beyond. Before commit fe7b5c1 the points were spread over the whole
  group. Rows of groups many $kT$ wide were up to 100% wrong. The part of a row
  that comes only from the upper end of such a group is lost; it is below 1e-11
  of the row. The MACE paper does not have this step.
- Order 16: with 12, the $E$ integral limited the accuracy at some temperatures, to
  3.4e-6 (root mean square) at 10 keV. With 16 it was 1.2e-7 (commit aa23bbc and
  revision notes).
- `e_boundary_k` = 5 and `log_e_panel_ratio` = 2 have no recorded reason; see
  [below](#settings-that-still-need-a-study).

With `WienWeightFunction` and `PlanckWeightFunction`, $w(b)$ at the upper boundary
of the group belongs to the next group and has a different shift. It can select
rlog instead of log in step 4. This changes only the accuracy. In a test with
groups 10–100 and 100–300 keV and a Wien weight at $kT = 10$ keV, the error of one
element was 1.1e-9 instead of 1.6e-11 at the default order (checked for these
docs).

## Settings that still need a study

These values were set empirically, as far as the author knows, and no record of the
calibration was found:

| Value | Setting |
|---|---|
| end of the last angle bin, $1 - \xi = 10^{-10}$ | `XI_UPPER_EPS`, fixed |
| half-width of the $\xi$ window, 5 | `xi_peak_k` |
| where the edge panels in $E'$ end, 2 | `ep_k_in` |
| width ratio for case A, 10 | `DOUBLE_PEAK_RATIO_THRESHOLD`, fixed |
| order of the core panel, 8 | fixed |
| boundary layers in $E$, 5 | `e_boundary_k` |
| largest ratio of a linear panel in $E$, 2 | `log_e_panel_ratio` |

A parameter study that justifies or replaces them is planned in
[todo.md](../../todo.md).

## Group cutoff

For each $g$, the diagonal element $g' = g$ comes first. Then $g'$ increases, and stops
after the first group whose angle-summed $|\sigma|$ is below `cutoff_ratio` times the
diagonal value. The same follows for decreasing $g'$. Skipped elements are 0 in
both matrices. `cutoff_ratio` = 1e-8 by default; `None` computes everything.

*Why.* $\sigma$ decides for both matrices because it falls steadily away from the
diagonal. $d\sigma/dT$ changes sign, so one small element does not mean that the next
is small. For 32 groups from 0.1 to 500 keV the skipped part of $d\sigma/dT$ was at
most 4e-9 of a row (known_limitations.md).

With a multiplier the test uses the multiplied values.

## Assembly

For every angle bin, the values at the nodes $E$ are combined to the integrands
$I_\sigma$ of $\sigma$ and $I_{d\sigma}$ of $d\sigma/dT$:

$$
I_\sigma = wK, \qquad I_{d\sigma} = w\,\partial K + D\,\frac{\partial p}{\partial T}\,K,
\qquad D\,\frac{\partial p}{\partial T} = w\left[\frac{\partial\ln w}{\partial T} - \frac{1}{D}\frac{dD}{dT}\right]
$$

$K$ and $\partial K$ are the inner integrals of $f \Sigma_E$ and
$f \partial\Sigma_E/\partial T$. `integrate_E` runs once to collect the nodes and again
to sum the stored values, so both passes must visit the panels in the same order.

## Parallel execution

Threads take one incident group at a time. The work for one $g'$ is a loop over
(angle bin, node $E$), divided into 64 OpenMP tasks, which idle threads also take.
64 is the limit up to which GCC's runtime does not run a task loop serially on
one thread (comment at `integrate_kernel_at_E_nodes`).

The bindings do not release the Python GIL. Use separate processes to run
several matrices at once.

Every matrix calculation appends two lines to `logs/compton_multigroup_<pid>.log` in
the current directory.

## Accuracy

There is no error estimate. Known cases that need higher orders, with
measurements, are in known_limitations.md. The most important one is single
elements for photons with $E \gg kT$ in cold material, which need a larger
`e_panel_order`. The row sums are accurate there.

<!-- documents: src/compton_multigroup/compton_multigroup_deterministic/compton_multigroup_deterministic.cpp, src/compton_multigroup/compton_multigroup_deterministic/compton_multigroup_deterministic.hpp, src/utilities/gauss_legendre.hpp; at: f61d8d6 -->
