# Group matrices

`ComptonMultigroupKernel` computes $\sigma(g\to g', i; T)$ and $d\sigma/dT$ by
quadrature. The definitions are in [theory](../theory/multigroup.md), the method in
[multigroup quadrature](../algorithms/multigroup_quadrature.md).

```python
import numpy as np
import compton_matrix as cm

boundaries = np.geomspace(1.0, 100.0, 6) * cm.kev      # 5 groups

multigroup = cm.ComptonMultigroupKernel(
    energy_group_boundaries=boundaries,
    weight_function=cm.WienWeightFunction(group_boundaries=boundaries),
)
sigma, dsigma_dT = multigroup.compute_sigma_and_dsigma_dT(
    cm.ComptonKernelSolver(),
    num_angle_bins=4,
    T=10.0 * cm.kev_kelvin,
)
print(sigma.shape)                                     # (5, 5, 4)
print(sigma.sum(axis=(1, 2)) / cm.sigma_thomson)       # total per incident group
```

## `ComptonMultigroupKernel(energy_group_boundaries, weight_function, config=MGIntegrationConfig())`

| Parameter | Meaning |
|---|---|
| `energy_group_boundaries` | $G + 1$ energies [erg]: finite, > 0, strictly increasing |
| `weight_function` | one of the [weights](weights.md) |
| `config` | [`MGIntegrationConfig`](#mgintegrationconfig) |

`ValueError` if the boundaries are invalid. The settings are read once, in the
constructor.

Properties: `num_groups` ($G$) and `group_boundaries` (array of $G + 1$ energies).

### `compute_sigma_and_dsigma_dT`

```
compute_sigma_and_dsigma_dT(kernel, num_angle_bins, T, multiplier=ConstantMultiplier())
compute_sigma_and_dsigma_dT(kernel, T, multiplier=ConstantMultiplier())
```

| Parameter | Meaning |
|---|---|
| `kernel` | a `ComptonKernelSolver`, or another [solver](kernels.md#solvers) (any `ComptonKernelSolverBase`) |
| `num_angle_bins` | number $N \ge 1$ of equal bins of $\xi$ in $[-1, 1]$ |
| `T` | electron temperature [K], > 0; also the temperature of the weight |
| `multiplier` | a [multiplier](multipliers.md) |

Returns `(sigma, dsigma_dT)`, arrays of shape $(G, G, N)$ indexed
`[incident group, scattered group, angle bin]`. Bin 0 is backscattering,
starting at $\xi = -1$. Without `num_angle_bins` the shape is $(G, G)$ and the
matrices are integrated over all angles.

Units are $\mathrm{cm^2}$ and $\mathrm{cm^2/K}$ per free electron, times the unit of
the multiplier. `dsigma_dT` is the full derivative, including the weight.

- The single-method classes, such as `ComptonKernelRational`, are not accepted
  (`TypeError`).
- `ValueError` if `num_angle_bins` < 1.
- `ValueError` if `T` is not finite and positive.
- Kernel values that fail count as 0 and are not reported. A solver with
  `verbose=True` prints them.
- Elements skipped by the cutoff are exactly 0.
- It appends to `logs/compton_multigroup_<pid>.log` in the current directory, and
  creates `logs/` if needed.
- It uses all OpenMP threads. Set `OMP_NUM_THREADS` to limit them. The GIL is not
  released.

### Integrals at a fixed energy

```
compute_xi_integral_sigma(kernel, E, Ep, num_xi_bins, T, multiplier=ConstantMultiplier())
compute_xi_integral_dsigma_dT(kernel, E, Ep, num_xi_bins, T, multiplier=ConstantMultiplier())
compute_Ep_xi_integral_sigma(kernel, E, Ep_lo, Ep_hi, num_xi_bins, T, multiplier=ConstantMultiplier())
compute_Ep_xi_integral_dsigma_dT(kernel, E, Ep_lo, Ep_hi, num_xi_bins, T, multiplier=ConstantMultiplier())
```

They return an array of length `num_xi_bins`: the integral of $\Sigma_E$ or
$\partial\Sigma_E/\partial T$ over each bin of $\xi$, and for the last two also over
$E'$ from `Ep_lo` to `Ep_hi`. **There is no factor $2\pi$ and no weight.** The
energies need not be group boundaries. The units are $\mathrm{cm^2/erg}$ and
$\mathrm{cm^2}$ (per K for the derivatives).

`ValueError` if an energy is not finite and positive, if `Ep_lo` is not below
`Ep_hi`, if `num_xi_bins` < 1, or if `T` is
not finite and positive.

## `MGIntegrationConfig`

`MGIntegrationConfig(cutoff_ratio=1e-8, xi_order=None, ...)`. The effect of each
setting is described in
[multigroup quadrature](../algorithms/multigroup_quadrature.md).

| Parameter | Default | Allowed | Meaning |
|---|---|---|---|
| `cutoff_ratio` | 1e-8 | > 0 or `None` | stop at groups with $\sigma$ below this fraction of the diagonal; `None` computes all |
| `xi_order` | `None` (48) | at least 1 | points of the $\xi$ panel at the peak |
| `xi_peak_k` | 5.0 | > 0 | half-width of that panel in units of $\sigma_\xi$ |
| `xi_tail_order` | `None` (48) | at least 1 | points of the $\xi$ panels beside it |
| `ep_k_cut` | 5.0 | > `ep_k_in` | half-width of the main $E'$ interval in units of $\sigma_{E'}$ |
| `ep_k_in` | 2.0 | at least 0 | where the edge panels in $E'$ end |
| `ep_edge_order` | `None` (24) | at least 1 | points of the $E'$ edge and tail panels |
| `ep_interior_order` | `None` (24) | at least 1 | points of the $E'$ interior panel |
| `e_panel_order` | `None` (16) | at least 1 | points of each $E$ panel |
| `log_e_panel_ratio` | 2.0 | > 1 | $E$ panels with a larger ratio of their ends are logarithmic |
| `e_boundary_k` | 5.0 | > 0 | width of the $E$ boundary layers in units of $\sigma_{E'}(\xi = -1)$ |

Some of the defaults were set empirically and
[still need a study](../algorithms/multigroup_quadrature.md#settings-that-still-need-a-study).

`None` for an order means the default, also if the default changes in a later
version. `effective_xi_order()`, `effective_xi_tail_order()`,
`effective_ep_edge_order()`, `effective_ep_interior_order()` and
`effective_e_panel_order()` return the numbers in use.

The constructor raises `ValueError` for values that are not allowed. All parameters
are also attributes that can be assigned. **Assigned values are not checked.**

**Checking convergence.** Results carry no error estimate. Double the orders and
compare. For cold material and $E \gg kT$, start with `e_panel_order`
([known_limitations.md](../../known_limitations.md)).

<!-- documents: src/compton_multigroup/bind/_compton_multigroup.cpp, src/compton_multigroup/compton_multigroup_deterministic/compton_multigroup_deterministic.cpp; at: f61d8d6 -->
