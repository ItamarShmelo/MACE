# Monte Carlo matrices

`ComptonMonteCarloKernel` estimates the same matrices as
[`ComptonMultigroupKernel`](multigroup.md) by random sampling. It does not take a
kernel. See [theory](../theory/monte_carlo.md) and
[sampling](../algorithms/monte_carlo.md).

```python
import numpy as np
import compton_matrix as cm

boundaries = np.geomspace(1.0, 100.0, 4) * cm.kev
monte_carlo = cm.ComptonMonteCarloKernel(
    boundaries,
    cm.UniformWeightFunction(),
    cm.MCIntegrationConfig(num_samples=200_000, seed=1),
)
T = 10.0 * cm.kev_kelvin
samples = np.array([monte_carlo.compute_sigma_matrix(T) for _ in range(8)])
mean = samples.mean(axis=0)
standard_error = samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
```

No statistical error is returned. Repeat the calculation to estimate it, as in
the example: every call continues the random sequence of the object.

## `ComptonMonteCarloKernel(energy_group_boundaries, weight_function, config=MCIntegrationConfig())`

`energy_group_boundaries` are $G + 1$ energies [erg], > 0 and strictly increasing
(`ValueError` otherwise). NaN and infinity are not detected. `weight_function` is one of the [weights](weights.md).

Properties: `num_groups`, `group_boundaries` and `group_centers`, the geometric
means of the boundaries [erg].

## Methods

Each exists with and without `num_angle_bins`, and returns an array of shape
$(G, G, N)$ or $(G, G)$, indexed like the deterministic matrices.

```
compute_sigma_matrix(num_angle_bins, T, multiplier=ConstantMultiplier())
compute_dsigma_dT_matrix(num_angle_bins, T, multiplier=ConstantMultiplier())
compute_kernel_derivative_contribution(num_angle_bins, T, multiplier=ConstantMultiplier())
```

| Method | Result |
|---|---|
| `compute_sigma_matrix` | $\sigma$ [$\mathrm{cm^2}$] |
| `compute_dsigma_dT_matrix` | the full $d\sigma/dT$ [$\mathrm{cm^2/K}$], from three simulations |
| `compute_kernel_derivative_contribution` | the part of $d\sigma/dT$ from $\partial\Sigma_E/\partial T$ only [$\mathrm{cm^2/K}$] |

`ValueError` if `T` is not finite and positive, or if `num_angle_bins` is less than 1.

## `MCIntegrationConfig`

| Parameter | Default | Meaning |
|---|---|---|
| `num_samples` | 1,000,000 | samples per simulation; each serves all incident groups |
| `seed` | -1 | a non-negative seed; a negative value uses the time |
| `discard_out_of_grid` | `True` | ignore photons that leave the grid; `False` counts them in the first or last group |

`ValueError` if `num_samples` is less than 1. All parameters are also attributes that
can be assigned. **Assigned values are not checked:** `num_samples = 0` gives NaN.

Results with the same seed also depend on the number of OpenMP threads.

With `discard_out_of_grid=False`, the [multipliers](multipliers.md) that look up
groups also use the nearest group for a photon that leaves the grid.

<!-- documents: src/compton_multigroup/bind/_compton_multigroup.cpp, src/compton_multigroup/compton_multigroup_monte_carlo/compton_multigroup_monte_carlo.cpp; at: 0820449 -->
