# Multipliers

A multiplier $f(E, E', \xi)$ is a factor inside the integrals of
[`ComptonMultigroupKernel`](multigroup.md) and
[`ComptonMonteCarloKernel`](monte_carlo.md). The formulas are in
[theory](../theory/multigroup.md#multipliers).

They are not exported by `compton_matrix` itself:

```python
import numpy as np
import compton_matrix as cm
from compton_matrix._compton_kernel_multipliers import LegendreMultiplier0123

boundaries = np.geomspace(1.0, 100.0, 4) * cm.kev
multigroup = cm.ComptonMultigroupKernel(boundaries, cm.UniformWeightFunction())
kernel = cm.ComptonKernelSolver()
T = 10.0 * cm.kev_kelvin

sigma, _ = multigroup.compute_sigma_and_dsigma_dT(kernel, T)
sigma_1, _ = multigroup.compute_sigma_and_dsigma_dT(kernel, T, LegendreMultiplier0123(1))
print(sigma_1 / sigma)                  # mean scattering cosine per group pair
```

| Class | Arguments | $f$ | Unit |
|---|---|---|---|
| `EpMultiplier` | – | $E'$ | erg |
| `EpOverEMultiplier` | – | $E'/E$ | – |
| `EpOverETimesXiMultiplier` | – | $\xi E'/E$ | – |
| `EMinusEpMultiplier` | – | $E - E'$ | erg |
| `EnergyMomentMultiplier` | `n`, at least 0 | $((E' - E)/E)^n$ | – |
| `LegendreMultiplier0123` | `n` = 0, 1, 2, 3 | $P_n(\xi)$ | – |
| `EnergyTransferMultiplier` | `energy_group_boundaries`, `energy_group_centers` | $(E' - E)/(\overline E_{g'} - \overline E_g)$, 1 on the diagonal | – |
| `NumberWeightMultiplier` | the same | $\overline E_g/E$ | – |
| `NumberWeightedEnergyTransferMultiplier` | the same | product of the two | – |

`ConstantMultiplier`, the default, is in `compton_matrix._compton_multigroup`.

For the last three, `energy_group_boundaries` has $G + 1$ strictly increasing
energies and `energy_group_centers` the $G$ representative energies
$\overline E_g$ [erg]. `ValueError` if the lengths do not match, if the boundaries are
not increasing, or if `n` is out of range.

`NumberWeightedEnergyTransferMultiplier` is the one for a transport operator that
conserves the number of photons; the
[theory page](../theory/multigroup.md#energy-transfer-multipliers) gives the
operator. The two other classes are its factors.

- The group boundaries must be the ones of the matrix. This is not checked.
- For an energy outside the boundaries, the last three classes use the nearest group.
  $E$ and $E'$ then count as the same group, with the energy factor 1, if both are on
  the same side outside the grid, or if one is outside and the other in the group next
  to it. The factor $\overline E_g/E$ and the difference $E' - E$ use the real energies.
  This matters with `discard_out_of_grid=False` in the Monte Carlo class, and with the
  fixed-energy integrals.
- With odd moments and `EMinusEpMultiplier` the values change sign. The
  [cutoff](../algorithms/multigroup_quadrature.md#group-cutoff) is applied to the
  multiplied values, so use `cutoff_ratio=None` if small elements matter.
- A new multiplier cannot be written in Python. It needs a C++ class.

<!-- documents: src/kernel_multipliers/bind/_compton_kernel_multipliers.cpp; at: 0820449 -->
