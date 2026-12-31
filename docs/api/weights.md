# Weights

The spectra assumed inside an incident group. The formulas are in
[theory](../theory/weights.md). The constructors take keyword arguments only.

```python
import compton_matrix as cm

boundaries = [1.0 * cm.kev, 10.0 * cm.kev, 100.0 * cm.kev]
weight = cm.PlanckWeightFunction(cap_x=25.0, group_boundaries=boundaries)

T = 5.0 * cm.kev_kelvin
print(weight.weight(12.0 * cm.kev, T))
print(weight.compute_denominator(boundaries[0], boundaries[1], T) / cm.kev)
```

| Class | Spectrum |
|---|---|
| `UniformWeightFunction()` | constant |
| `WienWeightFunction(group_boundaries=...)` | $x^3e^{-x}$, scaled per group so that it cannot underflow |
| `PlanckWeightFunction(cap_x=..., group_boundaries=...)` | Planck below `cap_x`, Wien above, also scaled |
| `CappedPlanckWeightFunction(cap_x=...)` | Planck below `cap_x`, constant above |
| `CappedWienWeightFunction(cap_x=...)` | Wien below `cap_x`, constant above |

| Parameter | Meaning | Range |
|---|---|---|
| `cap_x` | value of $x = E/(kT)$ at which the formula changes; the README and the tests use 25 | > 0 |
| `group_boundaries` | energies [erg] | at least 2, finite, not negative, strictly increasing |

`ValueError` for other values.

**`group_boundaries` must be the same as the `energy_group_boundaries` of the
matrix.** This is not checked, and a mismatch gives wrong results without an
error.

## Methods

E in erg, T in K. The matrix classes call these; users rarely need them.

| Method | Returns |
|---|---|
| `weight(E, T)` | $w$, dimensionless |
| `d_weight_dT(E, T)` | $\partial w/\partial T$ [1/K] |
| `d_log_weight_dT(E, T)` | $\partial\ln w/\partial T$ [1/K] |
| `compute_denominator(E_left, E_right, T)` | $D = \int w\,dE$ [erg] |
| `d_denominator_dT(E_left, E_right, T)` | $dD/dT$ [erg/K] |
| `peak_energy(T)` | energy of the maximum [erg], `None` for the uniform weight |
| `cap_x()` | the cap; only the classes that have one |

For `WienWeightFunction` and `PlanckWeightFunction`, `E_left` and `E_right` must
be two consecutive group boundaries. The methods do not check their arguments.

A Python subclass cannot define a new weight: the matrix classes ignore
overridden methods and call the C++ ones.

<!-- documents: src/compton_multigroup/bind/_compton_multigroup.cpp, src/compton_multigroup/weight_function.cpp; at: 0820449 -->
