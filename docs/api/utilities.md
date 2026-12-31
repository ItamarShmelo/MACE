# Constants, rules and diagnostics

## Constants

`compton_matrix` exports the first six. All are in `compton_matrix._units`, in CGS
units, defined in [units.hpp](../../src/utilities/units.hpp).

| Name | Value | Meaning |
|---|---|---|
| `kev` | 1.602176634e-9 | erg per keV |
| `kev_kelvin` | 11604518.12155 | K per keV |
| `me_c2` | 8.187105787993617e-7 | electron rest energy [erg] |
| `k_boltz` | 1.380649e-16 | Boltzmann constant [erg/K] |
| `sigma_thomson` | 6.65245873216e-25 | Thomson cross section [$\mathrm{cm^2}$] |
| `mbarn` | 1e-27 | millibarn [$\mathrm{cm^2}$] |
| `barn` | 1e-24 | barn [$\mathrm{cm^2}$] |
| `r_e2` | 7.940787682e-26 | classical electron radius squared, $3\sigma_T/(8\pi)$ [$\mathrm{cm^2}$] |
| `ev`, `ev_kelvin` | | the same as for keV, per eV |
| `clight`, `planck_constant`, `sigma_sb`, `arad`, `me`, `Navogadro` | | speed of light, Planck, Stefan–Boltzmann and radiation constant, electron mass, Avogadro constant |

## Special functions

In `compton_matrix._compton_differential_cross_section`; see
[special functions](../algorithms/special_functions.md).

| Function | Returns |
|---|---|
| `scaled_K1(x)`, `scaled_K2(x)` | $e^xK_1(x)$, $e^xK_2(x)$ |
| `kappa_ratio(tau)` | $K_1(1/\tau)/K_2(1/\tau)$ |
| `ehat_cf(m, x)` | $e^xE_m(x)$ for real $x > 0$; for $m = 1$ and $x < 4$ by the Taylor series, in spite of the name |

Functions with a leading underscore in this module (`_scaled_expint`,
`_rational_poles`, `_rational_closed`, `_rational_taylor`, `_rational_pole`) give
the tests access to parts of the rational kernel.

## Quadrature rules

In `compton_matrix._utilities`:

| Function | Returns |
|---|---|
| `gauss_legendre_rule(N)` | `(nodes, weights)` on $[-1, 1]$ |
| `gauss_laguerre_rule(N)` | `(nodes, weights)` for $\int_0^\infty f(x)\,e^{-x}\,dx$ |

Both use the Golub–Welsch method: the nodes are the eigenvalues of the tridiagonal
Jacobi matrix, and the weights follow from the first components of its
eigenvectors. The eigenvalue solver is `tql2` in
[gauss_laguerre.hpp](../../src/utilities/gauss_laguerre.hpp).

## Tools for the multigroup integration

In `compton_matrix._compton_multigroup`. They show what the
[multigroup quadrature](../algorithms/multigroup_quadrature.md) does.

| Function | Returns |
|---|---|
| `ridge_thermal_width(E, xi, T)` | $\sigma_{E'}$ [erg] |
| `cold_recoil_lo(E, xi_lo)`, `cold_recoil_hi(E, xi_hi)` | cold Compton energy $E'_c$ [erg] at the lower and upper edge of a bin |
| `compute_ridge_bounds(E, xi_lo, xi_hi, T)` | `RidgeBounds` with `cold_lo`, `cold_hi`, `sigma_lo`, `sigma_hi` [erg] |
| `endpoint_localized_xi(gamma, gamma_p, tau)` | whether the $\xi$ integral uses the rlog rule for the whole bin |
| `XI_ENDPOINT_EPS` | the threshold 0.1 in that test |

Three adaptive integrators for a Python function are there for comparisons. The
matrices do not use them.

```
adaptive_legendre_integrate(integrand, base_order, a, b, tol=1e-8, max_depth=15)
adaptive_log_legendre_integrate(integrand, base_order, a, b, tol=1e-8, max_depth=15)
adaptive_rlog_legendre_integrate(integrand, base_order, a, b, tol=1e-8, max_depth=15)
```

They compare the rule on an interval with the sum over its two halves, and divide
further until the relative difference is at most `tol`, or `max_depth` is reached.
Reaching `max_depth` is not reported. The last two use the log and rlog
[substitutions](../algorithms/multigroup_quadrature.md#panel-rules) and need
a > 0.

<!-- documents: src/utilities/units.hpp, src/utilities/bind/_units.cpp, src/utilities/bind/_utilities.cpp, src/utilities/gauss_legendre.hpp, src/utilities/gauss_laguerre.hpp, src/compton_multigroup/bind/_compton_multigroup.cpp; at: 0820449 -->
