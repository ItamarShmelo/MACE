# Monte Carlo sampling

The steps of `mc_integrate` in
[compton_multigroup_monte_carlo.cpp](../../src/compton_multigroup/compton_multigroup_monte_carlo/compton_multigroup_monte_carlo.cpp).
The estimator is derived in [theory](../theory/monte_carlo.md), which also
defines the symbols. The incident photon moves along $z$, and the electron velocity
lies in the $x$–$z$ plane.

For each sample, with independent uniform random numbers $r$:

1. **Electron energy** from $p(\lambda) \propto \lambda^2 e^{-\lambda/\tau}$,
   $\lambda \ge 1$. With $\lambda = 1 + \tau t$,

   $$
   \lambda^2 e^{-\lambda/\tau} \propto (1 + 2\tau t + \tau^2t^2)\, e^{-t}
   $$

   which is a mixture of Gamma distributions of $t$ with shape 1, 2 and 3 and the
   relative weights 1, $2\tau$ and $2\tau^2$. `sample_gamma` picks one, and takes
   $-\ln$ of a product of 1, 2 or 3 random numbers as $t$. The missing factor $\beta$
   is a weight of the sample.
2. **Electron direction** $\mu_e = 1 - 2r$.
3. **Transformation to the electron rest frame**:

   $$
   D_0 = \lambda(1 - \beta\mu_e), \qquad
   \cos\theta_i = \frac{1}{D_0}\left[1 - \frac{\lambda}{1+\lambda}(D_0 + 1)\,\beta\mu_e\right]
   $$

   where $\theta_i$ is the direction of the incident photon in that frame.
4. **Scattering direction**, uniform on the sphere: $\cos\theta_0 = 1 - 2r$,
   $\varphi = 2\pi r$. It is rotated by $\theta_i$ to the axes of the lab frame,
   which gives the direction $\Omega'_0$. $\Omega_e$ is the direction of the
   electron.
5. **Transformation back**: $D' = \lambda(1 + \beta\,\Omega'_0\cdot\Omega_e)$, and the
   lab-frame cosine

   $$
   \xi = \frac{\Omega'_{0,z} + \left((\lambda - 1)\,\Omega'_0\cdot\Omega_e + \lambda\beta\right)\mu_e}{D'}
   $$

   cut to $[-1, 1]$. Its bin is $\lfloor(\xi + 1)N/2\rfloor$, at most $N - 1$, where
   $N$ is the number of angle bins.
6. **For every incident group**, with one random number shared by all groups:

   $$
   E = E_g + r\,(E_{g+1} - E_g), \qquad
   A = \frac{1}{1 + (1 - \cos\theta_0)\,D_0E/(m_ec^2)}, \qquad
   E' = D' A D_0 E
   $$

   Find the group of $E'$ and add the [contribution](../theory/monte_carlo.md#estimator)
   to the element.

At the end, each row is divided by $N\langle\beta\rangle\langle w\rangle_g$, with $N$
the number of samples, and multiplied by $\sigma_T$.

**Photons outside the grid.** With `discard_out_of_grid=True` they are ignored,
which matches the deterministic code. With `False` they are counted in the first
or last group. `EnergyTransferMultiplier`, `NumberWeightMultiplier` and
`NumberWeightedEnergyTransferMultiplier` also use the [nearest group](../api/multipliers.md)
for such a photon, but its real energy $E'$.

**Correlations.** One electron and one scattering serve all incident groups, and
one random number their energies. Different rows of a matrix are therefore
statistically correlated.

**Random numbers.** Each call draws a base seed from the generator of the object.
Thread $n$ uses its own `mt19937_64` generator, seeded with this base plus
$n \cdot 6364136223846793005$. A result is thus reproducible for the same `seed`, the
same number of threads and the same order of calls, up to rounding: the order in
which OpenMP adds the contributions of the threads is not fixed. A negative
`seed` uses the time in seconds.

**Cost.** `compute_dsigma_dT_matrix` runs three simulations with independent
random numbers.

<!-- documents: src/compton_multigroup/compton_multigroup_monte_carlo/compton_multigroup_monte_carlo.cpp; at: 0820449 -->
