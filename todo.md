# To do

Planned work, roughly in order of value. Most items address an entry in
[`known_limitations.md`](known_limitations.md).

## Accuracy control

- [ ] **Per-entry error estimate.** Evaluate each matrix entry with two
  quadrature resolutions (or an embedded rule) and return the difference
  alongside the result, so users can see when a setting is too low instead
  of running convergence studies by hand.
- [ ] **Defaults that scale with the problem.** Choose `e_panel_order` from
  $E/kT$ and the group width, so single entries in cold material get enough
  points.
- [ ] **Configurable elastic-core rule.** Expose the order of the
  near-forward elastic-core rule (fixed at 8 points) and the double-peak
  threshold (`DOUBLE_PEAK_RATIO_THRESHOLD = 10`), or scale them with the
  other $E'$ orders.
- [ ] **Accurate Planck normalisation.** Replace or wrap `planck_integral`
  near $x \sim 2$, where its relative error reaches 3.3e-5.
- [ ] **Failing derivative near the series switch.** Where every second term of the
  asymptotic series is small, `SmallestTermSum` never sees the size of the terms grow
  twice in a row, and $\partial\Sigma_E/\partial T$ becomes `FAILED_RESULT`. Seen only
  with both energies above $m_ec^2$. Make the test stop there, for example by also
  counting a size that stays the same, or fall back to the power series. Then add the
  example in `known_limitations.md` as a regression point and measure the effect on
  group matrices.

## Guards

- [ ] Check that a weight function's `group_boundaries` equal the kernel's
  `energy_group_boundaries`, and raise if they do not.

## Performance

- [ ] Allow turning off the `logs/compton_multigroup_<pid>.log` files, or choosing
  where they are written.

## Validation

- [ ] **Robust study of the numerical parameters.** These values were set
  empirically and have no recorded justification. Vary each one over the whole
  range of energies, temperatures, group widths and angle bins, measure the error
  and the cost, and keep or replace the value. Then give the reason in the code and
  in `docs/`.
  - $E'$ integral: `ep_k_in` = 2, `DOUBLE_PEAK_RATIO_THRESHOLD` = 10, the 8 points
    of the elastic-core rule
  - $E$ integral: `e_boundary_k` = 5, `log_e_panel_ratio` = 2
  - $\xi$ integral: `xi_peak_k` = 5, `XI_UPPER_EPS` = 1e-10
  - both series: `n_min` = 4
  - `ComptonKernelApproximateSolver`: `FAST_ASYMP_TAU_THRESHOLD` = 0.02
  - tolerance for $\lambda_+ < 1$: 1e-12 in `compute_params`, 256 machine epsilons
    in the approximate kernel and its solver
- [ ] Add a regression test for the cold near-diagonal entries in
  `known_limitations.md`.

## Release

- [ ] Tag a release once the limitations above are documented and the
  published tables reference it.
- [ ] When the MACE paper is published, replace the arXiv citation in the
  README (arXiv:2610.25117) with the journal reference and DOI.
