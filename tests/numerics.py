"""Shared helpers for numerical tests.

A numerical result is compared with a reference through its own error: the
error estimate it reports, the truncation error of a finite difference, or the
scatter of a Monte Carlo mean.
"""

import compton_matrix._compton_multigroup as cm
import numpy as np

ORDER_KEYS = ("xi_order", "xi_tail_order", "ep_edge_order", "ep_interior_order", "e_panel_order")


def uniform_order_config(order, **kwargs):
    """MGIntegrationConfig with the same order everywhere, except where kwargs sets one."""
    return cm.MGIntegrationConfig(**(dict.fromkeys(ORDER_KEYS, order) | kwargs))


def max_rel_diff(actual, reference, *, significant=0.0):
    """Largest relative difference over the elements above `significant` times the peak."""
    actual, reference = np.asarray(actual), np.asarray(reference)
    size = np.abs(reference)
    tested = size > significant * size.max()
    assert tested.any(), "the reference has no significant element"
    return float((np.abs(actual - reference)[tested] / size[tested]).max())


def assert_within_error(result, reference, *, max_rel_error, floor=1e-11):
    """The error of a ComptonResult is covered by its own estimate, and the estimate is small.

    An estimate gives the order of magnitude, so it may be too small by a factor
    of ten. `floor` is the relative rounding error of the prefactor, which no
    estimate includes.
    """
    error = abs(result.value - reference)
    allowed = 10.0 * result.estimated_abs_error + floor * abs(reference)
    assert error <= allowed, (
        f"error {error / abs(reference):.2e} exceeds the reported {result.estimated_rel_error:.2e} (relative)"
    )
    assert result.estimated_abs_error <= max_rel_error * abs(reference), (
        f"reported relative error {result.estimated_rel_error:.2e} exceeds {max_rel_error:.0e}"
    )


def central_difference(f, x, h):
    """Derivative of f at x and its error estimate, from central differences with steps h and h/2.

    The O(h^2) error is extrapolated away. The estimate is the size of that
    correction, which bounds the remaining error.
    """
    coarse = (f(x + h) - f(x - h)) / (2.0 * h)
    fine = (f(x + h / 2.0) - f(x - h / 2.0)) / h
    correction = (fine - coarse) / 3.0
    return fine + correction, np.abs(correction)


def mean_and_standard_error(samples):
    """Mean over the first axis and the standard error of that mean."""
    samples = np.asarray(samples)
    return samples.mean(axis=0), samples.std(axis=0, ddof=1) / np.sqrt(len(samples))


def assert_statistically_equal(actual, standard_error, reference, *, max_rel_standard_error=0.15):
    """Both agree within six standard errors, and the standard error is small enough to matter."""
    scale = np.abs(reference)
    assert np.all(standard_error < max_rel_standard_error * scale), (
        f"too much noise: relative standard error {np.max(standard_error / scale):.2e}"
    )
    z = np.abs(actual - reference) / standard_error
    assert np.all(z < 6.0), f"off by {z.max():.1f} standard errors"
