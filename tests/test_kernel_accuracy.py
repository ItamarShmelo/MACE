"""
Accuracy of every pointwise kernel against high-precision integrals.

The references in kernel_references.json are 90-digit integrals of the exact
kernel and its temperature derivative, written by
benchmarks/generate_rational_references.py on the performance-analysis branch.

A result must be within ten times its own error estimate, and the estimate must
be small. Each backend is tested where it is meant to be used.
"""

import json
from pathlib import Path

import compton_matrix as cm
import pytest
from numerics import assert_within_error

# (E, E', xi, kT, sigma_E, d sigma_E/dT), energies in keV and values in CGS units
POINTS = json.loads(Path(__file__).with_name("kernel_references.json").read_text())["points"]


def _select(condition):
    """Test points for which condition(E, kT) holds, with energies in keV."""
    points = [pytest.param(p, id="E{}-Ep{}-xi{}-kT{}".format(*p)) for p in POINTS if condition(p[0], p[3])]
    assert points
    return points


ALL = _select(lambda E, kT: True)
COLD = _select(lambda E, kT: kT <= 5)
COLD_LOW_ENERGY = _select(lambda E, kT: kT <= 5 and E < 1)
COLD_ABOVE_1_KEV = _select(lambda E, kT: kT <= 5 and E >= 1)
AT_20_KEV = _select(lambda E, kT: kT == 20)
WARM = _select(lambda E, kT: kT >= 20)
HOT = _select(lambda E, kT: kT >= 100 or (kT >= 50 and E >= 10))


@pytest.fixture(params=["sigma_E", "dsigma_E_dT"])
def evaluate(request):
    """Function (kernel, point) -> (result, reference) for one of the two quantities."""

    def call(kernel, point):
        E, Ep, xi, kT, sigma, dsigma_dT = point
        result = getattr(kernel, request.param)(E * cm.kev, Ep * cm.kev, xi, kT * cm.kev_kelvin)
        return result, sigma if request.param == "sigma_E" else dsigma_dT

    return call


@pytest.mark.parametrize("point", ALL)
@pytest.mark.parametrize(
    "kernel", [cm.ComptonKernelSolver(), cm.ComptonKernelHybridSolver()], ids=["standard", "hybrid"]
)
def test_solver(evaluate, kernel, point):
    """The solvers are accurate in every regime."""
    assert_within_error(*evaluate(kernel, point), max_rel_error=3e-6)


@pytest.mark.parametrize("point", ALL)
def test_rational_kernel(evaluate, point):
    assert_within_error(*evaluate(cm.ComptonKernelRational(), point), max_rel_error=1e-6)


@pytest.mark.parametrize("point", HOT)
def test_power_series(evaluate, point):
    assert_within_error(*evaluate(cm.ComptonPowerSeries(), point), max_rel_error=2e-3)


@pytest.mark.parametrize("point", WARM)
def test_double_double_power_series(evaluate, point):
    assert_within_error(*evaluate(cm.ComptonPowerSeries(high_precision=True), point), max_rel_error=2e-7)


@pytest.mark.parametrize("point", COLD_ABOVE_1_KEV)
def test_asymptotic_series(evaluate, point):
    assert_within_error(*evaluate(cm.ComptonKernelAsymptoticSeries(), point), max_rel_error=2e-6)


@pytest.mark.parametrize("point", COLD_LOW_ENERGY)
def test_asymptotic_series_reports_cancellation(evaluate, point):
    """Below 1 keV cancellation can leave as few as two digits, and the estimate must say so."""
    assert_within_error(*evaluate(cm.ComptonKernelAsymptoticSeries(), point), max_rel_error=0.6)


@pytest.mark.parametrize("point", COLD)
def test_double_double_asymptotic_series(evaluate, point):
    assert_within_error(*evaluate(cm.ComptonKernelAsymptoticSeries(high_precision=True), point), max_rel_error=2e-8)


@pytest.mark.parametrize("point", AT_20_KEV)
@pytest.mark.parametrize("high_precision", [False, True], ids=["double", "double-double"])
def test_asymptotic_series_stops_when_it_diverges(evaluate, high_precision, point):
    """With eps_rel = 0 only the growth of the terms can stop the series."""
    series = cm.ComptonKernelAsymptoticSeries(eps_rel=0.0, high_precision=high_precision)
    result, reference = evaluate(series, point)
    assert result.terms_used < 200
    assert_within_error(result, reference, max_rel_error=5e-6)


def test_asymptotic_series_without_convergence_raises(evaluate):
    """At 0.1 keV the terms do not grow within n_max, so with eps_rel = 0 nothing stops the series."""
    point = next(p for p in POINTS if p[:4] == [10.0, 10.5, 0.0, 0.1])
    with pytest.raises(RuntimeError, match="failed to converge"):
        evaluate(cm.ComptonKernelAsymptoticSeries(eps_rel=0.0), point)


# The quadrature is a cross-check. Its estimate, the difference between two
# orders, can be zero by chance, so the values get a fixed tolerance.
@pytest.mark.parametrize("point", WARM)
@pytest.mark.parametrize("form", [cm.QuadratureForm.PreIBP, cm.QuadratureForm.PostIBP], ids=["pre-IBP", "post-IBP"])
def test_quadrature(evaluate, form, point):
    result, reference = evaluate(cm.ComptonKernelQuadrature(256, form), point)
    assert result.value == pytest.approx(reference, rel=3e-6, abs=0.0)


# The approximate solver is specified to 1%, which its estimate does not include.
@pytest.mark.parametrize("point", ALL)
def test_approximate_solver(evaluate, point):
    result, reference = evaluate(cm.ComptonKernelApproximateSolver(), point)
    assert result.value == pytest.approx(reference, rel=1e-2, abs=0.0)
