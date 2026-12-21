"""
Generate independent reference data for tests/test_kernel_rational.py.

Writes tests/rational_references.json at 90 decimal digits.  The test suite
only reads the JSON, so mpmath is needed only to regenerate it.  With --rule,
print instead the Gaussian rule tabulated for complex_ehat in
src/compton_common/compton_common.hpp.
"""

import argparse
import json
from math import comb, factorial
from pathlib import Path

from mpmath import mp

DECIMAL_DIGITS = 90
RULE_NODES = 24
RULE_SHIFT = 4


def print_rule():
    """Gaussian quadrature of exp(-t)/(t+4)^24 on [0, inf) in powers of y = t+4.

    Prints the nodes t_i, then the weights with (t_i+4)^24 absorbed, as the
    COMPLEX_EHAT_NODES and COMPLEX_EHAT_NODE_WEIGHTS initializers.
    """
    shift = mp.mpf(RULE_SHIFT)
    # moments[i] = integral of exp(-t) y^(i - RULE_NODES) dt, i = 0 .. 2 RULE_NODES - 1.
    moments = [mp.exp(shift) * mp.expint(k, shift) * shift ** (1 - k) for k in range(RULE_NODES, 0, -1)]
    moments += [sum(comb(k, j) * shift ** (k - j) * factorial(j) for j in range(k + 1)) for k in range(RULE_NODES)]
    # Orthonormalize 1, y, ..., y^(n-1). Diagonalize multiplication by y
    # on this basis to get the nodes and squared first components.
    gram = mp.matrix([[moments[i + j] for j in range(RULE_NODES)] for i in range(RULE_NODES)])
    shifted_gram = mp.matrix([[moments[i + j + 1] for j in range(RULE_NODES)] for i in range(RULE_NODES)])
    basis = mp.cholesky(gram) ** -1
    nodes, vectors = mp.eigsy(basis * shifted_gram * basis.T)
    weights = [moments[0] * vectors[0, i] ** 2 * y**RULE_NODES for i, y in enumerate(nodes)]
    print("// COMPLEX_EHAT_NODES")
    for y in nodes:
        print(f"    {float(y - shift):.17g},")
    print("// COMPLEX_EHAT_NODE_WEIGHTS")
    for weight in weights:
        print(f"    {float(weight):.17g},")


def to_pair(z):
    """Complex number as [real, imag] for JSON."""
    return [float(z.real), float(z.imag)]


def pole_reference(zeta, epsilon, tau):
    """Kershaw's S, T, U for one pole and tau times their tau-derivatives.

    Uses F(y) = exp(y/tau) E_1(y/tau) and its derivative directly,
    independent of the E_2 formulas in the C++ code.
    """
    zeta_mp = mp.mpc(zeta)
    epsilon_mp = mp.mpf(epsilon)

    def pole_terms(tau_value):
        def scaled_e1(y):
            return mp.exp(y / tau_value) * mp.e1(y / tau_value)

        S = (scaled_e1(zeta_mp - epsilon_mp) - scaled_e1(zeta_mp + epsilon_mp)) / 2
        h_minus = -mp.diff(scaled_e1, zeta_mp - epsilon_mp)
        h_plus = -mp.diff(scaled_e1, zeta_mp + epsilon_mp)
        return S, zeta_mp * (h_minus - h_plus) / 2, epsilon_mp * (h_minus + h_plus) / 2 - S

    tau_mp = mp.mpf(tau)
    values = [to_pair(term) for term in pole_terms(tau_mp)]
    slopes = [to_pair(tau_mp * mp.diff(lambda tau_value, i=i: pole_terms(tau_value)[i], tau_mp)) for i in range(3)]
    return [to_pair(zeta_mp), epsilon, tau, values, slopes]


def kernel_reference(case):
    """Original Eq. (11a) with unfitted roots and its first thermal moment.

    Return sigma/sigma0 and T (d sigma/dT)/sigma0. Differentiate at fixed
    electron Lorentz factor before changing variables to t=(lambda-lambda+)/tau.
    """
    gamma, gamma_p, xi, tau = map(mp.mpf, case)
    a, gamma_gamma_p = 1 - xi, gamma * gamma_p
    q = mp.sqrt((gamma_p - gamma) ** 2 + 2 * gamma_gamma_p * a)
    omega = mp.sqrt((1 + xi) / a)
    delta = mp.sqrt((1 + gamma_gamma_p * a / 2) * (1 + (gamma_p - gamma) ** 2 / (2 * gamma_gamma_p * a)))
    lambda_plus = delta + (gamma_p - gamma) / 2
    s = 1 / gamma + 1 / gamma_p
    G = -gamma_gamma_p + 2 / a + 2 / (gamma_gamma_p * a**2)
    kappa = mp.besselk(1, 1 / tau) / mp.besselk(2, 1 / tau)

    def integrand(t):
        rho_plus, rho_minus = lambda_plus + gamma + tau * t, lambda_plus - gamma_p + tau * t
        alpha_plus, alpha_minus = 1 / mp.hypot(rho_plus, omega), 1 / mp.hypot(rho_minus, omega)
        cubic = ((s * rho_plus - 1 - xi) * alpha_plus**3 + (s * rho_minus + 1 + xi) * alpha_minus**3) / a**2
        value = tau * mp.exp(-t) * (2 * gamma_gamma_p / q + cubic + G * (alpha_plus - alpha_minus))
        return value * mp.mpc(1, t + (lambda_plus - kappa) / tau - 3)

    return [*case, *to_pair(mp.quad(integrand, [0, 1, mp.inf]))]


def generate():
    """Write tests/rational_references.json."""
    expint_arguments = [1e-8 + 1e-6j, 0.2 - 0.8j, 0.99 + 2.8j, 1 + 0j, 0.01 + 3j, 4 - 18j, 80 + 3j, 1200 - 600j]
    expint = [
        [m, to_pair(z), to_pair(mp.exp(mp.mpc(z)) * mp.expint(m, mp.mpc(z)))]
        for z in expint_arguments
        for m in (1, 2, 5, 17)
    ]
    poles = [
        pole_reference(1.3 - 0.7j, 1e-9, 0.25),
        pole_reference(1.3 - 0.7j, 0.07, 0.25),
        pole_reference(1.3 - 0.7j, 0.14, 0.1),
        pole_reference(1.01 - 0.5j, 0.6, 0.8),
        pole_reference(1.4 - 15j, 0.2, 0.03),
    ]
    kernels = [
        kernel_reference(case)
        for case in (
            (0.2, 0.3, 0.1, 0.2),
            (0.001, 0.001, 0, 0.1),
            (0.8, 0.65, -0.85, 0.3),
            (0.01, 0.011, 0.999, 0.6),
            (1e-6, 1e-6, 0, 0.2),
            (2.09318426e-7, 9.88869422e-8, -0.741191422, 0.339496108),
            (1.82898995e-7, 2.18786431e-7, -0.878568633, 0.311383214),
            (0.99, 0.99, -0.999, 0.2),
        )
    ]
    path = Path(__file__).resolve().parents[1] / "tests" / "rational_references.json"
    with path.open("w") as output:
        output.write("{\n")
        for i, (key, rows) in enumerate([("expint", expint), ("poles", poles), ("kernels", kernels)]):
            if i:
                output.write(",\n")
            output.write(f'  "{key}": [\n    ')
            output.write(",\n    ".join(map(json.dumps, rows)))
            output.write("\n  ]")
        output.write("\n}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", action="store_true", help="print the complex_ehat Gaussian rule instead")
    mp.dps = DECIMAL_DIGITS
    if parser.parse_args().rule:
        print_rule()
    else:
        generate()
