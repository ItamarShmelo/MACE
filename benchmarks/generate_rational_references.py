"""Generate independent Section 5 test data, or print the C++ expint rule with --rule.

Run with mpmath installed. The test suite only reads the generated JSON.
"""

import argparse
import json
from math import comb, factorial
from pathlib import Path

from mpmath import mp


def print_rule():
    """Gaussian quadrature of exp(-t)/(t+4)^24 in powers of y = t+4."""
    n = 24
    c = mp.mpf(4)
    moments = [mp.exp(c) * mp.expint(k, c) * c ** (1 - k) for k in range(n, 0, -1)]
    moments += [sum(comb(k, j) * c ** (k - j) * factorial(j) for j in range(k + 1)) for k in range(n)]
    # Orthonormalize 1, y, ..., y^(n-1). Diagonalize multiplication by y
    # on this basis to get the nodes and squared first components.
    gram = mp.matrix([[moments[i + j] for j in range(n)] for i in range(n)])
    shifted = mp.matrix([[moments[i + j + 1] for j in range(n)] for i in range(n)])
    basis = mp.cholesky(gram) ** -1
    nodes, vectors = mp.eigsy(basis * shifted * basis.T)
    for i, y in enumerate(nodes):
        weight = moments[0] * vectors[0, i] ** 2 * y**n
        print(f"    {{{float(y - c):.17g}, {float(weight):.17g}}},")


def pair(z):
    return [float(z.real), float(z.imag)]


def pole_reference(zeta, epsilon, tau):
    """Use F and its derivative directly, independent of the E2 formulas."""
    z = mp.mpc(zeta)
    e = mp.mpf(epsilon)

    def terms(t):
        def f(y):
            return mp.exp(y / t) * mp.e1(y / t)

        s = (f(z - e) - f(z + e)) / 2
        hm, hp = -mp.diff(f, z - e), -mp.diff(f, z + e)
        return s, z * (hm - hp) / 2, e * (hm + hp) / 2 - s

    t = mp.mpf(tau)
    values = [pair(x) for x in terms(t)]
    slopes = [pair(t * mp.diff(lambda u, i=i: terms(u)[i], t)) for i in range(3)]
    return [pair(z), epsilon, tau, values, slopes]


def kernel_reference(case):
    """Original Eq. (11a) with unfitted roots and its first thermal moment.

    Return sigma/sigma0 and T (d sigma/dT)/sigma0. Differentiate at fixed
    electron Lorentz factor before changing variables to t=(lambda-lambda+)/tau.
    """
    g, gp, xi, tau = map(mp.mpf, case)
    a, p = 1 - xi, g * gp
    q = mp.sqrt((gp - g) ** 2 + 2 * p * a)
    omega = mp.sqrt((1 + xi) / a)
    delta = mp.sqrt((1 + p * a / 2) * (1 + (gp - g) ** 2 / (2 * p * a)))
    lp = delta + (gp - g) / 2
    s = 1 / g + 1 / gp
    coeff = -p + 2 / a + 2 / (p * a**2)
    kappa = mp.besselk(1, 1 / tau) / mp.besselk(2, 1 / tau)

    def integrand(t):
        y, v = lp + g + tau * t, lp - gp + tau * t
        ap, am = 1 / mp.hypot(y, omega), 1 / mp.hypot(v, omega)
        square = ((s * y - 1 - xi) * ap**3 + (s * v + 1 + xi) * am**3) / a**2
        value = tau * mp.exp(-t) * (2 * p / q + square + coeff * (ap - am))
        return value * mp.mpc(1, t + (lp - kappa) / tau - 3)

    return [*case, *pair(mp.quad(integrand, [0, 1, mp.inf]))]


def generate():
    args = [1e-8 + 1e-6j, 0.2 - 0.8j, 0.99 + 2.8j, 1 + 0j, 0.01 + 3j, 4 - 18j, 80 + 3j, 1200 - 600j]
    expint = [[m, pair(z), pair(mp.exp(mp.mpc(z)) * mp.expint(m, mp.mpc(z)))] for z in args for m in (1, 2, 5, 17)]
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
    parser.add_argument("--rule", action="store_true")
    mp.dps = 90
    if parser.parse_args().rule:
        print_rule()
    else:
        generate()
