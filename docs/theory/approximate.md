# Fifth-order approximate kernel

`ComptonKernelApproximate` evaluates a closed formula: six coefficients, two
Padé approximants and one exponential. It is fast and has no series to converge,
but it is an expansion in $\tau$ and loses accuracy in hot plasma. The formula is
derived in the appendix "Explicit Fifth-Order Thermal Compton Kernel" of the
MACE paper, where it is called $\mathcal K_{G5}$. The code is
[compton_kernel_approximate.cpp](../../src/compton_differential_cross_section/compton_kernel_approximate/compton_kernel_approximate.cpp).
The symbols are those of the [kernel](kernel.md) page.

## Formula

$$
\Sigma_E \approx \frac{r_e^2\gamma'}{4E}\sqrt{\frac{2}{\pi\tau}}\;
N(\tau)\,\mathcal A(\tau)\,e^{-(\lambda_+ - 1)/\tau}
$$

**Normalization.** $N(\tau)$ approximates the factor from $K_2$ by a rational
function:

$$
N(\tau) = \frac{1 + \frac{141}{208}\tau - \frac{441}{3328}\tau^2}{1 + \frac{531}{208}\tau + \frac{6519}{3328}\tau^2}
\approx \sqrt{\frac{\pi\tau}{2}}\,\frac{1}{\widetilde K_2(1/\tau)}
$$

**Amplitude.** $\mathcal A(\tau)$ approximates
$\int_0^\infty F(\tau x)\,e^{-x}\,dx/(\gamma\gamma')$, where $F$ is the integrand of
the first integral form. Expanding $F$ about $\rho = 0$ and integrating term by
term gives

$$
\frac{1}{\gamma\gamma'}\int_0^\infty F(\tau x)\, e^{-x}\, dx \sim \sum_n C_n\tau^n, \qquad
C_n = \frac{1}{\gamma\gamma'}\left.\frac{d^nF}{d\rho^n}\right|_{\rho=0}
$$

The code uses $n = 0, \dots, 5$. With $A = \gamma\gamma'a$,

$$
\begin{aligned}
C_n = \frac{2}{q}\,\delta_{n0}
&+ B\left[F_n^{(1)}(\rho_-) - F_n^{(1)}(\rho_+)\right] \\
&+ \frac{1}{A^2}\left[d_- F_n^{(3)}(\rho_-) + d_+ F_n^{(3)}(\rho_+)\right] \\
&+ \frac{n(\gamma + \gamma')}{A^2}\left[F_{n-1}^{(3)}(\rho_-) + F_{n-1}^{(3)}(\rho_+)\right]
\end{aligned}
$$

$$
B = \frac{A^2 - 2A - 2}{A^2}, \qquad
d_\mp = \frac{\rho_+^2 - \rho_-^2 \mp q^2}{2}, \qquad
F_n^{(p)}(\rho) = \frac{d^n}{d\rho^n}\left(\rho^2 + \omega^2\right)^{-p/2}, \quad p = 1, 3
$$

`inverse_power_derivatives` contains $F_n^{(p)}$ written out for $n \le 5$.

**Padé approximants.** The polynomial is replaced by the [3/2] and the [2/3]
Padé approximant $P_{32}/D_{32}$ and $P_{23}/D_{23}$, both with the same first six
Taylor coefficients. They are combined so that a zero of one denominator does no
harm:

$$
\mathcal A = \frac{D_{32}^3 P_{32} + D_{23}^3 P_{23}}{D_{32}^4 + D_{23}^4}
$$

If $D_{32} = 0$, this is $P_{23}/D_{23}$, and the reverse.

**Origin.** The formula, including the Padé approximants, is from the MACE paper and
was derived by its author. It builds on the approximation of S. Y. Sazonov,
R. A. Sunyaev, *ApJ* 543, 28–55 (2000),
[doi:10.1086/317078](https://doi.org/10.1086/317078), whose "endpoint-expansion
framework" the paper names as its basis. According to the author, that work uses a
Padé approximation for a different function, or to lower accuracy.

## Temperature derivative

$$
\frac{\partial\Sigma_E}{\partial\tau} = \Sigma_E\left[\frac{\mathcal A'}{\mathcal A} + \frac{N'}{N}
- \frac{1}{2\tau} + \frac{\lambda_+ - 1}{\tau^2}\right]
$$

This is the exact derivative of the approximate formula.

## Accuracy

From the appendix of the MACE paper: largest relative error per entry of a
group matrix with 32 geometric groups from 0.1 to 1000 keV, 8 angle bins and
uniform weight. "Row sum" is the error of the sum over scattered groups.

| $kT$ [keV] | 1.0 | 10.5 | 34.2 | 61.6 | 111 | 200 |
|---|---|---|---|---|---|---|
| Entry | 7.8e-6 | 1.1e-4 | 4.0e-4 | 3.3e-3 | 2.6e-2 | 0.11 |
| Row sum | 1.2e-6 | 1.4e-5 | 2.0e-5 | 3.8e-5 | 3.0e-4 | 2.0e-3 |

Single points in the far tail can be much worse: up to 87% on the 3,024-point
grid of the approximate kernel report, measured for
`ComptonKernelApproximateSolver`.

At low photon energy the coefficients lose digits, because $1/A^2$ is large. For
$E = 0.1$ keV, $E' = 0.101$ keV, $\xi = 0.9$, $kT = 0.5$ keV the error is 5e-5 and
the reported estimate 2e-3 (checked for these docs).

## What was checked

Checked for these docs at the seven points of the kernel page: all six $C_n$ equal
the derivatives of $F$ to 4e-16, computed with 28 digits. The formula agrees with
the code to 1.4e-9 at six points, and at the seventh to 5e-5, the loss of digits
just described. Its temperature derivative agrees with a central difference to
5e-9 at two points.

<!-- documents: src/compton_differential_cross_section/compton_kernel_approximate/compton_kernel_approximate.cpp, src/compton_differential_cross_section/compton_kernel_approximate/compton_kernel_approximate.hpp; at: 0820449 -->
