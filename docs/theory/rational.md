# Rational kernel

Section 5 of KPB replaces the function $1/\sqrt{R}$ in the [kernel](kernel.md)
integral by a rational function. The integral then becomes a finite sum of
exponential integrals, with no cancellation between long sums. The code is
[compton_kernel_rational.cpp](../../src/compton_differential_cross_section/compton_kernel_rational/compton_kernel_rational.cpp).
The symbols are those of the kernel page.

## Fit

KPB approximate $1/\sqrt{1+z^2}$ for $z \ge 0$ by a rational function of order 15
(Eqs. 19–30). Its 16 poles come in complex conjugate pairs, so 8 are needed. The
poles $z_k$ and the residues $r_k$ are

$$
s_k = \sin\frac{\pi\left(k + \frac12\right)}{16}, \qquad
z_k = -s_k^2 + i\sqrt{1 - s_k^4}, \qquad
r_k = \frac{z_k}{8(z_k - 1)}, \qquad k = 0, \dots, 7
$$

The fit has a relative error of at most 1.13e-12 for $z \ge 0$ (rational kernel
report; KPB give 1.1277e-12). The error of the kernel can be larger, because the
terms of the sum partly cancel.

## Pole sum

KPB Eq. (38a), with $p = \gamma\gamma'$, $\varepsilon = (\gamma + \gamma')/2$ and
$\zeta_k = \Delta - \omega z_k$:

$$
\Sigma_E = \sigma_0 \left\{\frac{2\tau p}{q} + 4\,\mathrm{Re}\sum_k r_k
\left[\left(p - \frac{2}{a}\right)S_k - \frac{\omega z_k}{a\zeta_k}\,T_k + \frac{2}{pa^2}\,U_k\right]\right\}
$$

$\mathrm{Re}\,\zeta_k > 0$, since $\mathrm{Re}\,z_k < 0$. $S$, $T$ and $U$ have two
equivalent forms. The index $k$ is omitted.

**Closed form** (Eqs. 38e–g), with
$h_\pm = \widehat E_2((\zeta \pm \varepsilon)/\tau)/(\zeta \pm \varepsilon)$:

$$
\begin{aligned}
S &= \frac{\varepsilon\tau}{(\zeta - \varepsilon)(\zeta + \varepsilon)} - \frac{\tau}{2}(h_- - h_+) \\
T &= \frac{\zeta}{2}(h_- - h_+) \\
U &= \frac{\varepsilon}{2}(h_- + h_+) - S
\end{aligned}
$$

**Taylor series** (Eqs. 38b–d), with $r = \varepsilon/\zeta$ and
$\widehat E_j = \widehat E_j(\zeta/\tau)$:

$$
\begin{aligned}
S &= \sum_{m=0}^\infty r^{2m+1}\, \widehat E_{2m+2} \\
T &= \sum_{m=0}^\infty (2m+2)\, r^{2m+1}\, \widehat E_{2m+3} \\
U &= \sum_{m=0}^\infty 2m\, r^{2m+1}\, \widehat E_{2m+2}
\end{aligned}
$$

The closed form subtracts nearly equal numbers when $\varepsilon \ll |\zeta|$, as
at low photon energy. $U$ is of order $r^3$ while its parts are of order $r$. The
Taylor series has no such subtraction, and converges fast in the same case.

## Range

Both photon energies must be below $m_ec^2$. According to the performance report
and [known_limitations.md](../../known_limitations.md) this keeps the arguments of
the fitted square roots nonnegative and lets the Taylor series converge.

## Temperature derivative

$$
\frac{\partial\Sigma_E}{\partial T} = \frac{\sigma_0}{T}\left\{\tau\frac{\partial K}{\partial\tau}
+ \left[\frac{\lambda_+ - \kappa}{\tau} - 3\right]K\right\}, \qquad K = \frac{\Sigma_E}{\sigma_0}
$$

$K$ depends on $\tau$ through $S$, $T$, $U$ and the first term. The derivatives
use, at fixed $y$,

$$
\tau\frac{\partial}{\partial\tau}\widehat E_m(y/\tau) = 1 - \left(\frac{y}{\tau} + m - 1\right)\widehat E_m(y/\tau)
$$

which gives, with

$$
D_\pm = \frac{1 - \left(\frac{\zeta\pm\varepsilon}{\tau} + 1\right)\widehat E_2\left(\frac{\zeta\pm\varepsilon}{\tau}\right)}{\zeta\pm\varepsilon}
$$

the three derivatives

$$
\begin{aligned}
\tau\frac{\partial S}{\partial\tau} &= S - \frac{\tau}{2}(D_- - D_+) \\
\tau\frac{\partial T}{\partial\tau} &= \frac{\zeta}{2}(D_- - D_+) \\
\tau\frac{\partial U}{\partial\tau} &= \frac{\varepsilon}{2}(D_- + D_+) - \tau\frac{\partial S}{\partial\tau}
\end{aligned}
$$

In these, $T$ is the sum defined above and not the temperature. In the Taylor form
each $\widehat E$ is replaced by the right-hand side of the first formula.

## What was checked

Checked for these docs at the seven points of the kernel page. The pole sum
computed from the formulas above, in 28-digit arithmetic, agrees with
`ComptonKernelRational` to 7e-14. Closed form and Taylor series agree with each
other. Both differ from the exact integral by 3e-13 to 6e-11, which is the error
of the fit. The derivative was checked by reading, and by the project's own
tests in [test_kernel_rational.py](../../tests/test_kernel_rational.py).

<!-- documents: src/compton_differential_cross_section/compton_kernel_rational/compton_kernel_rational.cpp, src/compton_differential_cross_section/compton_kernel_rational/compton_kernel_rational.hpp; at: 0820449 -->
