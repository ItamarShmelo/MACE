#ifndef COMPTON_COMPLEX_SIMD_HPP
#define COMPTON_COMPLEX_SIMD_HPP
/**
 * @file complex_simd.hpp
 * @brief Several complex numbers in vector registers, one per element.
 *
 * ComplexSimd has the operators of std::complex<double>, so the same template
 * can work on one number or on several at once.
 */

#include <experimental/simd>

namespace compton {

/// As many doubles as one vector register of the target processor holds.
using Simd = std::experimental::native_simd<double>;

struct ComplexSimd {
    Simd re = 0.0;
    Simd im = 0.0;

    [[nodiscard]] Simd const& real() const { return re; }
    [[nodiscard]] Simd const& imag() const { return im; }

    ComplexSimd& operator+=(ComplexSimd const& z)
    {
        re += z.re;
        im += z.im;
        return *this;
    }
};

inline ComplexSimd operator-(ComplexSimd const& z)
{
    return {.re = -z.re, .im = -z.im};
}

inline ComplexSimd operator+(ComplexSimd const& y, ComplexSimd const& z)
{
    return {.re = y.re + z.re, .im = y.im + z.im};
}

inline ComplexSimd operator+(ComplexSimd const& z, double const x)
{
    return {.re = z.re + x, .im = z.im};
}

inline ComplexSimd operator-(double const x, ComplexSimd const& z)
{
    return {.re = x - z.re, .im = -z.im};
}

[[gnu::always_inline]] inline ComplexSimd
operator*(ComplexSimd const& y, ComplexSimd const& z)
{
    return {.re = y.re * z.re - y.im * z.im, .im = y.re * z.im + y.im * z.re};
}

inline ComplexSimd operator*(double const x, ComplexSimd const& z)
{
    return {.re = x * z.re, .im = x * z.im};
}

inline ComplexSimd operator/(ComplexSimd const& z, double const x)
{
    return {.re = z.re / x, .im = z.im / x};
}

inline ComplexSimd& operator*=(ComplexSimd& y, ComplexSimd const& z)
{
    y = y * z;
    return y;
}

/// |z|²
inline Simd norm(ComplexSimd const& z)
{
    return z.re * z.re + z.im * z.im;
}

/// 1/z.  Does not handle a norm that overflows or is zero.
inline ComplexSimd reciprocal(ComplexSimd const& z)
{
    Simd const inv_norm = 1.0 / norm(z);
    return {.re = z.re * inv_norm, .im = -z.im * inv_norm};
}

inline double smallest(Simd const& x)
{
    return std::experimental::hmin(x);
}

inline double largest(Simd const& x)
{
    return std::experimental::hmax(x);
}

inline double largest(double const x)
{
    return x;
}

inline double total(Simd const& x)
{
    return std::experimental::reduce(x);
}

inline double total(double const x)
{
    return x;
}

} // namespace compton

#endif
