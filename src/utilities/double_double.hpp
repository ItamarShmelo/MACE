#ifndef COMPTON_DOUBLE_DOUBLE_HPP
#define COMPTON_DOUBLE_DOUBLE_HPP
/**
 * @file double_double.hpp
 * @brief Double-double arithmetic: a number stored as an unevaluated sum
 *        upper + lower, about 32 digits.
 *
 * Port of the parts of Warren Weckesser's doubledouble library that MACE uses
 * (https://github.com/WarrenWeckesser/doubledouble, commit 3db2c17).  Finite
 * results are bit-identical to the library's.  Two things differ:
 *   - every function is always inlined;
 *   - two_sum, two_sum_quick, two_difference and two_product return their
 *     result as it is.  The library passes it through the constructor, which
 *     tests for NaN and infinity and normalizes the pair a second time.
 *
 * Do not compile this header with -ffast-math or -fassociative-math: the
 * compiler would simplify the rounding errors computed here to zero.
 *
 * ---------------------------------------------------------------------------
 * MIT License
 *
 * Copyright (c) 2022, 2024 Warren Weckesser
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *
 * The library is based on doubledouble.py by Juraj Sukop
 * (https://github.com/sukop/doubledouble):
 *
 * Copyright (c) 2017, Juraj Sukop
 *
 * Permission to use, copy, modify, and/or distribute this software for any
 * purpose with or without fee is hereby granted, provided that the above
 * copyright notice and this permission notice appear in all copies.
 *
 * THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
 * WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
 * MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY
 * SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
 * WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION
 * OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN
 * CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
 */

#if defined(__FAST_MATH__) || defined(__ASSOCIATIVE_MATH__)
#error                                                                         \
    "double_double.hpp must not be compiled with -ffast-math or -fassociative-math"
#endif

#include <cmath>
#include <cstdlib>
#include <limits>

#define COMPTON_DD_INLINE [[gnu::always_inline]] inline

namespace compton::dd {

class DoubleDouble {
  public:
    double upper{0.0};
    double lower{0.0};

    constexpr DoubleDouble() = default;

    /// Normalizes (x, y); NaN and infinities as in the library.
    COMPTON_DD_INLINE constexpr DoubleDouble(double const x, double const y)
    {
        if (std::isnan(x) || std::isnan(y)) {
            upper = std::numeric_limits<double>::quiet_NaN();
            lower = std::numeric_limits<double>::quiet_NaN();
            return;
        }
        bool const xinf = std::isinf(x);
        bool const yinf = std::isinf(y);
        if (xinf && yinf) {
            if (x != y) {
                upper = std::numeric_limits<double>::quiet_NaN();
                lower = std::numeric_limits<double>::quiet_NaN();
            } else {
                upper = x;
                lower = 0.0;
            }
        } else if (xinf) {
            upper = x;
            lower = 0.0;
        } else if (yinf) {
            upper = y;
            lower = 0.0;
        } else {
            double const r = x + y;
            double const t = r - x;
            double const e = (x - (r - t)) + (y - t);
            upper = r;
            lower = e;
        }
    }

    // NOLINTNEXTLINE(google-explicit-constructor): mirrors the library
    COMPTON_DD_INLINE constexpr DoubleDouble(double const value)
        : upper(value)
    {
        if (std::isnan(value)) {
            lower = std::numeric_limits<double>::quiet_NaN();
        }
    }

    COMPTON_DD_INLINE DoubleDouble operator-() const;
    COMPTON_DD_INLINE DoubleDouble operator+(double x) const;
    COMPTON_DD_INLINE DoubleDouble operator+(DoubleDouble const& x) const;
    COMPTON_DD_INLINE DoubleDouble operator-(double x) const;
    COMPTON_DD_INLINE DoubleDouble operator-(DoubleDouble const& x) const;
    COMPTON_DD_INLINE DoubleDouble operator*(double x) const;
    COMPTON_DD_INLINE DoubleDouble operator*(DoubleDouble const& x) const;
    COMPTON_DD_INLINE DoubleDouble operator/(double x) const;
    COMPTON_DD_INLINE DoubleDouble operator/(DoubleDouble const& x) const;
    COMPTON_DD_INLINE DoubleDouble& operator+=(DoubleDouble const& x);
    COMPTON_DD_INLINE DoubleDouble& operator*=(DoubleDouble const& x);

    COMPTON_DD_INLINE bool operator==(DoubleDouble const& x) const
    {
        return (upper == x.upper) && (lower == x.lower);
    }
    COMPTON_DD_INLINE bool operator<(DoubleDouble const& x) const
    {
        return (upper < x.upper) || ((upper == x.upper) && (lower < x.lower));
    }
    COMPTON_DD_INLINE bool operator<(double const x) const
    {
        return (upper < x) || ((upper == x) && (lower < 0.0));
    }
    COMPTON_DD_INLINE bool operator<=(double const x) const
    {
        return (upper < x) || ((upper == x) && (lower <= 0.0));
    }
    COMPTON_DD_INLINE bool operator>(DoubleDouble const& x) const
    {
        return (upper > x.upper) || ((upper == x.upper) && (lower > x.lower));
    }
    COMPTON_DD_INLINE bool operator>(double const x) const
    {
        return (upper > x) || ((upper == x) && (lower > 0.0));
    }
    COMPTON_DD_INLINE bool operator>=(double const x) const
    {
        return (upper > x) || ((upper == x) && (lower >= 0.0));
    }

    COMPTON_DD_INLINE DoubleDouble powi(int n) const;
    COMPTON_DD_INLINE DoubleDouble exp() const;
    COMPTON_DD_INLINE DoubleDouble log() const;
    COMPTON_DD_INLINE DoubleDouble sqrt() const;
};

inline constexpr DoubleDouble dd_zero{0.0, 0.0};
inline constexpr DoubleDouble dd_one{1.0, 0.0};
inline constexpr DoubleDouble dd_e{
    2.7182818284590452,
    1.44564689172925013472e-16};
inline constexpr DoubleDouble dd_inf{
    std::numeric_limits<double>::infinity(),
    0.0};

/// The pair (upper, lower) as it is, which must already be normalized.
COMPTON_DD_INLINE DoubleDouble raw_pair(double const upper, double const lower)
{
    DoubleDouble result;
    result.upper = upper;
    result.lower = lower;
    return result;
}

COMPTON_DD_INLINE DoubleDouble two_sum_quick(double const x, double const y)
{
    double const r = x + y;
    double const e = y - (r - x);
    return raw_pair(r, e);
}

COMPTON_DD_INLINE DoubleDouble two_sum(double const x, double const y)
{
    double const r = x + y;
    double const t = r - x;
    double const e = (x - (r - t)) + (y - t);
    return raw_pair(r, e);
}

COMPTON_DD_INLINE DoubleDouble two_difference(double const x, double const y)
{
    double const r = x - y;
    double const t = r - x;
    double const e = (x - (r - t)) - (y + t);
    return raw_pair(r, e);
}

COMPTON_DD_INLINE DoubleDouble two_product(double const x, double const y)
{
    double const r = x * y;
    double const e = std::fma(x, y, -r);
    return raw_pair(r, e);
}

COMPTON_DD_INLINE DoubleDouble DoubleDouble::operator-() const
{
    return DoubleDouble(-upper, -lower);
}

COMPTON_DD_INLINE DoubleDouble DoubleDouble::operator+(double const x) const
{
    DoubleDouble re = two_sum(upper, x);
    re.lower += lower;
    return two_sum_quick(re.upper, re.lower);
}

COMPTON_DD_INLINE DoubleDouble operator+(double const x, DoubleDouble const& y)
{
    return y + x;
}

COMPTON_DD_INLINE DoubleDouble
DoubleDouble::operator+(DoubleDouble const& x) const
{
    DoubleDouble re = two_sum(upper, x.upper);
    re.lower += lower + x.lower;
    return two_sum_quick(re.upper, re.lower);
}

COMPTON_DD_INLINE DoubleDouble DoubleDouble::operator-(double const x) const
{
    DoubleDouble re = two_difference(upper, x);
    re.lower += lower;
    return two_sum_quick(re.upper, re.lower);
}

COMPTON_DD_INLINE DoubleDouble operator-(double const x, DoubleDouble const& y)
{
    return -y + x;
}

COMPTON_DD_INLINE DoubleDouble
DoubleDouble::operator-(DoubleDouble const& x) const
{
    DoubleDouble re = two_difference(upper, x.upper);
    re.lower += lower - x.lower;
    return two_sum_quick(re.upper, re.lower);
}

COMPTON_DD_INLINE DoubleDouble DoubleDouble::operator*(double const x) const
{
    DoubleDouble re = two_product(upper, x);
    re.lower += lower * x;
    return two_sum_quick(re.upper, re.lower);
}

COMPTON_DD_INLINE DoubleDouble operator*(double const x, DoubleDouble const& y)
{
    return y * x;
}

COMPTON_DD_INLINE DoubleDouble
DoubleDouble::operator*(DoubleDouble const& x) const
{
    DoubleDouble re = two_product(upper, x.upper);
    re.lower += upper * x.lower + lower * x.upper;
    return two_sum_quick(re.upper, re.lower);
}

COMPTON_DD_INLINE DoubleDouble DoubleDouble::operator/(double const x) const
{
    double const r = upper / x;
    DoubleDouble const sf = two_product(r, x);
    double const e = (upper - sf.upper - sf.lower + lower) / x;
    return two_sum_quick(r, e);
}

COMPTON_DD_INLINE DoubleDouble operator/(double const x, DoubleDouble const& y)
{
    return DoubleDouble(x) / y;
}

COMPTON_DD_INLINE DoubleDouble
DoubleDouble::operator/(DoubleDouble const& x) const
{
    double const r = upper / x.upper;
    DoubleDouble const sf = two_product(r, x.upper);
    double const e =
        (upper - sf.upper - sf.lower + lower - r * x.lower) / x.upper;
    return two_sum_quick(r, e);
}

COMPTON_DD_INLINE DoubleDouble& DoubleDouble::operator+=(DoubleDouble const& x)
{
    DoubleDouble re = two_sum(upper, x.upper);
    re.lower += lower + x.lower;
    *this = two_sum_quick(re.upper, re.lower);
    return *this;
}

COMPTON_DD_INLINE DoubleDouble& DoubleDouble::operator*=(DoubleDouble const& x)
{
    DoubleDouble re = two_product(upper, x.upper);
    re.lower += upper * x.lower + lower * x.upper;
    *this = two_sum_quick(re.upper, re.lower);
    return *this;
}

COMPTON_DD_INLINE bool operator<(double const x, DoubleDouble const& y)
{
    // As in the library (which returns y >= x here).
    return (y.upper > x) || ((y.upper == x) && (y.lower >= 0.0));
}

COMPTON_DD_INLINE bool operator>(double const x, DoubleDouble const& y)
{
    // As in the library (which returns y <= x here).
    return (y.upper < x) || ((y.upper == x) && (y.lower <= 0.0));
}

COMPTON_DD_INLINE DoubleDouble DoubleDouble::powi(int const n) const
{
    int i = std::abs(n);
    DoubleDouble b = *this;
    DoubleDouble r(1);
    while (true) {
        if ((i & 1) == 1) {
            r = r * b;
        }
        if (i <= 1) {
            break;
        }
        i >>= 1;
        b = b * b;
    }
    if (n < 0) {
        return dd_one / r;
    }
    return r;
}

COMPTON_DD_INLINE DoubleDouble DoubleDouble::exp() const
{
    if (upper > 709.782712893384) {
        return dd_inf;
    }
    int const n = static_cast<int>(std::round(upper));
    DoubleDouble const x(upper - n, lower);
    DoubleDouble const u =
        (((((((((((x + 156) * x + 12012) * x + 600600) * x + 21621600) * x +
               588107520) *
                  x +
              12350257920) *
                 x +
             201132771840) *
                x +
            2514159648000) *
               x +
           23465490048000) *
              x +
          154872234316800) *
             x +
         647647525324800) *
            x +
        1295295050649600;
    DoubleDouble const v =
        (((((((((((x - 156) * x + 12012) * x - 600600) * x + 21621600) * x -
               588107520) *
                  x +
              12350257920) *
                 x -
             201132771840) *
                x +
            2514159648000) *
               x -
           23465490048000) *
              x +
          154872234316800) *
             x -
         647647525324800) *
            x +
        1295295050649600;
    return dd_e.powi(n) * (u / v);
}

COMPTON_DD_INLINE DoubleDouble DoubleDouble::sqrt() const
{
    if (upper == 0 && lower == 0) {
        return dd_zero;
    }
    double const r = std::sqrt(upper);
    DoubleDouble const sf = two_product(r, r);
    double const e = (upper - sf.upper - sf.lower + lower) * 0.5 / r;
    return two_sum_quick(r, e);
}

COMPTON_DD_INLINE DoubleDouble DoubleDouble::log() const
{
    DoubleDouble r(std::log(upper));
    DoubleDouble const u = r.exp();
    r = r - DoubleDouble(2.0) * (u - *this) / (u + *this);
    return r;
}

} // namespace compton::dd

#undef COMPTON_DD_INLINE

#endif
