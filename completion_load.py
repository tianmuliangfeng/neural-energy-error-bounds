"""Exact polynomial data and a conservative weighted dual-norm correction."""

from fractions import Fraction as F
from math import comb, isqrt

from modal_core import Mode, ONE, affine, at, plus, scale
from phase5_data import ratio


def sqrt_upper(value, bits=80):
    """Dyadic square-root upper endpoint, rounded up including exact squares."""
    value = F(value)
    if value < 0 or int(bits) != bits or bits < 1:
        raise ValueError("Need a nonnegative squared norm and a positive precision")
    denominator = 1 << bits
    scaled = value.numerator << (2 * bits)
    root = isqrt(scaled // value.denominator)
    if root * root * value.denominator < scaled:
        root += 1
    return F(root, denominator)


def chebyshev(index):
    """T_index as ascending rational power coefficients."""
    if type(index) is not int or index < 0:
        raise ValueError("Need a nonnegative polynomial index")
    previous, current = ONE, (F(0), F(1))
    if not index:
        return previous
    for _ in range(1, index):
        previous, current = current, plus((F(0),) + scale(current, 2), scale(previous, -1))
    return current


def reciprocal_polynomial(degree):
    """Polynomial q(z) with 1-(2+z)q(z)=T_(n+1)(z)/T_(n+1)(-2)."""
    if type(degree) is not int or degree < 0:
        raise ValueError("Data degree must be a nonnegative integer")
    cheb = chebyshev(degree + 1)
    dividend = plus(ONE, scale(cheb, -1 / at(cheb, -2)))
    quotient = [F(0)] * (degree + 1)
    carry = F(0)
    for power in range(degree, -1, -1):
        carry = dividend[power+1] - 2 * carry
        quotient[power] = carry
    if 2 * quotient[0] != dividend[0]:
        raise ArithmeticError("Chebyshev residual was not exactly divisible")
    return tuple(quotient)


def projected_modes(interface, load, degree=6):
    """Separable exact data in patch-local x and global y coordinates."""
    interface = F(interface)
    if not 0 < interface < 1:
        raise ValueError("Material interface must be inside the domain")
    if load == "constant":
        return (Mode(ONE, ONE, ONE),)
    if isinstance(load,(list,tuple)):
        return tuple(m if isinstance(m,Mode) else Mode(
            *(tuple(ratio(c) for c in m[key]) for key in ("left","right","y"))) for m in load)
    if load != "reciprocal":
        raise ValueError("Supported loads are constant and reciprocal")
    q = reciprocal_polynomial(degree)
    modes = []
    for j in range(len(q)):
        dx = tuple(F(comb(i,j))*q[i] for i in range(j,len(q)))
        left = affine(dx, -1, interface)
        right = affine(dx, interface-1, 1-interface)
        modes.append(Mode(left,right,(F(0),)*j+ONE))
    return tuple(modes)


def oscillation(interface, kappa, load, degree=6, bits=80):
    """Bound ||f-f_n||_(H^-1_A) using vertical Poincare and |T_n|<=1."""
    a, k = F(interface), F(kappa)
    if not 0 < a < 1 or k <= 0:
        raise ValueError("Invalid material parameters")
    if load == "constant" or isinstance(load,(list,tuple)):
        return F(0)
    if load != "reciprocal" or type(degree) is not int or degree < 0:
        raise ValueError("Unsupported load or data degree")
    residual_denominator = abs(at(chebyshev(degree+1), -2))
    return sqrt_upper(a+(1-a)/k,bits)/(3*residual_denominator)
