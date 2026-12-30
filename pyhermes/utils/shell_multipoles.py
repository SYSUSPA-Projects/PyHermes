"""Real radial Legendre windows on the periodic, bandwidth-one alias grid."""

import math

import numpy as np
from numba import njit, prange

from pyhermes.utils.special_functions import (
    spherical_harmonic_numba,
    spherical_jn_numba,
)


@njit(parallel=True, cache=True)
def shell_radial_table(n, radius_grid, ell):
    """Exact integer squared distances, including the outer alias corner."""
    table = np.empty(3 * n * n + 1)
    for q in prange(table.size):
        table[q] = spherical_jn_numba(
            ell, 2.0 * math.pi * (math.sqrt(q) / n) * radius_grid
        )
    return table


@njit(inline="always")
def _harmonic(ell, m, x, y, z, q):
    """Cartesian low multipoles in the same complex, Condon-Shortley convention."""
    if ell == 0:
        return complex(1.0 / math.sqrt(4.0 * math.pi), 0.0)
    if q == 0:
        return 0.0j
    if ell == 1:
        if m == 0:
            return complex(math.sqrt(3.0 / (4 * math.pi)) * z / math.sqrt(q), 0.0)
        return math.sqrt(3.0 / (8 * math.pi)) * complex(-m * x, -y) / math.sqrt(q)
    if ell == 2:
        if m == 0:
            return complex(math.sqrt(5.0 / (16 * math.pi)) * (3 * z * z - q) / q, 0.0)
        if abs(m) == 1:
            return math.sqrt(15.0 / (8 * math.pi)) * z * complex(-m * x, -y) / q
        return math.sqrt(15.0 / (32 * math.pi)) * complex(x * x - y * y, m * x * y) / q
    return spherical_harmonic_numba(ell, m, float(x), float(y), float(z))


@njit(inline="always")
def _alias_sum(n, power, table, ell, m, i, j, k):
    # Keep all eight images even on coordinate planes. In particular, the
    # Nyquist component receives contributions from both signs of n/2.
    w = 0.0j
    for a in range(2):
        x = i - n if a == 0 else i
        px = power[abs(x)]
        for b in range(2):
            y = j - n if b == 0 else j
            pxy = px * power[abs(y)]
            qxy = x * x + y * y
            for c in range(2):
                z = k - n if c == 0 else k
                q = qxy + z * z
                w += (pxy * power[abs(z)]) * (table[q] * _harmonic(ell, m, x, y, z, q))
    return w


@njit(parallel=True, cache=True)
def multiply_shell_octant(source, product, power, table, ell, m):
    """Expand Y_lm parities into the product, never reflecting the source.

    Each nonnegative triplet owns a disjoint set of up to eight output cells.
    The x and y reflections conjugate the window, with a further (-1)^m
    for x. A z reflection contributes (-1)^(ell+m). Never reflect a fixed
    point (zero or the even-grid Nyquist plane).
    """
    n = source.shape[0]
    stop = n // 2 + 1
    sx = -1 if m % 2 else 1
    sz = -1 if (ell + m) % 2 else 1
    for slab in prange(stop):
        i = np.int64(slab)
        for j in range(stop):
            for k in range(stop):
                w = _alias_sum(n, power, table, ell, m, i, j, k)
                for a in range(2 if 0 < i < n - i else 1):
                    x = n - i if a else i
                    for b in range(2 if 0 < j < n - j else 1):
                        y = n - j if b else j
                        v = w.conjugate() if a != b else w
                        if a:
                            v *= sx
                        product[x, y, k] = source[x, y, k] * v
                        if 0 < k < n - k:
                            product[x, y, n - k] = source[x, y, n - k] * (sz * v)
