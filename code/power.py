"""Finite Gaussian illustration for the last subsection of Appendix D.

Variances are known. The optimized count allocation minimizes the larger of
the two arm variances among direct group-mean contrasts. Its objective is
neither power nor minimax risk over all possible statistics.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb, fsum, inf, pi, sqrt, exp
import csv
import sys

from scipy.integrate import quad
from scipy.special import ndtr, ndtri

ALPHA = 0.10
SIGMA = 1 / 16
MARGIN = 1 / 8
POOLS = (24, 48, 96)
BUDGETS = (6, 12, 24)


def capacities(n):
    if n < 6 or n % 6:
        raise ValueError("The design has group sizes N/6, 2N/3, N/6.")
    return n // 6, 2 * n // 3, n // 6


def counts(n, b):
    """Yield each attainable (left, center, right) with its exact design mass."""
    if not 0 <= b <= n:
        raise ValueError("The budget must be between 0 and N.")
    left, center, right = capacities(n)
    for i in range(max(0, b-center-right), min(left, b)+1):
        for j in range(max(0, b-i-right), min(center, b-i)+1):
            k = b-i-j
            yield (i,j,k), Fraction(comb(left,i)*comb(center,j)*comb(right,k), comb(n,b))


def variance_objective(c):
    if min(c) == 0:
        return inf
    return Fraction(1, min(c[0], c[2])) + Fraction(1, c[1])


def allocate(n, b):
    """Break ties deterministically, favoring balanced endpoints."""
    if b < 3:
        raise ValueError("Three groups require at least three labels.")
    return min((c for c, _ in counts(n,b)),
               key=lambda c: (variance_objective(c), abs(c[0]-c[2]), c))


@lru_cache(maxsize=None)
def positive(c, left, right, alpha=ALPHA):
    """Probability of a U. Inputs left and right are true changes in sigma units."""
    if min(c) == 0:
        return 0.0
    i, j, k = c
    z = -ndtri(alpha/2)
    # Condition on the standardized noise of the center sample mean.
    def integrand(t):
        a = sqrt(i)*(left-t/sqrt(j)) - z*sqrt(1+i/j)
        b = sqrt(k)*(right-t/sqrt(j)) - z*sqrt(1+k/j)
        return exp(-t*t/2)/sqrt(2*pi)*ndtr(a)*ndtr(b)
    value, error = quad(integrand, -inf, inf, epsabs=2e-13, epsrel=2e-13)
    if error > 1e-11:
        raise ArithmeticError("Quadrature tolerance not attained.")
    return float(value)


def probabilities(n, b, optimal):
    """Return false report at (0,rho), power, abstention and wrong sign at (rho,rho)."""
    weights = [(allocate(n,b), Fraction(1))] if optimal else list(counts(n,b))
    assert sum(p for c,p in weights) == 1
    r = MARGIN / SIGMA
    def pr(u,v):
        return fsum(float(p)*positive(c,u,v) for c,p in weights)
    size_at_tie = pr(0,r)+pr(0,-r)
    power, wrong = pr(r,r), pr(-r,-r)
    return size_at_tie, power, 1-power-wrong, wrong


def table():
    yield ('N','b','design','counts','false_at_tie','power','abstain','wrong_sign')
    for n,b in product(POOLS, BUDGETS):
        for opt in (True,False):
            yield (n,b,'minimax_variance' if opt else 'uniform',
                   '/'.join(map(str,allocate(n,b))) if opt else 'mixture',
                   *[f'{x:.12g}' for x in probabilities(n,b,opt)])


if __name__ == "__main__":
    csv.writer(sys.stdout,lineterminator="\n").writerows(table())
