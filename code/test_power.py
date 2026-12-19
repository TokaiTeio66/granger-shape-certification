"""Checks independent of the conditioning formula in power.py."""
import unittest
from math import exp, pi, sqrt
from itertools import product
import csv
from pathlib import Path
from scipy.integrate import quad
from scipy.special import ndtr, ndtri
import power as ex


def via_correlation(c, a, b):
    """Integrate the bivariate normal density in the correlation parameter."""
    if min(c) == 0:
        return 0.
    i, j, k = c
    x = a/sqrt(1/i+1/j)+ndtri(ex.ALPHA/2)
    y = b/sqrt(1/k+1/j)+ndtri(ex.ALPHA/2)
    r = sqrt(i*k/((i+j)*(j+k)))
    def density(s):
        return exp(-(x*x-2*s*x*y+y*y)/(2*(1-s*s)))/(2*pi*sqrt(1-s*s))
    return ndtr(x)*ndtr(y)+quad(density,0,r,epsabs=1e-14)[0]


class TestPower(unittest.TestCase):
    def test_complete_and_empty(self):
        for n in ex.POOLS:
            self.assertEqual(ex.allocate(n,n), ex.capacities(n))
            self.assertEqual(ex.probabilities(n,n,True),ex.probabilities(n,n,False))
            for b in range(3):
                self.assertEqual(ex.probabilities(n,b,False),(0.,0.,1.,0.))

    def test_integral_all_mixtures(self):
        ratio=ex.MARGIN/ex.SIGMA
        for n,b in product(ex.POOLS,ex.BUDGETS):
            cap=ex.capacities(n)
            # Count combinations separately; verify exact finite-population weights and moments.
            law = list(ex.counts(n,b))
            self.assertEqual(sum(w for c,w in law),1)
            for pos in range(3):
                self.assertEqual(sum(w*n*c[pos] for c,w in law),b*cap[pos])
            for c,w in law:
                self.assertTrue(all(0<=x<=cap[k] for k,x in enumerate(c)))
                self.assertEqual(sum(c),b)
                for a1,a2 in [(0,ratio),(0,-ratio),(ratio,ratio),(-ratio,-ratio)]:
                    self.assertAlmostEqual(ex.positive(c,a1,a2),via_correlation(c,a1,a2),places=10)
                    self.assertAlmostEqual(ex.positive(c,a1,a2),ex.positive(c[::-1],a2,a1),places=11)

    def test_objective(self):
        for n,b in product(ex.POOLS, ex.BUDGETS):
            l,m,r = ex.capacities(n)
            smaller = [min(i,k) for i in range(1,l+1) for k in range(1,r+1) if 1<=b-i-k<=m]
            self.assertTrue(smaller)
            target = min(max(1/i,1/k)+1/(b-i-k)
                         for i in range(1,l+1) for k in range(1,r+1) if 1<=b-i-k<=m)
            self.assertAlmostEqual(float(ex.variance_objective(ex.allocate(n,b))),target)
            for opt in (True,False):
                f,p,a,e = ex.probabilities(n,b,opt)
                self.assertLessEqual(f,ex.ALPHA)
                self.assertAlmostEqual(p+a+e,1)
                self.assertTrue(min(p,a,e)>=0)

    def test_table(self):
        filename=Path(__file__).with_name("power.csv")
        with filename.open(encoding="utf-8-sig",newline="") as stream:
            rows=list(csv.reader(stream))
        fresh=list(ex.table())
        self.assertEqual(len(fresh),len(rows))
        self.assertEqual(tuple(rows[0]),fresh[0])
        for data,ref in zip(fresh[1:],rows[1:]):
            self.assertEqual([str(t) for t in data[:4]],ref[:4])
            for a,b in zip(data[4:],ref[4:]):
                self.assertAlmostEqual(float(a),float(b),places=10)


if __name__ == "__main__":
    unittest.main()
