"""Finite verification of the rank example in Appendix A.4."""
from fractions import Fraction as F
from itertools import product
from unittest import TestCase


class LowerChecks(TestCase):
    def test_rare_contamination_prior(self):
        # On a nonnegative apparent vector the pair of hidden location
        # and positive shift is uniquely determined by the decoded vector.
        for k in (1,2):
            largest=0
            adverse=0
            paths={}
            for theta in product(range(32),repeat=k):
                for j,s in product(range(k),range(1,9)):
                    z=theta[:j]+(theta[j]-s,)+theta[j+1:]
                    if min(z)<0:
                        adverse+=1
                        continue
                    possible=paths.setdefault(z,set())
                    self.assertNotIn(theta,possible)
                    possible.add(theta)
                    largest=max(largest,len(possible))
            self.assertEqual(largest,8*k)
            total=8*k*32**k
            self.assertLessEqual(F(adverse+len(paths),total)+F(1,16),F(7,16))
        for gamma in [F(499,1000),F(1,10),F(1,10**12)]:
            for k in (1,7,16,129):
                lam=2*gamma
                b=(k**4//lam+2)//2*2
                p=F(k,16*b)
                t2=F(k*k,1024*b)/lam
                self.assertLessEqual(31**2*t2,F(1,k*k))
                self.assertEqual(64*lam*t2/(k*p),1)
                self.assertGreater(lam*F(9,16),gamma)
