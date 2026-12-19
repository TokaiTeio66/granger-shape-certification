"""Independent checks of slope prices and finite-grid geometry."""
from fractions import Fraction as F
from random import Random
from unittest import TestCase
from math import sqrt,nextafter

import numpy as np
from rates import Profile,price,prediction_width,integral_power


def slope_bounds(profile,s,t,j,M,bins=192,levels=384):
    """Riemann bounds with discrete marginal costs, no multiplier search.

    On each cell replace the nondecreasing p by its upper or lower endpoint.
    Restrict slopes to a mesh. Fill polygonal increments in order of marginal
    cost. With upper p this is feasible by convexity. With lower p first round
    the true optimum down, charging the maximum rounding loss. This brackets
    the exact integral in real arithmetic. The test also allows for roundoff.
    """
    left=[]
    right=[]
    dx=[]
    for a,b,c,r in profile.pieces:
        lo,hi=max(a,s),min(b,t)
        if hi<=lo:
            continue
        x=np.linspace(float(lo),float(hi),bins+1)
        c=float(c)
        left.extend(c*x[:-1]**r)
        right.extend(c*x[1:]**r)
        dx.extend(np.diff(x))
    y=np.linspace(0.,1.,levels+1)
    phi=y**j
    slope=np.diff(phi)*levels
    weight=np.repeat(np.asarray(dx)/levels,levels)

    def optimum(p):
        costs=np.multiply.outer(p,slope).ravel()
        order=np.argsort(costs,kind="stable")
        spent=np.cumsum((costs*weight)[order])
        ix=np.searchsorted(spent,M,side="right")
        val=np.sum(weight[order[:ix]])
        if ix<len(order):
            val+=(M-(spent[ix-1] if ix else 0))/costs[order[ix]]
        return val
    return optimum(right),optimum(left)+(t-s)/levels


class SlopeBudgets(TestCase):
    def test_return_profile_endpoints(self):
        for tau in (.2,.7,0.,1.,F(1,7),F(1,2**100)):
            top=(1+F(tau))/2
            p=Profile.return_map_2d(tau)
            self.assertEqual(p.pieces[-1][1],top)
            self.assertEqual(p.capacity(0,top,2,1),float(top))

            with self.assertRaises(ValueError):
                p.capacity(0,top+F(1,2**200),2,1)

    def test_small_positive_normal_budget(self):
        p=Profile.radius(1)
        for power in (210,251,437,499,510):
            for factor in (.75,1.,1.25):
                M=factor*2.**(-2*power)
                val,slope=p.optimum(0,1,2,M)
                self.assertAlmostEqual(val/sqrt(M),1.,places=12)
                self.assertAlmostEqual(slope/sqrt(M),1.,places=12)

    def test_extremely_close_fractional_queries(self):
        s=F(3,4)+F(1,2**54)
        for width in (F(1,2**65),F(1,2**100),F(1,2**490)):
            t=s+width
            x=price([(s,),(t,)],(-1,1),8,8,F(1,16),F(1,2))
            self.assertEqual(x.gaps[0].right-x.gaps[0].left,width)
            self.assertEqual(x.total,2*width)
            self.assertEqual(x.gaps[0].pair,width)
        # A width lost even before the input reaches the code is not recoverable.
        with self.assertRaises(ValueError):
            price([(.75,),(.75+2.**-100,)],(-1,1),8,8,.01)
        with self.assertRaises(ArithmeticError):
            price([(s,),(s+F(1,2**1200),)],(-1,1),8,8,.01)

    def test_neighboring_binary64_endpoints(self):
        p=Profile.radius(1)
        for s in (.125,.5,.75,.875):
            t=nextafter(s,1)
            width=t-s
            for exponent in (-4.,-1.,-.5,0.,.5,1.,4.):
                expected=width*s**exponent
                self.assertAlmostEqual(integral_power(s,t,exponent)/expected,1.,places=12)
            M=width/4
            self.assertAlmostEqual(p.capacity(s,t,2,M)/width,.5,places=12)

            q=Profile.radius(4)
            density=4*s**3
            self.assertAlmostEqual(q.capacity(s,t,6,M*density)/width,.25**(1/6),places=12)

    def test_all_constant_profile_regimes(self):
        for d in (1,2,3,7):
            for j in (2,d+2):
                t=.875
                p=Profile(((0,1,.75,0),))
                for ratio in (1e-28,.01,.17,.99,1.,3.):
                    actual=p.capacity(0,t,j,ratio*.75*t)
                    target=t*min(1.,ratio**(1/j))
                    self.assertAlmostEqual(actual/target,1.,places=10)

    def test_knapsack_bounds(self):
        cases=[(Profile.radius(3),0,.63,5,4e-5),
               (Profile.radius(5),.125,.875,7,.01),
               (Profile.return_map_2d(.22),0,.52,4,.00037),
               (Profile(((0,.4,.2,0),(.4,.5,2.,1),(.5,1,1.,0))),
                .14,.745,6,1.e-4),
               (Profile.radius(4),0,.5,2,.001)]
        for params in cases:
            p,*args=params
            actual=p.capacity(*args)
            lo,hi=slope_bounds(*params)
            self.assertLessEqual(lo-1e-12,actual)
            self.assertLessEqual(actual,hi+1e-12)
            self.assertLess(hi-lo,.007)

    def test_noise_transition_and_cancellation(self):
        q=[(-.5,)*3,(0.,)*3,(.5,)*3]
        for ell in (4,8,16):
            r=F(1,2**ell)
            n=2**(7*ell)
            b=2**(6*ell)
            last=-1.
            for k in (0.,r**(1/3),.75,1.):
                z=price(q,[-1,0,1],n,b,r**2,k)
                self.assertEqual(z.total,z.local)
                u=price(q,[0,-1,1],n,b,r**2,k)
                self.assertEqual(u.gaps[0].purchase,r/2)
                self.assertLessEqual(last,u.total)
                self.assertLess(u.total,3*max(r,float(k**.6*r**.8)))
                last=u.total
                if k==0.:
                    self.assertEqual(u.gaps[0].pair,0.)
                if k==1.:
                    self.assertGreater(u.gaps[0].pair,float(r**.8)*.2)

    def test_rank_two_lists(self):
        q=[(-.75,)*3,(0.,)*3,(.5,)*3]
        for k in (0.,.02,.7,1.):
            a=price(q,[-1,1,0],8192,4096,.08,k)
            b=price(q,[0,-1,1],8192,4096,.08,k)
            c=price(q,[-1,0,1],8192,4096,.08,k)
            self.assertLessEqual(c.total,a.total+b.total+1e-12)
            self.assertEqual(len(c.gaps),2)
            self.assertEqual([g.imbalance for g in c.gaps],[0.,1.])

class Geometry(TestCase):
    def test_pair_envelope_at_equal_and_close_levels(self):
        rng=Random(202712)
        for size in (3,7,16,23):
            for _ in range(12):
                coords=tuple(F(x,32) for x in rng.sample(range(-32,33),size))
                scores=tuple(abs(x) for x in coords)
                levels=sorted(set(scores))
                phi={levels[0]: F(0)}
                for l,r in zip(levels,levels[1:]):
                    phi[r]=phi[l]+(r-l)*F(rng.randrange(5),4)
                cap=F(rng.randrange(1,17),32)
                local=lambda i,j:min(cap,abs(coords[i]-coords[j]))
                step=lambda i,j:abs(phi[scores[i]]-phi[scores[j]])
                ids=range(size)
                # Arbitrary finite infimum of cones on the combined metric.
                z=[F(rng.randrange(-10,10),24) for i in ids]
                u=[min(z[j]+step(i,j)+local(i,j) for j in ids) for i in ids]
                a=[min(u[j]+step(i,j) for j in ids) for i in ids]
                v=[x-y for x,y in zip(u,a)]
                for i in ids:
                    self.assertTrue(0<=v[i]<=cap)
                    for j in ids:
                        self.assertLessEqual(abs(a[i]-a[j]),step(i,j))
                        self.assertLessEqual(abs(v[i]-v[j]),3*local(i,j))

    def test_prediction_pseudometric(self):
        for d in (1,2,3,5):
            for N,delta in ((25,.3),(2**28,.125),(2**40,2**-10)):
                seq=[prediction_width(j/8,d,N,delta) for j in range(17)]
                self.assertEqual(seq[0],0.)
                for i,v in enumerate(seq):
                    self.assertTrue(0<=v<=i/4+1e-12)
                    for j,w in enumerate(seq[:17-i]):
                        self.assertLessEqual(seq[i+j],v+w+1e-12)
                        self.assertGreaterEqual(seq[i+j]+1e-12,v)
        with self.assertRaises(ValueError):
            prediction_width(2.1,1,123,.1)

    def test_three_lag_prediction_losses(self):
        # A single arm, up to fixed factors, on a fixed interior grid.
        # Inversion of the two sharp inclusions of Theorem 6.
        q=[(-.5,)*3,(0,)*3,(.5,)*3]
        for ell in (4,8,12):
            rho=F(1,2**ell)
            n=2**(7*ell)
            self.assertTrue(.7< prediction_width(.5,3,n,rho**2)/rho <3)
            m=2**(6*ell)
            maximum=price(q,[0,-1,1],m,m,rho**2,0.,(.25,.5,.75),Profile.radius(3))
            self.assertTrue(.3 < maximum.total/rho <4)
            self.assertGreater(prediction_width(.5,3,m,rho**2)/rho,1)
            # The single-lag score uses a uniform profile at the same levels.
            recent=price(q,[0,-1,1],m,m,rho**2,0.,(.25,.5,.75),Profile.radius(1))
            self.assertTrue(.3 < recent.total/rho <4)

    def test_additive_cycle_limitation(self):
        # Pair widths can hide the exact second difference. Check the
        # annihilator on all binary pairs and both allowed source slopes.
        rows=[(i+j-1,i,j) for i in (0,1) for j in (0,1)]
        signs=[1,-1,-1,1]
        for sign in (-1,1):
            self.assertEqual([sign*(x-i-j+1) for x,i,j in rows],[0]*4)
        for n in (1,7,256):
            weights=[F(s,n) for s in signs for _ in range(n)]
            self.assertEqual(sum(t*t for t in weights),F(4,n))
        for a,b in ((F(-3,4),F(1,2)),(0,1)):
            mu=[F(x*x,2)+a*i+b*j+57 for x,i,j in rows]
            self.assertEqual(sum(z*s for z,s in zip(mu,signs)),1)
