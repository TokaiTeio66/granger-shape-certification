"""Mathematical, numerical, and API regression tests. Run with unittest."""
import csv
from dataclasses import replace
from fractions import Fraction as F
from decimal import Decimal
from math import sqrt, comb, isqrt
from pathlib import Path
from random import Random
import unittest
import numpy as np
from scipy.integrate import quad
from design import prepare, fixed_claim, Decisions
from experiment import Q,SIGMA,generate,lattice
from isolation import enclose, root_box, width, fixed_ramp
from modulus import solve, sample
from verify import dual_up, certify, verify_candidates
from rates import price, Profile
from shapes import Geometry, pair_row, turns, root_upper
from transport import exact_transport
from calibration import lengths, areas, short_step, long_step, step_coordinates

BASE=Path(__file__).resolve().parent


def read_csv(name):
    with (BASE/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class ModulusTests(unittest.TestCase):
    def test_dual_endpoints(self):
        for v in [(3,-4,0,1),(0,)*4,(6,6,6,6)]:
            self.assertEqual(dual_up(v,1),sum(map(abs,v)))
            total=sum(a*a for a in v)
            self.assertEqual(dual_up(v,len(v)),isqrt(total)+int(isqrt(total)**2!=total))
        self.assertEqual(dual_up((5,2,1),2),6)  # sqrt(25 + 9), rounded up

    def test_known_analytic_solution(self):
        x=np.array([[0.],[1.]])
        z=[0.,0.]
        for L in (0.125,1.,2.):
            for b in (1,2):
                args=x,z,x,[-1,1],b,0.125,L,0.8
                v=solve(*args)
                low,hi=certify(v,*args)
                exact=min(L,2*.125/sqrt(b))
                self.assertLessEqual(float(low),exact+1e-15)
                self.assertGreaterEqual(float(hi),exact-1e-15)
                self.assertLess(hi-low,1e-7)

    def test_exact_redundancy_and_clustering(self):
        q=np.array([[-.5],[0],[.5]])
        x=np.repeat(q,4,axis=0)
        z=abs(x.ravel())
        args=x,z,q,[0,-1,1],6,0.015625
        lo,hi=certify(solve(*args),*args)
        self.assertTrue(lo<=F(1,2)<=hi)
        near=np.array([[.25],[.25+2**-12]])
        args=x,z,near,[-1,1],12,.25
        lo,hi=certify(solve(*args),*args)
        self.assertTrue(lo<=F(1,4096)<=hi)

    def test_perturb_bad_candidates(self):
        q=np.array([[0.],[1.]])
        args=q,[0.,0.],q,[-1,1],1,.125
        v=solve(*args)
        damaged=replace(v,weights=v.weights+[.5,.25],g=v.g+42,flow=v.flow+.125)
        lo,hi=certify(damaged,*args)
        self.assertTrue(lo<=F(1,4)<=hi)
        with self.assertRaises(ValueError):
            verify_candidates(replace(v,iq=v.iq[::-1]),*args)

    def test_bad_vertex_indices_and_node_dimensions(self):
        x=np.array([[0.],[1.]])
        args=x,[0.,1/1024],x,[-1,1],1,.125
        v=solve(*args)
        for name in ("iq","iz","ix"):
            bad=replace(v,**{name:np.array([-2,-1])},weights=np.zeros(2),
                        flow=np.zeros(len(v.edges)),f=np.zeros_like(v.f),g=np.zeros_like(v.g))
            with self.assertRaises(ValueError):
                verify_candidates(bad,*args)
        with self.assertRaises(ValueError):
            verify_candidates(replace(v,nodes=[[0.],[1.,0.]]),*args)
        with self.assertRaises(ValueError):
            verify_candidates(replace(v,iq=np.array([0.,1.])),*args)

    def test_invalid_input(self):
        for q,a,b,sigma in (([[0],[0]],[-1,1],1,.1),([[0],[1]],[0,1],1,.1),
                           ([[0],[1]],[-1,1],3,.1),([[0],[1]],[-1,1],2,float('nan'))):
            with self.assertRaises(ValueError):
                solve([[0],[1]],[0,1],q,a,b,sigma)
        with self.assertRaises(ValueError):
            sample([1,0,-.5],2,np.random.default_rng(0))

    def test_paired_sampling(self):
        w=np.array([.125,-.25,.375,-.25,0,0,0,0.])
        rng=np.random.default_rng(314159)
        draws=np.array([sample(w,6,rng) for _ in range(5000)])
        self.assertTrue((np.count_nonzero(draws,axis=1)<=6).all())
        self.assertLess(abs(draws.sum(axis=1)).max(),1e-14)
        np.testing.assert_allclose(draws.mean(axis=0),w,atol=.008)
        target=(1-1/3)*(w@w)+2*.5**2/3
        self.assertLess(abs((draws**2).sum(axis=1).mean()-target),.006)

    def test_recorded_lattice(self):
        data=read_csv("enclosures.csv")
        self.assertEqual(len(data),171)
        for row,(width0,tau,b,name,lam,a) in zip(data,generate(),strict=True):
            self.assertEqual((float(row["width"]),int(row["tau"]),int(row["b"]),
                              row["name"],float(row["lam"])),(width0,tau,b,name,lam))
            l,h=F(row["lower"]),F(row["upper"])
            self.assertTrue(0<=l<=h and h-l<F(1,10**7))
            self.assertEqual(float((l+h)/2),float(row["value"]))
            self.assertEqual(float(h-l),float(row["gap"]))
            x,z=lattice(width0,tau)
            args=x,z,Q,a,b,SIGMA
            low,high=certify(solve(*args),*args)
            self.assertLessEqual(max(l,low),min(h,high))
            self.assertLess(high-low,F(1,10**7))
            if name=="partial" and width0==0:
                self.assertTrue(l<=F(1,32)+F(lam)/4<=h)
            if name=="endpoint" and b==16:
                self.assertTrue(l<=F(1,32)<=h)

    def test_arm_equality_at_two_and_strict_order_after(self):
        data=read_csv("enclosures.csv")
        at={(int(row["b"]),int(row["tau"])):(F(row["lower"]),F(row["upper"]))
            for row in data if row["name"]=="arm" and float(row["width"])==.125}
        for tau in (0,1):
            l,h=at[2,tau]
            self.assertTrue(l*l<=F(1,512)<=h*h)
        for b in (4,8,16,32,64,128,162):
            self.assertLess(at[b,0][1],at[b,1][0])

    def test_reflection_in_variants(self):
        for width0,tau in [(0,1),(.125,1),(.125,0)]:
            x,z=lattice(width0,tau)
            bounds=[]
            for a in ([0,0,-1,1,0],[0,1,-1,0,0]):
                args=x,z,Q,a,16,SIGMA
                bounds.append(certify(solve(*args),*args))
            self.assertTrue(max(r[0] for r in bounds)<=min(r[1] for r in bounds))


class FiniteDecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x,cls.z=lattice(.125,1)
        cls.A=[[0,1,-1,0,0],[0,0,-1,1,0],[0,-1,0,1,0],[0,.5,-1,.5,0]]
        cls.D=prepare(cls.x,cls.z,Q,cls.A,16,SIGMA)
        cls.indices=[next(i for i,v in enumerate(cls.x) if (q==v).all() and cls.z[i]==.125)
                     for q in Q[1:4]]

    def test_rank_and_leverage(self):
        d=self.D
        self.assertEqual(d.rank,2)
        self.assertLess(max(d.leverages),F(201,100))
        self.assertEqual(sum(c*h for c,h in zip(d.counts,d.leverages)),2*sum(d.counts))
        for c in d.certificates:
            self.assertEqual(sum(c.integer_weights),0)
            self.assertLessEqual(c.bias**2+c.squared_noise,c.upper**2)

    def test_intercept_identity_cap_and_linear_consistency(self):
        for k in range(20):
            plan=self.D.draw(Random(k))
            self.assertLessEqual(len(plan.indices),16)
            y={i:F(i**2,7) for i in plan.indices}
            res=plan.evaluate(y)
            shifted=plan.evaluate({i:2**55+v for i,v in y.items()})
            self.assertEqual(res,shifted)
            l,r,d,c=res.estimates
            self.assertEqual(d,r-l)
            self.assertEqual(c,(l+r)/2)

    def test_one_purchase_and_degenerate_source(self):
        q=[[0],[1]]
        d=prepare([[0]],[1],q,[[-1,1]],1,.1)
        plan=d.draw(Random(0))
        self.assertFalse(plan.indices)
        self.assertEqual(plan.evaluate({}).estimates,(0,))
        self.assertGreaterEqual(plan.evaluate({}).radius_sq[0],1)

    def test_predeclared_and_simultaneous(self):
        both=self.A+[[-v for v in row] for row in self.A[:2]]
        fixed=fixed_claim(self.x,self.z,Q,both,self.indices,SIGMA)
        prespecified=fixed_claim(self.x,self.z,Q,self.A[:2],self.indices,SIGMA)
        for sign in (1,-1):
            y=dict(zip(self.indices,[F(sign,4),0,F(sign,4)]))
            self.assertEqual(prespecified.report(y,[0,0]),sign>0)
            ok=fixed.simultaneous(y).passes([0]*6)
            self.assertEqual((all(ok[:2]),all(ok[-2:])),(sign>0,sign<0))
        self.assertFalse(prespecified.report(dict(zip(self.indices,[0,0,0])),[0,0]))
        self.assertEqual(Decisions((F(2),),(F(4),)).passes([0]),(False,))
        with self.assertRaises(ValueError):
            fixed_claim(self.x,self.z,Q,both,[1,1],SIGMA)

    def test_same_three_labels_can_change_a_decision(self):
        # Same histories, labels, cap and nominal risk. Different sets of claims.
        claims=self.A+[[-v for v in row] for row in self.A[:2]]
        both=fixed_claim(self.x,self.z,Q,claims,self.indices,SIGMA)
        pre=fixed_claim(self.x,self.z,Q,self.A[:2],self.indices,SIGMA)
        y=dict(zip(self.indices,(F(17,100),0,F(17,100)),strict=True))
        self.assertTrue(pre.report(y,[0,0],F(1,10)))
        result=both.simultaneous(y,F(1,10))
        self.assertEqual(result.passes([0]*len(claims))[:2],(False,False))

    def test_boundary_with_exact_huge_integer_labels(self):
        intercept=2**53+1
        c=fixed_claim(self.x,self.z,Q,self.A[:2],self.indices,SIGMA,L=5)
        base=[intercept+1,intercept,intercept+1]
        ref=dict(zip(self.indices,map(F,base)))
        for kind in (int,F,np.int64,Decimal):
            y=dict(zip(self.indices,map(kind,base)))
            self.assertFalse(c.report(y,[1,1]))
            self.assertEqual(c.simultaneous(y),c.simultaneous(ref))
            self.assertEqual(c.simultaneous(y).passes([1,1]),(False,False))
        q=[[0],[1]]
        a=[[-1,1]]
        plan=prepare(q,[0,0],q,a,2,SIGMA,L=2).draw(Random(11))
        fixed=fixed_claim(q,[0,0],q,a,[0,1],SIGMA,L=2)
        baseline=plan.evaluate({0:0,1:1})
        for kind in (int,F,np.int64,Decimal):
            y={0:kind(intercept),1:kind(intercept+1)}
            self.assertEqual(plan.evaluate(y),baseline)
            self.assertFalse(fixed.report(y,[1]))
            self.assertEqual(fixed.simultaneous(y).passes([1]),(False,))

    def test_refuse_lossy_geometry_and_unsupported_types(self):
        from verify import number
        self.assertEqual(number(Decimal("0.1")),F(1,10))
        self.assertEqual(number(2**80+1),F(2**80+1))
        with self.assertRaises(TypeError):
            number("0.1")
        with self.assertRaises(ValueError):
            number(float("inf"))
        with self.assertRaises(ValueError):
            prepare([[0],[2**53+1]],[0,1],[[0],[1]],[[-1,1]],2,.25)

    def test_cantelli_numbers_and_hidden_index(self):
        s2=2*SIGMA**2
        threshold=3*sqrt(s2)
        self.assertAlmostEqual(s2/(s2+threshold**2),.10)
        self.assertLess(2*s2/(s2+(.24-threshold)**2),.30)
        for k in (8,10,20,1000):
            b=k**4
            scale,p=F(k,4*k**2),F(k,16*b)
            self.assertLess(F(1,4)+F(1,k)+p*b/k,F(1,2))
            self.assertEqual(scale**2*(1-p)/(k*p),1-p)
            self.assertLessEqual(3*scale,F(1,k))


class PolyhedralTests(unittest.TestCase):
    def test_core_u_and_inverted_thresholds(self):
        s=[-1,0,F(1,2)]
        a=turns(s,F(1,4))
        self.assertEqual(a,((((1,-1,0),F(1,4)),((0,-1,1),F(1,8))),))
        self.assertEqual(turns(s,inverted=True),((((-1,1,0),0),((0,1,-1),0)),))
        q=[[t] for t in s]
        r=fixed_claim(q,[0]*3,q,[z[0] for z in a[0]],range(3),F(1,128))
        for sign in (1,-1,0):
            y={i:sign*abs(t) for i,t in enumerate(s)}
            poly=r.simultaneous(y).region()
            self.assertEqual(poly.contains_only(a),sign==1)
            self.assertEqual(poly.contains_only(turns(s,inverted=True)),sign==-1)
        poly=r.simultaneous({0:F(1,4),1:0,2:F(1,8)}).region()
        self.assertFalse(poly.contains_only(a))

    def test_unobserved_rows_and_unknown_turn(self):
        s=[F(i,4) for i in range(-2,3)]
        q=[[t] for t in s]
        r=fixed_claim(q,[0]*5,q,[pair_row(5,i,0) for i in range(1,5)],range(5),F(1,256))
        for k in (1,2,3):
            for sign in (1,-1):
                y={i:sign*abs(t-s[k])/2 for i,t in enumerate(s)}
                poly=r.simultaneous(y).region()
                self.assertTrue(poly.contains_only(turns(s,inverted=(sign<0))))
                self.assertFalse(poly.contains_only(turns(s,inverted=(sign>0))))
                self.assertFalse(poly.contains_only(turns(s),max_checks=1))
        poly=r.simultaneous({0:F(1,8),1:0,2:0,3:F(1,8),4:F(1,4)}).region()
        self.assertFalse(poly.contains_only(turns(s)))
        with self.assertRaises(ValueError):
            poly.contains_only([[([1,0,0,0,0],0)]])

    def test_union_stronger_than_single_rows(self):
        q=[[-.5],[0],[.5]]
        r=fixed_claim(q,[0]*3,q,[[.5,-1,.5]],range(3),F(1,128))
        poly=r.simultaneous({0:F(3,16),1:0,2:F(3,16)}).region()
        left,right=turns([-.5,0,.5])[0]
        self.assertFalse(poly.contains_only([[left]]))
        self.assertFalse(poly.contains_only([[right]]))
        self.assertTrue(poly.contains_only([[left],[right]]))
        self.assertFalse(poly.contains_only([[left,right]]))
        self.assertTrue(poly.contains_only([[([1,-2,1],0)]]))

    def test_no_claim_on_empty_region_or_bad_proposal(self):
        from unittest.mock import patch
        q=[[-.5],[0],[.5]]
        geo=Geometry.build([[0,-1,1]],q,1)
        empty=Decisions((F(1),),(F(0),),geometry=geo).region()
        self.assertFalse(empty.contains_only([[([0,-1,1],0)]]))
        good=Decisions((F(1,4),),(F(1,256),),geometry=geo).region()
        self.assertTrue(good.contains_only([[([0,-1,1],0)]]))
        self.assertFalse(good.contains_only([[([0,-1,1],F(3,16))]]))
        witness=(F(0),F(0),F(1,4))
        with patch("shapes._proposal",side_effect=lambda s,primal:witness if primal else (F(0),)*len(s)):
            self.assertFalse(good.contains_only([[([0,-1,1],0)]]))
        for q in (F(0),F(3,5),F(1,4),F(1,10**50),F(10**40+1,19)):
            x=root_upper(q)
            self.assertGreaterEqual(x*x,q)
            self.assertTrue(x==0 or (x-F(1,10**18))**2<q)


class ScaleTests(unittest.TestCase):
    def test_flat_and_folded(self):
        flat=Profile.return_map_2d(0.)
        for j in (2,4,9):
            for M in (0.,1e-12,.1,1.,100.):
                self.assertAlmostEqual(flat.capacity(0,.5,j,M),.5*min(1,M**(1/j)),places=11)
        self.assertEqual(Profile.radius(2).capacity(0,.25,2,.1),.25)
        with self.assertRaises(ValueError):
            Profile(((0,1,1,0),(1,2,.5,0)))

    def test_capacity_by_independent_integration(self):
        for d in (1,2,3,8):
            for j in (2,d+2):
                for s in (0.,.05,.4):
                    for u in (.05,.2,.7):
                        def slope(y):
                            return min(1.,u/(d*y**(d-1))**(1/(j-1)))
                        z=(u**(j-1)/d)**(1/(d-1)) if d>1 else 0
                        opts=dict(points=[z] if s<z<.75 else [],epsabs=1e-21,epsrel=1e-11)
                        M=quad(lambda y:d*y**(d-1)*slope(y)**j,s,.75,**opts)[0]
                        check=quad(slope,s,.75,**opts)[0]
                        self.assertAlmostEqual(Profile.radius(d).capacity(s,.75,j,M),check,places=9)

    def test_local_transport_and_partial_cancellation(self):
        q=np.repeat(np.array([-.5,0,.5])[:,None],3,axis=1)
        for k in (0.,.125,1.):
            bound=price(q,[-1,0,1],2**63,2**54,2**-18,k)
            self.assertAlmostEqual(bound.total,(2.**63)**(-.2))
            res=price(q,[0,-1,1],2**63,2**54,2**-18,k)
            self.assertGreater(res.total,bound.total)
            self.assertEqual(res.gaps[0].imbalance,-1)
        near=[[0],[.0001],[.9],[.901]]
        got=price(near,[1,-1,1,-1],10**6,10**4,0,levels=[0]*4)
        self.assertAlmostEqual(got.total,.0011,places=12)
        self.assertEqual(price(q,[0,-1,1],100,20,0).gaps[0].cost,.5)

    def test_close_grid_in_every_order(self):
        from itertools import permutations
        s,A=F(1,2**40),2**33
        grid=[[F(-1,2)+s],[F(1,2)-s],[F(-1,2)],[F(1,2)]]
        for scale in (1,F(1,A)):
            row=[a*scale for a in [1-A,A-1,A,-A]]
            for perm in permutations(range(4)):
                q=[grid[i] for i in perm]
                a=[row[i] for i in perm]
                target=(F(1,10)+2*(A-1)*s)*scale
                self.assertEqual(exact_transport(q,a,F(1,10)),target)
                self.assertAlmostEqual(price(q,a,1000,1000,.1).total/float(target),1,places=14)

    def test_transport_by_enumerating_all_assignments(self):
        from itertools import permutations
        rng=Random(876)
        for k in range(1,7):
            for _ in range(5):
                # Repeated locations induce nontrivial capacities.
                pts=[(F(i,11),F(rng.randrange(9),13)) for i in range(9)]
                p=[rng.randrange(5) for i in range(k)]
                n=[rng.randrange(5,9) for i in range(k)]
                a=[F(p.count(i)-n.count(i),7) for i in range(9)]
                r0=F(rng.randint(1,12),13)
                cost={(i,j):min(r0,max(abs(x-y) for x,y in zip(pts[i],pts[j]))) for i in p for j in n}
                optimal=min(sum(cost[x,y] for x,y in zip(p,nn)) for nn in permutations(n))
                self.assertEqual(exact_transport(pts,a,r0),optimal/7)
        self.assertEqual(exact_transport([[0],[1]],[0,0],1),0)
        with self.assertRaises(ValueError):
            price([[-.5],[0],[.5]],[.1,.2,-.3],100,20,.1)

    def test_monotone_uncertainty_and_budget(self):
        q=[[-.5]*4,[0]*4,[.5]*4]
        for a in ([0,-1,1],[-1,0,1],[-1,-.125,1.125]):
            v=[price(q,a,10**12,10**9,2e-4,k).total for k in (0,.01,.1,.4,1)]
            self.assertEqual(v,sorted(v))
            v=[price(q,a,10**m,10**7,2e-4,.25).total for m in range(7,17)]
            self.assertEqual(v,sorted(v,reverse=True))


class ResidualTests(unittest.TestCase):
    def test_column_exchangeability(self):
        from itertools import permutations
        grid=[F(1,16),F(1,2),F(7,8)]
        # Conditional on two independent unordered samples, average exactly
        # over every pair of permutations. Each row should see the same
        # product of the nearest-point measures, up to the 1/n factor.
        vals=[F(0)]*3
        for x in permutations(grid):
            for y in permutations(grid):
                for i,(p,q) in enumerate(zip(lengths(x),lengths(y))):
                    vals[i]+=3*p*q*(x[i]+y[i]**2)/36
        ref=sum(p*q*(u+v*v) for p,u in zip(lengths(grid),grid)
                for q,v in zip(lengths(grid),grid))
        self.assertEqual(vals,[ref/3]*3)
        self.assertEqual(lengths([.5,.5,.25]),(F(5,8),0,F(3,8)))

    def test_area_and_cell_conservation(self):
        self.assertEqual(areas([[0,0],[0,0],[1,1]]),(F(1,2),0,F(1,2)))
        self.assertEqual(areas([[0,1],[1,1],[0,0]]),(F(1,4),F(3,8),F(3,8)))
        w=F(1,32)
        left=F(27,64)
        z=[(F(1,8),F(1,8)),(F(3,8),F(3,8)),(F(7,8),F(3,8)),(F(3,8),F(7,8))]
        signs=[1,-1,1,-1]
        u=[(left+w*(4+x),left+w*y) if t>0 else (left+w*y,left+w*(4+x))
           for (x,y),t in zip(z,signs)]
        # Row five fails but it must still take part in the marginal weights.
        u.append((F(1,5),F(3,5)))
        p=short_step(u,[(left,left)]*5,w,2)
        q=areas(z)
        self.assertTrue(all(a*b>=0 for a,b in zip(p,signs)))
        self.assertEqual(sum(map(abs,p)),1)
        self.assertEqual(p[4],0)
        self.assertEqual(abs(p[0])+abs(p[1]),q[0]+q[1])
        self.assertEqual((p[2],-p[3]),q[2:])
        self.assertIsNone(short_step([u[-1]],[(left,left)],w,1))

    def test_long_step_and_assignment_odds(self):
        w=F(1,32)
        left=F(27,64)
        y=[left+w/2,left+F(9,2)*w]
        self.assertEqual(long_step(y,[left,left],w),(-16,16))
        # In the original, unscaled V coordinates and with Delta=delta,
        # use proxy center offsets of 0 and 1 in units of delta.
        x1,x2=F(49,100),F(51,100)
        density=lambda v:1+2*int(v>F(1,2))
        p=density(1-x1)*density(-x2)
        q=density(-x1)*density(1-x2)
        self.assertEqual(F(p,p+q),F(3,4))


    def test_raw_proxy_to_intervals_and_weights(self):
        # The support radius sqrt(3) delta is one. The two intervals
        # have physical width 1/8 and centers 1/2 apart. All four
        # selected pairs sit outside the old half-width versions.
        h,t,d,r=F(3,8),F(1,8),F(1,2),F(1)
        low=(t-d/8,t+d/8)
        high=(t+d-d/8,t+d+d/8)
        def encode(score,z):
            u,l,w=step_coordinates(score,z,t,d,r)
            self.assertEqual(w,F(1,16))
            self.assertEqual((u-l)*2*r,z-low[0])
            self.assertEqual((u-l-4*w)*2*r,z-high[0])
            return u,l
        z=[(F(1,8),F(1,8)),(F(7,8),F(1,8)),(F(1,8),F(7,8)),(F(7,8),F(7,8))]
        u=[]; starts=[]
        for j,(x,y) in enumerate(z):
            a=high[0]+x*(high[1]-high[0])
            b=low[0]+y*(low[1]-low[0])
            self.assertTrue(0<d/16<min(abs(a-t-d),abs(b-t))<d/8)
            h1,h2=h-F(1,128),h+F(1,128)
            p,l=encode(h1,a if j%2==0 else b)
            q,k=encode(h2,b if j%2==0 else a)
            u.append((p,q)); starts.append((l,k))
        # This fifth pair has two values between the target intervals.
        p,l=encode(h,h)
        u.append((p,p)); starts.append((l,l))
        self.assertEqual(short_step(u,starts,F(1,16),2),
                         (F(1,4),-F(1,4),F(1,4),-F(1,4),0))
        anchors=tuple(encode(h,z)[0] for z in (t,t+d))
        self.assertEqual(long_step(anchors,[l,l],F(1,16)),(-8,8))
        with self.assertRaises(ValueError):
            step_coordinates(h,h+2,t,d,r)
        with self.assertRaises(ValueError):
            step_coordinates(h,h,3,d,r)


class IsolationTests(unittest.TestCase):
    def test_root_and_closed_form(self):
        for x in (F(0),F(7,8),F(1)):
            lo,hi=root_box(x,27)
            self.assertTrue(lo**27<=x<=hi**27)
        self.assertTrue(enclose(2**56,F(1,7))[0][0]<=8<=enclose(2**56,F(1,7))[0][1])

    def test_interval_enclosures(self):
        data=read_csv("divergence.csv")
        self.assertEqual(len(data),78)
        self.assertEqual({r["null"] for r in data},{"zero","ramp","isolated"})
        for row in data:
            i=int(row["null"]=="isolated")
            lo,hi=map(F,(row["lower"],row["upper"]))
            self.assertEqual(float((lo+hi)/2),float(row["value"]))
            self.assertEqual(float(hi-lo),float(row["gap"]))
            N,p=int(row["N"]),F(row["p"])
            tighter=fixed_ramp(N,p,digits=64) if row["null"]=="ramp" else enclose(N,p,even=18)[i]
            self.assertTrue(lo<=tighter[0]<=tighter[1]<=hi)
            self.assertLess(hi-lo,F(1,10**15))

    def test_ramp_by_conditional_second_moment(self):
        # Conditional on T, integrate min(U, rho-T/2)**2 for U uniform
        # on [0,A]. Split at T=2*(rho-A). Four nodes integrate all powers.
        u,w=np.polynomial.legendre.leggauss(4)
        for p in (F(1,7),F(2,15)):
            for e in range(8,57,4):
                n=2**e
                rho=.5*n**(-float(p))
                a=3**.5*rho**2
                b=2*(rho-a)
                first=b**3*a**2/3
                t=b+(u+1)*a
                cutoff=rho-t/2
                second=np.sum(a*w*3*t*t*(cutoff**2-2*cutoff**3/(3*a)))
                l,h=fixed_ramp(n,p)
                self.assertAlmostEqual(n*(first+second)/float(l+h),1.,places=12)
        with self.assertRaises(ValueError):
            fixed_ramp(16,F(1,7))

    def test_independent_quadrature(self):
        # Direct quadrature of the conditional probability for one tagged row.
        # Split each coordinate into an interior atom and a boundary slab.
        from itertools import product
        N=256
        p=F(2,15)
        S=float(width(N,p)[0])
        u,w=np.polynomial.legendre.leggauss(12)
        total=0.
        for a,weight in zip((u+1)*S/2,w/2):
            # On a slab, the clipped coordinate mass is uniform on [a/2,a].
            v=np.r_[a,(u+3)*a/4]
            prob=np.r_[1-a,a*w/2]
            bad=0.
            for i,j,k in product(range(len(v)),repeat=3):
                bad+=prob[i]*prob[j]*prob[k]*(-np.expm1((N-1)*np.log1p(-v[i]*v[j]*v[k])))
            bad+=3*a**3*(1-a**3)**(N-1)
            total+=weight*N*a**2*bad/8
        self.assertAlmostEqual(total,float(enclose(N,p)[1][0]),places=12)


if __name__=="__main__":
    unittest.main()
