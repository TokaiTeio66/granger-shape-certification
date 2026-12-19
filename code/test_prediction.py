"""Independent checks of the projection criterion and the delayed loss law."""
from dataclasses import astuple
from fractions import Fraction as F
from itertools import combinations, product
from random import Random
from unittest import TestCase
import numpy as np
from scipy.optimize import linprog
from prediction import Order, projection, loss_order, maximum_loss_order
from shapes import turns, pair_row
from shape_margin import _gamma


LEVELS=(-F(1,4),0,F(1,4))
SUSTAINED=[(x,)*3 for x in LEVELS]
RECENT=[(x,0,0) for x in LEVELS]
U=turns(LEVELS)


def reference(q,family,L,k):
    # Independent formulation: merge projected sites and pin one at zero.
    suffix=[row[k:] for row in q]
    groups=sorted(set(suffix))
    n=len(groups)
    eye=np.eye(n+1)
    matrix,rhs=[],[]
    for i,j in combinations(range(n),2):
        distance=max((abs(x-y) for x,y in zip(groups[i],groups[j],strict=True)),default=0)
        matrix.extend([eye[i]-eye[j],eye[j]-eye[i]])
        rhs.extend([L*distance]*2)
    values=[]
    for branch in family:
        a,b=matrix.copy(),rhs.copy()
        for row,theta in branch:
            a.append(eye[n]-sum(float(v)*eye[groups.index(s)] for s,v in zip(suffix,row,strict=True)))
            b.append(-theta)
        sol=linprog(-eye[n],A_ub=a,b_ub=np.array(b,float),
                    bounds=[(0,0)]+[(None,None)]*n,method="highs")
        if not sol.success:
            raise ArithmeticError(sol.message)
        values.append(-sol.fun)
    return max(values)


class PredictiveShape(TestCase):
    def test_sustained_and_recent(self):
        for inverted in (False,True):
            claim=turns(LEVELS,inverted=inverted)
            for j in range(3):
                for q in (SUSTAINED,RECENT):
                    self.assertEqual(loss_order(q,claim,innovation="ac-part",delay=j),Order(7,0))
                    result=loss_order(q,claim,innovation="singular",delay=j)
                    series=([Order(None,None)]*2+[Order(7,0)] if q==SUSTAINED
                            else [Order(8,0),Order(7,-1),Order(7,0)])
                    self.assertEqual(result,series[j])
            self.assertEqual(projection(SUSTAINED,claim,omit=1).margin,F(1,4))
            self.assertEqual(projection(RECENT,claim,omit=1).margin,0)

    def test_exact_mixed_thresholds_and_coincident_sites(self):
        q=[(0,0),(1,0),(0,1),(1,1)]
        # Two conditions that can be fulfilled separately on the older
        # coordinate but not jointly. A zero threshold is a failure.
        a,b=pair_row(4,2,0),pair_row(4,1,3)
        self.assertEqual(projection(q,[[(a,0)],[(b,0)]],omit=1).margin,1)
        self.assertEqual(projection(q,[[(a,0),(b,0)]],omit=1).margin,0)
        self.assertEqual(loss_order(q,[[(a,0),(b,0)]],innovation="singular"),Order(7,0))
        eps=F(1,2**80)
        self.assertEqual(projection(q,[[(a,1+eps)]],omit=1).margin,-eps)
        self.assertEqual(projection(q,[[(a,1-eps)]],omit=1).margin,eps)
        self.assertEqual(projection(q,[[(a,2),(b,3)]],omit=2).margin,-3)

    def test_reference_lp(self):
        rng=Random(271828)
        alphabet=tuple(product((-1,0,1),repeat=3))
        for m in range(2,8):
            for case in range(6):
                q=rng.sample(alphabet,m)
                family=[]
                for i in range(1+case%3):
                    rows=[]
                    for j in range(1+(i+case)%4):
                        a=[rng.randint(-4,4) for _ in range(m-1)]
                        rows.append((tuple(a+[-sum(a)]),F(rng.randint(-9,9),11)))
                    family.append(rows)
                previous=None
                for k in range(4):
                    result=projection(q,family,F(2,3),omit=k)
                    self.assertEqual(sum(result.u),0)
                    self.assertEqual(_gamma(family,result.u),result.margin)
                    self.assertAlmostEqual(float(result.margin),reference(q,family,F(2,3),k),places=8)
                    if previous is not None:
                        self.assertLessEqual(result.margin,previous)
                    previous=result.margin

    def test_logarithmic_transitions(self):
        for d in range(1,7):
            q=[(x,)+(0,)*(d-1) for x in LEVELS]
            for k in range(1,d+1):
                boundary=F(1,2) if k==1 else F(1)
                correction=F(int(k==2),2)
                for u,v in product((-1,0,1),repeat=2):
                    a,b=boundary+F(u,4),correction+F(v,4)
                    got=loss_order(q,U,delay=k-1,innovation="singular",
                                   noise_power=a,noise_log_power=b)
                    expected=(F(d+2)+max(0,F(u,2)),
                              F(v,2) if u>0 or (u==0 and v<0) else 0)
                    self.assertEqual(astuple(got),expected)

    def test_marked_lag_indices(self):
        # Index zero denotes U_t. A response with index l is Y_{t-l+1}.
        for d in range(2,24):
            for k in range(1,d):
                old=set(range(k,d))
                inspected=set(range(k,2*d-1))
                self.assertTrue(all(1-l<=1-k for l in inspected))
                for l in old:
                    self.assertTrue(set(range(l+1,l+d))<=inspected-{l})
                for l,m in combinations(inspected,2):
                    indices=old|{l+d-1,m+d-1}
                    self.assertEqual(len(indices),d-k+2)
                    self.assertGreaterEqual(min(indices),k)

    def test_one_grid_three_prediction_losses(self):
        from activity import fixed_shape
        levels=(*LEVELS,F(1,2))
        q=[(x,)*3 for x in levels]
        for indices,c in (([(0,1),(2,1)],7),
                          ([(0,1),(2,1),(3,2)],6),
                          ([(1,0),(2,1),(3,2)],5)):
            for e in (-1,1):
                B=[[(tuple(e*z for z in pair_row(4,i,j)),0) for i,j in indices]]
                decision=fixed_shape(q,B,1,levels=tuple(map(abs,levels)))
                self.assertTrue(decision.shifts[0].active and decision.closure_holds)
                self.assertEqual(maximum_loss_order(q,B),Order(c,0))
                self.assertEqual(maximum_loss_order(q,B,score="affine-maximum"),Order(6,0))

    def test_radial_dimension_two_and_degenerate_groups(self):
        q=[(x,x) for x in LEVELS]
        self.assertEqual(maximum_loss_order(q,U,noise_power=1),Order(4,-1))
        self.assertEqual(maximum_loss_order(q,U,noise_power=1,
                                           noise_log_power=F(1,2)),Order(4,0))
        b=[[(pair_row(2,0,1),0)]]
        self.assertEqual(maximum_loss_order(q[::2],b),Order(4,0))
        self.assertEqual(maximum_loss_order(q[1:],b),Order(6,-1))
        self.assertEqual(maximum_loss_order(q[1:],b,score="affine-maximum"),Order(6,0))
        for invalid,opts in (([(0,),(1,)],{}),(q[:2],{"score":"mean"})):
            with self.assertRaises(ValueError):
                maximum_loss_order(invalid,b,**opts)

    def test_input_guards(self):
        for opts in ({"innovation":"density"},{"delay":3},{"delay":-1},{"delay":.5},
                     {"delay":True},{"noise_power":-1},{"noise_power":0,"noise_log_power":1}):
            with self.assertRaises(ValueError):
                loss_order(RECENT,U,**{"innovation":"singular",**opts})
        for q,B in [(RECENT,turns(LEVELS,eta=1)),(RECENT,[[([0]*3,0)]]),
                    ([(0,),(0,),(1,)],U),([(-2,),(0,),(1,)],U)]:
            with self.assertRaises(ValueError):
                loss_order(q,B,innovation="ac-part")
        with self.assertRaises(ValueError):
            projection(RECENT,U,L=0)
        with self.assertRaises(ValueError):
            projection(RECENT,U,omit=4)
