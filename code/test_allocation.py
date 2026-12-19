"""Exact checks of the fixed-list allocation and its pre-label decision."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from random import Random
import unittest
from allocation import allocate, example
from design import Decisions
from verify import weighted_dual_sq, weighted_top_sq


class CountingLabels:
    def __init__(self):
        self.read=Counter()

    def __getitem__(self,i):
        self.read[i]+=1
        return 2**80+1+i


class FixedList(unittest.TestCase):
    def test_optimizer_and_costs(self):
        a=example()
        self.assertEqual(a.ell,4)
        for j,c in enumerate(a.arms):
            self.assertEqual((c.bias,c.oscillation,c.mass),(0,0,1))
            self.assertEqual(weighted_dual_sq(c.weights,[F(1)]*24,16),F(1,4))
            # Matching primal signal attaining sigma times the dual norm.
            means=[v/16 for v in c.weights]
            self.assertEqual(weighted_top_sq(means,[F(1)]*24,16),F(1,32)**2)
            self.assertEqual(means[16*j]-means[8],F(1,64))
            self.assertEqual(c.variance,F(3,4096))
            self.assertEqual(c.radius_sq,F(15,1024))
        self.assertTrue(a.sufficient(F(1,4)))
        self.assertFalse(a.sufficient(F(6,25)))

    def test_labels_are_read_once(self):
        plan=example().draw(Random(42))
        self.assertLess(len(plan.indices),16)
        labels=CountingLabels()
        out=plan.evaluate(labels)
        self.assertEqual(labels.read,Counter(plan.indices))
        self.assertEqual(out.estimates,tuple(F(sum(i-j for i,j in seq),4)
                                             for seq in plan.pairs))
        with self.assertRaises(KeyError):
            plan.evaluate({i:0 for i in plan.indices[1:]})

    def test_both_orientations_and_tie(self):
        a=example()
        for s in (-1,1,0):
            plan=a.draw(Random(19))
            labels={i:2**64+1+s*F(int(i//8!=1),4) for i in plan.indices}
            r=plan.evaluate(labels)
            inverse=Decisions(tuple(-v for v in r.estimates),r.radius_sq,r.bias)
            self.assertEqual(all(r.passes([0,0])),s>0)
            self.assertEqual(all(inverse.passes([0,0])),s<0)

    def test_exact_threshold_abstains(self):
        a=allocate([[0],[1]],[0,0],[[0],[1]],[[-1,1]],2,F(1,8),
                   gamma=F(1,4),weights=[[-1,1]])
        # V = 4 sigma^2 = 1/16. The allowance is exactly 1/2.
        self.assertFalse(a.sufficient(1))
        plan=a.draw(Random(3))
        self.assertEqual(plan.evaluate({0:0,1:F(1,2)}).passes([0]),(False,))
        self.assertEqual(plan.evaluate({0:0,1:F(1,2)+F(1,2**80)}).passes([0]),(True,))

    def test_conic_route_and_multiblock(self):
        q=[[0],[1]]
        x=q*2
        a=allocate(x,[[0,0],[0,0]]*2,q,[[-1,1]],4,F(1,64),G=(1,2))
        self.assertLess(a.arms[0].bias,F(1,10**6))
        self.assertEqual(sum(a.arms[0].weights),0)
        self.assertLessEqual(len(a.draw(Random(16)).indices),4)
        b=allocate(x,[[1,0],[0,2]]*2,q,[[-1,1]],4,1,G=(1,2),
                   weights=[[-1,1,0,0]])
        self.assertEqual(b.arms[0].bias,5)
        self.assertEqual(b.arms[0].oscillation,0)

    def test_nonuniform_exact_sampling(self):
        # Enumerate one positive and one negative draw, using the exact CDF.
        x=[[0],[1],[3],[5]]
        w=[-F(1,3),-F(2,3),F(3,4),F(1,4)]
        a=allocate(x,[0]*4,[[0],[5]],[[-1,1]],2,F(1,2),weights=[w])
        c=a.arms[0]
        self.assertEqual(c.oscillation,2)
        self.assertEqual(c.bias,F(13,6))
        events=[]
        class Ticket:
            def __init__(self,u,v):self.uv=iter((u,v))
            def randrange(self,n):
                if n!=12:raise AssertionError("wrong integer mass")
                return next(self.uv)
        for u,v in product(range(12),repeat=2):
            plan=a.draw(Ticket(u,v))
            events.append(plan.evaluate({i:x[i][0] for i in plan.indices}).estimates[0])
        mu=sum(events)/len(events)
        self.assertEqual(mu,sum(t*r[0] for t,r in zip(w,x)))
        self.assertLessEqual(sum((v-mu)**2 for v in events)/len(events)+F(1,2),c.variance)

    def test_odd_cap_many_rows_zero_weight(self):
        x=[[i] for i in range(9)]
        q=x[:4]
        a=[[-1,1,0,0],[0,-1,1,0],[0,0,-1,1]]
        w=[row+[0]*5 for row in a]
        w[2]=[0]*9
        d=allocate(x,[0]*9,q,a,9,1,weights=w)
        self.assertEqual(d.ell,1)
        plan=d.draw(Random(11))
        self.assertEqual(plan.indices,(0,1,2))
        self.assertEqual(d.arms[2].bias,1)
        self.assertEqual(d.arms[2].variance,0)
        self.assertEqual(plan.evaluate([0,1,3]).estimates,(1,2,0))

    def test_invalid_budget_mass_or_risk(self):
        x=[[0],[1],[2]]
        for kwargs in ({'weights':[[1,0,0]]},{'weights':[]},{'weights':[[1,-1]]},
                       {'gamma':0},{'gamma':1}):
            with self.assertRaises(ValueError):
                allocate(x,[0]*3,x,[[-1,0,1]],2,1,**kwargs)
        with self.assertRaises(ValueError):
            allocate(x,[0]*3,x,[[-1,0,1],[-1,1,0]],3,1)
        with self.assertRaises(ValueError):
            allocate(x,[0]*3,x,[[-1,0,1]],3,1,weights=[[0,float("inf"),0]])


if __name__=="__main__":
    unittest.main()
