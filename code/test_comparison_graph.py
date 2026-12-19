"""Checks for the graph, path and cycle formulas, independent of the proofs."""
from fractions import Fraction as F
from itertools import combinations,permutations
from random import Random
from unittest import TestCase

import numpy as np
from scipy.optimize import linprog

from comparison_graph import (capacity,demands,analyze,contractions,
                              graph_margin,graph_decision,metrics)
from shapes import Region,pair_row,turns
from shape_margin import exact_decision,shape_margin


def direct(w,O,targets=None,extra=None):
    """Independent floating-point LP in original coordinates, with centering."""
    m=len(w)
    eye=np.eye(m+1)
    a=[]
    b=[]
    for i,j in permutations(range(m),2):
        a.append(eye[i]-eye[j])
        b.append(float(w[i][j]))
    for i,j in O:
        t=1 if targets is None else float(targets[i,j])
        a.append(eye[i]-eye[j]+t*eye[-1])
        b.append(0)
    if extra is not None:
        i,j,z=extra
        a.extend([eye[i]-eye[j],eye[j]-eye[i]])
        b.extend([float(z)]*2)
    ans=linprog(-eye[-1],A_ub=a,b_ub=b,A_eq=[sum(eye[:-1])],b_eq=[0],
                bounds=(None,None),method="highs")
    if not ans.success:
        raise ArithmeticError(ans.message)
    return -ans.fun


def brute(w,O,targets):
    """Enumerate simple cycles of the complete comparison graph."""
    return min(sum(w[j][k] for (_,j),(k,_) in zip(c,c[1:]+c[:1]))/
               sum(targets[e] for e in c)
               for size in range(1,len(O)+1) for c in permutations(O,size))


def raw_system(m,family,targets=None):
    return [[(tuple(x/(1 if targets is None else targets[i,j])
                    for x in pair_row(m,j,i)),0) for i,j in O] for O in family]


def cycles_by_enumeration(h,O,weights):
    # Closed comparison lists in the quotient, tested without reachability.
    return max((max(weights[e] for e in c)
                for size in range(1,len(O)+1) for c in permutations(O,size)
                if all(h[j]==h[k] for (_,j),(k,_) in zip(c,c[1:]+c[:1]))),
               default=F(0))


class ComparisonGraph(TestCase):
    def test_nonlocal_cap_and_certificates(self):
        for eps in (F(1,3),F(1,32),F(1,10**70)):
            q=((0,),(eps,),(1,))
            d,w=metrics(q,1,F(1,8))
            for O,cap in [(((0,2),(2,1)),eps/2),(((0,2),(1,2)),1-eps)]:
                p=analyze(d,w,[O])
                self.assertEqual(p.cap.value,cap)
                self.assertEqual(p.shortened.value,min(cap,F(1,8)))
                self.assertEqual(graph_margin(q,[O],1,local=F(1,8)).omega,
                                 min(cap,F(1,8)))
                cycle=p.cap.cycle
                self.assertEqual(sum(d[j][k] for (_,j),(k,_) in zip(cycle,cycle[1:]+cycle[:1])),
                                 cap*len(cycle))
                self.assertEqual(sum(p.cap.potential),0)

    def test_all_small_dags_and_cyclic_connector_witness(self):
        count=0
        for m in (2,3,4):
            edges=list(combinations(range(m),2))
            orders=set()
            for p in permutations(range(m)):
                for mask in range(1,1<<len(edges)):
                    orders.add(tuple(sorted((p[i],p[j]) for r,(i,j) in enumerate(edges)
                                            if mask>>r&1)))
            for idx,O in enumerate(sorted(orders)):
                h=[(i*i+idx*i)%5 for i in range(m)]
                w=[[F(abs(x-y),7) for y in h] for x in h]
                weights={e:F(1) for e in O}
                c=capacity(w,[O])
                self.assertEqual(c.value,brute(w,O,weights))
                self.assertEqual(c.value>0,contractions(h,[O]).equal_scores)
                count+=1
        self.assertEqual(count,2+24+542)

    def test_independent_lp_and_rank_deficiency(self):
        rng=Random(832)
        for m in range(2,8):
            for run in range(6):
                q=[(i,rng.randrange(7)) for i in range(m)]
                h=[rng.randrange(4) for _ in range(m)]
                widths=[F(rng.randrange(8),4) for _ in range(len(set(h))-1)]
                d,w=metrics(q,2,0 if run%3==0 else F(1,3),h,widths)
                perm=rng.sample(range(m),m)
                O=[e for e in combinations(perm,2) if rng.random()<.42] or [tuple(perm[:2])]
                targets={e:F(rng.randrange(1,8),rng.randrange(1,5)) for e in O} if run%2 else None
                p=analyze(d,w,[O],targets=targets)
                self.assertAlmostEqual(float(p.cap.value),direct(d,O,targets),places=7)
                self.assertAlmostEqual(float(p.simultaneous.value),direct(w,O,targets),places=7)
                self.assertAlmostEqual(float(p.shortened.value),
                    max(direct(d,O,targets,(i,j,w[i][j])) for i,j in O),places=7)

    def test_shortening_can_cost_the_full_factor(self):
        for n in range(2,10):
            q=[(F(i,n),) for i in range(n+1)]
            d,_=metrics(q,1,1)
            eps=F(1,n+1)
            w=[[eps*a for a in row] for row in d]
            O=[(i,i+1) for i in range(n)]+[(0,n)]
            p=analyze(d,w,[O])
            self.assertEqual((p.cap.value,p.widest,p.shortened.value),(F(1,n),eps,eps/n))

    def test_shared_steps_and_one_tie(self):
        q=[(i,) for i in range(4)]
        levels=[1,0,1,2]
        widths=[F(1,4),F(1,2)]
        a=((0,1),(1,2),(1,3))
        b=((1,0),(1,2),(1,3))
        c=((0,1),(2,1),(3,1))
        options=dict(local=F(1,8),levels=levels,widths=widths)
        d,w=metrics(q,1,**options)
        for family in ([a],[a,b],[b,c],[a,b,c]):
            fast=graph_margin(q,family,1,**options)
            full=shape_margin(q,raw_system(4,family),1,**options)
            self.assertEqual(fast.omega,full.omega)
            self.assertTrue(any(fast.v[i]==fast.v[j] for i,j in a))
            self.assertEqual(fast.programs,3*len(family))
            p=analyze(d,w,family)
            self.assertLessEqual(fast.omega,p.shortened.value)
            self.assertLessEqual(p.shortened.value,3*fast.omega)

    def test_unequal_path_targets_and_rescaling(self):
        O=((0,1),(1,2),(0,2))
        q=((0,),(1,),(2,))
        d,w=metrics(q,1,F(1,3))
        for s in (1,F(1,17),10**20):
            a={(0,1):s,(1,2):s,(0,2):F(s,10**50)}
            p=analyze(d,w,[O],targets=a)
            self.assertEqual(p.shortened.value*s,F(1,3))
            self.assertEqual(p.simultaneous.value*s,F(1,6))
            r=demands([0,1,2],O,a)
            self.assertEqual(r.paths,((0,1,s),(0,2,2*s),(1,2,s)))
            self.assertEqual((r.largest,r.zero_cycle,r.equal_cycle),(s,s,0))
            fast=graph_margin(q,[O],1,targets=a,local=F(1,3))
            full=shape_margin(q,raw_system(3,[O],a),1,local=F(1,3))
            self.assertEqual(fast.omega,full.omega)
            self.assertEqual(s*fast.omega,F(1,3))
        p=capacity(d,[O],targets={e:F(7) for e in O})
        self.assertEqual(p.value,F(1,7))

    def test_cycle_thresholds_and_paths(self):
        rng=Random(383)
        for m in (3,4,5,6):
            for run in range(18):
                h=[rng.randrange(4) for i in range(m)]
                p=rng.sample(range(m),m)
                edges=list(combinations(p,2))
                O=rng.sample(edges,min(len(edges),rng.randrange(1,6)))
                a={e:F(rng.randrange(1,11),13) for e in O}
                w=[[F(abs(x-y),3) for y in h] for x in h]
                self.assertEqual(capacity(w,[O],targets=a).value,brute(w,O,a))
                r=demands(h,O,a)
                self.assertEqual(r.zero_cycle,cycles_by_enumeration([x>0 for x in h],O,a))
                self.assertEqual(r.equal_cycle,cycles_by_enumeration(h,O,a))
                self.assertLessEqual(r.equal_cycle,r.zero_cycle)
                self.assertLessEqual(r.zero_cycle,r.largest)
                for i,j,value in r.paths:
                    paths=(c for k in range(1,len(O)+1) for c in permutations(O,k)
                           if c[0][0]==i and c[-1][1]==j and
                           all(b==v for (u,b),(v,z) in zip(c,c[1:])))
                    self.assertEqual(value,max(sum(a[e] for e in c) for c in paths))

    def test_arbitrary_radial_stars(self):
        for k in (1,2,3,5,12,32,50):
            h=[0]+[i for i in range(1,k+1) for _ in range(2)]
            pos=[(0,i) for i in range(1,2*k+1)]
            neg=[(i,0) for _,i in pos]
            by_radius=[neg[i] if (i//2)%2 else v for i,v in enumerate(pos)]
            split=[*pos[:-1],neg[-1]]
            for O,z,y in ((pos,True,True),(neg,True,True),
                          (by_radius,k==1,True),(split,False,False)):
                q=contractions(h,[O])
                self.assertEqual((q.zero_positive,q.equal_scores),(z,y))
                self.assertEqual(q.crossed,tuple((i,i+1) for i in range(k)))
                r=demands(h,O)
                self.assertEqual((r.zero_cycle,r.equal_cycle),(int(not z),int(not y)))
            q=contractions(h,[split,neg])
            self.assertTrue(q.zero_positive and q.equal_scores)

    def test_partial_activity_and_isolated_sites(self):
        h=(0,1,2,3,4)
        self.assertEqual(contractions(h,[[(1,3)]]).crossed,((1,2),(2,3)))
        self.assertEqual(contractions(h,[[(1,3)]]),contractions(h,[[(3,1)]]))
        O=[(0,1),(2,3)]
        h=(1,2,2,1)
        self.assertFalse(contractions(h,[O]).equal_scores)
        a={(0,1):F(1,10**9),(2,3):F(1,100)}
        self.assertEqual(demands(h,O,a).equal_cycle,F(1,100))

    def test_exact_region_containment_and_ties(self):
        q=(-1,0,1)
        U=((1,0),(1,2))
        peak=((0,1),(2,1))
        both=[U,peak]
        generic=turns(q)+turns(q,inverted=True)
        eps=F(1,10**70)
        for lo,hi in [(eps,1),(0,1),(-1,1),(-1,-eps),(eps,0)]:
            rows=tuple((pair_row(3,i,j),t) for i,j,t in
                       ((0,1,hi),(1,0,-lo),(2,1,hi),(1,2,-lo)))
            region=Region(rows,(0,1,1))
            g=graph_decision(region,both)
            self.assertEqual(g.report,exact_decision(region,generic).report)
            self.assertEqual(g.report,lo<=hi and (lo>0 or hi<0))
            self.assertLessEqual(g.programs,3)
            if lo>hi:
                self.assertIsNone(g.point)
            elif not g.report:
                a,b,c=g.counterexample
                self.assertLessEqual((a-b)*(c-b),0)

    def test_invalid_graph_or_weights(self):
        w=((0,1,1),(1,0,1),(1,1,0))
        for bad in ([],[[]],[[(0,0)]],[[(True,1)]],[[(0,1),(1,0)]],
                    [[(0,1)],[(0,2)]],[[(0,1),(1,2),(2,0)]],[[(0,3)]],[[(-1,1)]]):
            with self.assertRaises(ValueError):
                capacity(w,bad)
        for d in ([[0,1],[2,0]],[[0,1,3],[1,0,1],[3,1,0]],[[0,-1],[-1,0]],
                  [[0,1]],[[1,2],[2,0]]):
            with self.assertRaises(ValueError):
                capacity(d,[[(0,1)]])
        for a in ({},{(0,1):0},{(0,1):1,(1,0):1},{(0,1):True},
                  {(0,True):1},{(0,2):1},(1,)):
            with self.assertRaises((ValueError,TypeError)):
                capacity(w,[[(0,1)]],targets=a)
        with self.assertRaises(ValueError):
            graph_margin([(0,),(1,)], [[(0,1)],[(1,0)]],1,local=1,max_programs=1)
        with self.assertRaises(ValueError):
            metrics(((0,),(0,)),1,1)
        with self.assertRaises(ValueError):
            metrics(((0,),(1,)),1,1,(0,1),())
        with self.assertRaises(ValueError):
            demands((0,-1),[(0,1)])
