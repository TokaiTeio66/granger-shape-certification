"""Independent audits of the margin functional in Theorem 3."""
from fractions import Fraction as F
from itertools import combinations, product
from random import Random
from unittest import TestCase

import numpy as np
from scipy.optimize import linprog

from shape_margin import (_bounded_lp,_turn_failures,four_point,
                          shape_margin,turn_margin)
from shapes import pair_row,turns


def direct(Q,family,L,local,levels,widths):
    """Full enumeration with separate centered variables and local residuals.

    No hitting-set reduction, nonnegative change of variables, dictionary
    algorithm or entrywise elimination of local nuisance parameters.
    """
    m=len(Q)
    k=3*m+len(widths)+2
    eye=np.eye(k)
    U,V,E=eye[:m],eye[m:2*m],eye[2*m:3*m]
    cuts=sorted(set(levels))[:-1]
    Aeq=[U.sum(axis=0),V.sum(axis=0)]
    A,b=[],[]
    for i in range(m):
        step=sum((eye[3*m+j] for j,s in enumerate(cuts) if levels[i]>s),np.zeros(k))
        Aeq.append(U[i]-V[i]-E[i]-step-eye[-2])
    for i,j in combinations(range(m),2):
        d=max(abs(x-y) for x,y in zip(Q[i],Q[j]))
        for block,cap in ((U,L*d),(V,L*d),(E,min(d,local))):
            A.extend([block[i]-block[j],block[j]-block[i]])
            b.extend([float(cap)]*2)
    box=[(None,None)]*(3*m)+[(-float(w),float(w)) for w in widths]+[(None,None)]*2
    opt=None
    for branch in family:
        for fail in product(*family):
            A1=[eye[-1]-np.asarray(a,float)@U for a,t in branch]
            b1=[-float(t) for a,t in branch]
            A2=[np.asarray(a,float)@V for a,t in fail]
            b2=[float(t) for a,t in fail]
            trial=linprog(-eye[-1],A_ub=A+A1+A2,b_ub=b+b1+b2,
                          A_eq=Aeq,b_eq=[0.]*len(Aeq),bounds=box,method="highs")
            if trial.status==2:
                continue
            if not trial.success:
                raise ArithmeticError(trial.message)
            opt=max(opt or 0.,-trial.fun)
    return opt


class ShapeMargin(TestCase):
    def test_four_point_identity(self):
        for k in (2,3,4,8,16,99,10**14):
            t=F(1,k)
            ans,largest=four_point(t)
            self.assertEqual(ans.omega,(1+t*t)*t**6+t**5/2)
            self.assertEqual(largest,t**6+t**3/2)
            self.assertEqual((ans.programs,ans.infeasible),(3,0))
            self.assertEqual(sum(ans.u),0)
            self.assertEqual(sum(ans.v),0)

    def test_u_peak_and_infeasible_slopes(self):
        Q=(-1,0,1)
        for inv in (True,False):
            for eta in (0,F(1,4),F(63,64),1,2):
                s=turn_margin(Q,1,eta=eta,inverted=inv,local=F(1,16),
                              levels=(1,0,1),widths=(F(1,4),))
                self.assertEqual(s.omega,max(0,min(F(5,16),1-eta)))
                self.assertEqual(s.programs,2)
                self.assertEqual((s.infeasible,sum(s.v),sum(s.u)),(0,0,0))
            zero=turn_margin(Q,1,eta=F(1,2),inverted=inv,local=0)
            self.assertEqual(zero.omega,0)

    def test_turn_failures_including_ties(self):
        # With threshold one each edge has five possible weak/strict signs.
        for m in range(3,8):
            grid=tuple(range(m))
            for inv in (True,False):
                fails=tuple(_turn_failures(grid,1,inv))
                self.assertEqual(len(fails),max(2,2*m-5))
                checks=[[(a.index(1),a.index(-1),t) for a,t in block] for block in fails]
                for increments in product(range(-2,3),repeat=m-1):
                    slopes=tuple(-x if inv else x for x in increments)
                    ok=any(all(t<-1 for t in slopes[:k]) and all(t>1 for t in slopes[k:])
                           for k in range(1,m-1))
                    u=[0]
                    for dx in increments:
                        u.append(u[-1]+dx)
                    reject=any(all(u[i]-u[j]<=t for i,j,t in rows) for rows in checks)
                    self.assertNotEqual(ok,reject)

    def test_fast_and_full_enumeration(self):
        grid=(-1,F(-1,2),F(1,8),F(1,4),F(5,8))
        Q=[(s,)*3 for s in grid]
        for inv in (True,False):
            for m in (3,4,5):
                eta=F(1,3)
                options=dict(local=F(1,48),levels=(2,1,0,1,2)[:m],widths=(F(1,32),F(1,64)))
                fast=turn_margin(grid[:m],1,eta=eta,inverted=inv,**options)
                family=turns(grid[:m],eta,inv)
                full=shape_margin(Q[:m],family,1,**options)
                self.assertEqual(full.omega,fast.omega)
                self.assertEqual(fast.programs,(m-2)*max(2,2*m-5))
                self.assertAlmostEqual(float(fast.omega),direct(Q[:m],family,1,**options),places=9)

    def test_mixed_union_against_direct_lp(self):
        rng=Random(9437703)
        for m in (3,4,5):
            for k in range(6):
                Q=[(F(i,4),F(rng.randint(-5,5),5)) for i in range(m)]
                def row():
                    a=[rng.randint(-2,2) for _ in range(m-1)]
                    return (tuple([*a,-sum(a)]),F(rng.randint(-2,3),8))
                family=[[row(),row()] for _ in range(k%3+1)]
                levels=tuple((i+1)%3 for i in range(m))
                options=dict(local=F(1,6),levels=levels,widths=(F(1,9),F(1,8)))
                goal=direct(Q,family,1,**options)
                if goal is None:
                    with self.assertRaisesRegex(ValueError,"empty null"):
                        shape_margin(Q,family,1,**options)
                else:
                    got=shape_margin(Q,family,1,**options)
                    self.assertAlmostEqual(float(got.omega),goal,places=9)

    def test_shared_gap_cannot_be_replaced_by_pairwise_bounds(self):
        # d=1, N=b=64, delta=1/8. Use the exact truncation
        # r0 = max(64**(-1/3),64**(-1/2)) = 1/4.
        s=tuple(F(x,16) for x in (-5,-4,4,5))
        q=tuple((x,) for x in s)
        score=tuple(map(abs,s))
        a=(1,-1,1,-1)
        family=[[(a,0)]]
        prices=shape_margin(q,family,2,local=F(1,4),levels=score,widths=(F(1,16),))
        upper=tuple(tuple(min(abs(x-y),F(1,4))+abs(abs(x)-abs(y)) for y in s)
                    for x in s)
        pairs=shape_margin(q,family,2,pair_bounds=upper)
        self.assertEqual((prices.omega,pairs.omega),(F(1,8),F(1,4)))
        self.assertEqual(direct(q,family,2,F(1,4),score,(F(1,16),)),.125)
        for flips in (1,-1):
            for perm in ((0,2,3,1),(3,2,1,0),(1,3,0,2)):
                qs=tuple(q[i] for i in perm)
                v=tuple(score[i] for i in perm)
                fam=[[(tuple(flips*a[i] for i in perm),0)]]
                common=shape_margin(qs,fam,2,local=F(1,4),levels=v,widths=(F(1,16),))
                mat=[[upper[i][j] for j in perm] for i in perm]
                by_pair=shape_margin(qs,fam,2,pair_bounds=mat)
                self.assertEqual(common.omega,prices.omega)
                self.assertEqual(by_pair.omega,pairs.omega)

    def test_pair_body_with_shortest_path(self):
        Q=[(0,0),(1,0),(1,1)]
        D=((0,F(1,8),1),(F(1,8),0,F(1,16)),(1,F(1,16),0))
        a=pair_row(3,2,0)
        ans=shape_margin(Q,[[(a,0)]],1,pair_bounds=D)
        self.assertEqual(ans.omega,F(3,16))
        # A redundant row always holds. Choosing it to fail is infeasible.
        both=shape_margin(Q,[[(a,0),(a,-2)]],1,pair_bounds=D)
        self.assertEqual((both.omega,both.programs,both.infeasible),(F(3,16),2,1))

    def test_permutations_and_branch_repetitions(self):
        Q=[(1,),(2,),(0,)]
        a=pair_row(3,0,2)
        b=pair_row(3,1,0)
        options=dict(local=F(1,16),levels=[1,1,0],widths=(F(1,4),))
        family=[[(a,0)],[(b,0)]]
        got=shape_margin(Q,family,1,**options)
        self.assertEqual(got.omega,F(5,16))
        duplicate=shape_margin(Q,family*4,1,**options)
        self.assertEqual(duplicate,got)
        permuted=shape_margin(Q[::-1],[[(a[::-1],0)],[(b[::-1],0)]],1,
                              local=F(1,16),levels=[0,1,1],widths=(F(1,4),))
        self.assertEqual(got.omega,permuted.omega)

    def test_no_report_and_degenerate_cases(self):
        Q=[(-1,),(1,)]
        a=pair_row(2,1,0)
        for row in ((a,3),((0,0),1),((0,0),0)):
            self.assertFalse(shape_margin(Q,[[row]],1,local=1).omega)
        for row in ((a,-3),((0,0),-1)):
            with self.assertRaisesRegex(ValueError,"empty null"):
                shape_margin(Q,[[row]],1,local=1)
        got=shape_margin(Q,[[(a,0)],[(tuple(-x for x in a),0)]],1,local=F(1,8))
        self.assertEqual((got.omega,got.v),(F(1,8),(0,0)))

    def test_input_guards(self):
        Q=[(0,),(1,)]
        a=pair_row(2,0,1)
        for family in ([],[[]],[[((0,1),0)]],[[((1,-1,0),0)]]):
            with self.assertRaises(ValueError):
                shape_margin(Q,family,1,local=1)
        for options in ({},{"local":-1},{"local":0,"levels":(1,2)},
                        {"local":1,"widths":[1]},{"local":1,"max_programs":0},
                        {"pair_bounds":[[0,1],[2,0]]},{"pair_bounds":[[0,0],[0,-1]]},
                        {"local":0,"pair_bounds":[[0,1],[1,0]]}):
            with self.assertRaises(ValueError):
                shape_margin(Q,[[(a,0)]],1,**options)
        with self.assertRaisesRegex(ValueError,"cap exceeded"):
            turn_margin((0,1,2),1,local=1,max_programs=1)
        with self.assertRaisesRegex(ValueError,"cap exceeded"):
            shape_margin(Q,[[(a,0),(a,-1)]],1,local=1,max_programs=1)

    def test_lp_phase_one_and_degeneracy(self):
        self.assertIsNone(_bounded_lp([((0,),-1)],(1,)))
        self.assertIsNone(_bounded_lp([((1,),1),((-1,),-2)],(1,)))
        self.assertEqual(_bounded_lp([((1,),1),((-1,),-1)]*3,(-1,)),(-1,(1,)))
        with self.assertRaisesRegex(ValueError,"unbounded"):
            _bounded_lp([((-1,),-1)],(1,))
        # Degenerate tableau with many zero-ratio pivots.
        rows=[((F(1,2),F(-11,2),F(-5,2),9),0),
              ((F(1,2),F(-3,2),F(-1,2),1),0),((1,0,0,0),1)]
        self.assertEqual(_bounded_lp(rows,(10,-57,-9,-24))[0],1)

    def test_shape_price_and_post_purchase_decision(self):
        from design import fixed_claim
        from shape_margin import exact_decision,turn_decision,rate_body
        grid=[F(i,4) for i in range(-2,3)]
        Q=[(s,) for s in grid]
        rows=[pair_row(5,i,0) for i in range(1,5)]
        study=fixed_claim(Q,[0]*5,Q,rows,range(5),sigma=F(1,256))
        labels={i:abs(s)/2 for i,s in enumerate(grid)}
        region=study.simultaneous(labels,gamma=F(1,10)).region()
        ans=turn_decision(region,grid)
        self.assertTrue(ans.report)
        self.assertEqual(ans.programs,6)
        self.assertIsNone(ans.counterexample)
        self.assertFalse(turn_decision(region,grid,inverted=True).report)
        self.assertTrue(exact_decision(region,turns(grid)).report)
        body=rate_body(Q,2**30,2**16,F(1,8))
        self.assertEqual(body,dict(local=F(1,256),levels=tuple(map(abs,grid)),
                                   widths=(F(1,128),F(1,128))))
        self.assertEqual(turn_margin(grid,1,**body).omega,F(3,256))
        cover=exact_decision(region,[[((0,)*5,-1)]])
        self.assertTrue(cover.report)
        self.assertTrue(region.contains_only([[((0,)*5,-1)]]))
        self.assertFalse(region.contains_only([[((0,)*5,0)]]))

    def test_exact_ties_one_unit_apart_at_high_precision(self):
        from shapes import Region
        from shape_margin import exact_decision
        d=F(1,10**100)
        r=Region((((-1,1),2*d),((1,-1),-d)),(0,1))
        self.assertTrue(exact_decision(r,[[((-1,1),0)]]).report)
        fail=exact_decision(r,[[((-1,1),d)]])
        self.assertFalse(fail.report)
        p=fail.counterexample
        self.assertEqual(p[1]-p[0],d)
        empty=Region((*r.halfspaces,((-1,1),0)),(0,1))
        got=exact_decision(empty,[[((-1,1),0)]])
        self.assertEqual((got.report,got.point,got.counterexample),(False,None,None))

    def test_extreme_factor_and_direction(self):
        Q=[(-1,),(0,),(1,)]
        inc=[[(pair_row(3,i+1,i),0) for i in range(2)]]
        for r0 in (F(1,2),F(1,10**30)):
            opts=dict(local=r0,levels=(1,0,1),widths=(1,))
            self.assertEqual(shape_margin(Q,inc,1,**opts).omega,(1+r0)/2)
            self.assertEqual(turn_margin((-1,0,1),1,**opts).omega,1)

    def test_all_accepted_sign_lists(self):
        # All 15 nonempty tables for unequal, possibly coalescing spacings.
        for d in (F(1,4),F(1,64)):
            s=(-d,0,2*d)
            Q=[(x,) for x in s]
            forms=[pair_row(3,i+1,i) for i in range(2)]
            branches=[[(tuple(t*x for x in a),threshold)
                       for t,a,threshold in zip(seq,forms,(d/4,d/2))]
                      for seq in product((-1,1),repeat=2)]
            T=3*d/4
            local=F(1,64)
            D=max(min(d,local)+d/8,min(2*d,local)+d/4)
            for k in range(1,16):
                family=[b for i,b in enumerate(branches) if (k>>i)&1]
                got=shape_margin(Q,family,1,local=local,levels=(d,0,2*d),widths=(d/8,d/8))
                self.assertLessEqual(min(T/2,D),got.omega)
                self.assertLessEqual(got.omega,min(T,D))

    def test_irregular_discrete_curvature(self):
        from transport import exact_transport
        h=F(1,10**25)
        grid=(0,h,F(1,5),F(1,2))
        Q=[(s,) for s in grid]
        slopes=[tuple(x/(b-a) for x in pair_row(4,i+1,i))
                for i,(a,b) in enumerate(zip(grid,grid[1:]))]
        rows=[tuple(q-p for p,q in zip(l,r)) for l,r in zip(slopes,slopes[1:])]
        for local in (h/8,F(1,6)):
            D=max(exact_transport(Q,a,local) for a in rows)
            for signs in product((-1,1),repeat=2):
                family=[[(tuple(x*t for x in a),0) for a,t in zip(rows,signs)]]
                got=shape_margin(Q,family,1,local=local)
                self.assertLessEqual(D/3,got.omega)
                self.assertLessEqual(got.omega,D)
