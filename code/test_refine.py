"""Compare the reduced crossing constraints with all-site rational LPs."""
from fractions import Fraction as F
from itertools import combinations,permutations,product
from unittest import TestCase

from activity import fixed_shape
from refine import refine,fold_activity,folded_example
from shape_margin import _center,_gamma
from shapes import pair_row,turns


class FoldChecks(TestCase):
    def cross(self,s,curve,family,L):
        reduced=fold_activity(s,curve,family,L)
        a=reduced.refined
        b=fixed_shape([(x,) for x in a.grid],a.lift(family),L,levels=a.levels)
        self.assertEqual(tuple(s),tuple(a.grid[i] for i in a.original))
        self.assertEqual([t.gap for t in reduced.shifts],[g.label for g in b.shifts])
        self.assertEqual([t.omega for t in reduced.shifts],[g.comparison.omega for g in b.shifts])
        for r in reduced.shifts:
            if not r.active:
                self.assertEqual((r.omega,r.u,r.v,r.step),(0,None,None,0))
                continue
            self.assertGreater(abs(r.step),0)
            self.assertEqual(sum(r.u),0)
            self.assertEqual(sum(r.v),0)
            self.assertEqual(_center([r.step*int(y>=r.gap[1]) for y in a.levels]),
                             tuple(x-y for x,y in zip(r.u,r.v,strict=True)))
            self.assertEqual(_gamma(family,[r.u[i] for i in a.original]),r.omega)
            self.assertLessEqual(_gamma(family,[r.v[i] for i in a.original]),0)
            for z in (r.u,r.v):
                for i,j in combinations(range(len(z)),2):
                    self.assertLessEqual(abs(z[i]-z[j]),L*(a.grid[j]-a.grid[i]))
        return reduced

    def test_saturated_arms(self):
        s,curves,B=folded_example()
        left,right=[self.cross(s,c,B,1) for c in curves]
        self.assertEqual([len(v.refined.grid) for v in (left,right)],[13,7])
        self.assertEqual([g.omega for g in left.shifts],[F(1,6),0])
        self.assertEqual([g.step for g in left.shifts],[-F(1,6),0])
        self.assertEqual([g.omega for g in right.shifts],[0])
        # Equal endpoint levels alone would make the same prediction for both.
        ordinary=fixed_shape([(x,)*3 for x in s],B,1,levels=(1,0,1))
        self.assertFalse(ordinary.closure_holds)
        self.assertEqual(ordinary.shifts[0].comparison.omega,1)
        for c in curves:
            for inverted in (False,True):
                result=fold_activity(s,c,turns(s,inverted=inverted),1)
                self.assertTrue(all(g.active for g in result.shifts))

    def test_local_agreement_and_matching_pushforwards(self):
        s,curves,B=folded_example()
        A,D=map(dict,curves)
        for x in s:
            for j in (-1,0,1):
                t=x+F(j,12)
                self.assertEqual(A[t],D[t])
        for curve in curves:
            for height in (0,F(1,2)):
                mass=0
                for (x,u),(y,v) in zip(curve,curve[1:]):
                    self.assertEqual(abs(u-v),F(1,2))
                    if min(u,v)==height:
                        mass+=(y-x)/2
                self.assertEqual(mass,F(1,2))

    def test_clipping(self):
        # Both extremes are outside the range [1,2]. Their clipped
        # plateaux must not introduce spurious sites at the raw extrema.
        curve=[(-1,1),(-F(1,2),3),(F(1,2),0),(1,2)]
        a=refine([-1,1],curve)
        self.assertEqual(a.grid,(-1,-F(3,4),-F(1,6),F(1,6),F(3,4),1))
        self.assertEqual(a.levels,(1,2,2,1,1,2))
        b=refine([-1,0,1],[(-1,0),(-F(1,2),2),(0,0),(F(1,2),1),(1,0)])
        self.assertEqual(b.grid,(-1,0,1))
        self.assertFalse(b.gaps)
        c=refine([-1,-F(3,4),-F(1,4),1],[(-1,0),(0,2),(1,1)])
        self.assertEqual(c.levels,(0,F(1,2),1,F(3,2),F(3,2),1))
        self.assertEqual(c.grid,(-1,-F(3,4),-F(1,2),-F(1,4),F(1,2),1))

    def test_ties_arbitrary_heights_and_unions(self):
        s=(-1,0,1)
        end=pair_row(3,0,2)
        I=pair_row(3,1,0)
        J=pair_row(3,2,1)
        cases=0
        for z in product(range(2),repeat=3):
            # Half-step knots between the three original sites.
            for a,b in product((0,1,2),repeat=2):
                curve=list(zip((-1,-F(1,2),0,F(1,2),1),(z[0],a,z[1],b,z[2])))
                for B in ([[ (I,F(1,3)),(J,-1) ]],
                          [[(I,0),(J,-1)],[(end,F(1,4))]]):
                    self.cross(s,curve,B,1)
                    cases+=1
        self.assertEqual(cases,144)

    def test_both_sides_of_a_fold(self):
        # Each original grid has two gaps. Four separate claims exclude one
        # vertex each. At that null all interpolated slopes are forced.
        # An independent rule then gives the exact one-gap optimum:
        # orient every jump against its local saturated sign. If consistent,
        # the first subedge to reach the opposite slope sets the step.
        s=(-1,0,1)
        grid=(-1,-F(1,2),0,F(1,2),1)
        checked=active=0
        for z in permutations(range(3)):
            for a,b in product(range(3),repeat=2):
                curve=list(zip(grid,(z[0],a,z[1],b,z[2])))
                for signs in product((-1,1),repeat=2):
                    family=[[([e*v for v in pair_row(3,i,i+1)],-1)] for i,e in enumerate(signs)]
                    out=self.cross(s,curve,family,1)
                    r=out.refined
                    self.assertEqual(len(out.shifts),2)
                    for shift in out.shifts:
                        bounds=[]
                        for j in range(len(r.grid)-1):
                            y,v=r.levels[j:j+2]
                            if sorted((y,v))==list(shift.gap):
                                orient=signs[int(r.grid[j]>=0)]
                                bounds.append(2*(r.grid[j+1]-r.grid[j])*(y-v)*orient)
                        self.assertTrue(bounds)
                        expected=min(map(abs,bounds)) if min(bounds)*max(bounds)>0 else 0
                        self.assertEqual(shift.omega,expected)
                        if expected:
                            self.assertGreater(shift.step*bounds[0],0)
                        checked+=1
                        active+=int(shift.active)
        self.assertEqual(checked,432)
        # Per cut isolate the middle (two permutations, nine knot
        # choices, two compatible signs) or an endpoint (four permutations,
        # six choices avoiding an excursion on the other edge, four signs).
        self.assertEqual(active,2*(2*9*2+4*6*4))

    def test_many_crossings_leave_a_small_step(self):
        for k in (1,7,101):
            curve=[(F(i,k),i%2) for i in range(k+1)]
            a=fold_activity((0,1),curve,[[((-1,1),0)]],1)
            r,=a.shifts
            self.assertEqual(r.step,F(2,k+1))
            self.assertEqual(r.omega,r.step)
            self.assertEqual(a.programs,4)

    def test_arbitrary_knot_abscissae(self):
        b=F(1,3)+F(1,2**62)
        curve=[(0,0),(F(1,3),1),(b,F(2,3)),(1,1)]
        a=self.cross((0,1),curve,[[((-1,1),-1)]],1)
        self.assertEqual([v.active for v in a.shifts],[True,False])
        self.assertIn(b,a.refined.grid)

    def test_guards(self):
        s,graphs,B=folded_example()
        for grid,curve in [([],graphs[0]),((0,1,1),graphs[1]),((-2,0),graphs[0]),
                           (s,[(0,0),(1,1)]),(s,[(-1,-1),(1,2)]),(s,[(-1,0),(-1,1)])]:
            with self.assertRaises(ValueError):
                refine(grid,curve)
        for kwargs in (dict(L=0),dict(L=1,max_programs=1),dict(L=1,max_programs=True)):
            with self.assertRaises(ValueError):
                fold_activity(s,graphs[0],B,**kwargs)
        for cut in (-2,1):
            with self.assertRaises(ValueError):
                fold_activity((0,1),[(0,0),(1,1)],[[((-1,1),cut)]],1)
