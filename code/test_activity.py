"""Checks of active level gaps, projected sites and the closure condition."""
from fractions import Fraction as F
from itertools import combinations, product
from unittest import TestCase
from activity import fixed_shape
from shape_margin import _gamma
from shapes import pair_row, turns


class FixedShapes(TestCase):
    def test_redundant_row_and_permutation(self):
        A=[(pair_row(3,2,1),0),(pair_row(3,1,0),-F(1,2))]
        q=[(s,)*3 for s in (0,F(1,4),F(1,2))]
        for branch in (A,A[:1]):
            r=fixed_shape(q,[branch],1,levels=[0,F(1,4),F(1,2)])
            self.assertTrue(r.closure_holds)
            self.assertEqual([s.active for s in r.shifts],[False,True])
            self.assertEqual(r.shifts[-1].comparison.omega,F(1,4))
        perm=[2,0,1]
        r=fixed_shape([q[i] for i in perm],[[([a[i] for i in perm],b) for a,b in A]],
                      1,levels=[q[i][0] for i in perm])
        self.assertEqual([s.active for s in r.shifts],[False,True])

    def test_projected_sites_and_orientation(self):
        s=(-1,0,1)
        q=[(x,)*2 for x in s]
        for inverse in (False,True):
            family=turns(s,eta=F(1,2),inverted=inverse)
            r=fixed_shape(q,family,1,sites=[(1,),(0,),(1,)])
            self.assertTrue(r.closure_holds)
            self.assertEqual([t.indices for t in r.shifts],[(1,),(0,2)])
            for t in r.shifts:
                self.assertTrue(t.active)
                self.assertEqual(t.comparison.omega,F(1,2))
                self.assertLessEqual(_gamma(family,t.comparison.v),0)
                self.assertEqual(_gamma(family,t.comparison.u),F(1,2))
        b=[[(pair_row(3,0,2),0)]]
        r=fixed_shape(q,b,1,sites=[(1,),(0,),(1,)])
        self.assertFalse(any(s.active for s in r.shifts))
        self.assertFalse(fixed_shape(q,b,1,sites=[(5,)]*3).shifts)

    def test_null_can_have_no_interior_of_its_own(self):
        q=[(0,),(1,)]
        B=[[(pair_row(2,0,1),0)],[(pair_row(2,1,0),0)]]
        r=fixed_shape(q,B,1,levels=[0,1])
        self.assertTrue(r.closure_holds)
        self.assertEqual(r.shifts[0].comparison.v,(0,0))
        self.assertTrue(r.shifts[0].active)
        r=fixed_shape(q,[[(pair_row(2,1,0),-1)]],1,levels=[0,F(1,3)])
        self.assertFalse(r.closure_holds)
        self.assertEqual(r.obstruction,(F(1,2),-F(1,2)))
        self.assertTrue(r.shifts[0].active)

    def test_boundary_piece_covered_only_by_union(self):
        # x and y vary independently on [-1,1]. Failure includes x=-1
        # and the two sets {x<=0, y<=-a} and {x<=0, y>=a}.
        x=pair_row(3,1,0)
        y=pair_row(3,2,1)
        ny=pair_row(3,1,2)
        for a in (0,F(1,2**70),F(1,4)):
            family=[[(x,-1),(x,0)],[(x,-1),(y,-a),(ny,-a)]]
            r=fixed_shape([(0,),(1,),(2,)],family,1,levels=(0,1,2))
            self.assertEqual(r.closure_holds,a==0)
            self.assertEqual([s.active for s in r.shifts],[True,a>0])
            if a:
                u=r.obstruction
                self.assertEqual(u[1]-u[0],-1)
                self.assertLess(abs(u[2]-u[1]),a)

    def test_two_query_sweep_with_ties(self):
        # Compare against interval cells and endpoints, without an LP.
        q=[(0,),(1,)]
        levels=(0,1)
        cuts=[F(i,2) for i in range(-2,3)]
        sample=[F(i,4) for i in range(-4,5)]
        slopes=[pair_row(2,0,1),pair_row(2,1,0)]
        options=list(product(slopes,cuts))
        tried=0
        for r,s in combinations(options,2):
            for family in ([[r,s]],[[r],[s]]):
                passes=[_gamma(family,(0,x))>0 for x in sample]
                if all(passes) or not any(passes):
                    with self.assertRaises(ValueError):
                        fixed_shape(q,family,1,levels=levels)
                else:
                    covered=(passes[0] or not passes[1]) and (passes[-1] or not passes[-2])
                    result=fixed_shape(q,family,1,levels=levels)
                    self.assertEqual(result.closure_holds,covered)
                    self.assertTrue(result.shifts[0].active)
                    if not covered:
                        self.assertEqual(abs(result.obstruction[0]-result.obstruction[1]),1)
                tried+=1
        self.assertEqual(tried,90)

    def test_pointwise_closure_but_no_uniform_slack(self):
        # One target inequality at the two endpoints of Appendix B.6.
        import shape_margin as joint
        s=F(1,4)
        B=[[(pair_row(2,1,0),-1)]]
        for a in (F(0),F(1,4),F(1,2**70)):
            q=[(-a,0),(1,s)]
            r=fixed_shape(q,B,1,levels=(F(1,2),F(1,2)+s/2))
            self.assertEqual(r.closure_holds,a>0)
            self.assertTrue(r.shifts[0].active)
            body=joint.shape_margin(q,B,1,local=a,
                                    levels=(F(1,2),F(1,2)+s/2),widths=(s/2,))
            self.assertEqual(body.omega,s/2+a)
            points=[q[0],(F(1,3),s),(F(2,3),0),q[1]]
            for left,right in zip(points,points[1:]):
                self.assertGreaterEqual(right[0]-left[0],abs(right[1]-left[1]))

    def test_cap_also_counts_previously_hit_branches(self):
        # A six-member intermediate family becomes smaller again.
        a=[((-1,1),F(i,5)) for i in range(5)]
        edges=((2,4),(3,4),(0,1),(2,3),(1,3),(1,2))
        branches=[(a[i],a[j]) for i,j in edges]
        with self.assertRaisesRegex(ValueError,"null enumeration cap"):
            fixed_shape([(0,),(1,)],branches,1,levels=(0,0),max_programs=5)
        result=fixed_shape([(0,),(1,)],branches,1,levels=(0,0),max_programs=100)
        self.assertEqual(result.programs,5)

    def test_guards(self):
        q=[(0,),(1,)]
        B=[[(pair_row(2,1,0),0)]]
        for opts in ({},{"levels":[1,2],"sites":q},{"levels":[0]},
                     {"sites":[(0,),()]},{"levels":[0,1],"max_programs":1},
                     {"levels":[0,1],"max_programs":2}):
            with self.assertRaises(ValueError):
                fixed_shape(q,B,1,**opts)
