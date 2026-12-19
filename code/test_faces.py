"""Fixed-pool tests of the face-specific simultaneous procedure."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations, permutations, product
from random import Random
import unittest

from faces import _faces, _metric, _forced, _closure, FaceRegion, Piece, prepare_faces
from shapes import turns
from shape_margin import _bounded_lp


def is_retained(reg,v):
    eq=frozenset((i,j) for i,j in permutations(range(len(v)),2)
                 if v[i]-v[j]==reg.distances[i][j])
    return any(p.tight==eq and all(v[i]-v[j]<=p.bounds[i][j]
                    for i,j in permutations(range(len(v)),2)) for p in reg.pieces)


class FaceChecks(unittest.TestCase):
    def test_grid_count_and_closure(self):
        for k in range(1,6):
            d=_metric([(F(i),) for i in range(k+1)],F(1))
            faces=set(_faces(d,300))
            direct=set()
            for step in product((-1,0,1),repeat=k):
                v=[sum(step[:j]) for j in range(k+1)]
                direct.add(frozenset((i,j) for i,j in permutations(range(k+1),2)
                                     if v[i]-v[j]==abs(i-j)))
            self.assertEqual(faces,direct)
            self.assertEqual(len(faces),3**k)
        d=_metric([(0,0),(1,0),(0,1)],F(1))
        self.assertEqual(len(_faces(d,13)),13)
        self.assertIsNone(_closure(d,((0,1),(1,0))))
        B=_closure(d,(),[(0,1,1),(1,2,0)])
        self.assertEqual(_forced(d,B),frozenset({(0,1),(0,2)}))
        self.assertIsNone(_closure(d,(),[(0,1,1),(1,2,F(1,100))]))

    def test_verified_duals(self):
        rows=[((1,2),F(5)),((3,1),F(7)),((-1,0),F(-1))]
        a,x,dual=_bounded_lp(rows,(1,1),with_dual=True)
        self.assertEqual(a,F(17,5))
        self.assertEqual(sum(x),a)
        self.assertEqual(sum(row[1]*p for row,p in zip(rows,dual)),a)
        self.assertTrue(all(p>=0 for p in dual))
        self.assertIsNone(_bounded_lp([((1,),-1)],(1,),with_dual=True))

    def test_directed_price_and_saturation(self):
        s=F(1,4)
        Q=[(0,0),(1,s)]
        X=[Q[0],(F(1,3),s),(F(2,3),0),Q[-1]]
        Z=[(1+F(x[1]))/2 for x in X]
        sign=[[((-1,1),-1)]]
        for b in range(1,5):
            for sigma in (F(1,1024),F(1,8)):
                d=prepare_faces(X,Z,Q,b,sigma)
                p=dict(d.indexed)[frozenset({(0,1)})][1]
                self.assertEqual((p.i,p.j),(1,0))
                if sigma<=F(1,32):
                    # D equals 4*sigma/sqrt(b) by the two-bracket formula.
                    self.assertLessEqual(b*p.width_lower**2,16*sigma**2)
                    self.assertGreaterEqual(b*p.width_upper**2,16*sigma**2)
                for face,dirs in d.indexed:
                    for a in dirs:
                        self.assertLessEqual(a.width_upper,2*a.width_lower)
                        self.assertGreaterEqual(a.width_lower,0)
                        self.assertEqual(sum(a.weights),0)
                        self.assertGreaterEqual(a.bias_high,a.bias_low)
                if b==4 and sigma==F(1,1024):
                    self.assertEqual(p.weights,(-1,-1,1,1))
                    allface=dict(d.indexed)[frozenset()][1]
                    self.assertEqual(allface.bias_low,-F(1,8))
                    # At slack 1/16 the global comparison still allows a tie.
                    y={i:-F(15,16)*X[i][0] for i in range(4)}
                    glob=sum(y[i]*w for i,w in enumerate(allface.weights))+allface.bias_low
                    self.assertLessEqual(glob,-1)
                    self.assertTrue(d.draw().region(y).report(sign))
                    y0={i:-F(X[i][0]) for i in range(4)}
                    reg=d.draw().region(y0)
                    self.assertFalse(reg.report(sign))
                    self.assertTrue(is_retained(reg,(0,-1)))

    def test_four_vs_three_labels(self):
        h,s=F(1,16),F(1,4)
        x=[(0,0),(F(1,3),s),(F(2,3),0),(1,s)]
        z=[(1+F(xi[1]))/2 for xi in x]
        model=prepare_faces(x,z,[x[0],x[-1]],4,F(1,1024))
        plan=model.draw()
        full=(1,0,0,-1)
        sat=(-1,-1,1,1)
        observed=[a.weights for _,ds in model.indexed for a in ds]
        self.assertEqual(len(observed),6)
        self.assertCountEqual(observed,[(0,)*4]*2+[full,tuple(-v for v in full),
                                                  sat,tuple(-v for v in sat)])
        from boundary import _ceiling_root
        self.assertEqual(_ceiling_root(F(240,1024**2)),F(31,2048))
        self.assertGreater(h,2*F(31,2048))
        self.assertEqual(1-F(2,60),F(29,30))
        self.assertEqual(1-F(9,40),F(31,40))
        mu=[-xi[0] for xi in x]
        A=(0,h,h,h)
        B=(0,0,0,h)
        rows=((A,(-h,-h)),(B,(0,-h)),(A,(0,-h)),(B,(0,0)))
        rivals=[]
        for i,(R,g) in enumerate(rows):
            f=[v+r for v,r in zip(mu,R)]
            self.assertEqual(1+f[-1]-f[0],h)
            for j,l in combinations(range(4),2):
                self.assertLessEqual(abs(f[j]-f[l]),max(abs(a-b) for a,b in zip(x[j],x[l])))
            self.assertLessEqual(abs(g[1]-g[0]),s/2)
            alt=[v+g[j%2] for j,v in enumerate(f)]
            self.assertEqual([j for j in range(4) if alt[j]!=mu[j]],[i])
            rivals.append(alt)
            self.assertTrue(plan.region(dict(enumerate(alt))).report([[((-1,1),-1)]]))
        for k in range(4):
            for transcript in permutations(range(4),k):
                indistinguishable=[i for i,r in enumerate(rivals)
                          if all(r[j]==mu[j] for j in transcript)]
                self.assertEqual(len(indistinguishable),4-k)

    def test_both_signs_on_one_region(self):
        q=[(-1,),(0,),(1,)]
        plan=prepare_faces(q,[0]*3,q,3,F(1,256)).draw()
        U,P=[turns((-1,0,1),inverted=bool(j)) for j in (0,1)]
        for sign in (-1,0,1):
            e=F(sign,2)
            reg=plan.region({0:e,1:0,2:e})
            self.assertTrue(is_retained(reg,(e,0,e)))
            self.assertEqual((reg.report(U),reg.report(P)),(sign==1,sign==-1))
            self.assertEqual(reg.report([*U,*P]),bool(sign))
            if sign:
                self.assertFalse(reg.report(turns((-1,0,1),eta=F(1,2),inverted=sign<0)))
        reg=plan.region({0:12,1:-10,2:14})
        self.assertEqual(reg.pieces,())
        self.assertFalse(reg.report([*U,*P]))

    def test_relative_interiors_matter(self):
        d=_metric([(0,),(1,)],F(1))
        part=Piece(frozenset(),d)
        reg=FaceRegion(d,(part,),F(1,10))
        # The only null is the excluded left endpoint.
        self.assertTrue(reg.report([[((-1,1),-1)]]))
        near=F(1,2**100)
        v=reg.counterexample([[((-1,1),-1+near)]])
        self.assertLessEqual(v[1]-v[0],-1+near)
        self.assertGreater(v[1]-v[0],-1)
        self.assertEqual(sum(v),0)

    def test_all_slope_patterns_with_free_offset(self):
        # Duplicate source locations with different proxy values.
        q=[(-1,),(0,),(1,)]
        x=[*q,q[0]]
        z=[(0,0),(1,0),(0,1),(1,1)]
        plan=prepare_faces(x,z,q,4,F(1,64)).draw()
        for a,c,g in product((-1,F(-1,3),0,1),(-1,0,1),(-1,0,1)):
            v=[-a,0,c]
            y={i:10**42+v[i%3]+g*z[i][1] for i in range(4)}
            self.assertTrue(is_retained(plan.region(y),v))

    def test_purchase_randomization_and_noise(self):
        # Independent exhaustive calculation. For 2 draws all ordered pairs
        # and every Rademacher noise vector have the specified exact mass.
        q=[(0,),(1,)]
        x=[*q,q[0]]
        z=[0]*3
        sigma=F(1,32)
        design=prepare_faces(x,z,q,2,sigma)
        self.assertEqual(sum(design.probabilities),1)
        plan=design.draw(Random(1))
        self.assertLessEqual(len(plan.indices),2)
        self.assertEqual(plan,design.draw(Random(1)))
        mu=(F(3),F(7,2),F(3))
        for face,dirs in design.indexed:
            for d in dirs:
                w=d.weights
                expected=sum(v*y for v,y in zip(w,mu))
                total,error=F(0),F(0)
                p=design.probabilities
                for (i,j),eps in product(product(range(3),repeat=2),product((-1,1),repeat=3)):
                    prob=p[i]*p[j]/8
                    if prob:
                        y={a:mu[a]+sigma*eps[a] for a in {i,j}}
                        alt=replace(plan,pairs=((i,j),),indices=tuple(sorted(y)))
                        stat,bound=alt._estimate(y,w)
                        total+=prob*stat
                        error+=prob*(stat-expected)**2
                        if i==j:
                            self.assertEqual(stat,0)
                            self.assertEqual(len(alt.indices),1)
                self.assertEqual(total,expected)
                self.assertLessEqual(error,bound)

    def test_unobserved_queries_and_constant_archive(self):
        q=[(-1,),(0,),(1,)]
        design=prepare_faces([(0,),(0,)],[0,0],q,2,F(1,32))
        reg=design.draw().region({0:42,1:42})
        self.assertEqual(len(reg.pieces),9)
        for a,b in product((-1,0,1),repeat=2):
            self.assertTrue(is_retained(reg,(-a,0,b)))
        for reverse in (True,False):
            self.assertFalse(reg.report(turns((-1,0,1),inverted=reverse)))

    def test_cut_is_needed(self):
        q=[(0,),(1,)]
        sigma=F(1,321)
        with self.assertRaisesRegex(ArithmeticError,"max_cuts"):
            prepare_faces(q*4,[0]*8,q,5,sigma,max_cuts=1)
        design=prepare_faces(q*4,[0]*8,q,5,sigma)
        # In the full face, centering the two repeated residual levels
        # gives D = 2*sigma/sqrt(5). This is sharper than the box bound.
        for direction in dict(design.indexed)[frozenset()]:
            self.assertLessEqual(5*direction.width_lower**2,4*sigma**2)
            self.assertGreaterEqual(5*direction.width_upper**2,4*sigma**2)
            self.assertLess(direction.width_upper,2*sigma)
            self.assertLessEqual(direction.width_upper,2*direction.width_lower)

    def test_guards_and_one_label(self):
        q=[(0,),(1,)]
        plan=prepare_faces(q,[0,0],q,1,F(1,32)).draw()
        self.assertEqual(plan.indices,())
        reg=plan.region({})
        for x in (-1,0,1):
            self.assertTrue(is_retained(reg,(0,x)))
        with self.assertRaises(ValueError):
            prepare_faces(q,[0,0],q,2,1,max_faces=2)
        for b,t,z,grid in [(0,1,[0,0],q),(3,1,[0,0],q),(1,0,[0,0],q),
                           (2,1,[(0,),(0,1)],q),(1,1,[0,0],q[:1]*2)]:
            with self.assertRaises(ValueError):
                prepare_faces(q,z,grid,b,t)
        p=prepare_faces(q,[0,0],q,2,F(1,32)).draw()
        for labels in ({0:0},{0:0,1:1,2:2},{False:0,True:1},[0,1],{0:float("nan"),1:1}):
            with self.assertRaises(ValueError):
                p.region(labels)
        with self.assertRaises(ValueError):
            reg.report([[((-1,1),0)]],max_programs=1)


if __name__=="__main__":
    unittest.main()
