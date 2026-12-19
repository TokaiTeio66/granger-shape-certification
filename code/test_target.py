"""Checks for unknown, paid target lags. All stochastic sums here are finite."""
from fractions import Fraction as F
from itertools import product,permutations
from random import Random
import unittest
import numpy as np

from target import _upper_root,_inv,_remove,_bins,example,prepare_target
from shapes import turns
from test_faces import is_retained


def setup(**options):
    x=[(1,),(0,),(-1,),(1,),(0,),(0,),(0,)]
    args=dict(X=x,Z=[0]*7,Q=[(-1,),(0,),(1,)],b=6,sigma=F(1,4096),
              order=1,pairs=[(1,6)],rows=[1,2,3],take=3,
              proxy_range=(-1,1),decay=F(1,2))
    return prepare_target(**{**args,**options})


class TargetChecks(unittest.TestCase):
    def test_root_and_inverse(self):
        for a in [F(0),F(1,49),F(14,5),F(1,10**80),F(10**90,23)]:
            b=_upper_root(a)
            self.assertGreaterEqual(b*b,a)
            self.assertTrue(b<F(1,10**18) or (b-F(1,10**18))**2<=a)
            self.assertIsInstance(b,F)
        self.assertIsNone(_inv(((F(1),F(2)),(F(2),F(4)))))
        self.assertEqual(_inv(((F(0),F(2)),(F(3),F(1)))),
                         ((-F(1,6),F(1,3)),(F(1,2),0)))

    def test_projection_and_bias(self):
        # Proxy groups of the endpoints are (-1,1), (0,1), (-1,0), (1,1).
        x=[(F(i,8),) for i in range(8)]
        z=[F(i,8) for i in (-3,6,2,5,-1,1,6,7)]
        pairs=[(2*i,2*i+1) for i in range(4)]
        basis,B=_bins(x,z,pairs,F(1,2),F(1),F(1))
        self.assertEqual(len(basis),2)
        for j in (-1,0,1):
            xj=[F(int(z[i]*2//1==j)-int(z[l]*2//1==j)) for i,l in pairs]
            self.assertFalse(any(_remove(xj,basis)))
        # Cycle on the first three differences, last pair inside a bin.
        v=list(map(F,(2,3,6,-7)))
        self.assertEqual(_remove(v,basis),(F(-7,3),F(7,3),F(7,3),-7))
        self.assertEqual(B,F(1+4+16+4,64))
        sites=sorted(set(z))
        for steps in product((-1,1),repeat=len(sites)-1):
            g={sites[0]:F(2*10**10)}
            for (i,j),s in zip(zip(sites,sites[1:]),steps,strict=True):
                g[j]=g[i]+s*(j-i)
            for u in (-1,1):
                m=[u*(x[i][0]-x[j][0])+g[z[i]]-g[z[j]] for i,j in pairs]
                self.assertLessEqual(sum(a*a for a in _remove(m,basis)),B)

    def test_score_second_moments(self):
        # Explicit expansion at a skewed two-point law. Include a nonzero
        # diagonal by feeding the earlier innovation into the later lag.
        st=setup(pairs=[(1,4),(2,6)],rows=[2],take=1,b=7,sigma=2,
                 Z=[0,0,0,0,1,0,1],bin_width=1)
        self.assertEqual(len(st.basis),1)
        k=2
        def quadratic(x):
            y=F(0)
            lag=[]
            for e in x:
                lag.append(y)
                y=y/2+e
            z=_remove([lag[i]-lag[j] for i,j in st.pairs],st.basis)
            return sum(a*(x[i]-x[j]) for a,(i,j) in zip(z,st.pairs,strict=True))
        c=[quadratic([F(i==j) for i in range(7)]) for j in range(7)]
        # Arbitrary fixed lag differences at the deterministic bound.
        h=_remove([F(8),F(-8)],st.basis)
        V=W=mean=cross=off2=lin2=F(0)
        for x0 in product((-1,2),repeat=7):
            prob=F(2**x0.count(-1),3**7)
            x=list(map(F,x0))
            di=sum(a*b*b for a,b in zip(c,x,strict=True))
            off=quadratic(x)-di
            linear=sum(a*(x[i]-x[j]) for a,(i,j) in zip(h,st.pairs,strict=True))
            W+=prob*abs(di)
            V+=prob*(linear+off)**2
            mean+=prob*(linear+off)
            cross+=prob*linear*off
            off2+=prob*off**2
            lin2+=prob*linear**2
        self.assertEqual((mean,cross),(0,0))
        self.assertGreater(W*off2*lin2,0)
        self.assertEqual(st.offdiag2,8*2**4*4*(k-1))
        self.assertLessEqual(W,st.diagonal)
        self.assertLessEqual(off2,st.offdiag2)
        self.assertLessEqual(lin2,st.linear2)
        self.assertLessEqual(V,st.linear2+st.offdiag2)

    def test_paid_index_set_and_constants(self):
        x,p=example()
        self.assertEqual(p.indices,(0,1,2,3,5,6))
        self.assertEqual(p.study.calibration_indices,(0,1,5,6))
        self.assertEqual(p.study.purchase_cap,6)
        self.assertEqual(p.study.bias2,0)
        self.assertEqual(p.study.diagonal,F(1,16*4096**2))
        self.assertEqual(p.study.linear2,F(128,4096**2))
        self.assertEqual(p.study.offdiag2,F(32,4096**4))
        dirs=[d for _,ds in p.study.faces.indexed for d in ds]
        self.assertEqual(len(dirs),54)
        self.assertEqual({d.weights for d in dirs},
           {tuple(int(i==j)-int(i==l) for i in range(3))
               for j in range(3) for l in range(3)})
        for d in p.study.faces.indexed[0][1]:
            self.assertEqual((d.bias_low,d.bias_high),(0,0))
            self.assertEqual(d.weights,tuple(int(v==d.i)-int(v==d.j) for v in (1,0,2)))
        from boundary import _ceiling_root
        a=_ceiling_root(F(2*54*20,4096**2))
        self.assertTrue(F(2,4096)<=a<F(12,1000))

    def test_all_innovation_corners_both_orientations(self):
        x,p=example()
        sig=F(1,4096)
        shapes=[turns((-1,0,1),inverted=flag) for flag in (False,True)]
        total=0
        for s in (1,-1):
            for u in product((-1,1),repeat=7):
                # Both extremal initial states in the stationary interval.
                for y in (-s*3*sig/2,s*(F(3,4)+3*sig/2)):
                    values=[]
                    for i,row in enumerate(x):
                        y=y/3+s*F(abs(row[0]),2)+sig*u[i]
                        values.append(y)
                    self.assertGreater(s*(values[0]-values[5]),F(2,5))
                    ans=p.evaluate({i:values[i] for i in p.indices})
                    a=ans.autoregression
                    self.assertTrue(F(17,1000)<a.score_bounds[0]<F(18,1000))
                    self.assertLess(a.radii[0],F(113,1000))
                    self.assertLessEqual(abs(a.estimate[0]-F(1,3)),a.radii[0])
                    truth=(F(s,2),0,F(s,2))
                    self.assertTrue(is_retained(ans.region,truth))
                    for part in ans.region.pieces:
                        for j in (0,2):
                            a,b=(1,j) if s>0 else (j,1)
                            self.assertLess(part.bounds[a][b],-F(38,100))
                    self.assertEqual([ans.region.report(h) for h in shapes],[s>0,s<0])
                    total+=1
        self.assertEqual(total,512)

    def test_singularity_retains_every_face(self):
        _,p=example()
        ans=p.evaluate({j:7 for j in p.indices})
        self.assertIsNone(ans.autoregression)
        self.assertEqual(len(ans.region.pieces),9)
        for v,w in product((-1,0,1),repeat=2):
            self.assertTrue(is_retained(ans.region,(v,0,w)))
        self.assertFalse(ans.region.report(turns((-1,0,1))))

    def test_two_lags_projection_and_intercept(self):
        n=17
        x=[(j%3-1,) for j in range(n)]
        z=[int(j>=10) for j in range(n)]
        st=setup(X=x,Z=z,order=2,pairs=[(2,11),(3,12),(4,13),(6,15)],
                 rows=[2,3,4],take=3,b=n,bin_width=1)
        p=st.draw()
        self.assertEqual(len(st.basis),1)
        y=[F(j**4-j**2+1,7) for j in range(n)]
        a=p.evaluate({i:y[i] for i in p.indices})
        b=p.evaluate({i:y[i]+10**50 for i in p.indices})
        self.assertEqual(a,b)
        def centered(l):
            d=[y[i-l]-y[j-l] for i,j in st.pairs]
            return [f-sum(d)/4 for f in d]
        u,v,w=map(centered,[1,2,0])
        dot=lambda a,b:sum(i*j for i,j in zip(a,b,strict=True))
        G,H,K=dot(u,u),dot(v,v),dot(u,v)
        det=G*H-K*K
        self.assertGreater(det,0)
        self.assertEqual(a.autoregression.gram,((G,K),(K,H)))
        self.assertEqual(a.autoregression.estimate,
          ((H*dot(u,w)-K*dot(v,w))/det,(G*dot(v,w)-K*dot(u,w))/det))
        self.assertEqual(a.region.size,F(1,10))

    def test_reuse_random_purchases(self):
        st=setup(take=2)
        seen=set()
        for seed in range(32):
            p=st.draw(Random(seed))
            paid=set(st.calibration_indices)|{j-l for j in (st.rows[i] for i in p.faces.indices)
                                                 for l in (0,1)}
            self.assertEqual(set(p.indices),paid)
            self.assertLessEqual(len(p.indices),6)
            seen.add(p.indices)
            y={i:F(i,9) for i in paid}
            result=p.evaluate(y)
            true=p.faces.region({i:y[st.rows[i]]-result.autoregression.estimate[0]*
                                 y[st.rows[i]-1] for i in p.faces.indices})
            d={a.tight:a for a in result.region.pieces}
            for x in true.pieces:
                self.assertIn(x.tight,d)
                for i,j in permutations(range(3),2):
                    self.assertLessEqual(x.bounds[i][j],d[x.tight].bounds[i][j])
        self.assertGreater(len(seen),1)
        st=setup(take=1,b=6)
        self.assertEqual(st.draw().indices,st.calibration_indices)

    def test_randomized_allowance_changes_the_decision(self):
        # A regression test for a nonzero lag allowance. Counting the
        # coefficient uncertainty flips the lower endpoint from d to -d.
        st=setup(take=2,X=[(0,),(0,),(1,),(1,),(0,),(0,),(0,)],Q=[(0,),(1,)])
        self.assertEqual(st.faces.probabilities,(F(1,2),F(1,2),0))
        class Draw:
            def __init__(self,a,b):
                self.stream=iter((a,b))
            def randrange(self,n):
                if n!=2:
                    raise ArithmeticError("unexpected denominator")
                return next(self.stream)
        from boundary import _ceiling_root
        from target import _upper_root
        q=F(1,40)
        d=_upper_root((st.linear2+st.offdiag2)/q)+st.diagonal/q
        A=_ceiling_root(120*(2*st.faces.sigma**2+2*(1+2*st.faces.sigma**2)))
        self.assertEqual(A,F(16244471,1048576))
        for i,j in product(range(2),repeat=2):
            p=st.draw(Draw(i,j))
            obs={t:(F(1) if t==0 else (A+d)/2 if t==2 else F(0)) for t in p.indices}
            answer=p.evaluate(obs)
            self.assertEqual(answer.autoregression.estimate,(0,))
            self.assertEqual(answer.autoregression.radii,(d,))
            direct=p.faces.region({r:obs[st.rows[r]] for r in p.faces.indices})
            pos=[[((-1,1),0)]]
            self.assertEqual(direct.report(pos),i!=j)
            self.assertFalse(answer.region.report(pos))
            if i!=j:
                self.assertEqual(-direct.pieces[0].bounds[0][1],d)
                self.assertEqual(-answer.region.pieces[0].bounds[0][1],-d)

    def test_validate_indices_and_inputs(self):
        bad=[dict(b=5),dict(order=False),dict(order=2),dict(decay=1),
             dict(envelope=F(1,2)),dict(proxy_range=(1,2)),dict(pairs=[(1,2)]),
             dict(pairs=[]),dict(pairs=[(1,4),(4,6)]),dict(rows=[1,1,2]),
             dict(rows=[0,2,3]),dict(pairs=[(np.uint64(6),np.uint64(1))]),
             dict(take=4),dict(bin_width=0),dict(rows=[True,2,3])]
        for opts in bad:
            with self.subTest(opts=opts),self.assertRaises(ValueError):
                setup(**opts)
        p=setup(pairs=[(np.int64(1),np.uint64(6))]).draw()
        for y in ({},{i:0 for i in range(7)},{i:0 for i in p.indices if i!=6},
                  {float(i):0 for i in p.indices}):
            with self.assertRaises(ValueError):
                p.evaluate(y)


if __name__=="__main__":
    unittest.main()
