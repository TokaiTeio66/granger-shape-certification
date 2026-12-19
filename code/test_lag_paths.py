"""Independent comparisons for Appendix A.1."""
from fractions import Fraction as F
from itertools import combinations, product
from random import Random
from unittest import TestCase
import numpy as np
from scipy.optimize import linprog
from lag_paths import region,Infeasible


def direct_lp(X,Z,Q,y,e,L,G,a):
    """Original interpolation constraints. No path lengths or flows used."""
    xs=tuple(dict.fromkeys(X+Q))
    zs=tuple(dict.fromkeys(Z))
    n=len(xs)+len(zs)
    A,B=[],[]
    eye=np.eye(n)
    for block,scale,offset in ((xs,L,0),(zs,G,len(xs))):
        for i,j in combinations(range(len(block)),2):
            r=eye[i+offset]-eye[j+offset]
            dist=max(abs(x-z) for x,z in zip(block[i],block[j],strict=True))
            A.extend([r,-r])
            B.extend([float(dist*scale)]*2)
    for x,z,c,w in zip(X,Z,y,e,strict=True):
        r=eye[xs.index(x)]+eye[len(xs)+zs.index(z)]
        A.extend([r,-r])
        B.extend([float(w+c),float(w-c)])
    target=sum(float(c)*eye[xs.index(x)] for x,c in zip(Q,a,strict=True))
    res=linprog(-target,A_ub=A,b_ub=B,bounds=(None,None),method="highs")
    if not res.success:
        raise ArithmeticError(res.message)
    return -res.fun


class ExactPaths(TestCase):
    def test_two_core_shapes_and_a_tie(self):
        Q=[(-1,)*3,(0,)*3,(1,)*3]
        for t in (1,-1):
            r=region(Q,[1,0,1],Q,[t,0,t])
            expected=(0,1) if t==1 else (-1,0)
            self.assertEqual(r.pair(1,0),expected)
            self.assertEqual(r.pair(1,2),expected)
            self.assertEqual(r.pair(0,2),(0,0))
            c=region(Q,[0,0,0],Q,[t,0,t])
            self.assertEqual(c.pair(1,0),(t,t))
            self.assertEqual(c.bound([1,-2,1]),2*t)
            c.extend([t,0,t])
            with self.assertRaises(Infeasible):
                c.extend([0,0,0])

    def test_alternating_links(self):
        for n in (2,5,9,16):
            rows=[(F(i+j,n),F(i,n)) for i in range(n) for j in range(2)]
            x,z=zip(*rows)
            self.assertEqual(region(x,z,[0,1]).pair(0,1),(0,0))
            # Deleting any cross-space link leaves a gap of one step.
            for i in (0,n,2*n-1):
                r=region(x[:i]+x[i+1:],z[:i]+z[i+1:],[0,1])
                self.assertEqual(r.pair(0,1),(-F(1,n),F(1,n)))
            # Positive row lengths give the shorter of two options:
            # pay for all links, or walk along the source line.
            for h in (F(1,7*n),F(1,2*n),F(2,n)):
                self.assertEqual(region(x,z,[0,1],e=[h]*(2*n)).pair(0,1)[1],
                                 min(1,2*n*h))

    def test_against_direct_lp_and_witness(self):
        rng=Random(87223)
        for d,ell in ((1,1),(3,1),(3,2),(3,3),(5,4)):
            for n in (3,8,13):
                qset=list(product((F(-1),F(0),F(1)),repeat=d))
                Q=tuple(rng.sample(qset,min(6,len(qset))))
                X=tuple(rng.choices(qset,k=n))
                Z=tuple(tuple(F(rng.randint(-3,3),4) for _ in range(ell))
                        for _ in range(n))
                y=tuple(x[0]/2-min(z)/3+4 for x,z in zip(X,Z,strict=True))
                e=tuple(F(rng.randrange(3),64) for _ in range(n))
                L,G=F(2,3),F(1,2)
                r=region(X,Z,Q,y,e,L=L,G=G)
                for i in range(len(Q)):
                    row=r.distances[i][:len(Q)]
                    f,g=r.extend(row)
                    for x,z,v,h in zip(X,Z,y,e,strict=True):
                        self.assertLessEqual(abs(f[x]+g[z]-v),h)
                    for block,c in ((f,L),(g,G)):
                        for j,k in combinations(block,2):
                            dist=max(abs(t-s) for t,s in zip(j,k,strict=True))
                            self.assertLessEqual(abs(block[j]-block[k]),c*dist)
                    for j in range(len(Q)):
                        self.assertEqual(f[Q[j]]-f[Q[i]],r.pair(i,j)[1])
                for _ in range(4):
                    w=[F(rng.randint(-5,5),7) for _ in Q]
                    w[-1]-=sum(w)
                    self.assertAlmostEqual(float(r.bound(w)),
                        direct_lp(X,Z,Q,y,e,L,G,w),places=10)

    def test_inconsistent_cycles_and_duplicate_rows(self):
        for ys in ((0,0,0,1),(0,0,0,-1)):
            with self.assertRaises(Infeasible):
                region([0,0,1,1],[0,1,0,1],[0,1],ys)
            region([0,0,1,1],[0,1,0,1],[0,1],ys,e=[F(1,4)]*4)
        with self.assertRaises(Infeasible):
            region([0,0],[1,1],[0,1],[0,F(1,2**200)])
        with self.assertRaises(ValueError):
            region([1],[0],[1],e=[-1])
        with self.assertRaises(ValueError):
            region([1],[0],[1,1])

    def test_rare_levels_and_large_intercept(self):
        z=F(1,2**177)
        c=10**600
        r=region([0,z],[0,0],[0,z],[c,c+z])
        self.assertEqual(r.pair(0,1),(z,z))
        self.assertEqual(r.bound([1,-1]),-z)
        self.assertEqual(r.bound([0,0]),0)
        self.assertRaises(ValueError,r.bound,[0,1])
        r.extend([0,z])


    def test_nonconsecutive_path_windows(self):
        # Short path, overlapping windows, unknown second coordinate.
        U=[F(k,8) for k in (1,3,0,2,1,3,1,2,2,1,3,0,2)]
        V=[F((k%3)-1,128) for k in range(len(U))]
        for S in ((0,),(1,),(0,2),(1,2),(0,1,2)):
            X=tuple(tuple(U[i-k] for k in range(3)) for i in range(2,len(U)))
            Z=tuple(tuple((1+U[i-k])/2+V[i-k] for k in S) for i in range(2,len(U)))
            Q=tuple(dict.fromkeys(X))[:4]
            r=region(X,Z,Q)
            for w in ([1,-1,0,0],[1,-2,0,1],[1,-1,1,-1]):
                self.assertAlmostEqual(float(r.bound(w)),direct_lp(
                    X,Z,Q,[0]*len(X),[0]*len(X),1,1,w),places=11)
