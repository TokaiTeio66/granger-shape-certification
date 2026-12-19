"""Exact checks of the two-model shape price, including saturated nulls."""
import unittest
from fractions import Fraction as F
from itertools import combinations, product
from boundary import boundary_margin, null_signs
from shapes import pair_row


def inc(t):
    return [[((-1,1),t)]]


def check_pair(test,ans,X,Z,Q,b,t2,branches,G=1,L=1):
    # Independently inspect the two full witnesses on every input.
    m=len(Q)
    p=ans.pair
    sites=(*Q,*X)
    for vs in (p.first,p.null):
        test.assertEqual(len(vs),len(sites))
        for i,j in combinations(range(len(sites)),2):
            d=max(abs(F(x)-F(y)) for x,y in zip(sites[i],sites[j],strict=True))
            test.assertLessEqual(abs(vs[i]-vs[j]),d*L)
    for i,j in combinations(range(len(X)),2):
        test.assertLessEqual(abs(p.proxy_gap[i]-p.proxy_gap[j]),2*G*abs(F(Z[i])-F(Z[j])))
    def margin(q):
        return max(min(sum(x*y for x,y in zip(a,q[:m],strict=True))-theta
                       for a,theta in B) for B in branches)
    test.assertLessEqual(margin(p.null),0)
    test.assertEqual(max(0,margin(p.first)),ans.lower)
    r=tuple(x-y+z for x,y,z in zip(p.first[m:],p.null[m:],p.proxy_gap,strict=True))
    test.assertEqual(r,p.residual)
    for mask in combinations(r,b):
        test.assertLessEqual(sum(w*w for w in mask),t2)


class BoundaryTests(unittest.TestCase):
    def test_four_rows_saturation_and_departure(self):
        for a,h,b in product((F(0),F(1,16)),(F(0),F(1,32)),range(1,5)):
            s=F(1,4)
            X=[(-a,0),(F(1,3),s),(F(2,3),0),(1,s)]
            Z=[(1+F(x[1]))/2 for x in X]
            Q=[X[0],X[-1]]
            t2=b*h*h/4
            ans=boundary_margin(X,Z,Q,inc(-1),b,t2,tol=F(1,32768))
            check_pair(self,ans,X,Z,Q,b,t2,inc(-1))
            self.assertLessEqual(ans.lower,a+2*h)
            self.assertGreaterEqual(ans.upper,a+2*h)
            self.assertLessEqual(ans.upper-ans.lower,F(1,32768))
            if not h:
                self.assertEqual(ans.lower,ans.upper)
            if a==0 and not h:
                # The relaxed difference body instead contains a step of s/2.
                self.assertEqual(ans.upper,0)

    def test_finite_law_and_budget(self):
        # For two groups the largest minimum squared residual of a unit
        # difference, after a free shift, equals h(b-h)/b. Balance the
        # allocated masses as far as their caps allow.
        X=[(0,),(1,)]
        G=F(1,3)
        for mass,b,z in product((F(1,8),F(7,4),F(3),F(39,8)),(1,3,5),(0,F(1,8))):
            other=5-mass
            h=min(mass,max(F(b,2),b-other))
            t2=F(1,8)**2*h*(b-h)/b
            target=F(1,8)+2*G*z
            ans=boundary_margin(X,[0,z],X,inc(0),b,t2,masses=[mass,other],G=G)
            self.assertLessEqual(ans.lower,target)
            self.assertGreaterEqual(ans.upper,target)
            self.assertLessEqual(ans.upper-ans.lower,F(1,10**6))

    def test_duplicated_sites_and_vector_proxies(self):
        X=[(-1,),(1,)]
        z=F(3,16)
        t2=F(1,64)
        for b in (2,3,5):
            a=boundary_margin(X,[(1,0),(1,z)],X,inc(-2),b,t2,masses=(1,4))
            c=boundary_margin([X[1]]*4+X[:1],[z]*4+[0],X,inc(-2),b,t2)
            self.assertLessEqual(max(a.lower,c.lower),min(a.upper,c.upper))
            self.assertEqual(c.pair.first[2:6],(c.pair.first[1],)*4)
            self.assertEqual(c.pair.proxy_gap[:4],(c.pair.proxy_gap[0],)*4)

    def test_union_of_the_two_orientations(self):
        Q=[(-1,),(0,),(1,)]
        U=[(pair_row(3,i,1),0) for i in [0,2]]
        inv=[(pair_row(3,1,i),0) for i in [0,2]]
        for b,fam in product(range(1,4),([U],[inv],[U,inv])):
            target=F(1,4)
            t2=target**2*min(2,b)/4
            ans=boundary_margin(Q,[0]*3,Q,fam,b,t2,tol=F(1,32768))
            check_pair(self,ans,Q,[0]*3,Q,b,t2,fam)
            self.assertLessEqual(ans.lower,target)
            self.assertGreaterEqual(ans.upper,target)

    def test_warped_score_same_null(self):
        Q=[(0,),(1,)]
        for j in (1,8,23):
            e=F(1,2**j)
            family=[[((-e,e),0)],[((-1,1),F(1,2))]]
            for t2,target in [(F(1,32),e/4),(F(1,2),F(1,2))]:
                ans=boundary_margin(Q,[0,0],Q,family,2,t2,tol=target/1000)
                check_pair(self,ans,Q,[0,0],Q,2,t2,family)
                self.assertLessEqual(ans.lower,target)
                self.assertGreaterEqual(ans.upper,target)
                self.assertLessEqual(ans.upper-ans.lower,target/1000)

    def test_unobserved_extremes_and_tiny_scale(self):
        Q=[(0,),(1,)]
        z=F(1,2**90)
        ans=boundary_margin([(F(1,2),)],[0],Q,inc(0),1,0)
        self.assertEqual((ans.lower,ans.upper),(1,1))
        q=boundary_margin(Q,[0,0],Q,inc(0),1,z*z,tol=z**2)
        self.assertEqual((q.lower,q.upper),(2*z,2*z))

    def test_minimum_list_for_saturated_null(self):
        # Upper check: test every switching set against the retained signs.
        # Lower check: no binary slope vector can serve two odd-edge probes.
        probes=sets=0
        for k in range(1,15):
            rows=list(null_signs(k))
            self.assertEqual(len(set(rows)),2**((k-1)//2))
            def admits(v,edges):
                return all(v[i]!=v[j] for i,j in zip(edges,edges[1:]))
            critical=[]
            for mask in range(1,1<<k):
                S=[i for i in range(k) if (mask>>i)&1]
                self.assertTrue(any(admits(v,S) for v in rows))
                sets+=1
                if all(i in S for i in range(0,k,2)) and (k%2 or k-1 not in S):
                    critical.append(S)
            self.assertEqual(len(rows),len(critical))
            for v in product((-1,1),repeat=k):
                self.assertLessEqual(sum(admits(v,S) for S in critical),1)
                probes+=len(critical)
        self.assertEqual(sets,2**15-16)
        self.assertEqual(probes,6*(8**7-1)//7)

    def test_intermediate_count_and_fractional_witness(self):
        q=[(0,),(1,)]
        rows=[((-1,1),F(i,11)) for i in range(1,11)]
        left,right=rows[:5],rows[5:]
        plain=[[a,b] for a in left for b in right]
        cross=[branch for branch in plain if left.index(branch[0])==right.index(branch[1])]
        ordered=cross+[branch for branch in plain if branch not in cross]
        # Smaller cap imposed on the final branches in the first test.
        with self.assertRaisesRegex(ValueError,"null enumeration cap"):
            boundary_margin(q,[0,0],q,cross,2,0,max_pieces=31)
        a=boundary_margin(q,[0,0],q,plain,2,0,max_pieces=50)
        c=boundary_margin(q,[0,0],q,ordered,2,0,max_pieces=100)
        self.assertEqual((a.pieces,a.lower,a.upper),(c.pieces,0,0))
        self.assertEqual((c.pieces,c.lower,c.upper),(50,0,0))
        price=boundary_margin(q,[(0,),(F(1,8),)],q,inc(0),1,F(7,4096),
                              G=F(1,3),masses=[F(1,8),F(39,8)])
        p=price.pair
        self.assertLessEqual(price.lower,F(5,24))
        self.assertGreaterEqual(price.upper,F(5,24))
        self.assertLessEqual(p.null[1],p.null[0])
        self.assertEqual(max(0,p.first[1]-p.first[0]),price.lower)
        self.assertLessEqual(abs(p.proxy_gap[1]-p.proxy_gap[0]),F(1,12))
        e=tuple(x-y+z for x,y,z in zip(p.first[2:],p.null[2:],p.proxy_gap,strict=True))
        self.assertEqual(e,p.residual)
        self.assertLessEqual(max(e[1]**2,(e[0]**2+7*e[1]**2)/8),F(7,4096))

    def test_guards_for_invalid_or_truncated_search(self):
        Q=[(0,),(1,)]
        for X,Z,q,f,b,t2,opt in [
            (Q,[0,0],Q,inc(-2),1,0,{}),
            (Q,[0,0],Q,inc(0),0,0,{}),
            (Q,[0,0],Q,inc(0),1,-1,{}),
            (Q,[0,(0,1)],Q,inc(0),2,0,{}),
            (Q,[0,0],Q,inc(0),1,0,dict(masses=[0,1])),
            (Q,[0,0],Q,inc(0),1,0,dict(masses=[1,F(1,2)])),
            (Q,[0,0],Q,inc(0),1,0,dict(masses=[1])),
            (Q,[0,0],Q,inc(0),1,0,dict(G=0)),
            (Q,[0,0],Q,inc(0),1,0,dict(tol=0)),
            (Q,[0,0],Q,inc(0),1,0,dict(max_cuts=False)),
            (Q,[0,0],Q,inc(0)+inc(F(1,4)),2,1,dict(max_pieces=1)),
            (Q,[0,0],[Q[0]]*2,inc(0),2,0,{})]:
            with self.assertRaises(ValueError):
                boundary_margin(X,Z,q,f,b,t2,**opt)
        with self.assertRaisesRegex(ArithmeticError,"max_cuts"):
            boundary_margin(Q,[0,0],Q,inc(0),2,F(1,32),max_cuts=1)
        alt_empty=boundary_margin(Q,[0,0],Q,inc(2),2,1)
        self.assertEqual(alt_empty.lower,alt_empty.upper)
        self.assertEqual(alt_empty.upper,0)


if __name__=="__main__":
    unittest.main()
