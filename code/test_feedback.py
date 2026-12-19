"""Small exact checks on the logic, voting guarantees and switch lower bound."""
from fractions import Fraction as F
from itertools import product,combinations,combinations_with_replacement,permutations
from math import comb
from unittest import TestCase

from feedback import caps,check_table,completion,depth,matching,pattern,prepare


def decision_table(m):
    bits=list(product([-1,1],range(m-1)))
    for r in range(1,len(bits)+1):
        for t in combinations(bits,r):
            yield frozenset(t)


def true_search(s,R):
    changes=tuple(int(x!=y) for x,y in zip(s,s[1:]))
    return tuple(tuple(i for i,x in enumerate(changes) if x==v)[:R] for v in (0,1))


class LogicalChecks(TestCase):
    def test_all_small_tables_and_signs(self):
        count=0
        for m in range(3,7):
            J=m-2
            cases=[(s,pattern(s)) for s in product([-1,1],repeat=m-1)]
            for table in decision_table(m):
                R=depth(m,table)
                self.assertLessEqual(R,max(1,J//2))
                for s,a in cases:
                    z,o=true_search(s,R)
                    check=completion(J,R,s[0],s[-1],z,o,table)
                    self.assertEqual(check is not None,a in table)
                    if check is not None:
                        for i,v in check:
                            self.assertEqual(int(s[i]!=s[i+1]),v)
                    count+=1
        self.assertEqual(count,37380)

    def test_all_candidate_certificates(self):
        # A positive decision after any proposed lists must be valid on
        # every strict sequence passing all its verification requests.
        for m in (3,4,5):
            J=m-2
            for t in decision_table(m):
                R=depth(m,t)
                for first,last in product([-1,1],repeat=2):
                    for labels in product((-1,0,1),repeat=J):
                        z=[i for i,v in enumerate(labels) if v==0]
                        o=[i for i,v in enumerate(labels) if v==1]
                        check=completion(J,R,first,last,z,o,t)
                        if check is None:
                            continue
                        found=0
                        for mid in product([-1,1],repeat=J-1):
                            s=(first,)+mid+(last,)
                            if all(int(s[i]!=s[i+1])==v for i,v in check):
                                found+=1
                                self.assertIn(pattern(s),t)
                        self.assertGreater(found,0)

    def test_parity_and_middle_requirements(self):
        for m in [3,4,5,6,17,1001]:
            J=m-2
            even={(e,j) for e in (-1,1) for j in range(0,J+1,2)}
            self.assertEqual(depth(m,even),1)
            self.assertLessEqual(depth(m,{(-1,1)}),2)
            self.assertEqual(depth(m,{(1,1)}),depth(m,{(-1,1)}))
            self.assertEqual(depth(m,{(1,j) for j in range(J+1)}),1)
        for t in [[],[(False,0)],[(0,0)],[(1,2)],[(1,True)],[(1,0.5)]]:
            with self.assertRaises(ValueError):
                check_table(3,t)
        self.assertIsNone(pattern([-1,0,1]))

    def test_both_switch_directions(self):
        for m in range(5,21):
            J=m-2
            n=(J-1)//2
            for j,e in product(range(J-1),(-1,1)):
                p=min(j,J-2-j)
                k=p//2
                self.assertGreaterEqual(n,k+1)
                for size in (k,k+1):
                    for subset in combinations(range(n),size):
                        if p==j:
                            diff=[e]*(m-1)
                            step=-2*e
                            expected=(e,2*size+p%2)
                        else:
                            diff=[3*e if i%2==0 else -e for i in range(m-1)]
                            step=2*e
                            expected=(e,J-2*size-p%2)
                        if p%2:
                            diff[-1]*=-1
                        for z in subset:
                            diff[2*z+1]+=step
                            diff[2*z+2]-=step
                        self.assertTrue(all(1<=abs(d)<=3 for d in diff))
                        self.assertEqual(pattern([1 if x>0 else -1 for x in diff]),expected)
                        self.assertIn(expected[1],(j,j+2))

    def test_rational_binomial_shift_tv(self):
        def pmf(n,q):
            return [comb(n,i)*q**i*(1-q)**(n-i) for i in range(n+1)]
        for n,q in product((1,2,5,12,30),(F(1,2),F(2,3),F(15,16))):
            p=pmf(n,q)
            tv=sum(abs(x-y) for x,y in zip(p+[0],pmf(n+1,q),strict=True))/2
            self.assertEqual(tv,q*max(p))


class Walks(TestCase):
    def test_caps_are_sufficient(self):
        # Work at the worst vote accuracy of three quarters. For signed
        # progress D, each step multiplies E[2**(-D)] by at most 7/8.
        self.assertLess(F(7,8)**6,F(1,2))
        for m,g in product((3,4,17,32,200),(F(1,4),F(1,10),F(1,10**4))):
            for t in [{(-1,1)},{(1,(m-2)//2)}]:
                c=caps(m,t,F(1,30),F(1,100),g)
                self.assertLessEqual(F(256,9)*F(30,100)**2/c.group,F(1,4))
                self.assertLessEqual(F(1,3**c.hm),g/(64*m))
                self.assertLessEqual(F(1,3**c.hr),g/(64*c.R))
                self.assertLessEqual(F(1,3**c.h0),g/4)
                self.assertLessEqual(F(7,8)**c.walk * 2**c.hm,g/(64*m))
                self.assertLessEqual(F(7,8)**c.endpoint,g/64)
                self.assertLessEqual(F(7,8)**c.batch,g/(16*m))
                H=2*c.R*c.hm+2*(m-2)*c.hr+(2*m+2)*c.h0
                self.assertLessEqual(F(1,2**(c.total//6-H)),g/8)

    def test_maximum_matching(self):
        for n in (1,2,3):
            for a,b in product(combinations_with_replacement(range(4),n),repeat=2):
                for eps in (0,1,2):
                    out=list(matching(list(zip(a,range(n))),list(zip(b,range(n))),eps))
                    best=max(sum(abs(x-y)<=eps for x,y in zip(a,p)) for p in permutations(b))
                    self.assertEqual(len(out),best)
                    self.assertTrue(all(abs(a[i]-b[j])<=eps for i,j in out))
                    self.assertEqual(len({i for i,j in out}),best)
                    self.assertEqual(len({j for i,j in out}),best)

    def test_reader_and_budget(self):
        m=5
        rho=F(1,4)
        sigma=rho/64
        grid=[-1+i*F(1,2) for i in range(m)]
        table={(-1,1),(1,1)}
        c=caps(m,table,rho,sigma)
        n=c.needs[1]
        x=[(s,s) for s in grid for _ in range(4*n)]
        z=[s[0]*rho/64 for s in x]
        study=prepare(x,z,grid,table,rho,sigma,stride=2)
        self.assertTrue(study.ready(True))
        for complete in (0,1,2):
            # Stop halfway through the next two-edge vote. All purchases
            # count, while the unfinished step is excluded from trials.
            budget=(4*c.endpoint+4*complete+2)*c.group
            stopped=study.decide(lambda i: abs(x[i][0]),feedback=True,budget=budget)
            self.assertEqual(stopped.status,"budget")
            self.assertEqual(stopped.trials,complete)
            self.assertEqual(len(stopped.indices),budget)
        for mode in (False,True):
            first=None
            for f,report in [(abs,True),(lambda u:-abs(u),True),
                             (lambda u:u,False),(lambda u:max(0,u),False),(lambda u:0,False)]:
                seen=set()
                def fetch(i):
                    self.assertNotIn(i,seen)
                    self.assertEqual(i%2,0)
                    seen.add(i)
                    return 10**80+f(x[i][0])/2+z[i]
                result=study.decide(fetch,feedback=mode)
                self.assertEqual(result.report,report)
                self.assertEqual(set(result.indices),seen)
                self.assertLessEqual(len(seen),c.budgets[int(mode)])
                self.assertEqual(len(seen),2*sum(result.edges_used))
                if not mode:
                    first=first or result.indices
                    self.assertEqual(first,result.indices)
            for limit in [0,1,2,3,13,198]:
                arr=[]
                result=study.decide(lambda i:arr.append(i) or x[i][0],feedback=mode,budget=limit)
                self.assertEqual(result.indices,tuple(arr))
                self.assertLessEqual(len(arr),limit)
                self.assertFalse(result.report)

    def test_no_matching_abstains_before_purchase(self):
        s=[-1,0,1]
        x=[[t] for t in s for _ in range(8000)]
        p=prepare(x,[a[0] for a in x],s,{(-1,1)},F(1,8),F(1,128))
        for mode in (False,True):
            result=p.decide(lambda i:self.fail("unexpected label"),feedback=mode)
            self.assertEqual(result.status,"insufficient matching")
            self.assertEqual(result.indices,())
