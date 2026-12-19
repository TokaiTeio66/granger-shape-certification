"""Finite-law tests independent of the continuous-proxy constructions."""
from fractions import Fraction as F
from itertools import product
from random import Random
from unittest import TestCase

from design import prepare, fixed_claim
from modulus import solve
from population import known_design,centered_sampler
from shapes import turns
from verify import (verify_candidates,weighted_top_sq,weighted_dual_sq,
                    dual_up,measure)


class WeightedNormTests(TestCase):
    def test_equal_mass_and_fractional_support(self):
        for n in range(1,8):
            for b in range(1,n+1):
                for v in (list(range(n)),list(range(-n,0)),[0]*n,[5]*(n-1)+[1]):
                    sq=weighted_dual_sq(v,[F(1)]*n,b)
                    i=dual_up(v,b)
                    self.assertTrue((i==0 and sq==0) or (i-1)**2<sq<=i**2)
                    self.assertEqual(weighted_top_sq(v,[F(1)]*n,b),
                                     sum(sorted((x*x for x in v),reverse=True)[:b]))
        # Only a quarter unit available at the largest weight per mass.
        p=[F(1,4),F(7,4),F(1)]
        self.assertEqual(weighted_top_sq([10,0,-2],p,1),28)
        self.assertEqual(weighted_dual_sq([3,1,-1],p,1),36+F(16,3))
        self.assertEqual(weighted_dual_sq([0,1,0],p,3),F(4,7))
        self.assertEqual(weighted_dual_sq([0,0,0],p,3),0)

    def test_exhaustive_masks_and_dual_witness(self):
        rng=Random(6140)
        for _ in range(60):
            # Quarter-unit masses and integral b make the greedy primal
            # checkable by enumeration. Recover an attaining dual witness
            # independently by splitting rational atoms into replicated rows.
            n=[rng.randrange(1,6),rng.randrange(1,5)]
            n.append(4-(sum(n)%4))
            p=[F(i,4) for i in n]
            b=rng.randint(1,sum(n)//4)
            z=[rng.randint(-6,6) for i in n]
            mask=max(sum(F(t,4)*v*v for t,v in zip(choice,z))
                    for choice in product(*(range(t+1) for t in n))
                    if sum(choice)<=4*b)
            self.assertEqual(mask,weighted_top_sq(z,p,b))
            # Equal weights on the 4*pi_j clones. Sort the continuous knapsack
            # constraints and maximize over every prefix with unsaturated tail.
            clones=sorted((F(abs(v),u) for v,u in zip(z,n) for _ in range(u)),reverse=True)
            # Signal norm on clones at cap 4*b is twice the weighted norm.
            best=F()
            for i in range(4*b):
                tail=sum(clones[i:],F())/(4*b-i)
                y=clones[:i]+[tail]*(len(clones)-i)
                sq=sum(v*v for v in sorted(y,reverse=True)[:4*b])
                if sq:
                    best=max(best,4*sum(a*v for a,v in zip(clones,y))**2/sq)
            self.assertEqual(best,weighted_dual_sq(z,p,b))

    def test_integer_measure_equals_replication(self):
        X=[[-1],[0],[1],[1]]
        Z=[[0,1],[0,0],[1,0],[0,1]]
        Q=[[-1],[0],[1]]
        pi=[3,2,2,3]
        idx=[i for i,u in enumerate(pi) for _ in range(u)]
        for b in (1,3,6,10):
            for a in ([-1,0,1],[1,-2,1]):
                args=X,Z,Q,a,b,F(1,16)
                part=verify_candidates(solve(*args,masses=pi),*args,masses=pi)
                big=([X[i] for i in idx],[Z[i] for i in idx],*args[2:])
                full=verify_candidates(solve(*big),*big)
                self.assertLessEqual(max(full.lower,part.lower),min(full.upper,part.upper))
                self.assertLess(max(full.upper-full.lower,part.upper-part.lower),F(1,10**6))

    def test_two_atom_closed_form(self):
        q=[[0],[1]]
        for p,b in (([F(1,4),F(15,4)],2),([F(7,4),F(9,4)],1),
                    ([F(7,4),F(9,4)],4),([400,400],800)):
            args=q,[[5,7]]*2,q,[-1,1],b,F(1,32)
            c=verify_candidates(solve(*args,masses=p),*args,masses=p)
            h=F(b,2)
            k=min(h,min(map(F,p)))
            target=F(1,32)**2*(1/k+1/(b-k))
            self.assertTrue(c.lower**2<=target<=c.upper**2)
            self.assertLess(c.upper-c.lower,F(1,10**6))

    def test_reject_invalid_masses(self):
        for pi in ((0,1),(-1,3),(F(1,3),F(1,3)),[1],(True,1)):
            with self.assertRaises((ValueError,TypeError)):
                measure(pi,2)
        with self.assertRaises(ValueError):
            solve([[0],[1]],[[1,2],[3,4]],[[0],[1]],[-1,1],2,1,
                  masses=[F(1,2),F(1,2)])


class KnownDesignTests(TestCase):
    def test_vector_proxy_measure_uses_both_axes(self):
        q=[[0],[1]]
        for z in ([[0,0],[0,1]],[[0,0],[1,0]]):
            single=(q,z,q,[-1,1],2,F(1,64))
            cert=verify_candidates(solve(*single),*single)
            self.assertTrue(cert.lower<=1<=cert.upper)
            alt=prepare(q,z,q,[[-1,1]],2,F(1,64))
            self.assertLessEqual(1,alt.certificates[0].upper)
            bound=fixed_claim(q,z,q,[[-1,1]],[0,1],F(1,64))
            self.assertFalse(bound.report([0,1],[0]))
            self.assertFalse(prepare(q,z,q,[[-1,1]],1,1).draw().indices)

    def test_centering_is_exact_and_degenerate_design(self):
        w=(F(-7,17),F(2,31),F(1,1234))
        for seq in product(range(3),repeat=3):
            (plus,minus),den=centered_sampler(w,seq)
            mean=sum(w[i] for i in seq)/3
            self.assertEqual(plus[-1],minus[-1])
            for l,i in enumerate(seq):
                d=plus[l]-minus[l]-(plus[l-1]-minus[l-1] if l else 0)
                self.assertEqual(F(d,den),w[i]-mean)
        q=[[0],[1]]
        study=known_design(q,[0,0],[3,3],q,[[-1,1]],4,F(1,16))
        plan=study.draw([0]*6,Random(13))
        self.assertEqual(plan.indices,())
        result=plan.evaluate({})
        self.assertEqual(result.estimates,(F(0),))
        self.assertEqual(result.passes([0]),(False,))
        tiny=known_design(q,[0,0],[3,3],q,[[-1,1]],1,F(1,16))
        self.assertEqual(tiny.draw([0,1]*3).evaluate({}).passes([0]),(False,))

    def test_no_count_adaptation_of_allowance(self):
        q=[[-1],[0],[1]]
        pi=[F(1,3),F(4,3),F(7,3)]
        a=[[1,-1,0],[0,-1,1]]
        study=known_design(q,[[0,0]]*3,pi,q,a,3,F(1,16))
        radii=set()
        for seq in product(range(3),repeat=4):
            chosen=study.draw(seq,Random(22))
            self.assertLessEqual(len(chosen.indices),3)
            y={i:abs(q[seq[i]][0]) for i in chosen.indices}
            x=chosen.evaluate(y)
            y_shift={i:v+2**90+1 for i,v in y.items()}
            self.assertEqual(chosen.evaluate(y_shift).estimates,x.estimates)
            radii.add(x.radius_sq)
        self.assertEqual(len(radii),1)
        for seq in ((0,1),(-1,0,1,2),(0,False,0,1),(0,1,2,3)):
            with self.assertRaises(ValueError):
                study.draw(seq)

    def test_martingale_and_pair_bounds_exhaustively(self):
        q=[[-1],[0],[1]]
        pi=(F(1,3),F(4,3),F(7,3))
        mu=(F(1),F(0),F(3,4))
        a=[1,-1,0]
        study=known_design(q,[0]*3,pi,q,[a],2,F(1,16))
        w=study.weights[0]
        target=sum(p*v*y for p,v,y in zip(pi,w,mu))
        mu_err=moment=prob_sum=F(0)
        for seq in product(range(3),repeat=4):
            pr=F(1)
            for i in seq:
                pr*=pi[i]/4
            prob_sum+=pr
            avg=sum(w[i] for i in seq)/4
            u=[w[i]-avg for i in seq]
            mean=sum(x*mu[i] for x,i in zip(u,seq))
            mu_err+=pr*(mean-target)**2
            # With b=2, enumerate the estimator squared errors on all signed pairs.
            mass=sum(x for x in u if x>0)
            if not mass:
                moment+=pr
            else:
                for k,x in enumerate(u):
                    for j,y in enumerate(u):
                        if x>0 and y<0:
                            est=mass*(mu[seq[k]]-mu[seq[j]])
                            moment+=pr*(-x*y)/mass**2*(est-1)**2
        self.assertEqual(prob_sum,1)
        self.assertLessEqual(mu_err,4*sum(p*x*x for p,x in zip(pi,w)))
        self.assertLessEqual(moment,study.bound*study.certificates[0].upper**2)

    def test_known_law_u_and_inverse(self):
        q=[[-1],[0],[1]]
        study=known_design(q,[[0,0]]*3,[F(8192,3)]*3,q,
                           [[1,-1,0],[0,-1,1]],8192,F(1,32))
        seq=[i%3 for i in range(study.N)]
        plan=study.draw(seq,Random(32))
        for sign in (1,-1):
            y={i:10**20+sign*abs(q[seq[i]][0]) for i in plan.indices}
            r=plan.evaluate(y).region()
            for inv in (False,True):
                self.assertEqual(r.contains_only(turns([-1,0,1],inverted=inv)),
                                 (sign<0)==inv)

class AdditiveProxyTests(TestCase):
    def setUp(self):
        self.x=[[0],[1],[1],[0]]
        self.z=[[0,0],[0,1],[1,0],[1,1]]
        self.q=[[0],[1]]
        self.a=[-1,1]
        self.sig=F(1,32)

    def test_xor_identity_and_joint_nonidentification(self):
        args=(self.x,self.z,self.q,self.a)
        for b in range(1,5):
            for G in (2,(1,1)):
                test=(*args,b,self.sig,1,G)
                c=verify_candidates(solve(*test),*test)
                # On the strict additive subclass use half the signed sum
                # over all four rows. Opposite source values attain equality.
                expected=F(1) if G==2 else 4*self.sig**2/b
                self.assertTrue(c.lower**2<=expected<=c.upper**2)
                self.assertLess(c.upper-c.lower,F(1,10**6))
                args_pop=(self.x,self.z,[1]*4,self.q,[self.a],b,self.sig)
                design=known_design(*args_pop,G=G)
                self.assertEqual(c,design.certificates[0])
                empirical=prepare(self.x,self.z,self.q,[self.a],b,self.sig,G=G)
                self.assertEqual(c,empirical.certificates[0])
                self.assertLessEqual(len(empirical.draw(Random(5)).indices),b)
        for G in (2,[1,1]):
            focus=fixed_claim(self.x,self.z,self.q,[self.a],range(4),self.sig,G=G)
            # A nuisance sum and a very large offset leave the row unchanged.
            y=[10**25+x[0]-z[0]+z[1] for x,z in zip(self.x,self.z)]
            self.assertEqual(focus.report(y,[0]),G!=2)

    def test_grouped_vector_blocks_and_singletons(self):
        # Separate vector blocks, each with two coordinates, and an
        # additional constant component give the same exact XOR answer.
        z=[[[a,0],[0,b],[1,1]] for a,b in self.z]
        args=self.x,z,self.q,self.a,4,self.sig,1,(1,1,2)
        c=verify_candidates(solve(*args),*args)
        self.assertTrue(c.lower<=self.sig<=c.upper)
        self.assertLess(c.upper-c.lower,F(1,10**7))
        # One vector as a single block should give the joint model.
        one=[[v] for v in self.z]
        args=self.x,one,self.q,self.a,4,self.sig,1,(1,)
        c=verify_candidates(solve(*args),*args)
        self.assertTrue(c.lower<=1<=c.upper)

    def test_block_integrity_and_wrong_dimensions(self):
        from dataclasses import replace
        args=self.x,self.z,self.q,self.a,4,self.sig,1,(1,1)
        sol=solve(*args)
        n=len(sol.nodes)
        edges=list(sol.edges)
        edges[-1]=(n,n+2,0)
        # Relabeling an endpoint from the first component to a numerically
        # identical point in the second component must not be accepted.
        with self.assertRaises(ValueError):
            verify_candidates(replace(sol,edges=edges),*args)
        faulty=sol.iz.copy()
        faulty[0,0]=faulty[0,1]
        with self.assertRaises(ValueError):
            verify_candidates(replace(sol,iz=faulty),*args)
        for slopes in ([],[1],[1,1,1],[-1,1],[1,False]):
            with self.assertRaises((TypeError,ValueError)):
                prepare(self.x,self.z,self.q,[self.a],4,self.sig,G=slopes)

    def test_unequal_component_bounds_follow_their_columns(self):
        z=[[0,0],[0,1]]
        for G in ((1,F(1,4)),(F(1,4),1)):
            args=self.q,z,self.q,self.a,2,self.sig,1,G
            c=verify_candidates(solve(*args),*args)
            if G[1]==1:
                self.assertTrue(c.lower<=1<=c.upper)
            else:
                self.assertTrue((c.lower-G[1])**2<=2*self.sig**2<=(c.upper-G[1])**2)
            self.assertLess(c.upper-c.lower,F(1,10**6))

