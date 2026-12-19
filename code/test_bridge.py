"""Independent finite checks on the complete scalar-proxy procedure."""
from fractions import Fraction as F
from itertools import product,permutations
from random import Random
from unittest import TestCase

from bridge import source_plan,fixture,Settings,thin,buy,Observation,observe
from bridge_bounds import (uniform_cost,grid_cost,line_cost,moment_bound,
                           evaluate_step)
import bridge_example
from calibration import lengths
from matching import disjoint,Strip,ceil_sqrt
from rates import Profile,price
from shapes import turns


class SourceMatching(TestCase):
    def test_joint_solution_against_enumeration(self):
        rng=Random(185)
        for _ in range(100):
            groups=[[0,1],[2,3]]
            partners=[4,5,6,7]
            allowed={i:[j for j in partners if rng.randrange(2)] for i in range(4)}
            result=disjoint(groups,partners,allowed,(1,2))
            best=0
            for match in product(*[[None]+allowed[i] for i in range(4)]):
                used=[i for i in match if i is not None]
                if len(used)!=len(set(used)):
                    continue
                count1=sum(i is not None for i in match[:2])
                count2=sum(i is not None for i in match[2:])
                best=max(best,min(2*count1,count2))
            self.assertEqual(len(result[-1]) if result else 0,best)
            if result:
                self.assertEqual(len(result[0]),(best+1)//2)
        result=disjoint([[1,2],[3,4]],[5,6,7,8],{1:[5,6],2:[7],3:[5],4:[8]},[1,1])
        self.assertEqual(result,(((1,6),(2,7)),((3,5),(4,8))))
        self.assertEqual(disjoint([[0,1],[2,3]],[6,7],None,[1,1]),(((0,6),),((2,7),)))
        with self.assertRaises(ValueError):
            disjoint([[0,1],[1,2]],[3,4],None,[1,1])

    def test_profile_multiplier_and_schedule(self):
        p=Profile.radius(1)
        for j in (2,3,5):
            for x in (.001,.1,.3,.999):
                area,scale=p.optimum(.2,.6,j,.4*x**j)
                self.assertAlmostEqual(scale,x)
                self.assertAlmostEqual(area,.4*x)
        for x in [F(1,9),F(2),F(100,4),F(10**22-1)]:
            s=ceil_sqrt(x)
            self.assertTrue((s-1)**2<x<=s*s)
        X,Z,Q,opt=fixture(True)
        d=source_plan(X,Q,64,1,F(1,2),1,F(1,4),settings=[Settings(F(1,16))])
        self.assertEqual(len(d.links[0].steps),2)
        self.assertEqual({s.start for s in d.links[0].steps},{F(1,16),F(5,16)})
        self.assertEqual(d.links[0].width,F(1,16))
        for s in d.links[0].steps:
            self.assertEqual(len(s.pairs),8)

    def test_exact_radius_boundary(self):
        # In binary64 1/5 rounds up, whereas 1/6 rounds down.
        for n in (5,6,8,9):
            for d in (1,2):
                for mult in (1,8):
                    def base_x(a):
                        return (a,)+(F(),)*(d-1)
                    for u in [F(1,n),F(1/n),F(1,3),F(1,4),F(1,2)]:
                        X=[base_x(i) for i in (0,F(5,16),F(3,16),F(3,16)+u/mult)]
                        X.extend([base_x(-1)]*(n-4))
                        scale=F(1,2) if mult==1 else F(1,4)
                        opt=Settings(F(1,16),1,(scale,))
                        p=source_plan(X,X[:2],n,1,F(1,2),1,1,settings=[opt])
                        self.assertEqual(p.links[0].status=="matched",n*u**d<=1 and u<=scale)

    def test_small_gap_or_support(self):
        small=F(1,2**70)
        X=[(0,),(1,)]*4
        Q=[(1-small,),(1,)]
        for b in [1,len(X)]:
            p=source_plan(X,Q,b,1,1,1,0)
            self.assertEqual(p.links[0].status,"direct")
            plan=p.draw([0]*len(X))
            if b==1:
                self.assertEqual(plan.indices,())
                self.assertEqual(plan.evaluate({}).given_pool.bias,(small,))
        Q=X[:2]
        for R in [F(1,10**160),F(1,10**1000)]:
            for k in (0,1):
                p=source_plan(X,Q,len(X),1,R,1,k)
                self.assertEqual(p.links[0].status,"direct")
                self.assertEqual(price(Q,[-1,1],len(X),len(X),R,k).gaps[0].cost,1.)
                plan=p.draw([x[0] for x in X])
                self.assertLessEqual(len(plan.indices),len(X))
                result=plan.evaluate({i:X[i][0] for i in plan.indices})
                self.assertEqual(result.given_pool.estimates,(F(1),))

    def test_manual_step_outside_numerical_level_range(self):
        for d,z,delta in [(1,F(1),F(1,2**70)),(3,F(1,10**200),F(1,3*10**200))]:
            low,x,high=(z-2*delta,)*d,(z-delta/2,)*d,(z,)*d
            X=[low,high,x,x]*2
            for a in (None,delta):
                p=source_plan(X,[low,high],8,1,2*delta,1,0,
                              settings=[Settings(delta,1,[a])])
                self.assertEqual(p.links[0].status,"matched")
                self.assertEqual(len(p.links[0].steps[0].pairs),2)

    def test_thinning_support_and_density(self):
        X=[(0,)]*8
        Z=[F(-1,2),F(1,2)]*4
        def density(x,u):
            return F(1,2) if u<F(1,2) else F(3,2)
        rng=Random(765)
        chosen=thin(X,Z,1,F(1,2),density,rng=rng)
        self.assertTrue({0,2,4,6}.issubset(chosen))
        rng=Random(765)
        self.assertEqual(chosen,tuple(j for j in range(8) if rng.randrange(1 if j%2==0 else 3)==0))
        with self.assertRaises(ValueError):
            thin(X,Z,1,1,density)
        with self.assertRaises(ValueError):
            thin(X,[3]*8,1,F(1,2),density)
        with self.assertRaises(ValueError):
            source_plan(X,[(0,),(0,)],8,1,1,1,0)
        with self.assertRaises(ValueError):
            source_plan(X,[(0,),(1,)],8,1,1,F(1,4),-1)
        with self.assertRaises(ValueError):
            source_plan(X,[(0,),(1,)],8,1,1,F(1,4),0,
                        settings=[Settings(F(1,16),1,(None,))])


class VerificationBounds(TestCase):
    def test_interval_and_cut_costs(self):
        self.assertEqual(uniform_cost([(F(),F(1))],F(),F(2)),F(1,2))
        self.assertEqual(uniform_cost([(F(2),F(1))],F(),F(2)),2)
        self.assertEqual(uniform_cost([(F(-1,2),F(1,2)),(F(1,2),F(1,2))],F(),F(2)),F(1,4))
        self.assertEqual(line_cost([(0,1),(2,-2),(3,1),(2,0)]),3)
        rng=Random(8429)
        for count in range(1,41):
            for _ in range(5):
                mass={}
                for _ in range(16):
                    k=rng.randrange(count)
                    mass[k]=mass.get(k,F())+F(1,16)
                exact=sum(abs(sum((q for i,q in mass.items() if i<j),F())-F(j,count))
                          for j in range(1,count))/F(count)
                self.assertEqual(grid_cost(mass,count,F(1)),exact)
        bins=10**17
        self.assertEqual(grid_cost({0:F(1)},bins,F(1)),F(bins-1,2*bins))
        bias,var=moment_bound(1,12,F(1),F(3),2,F(1),F())
        self.assertEqual(bias,F(11,12))
        self.assertEqual(var,48)

    def test_exact_conditional_permutation(self):
        # Distinct anchor scores at a single step. Enumerate every permutation.
        # Response functions f(x)=|x-c| and g(z)=|z-v| vary independently.
        R=F(1,2)
        t=F(1,8)
        step=F(1,4)
        scores=[F(i,128) for i in (29,30,32,34,35)]
        x=[(v,) for v in scores]+[(F(i,16),) for i in range(5)]
        q=[(0,),(1,)]
        p=source_plan(x,q,10,1,R,F(1,4),0,settings=[Settings(F(1,8),0)])
        strip=Strip(t,step,0,tuple(zip(range(5),range(5,10))))
        residuals=[F(i,128) for i in (46,50,63,78,82)]
        partner=[F(i,32) for i in (2,4,6,7,9)]
        widths=lengths(residuals)
        assigned=tuple(scores[i]+v-F(1,2) for i,v in enumerate(residuals))
        estimate=evaluate_step(p,strip,assigned+tuple(partner))
        self.assertEqual(estimate.method,"common law")
        for a,b in product([F(),F(1,4),F(1,2)],repeat=2):
            target=(uniform_cost([(b,F(1))],t+step,step/4)-
                    uniform_cost([(b,F(1))],t,step/4))
            values=[]
            for perm in permutations(range(5)):
                result=F()
                for i,j in enumerate(perm):
                    z=scores[i]+residuals[j]-F(1,2)
                    sign=int(abs(z-t-step)<=step/8)-int(abs(z-t)<=step/8)
                    change=abs(x[i][0]-a)-abs(x[i+5][0]-a)+abs(z-b)-abs(partner[i]-b)
                    result+=sign*widths[j]*16*change
                values.append(result)
            mean=sum(values)/len(values)
            var=sum((u-mean)**2 for u in values)/len(values)
            self.assertLessEqual(abs(mean-target),estimate.bias)
            self.assertLessEqual(var,estimate.variance)
        # With ties the deterministic diagnostic uses the general formula.
        tie=tuple(scores)+tuple(partner)
        self.assertEqual(evaluate_step(p,strip,tie).method,"one column")

    def test_exact_sampling_moments(self):
        x=[(F(i,8),) for i in range(4)]
        z=[F(1,8)]*4
        p=source_plan(x,[x[0],x[-1]],2,F(1,4),1,1,0)
        w=(F(-1,4),F(-3,4),F(1,2),F(1,2))
        ob=Observation(w,F(),F(),F(),())
        class FixedRandom:
            def __init__(self,pp,nn):
                self.data=iter((pp,nn))
            def randrange(self,total):
                j=next(self.data)
                if total!=4:
                    raise ValueError("unexpected integer mass")
                return j
        trials=[]
        for a,b in product(range(4),repeat=2):
            item=buy(p,z,ob,2,FixedRandom(a,b))
            self.assertEqual(len(item.actual),2)
            for e in product((-1,1),repeat=4):
                trials.append(sum(c*(x[i][0]+F(e[i],4)) for i,c in item.actual))
        target=sum(v*r[0] for v,r in zip(w,x))
        self.assertEqual(sum(trials)/len(trials),target)
        self.assertLessEqual(sum((v-target)**2 for v in trials)/len(trials),item.noise)


class Pipeline(TestCase):
    def test_all_column_modes_and_fallback(self):
        for short,kappa,method in [(True,F(1,8),"two columns"),
                                   (False,F(1,8),"one column"),
                                   (False,0,"common law")]:
            X,Z,Q,opt=fixture(short)
            p=source_plan(X,Q,24,F(1,32),F(1,2),F(1,2),kappa,settings=[opt])
            plan=p.draw(Z,rng=Random(17))
            ob=plan.purchases[0].observation
            self.assertEqual(ob.details,("matched",method,method))
            self.assertEqual(sum(ob.weights),0)
            self.assertLessEqual(len(plan.indices),24)
            y={i:X[i][0]+Z[i] for i in plan.indices}
            result=plan.evaluate(y)
            self.assertEqual(result,plan.evaluate({i:10**130+a for i,a in y.items()}))
            self.assertLessEqual(result.given_sources.bias[0],result.given_pool.bias[0])
            self.assertFalse(result.given_sources.passes([0])[0])
            for a,b in product([F(),F(1,4),F(1,2)],repeat=2):
                mu=[abs(x[0]-a)+abs(z-b) for x,z in zip(X,Z,strict=True)]
                target=abs(Q[1][0]-a)-abs(Q[0][0]-a)
                self.assertLessEqual(abs(sum(v*y for v,y in zip(ob.weights,mu))-target),
                                     ob.fixed)
        X,Z,Q,opt=fixture(True)
        p=source_plan(X,Q,64,F(1,32),F(1,2),F(1,2),0,settings=[opt])
        missing=observe(p,p.links[0],p.y)
        self.assertIn("fallback after empty proxy rectangle",missing.details)
        self.assertEqual(missing.fixed,missing.calibrated)
        X0=[(0,)]*64
        p0=source_plan(X0,Q,64,F(1,32),F(1,2),F(1,2),0,settings=[opt])
        self.assertEqual(p0.links[0].status,"no joint matching")
        with self.assertRaises(ValueError):
            p0.draw([1]*64)

    def test_small_budget_and_grid(self):
        x,z,q,opt=fixture(False)
        p=source_plan(x,q,1,1,F(1,2),1,0)
        plan=p.draw(z)
        self.assertEqual(plan.indices,())
        self.assertFalse(plan.evaluate({}).given_sources.passes([0])[0])
        grid=[F(i,4) for i in range(-2,3)]
        # Fixed terminal roles give the four links repeated access.
        a=[(v,) for v in grid for _ in range(8)]
        source=source_plan(a,[(v,) for v in grid],40,F(1,4096),1,F(1,4),0,
                           settings=[Settings(F(1,16),0)]*4)
        plan=source.draw([0]*len(a),rng=Random(5831))
        obs={i:abs(a[i][0]) for i in plan.indices}
        result=plan.evaluate(obs)
        self.assertTrue(result.given_pool.region().contains_only(turns(grid)))
        self.assertFalse(result.given_sources.region().contains_only(turns(grid,inverted=True)))

    def test_flat_rival_for_both_turns(self):
        for sign in (1,-1):
            count,out=bridge_example.check(8192,sign)
            self.assertEqual(count,18432)
            self.assertEqual(out[0][0],(sign*F(27,128),0))
            self.assertEqual(out[0][0],out[1][0])
            self.assertGreater(out[0][1][0],F(27,128))
            self.assertLess(sum(out[1][1]),F(27,128))
            self.assertEqual((out[0][2],out[1][2]),(False,True))
