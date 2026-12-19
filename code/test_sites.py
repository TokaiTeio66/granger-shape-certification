"""Exact, small enumerations for the known binary-proxy design."""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from random import Random
from unittest import TestCase

from sites import (A,K,N,QUERY,TREAT,AXIS,LANDMARKS,GRIDS,R,draw,bounds,rival,
                   site_coordinates,coordinates,boundary_rivals)
from verify import max_distance


def archive():
    return list(zip(QUERY,TREAT,strict=True))+[(i,i%2) for i in range(N-3)]


class SiteTests(TestCase):
    def test_finite_bounds(self):
        results=bounds()
        self.assertEqual(2*A+3,163)
        self.assertLess(results['shortage'],F(1,4000))
        self.assertEqual(results['variance'],F(176719,104202240))
        self.assertLess(results['size'],F(1,10))
        self.assertGreater(results['average_power'],F(975,1000))
        self.assertGreater(1-F(1,4000)-2*results['variance']/(results['variance']+F(9,64)),F(975,1000))
        self.assertLess(results['pool_power_at_witness'],F(101,1000))
        self.assertEqual(results['pool_power_at_witness']-F(1,10),F(511,524288))

    def test_report_and_strict_sign(self):
        D=archive()
        selected=draw(D,rng=Random(52))
        self.assertEqual(len(set(selected.indices)),163)
        for sign in (1,-1):
            f1,f0,error=rival(D,sign)
            self.assertEqual(error,0)
            labels={i:10**50+f1[D[i][0]] for i in selected.indices}
            self.assertTrue(all(y==10**50+f0[D[i][0]]+sign*F(1,2)*D[i][1]
                                for i,y in labels.items()))
            self.assertTrue(selected.report(labels,sign))
            self.assertFalse(selected.report(labels,-sign))
            for i in selected.indices:
                labels[i]+=F(2,3)*D[i][1]
            self.assertTrue(selected.report(labels,sign))
            labels[selected.queries[0]]-=sign*F(3,8)
            self.assertFalse(selected.report(labels,sign))
        for wrong in [True,1.0,-1.0,None]:
            with self.assertRaises(ValueError):
                rival(D,wrong,F(1,3))
            with self.assertRaises(ValueError):
                selected.report({},wrong)
        bad=D.copy()
        bad[0]=('-',0)
        with self.assertRaises(ValueError):
            draw(bad)
        with self.assertRaises(ValueError):
            draw(D[:-1])
        bad=D.copy()
        bad[0]=bad[-1]
        self.assertFalse(draw(bad).report({}))
        self.assertEqual(draw(D[:3]+[(2,0)]*(N-3)).indices,())

    def test_minority_and_spacing(self):
        Q=dict(zip(QUERY,((x,)*25 for x in (-F(3,4),F(),F(3,4))),strict=True))
        I=[0,1,15,2**20,K-1]
        Q.update({x:site_coordinates(x) for x in I})
        D=archive()[:3]+[(I[j%5],j%2) for j in range(N-3)]
        for sign in (1,-1):
            for rho in (F(1,2),F(1,4),F(1,2**50)):
                f1,f0,value=rival(D,sign,rho)
                for x,y in combinations(Q,2):
                    for f in (f1,f0):
                        self.assertLessEqual(abs(f[x]-f[y]),max_distance(Q[x],Q[y]))
                self.assertTrue(all(f0[q]==0 for q in QUERY))
                bad=sum(min(D.count((i,z)) for z in (0,1)) for i in I)
                self.assertEqual(value,rho*rho*bad)
        with self.assertRaises(ValueError):
            site_coordinates(K)

    def test_joint_law_saturated_margins(self):
        landmarks=[(q,int(q!='0')) for q in LANDMARKS]
        I=[0,1,2,15,2**20,K-1]
        D=landmarks+[(I[j%6],(j//6)%2) for j in range(N-len(landmarks))]
        for grid,keys in GRIDS.items():
            for sign,rho in product((-1,1),(F(1,2),F(1,4),F(1,2**50))):
                f,g,h,k,z=boundary_rivals(D,grid,sign,rho)
                self.assertEqual(z,rho**2*sum(min(D.count((i,j)) for j in (0,1)) for i in I))
                for u in (f,h):
                    for a,b in combinations(u,2):
                        self.assertLessEqual(abs(u[a]-u[b]),max_distance(coordinates(a),coordinates(b)))
                self.assertEqual(min(sign*f[q] for q in (keys[0],keys[2])),R-rho)
                self.assertEqual(min(sign*h[q] for q in (keys[0],keys[2])),R)
                self.assertEqual((g,k),(sign*rho,0) if grid=="axis" else (0,-sign*rho))
                f1,f0,_=rival(D,sign,rho)
                for u in (f1,f0):
                    for a,b in combinations(u,2):
                        self.assertLessEqual(abs(u[a]-u[b]),max_distance(coordinates(a),coordinates(b)))
        for i in I:
            v=coordinates(i)
            self.assertEqual(v[0],-v[-1])
            self.assertEqual(max_distance(v,coordinates('0')),F(1,4))
            self.assertEqual(min(max_distance(v,coordinates(q)) for q in ('a-','a+')),F(1,2))
            self.assertEqual([max_distance(v,coordinates(q)) for q in ('-','+')],[1,1])

    def test_fixed_and_pool_dependent_roles(self):
        landmarks=[(q,int(q!='0')) for q in LANDMARKS]
        for grid in GRIDS:
            for sign in (-1,1):
                models=[]
                for flip in (0,1):
                    D=landmarks+[(j,(j+flip)%2) for j in range(N-len(landmarks))]
                    p=draw(D,Random(17),grid=grid)
                    self.assertEqual(len(p.indices),163)
                    self.assertEqual(tuple(D[i][0] for i in p.queries),GRIDS[grid])
                    f,g,h,k,err=boundary_rivals(D,grid,sign)
                    models.append((f,h))
                    self.assertEqual(err,0)
                    # Agreement of ALL means, including both unused endpoints.
                    self.assertTrue(all(f[x]+g*z==h[x]+k*z for x,z in D))
                    y={i:10**70+f[D[i][0]]+g*D[i][1] for i in p.indices}
                    self.assertEqual(p.report(y,sign,departure=True),grid=="diagonal")
                    # Fixed alternative with constant site response, zero nuisance.
                    u={i:sign*(F(0) if D[i][0]=='0' else F(1,4)) for i in p.indices}
                    self.assertTrue(p.report(u,sign,departure=True))
                    for i in (p.queries[0],p.queries[2]):
                        u[i]=sign*(R-F(3,16))
                    self.assertFalse(p.report(u,sign,departure=True))
                    u[p.queries[0]]-=sign*F(1,10**30)
                    self.assertTrue(p.report(u,sign,departure=True))
                self.assertEqual(models[0][0]==models[1][0],grid=="diagonal")
                self.assertEqual(models[0][1]==models[1][1],grid=="axis")
        with self.assertRaises(ValueError):
            draw(archive(),grid="both")
        with self.assertRaises(ValueError):
            boundary_rivals(archive(),"both")
        self.assertFalse(draw(archive(),grid='axis').report({},departure=True))

    def test_direction_bounds(self):
        b=bounds()
        self.assertLess(b['departure_average_size'],F(1,10))
        self.assertLess(b['axis_conditional_size'],F(8,1000))
        self.assertGreater(b['departure_average_power'],F(982,1000))
        self.assertGreater(b['no_conflict_probability_lower'],F(999,1000))
        self.assertLess(3*F(9,10)**512+2*F(1,8100),F(1,4000))
        self.assertGreater(1-F(1,4000)-b['variance']/(b['variance']+F(25,256)),F(982,1000))

    def test_sampling_without_replacement(self):
        # Exact variance after conditioning on the site labels' two counts.
        for m in range(4,8):
            f=[F(i*i,2*m*m) for i in range(m)]
            v=sum((x-sum(f)/m)**2 for x in f)/(m-1)
            for n in (1,2):
                diff=[]
                for left in combinations(range(m),n):
                    other=sorted(set(range(m))-set(left))
                    for right in combinations(other,n):
                        diff.append(sum(f[i]-f[j] for i,j in zip(left,right))/n)
                self.assertEqual(len(diff),comb(m,n)*comb(m-n,n))
                self.assertEqual(sum(diff),0)
                self.assertEqual(sum(x*x for x in diff)/len(diff),2*v/n)
                self.assertLessEqual(v,F(m,16*(m-1)))

    def test_conflict_probability(self):
        for k in (1,2,4,7):
            cases=list(product(range(k),range(2)))
            conflicts=sum(x==y and u!=v for (x,u),(y,v) in product(cases,repeat=2))
            self.assertEqual(F(conflicts,4*len(cases)**2),F(1,8*k))
