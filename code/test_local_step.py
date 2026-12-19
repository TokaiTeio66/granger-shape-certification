"""Independent checks of the preliminary fit, fresh pairs and label budget."""
from fractions import Fraction as F
from random import Random
from unittest import TestCase
from dataclasses import replace
from local_step import (archive,Density,Local,local_weights,
                        purchase,evaluate,example)
from calibration import lengths


class LocalComparisons(TestCase):
    def test_long_pair_uniform_difference(self):
        x=[]
        pairs=[]
        for j in range(16):
            z=F(2*j+1,8)-2
            pairs.append((len(x),len(x)+1))
            x.extend([(0,z),(5,5)])
        t=Density(-1,1,(-1,1))
        w=local_weights(x,0,t,Local((),tuple(pairs),0))
        # Constant source discrepancy cancels, g(z)=3z.
        self.assertEqual(evaluate(w,lambda i:10**20+2*x[i][0]+3*x[i][1]),3)

    def test_short_pair_transpose(self):
        # Four cells, each missing a different destination. Verify the direct
        # common-neighbor averages, independently of the transpose algorithm.
        x=[]
        bins=[F(2*i-3,4) for i in range(4)]
        edge={}
        cells=[]
        for i,a in enumerate(bins):
            for j,b in enumerate(bins):
                if i==j:
                    continue
                edge[i,j]=(len(x),len(x)+1)
                cells.append(edge[i,j])
                x.extend([(0,a),(0,b)])
        fresh=[]
        for i,j in ((0,1),(2,3),(2,0),(1,3),(0,2)):
            fresh.append((len(x),len(x)+1))
            x.extend([(0,bins[i]),(0,bins[j])])
        t=Density(-1,1,(-3,1,1,1))
        spec=Local(tuple(cells),tuple(fresh),4)
        w=local_weights(x,0,t,spec)
        label=lambda i:F(7*i*i-3*i+5,13)
        def D(i,j):
            l,r=edge[i,j]
            return label(l)-label(r)
        p=[]
        for i in range(4):
            value=F(0)
            for j in range(4):
                valid=[u for u in range(4) if u!=i and u!=j]
                value+=sum(D(i,u)-D(j,u) for u in valid)/(4*len(valid))
            p.append(value)
        manual=sum(a*z for a,z in zip(p,t.height))/2
        vols=lengths([(x[i][1]+2)/4 for i,j in fresh])
        for v,(i,j) in zip(vols,fresh):
            l,r=bins.index(x[i][1]),bins.index(x[j][1])
            manual+=4*v*t.height[l]*(label(i)-label(j)-p[l]+p[r])
        self.assertEqual(evaluate(w,label),manual)
        with self.assertRaises(ValueError):
            local_weights(x,0,t,replace(spec,pilot=tuple(cells[1:])))

    def test_position_checks(self):
        rows,t,g=example()
        for bad in (replace(g,correction=(g.pilot[0],)),
                    replace(g,min_partners=11),
                    replace(g,min_edge=2),
                    replace(g,cells=0),
                    replace(g,correction=((1,len(rows)),))):
            with self.assertRaises(ValueError):
                local_weights(rows,0,t,bad)
        with self.assertRaises(ValueError):
            archive([(1,4)])
        with self.assertRaises(ValueError):
            Density(-2,1,(1,2,-2))
        with self.assertRaises(ValueError):
            local_weights(rows,9,t,g)

    def test_linear_correction_and_intercept(self):
        x,t,p=example()
        for branch in (1,-1):
            target=replace(t,height=tuple(branch*y for y in t.height))
            w=local_weights(x,0,target,p)
            for a in (F(0),F(1),F(-5,8)):
                y=lambda i:F(10**40)+a*x[i][1]
                self.assertEqual(evaluate(w,y),a*branch)
            # The correction loss of 1/4 cancels the pilot discrepancy.
            pil=sum(target.height[i]*x[6*i][1] for i in range(4))/2
            self.assertEqual(pil,branch*F(3,4))
            self.assertTrue(any(i>=24 for i in w))
            self.assertEqual(sum(w.values()),0)

    def test_pay_once(self):
        rows,target,spec=example()
        w=local_weights(rows,0,target,spec)
        with self.assertRaises(ValueError):
            purchase(w,1)
        for b in (2,3,6,12,24,40):
            visited=set()
            def fetch(i):
                self.assertNotIn(i,visited)
                visited.add(i)
                return rows[i][1]+10**25
            sel=purchase(w,b,Random(347))
            result=evaluate(sel,fetch)
            self.assertEqual(visited,set(sel))
            self.assertLessEqual(len(visited),b)
            self.assertEqual(result,sum(c*rows[i][1] for i,c in sel.items()))
            if b>=len(w):
                self.assertEqual(result,1)
