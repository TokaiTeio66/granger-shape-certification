"""Linear weights for one local comparison in Appendix B.2 (Correction on fresh pairs).

Rational illustration in coordinates where a unit is sqrt(3)*delta/2.
Noise has support [-2,2]. Supply the disjoint groups fixed by the source
design in advance. No labels are used in computing weights. This module
computes no risk threshold.
"""
from dataclasses import dataclass
from bisect import bisect_right
from collections import defaultdict
from fractions import Fraction as F
from itertools import accumulate
from math import lcm
from numbers import Integral
from random import SystemRandom
from calibration import lengths
from verify import number


def integer(x):
    if not isinstance(x,Integral) or isinstance(x,bool) or x<0:
        raise ValueError("nonnegative integer required")
    return int(x)


def centered(w):
    out={i:number(v) for i,v in w.items() if v}
    if sum(out.values()):
        raise ArithmeticError("intercept leakage")
    return out


@dataclass(frozen=True)
class Density:
    """Signed histogram on a real interval with equal length cells."""
    left: F
    right: F
    height: tuple

    def __post_init__(self):
        object.__setattr__(self,"left",number(self.left))
        object.__setattr__(self,"right",number(self.right))
        object.__setattr__(self,"height",tuple(map(number,self.height)))
        if not self.height or self.left>=self.right or sum(self.height):
            raise ValueError("a nonempty signed histogram of mass zero is required")

    @property
    def width(self):
        return (self.right-self.left)/len(self.height)

    def value(self,z):
        if not self.left<=z<=self.right:
            return F()
        ix=min(len(self.height)-1,(number(z)-self.left)//self.width)
        return self.height[ix]

    def integral(self,lo,hi):
        lo,hi=map(number,(lo,hi))
        if lo>hi:
            raise ValueError("reversed interval")
        return sum((v*max(0,min(hi,x+self.width)-max(lo,x))
                    for x,v in ((self.left+i*self.width,y)
                                for i,y in enumerate(self.height))),F())


def archive(rows):
    """rows[i] = (normalized score, normalized proxy)."""
    rows=tuple((number(x),number(z)) for x,z in rows)
    if not rows or any(abs(z-x)>2 for x,z in rows):
        raise ValueError("empty archive or proxy outside support")
    return rows


def check_positions(rows,ids):
    ids=[integer(i) for i in ids]
    if len(set(ids))!=len(ids) or any(i>=len(rows) for i in ids):
        raise ValueError("all input groups must use disjoint valid positions")


@dataclass(frozen=True)
class Local:
    pilot: tuple           # directed pairs, fixed using sources alone
    correction: tuple
    cells: int             # 0 for no preliminary fit
    min_edge: int=1
    min_partners: int=1

    def ids(self):
        return tuple(i for group in (self.pilot,self.correction)
                     for pair in group for i in pair)


def local_weights(rows,j,target,groups):
    """Weights for the integral of g(j+z) against target(z).

    The caller sets the matching distance and count thresholds in advance.
    In the short case both members must cover the target interval.
    """
    rows=archive(rows)
    j=number(j)
    b=integer(groups.cells)
    check_positions(rows,groups.ids())
    lo,hi=target.left,target.right
    if hi-lo< F(1,4) or hi-lo>3:
        raise ValueError("target interval outside the comparison range")
    def z(i):
        return rows[i][1]-j

    def covers(i):
        x=rows[i][0]-j
        return x-2<=lo and hi<=x+2
    for h,t in tuple(groups.pilot)+tuple(groups.correction):
        if not covers(h) or (b and not covers(t)):
            raise ValueError("target not covered by a required support")
    if not b and groups.pilot:
        raise ValueError("a long comparison has no preliminary fit")
    def cell(x):
        if lo<=x<=hi:
            return min(b-1,b*(x-lo)//(hi-lo))
        return None

    # Fill the count table and test all row quotas before computing weights.
    neighbors=[set() for _ in range(b)]
    edges=defaultdict(list)
    if b:
        threshold=integer(groups.min_edge)
        if not threshold:
            raise ValueError("positive count needed")
        for h,t in groups.pilot:
            r,s=cell(z(h)),cell(z(t))
            if r is not None and s is not None:
                edges[r,s].append((h,t))
        for (r,s),data in edges.items():
            if len(data)>=threshold:
                neighbors[r].add(s)
        if any(4*len(ns)<3*b for ns in neighbors):
            raise ValueError("insufficient preliminary coverage")
    selected=[(i,t) for i,t in groups.correction if not b or lo<=z(t)<=hi]
    if len(selected)<max(1,integer(groups.min_partners)):
        raise ValueError("insufficient correction pairs")
    # Coefficients of P_s from integration and the fresh correction.
    cs=[target.integral(lo+(hi-lo)*i/b,lo+(hi-lo)*(i+1)/b) for i in range(b)]
    volumes=lengths([(rows[i][1]-rows[i][0]+2)/4 for i,_ in selected])
    out=defaultdict(F)
    for (i,t),v in zip(selected,volumes,strict=True):
        weight=4*v*target.value(z(i))
        if not weight:
            continue
        out[i]+=weight
        out[t]-=weight
        if b:
            cs[cell(z(i))]-=weight
            cs[cell(z(t))]+=weight
    if sum(cs):
        raise ArithmeticError("correction did not preserve mass")
    # Apply the transpose of the common-neighbor averaging operation.
    coefs=defaultdict(F)
    for r in range(b):
        for s in range(r+1,b):
            use=neighbors[r]&neighbors[s]
            coef=(cs[r]-cs[s])/(b*len(use))
            for dest in use:
                coefs[r,dest]+=coef
                coefs[s,dest]-=coef
    for key,val in coefs.items():
        data=edges[key]
        for i,t in data:
            out[i]+=val/len(data)
            out[t]-=val/len(data)
    return centered(out)


def purchase(weights,budget,rng=None):
    """Select all paid positions before querying labels, as in Appendix A.2."""
    w=centered(weights)
    n=integer(budget)
    if len(w)<=n:
        return w
    if n<2:
        raise ValueError("insufficient budget")
    rng=SystemRandom() if rng is None else rng
    den=lcm(*(z.denominator for z in w.values()))
    ids=tuple(sorted(w))
    total=sum(z for z in w.values() if z>0)
    pairs=n//2
    result=defaultdict(F)
    for sign in (1,-1):
        mass=tuple(accumulate(max(0,int(sign*w[i]*den)) for i in ids))
        for _ in range(pairs):
            i=ids[bisect_right(mass,rng.randrange(mass[-1]))]
            result[i]+=sign*total/pairs
    return centered(result)


def evaluate(selected,fetch):
    """Fetch each distinct purchased label once."""
    selected=centered(selected)
    return sum((w*number(fetch(i)) for i,w in selected.items()),F())


def example():
    """A short step on 40 rows. Each pilot cell has three destinations."""
    rows=[]
    pilot=[]
    centers=tuple(F(2*j-3,4) for j in range(4))
    for i,x in enumerate(centers):
        for j,y in enumerate(centers):
            if i!=j:
                pilot.append((len(rows),len(rows)+1))
                rows.extend([(0,F(3,4)*x),(0,F(3,4)*y)])
    fresh=[]
    for j in range(8):
        fresh.append((len(rows),len(rows)+1))
        rows.extend([(0,F(2*j-7,4)),(0,centers[0])])
    target=Density(-1,1,(-1,-1,1,1))
    return tuple(rows),target,Local(tuple(pilot),tuple(fresh),4)


def demo():
    rows,target,spec=example()
    weights=local_weights(rows,0,target,spec)
    paid=purchase(weights,len(rows))
    # Pilot cell means are 3/4 of the four cell centers up to a constant.
    # Exact midpoint integration is enough for this linear example.
    centers=[F(2*i-3,4) for i in range(4)]
    pilot=sum(target.height[i]*rows[6*i][1] for i in range(4))/2
    truth=sum(target.height[i]*centers[i] for i in range(4))/2
    value=evaluate(paid,lambda i:10**23+rows[i][1])
    if value!=truth or (pilot,truth)!=(F(3,4),F(1)):
        raise ArithmeticError("local comparison failed")
    print("rows",len(rows),"pilot",pilot,"corrected",value,"target",truth,
          "nonzero weights",len(paid))


if __name__=="__main__":
    demo()
