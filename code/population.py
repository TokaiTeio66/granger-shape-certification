"""A simultaneous average-risk rule for a predeclared finite law.

All directions and allowances are fixed before seeing the histories.  The
observed atom indices determine centered sampling weights, never the radii.
The unconditional statement requires independent draws from the given law
(or independent rows whose marginals sum to the supplied measure).
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import accumulate
from math import lcm
from numbers import Integral

from design import (Design,check_inputs,reduce_matrix,direction_counts,
                    information_inverse)
from modulus import solve
from shapes import Geometry, pair_row, turns
from verify import DEN,measure,number,checked_float,proxy_blocks,verify_candidates


def centered_sampler(weights,observed):
    """Encode d_i - mean(d) as integers divided by one common denominator."""
    values=[weights[int(j)] for j in observed]
    mean=sum(values,F())/len(values)
    den=mean.denominator
    for x in weights:
        den=lcm(den,x.denominator)
    integer=[int((x-mean)*den) for x in values]
    if sum(integer) or any(m!=den*(x-mean) for m,x in zip(integer,values,strict=True)):
        raise ArithmeticError('incorrect sample centering')
    plus=tuple(accumulate(max(u,0) for u in integer))
    minus=tuple(accumulate(max(-u,0) for u in integer))
    return (plus,minus),den


@dataclass(frozen=True)
class KnownDesign:
    masses: tuple
    weights: tuple
    contrasts: tuple
    b: int
    certificates: tuple
    directions: tuple
    counts: tuple
    inverse: tuple
    leverages: tuple
    bound: F
    geometry: Geometry

    @property
    def N(self):
        return int(sum(self.masses))

    def draw(self,observed,rng=None):
        """Purchase plan for one full length-N sequence of support indices.

        Index the unique purchased labels by row in this sequence.  Never
        replace the sequence or redraw after inspecting labels or counts.
        """
        return self.bind(observed).draw(rng)

    def bind(self,observed):
        """Evaluate the predeclared weight functions on an observed sequence."""
        observed=tuple(observed)
        if len(observed)!=self.N or any(not isinstance(i,Integral) or isinstance(i,bool)
                or not 0<=i<len(self.masses) for i in observed):
            raise ValueError('one support index per observed history required')
        samplers,dens=zip(*(centered_sampler(w,observed) for w in self.weights))
        return Design(self.contrasts,self.b,self.certificates,self.directions,
                      self.counts,self.inverse,self.leverages,samplers,
                      self.bound,self.geometry,dens)


def known_design(X,Z,masses,Q,A,b,sigma,L=1.,G=1.):
    """Before data collection, provide support, expected counts N p and queries."""
    pi=measure(masses,len(X))
    n=int(sum(pi))
    sigma,L=map(checked_float,(sigma,L))
    X,Z,Q,A=check_inputs(X,Z,Q,A,b,sigma,L,G,N=n)
    b=int(b)
    certs=[]
    for a in A:
        args=(X,Z,Q,a,b,sigma,L,G)
        certs.append(verify_candidates(solve(*args,masses=pi),*args,masses=pi))
    pivots=reduce_matrix(A,len(Q))[1]
    x=tuple(tuple(a[j]/c.upper for j in pivots) for a,c in zip(A,certs))
    counts=direction_counts(x)
    inv,leverage=information_inverse(x,counts)
    L,sigma=map(number,(L,sigma))
    span=lambda pts:max(max(v)-min(v) for v in zip(*pts))
    diameter=L*span([tuple(map(number,row)) for row in X])
    diameter+=sum(g*span(col) for g,col in proxy_blocks(Z,G))
    weights=[]
    bound=F()
    for prob,c,h in zip(counts,certs,leverage,strict=True):
        # Aggregated w_j dPi divided by the mass gives the weight function.
        weights.append(tuple(F(v,DEN)/p for v,p in zip(c.integer_weights,pi,strict=True)))
        if b==1:
            continue
        l1=F(sum(map(abs,c.integer_weights)),DEN)
        l2sq=c.squared_noise/sigma**2
        one=2*(c.bias**2+(diameter**2+sigma**2)*l2sq)
        pair=(diameter**2+2*sigma**2)*(l1**2+l2sq)
        bound+=F(prob,sum(counts))*(one+h*pair/(b//2))/c.upper**2
    if b==1:
        bound=max(F(1),diameter/(2*sigma))**2
    return KnownDesign(pi,tuple(weights),A,b,tuple(certs),x,counts,inv,leverage,
                       bound,Geometry.build(A,Q,L))


def example():
    # A deterministic sequence and seed for a reproducible software check.
    from random import Random
    levels=[-1,0,1]
    Q=[[s] for s in levels]
    X=Q+Q
    Z=[[0,0]]*3+[[0,1]]*3
    N=8192
    pi=[F(N,6)]*6
    A=[pair_row(3,i,1) for i in (0,2)]
    trial=known_design(X,Z,pi,Q,A,N,F(1,32),G=F(1,16))
    observed=[i%6 for i in range(N)]
    plan=trial.draw(observed,Random(21))
    labels={i:10**20+abs(X[observed[i]][0]) for i in plan.indices}
    decision=plan.evaluate(labels,F(1,10))
    print('N',N,'purchases',len(labels))
    print('estimates',tuple(round(float(x),6) for x in decision.estimates))
    print('simultaneous radii',tuple(round(float(x**F(1,2)),6) for x in decision.radius_sq))
    region=decision.region()
    print('U',region.contains_only(turns(levels)))
    print('inverted U',region.contains_only(turns(levels,inverted=True)))


if __name__=='__main__':
    example()
