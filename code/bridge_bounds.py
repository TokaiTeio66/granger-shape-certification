"""Finite bounds for disjoint steps of the average proxy construction.

All assignments depend on the sources alone. Read BRIDGE.md for the
confidence accounting and definitions. Returned pair weights estimate the
proxy change from the lower interval to the higher one.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from calibration import lengths,step_coordinates,short_step,long_step
from verify import max_distance


def uniform_cost(pairs,center,width):
    """W1 against a continuous uniform interval, with a probability as input."""
    a=center-width/2
    result=F()
    if width<=0:
        raise ValueError("positive interval width required")
    for z,weight in sorted(pairs):
        if weight<0:
            raise ArithmeticError("negative quadrature weight")
        b=a+weight*width
        result+=((b-z)*abs(b-z)-(a-z)*abs(a-z))/(2*width)
        a=b
    if a!=center+width/2:
        raise ArithmeticError("weights do not sum to one")
    return result


def line_cost(pairs):
    """KR norm of signed masses on the line, including duplicated sites."""
    total=cost=prev=F()
    for z,v in sorted(pairs):
        cost+=abs(total)*(z-prev)
        total+=v
        prev=z
    if total:
        raise ArithmeticError("unbalanced measure")
    return cost


def grid_cost(masses,bins,width):
    """W1 between empirical and uniform cell centers without a dense grid."""
    if sum(masses.values(),F())!=1:
        raise ArithmeticError("cell masses")
    # At cut k=1..bins-1 the target CDF is k/bins. Between occupied
    # cells the empirical CDF is constant. Sum absolute differences exactly.
    if any(i<0 or i>=bins for i in masses):
        raise ArithmeticError("invalid cell index")
    def segment(low,high,c):
        if high<low:
            return F()
        mid=max(low-1,min(high,(c*bins).__floor__()))
        def piece(i,j):
            if j<i:
                return F()
            return (j-i+1)*c-F((i+j)*(j-i+1),2*bins)
        return piece(low,mid)-piece(mid+1,high)
    active=F()
    last=1
    loss=F()
    for i in sorted(masses):
        loss+=segment(last,i,active)
        last=i+1
        active+=masses[i]
    loss+=segment(last,bins-1,active)
    return loss*width/bins


def moment_bound(e,n,M,K,H,lower,kappa):
    """Mean error and variance from the column calculation in BRIDGE.md."""
    if e not in (1,2) or n<1 or not 0<lower<=1 or not 0<=kappa<=1:
        raise ValueError("invalid column specification")
    c=F(6)/lower
    return (4*e*c**e*kappa*M+e*(K+4*H*M)/(lower*n),
            16*e*M**2*c**(2*e)/n)


@dataclass(frozen=True)
class Estimate:
    signed: tuple
    bias: F
    variance: F
    method: str


def assign(z,start,w):
    """Return the high/low sign and the within-interval unit coordinate."""
    x=(z-start)/w
    if 0<=x<=1:
        return -1,x
    if 4<=x<=5:
        return 1,x-4
    return 0,None


def short(p,strip,uv,starts,w):
    n=len(strip.pairs)
    bins=strip.bins
    width=strip.step/4
    signed=short_step(uv,starts,w,bins)
    if signed is None:
        return None
    a,b=zip(*uv,strict=True)
    pa,pb=lengths(a),lengths(b)
    factor=1/(2*w*w)
    max_r=F()
    correction=F()
    cells=[defaultdict(F),defaultdict(F)]
    for j,(i,k) in enumerate(strip.pairs):
        u,v=uv[j]
        delta=max_distance(p.X[i],p.X[k])
        max_r=max(delta,max_r)
        s,x=assign(u,starts[j][0],w)
        t,y=assign(v,starts[j][1],w)
        if s*t!=-1:
            if signed[j]:
                raise ArithmeticError("failed pair contributes weight")
            continue
        if s*signed[j]<0:
            raise ArithmeticError("wrong orientation")
        xy=(x,y) if s==1 else (y,x)
        old=factor*n*pa[j]*pb[j]
        correction+=abs(abs(signed[j])-old)*(p.L*delta+p.G*width/bins)
        for l,value in enumerate(xy):
            cells[l][min(bins-1,int(value*bins))]+=abs(signed[j])
    correction+=p.G*sum(grid_cost(block,bins,width) for block in cells)
    M=factor*(p.L*max_r+p.G*width/bins)
    bias,var=moment_bound(2,n,M,factor*2*p.R*p.G,2*(bins+1),p.lower,p.kappa)
    return Estimate(signed,correction+bias,var,"two columns")


def permutation(p,strip,Z,u,starts,w):
    """Common-law refinement, conditional on unordered anchor residuals."""
    n=len(u)
    if len(set(u))!=n:
        # Under the stated densities a tie is null. The general bound
        # avoids assigning ranks to tied observations in a diagnostic run.
        return None
    mass=lengths(u)
    width=strip.step/4
    @lru_cache(maxsize=256)
    def by_level(score,partner,start):
        # The conditional variance bound is quadratic in the distance
        # contribution. Keep its three coefficients, avoiding a fresh pass
        # over all permutations for repeated score pairs.
        selected={-1:[],1:[]}
        a=b=c=F()
        for value,m0 in zip(u,mass,strict=True):
            sign,_=assign(value,start,w)
            if sign:
                z=score+p.R*(2*value-1)
                m=m0/w
                selected[sign].append((z,m))
                diff=p.G*abs(z-partner)
                a+=m*m
                b+=2*m*m*diff
                c+=m*m*diff**2
        low=sum((m for z,m in selected[-1]),F())
        high=sum((m for z,m in selected[1]),F())
        proxy=F()
        for sign,total in ((-1,low),(1,high)):
            center=strip.start+(strip.step if sign==1 else 0)
            if total:
                proxy+=p.G*total*uniform_cost(((z,m/total) for z,m in selected[sign]),
                                              center,width)
            proxy+=p.G*abs(total-1)*(abs(center-partner)+width/2)
        return abs(high-low),proxy,a,b,c

    bias=variance=F()
    for i,(left,right) in enumerate(strip.pairs):
        dist=p.L*max_distance(p.X[left],p.X[right])
        gap,proxy,a,b,c=by_level(p.y[left],Z[right],starts[i])
        bias+=gap*dist+proxy
        variance+=a*dist**2+b*dist+c
    return bias/n,variance/(n-1) if n>1 else F()


def evaluate_step(p,strip,Z):
    cols=2 if strip.bins else 1
    pairs=strip.pairs
    if not pairs:
        raise ValueError("empty planned step")
    for j in range(cols):
        scores=[p.y[ij[j]] for ij in pairs]
        if 3*(max(scores)-min(scores))**2>p.R**2:
            raise ValueError("within-column variation assumptions do not apply")
    def position(i):
        return step_coordinates(p.y[i],Z[i],strip.start,strip.step,p.R)
    uv=tuple(tuple(position(i) for i in pair[:cols]) for pair in pairs)
    w=strip.step/(8*p.R)
    if any(t[2]!=w for row in uv for t in row):
        raise ArithmeticError("inconsistent width")
    if cols==2:
        return short(p,strip,[(a[0],b[0]) for a,b in uv],
                     [(a[1],b[1]) for a,b in uv],w)
    u=[a[0] for a, in uv]
    starts=[a[1] for a, in uv]
    signed=long_step(u,starts,w)
    if p.kappa==0:
        result=permutation(p,strip,Z,u,starts,w)
        if result is not None:
            return Estimate(signed,*result,"common law")
    end=strip.start+strip.step
    envelope=max(p.L*max_distance(p.X[i],p.X[k])+
                 p.G*(max(abs(strip.start-Z[k]),abs(end-Z[k]))+strip.step/8)
                 for i,k in pairs)
    bias,var=moment_bound(1,len(pairs),envelope/w,2*p.R*p.G/w,4,p.lower,p.kappa)
    return Estimate(signed,bias,var,"one column")
