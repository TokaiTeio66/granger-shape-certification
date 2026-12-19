"""Two-model margin Psi(t), Appendix A.5, for small finite designs.

The null and alternative each obey the original source slope constraints.
Use budget2 = t**2 and exact rational data. This is a scale calculation.
No margins in this file are finite-sample rejection thresholds.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from numbers import Integral
from math import isqrt

from shape_margin import _bounded_lp, _dot, _failures, _family, _gamma
from shapes import pair_row
from verify import max_distance, number, proxy_point


@dataclass(frozen=True)
class Pair:
    """Source values at Q then X, anchored at Q[0]. Proxy gap in row order.

    Split the proxy gap evenly with opposite signs, absorbing any constant
    in the free intercept. This realizes the displayed mean difference.
    """
    first: tuple
    null: tuple
    proxy_gap: tuple
    residual: tuple


@dataclass(frozen=True)
class Bracket:
    lower: F
    upper: F
    pair: Pair
    pieces: int
    cuts: int


def _mask(values,masses,b):
    weights=[F(0)]*len(values)
    rest=F(b)
    for i in sorted(range(len(values)),key=lambda i:abs(values[i]),reverse=True):
        weights[i]=min(masses[i],rest)
        rest-=weights[i]
        if not rest:
            break
    return weights,sum(w*x*x for w,x in zip(weights,values,strict=True))


def _ceiling_root(x):
    if not x:
        return F(0)
    # A rational upper bound within a factor two of sqrt(x).
    n=isqrt(x.numerator*x.denominator)
    return F(n+int(n*n<x.numerator*x.denominator),x.denominator)


def _dyadic_cut(values,mask,square,budget2):
    # Round only the direction of the cut. Its right hand side is exact.
    # The cut removes the current iterate by at least 3/4 of its excess.
    n=1
    while True:
        y=[F(round(v*n),n) if w else F(0) for v,w in zip(values,mask,strict=True)]
        err=sum(w*(v-a)**2 for v,a,w in zip(values,y,mask,strict=True))
        if 4*err<=square-budget2:
            return tuple(2*w*a for w,a in zip(mask,y,strict=True)),budget2+sum(
                w*a*a for w,a in zip(mask,y,strict=True))
        n*=2


def _positive_int(x,name):
    if isinstance(x,bool) or not isinstance(x,Integral) or x<1:
        raise ValueError(name+" must be a positive integer")
    return int(x)


def boundary_margin(X,Z,Q,branches,b,budget2,*,L=1,G=1,masses=None,
                    tol=F(1,10**6),max_cuts=96,max_pieces=4096):
    """Enclose Psi(t) for one joint nuisance, using max distances.

    Give one row per observation (masses=None) or rational atom masses
    summing to N for a known finite measure Pi. Equal rows are allowed.
    For a requested absolute tolerance, every returned interval has at most
    that width. max_cuts applies to each piece. max_pieces limits both the collection
    of null hitting sets before pruning in each stage and the final number
    of branch-null pairs. Order can affect the intermediate count.
    A shortage raises an exception without a partial answer.
    """
    X=tuple(tuple(map(number,x)) for x in X)
    Q=tuple(tuple(map(number,q)) for q in Q)
    Z=tuple(map(proxy_point,Z))
    m,N=len(Q),len(X)
    if (m<2 or len(set(Q))<m or not Q[0] or not N or len(Z)!=N
            or any(len(x)!=len(Q[0]) for x in (*Q,*X))
            or any(len(z)!=len(Z[0]) for z in Z)):
        raise ValueError("distinct queries and conformable nonempty rows required")
    b=_positive_int(b,"b")
    cap=_positive_int(max_pieces,"max_pieces")
    max_cuts=_positive_int(max_cuts,"max_cuts")
    budget2,L,G,tol=map(number,(budget2,L,G,tol))
    if budget2<0 or L<=0 or G<=0 or tol<=0:
        raise ValueError("nonnegative square and positive L, G and tolerance required")
    masses=(F(1),)*N if masses is None else tuple(map(number,masses))
    if len(masses)!=N or min(masses)<=0 or sum(masses)<b or sum(masses).denominator!=1:
        raise ValueError("positive masses with integer total at least b required")
    family=_family(branches,m)
    fails=_failures(family,cap)
    pieces=len(family)*len(fails)
    if pieces>cap:
        raise ValueError("piece cap exceeded")
    sites=tuple(dict.fromkeys((*Q,*X)))
    proxies=tuple(dict.fromkeys(Z))
    ix=tuple(sites.index(x) for x in X)
    iz=tuple(proxies.index(z) for z in Z)
    h,k=len(sites)-1,len(proxies)
    # Relative to baseline zero at the first query, there are h source
    # variables for each model and k values of the nuisance difference.
    dim=2*h+k+1
    rad=tuple(L*max_distance(x,Q[0]) for x in sites[1:])
    box=tuple(_ceiling_root(budget2/min(w,b)) for w in masses)
    gap=2*max(rad)+max(box)
    margin=max(_dot(map(abs,a[1:]),rad[:m-1])+abs(t) for B in family for a,t in B)
    shift=(*rad,*rad,*([gap]*k),margin)
    objective=(*([F(0)]*(dim-1)),F(1))

    def vector(*terms):
        out=[F(0)]*dim
        for j,x in terms:
            if j is not None:
                out[j]+=x
        return tuple(out)

    def source(i,model):
        return model*h+i-1 if i else None

    def row(a,rhs):
        return a,rhs+_dot(a,shift)

    common=[]
    def both(a,rhs):
        common.extend([row(a,rhs),row(tuple(-x for x in a),rhs)])

    for i,j in combinations(range(h+1),2):
        for model in (0,1):
            both(vector((source(i,model),1),(source(j,model),-1)),
                 L*max_distance(sites[i],sites[j]))
    for i,j in combinations(range(k),2):
        both(vector((2*h+i,1),(2*h+j,-1)),2*G*max_distance(proxies[i],proxies[j]))
    residuals=[vector((source(i,0),1),(source(i,1),-1),(2*h+j,1))
               for i,j in zip(ix,iz,strict=True)]
    for r,c in zip(residuals,box,strict=True):
        both(r,c)

    def check_witness(first,null,proxy):
        for i,j in combinations(range(h+1),2):
            if (max(abs(first[i]-first[j]),abs(null[i]-null[j]))
                    >L*max_distance(sites[i],sites[j])):
                raise ArithmeticError("invalid paired source witness")
        for i,j in combinations(range(k),2):
            if abs(proxy[i]-proxy[j])>2*G*max_distance(proxies[i],proxies[j]):
                raise ArithmeticError("invalid nuisance witness")
        vals=tuple(first[i]-null[i]+proxy[j] for i,j in zip(ix,iz,strict=True))
        if _gamma(family,null[:m])>0 or _mask(vals,masses,b)[1]>budget2:
            raise ArithmeticError("invalid null or residual witness")
        return Pair((*first[:m],*(first[i] for i in ix)),(*null[:m],*(null[i] for i in ix)),
                    tuple(proxy[j] for j in iz),vals)

    upper=lower=F(0)
    witness=None
    total=0
    for B in family:
        require=[row(vector((-1,1),*((i,-v) for i,v in enumerate(a[1:]))),-t) for a,t in B]
        for fail in fails:
            reject=[row(vector(*((h+i,v) for i,v in enumerate(a[1:]))),t) for a,t in fail]
            system=[*common,*require,*reject]
            for attempt in range(max_cuts+1):
                result=_bounded_lp(system,objective)
                if result is None:
                    break
                values=tuple(x-s for x,s in zip(result[1],shift,strict=True))
                top=max(F(0),values[-1])
                first=(F(0),*values[:h])
                null=(F(0),*values[h:2*h])
                proxy=values[2*h:-1]
                raw=tuple(_dot(r,values) for r in residuals)
                mask,square=_mask(raw,masses,b)
                # Scale the first full model towards the null. Always
                # recompute the whole margin after this scaling.
                c=F(1) if square<=budget2 else budget2/square
                mixed=tuple(y+c*(x-y) for x,y in zip(first,null,strict=True))
                obs=tuple(c*z for z in proxy)
                val=max(F(0),_gamma(family,mixed[:m]))
                if witness is None or val>lower:
                    witness=check_witness(mixed,null,obs)
                    lower=val
                if top<=lower+tol:
                    upper=max(upper,top)
                    break
                if square<=budget2:
                    raise ArithmeticError("objective disagrees with feasible model")
                if attempt==max_cuts:
                    raise ArithmeticError("increase max_cuts or relax tol")
                a,rhs=_dyadic_cut(raw,mask,square,budget2)
                system.append(row(tuple(_dot(a,col) for col in zip(*residuals,strict=True)),rhs))
                total+=1
    if witness is None:
        raise ValueError("null is empty")
    if not lower<=upper<=lower+tol:
        raise ArithmeticError("failed enclosure")
    return Bracket(lower,upper,witness,pieces,total)


def null_signs(k):
    """Slope-sign representatives for the equally spaced example of A.5.

    Edges 1,2 and 3,4 etc. are required to have opposite signs within
    each pair. Fix the first sign to +1 up to global reversal.
    """
    k=_positive_int(k,"k")
    for mask in range(1<<((k-1)//2)):
        yield tuple((1 if i<2 or (mask>>(i//2-1))&1 else -1)*(-1)**(i%2)
                    for i in range(k))


if __name__=="__main__":
    s=F(1,4)
    for a in (F(0),F(1,16)):
        X=[(-a,0),(F(1,3),s),(F(2,3),0),(1,s)]
        Z=[(1+x[1])/2 for x in X]
        for t in (F(0),F(1,32)):
            ans=boundary_margin(X,Z,(X[0],X[-1]),[[(pair_row(2,1,0),-1)]],
                                4,t*t,tol=F(1,10**9))
            print("offset",a,"scale",t,"target",a+2*t,
                  "interval",ans.lower,ans.upper,"cuts",ans.cuts)
    for j in (4,12):
        e=F(1,2**j)
        family=[ [((-e,e),0)], [((-1,1),F(1,2))] ]
        query=[(0,),(1,)]
        ans=boundary_margin(query,[0,0],query,family,2,F(1,32),
                            tol=F(1,10**12))
        print("epsilon",e,"target",e/4,"width",float(ans.upper-ans.lower))
