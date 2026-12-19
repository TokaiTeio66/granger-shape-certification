"""Choose disjoint pairs from source coordinates alone (Appendix B.2).

The continuous scales guide the search. Integer maximum flow chooses all
strips jointly. The reported bounds in bridge.py use actual selected pairs
and exact geometry, never the floating-point rate as a confidence radius.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt,sqrt
from numbers import Integral
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from rates import price,positive_budget
from verify import number,max_distance,ceil_fraction


def radius(x):
    return max(map(abs,x))


def ceil_sqrt(x):
    k=isqrt(x.numerator//x.denominator)
    return k+int(k*k<x)


@dataclass(frozen=True)
class Settings:
    """Predeclare the terminal tolerance and optional matching controls.

    A positive 'steps' forces that many interior steps at the given shift.
    With no explicit step count the schedule follows the proof. 'matches'
    are the a_j scales, where None within a list allows an unrestricted
    partner and uses the long-step estimator. 'priority' sets relative
    quotas. All choices must depend on sources and fixed inputs alone.
    """
    tolerance: object
    steps: object=None
    matches: object=None
    priority: object=None


@dataclass(frozen=True)
class Strip:
    start: F
    step: F
    bins: int
    pairs: tuple


@dataclass(frozen=True)
class Link:
    low: int
    high: int
    terminals: tuple
    centers: tuple
    width: F
    tolerance: F
    steps: tuple
    status: str


def disjoint(groups,partners,allowed,priority):
    """Largest common quota multiplier. Every anchor has a unique strip."""
    if not groups or any(not g for g in groups) or not partners:
        return ()
    priority=tuple(map(number,priority))
    if len(priority)!=len(groups) or min(priority)<=0:
        raise ValueError("positive relative quota per strip required")
    anchors=[i for group in groups for i in group]
    if len(anchors)!=len(set(anchors)) or set(anchors).intersection(partners) or len(set(partners))!=len(partners):
        raise ValueError("input roles must be disjoint")
    peak=max(priority)
    def quotas(k):
        return [ceil_fraction(k*w/peak) for w in priority]
    # No distance restriction for the common-law long-step construction.
    if allowed is None and len(anchors)<=len(partners):
        it=iter(partners)
        return tuple(tuple((i,next(it)) for i in group) for group in groups)
    base=1+len(groups)
    left={i:j+base for j,i in enumerate(anchors)}
    right={i:j+base+len(left) for j,i in enumerate(partners)}
    sink=base+len(left)+len(right)
    edges=[(j,left[i],1) for j,group in enumerate(groups,1) for i in group]
    edges.extend((node,sink,1) for node in right.values())
    if allowed is not None:
        edges.extend((left[i],right[j],1) for i in left for j in allowed[i])
    def attempt(k):
        q=quotas(k)
        if sum(q)>len(right) or any(len(g)<n for g,n in zip(groups,q,strict=True)):
            return ()
        if allowed is None:
            it=iter(partners)
            return tuple(tuple((i,next(it)) for i in g[:n]) for g,n in zip(groups,q,strict=True))
        rows,cols,cap=zip(*(edges+[(0,j,t) for j,t in enumerate(q,1)]))
        graph=csr_matrix((np.asarray(cap,dtype=np.int64),(rows,cols)),shape=(sink+1,sink+1))
        trial=maximum_flow(graph,0,sink)
        if trial.flow_value!=sum(q):
            return ()
        flow=trial.flow.tocsr()
        result=tuple(tuple((i,j) for i in group for j in allowed[i]
                           if flow[left[i],right[j]]==1) for group in groups)
        if (list(map(len,result))!=q or
            any(len({pair[h] for g in result for pair in g})!=sum(q) for h in (0,1))):
            raise ArithmeticError("matching certificate failure")
        return result
    lo=0
    hi=len(partners)+1
    best=()
    while lo+1<hi:
        k=(lo+hi)//2
        tmp=attempt(k)
        if tmp:
            lo,best=k,tmp
        else:
            hi=k
    return best


def plan_link(X,y,Q,h,i,j,b,R,kappa,profile,settings):
    """Plan one oriented link, before inspecting proxies or responses."""
    n=len(X)
    d=len(X[0])
    s,t=h[i],h[j]
    if t<s:
        raise ValueError("link order")
    if settings is None:
        local=number(max(n**(-1/(d+2)),b**(-.5)))
        # Avoid evaluating a floating gap if the local term dominates,
        # or the full length is already charged by the purchase term.
        if t-s<=local or b*R**2<=3:
            settings=Settings(max(local,t-s),0)
        else:
            try:
                delta=float(R)/sqrt(3.)
                result=price([Q[i],Q[j]],[-1,1],n,b,delta,kappa,[s,t],profile)
                settings=Settings(max(local,number(result.gaps[0].cost)))
            except ArithmeticError:
                # This display-scale calculation only chooses a design.
                # Skip interior corrections if it has no reliable value.
                settings=Settings(max(local,t-s),0)
    v=number(settings.tolerance)
    if v<=0:
        raise ValueError("positive terminal tolerance required")
    def terminal(side,q):
        candidates=range(side,n,4)
        close=tuple(a for a in candidates if max_distance(q,X[a])<=v/8)
        return close or (min(candidates,key=lambda a:max_distance(q,X[a])),)
    terms=terminal(0,Q[i]),terminal(1,Q[j])
    def direct(reason):
        return Link(i,j,terms,((s+t)/2,)*2,R/4,v,(),reason)
    K=settings.steps
    if K is None:
        if t-s<=4*v or 3*(t-s)**2<=R**2:
            return direct("direct")
        K=ceil_sqrt(3*(t-s-v)**2/R**2)
    if not isinstance(K,Integral) or isinstance(K,bool) or K<0:
        raise ValueError("nonnegative integer step count required")
    K=int(K)
    if K==0:
        return direct("direct")
    if t-s<=v:
        raise ValueError("move the lower terminal by less than the score gap")
    step=(t-s-v)/K
    if 3*step**2>R**2:
        raise ValueError("increase steps so that step <= delta")
    if K>n//4:
        return direct("insufficient rows")
    starts=[s+v+j0*step for j0 in range(K)]
    levels=[c+3*step/8 for c in starts]
    groups=[tuple(index for index in range(2,n,4) if y0<=y[index]<=y0+step/4)
            for y0 in levels]
    partners=list(range(3,n,4))
    if settings.matches is None:
        if not kappa:
            a=[None]*K
        else:
            if profile is None:
                raise ValueError("supply a reference profile or physical matching scales")
            try:
                delta=float(R)/sqrt(3.)
                if float(s)==float(t):
                    return direct("unresolved scale")
                budget=positive_budget(kappa**d/(n*n*number(delta)**(d+2)))
                _,u=profile.optimum(s,t,d+2,budget)
                if u==0:
                    return direct("unresolved scale")
                a=[step*number(min(1.,u/profile.density(z)**(1/(d+1))))/kappa
                   for z in levels]
            except ArithmeticError:
                return direct("unresolved scale")
    else:
        a=[None if v0 is None else number(v0) for v0 in settings.matches]
    if len(a)!=K or any(x is not None and x<=0 for x in a):
        raise ValueError("positive matching scale or None for each step")
    bins=[ceil_fraction(step/x) if x is not None and x<=step else 0 for x in a]
    allowed=None
    if any(x is not None for x in a):
        allowed={}
        for l,group in enumerate(groups):
            for u in group:
                def eligible(z):
                    if a[l] is None:
                        return True
                    if bins[l] and not starts[l]+step/4<=y[z]<=starts[l]+3*step/4:
                        return False
                    distance=max_distance(X[u],X[z])*(8 if bins[l] else 1)
                    # The dth power keeps both closed cutoffs exact.
                    return distance<=a[l] and n*distance**d<=1
                allowed[u]=tuple(z for z in partners if eligible(z))
    if settings.priority is not None:
        priority=settings.priority
    elif profile is None:
        priority=[1]*K
    else:
        try:
            priority=[number(profile.density(z))*(1 if x is None else min(1,n*x**d))
                      for z,x in zip(levels,a,strict=True)]
        except ArithmeticError:
            # Explicit scales still define an exact network when the
            # optional predicted strip sizes are below display precision.
            priority=[1]*K
    pairs=disjoint(groups,partners,allowed,priority)
    if not pairs:
        return direct("no joint matching")
    strips=tuple(Strip(*args) for args in zip(starts,[step]*K,bins,pairs,strict=True))
    return Link(i,j,terms,(s+v,t),step/4,v,strips,"matched")
