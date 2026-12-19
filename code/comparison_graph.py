"""Strict comparisons on a common finite edge set (Corollary 3.1).

An edge (i,j) requests u[j] > u[i]. Inputs are zero-based. All computations
are rational. Pass Fraction values to avoid unintended binary rounding.
A price is a deterministic functional of a specified pair of metrics.
Its statistical interpretation needs the hypotheses in the paper.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction as F
from math import lcm
from numbers import Integral

from shape_margin import _bounded_lp, _center, _check, _solve
from shapes import pair_row
from verify import max_distance, number


def _order(m,allowed):
    if m<2:
        raise ValueError("at least two vertices required")
    edges=None
    family=[]
    for order in allowed:
        arcs=[]
        for i,j in order:
            if any(not isinstance(x,Integral) or isinstance(x,bool)
                   or not 0<=x<m for x in (i,j)) or i==j:
                raise ValueError("use distinct zero-based vertex indices")
            arcs.append((int(i),int(j)))
        keys=tuple(sorted((min(i,j),max(i,j)) for i,j in arcs))
        if not arcs or len(set(keys))!=len(arcs):
            raise ValueError("each branch must orient a nonempty simple graph")
        if edges is None:
            edges=keys
        if keys!=edges:
            raise ValueError("all branches must use exactly the same edges")
        if not _acyclic(arcs,range(m)):
            raise ValueError("discard cyclic orientations before calling")
        family.append(tuple(sorted(arcs)))
    if not family:
        raise ValueError("empty family")
    return edges,tuple(dict.fromkeys(family))


def _acyclic(order,keys):
    # Parallel arcs with the same direction are harmless. Loops are cycles.
    graph={k:set() for k in keys}
    for i,j in order:
        graph[keys[i]].add(keys[j])
    degree=dict.fromkeys(graph,0)
    for row in graph.values():
        for j in row:
            degree[j]+=1
    stack=[i for i,c in degree.items() if not c]
    removed=0
    while stack:
        removed+=1
        for j in graph[stack.pop()]:
            degree[j]-=1
            if degree[j]==0:
                stack.append(j)
    return removed==len(graph)


@dataclass(frozen=True)
class Levels:
    zero_positive: bool
    equal_scores: bool
    crossed: tuple


def contractions(scores,allowed):
    """Return A0, A1 and the active consecutive score intervals."""
    h=tuple(map(number,scores))
    edges,family=_order(len(h),allowed)
    if min(h)<0:
        raise ValueError("negative score")
    levels=sorted(set(h))
    zero=tuple(x>0 for x in h)
    return Levels(any(_acyclic(O,zero) for O in family),
                  any(_acyclic(O,h) for O in family),
                  tuple((a,b) for a,b in zip(levels,levels[1:])
                        if any((h[i]<=a)!=(h[j]<=a) for i,j in edges)))


def _targets(edges,targets):
    if targets is None:
        return {e:F(1) for i,j in edges for e in ((i,j),(j,i))}
    if not isinstance(targets,Mapping):
        raise TypeError("supply a mapping from undirected edges to positive target rises")
    result={}
    for (i,j),amount in targets.items():
        if any(not isinstance(v,Integral) or isinstance(v,bool) for v in (i,j)):
            raise ValueError("use integer vertex pairs")
        a=number(amount)
        if a<=0 or (i,j) in result:
            raise ValueError("one strictly positive target per edge")
        result[i,j]=result[j,i]=a
    if result.keys()!={e for i,j in edges for e in ((i,j),(j,i))}:
        raise ValueError("targets and comparisons must have the same edges")
    return result


def _cycle_demand(order,keys,weights):
    # A lifted edge i->j lies on a quotient cycle iff the block of j
    # can reach the block of i, including by a length-zero path.
    reach={k:{k} for k in keys}
    for i,j in order:
        reach[keys[i]].add(keys[j])
    for through in reach:
        for row in reach.values():
            if through in row:
                row.update(reach[through])
    return max((weights[i,j] for i,j in order if keys[i] in reach[keys[j]]),
               default=F(0))


@dataclass(frozen=True)
class Targets:
    paths: tuple
    largest: F
    zero_cycle: F
    equal_cycle: F


def demands(scores,order,targets=None):
    """One orientation. Return triples (i,j,H_O(i,j)) and x, x0, x1.

    targets maps each unordered edge, in either order, to one positive rise.
    The entries default to one. Only relative values enter the path formula
    after normalization by the largest entry. For the loss formula, use
    actual (small) target rises. The two formulas assume a fixed grid.
    """
    h=tuple(map(number,scores))
    m=len(h)
    edges,(O,)=_order(m,[order])
    if min(h)<0:
        raise ValueError("negative score")
    weights=_targets(edges,targets)
    graph=[[] for _ in h]
    degree=[0]*m
    for i,j in O:
        graph[i].append(j)
        degree[j]+=1
    topo=[i for i,n in enumerate(degree) if n==0]
    for i in topo:
        for j in graph[i]:
            degree[j]-=1
            if not degree[j]:
                topo.append(j)
    longest={}
    for source in {a for a,b in O}:
        dist={source:F(0)}
        for i in topo:
            if i in dist:
                for j in graph[i]:
                    dist[j]=max(dist.get(j,F(0)),dist[i]+weights[i,j])
        for j in graph[source]:
            longest[source,j]=dist[j]
    return Targets(tuple((i,j,longest[i,j]) for i,j in O),max(weights.values()),
                   _cycle_demand(O,tuple(x>0 for x in h),weights),
                   _cycle_demand(O,h,weights))


def _scale(w):
    factor=lcm(*(a.denominator for row in w for a in row))
    return factor,tuple(tuple(a.numerator*(factor//a.denominator) for a in row)
                        for row in w)


def _validate(w):
    w=tuple(tuple(map(number,row)) for row in w)
    m=len(w)
    if m<2 or any(len(row)!=m for row in w):
        raise ValueError("square distance matrix of size at least two required")
    _,d=_scale(w)
    for i,r in enumerate(d):
        if r[i]!=0 or any(a<0 or a!=d[j][i] for j,a in enumerate(r)):
            raise ValueError("symmetric nonnegative matrix with zero diagonal required")
        if any(a+b<c for a,row in zip(r,d) for b,c in zip(row,r)):
            raise ValueError("triangle inequality failed")
    return w


def metrics(Q,L,local,levels=None,widths=()):
    """Build d_L and w_nu. Supply r0 and one W_I per sorted score gap."""
    q=tuple(tuple(map(number,x)) for x in Q)
    m=len(q)
    h=tuple(map(number,levels)) if levels is not None else (F(0),)*m
    L,r=number(L),number(local)
    if (m<2 or not q[0] or len(set(q))!=m or any(len(x)!=len(q[0]) for x in q)
            or L<=0 or r<0 or len(h)!=m):
        raise ValueError("distinct sites, one score each, L>0 and local>=0 required")
    gaps=tuple(map(number,widths))
    keys=sorted(set(h))
    if len(gaps)!=len(keys)-1 or any(a<0 for a in gaps):
        raise ValueError("one nonnegative width per consecutive score interval")
    cum={keys[0]:F(0)}
    for a,b,s in zip(keys,keys[1:],gaps):
        cum[b]=cum[a]+s
    d=tuple(tuple(max_distance(x,y) for y in q) for x in q)
    return (tuple(tuple(L*a for a in row) for row in d),
            tuple(tuple(min(r,d[i][j])+abs(cum[x]-cum[y])
                        for j,y in enumerate(h)) for i,x in enumerate(h)))


@dataclass(frozen=True)
class Certificate:
    value: F
    order: tuple
    potential: tuple
    cycle: tuple


def _mean(d,order):
    # Collapse comparisons with the same tail. At each visit to i the head j
    # is freely chosen, so the best connector to k costs min_{i->j} d[j,k].
    heads={}
    for i,j in order:
        heads.setdefault(i,[]).append(j)
    tails=tuple(heads)
    p=len(tails)
    C=[[min(d[j][k] for j in heads[i]) for i in tails] for k in tails]
    # Fixed-source Karp recurrence on the complete graph, including loops.
    layers=[[0]+[None]*(p-1),[row[0] for row in C]]
    for length in range(2,p+1):
        prev=layers[-1]
        layers.append([min(a+b for a,b in zip(row,prev)) for row in C])
    return min(max(F(x-layer[k],p-s) for s,layer in enumerate(layers[:-1])
                   if layer[k] is not None) for k,x in enumerate(layers[p]))


def _attain(d,order,t):
    # Metric arcs plus the reversed comparisons. The auxiliary source has
    # edges of length zero to all vertices. Represent distances in integers.
    m=len(d)
    den=t.denominator
    rise=t.numerator
    x=[0]*m
    for _ in range(m-1):
        before=x.copy()
        for i,j in order:
            x[i]=min(x[i],x[j]-rise)
        x=[min(a+b*den for a,b in zip(x,row)) for row in d]
        if x==before:
            break
    return x,den


def _weighted(w,order,weights):
    # A separate exact LP for unequal targets. Shift min u to zero, which
    # leaves every value below the diameter. The last variable is the margin.
    m=len(w)
    eye=[tuple(int(i==j) for j in range(m)) for i in range(m)]
    diam=max(map(max,w))
    rows=[((*unit,0),diam) for unit in eye]
    rows.extend(((*pair_row(m,i,j),0),a)
                for i,row in enumerate(w) for j,a in enumerate(row) if i!=j)
    rows.extend(((*pair_row(m,i,j),weights[i,j]),0) for i,j in order)
    t,point=_bounded_lp(rows,(*([0]*m),1))
    return t,_center(point[:-1])


def _cycle(x,d,order,rises):
    # At the optimum every arc in a minimizing connector cycle is tight.
    links={i:{} for i,j in order}
    for i,j in order:
        for k in links:
            if x[i]-x[k]==d[j][k]-rises[i,j]:
                links[i][k]=j
    live=set(links)
    while live:
        new={i for i in live if live.intersection(links[i])}
        if new==live:
            break
        live=new
    if not live:
        raise ArithmeticError("no tight cycle")
    i=min(live)
    seen={}
    path=[]
    while i not in seen:
        seen[i]=len(path)
        k=min(live.intersection(links[i]))
        path.append((i,links[i][k]))
        i=k
    return tuple(path[seen[i]:])


def _certificate(w,family,weights):
    if len(set(weights.values()))==1:
        factor,d=_scale(w)
        t,order=max((_mean(d,O),O) for O in family)
        x,den=_attain(d,order,t)
        cycle=_cycle(x,tuple(tuple(a*den for a in row) for row in d),
                     order,{e:t.numerator for e in order})
        u=_center(tuple(F(a,den*factor) for a in x))
        t/=factor*weights[order[0]]
    else:
        (t,u),order=max((_weighted(w,O,weights),O) for O in family)
        cycle=_cycle(u,w,order,{e:t*weights[e] for e in order})
    if (sum(u)!=0 or any(abs(u[i]-x)>a for i,row in enumerate(w)
                         for a,x in zip(row,u))
            or min((u[j]-u[i])/weights[i,j] for i,j in order)!=t
            or not cycle or not set(cycle)<=set(order)):
        raise ArithmeticError("invalid potential or cycle")
    total=sum(w[j][k] for (_,j),(k,_) in zip(cycle,cycle[1:]+cycle[:1]))
    if total!=t*sum(weights[e] for e in cycle):
        raise ArithmeticError("invalid cycle ratio")
    return Certificate(t,order,u,cycle)


def capacity(w,allowed,*,targets=None):
    """Maximize the common rise multiplier over the explicit orientations.

    For the winning branch the potential and the cycle certify the lower
    and upper bounds separately. All branches are visited to choose it.
    """
    w=_validate(w)
    edges,family=_order(len(w),allowed)
    return _certificate(w,family,_targets(edges,targets))


def _shorten(d,i,j,a):
    return tuple(tuple(min(x,row[i]+a+d[j][l],row[j]+a+d[i][l])
                       for l,x in enumerate(row)) for row in d)


@dataclass(frozen=True)
class Price:
    cap: Certificate
    widest: F
    shortened: Certificate
    edge: tuple
    simultaneous: Certificate


def analyze(d_L,w,allowed,*,targets=None):
    """Return T, D, a winning shortened metric for P and T_A(w).

    The last quantity describes small prediction loss in Theorem 6 for w0.
    The fixed-grid assumptions behind loss exponents are separate. For
    unequal targets the capacity values and P are multipliers of targets.
    The widest field still reports the raw maximum of w on the edge set.
    """
    d,w=_validate(d_L),_validate(w)
    if len(d)!=len(w):
        raise ValueError("both metrics must use the same vertices")
    edges,family=_order(len(d),allowed)
    weights=_targets(edges,targets)
    cap=_certificate(d,family,weights)
    widest=max(w[i][j] for i,j in edges)
    best=None
    for i,j in sorted(edges,key=lambda e:-w[e[0]][e[1]]/weights[e]):
        if best is not None and best.value>=min(cap.value,w[i][j]/weights[i,j]):
            break
        trial=_certificate(_shorten(d,i,j,w[i][j]),family,weights)
        if best is None or trial.value>best.value:
            best,edge=trial,(i,j)
    lower=widest/(len(d)-1)/max(weights.values())
    upper=max(w[i][j]/weights[i,j] for i,j in edges)
    if not min(cap.value,lower)<=best.value<=min(cap.value,upper):
        raise ArithmeticError("shortened-metric bound failed")
    return Price(cap,widest,best,edge,_certificate(w,family,weights))


def _systems(m,allowed,targets=None):
    edges,family=_order(m,allowed)
    weights=_targets(edges,targets)
    claims=tuple(tuple((tuple(x/weights[i,j] for x in pair_row(m,j,i)),F(0))
                       for i,j in O) for O in family)
    ties=tuple(((pair_row(m,i,j),F(0)),(pair_row(m,j,i),F(0))) for i,j in edges)
    return claims,ties


def graph_margin(Q,allowed,L,*,local=None,levels=None,widths=(),pair_bounds=None,
                 targets=None,max_programs=4096):
    """Exact Omega using |E| times the number of orientations rational LPs."""
    Q=tuple(Q)
    claims,ties=_systems(len(Q),allowed,targets)
    if local is None and pair_bounds is None:
        raise ValueError("supply local or pair_bounds")
    return _solve(Q,claims,L,local,levels,widths,pair_bounds,max_programs,ties)


def graph_decision(region,allowed):
    """Exact containment on one convex query region using at most 1+|E| LPs.

    If a feasible point has accepted signs, any segment to the null must
    meet a tie. Use one convex region, not a disconnected union of faces.
    """
    claims,ties=_systems(len(region.coord_bounds),allowed)
    return _check(region,claims,ties)


if __name__=="__main__":
    q=((0,),(F(1,32),),(1,))
    d,w=metrics(q,1,F(1,8))
    for O in (((0,2),(2,1)),((0,2),(1,2))):
        p=analyze(d,w,[O])
        print("order",O,"cap",p.cap.value,"cycle",p.cap.cycle,
              "P",p.shortened.value,"Omega",graph_margin(q,[O],1,local=F(1,8)).omega)
    O=((0,1),(1,2),(0,2))
    weights={(0,1):1,(1,2):1,(0,2):F(1,10**6)}
    print("unequal targets",demands([0,1,2],O,weights))
    for k in (1,2,4,8,16,32):
        scores=[0]+[j for j in range(1,k+1) for _ in range(2)]
        for label,signs in (("same",[1]*(2*k)),("levels",[(-1)**(i//2) for i in range(2*k)]),
                            ("split",[(-1)**i for i in range(2*k)])):
            O=[(0,i) if sign>0 else (i,0) for i,sign in enumerate(signs,1)]
            merged=contractions(scores,[O])
            exponent=7 if merged.zero_positive else 6 if merged.equal_scores else 5
            print("sites",2*k+1,label,"loss exponent",exponent)
