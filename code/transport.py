"""Exact local transport for finite signed measures, including close queries.

All capacities and costs are scaled to integers. A residual network computes
the flow. Potentials and the final feasible flow must give the same cost.
"""
from fractions import Fraction as F
from heapq import heappop, heappush
from math import lcm
from verify import number


def _integer_transport(supply,demand,cost):
    """Minimum cost between two nonempty lists of positive integer masses."""
    n,m=len(supply),len(demand)
    total=sum(supply)
    if sum(demand)!=total or total<=0 or min(supply)<=0 or min(demand)<=0:
        raise ValueError("unbalanced or nonpositive mass")
    source=n+m
    sink=n+m+1
    size=n+m+2
    edges=[[] for _ in range(size)]
    def arc(i,j,cap,price):
        fwd=[j,cap,price,len(edges[j])]
        rev=[i,0,-price,len(edges[i])]
        edges[i].append(fwd)
        edges[j].append(rev)
        return rev
    for i,v in enumerate(supply):
        arc(source,i,v,0)
    for j,v in enumerate(demand):
        arc(n+j,sink,v,0)
    # The extra capacity keeps every forward transport edge available.
    reverse=[[arc(i,n+j,total+1,cost[i][j]) for j in range(m)] for i in range(n)]
    potential=[0]*size
    left=total
    while left:
        parent=[None]*size
        dist=[None]*size
        queue=[(0,source)]
        dist[source]=0
        while queue:
            d,i=heappop(queue)
            if d!=dist[i]:
                continue
            for e in edges[i]:
                j,cap,weight,_=e
                if not cap:
                    continue
                step=weight+potential[i]-potential[j]
                if step<0:
                    raise ArithmeticError("negative residual length")
                if dist[j] is None or d+step<dist[j]:
                    dist[j]=d+step
                    parent[j]=(i,e)
                    heappush(queue,(d+step,j))
        if any(u is None for u in dist):
            raise ArithmeticError("incomplete residual network")
        potential=[p+d for p,d in zip(potential,dist)]
        amount=left
        j=sink
        while j!=source:
            i,e=parent[j]
            amount=min(amount,e[1])
            j=i
        j=sink
        while j!=source:
            i,e=parent[j]
            e[1]-=amount
            edges[j][e[3]][1]+=amount
            j=i
        left-=amount
    flow=[[e[1] for e in row] for row in reverse]
    if ([sum(row) for row in flow]!=supply or [sum(col) for col in zip(*flow)]!=demand
            or min(min(row) for row in flow)<0):
        raise ArithmeticError("transport primal violation")
    if any(cost[i][j]+potential[i]-potential[n+j]<0 for i in range(n) for j in range(m)):
        raise ArithmeticError("transport dual violation")
    primal=sum(flow[i][j]*cost[i][j] for i in range(n) for j in range(m))
    dual=sum(v*potential[n+j] for j,v in enumerate(demand))-sum(v*potential[i] for i,v in enumerate(supply))
    if primal!=dual:
        raise ArithmeticError("transport primal-dual mismatch")
    return primal


def exact_transport(Q,a,r0):
    """Kantorovich cost for min(r0, max_j |x_j-y_j|), as a Fraction."""
    q=tuple(tuple(map(number,row)) for row in Q)
    a=tuple(map(number,a))
    r0=number(r0)
    if (len(q)!=len(a) or not q or not q[0] or sum(a)!=0 or r0<0
            or any(len(x)!=len(q[0]) for x in q)):
        raise ValueError("use matching dimensions, exact zero total mass and a nonnegative cap")
    pos=[i for i,v in enumerate(a) if v>0]
    neg=[i for i,v in enumerate(a) if v<0]
    if not pos or not r0:
        return F(0)
    mass_den=lcm(*(v.denominator for v in a))
    supply=[int(a[i]*mass_den) for i in pos]
    demand=[int(-a[i]*mass_den) for i in neg]
    def metric(i,j):
        return min(r0,max(abs(x-y) for x,y in zip(q[i],q[j],strict=True)))
    raw=[[metric(i,j) for j in neg] for i in pos]
    length_den=lcm(*(v.denominator for row in raw for v in row))
    costs=[[int(v*length_den) for v in row] for row in raw]
    opt=_integer_transport(supply,demand,costs)
    return F(opt,mass_den*length_den)
