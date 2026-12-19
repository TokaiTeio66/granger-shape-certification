"""Exact fixed-pool calculations for one joint nuisance (Appendix A.1).

Solve the full interpolation problem with prescribed intervals on the means.
In particular, exact zero means give the graph with zero-length row edges.
These sets are deterministic. Choose a separate noise guarantee
before interpreting any intervals as confidence statements.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import lcm
from verify import number, proxy_point, max_distance
from transport import _integer_transport


class Infeasible(ValueError):
    """The row intervals cannot all hold under the supplied Lipschitz bounds."""


@dataclass(frozen=True)
class Region:
    queries: tuple
    distances: tuple
    sources: tuple
    proxies: tuple

    def bound(self, a):
        """Sharp maximum of a contrast. Its minimum is -bound(-a)."""
        a=tuple(map(number,a))
        if len(a)!=len(self.queries) or sum(a):
            raise ValueError("expected one exactly zero-sum row on the queries")
        left=[i for i,x in enumerate(a) if x<0]
        right=[i for i,x in enumerate(a) if x>0]
        if not left:
            return F(0)
        denominator=lcm(*(x.denominator for x in a))
        supply=[int(-a[i]*denominator) for i in left]
        demand=[int(a[i]*denominator) for i in right]
        costs=[[self.distances[i][j] for j in right] for i in left]
        # The residual network starts with nonnegative costs. All feasible
        # transports send the same mass, so this translation is harmless.
        base=min(min(r) for r in costs)
        scale=lcm(*(x.denominator for r in costs for x in r))
        matrix=[[int((v-base)*scale) for v in r] for r in costs]
        price=_integer_transport(supply,demand,matrix)
        return (base*sum(supply)+F(price,scale))/denominator

    def extend(self, values):
        """Given query values, return f, g on all sites with intercept zero."""
        values=tuple(map(number,values))
        m=len(self.queries)
        if len(values)!=m:
            raise ValueError("wrong number of query values")
        potential=tuple(min(x+self.distances[i][j] for i,x in enumerate(values))
                        for j in range(len(self.sources)+len(self.proxies)))
        if potential[:m]!=values:
            raise Infeasible("query values violate a directed path constraint")
        return (dict(zip(self.sources,potential[:len(self.sources)],strict=True)),
                dict(zip(self.proxies,(-v for v in potential[len(self.sources):]),
                         strict=True)))

    def pair(self, i, j):
        """Minimum and maximum of f(q_j)-f(q_i), including ties."""
        if not (0<=i<len(self.queries) and 0<=j<len(self.queries)):
            raise IndexError("query index out of range")
        return -self.distances[j][i],self.distances[i][j]


def region(X,Z,Q,y=None,e=None,*,L=1,G=1):
    """For each observed row require |f(x_i)+g(z_i)-y_i| <= e_i.

    Absorb the intercept into the functions. Include only constrained rows.
    Coordinates can be scalars or vectors. One maximum norm per domain.
    A zero center and a zero half-width are the defaults. Floyd-Warshall
    on integer lengths takes cubic time and quadratic memory in unique sites.
    """
    X,Z,Q=(tuple(map(proxy_point,c)) for c in (X,Z,Q))
    n=len(X)
    y=(F(0),)*n if y is None else tuple(map(number,y))
    e=(F(0),)*n if e is None else tuple(map(number,e))
    L,G=map(number,(L,G))
    if not (n and len(Z)==len(y)==len(e)==n and L>=0 and G>=0 and min(e)>=0):
        raise ValueError("incompatible rows or negative radius or Lipschitz bound")
    if not Q or len(set(Q))!=len(Q) or any(len(x)!=len(Q[0]) for x in X+Q):
        raise ValueError("use distinct queries in the source domain")
    if any(len(z)!=len(Z[0]) for z in Z):
        raise ValueError("proxy dimension varies")
    sources=tuple(dict.fromkeys(Q+X))
    proxies=tuple(dict.fromkeys(Z))
    ix={x:i for i,x in enumerate(sources)}
    iz={z:i+len(sources) for i,z in enumerate(proxies)}
    size=len(sources)+len(proxies)
    # Exact integer scaling avoids shortest-path ties being rounded out.
    scale=lcm(*(v.denominator for v in y+e),
              *(L.denominator*v.denominator for x in sources for v in x),
              *(G.denominator*v.denominator for z in proxies for v in z))
    dist=[[None]*size for _ in range(size)]

    def arc(i,j,c):
        cost=c*scale
        if cost.denominator!=1:
            raise ArithmeticError("nonintegral scaled cost")
        if dist[i][j] is None or cost.numerator<dist[i][j]:
            dist[i][j]=cost.numerator

    for index,weight in ((ix,L),(iz,G)):
        for x,i in index.items():
            for z,j in index.items():
                arc(i,j,weight*max_distance(x,z))
    for x,z,c,h in zip(X,Z,y,e,strict=True):
        arc(iz[z],ix[x],c+h)
        arc(ix[x],iz[z],h-c)
    for k,via in enumerate(dist):
        for i,row in enumerate(dist):
            v=row[k]
            if v is None:
                continue
            for j,w in enumerate(via):
                if w is not None and (row[j] is None or v+w<row[j]):
                    row[j]=v+w
            if row[i]<0:
                raise Infeasible("negative cycle in Lipschitz/mean constraints")
    result=Region(Q,tuple(tuple(F(v,scale) for v in r) for r in dist),
                  sources,proxies)
    # A distance vector from a fixed site is feasible, even with negative arcs.
    result.extend(result.distances[0][:len(Q)])
    return result


if __name__=="__main__":
    Q=[(-1,)*3,(0,)*3,(1,)*3]
    for kind,Z in (("radius",[1,0,1]),("common",[0,0,0])):
        obj=region(Q,Z,Q,[1,0,1])
        print(kind,"left/right",obj.pair(1,0),obj.pair(1,2),
              "largest second difference",obj.bound([1,-2,1]))
    # Shared proxy and shared source links can alternate on an arbitrarily
    # long chain. The two queries are forced equal at zero means.
    links=[(F(i,8),F(i+j,8)) for i in range(8) for j in range(2)]
    z,x=zip(*links)
    print("linked endpoint difference",region(x,z,[0,1]).pair(0,1))
