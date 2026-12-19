"""Pre-purchase check in Section 3, the proof guide and Appendix D.3.

This simple construction splits draws equally over a short, fixed list.
Use design.prepare for the rank-based version or faces.py for the region
adapted to saturated faces. The probability statement here is conditional
on the history pool and includes the random draws. Do not condition on the
realized subset, redraw selectively or count repeats as fresh measurements.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import accumulate
from math import lcm
from random import Random, SystemRandom

from design import Decisions, check_inputs, certify_directions, choose
from shapes import Geometry
from transport import exact_transport
from verify import DEN, number, proxy_blocks


def _diameter(points):
    """Maximum-norm diameter of a finite set, with zero for an empty set."""
    return max((max(col)-min(col) for col in zip(*points)),default=F(0))


def _cost(points, mass):
    return exact_transport(points,mass,_diameter(points))


@dataclass(frozen=True)
class Arm:
    weights: tuple
    bias: F
    oscillation: F
    variance: F
    radius_sq: F
    mass: F
    positive: tuple
    negative: tuple

    def clears(self, margin):
        """Strict pre-purchase condition: margin > 2*(bias + sqrt(radius_sq))."""
        gap=number(margin)/2-self.bias
        return gap>0 and gap**2>self.radius_sq


@dataclass(frozen=True)
class Allocation:
    arms: tuple
    ell: int
    gamma: F
    geometry: object

    def sufficient(self, margin):
        """Sufficient for joint power at this common excess. Not a lower bound."""
        return all(row.clears(margin) for row in self.arms)

    def draw(self,rng=None):
        """Independent within-sign draws before labels. Use a seeded generator only for checks."""
        rng=SystemRandom() if rng is None else rng
        pairs=tuple(tuple((choose(c.positive,rng),choose(c.negative,rng))
                          for _ in range(self.ell)) if c.mass else ()
                    for c in self.arms)
        return Purchases(self,pairs)


@dataclass(frozen=True)
class Purchases:
    allocation: Allocation
    pairs: tuple

    @property
    def indices(self):
        return tuple(sorted({i for seq in self.pairs for pair in seq for i in pair}))

    def evaluate(self,labels):
        """Read each paid row exactly once. Retain multiplicities in each average."""
        values={i:number(labels[i]) for i in self.indices}
        rows=self.allocation.arms
        estimates=tuple(c.mass*sum((values[i]-values[j] for i,j in seq),F(0))
                        /self.allocation.ell for c,seq in zip(rows,self.pairs,strict=True))
        return Decisions(estimates,tuple(c.radius_sq for c in rows),
                         tuple(c.bias for c in rows),self.allocation.geometry)


def allocate(X,Z,Q,A,b,sigma,L=1,G=1,gamma=F(1,10),*,weights=None):
    """Prepare a fixed list A using only exogenous histories and known bounds.

    By default obtain weights from the conic program in (6). Alternatively,
    supply exact zero-sum weights chosen without labels. For either route
    recompute (5) by exact transport and (24) with a within-sign range bound.
    The simultaneous allowance is bias + sqrt(radius_sq). The split requires
    b >= 2*len(A). For size alpha and miss probability beta one may use
    gamma=min(alpha,beta) on a fixed pool. See the guide for strict tests.
    """
    X,Z,Q,A=check_inputs(X,Z,Q,A,b,sigma,L,G)
    gamma=number(gamma)
    count=len(A)
    if not 0<gamma<1 or int(b)<2*count:
        raise ValueError("need 0 < gamma < 1 and at least two draws per contrast")
    ell=int(b)//(2*count)
    if weights is None:
        weights=[tuple(F(v,DEN) for v in c.integer_weights)
                 for c in certify_directions(X,Z,Q,A,int(b),sigma,L,G)]
    weights=tuple(tuple(map(number,w)) for w in weights)
    if len(weights)!=count or any(len(w)!=len(X) or sum(w) for w in weights):
        raise ValueError("one zero-sum row on this pool for each contrast")
    L,sigma=map(number,(L,sigma))
    x=tuple(tuple(map(number,row)) for row in X)
    q=tuple(tuple(map(number,row)) for row in Q)
    blocks=proxy_blocks(Z,G)
    axes=((L,x),)+blocks
    arms=[]
    for a,w in zip(A,weights,strict=True):
        bias=L*_cost(x+q,w+tuple(-v for v in a))
        bias+=sum(g*_cost(col,w) for g,col in blocks)
        unit=lcm(*(v.denominator for v in w))
        def sign_info(t):
            ids=[i for i,v in enumerate(w) if t*v>0]
            osc=sum(g*_diameter([col[i] for i in ids]) for g,col in axes)
            cdf=tuple(accumulate(max(0,int(unit*t*v)) for v in w))
            return osc,cdf
        dp,plus=sign_info(1)
        dm,minus=sign_info(-1)
        mass=F(plus[-1],unit)
        osc=max(dp,dm)
        variance=sigma**2*sum(v*v for v in w)+(2*sigma**2+osc**2/2)*mass**2/ell
        arms.append(Arm(w,bias,osc,variance,count*variance/gamma,mass,plus,minus))
    return Allocation(tuple(arms),ell,gamma,Geometry.build(A,Q,L))


def example():
    """The exact optimizer for the 24-row example in Appendix D.3."""
    q=[[-.5],[0],[.5]]
    x=[v for v in q for _ in range(8)]
    a=[(1,-1,0),(0,-1,1)]
    w=[tuple(F(v,8) for v in row for _ in range(8)) for row in a]
    return allocate(x,[0]*24,q,a,16,F(1,32),weights=w)


if __name__=="__main__":
    design=example()
    print("24 histories, maximum purchases 16, draws per sign per arm",design.ell)
    print("Before seeing any labels")
    for c in design.arms:
        print("bias",c.bias,"variance bound",c.variance,"squared allowance",c.radius_sq)
    print("sufficient at margin 1/4",design.sufficient(F(1,4)))
    plan=design.draw(Random(42))
    print("sampled pairs",plan.pairs)
    print("unique paid indices",plan.indices)
    # Three hypothetical inputs for the same plan. Each is a separate example.
    for sign in (1,-1,0):
        y={i:sign*F(int(i//8!=1),4) for i in plan.indices}
        r=plan.evaluate(y)
        reverse=Decisions(tuple(-v for v in r.estimates),r.radius_sq,r.bias)
        print("arm estimates",tuple(str(v) for v in r.estimates),
              "U",all(r.passes([0,0])),"inverted U",all(reverse.passes([0,0])))
