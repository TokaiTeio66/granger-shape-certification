"""Finite shape classification for prediction, Theorem 6 and Appendix C.5.

This module calculates projection margins and asymptotic orders, not predictors.
The singular-law statement concerns exact real-valued observations. It does
not implement an inverse for an arbitrary singular distribution.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from numbers import Integral
from shape_margin import _bounded_lp, _center, _family, _gamma
from shapes import pair_row, turns
from verify import number


@dataclass(frozen=True)
class Projection:
    """Maximum signed slack Gamma and an attaining centered vector."""
    margin: F
    u: tuple
    omitted: int


def _grid(Q):
    Q=tuple(tuple(map(number,q)) for q in Q)
    if (len(Q)<2 or len(set(Q))!=len(Q) or not Q[0] or
        any(len(q)!=len(Q[0]) or max(map(abs,q))>1 for q in Q)):
        raise ValueError("distinct points on the source cube required")
    return Q


def _omit(k,d):
    if not isinstance(k,Integral) or isinstance(k,bool) or not (0<=k<=d):
        raise ValueError("invalid number of recent coordinates")
    return int(k)


def _project(Q,family,L,k):
    # Use nonnegative values and allow arbitrary additive constants.
    # They have bounded differences and can be translated to min(u)=0.
    m=len(Q)
    bounds=[]
    for i,j in combinations(range(m),2):
        r=L*max((abs(x-y) for x,y in zip(Q[i][k:],Q[j][k:],strict=True)),default=F(0))
        bounds.extend(((*pair_row(m,b,c),0),r) for b,c in [(i,j),(j,i)])
    # gamma = shifted_gamma - shift. Taking every value zero is feasible.
    shift=max(abs(t) for branch in family for a,t in branch)
    best=None
    for branch in family:
        rows=[((*(-x for x in a),1),shift-t) for a,t in branch]
        value,solution=_bounded_lp(bounds+rows,[0]*m+[1])
        if best is None or value-shift>best.margin:
            best=Projection(value-shift,_center(solution[:m]),k)
    if _gamma(family,best.u)!=best.margin or sum(best.u)!=0:
        raise ArithmeticError("inconsistent maximum shape margin")
    return best


def projection(Q,branches,L=1,*,omit=0):
    """Exact maximum with the first omit coordinates removed.

    The default uses the full grid. For omission j+1, maximize over O_j.
    Coincident projected points are allowed. Thresholds can be nonzero.
    """
    Q=_grid(Q)
    L=number(L)
    if L<=0:
        raise ValueError("L must be positive")
    return _project(Q,_family(branches,len(Q)),L,_omit(omit,len(Q[0])))


@dataclass(frozen=True)
class Order:
    """Loss comparable to rho**power log(e/rho)**log_power, or infimum zero."""
    power: F | None
    log_power: F | None

    @property
    def zero_infimum(self):
        return self.power is None


def _noise(noise_power,noise_log_power):
    a,b=map(number,(noise_power,noise_log_power))
    if a<0 or (not a and b>0):
        raise ValueError("the proxy scale must stay bounded")
    return a,b


def _smaller_loss(d,power,logs):
    if power<d+2 or (power==d+2 and logs>0):
        return Order(F(d+2),F(0))
    return Order(power,logs)


def maximum_loss_order(Q,branches,*,score="radius",noise_power=2,noise_log_power=0):
    """Maximum scores of Theorem 6. Assumes fixed positive AC mass.

    For an innovation law kept fixed, collapse values separately by level
    and by whether the score is zero. Homogeneous systems and unions only.
    """
    Q=_grid(Q)
    family=_family(branches,len(Q))
    if any(t for B in family for a,t in B):
        raise ValueError("loss orders require homogeneous shapes")
    alpha,beta=_noise(noise_power,noise_log_power)
    if score=="radius":
        y=[max(map(abs,q)) for q in Q]
    elif score=="affine-maximum":
        y=[(1+max(q))/2 for q in Q]
    else:
        raise ValueError("score must be 'radius' or 'affine-maximum'")
    if max(y)>=1:
        raise ValueError("all maximum levels must be strictly below one")
    if _project(Q,family,F(1),0).margin<=0:
        raise ValueError("the positive margin class is empty")
    d=len(Q[0])
    # Homogeneity permits scaling by any fixed positive constant. Thus
    # artificial pair distances merely enforce equality inside each group.
    if _project([(t,) for t in y],family,F(1),0).margin<=0:
        return Order(F(d+2),F(0))
    group=[(F(t==0),) for t in y]
    first=_project(group,family,F(1),0).margin>0
    return _smaller_loss(d,2+2*alpha+first*max(d-2,0),2*beta-int(first and d==2))


def loss_order(Q,branches,*,innovation,delay=0,noise_power=2,noise_log_power=0):
    """Recent-coordinate proxy and any fixed homogeneous system or union.

    delta is proportional to rho**noise_power log(e/rho)**noise_log_power.
    Use a fixed innovation law of type 'ac-part' or 'singular'. The model's
    source Lipschitz bound is any fixed L>0. delay j withholds j recent targets.
    """
    Q=_grid(Q)
    d=len(Q[0])
    family=_family(branches,len(Q))
    if any(t for B in family for a,t in B):
        raise ValueError("loss orders require homogeneous shapes")
    k=1+_omit(delay,d-1)
    alpha,beta=_noise(noise_power,noise_log_power)
    if innovation not in ("ac-part","singular"):
        raise ValueError("innovation must be 'ac-part' or 'singular'")
    if _project(Q,family,F(1),0).margin<=0:
        raise ValueError("the positive margin class is empty")
    if innovation=="ac-part":
        k=d
    elif _project(Q,family,F(1),k).margin>0:
        return Order(None,None)
    # Smaller loss has the larger power of rho, then the smaller log power.
    power=d-k+2+2*alpha+max(k-2,0)
    logs=2*beta-int(k==2)
    return _smaller_loss(d,power,logs)


if __name__=="__main__":
    levels=(-F(1,4),F(0),F(1,4))
    U=turns(levels)
    grid4=[(x,)*3 for x in (*levels,F(1,2))]
    for name,indices in (("U",[(0,1),(2,1)]),
                         ("continued rise",[(0,1),(2,1),(3,2)]),
                         ("strict increase",[(1,0),(2,1),(3,2)])):
        family=[[(pair_row(4,i,j),0) for i,j in indices]]
        print("radius",name,"power of rho",maximum_loss_order(grid4,family).power)
    for label,grid in (("sustained",[(s,)*3 for s in levels]),
                       ("latest",[(s,0,0) for s in levels])):
        print(label,"best margin after dropping first coordinate",
              projection(grid,U,omit=1).margin)
        for law in ("ac-part","singular"):
            for j in range(3):
                rate=loss_order(grid,U,innovation=law,delay=j)
                print(label,law,"delay",j,"infimum zero" if rate.zero_infimum else
                      f"rho^{rate.power} log(e/rho)^{rate.log_power}")
