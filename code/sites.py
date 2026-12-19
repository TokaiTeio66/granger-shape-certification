"""Appendix D.1. Three size and power requirements on one binary design.

A row is (source, proxy). Landmark identifiers are '-', '0', '+' on the
diagonal and 'a-', '0', 'a+' on the first axis. The other identifiers are
integers in [0,2**24). Choose one grid, claim and sign before purchase.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from math import comb
from random import SystemRandom

from verify import number


N,K,A=512,2**24,80
SIGMA=F(1,128)
R=F(3,4)
QUERY=('-', '0', '+')
TREAT=(1,0,1)
AXIS=('a-', '0', 'a+')
LANDMARKS=QUERY+('a-','a+')
GRIDS={'axis':AXIS,'diagonal':QUERY}


def site_coordinates(i):
    if type(i) is not int or not 0<=i<K:
        raise ValueError("invalid site")
    y=tuple(F(2*((i>>r)&1)-1,4) for r in range(24))
    return (*y,-y[0])


def coordinates(i):
    if i in QUERY:
        return (R*(QUERY.index(i)-1),)*25
    if i in AXIS:
        return (R*(AXIS.index(i)-1),)+(F(0),)*24
    return site_coordinates(i)


def validate(data):
    if len(data)!=N:
        raise ValueError("this example uses exactly 512 histories")
    for x,z in data:
        if type(z) is not int or z not in (0,1):
            raise ValueError("a binary assignment is required")
        if x in LANDMARKS:
            if z!=int(x!='0'):
                raise ValueError("proxy assignment at landmark disagrees with the specified law")
        elif type(x) is not int or not 0<=x<K:
            raise ValueError("invalid comparison site")


def _sign(sign):
    if type(sign) is not int or sign not in (-1,1):
        raise ValueError("prespecify a dip (+1) or a peak (-1)")


@dataclass(frozen=True)
class Purchase:
    queries: tuple
    low: tuple
    high: tuple
    grid: str

    @property
    def indices(self):
        return self.queries+self.low+self.high

    def report(self,labels,sign=1,*,departure=False):
        """One test. On the axis, only departure has conditional size."""
        _sign(sign)
        if type(departure) is not bool:
            raise ValueError("choose one test in advance")
        if not self.queries:
            return False
        y={i:number(labels[i]) for i in self.indices}
        left,center,right=(y[i] for i in self.queries)
        nuisance=sum(y[j]-y[i] for i,j in zip(self.low,self.high,strict=True))/A
        arms=[sign*(v-center-nuisance) for v in (left,right)]
        if departure:
            return R-min(arms)>F(3,16)
        return min(arms)>F(1,8)


def draw(data,rng=None,*,grid="diagonal"):
    validate(data)
    if grid not in GRIDS:
        raise ValueError("choose axis or diagonal")
    keys=GRIDS[grid]
    rng=SystemRandom() if rng is None else rng
    q={}
    pool=[[],[]]
    for i,(x,z) in enumerate(data):
        if x in LANDMARKS:
            q.setdefault(x,i)
        else:
            pool[z].append(i)
    if any(x not in q for x in keys) or min(map(len,pool))<A:
        return Purchase((),(),(),grid)
    return Purchase(tuple(q[x] for x in keys),tuple(rng.sample(pool[0],A)),
                    tuple(rng.sample(pool[1],A)),grid)


def _majority(data,sign,rho):
    validate(data)
    _sign(sign)
    rho=number(rho)
    if not 0<rho<=F(1,2):
        raise ValueError("invalid margin")
    counts=defaultdict(Counter)
    for x,z in data:
        if x not in LANDMARKS:
            counts[x][z]+=1
    return rho,{x:int(c[1]>c[0]) for x,c in counts.items()},sum(min(c[0],c[1]) for c in counts.values())


def rival(data,sign=1,rho=F(1,2)):
    """Ordinary U. Fixed alternative, pool-dependent null with nuisance sign*rho*z."""
    rho,chosen,miss=_majority(data,sign,rho)
    f0={x:sign*rho*(F(1,2)-z) for x,z in chosen.items()}
    f0.update({x:F() for x in LANDMARKS})
    f1={x:sign*rho/2 for x in chosen}
    f1.update({q:sign*rho*int(q!='0') for q in LANDMARKS})
    distance=sum((f1[x]-f0[x]-sign*rho*z)**2 for x,z in data)
    if distance!=rho*rho*miss:
        raise ArithmeticError("wrong minority count")
    return f1,f0,distance


def boundary_rivals(data,grid,sign=1,rho=F(1,2)):
    """Return (f_alt,g_alt(1),f_null,g_null(1),sum of squared differences).

    Both g(0)=0. All query values are included. On the axis the alternative
    depends on the pool. On the diagonal the null depends on it.
    """
    rho,chosen,miss=_majority(data,sign,rho)
    u=F(1,4)
    if grid=="axis":
        null={x:u for x in chosen}
        null.update({q:R for q in LANDMARKS if q!='0'})
        alt={x:u-rho*z for x,z in chosen.items()}
        alt.update({q:R-rho for q in LANDMARKS if q!='0'})
        g1,g0=rho,F(0)
    elif grid=="diagonal":
        alt={x:u-rho for x in chosen}
        alt.update({q:(R if q in QUERY else u)-rho for q in LANDMARKS if q!='0'})
        null={x:u-rho+rho*z for x,z in chosen.items()}
        null.update({q:(R if q in QUERY else u) for q in LANDMARKS if q!='0'})
        g1,g0=F(0),-rho
    else:
        raise ValueError("choose axis or diagonal")
    alt['0']=null['0']=F(0)
    err=sum((alt[x]-null[x]+(g1-g0)*z)**2 for x,z in data)
    if err!=rho*rho*miss:
        raise ArithmeticError("wrong minority count")
    return ({i:sign*y for i,y in alt.items()},sign*g1,
            {i:sign*y for i,y in null.items()},sign*g0,err)


def bounds():
    # Exact marginal binomial tails, with a union bound for shortages.
    shortage=3*F(9,10)**N+2*F(sum(comb(N,k)*3**(N-k) for k in range(A)),4**N)
    s2=F(2*A,(2*A-1)*16)
    noise=(2+F(2,A))*SIGMA**2
    variance=2*s2/A+noise
    size=variance/(variance+F(1,8)**2)
    power=1-shortage-2*variance/(variance+F(3,8)**2)
    clash=F(comb(N,2),8*K)
    return dict(shortage=shortage,variance=variance,size=size,
                average_power=power,pool_power_at_witness=F(1,10)+clash,
                departure_average_size=2*variance/(variance+F(3,16)**2),
                axis_conditional_size=2*noise/(noise+F(3,16)**2),
                departure_average_power=1-shortage-variance/(variance+F(5,16)**2),
                no_conflict_probability_lower=1-clash)


if __name__=='__main__':
    print("Histories",N,"maximum purchases",3+2*A)
    for key,value in bounds().items():
        print(key,float(value))
