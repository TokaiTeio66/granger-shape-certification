"""End-to-end scalar-proxy comparison and shape decisions for a finite grid.

See BRIDGE.md for the two simultaneous guarantees and the role of matching.
Choose the source-only plan first, inspect the proxies once, and reveal only
the labels named by the resulting plan. No output uses an asymptotic rate
in place of a confidence allowance.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import accumulate
from math import lcm
from numbers import Integral
from random import SystemRandom

from bridge_bounds import evaluate_step,line_cost,uniform_cost
from calibration import lengths
from design import choose,Decisions
from matching import plan_link,radius,Settings
from rates import Profile
from shapes import pair_row,Geometry,root_upper
from verify import number,max_distance


@dataclass(frozen=True)
class Observation:
    """One high-minus-low pair of grid levels after interior corrections."""
    weights: tuple
    fixed: F
    calibrated: F
    proxy_var: F
    details: tuple


@dataclass(frozen=True)
class Purchase:
    actual: tuple
    noise: F
    observation: Observation


@dataclass(frozen=True)
class Results:
    given_pool: Decisions
    given_sources: Decisions


@dataclass(frozen=True)
class Plan:
    purchases: tuple
    geometry: Geometry
    risk: F

    @property
    def indices(self):
        return tuple(sorted({i for p in self.purchases for i,v in p.actual if v}))

    def evaluate(self,labels):
        """Use one response per purchased row, even if a pair repeats."""
        y={i:number(labels[i]) for i in self.indices}
        fitted=[]
        variances=[]
        fixed=[]
        average=[]
        for buy in self.purchases:
            ob=buy.observation
            fitted.append(sum((w*y[i] for i,w in buy.actual),F()))
            fixed.append(ob.fixed)
            average.append(min(ob.fixed,ob.calibrated+root_upper(ob.proxy_var/self.risk)))
            variances.append(buy.noise/self.risk)
        def output(bias):
            return Decisions(tuple(fitted),tuple(variances),tuple(bias),self.geometry)
        return Results(output(fixed),output(average))


def terminal(p,Z,ids,q,center,width,use_quadrature):
    """Integrate the proxy over an interval at one terminal."""
    left=center-width/2
    eligible=[i for i in ids if left<=Z[i]<=left+width]
    if use_quadrature and eligible:
        mass=lengths((Z[i]-left)/width for i in eligible)
        obs=tuple(zip(eligible,mass,strict=True))
    else:
        obs=tuple((i,F(1,len(ids))) for i in ids)
    src=p.L*sum(a*max_distance(p.X[i],q) for i,a in obs)
    proxy=p.G*uniform_cost(((Z[i],a) for i,a in obs),center,width)
    return obs,src,proxy


def observe(p,link,Z):
    """Exact candidate weights and coverage costs before any purchases."""
    values=[F() for _ in Z]
    src=det=bias=variance=F()
    use_q=p.R**2>48*link.tolerance**2
    for ids,j,center,sign in zip(link.terminals,(link.low,link.high),link.centers,(-1,1),strict=True):
        mass,xterm,zterm=terminal(p,Z,ids,p.Q[j],center,link.width,use_q)
        for i,m in mass:
            values[i]+=sign*m
        src+=xterm
        det+=xterm+zterm
    methods=[]
    estimates=[evaluate_step(p,strip,Z) for strip in link.steps]
    if any(est is None for est in estimates):
        # On total short-step failure drop all interior corrections.  Only
        # the conditional-on-pool bound is used in this case.
        methods.append("fallback after empty proxy rectangle")
    else:
        for strip,est in zip(link.steps,estimates,strict=True):
            methods.append(est.method)
            for (i,k),v in zip(strip.pairs,est.signed,strict=True):
                values[i]-=v
                values[k]+=v
                src+=p.L*abs(v)*max_distance(p.X[i],p.X[k])
            bias+=est.bias
            variance+=est.variance
    fixed=src+p.G*line_cost(zip(Z,values,strict=True))
    cal=fixed if any(est is None for est in estimates) else det+bias
    return Observation(tuple(values),fixed,cal,variance,(link.status,*methods))


def buy(p,Z,ob,limit,rng):
    """Pay for each selected row at most once; exact integer CDFs."""
    weights=ob.weights
    if sum(weights):
        raise ArithmeticError("intercept leakage")
    nonzero=tuple((i,v) for i,v in enumerate(weights) if v)
    noise=p.sigma**2*sum((v*v for _,v in nonzero),F())
    if len(nonzero)<=limit:
        return Purchase(nonzero,noise,ob)
    pairs=limit//2
    if not pairs:
        raise ValueError("need at least two slots to resample")
    den=lcm(*(v.denominator for _,v in nonzero))
    pos=tuple(accumulate(max(0,int(v*den)) for v in weights))
    neg=tuple(accumulate(max(0,int(-v*den)) for v in weights))
    if pos[-1]!=neg[-1] or not pos[-1]:
        raise ArithmeticError("unbalanced masses")
    total=F(pos[-1],den)
    hit={}
    for _ in range(pairs):
        for cdf,s in ((pos,1),(neg,-1)):
            i=choose(cdf,rng)
            hit[i]=hit.get(i,0)+s
    observed=tuple((i,total*c/pairs) for i,c in sorted(hit.items()))
    spread=p.L*max(max(v)-min(v) for v in zip(*p.X,strict=True))+p.G*(max(Z)-min(Z))
    noise+=(2*p.sigma**2+spread**2/2)*total**2/pairs
    return Purchase(observed,noise,ob)


@dataclass(frozen=True)
class SourcePlan:
    X: tuple
    y: tuple
    Q: tuple
    R: F
    lower: F
    kappa: F
    sigma: F
    L: F
    G: F
    b: int
    links: tuple

    def draw(self,Z,gamma=F(1,10),rng=None):
        """Bind proxies and draw one purchase plan, with gamma set in advance."""
        rng=SystemRandom() if rng is None else rng
        gamma=number(gamma)
        if not 0<gamma<1:
            raise ValueError("use a risk strictly between zero and one")
        Z=tuple(map(number,Z))
        if len(Z)!=len(self.X) or any(abs(z-u)>self.R for z,u in zip(Z,self.y,strict=True)):
            raise ValueError("one proxy per history within the known support required")
        m=len(self.Q)
        rows=[]
        purchases=[]
        limit=self.b//(m-1)
        for link in self.links:
            rows.append(pair_row(m,link.high,link.low))
            if limit<2:
                bound=self.L*max_distance(self.Q[link.high],self.Q[link.low])
                obs=Observation((F(),)*len(Z),bound,bound,F(),("insufficient budget",))
                purchases.append(Purchase((),F(),obs))
            else:
                ob=observe(self,link,Z)
                purchases.append(buy(self,Z,ob,limit,rng))
        plan=Plan(tuple(purchases),Geometry.build(rows,self.Q,self.L),gamma/(2*(m-1)))
        if len(plan.indices)>self.b:
            raise ArithmeticError("budget exceeded")
        return plan


def source_plan(X,Q,b,sigma,support_radius,lower,kappa,L=1,G=1,*,
                score=radius,profile=None,settings=None):
    """Make the fixed grid and all decisions that must precede proxy access.

    The conditional proxy law given all sources must have a density at least
    'lower' relative to uniform over score(x) +/- support_radius. The parameter
    kappa bounds total variation of the unit-rescaled laws at score distance
    at most support_radius/sqrt(3). Each proxy must be independent given the
    sources. Coordinates and calculations may be rational.
    """
    X,Q=[tuple(tuple(map(number,row)) for row in data) for data in (X,Q)]
    sigma,R,lower,kappa,L,G=map(number,(sigma,support_radius,lower,kappa,L,G))
    if (len(X)<4 or not X[0] or len(Q)<2 or len(set(Q))!=len(Q) or
            any(len(x)!=len(X[0]) or max(map(abs,x))>1 for x in X+Q)):
        raise ValueError("need at least four rows and two distinct queries in one cube")
    if (not isinstance(b,Integral) or isinstance(b,bool) or not 1<=b<=len(X) or
            not 0<lower<=1 or not 0<=kappa<=1 or min(R,sigma,L,G)<=0 or R*R>3):
        raise ValueError("invalid budget, support radius, or bounds")
    b=int(b)
    y=tuple(number(score(row)) for row in X)
    h=tuple(number(score(row)) for row in Q)
    if min(y+h)<0:
        raise ValueError("use a nonnegative score")
    if profile is None and score is radius:
        profile=Profile.radius(len(X[0]))
    ordered=sorted(range(len(Q)),key=lambda i:(h[i],i))
    k=len(Q)-1
    if settings is None:
        settings=(None,)*k
    if len(settings)!=k:
        raise ValueError("one source-only setting per consecutive link in score order")
    links=tuple(plan_link(X,y,Q,h,i,j,max(1,b//k),R,kappa,profile,a)
                for i,j,a in zip(ordered[:-1],ordered[1:],settings,strict=True))
    return SourcePlan(X,y,Q,R,lower,kappa,sigma,L,G,b,links)


def thin(X,Z,support_radius,bound,density,score=radius,rng=None):
    """Known laws only. Keep each row with probability bound/density(x,u).

    The density ratio is on the unit residual axis. The returned subset
    determines a fresh source_plan with lower=1 and kappa=0. Handle too few
    retained rows by abstention. Never repeat thinning to obtain better counts.
    """
    R,lower=map(number,(support_radius,bound))
    if min(R,lower)<=0 or lower>1 or R**2>3:
        raise ValueError("invalid uniform reference width or retention rate")
    rng=SystemRandom() if rng is None else rng
    result=[]
    for j,(x,z) in enumerate(zip(X,Z,strict=True)):
        x=tuple(map(number,x))
        u=F(1,2)+(number(z)-number(score(x)))/(2*R)
        if not 0<=u<=1:
            raise ValueError("proxy outside support")
        ratio=number(density(x,u))
        if ratio<lower:
            raise ValueError("density is below the supplied lower bound")
        probability=lower/ratio
        if rng.randrange(probability.denominator)<probability.numerator:
            result.append(j)
    return tuple(result)


def fixture(short=False):
    """Two interior steps and two disjoint pairs of strips, with exact inputs."""
    X=[]
    Z=[]
    for j in range(16):
        # s=0, t=9/16, v=1/16, step=1/4, R=1/2, bins=2 or long steps.
        start=F(1,16)+(j%2)*F(1,4)
        mid=start+F(1,8)
        offset=F(2*(j//4)+1,128)-F(1,32)
        move=F(1,4) if j%4<2 else F(0)
        X.extend(((0,),(F(9,16),),(mid,),(mid,)))
        Z.extend((F(1,16),F(9,16),start+move+offset,
                  start+F(1,4)-move-offset))
    match=(F(1,8),)*2 if short else (None,)*2
    opt=Settings(F(1,16),2,match)
    return X,Z,[(0,),(F(9,16),)],opt


if __name__=='__main__':
    from random import Random
    for kind,kappa in [(True,F(1,8)),(False,F(1,8)),(False,F(0))]:
        X,Z,Q,opt=fixture(kind)
        p=source_plan(X,Q,24,F(1,32),F(1,2),F(1,2),kappa,settings=[opt])
        plan=p.draw(Z,rng=Random(17))
        labels={i:10**24+X[i][0]+Z[i] for i in plan.indices}
        out=plan.evaluate(labels)
        print(plan.purchases[0].observation.details,"pairs per step",
              [len(s.pairs) for s in p.links[0].steps],
              "purchases",len(plan.indices),"estimate",float(out.given_pool.estimates[0]))
