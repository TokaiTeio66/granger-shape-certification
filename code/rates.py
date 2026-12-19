"""Numerical evaluation of the finite-query error scale, not a confidence bound.

For each reference-score segment [l,r], p(y)=c*y**alpha. Contiguous
segments may have upward jumps. Use the same profile as the theorem.
"""
from dataclasses import dataclass
from math import exp, expm1, log, log1p, sqrt, isfinite, fsum
from fractions import Fraction
from sys import float_info
from numbers import Integral
from transport import exact_transport
from verify import number


def represented(x):
    """Convert to a normal binary64 number without dropping a nonzero value."""
    y=float(x)
    if not isfinite(y) or (x and abs(y)<float_info.min):
        raise ArithmeticError("positive scale outside normal binary64 range")
    return y


def integral_power(l,r,a):
    """Accurate on coalescing rational or floating-point intervals.

    Convert the relative *width* once. Dividing two rounded endpoints first
    can lose a large part of a tiny but representable interval.
    """
    l,r=number(l),number(r)
    if r<=l:
        return 0.
    if not a:
        return represented(r-l)
    u=a+1
    x=represented(r)
    if not l:
        if u<=0:
            raise ValueError("divergent integral")
        out=x**u/u
    else:
        y=represented(l)
        log_ratio=log1p(-represented((r-l)/r)) if 2*l>=r else log(y)-log(x)
        if u==0:
            out=-log_ratio
        elif u>0:
            out=x**u*(-expm1(u*log_ratio))/u
        else:
            out=y**u*expm1(-u*log_ratio)/u
    if out<float_info.min or not isfinite(out):
        raise ArithmeticError("power integral outside normal binary64 range")
    return out


@dataclass(frozen=True)
class Profile:
    pieces: tuple

    def __post_init__(self):
        end=0.
        value=0.
        for l,r,c,a in self.pieces:
            if (not all(map(isfinite,(l,r,c,a))) or end!=l or r<=l or c<=0
                    or a<0 or c*l**a<value*(1-1e-12)):
                raise ValueError("positive nondecreasing adjoining power segments from zero")
            end,value=r,c*r**a
        if not self.pieces:
            raise ValueError("at least one segment required")

    @classmethod
    def radius(cls,d):
        return cls(((0.,1.,float(d),float(d-1)),))

    @classmethod
    def return_map_2d(cls,tau):
        tau=number(tau)
        if not 0<=tau<=1:
            raise ValueError("return parameter must be in [0,1]")
        return cls(tuple(piece for piece in ((0.,tau,2.,1.),
                     (tau,(1+tau)/2,2*(1+tau),0.)) if piece[0]<piece[1]))

    def capacity(self,s,t,j,M):
        return self.optimum(s,t,j,M)[0]

    def optimum(self,s,t,j,M):
        """Integral and slope multiplier (infinity denotes full saturation)."""
        s,t=map(number,(s,t))
        if not (0<=s<=t<=self.pieces[-1][1] and j>1 and M>=0):
            raise ValueError("invalid gap, exponent or moment budget")
        if M==0 or s==t:
            return 0.,0.
        parts=[(max(number(l),s),min(number(r),t),c,a) for l,r,c,a in self.pieces
               if min(r,t)>max(l,s)]
        mass=fsum(c*integral_power(l,r,a) for l,r,c,a in parts)
        if mass<=0 or not isfinite(mass):
            raise ArithmeticError("invalid mass in binary64")
        if M>=mass:
            return represented(t-s),float('inf')

        def values(u):
            # The optimal slope is min(1,u*p^(-1/(j-1))).
            slope=energy=0.
            if u==0:
                return 0.,0.
            for l,r,c,a in parts:
                if u>= (c*r**a)**(1/(j-1)):
                    z=r
                elif a==0 or u<=(c*l**a)**(1/(j-1)):
                    z=l
                else:
                    z=min(r,max(l,number(exp(((j-1)*log(u)-log(c))/a))))
                integ=c**(-1/(j-1))*integral_power(z,r,-a/(j-1))
                slope+=z-l+u*integ
                energy+=c*integral_power(l,z,a)+u**j*integ
            return slope,energy

        lo=0.
        hi=max((c*r**a)**(1/(j-1)) for l,r,c,a in parts)
        # Cover the full binary64 exponent span, then all mantissa bits.
        # A fixed number of absolute halvings can lose relative accuracy
        # even for a normal budget and a constant density.
        for _ in range(2*float_info.max_exp+float_info.mant_dig+4):
            mid=lo+(hi-lo)*.5
            if mid==lo or mid==hi:
                break
            value,energy=values(mid)
            if abs(energy-M)<=2e-14*M:
                break
            if energy<M:
                lo=mid
            else:
                hi=mid
        value,energy=values(mid)
        if not (0<value<=(t-s)*(1+1e-10) and abs(energy-M)<=1e-8*M):
            raise ArithmeticError("scale outside numerical tolerance; rescale inputs")
        return min(value,represented(t-s)),mid

    def density(self,y):
        for l,r,c,a in self.pieces:
            if l<=y<r:
                # Decide which segment contains the exact input before the
                # optional numerical evaluation of its power coefficient.
                if a==int(a) and a<=10000:
                    return number(c)*number(y)**int(a)
                value=c*float(y)**a
                if not isfinite(value) or (not value and y):
                    raise ArithmeticError("level density outside floating-point range")
                return value
        raise ValueError("the design level must lie inside the supplied profile")


def transport(Q,a,r0):
    """Exact for the specified cap, then rounded once for the rate display."""
    opt=exact_transport(Q,a,r0)
    result=float(opt)
    if opt and result<=0:
        raise ArithmeticError("local cost below floating-point range")
    return result


@dataclass(frozen=True)
class Gap:
    left: Fraction
    right: Fraction
    imbalance: float
    purchase: float
    ordinary: float
    pair: float

    @property
    def cost(self):
        return abs(self.imbalance)*max(self.purchase,self.ordinary,self.pair)


@dataclass(frozen=True)
class Price:
    local: float
    gaps: tuple

    @property
    def total(self):
        return self.local+fsum(g.cost for g in self.gaps)


def positive_budget(q):
    """Round a nonnegative exact budget, saturating above binary64."""
    try:
        value=float(q)
    except OverflowError:
        return float("inf")
    if q and not value:
        raise ArithmeticError("positive slope budget below floating-point range")
    return value


def price(Q,a,N,b,delta,kappa=1.,levels=None,profile=None):
    """Compute R_kappa(a). Default score is the maximum absolute coordinate.

    kappa=1 gives the conditional rate even if the law is known; kappa=0
    gives the known-law average rate. For other scores supply both 'levels'
    (same order as Q) and the reference 'profile' unless all levels coincide.
    """
    Q=tuple(tuple(map(number,q)) for q in Q)
    a=tuple(map(number,a))
    if (len(Q)<2 or not Q[0] or len(set(Q))!=len(Q)
            or any(len(q)!=len(Q[0]) or max(map(abs,q))>1 for q in Q)
            or len(a)!=len(Q) or sum(a)!=0):
        raise ValueError("distinct queries in the cube and an exactly zero-sum contrast required")
    if (not all(isinstance(i,Integral) and not isinstance(i,bool) for i in (N,b))
            or not 1<=b<=N or not 0<=delta<=1 or not 0<=kappa<=1):
        raise ValueError("invalid budget or noise parameters")
    d=len(Q[0])
    N,b=int(N),int(b)
    delta,kappa=map(number,(delta,kappa))
    if levels is None:
        levels=tuple(max(map(abs,q)) for q in Q)
        if profile is None:
            profile=Profile.radius(d)
    y=tuple(map(number,levels))
    if len(y)!=len(a) or min(y)<0:
        raise ValueError("invalid query levels")
    unique=sorted(set(y))
    if len(unique)>1 and delta>0 and profile is None:
        raise ValueError("score profile required")
    r0=max(N**(-1/(d+2)),1/sqrt(b))
    gaps=[]
    for l,r in zip(unique,unique[1:]):
        C_exact=sum(v for v,u in zip(a,y) if u<=l)
        C=float(C_exact)
        s,t=l,r
        if C_exact and not C:
            raise ArithmeticError("coefficient below floating-point resolution")
        length=represented(r-l)
        if delta==0:
            B,F2,Fp=length,0.,0.
        else:
            B=length if b*delta**2<=1 else length/(float(delta)*sqrt(b))
            F2=profile.capacity(s,t,2,positive_budget(1/(N*delta**2)))
            budget=positive_budget(kappa**d/(N*N*delta**(d+2)))
            Fp=profile.capacity(s,t,d+2,budget)
        gaps.append(Gap(s,t,C,float(B),float(F2),float(Fp)))
    return Price(transport(Q,a,r0),tuple(gaps))


def prediction_width(s,d,N,delta):
    """D_N(s) in Appendix C.3 with radial weight y^(d-1), even if s>1."""
    if (not all(isinstance(i,Integral) and not isinstance(i,bool) for i in (d,N))
            or d<1 or N<1 or not 0<=s<=2 or not 0<delta<=1):
        raise ValueError("distance, dimension, history count or noise scale invalid")
    d,N=int(d),int(N)
    delta=number(delta)
    budget=positive_budget(1/(N*delta**2))
    p=Profile(((0.,2.,1.,d-1),))
    return min(represented(s),N**(-1/(d+2)))+p.capacity(0,s,2,budget)


if __name__=="__main__":
    q=[[s]*3 for s in (-.5,0,.5)]
    rho=2.**-9
    for kappa in (0.,rho**(1/3),1.):
        for a in ([-1,0,1],[0,-1,1]):
            result=price(q,a,round(rho**-7),round(rho**-6),rho**2,kappa)
            print("contrast",a,"uncertainty",kappa,"total",result.total,result)
