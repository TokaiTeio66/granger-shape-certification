"""Rigorous finite-N check of the isolated-row construction in dimension 3.

No random numbers or simulations.  Returns rational outer enclosures on
expected all-label Gaussian KL for the fixed and the pool-specific nulls.
"""
import csv
from math import comb
from pathlib import Path
from fractions import Fraction as F

BASE = Path(__file__).resolve().parent
SCALES = (F(1,7), F(2,15))
EXPONENTS = tuple(range(8, 57, 4))


def root_box(x, n, digits=48):
    """Enclose x**(1/n) in [0,1] by bisection over integer numerators."""
    if not 0 <= x <= 1 or n <= 0:
        raise ValueError("root_box expects x in [0,1] and n positive")
    den = 10**digits
    target = (x.numerator*den**n)//x.denominator
    lo,hi = 0,den+1
    while hi-lo>1:
        m=(lo+hi)//2
        if m**n<=target:
            lo=m
        else:
            hi=m
    if not F(lo,den)**n <= x < F(hi,den)**n:
        raise ArithmeticError("bad root bracket")
    return F(lo,den), F(hi,den)


def width(N,p):
    # a=2|M| is uniform on [0,S], S=(sqrt(3)/2)*N^(-3p).
    p=F(p)
    P,Q=p.numerator,p.denominator
    return root_box(F(3,4)**Q / N**(6*P), 2*Q)


def enclose(N,p,even=14):
    """Compute a Bonferroni lower bound at even order and upper at even-1."""
    if not isinstance(N,int) or N<=1 or even<2 or even%2:
        raise ValueError("invalid size or truncation order")
    lo,hi=width(N,p)
    if hi>=F(1,4):
        raise ValueError("need disjoint query cubes fully inside the interior")
    def moment(j,upper):
        return (hi if upper else lo)**j/(j+1)
    def addend(k,upper):
        # E[a^2 1{X outside query balls} P{neighbor | X,a}^k]
        g=1-F(2-F(1,2**k),k+1)
        coefs=[1,-3*g,3*g*g,-g**3-3]
        sign=1 if k%2 else -1
        return comb(N-1,k)*sum(sign*c*moment(2+3*k+j,upper==(sign*c>0))
                                for j,c in enumerate(coefs))
    def bound(order,upper):
        return F(N,8)*(3*moment(5,upper)+sum(
            addend(k,upper) for k in range(1,min(order,N-1)+1)))
    pre=(F(N,8)*moment(2,False),F(N,8)*moment(2,True))
    post=(bound(even,False),bound(even-1,True))
    if not 0<post[0]<=post[1]<=pre[1]:
        raise ArithmeticError("use a higher even order for these settings")
    return pre,post


def fixed_ramp(N,p,digits=48):
    """Fixed null with both arms tied. Enclose its exact polynomial.
    
    A = sqrt(3)*rho**2, rho = N**(-p)/2. Integration of the tail gives
    8*N*A**2*int_0^1 v*(1-v)*(rho-A*v)**3 dv.
    """
    p=F(p)
    u,v=p.numerator,p.denominator
    if not isinstance(N,int) or N<2 or p<=0 or N**u<2**v:
        raise ValueError("need 0 < rho <= 1/4")
    rho=tuple(t/2 for t in root_box(F(1,N**u),v,digits))
    rt=tuple(2*t for t in root_box(F(3,4),2,digits))
    def limit(high):
        total=F()
        for j in range(4):
            ix=int(bool(high)!=(j%2==1))
            total+=F(8*N*(-1)**j*comb(3,j),(j+2)*(j+3))*rt[ix]**(j+2)*rho[ix]**(j+7)
        return total
    lower,upper=limit(False),limit(True)
    if not 0<lower<=upper:
        raise ArithmeticError("increase the root precision")
    return lower,upper


def outer(interval, digits=24):
    den=10**digits
    low,high=interval
    return F((low*den)//1,den),F(-((-high*den)//1),den)


def run():
    output=[]
    for p in SCALES:
        for e in EXPONENTS:
            N=2**e
            pre,post=map(outer,enclose(N,p))
            ramp=outer(fixed_ramp(N,p))
            for name,(l,h) in zip(("zero","ramp","isolated"),(pre,ramp,post),strict=True):
                if h-l>= F(1,10**15):
                    raise ArithmeticError("interval too wide")
                output.append(dict(N=N,log2_N=e,p=str(p),null=name,
                    lower=str(l), upper=str(h), value=float((l+h)/2),gap=float(h-l)))
    with (BASE/"divergence.csv").open("w", newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    print(len(output),"intervals; widest",max(r["gap"] for r in output))
    for r in output:
        if r["log2_N"] in (8,32,56):
            print(r["log2_N"],r["p"],r["null"],r["value"])
    return output


if __name__=="__main__":
    run()
