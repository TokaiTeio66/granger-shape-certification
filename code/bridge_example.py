"""One specified archive. Conditional statements are defined in BRIDGE.md.

This is a deterministic stress test, not a sample or a power experiment.
The schedule, sources and template assignments are all fixed by row index.
The estimator receives its source inputs before any proxy values.
"""
from fractions import Fraction as F
from random import Random
from bridge import source_plan,Settings
from matching import radius
from shapes import turns,root_upper


LEVELS=(-F(9,16),F(0),F(9,16))
Q=tuple((q,)*3 for q in LEVELS)


def x_reference(i,n):
    """First coordinate is the radius. The second encodes a fixed row index."""
    value=F(5,16)+F(2*i+1-n,n)
    v=F(3,4)*min(F(3,8),max(F(),value-F(1,8)))
    return F(5,16),v,F(0)


def archive(n):
    if n<32 or n%32:
        raise ValueError("use a multiple of 32")
    x=[]
    z=[]
    for i in range(n):
        phase=i//(n//2)
        x.extend((Q[1-phase],Q[phase*2],x_reference(i,n),(F(5,16),F(0),F(0))))
        offset=F(2*(i%(n//2))+1,8*n)
        z.extend((F(phase,2)+offset,F(1,2)+offset,F(5,16)+F(2*i+1-n,n),F(15,128)))
    return tuple(x),tuple(z)


def alternative(x):
    return F(3,8)*radius(x)


def null_source(x):
    if x in Q:
        return F(0)
    if x[0]!=F(5,16) or x[2]!=0 or not 0<=x[1]<=F(9,32):
        raise ValueError("use the specified finite source design")
    return F(15,128)-F(3,4)*x[1]


def null_proxy(z):
    return F(9,16)*min(F(3,8),max(F(0),z-F(1,8)))


def permutation_diagnostic(source,plan,allowances,estimates):
    """Independent identity for the tied rival. Specialized to the stated order."""
    n=8192
    line=[x[1] for x in source.X[2::4]]
    center=sum(line)/n
    var=F(9,16)*F(2,512)*sum((v-center)**2 for v in line)/(n-1)
    one,two=plan.purchases
    if (center!=F(9,64) or var!=F(2675441583,70360154243072)
            or var>one.observation.proxy_var):
        raise ArithmeticError("incorrect conditional permutation bound")
    if one.noise!=F(17,536870912) or two.noise!=F(2051,2147483648):
        raise ArithmeticError("variance check")
    if (one.noise+two.noise)*10000>=F(1,100):
        raise ArithmeticError("insufficient probability slack")
    if not (abs(estimates[0])-allowances[0]>F(225,10000)
            and abs(sum(estimates))-sum(allowances)>F(225,10000)):
        raise ArithmeticError("insufficient mean slack")
    for ob in plan.purchases:
        if dict(ob.actual)!={i:w for i,w in enumerate(ob.observation.weights) if w}:
            raise ArithmeticError("the archive check uses no resampled links")


def check(n=8192,sign=1):
    if sign not in (-1,1):
        raise ValueError("use either prespecified sign")
    x,z=archive(n)
    # One common interior score line and three queries. On the line the
    # null slope magnitude is 3/4. Every line-to-query distance is >=5/16,
    # and every null value has magnitude <=15/128.
    for u,v in zip(x,z,strict=True):
        if alternative(u)!=null_source(u)+null_proxy(v):
            raise ArithmeticError("the two models must agree row by row")
    controls=(Settings(F(1,16),1),Settings(F(1,16),0))
    source=source_plan(x,Q,4*n,F(1,512),1,F(1,4),0,settings=controls)
    plan=source.draw(z,gamma=F(1,10),rng=Random(709))
    labels={i:10**21+sign*alternative(x[i]) for i in plan.indices}
    result=plan.evaluate(labels)
    rule=turns(LEVELS,inverted=sign<0)
    outcome=[]
    for d in (result.given_pool,result.given_sources):
        bounds=tuple(a+root_upper(v) for a,v in zip(d.bias,d.radius_sq,strict=True))
        outcome.append((d.estimates,bounds,d.region().contains_only(rule)))
    if n==8192:
        permutation_diagnostic(source,plan,outcome[1][1],outcome[1][0])
    return len(plan.indices),outcome


if __name__=="__main__":
    labels,outcome=check()
    print("N=32768, distinct purchases",labels)
    for name,(center,width,report) in zip(("given pool","given sources"),outcome):
        print(name,"estimates",tuple(map(float,center)),
              "allowances",tuple(round(float(t),7) for t in width),"U",report)
