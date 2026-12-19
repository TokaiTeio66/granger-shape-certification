"""Run a finite-list design, then a separate illustrative fixed-subset analysis.

The responses use +/- ||x||_infinity or a prespecified arm size of 0.17.
They demonstrate the interfaces and are not empirical power measurements.
"""
from math import sqrt
from random import Random
from fractions import Fraction as F
from design import prepare, fixed_claim
from experiment import Q, SIGMA, lattice


def demonstration():
    x,z=lattice(.125,1)
    # Columns correspond to sustained queries at -1/2,-1/4,0,1/4,1/2.
    A=[[0,1,-1,0,0],[0,0,-1,1,0],[0,-1,0,1,0],[0,.5,-1,.5,0]]
    d=prepare(x,z,Q,A,b=16,sigma=SIGMA)
    print("number of contrasts",len(A),"rank",d.rank)
    print("maximum direction leverage",round(float(max(d.leverages)),6))
    plan=d.draw(Random(42))
    print("one-round indices",plan.indices)
    labels={i:max(abs(x[i])) for i in plan.indices}
    result=plan.evaluate(labels)
    print("one-round estimates", [round(float(w),6) for w in result.estimates])
    print("simultaneous allowances", [round(sqrt(v),6) for v in result.radius_sq])
    print("positive claims with generic bound",result.passes([0]*4))
    # A separate study of ONE subset designed without using outcomes.
    indices=[next(i for i,v in enumerate(x) if (q==v).all() and z[i]==.125)
             for q in Q[1:4]]
    contrasts=A+[[0,-1,1,0,0],[0,0,1,-1,0]]
    both=fixed_claim(x,z,Q,contrasts,indices,SIGMA)
    print("common-proxy indices",tuple(indices))
    pre=fixed_claim(x,z,Q,contrasts[:2],indices,SIGMA)
    for sign in (1,-1):
        data={i:sign*max(abs(x[i])) for i in indices}
        out=both.simultaneous(data,F(1,10))
        ok=out.passes([0]*len(contrasts))
        print("simultaneous sign",sign,"U",all(ok[:2]),"inverted U",all(ok[-2:]))
    example=dict(zip(indices,(F(17,100),0,F(17,100)),strict=True))
    print("0.17 prespecified U (Cantelli)",pre.report(example,[0,0],F(1,10)))
    out=both.simultaneous(example,F(1,10))
    print("0.17 simultaneous U",all(out.passes([0]*len(contrasts))[:2]))
    print("Do not pool discoveries from separate procedures at one nominal size.")


if __name__=="__main__":
    demonstration()
