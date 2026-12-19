"""Independent integer checks of the moving-site calculation in Appendix B.8.

Complete finite graph computations and rank checks, not an asymptotic proof.
The module has no dependency on the submitted numerical code or external data.
"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json, math, sys
import numpy as np

if not __debug__:
    raise RuntimeError("do not turn off assertions")

def rank(a):
    a=[list(map(F,row)) for row in a]
    n=0
    for c in range(len(a[0])):
        pivot=next((i for i in range(n,len(a)) if a[i][c]),None)
        if pivot is None:
            continue
        a[n],a[pivot]=a[pivot],a[n]
        for i in range(n+1,len(a)):
            f=a[i][c]/a[n][c]
            a[i]=[x-f*y for x,y in zip(a[i],a[n],strict=True)]
        n+=1
    return n

def check_overlaps():
    # W=(|U_1|,...,|U_{d+j}|). D[a]W=W[a+j]-W[a].
    tests=0
    for d in range(3,13):
        for j in range(1,d):
            x=[[int(k==i+j)-int(k==i) for k in range(d+j)] for i in range(d)]
            z=[[u-v for u,v in zip(row,x[0],strict=True)] for row in x[1:]]
            assert rank(x)==d and rank(z)==d-1
            tests+=1
    return tests

def distances(a):
    out=np.zeros((len(a),len(a)),dtype=np.int64)
    for y in a.T:
        np.maximum(out,abs(y[:,None]-y[None,:]),out=out)
    return out

def check_geometry(d,b,neg=False):
    # Points in [-1,1]^d on a 1/b lattice. Integer code uses scale unit.
    points=list(product(range(-b if neg else 0,b+1),repeat=d))
    root=points.index((0,)*d)
    x=np.array(points,dtype=np.int64)
    n=len(x)
    unit=math.lcm(*range(1,b+1))*b
    assert (6*d+4)*4*unit*n < 2**59
    original=distances(x)*(unit//b)
    a=np.abs(x[:,0])
    z=np.abs(x[:,1:])-a[:,None]
    r=np.abs(z).max(axis=1)
    height=np.abs(x).max(axis=1)
    span=height-np.abs(x).min(axis=1)
    c=6*d+4
    totals=[]
    for s in range(b+1):
        rstar=np.maximum(r-2*s,0)
        delta=np.maximum(1,r)*b
        dims=z*rstar[:,None]*(unit//delta)[:,None]
        assert np.all(dims*delta[:,None]==z*rstar[:,None]*unit)
        vertical=rstar*a*(unit//(b*b))
        assert np.all(vertical*b*b==rstar*a*unit)
        ds=np.column_stack((dims,vertical))
        assert np.all(ds[span<=s]==0)
        compressed=distances(ds)
        assert np.all(compressed<=4*original)
        lengths=c*original-compressed
        assert np.all(2*lengths>=c*original)
        # Exact dense shortest distance from the origin.
        price=lengths[root].copy()
        todo=np.ones(n,dtype=bool)
        todo[root]=False
        for _ in range(n-1):
            j=np.argmin(np.where(todo,price,2**60))
            todo[j]=False
            np.minimum(price,price[j]+lengths[j],out=price)
        assert np.all(price[span<=s]==c*original[root,span<=s])
        assert np.all(abs(price[:,None]-price[None,:])<=lengths)
        # Check the inverse estimates when the cutoff is exceeded. The
        # inequalities below are cleared of denominators using unit.
        far=(r[:,None]>4*s)&((r[:,None]-4*s)*unit>compressed*b)
        assert np.all(distances(z)[far]*unit<=4*compressed[far]*b)
        assert np.all((abs(a[:,None]-a[None,:])*r[:,None])[far]*unit<=3*compressed[far]*b*b)
        totals.append(dict(s_lattice=s,required_anchors=int(np.sum(span<=s)),
                           inverse_pairs=int(np.sum(far)),all_pairs=n*n))
    return dict(d=d,b=b,negative=neg,n=n,integer_scale=unit,counts=totals)

def phase():
    # delta=rho^t, gap=rho^g, all exponents exact.
    exact=0
    for d in range(3,13):
        for t in (F(0),F(1,2),F(1),F(3,2),F(5),F(13)):
            base=d+max(2,2*t)
            b=2+2*t
            pair=(1+t)*F(d+2,2)
            for j in range(85):
                g=F(j,4)
                K=max(base,min(pair,b+(d-1)*g))
                assert K>=b and base<=K<=max(base,pair)
                if t<=1:
                    assert K==base
                if t==5 and d==3:
                    assert K==(13 if j<=2 else 15 if j>=6 else 12+2*g)
                if pair>=base:
                    q=min(pair,b+(d-1)*g)
                    assert 2*q<=(1+t)*(d+2)
                    assert q<=2*(1+t)+min(g,1+t)*(d-1)
                exact+=1
    return exact

def section():
    # Independently intersect boxes at fixed first coordinate.
    n=0
    for r in range(1,33):
        for q in range(-r,r+1):
            for t in range(r+1):
                lo=max(-t,q-(r-t))
                hi=min(t,q+(r-t))
                assert hi-lo==min(2*t,2*(r-t),r-abs(q))
                assert all(max(t,abs(y))+max(r-t,abs(y-q))==r for y in range(lo,hi+1))
                n+=1
    return n

def run(folder):
    f=Path(folder)/'proof_direction.tex'
    s=f.read_text(encoding='utf8')
    assert all(t in s for t in (r'\label{app:moving}',r'K(s)',r'b_1 s^{1-d}',r'N A^2(s+A)^{d-1}'))
    g=[check_geometry(*args) for args in [(3,4,True),(3,9),(4,4),(5,3)]]
    counts=[v for entry in g for v in entry['counts']]
    return dict(check='finite identities only',source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
        geometry_runs=g,summary=dict(graph_cases=len(counts),source_pairs=sum(x['all_pairs'] for x in counts),
        saturation_checks=sum(x['required_anchors'] for x in counts),inverse_checks=sum(x['inverse_pairs'] for x in counts),
        section_checks=section(),exact_ranks=check_overlaps(),exponent_cases=phase()))
if __name__=="__main__":
    root=Path(__file__).resolve().parent
    result=run(root.parents[1]/'paper' if len(sys.argv)==1 else sys.argv[1])
    if len(sys.argv)==1:
        (root/'moving_check.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result['summary']))
