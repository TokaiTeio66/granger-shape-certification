"""Regenerate deterministic rational enclosures for the finite-lattice figure."""
import csv
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import numpy as np
from modulus import solve
from verify import certify

HERE = Path(__file__).resolve().parent
SIGMA = 1/32
Q = np.repeat(np.array([-.5,-.25,0,.25,.5])[:,None],2,axis=1)
CONTRASTS = {
    "asymmetry": [1,-1,0,1,-1],
    "endpoint":  [0,-1,0,1,0],
    "arm":       [0,0,-1,1,0],
    "outer":     [0,0,0,-1,1],
    "curvature": [0,.5,-1,.5,0],
}


def lattice(width, tau):
    rows = np.array(list(product(np.arange(-4,5)/4,repeat=2)))
    x = np.repeat(rows,2,axis=0)
    y = abs(x).max(axis=1)
    z = np.minimum(y,1+tau-y)+width*np.tile([-1,1],len(rows))
    return x,z


def generate():
    for width,tau in [(0,1),(.125,1),(.125,0)]:
        for b in (2,4,8,16,32,64,128,162):
            for name,a in CONTRASTS.items():
                yield width,tau,b,name,0,a
    for width,tau in [(0,1),(.125,1),(.125,0)]:
        for i in range(17):
            lam = i/16
            yield width,tau,16,'partial',lam,[0,-1,-lam,1+lam,0]


def run():
    results = []
    for width,tau,b,name,lam,a in generate():
        X,Z = lattice(width,tau)
        sol = solve(X,Z,Q,a,b,SIGMA)
        lo,hi = certify(sol,X,Z,Q,a,b,SIGMA)
        results.append(dict(width=width,tau=tau,b=b,name=name,lam=lam,
                            lower=str(lo),upper=str(hi),status=sol.status,
                            value=float((lo+hi)/2),gap=float(hi-lo)))
    path = HERE/"enclosures.csv"
    with path.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print("enclosures",len(results),"max width",max(v['gap'] for v in results))
    for r in results:
        if r['b']==16 and r['name']!='partial':
            print(r['width'],r['tau'],r['name'],f"{r['value']:.8f}",f"{r['gap']:.2g}")
    assert all(F(row["upper"])-F(row["lower"]) < F(1,100000) for row in results)
    # Necessity of a non-increasing modulus in b at fixed design.
    for width,tau in [(0,1),(.125,1),(.125,0)]:
        for name in CONTRASTS:
            subset = [r for r in results if (r['name'],r['width'],r['tau'])==(name,width,tau)]
            for a,b in zip(subset,subset[1:]):
                assert F(a['upper'])>=F(b['lower'])
    return results


if __name__=="__main__":
    run()
