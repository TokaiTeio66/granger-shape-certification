"""Integer cross-check of the directed-cycle formula, independent of supplement code.

Run from any folder with Python 3.10+. There is no external input or solver.
Distances use finite integer scales, including zero and very close levels.
"""
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from pathlib import Path
import json

def dags(n):
    pairs=tuple(combinations(range(n),2))
    orders=[{v:i for i,v in enumerate(p)} for p in permutations(range(n))]
    for digits in product((-1,0,1),repeat=len(pairs)):
        e=[p if d==1 else p[::-1] for p,d in zip(pairs,digits) if d]
        if e and any(all(order[a]<order[b] for a,b in e) for order in orders):
            yield e

def cycle_price(edges,h,w):
    # Enumerate cyclic lists of distinct comparisons, quotienting by rotation.
    best=None
    for r in range(1,len(edges)+1):
        for ids in combinations(range(len(edges)),r):
            for rem in permutations(ids[1:]):
                seq=(ids[0],)+rem
                num=sum(w[edges[i][1]][edges[j][0]] for i,j in zip(seq,seq[1:]+seq[:1]))
                den=sum(h[i] for i in seq)
                if best is None or num*best.denominator<best.numerator*den:
                    best=Q(num,den)
                    if not best: return best
    return best

def witness(edges,h,w,t):
    # On the original sites, solve the difference constraints by exact
    # simultaneous relaxation. Start all distances at zero (an extra root).
    n=len(w); p,q=t.numerator,t.denominator
    arcs=[(i,j,w[i][j]*q) for i in range(n) for j in range(n)]
    arcs.extend((j,i,-p*y) for (i,j),y in zip(edges,h))
    u=[0]*n
    for _ in range(n):
        v=u[:]
        for i,j,c in arcs:
            v[j]=min(v[j],u[i]+c)
        if v==u:
            assert all(abs(u[i]-u[j])<=q*w[i][j] for i,j in combinations(range(n),2))
            assert all(u[j]-u[i]>=p*y for (i,j),y in zip(edges,h))
            return u
        u=v
    return None

def checked(edges,h,w):
    v=cycle_price(edges,h,w)
    assert v>=0 and witness(edges,h,w,v) is not None
    assert witness(edges,h,w,v+Q(1,10**25)) is None
    return v

def shorten(d,i,j,c):
    # Closed form for adding one edge to an existing complete metric.
    return [[min(d[a][b],d[a][i]+c+d[j][b],d[a][j]+c+d[i][b])
             for b in range(len(d))] for a in range(len(d))]

def run():
    checks=zero=one_edge=0
    counts={}
    examples=[]
    for n in range(2,5):
        counts[n]=0
        for e in dags(n):
            k=counts[n]
            counts[n]+=1
            # Reorder sites and vary the small distance deterministically.
            x=[0,1+k%5,10**9+31,10**9+41][:n]
            x=x[k%n:]+x[:k%n]
            d=[[abs(a-b) for b in x] for a in x]
            for merged in (False,True):
                z=[a//3 for a in x]
                if merged: z[1]=z[0]
                if not merged: z=[(a*13)//10 for a in x]
                w=[[abs(a-b) for b in z] for a in z]
                for unequal in (False,True):
                    h=[1+(i*7+j*11+s*13+k)%19 if unequal else 1 for s,(i,j) in enumerate(e)]
                    val=checked(e,h,w); checks+=1
                    zero+=int(val==0)
                    tp=cycle_price(e,h,d)
                    ds=[checked(e,h,shorten(d,i,j,w[i][j])) for i,j in e]
                    one_edge+=len(ds)
                    pe=max(ds)
                    assert pe<=tp
                    if not unequal:
                        width=max(w[i][j] for i,j in e)
                        assert min(tp,Q(width,n-1))<=pe<=min(tp,width)
                    if merged and val==0 and pe>0 and len(examples)<3:
                        examples.append(dict(n=n,edges=e,heights=h,metric=d,widths=w,
                                             all_pairs=str(val),one_shortening=str(pe)))
    assert counts=={2:2,3:24,4:542} and checks==2272 and examples
    return dict(note="Independent checks on finite examples.",
                nonempty_DAGs=counts,metric_and_target_cases=checks,
                zero_price_cases=zero,single_edge_checks=one_edge,
                positive_increment_test="1/10^25",examples=examples)
if __name__=="__main__":
    data=run()
    Path(__file__).with_suffix('.json').write_text(json.dumps(data,indent=2),encoding="utf8")
    print({k:v for k,v in data.items() if k!='examples'})
