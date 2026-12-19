"""Check all 171 archived intervals using integer and rational arithmetic.
Default verification uses the standard library. The optional --collect switch
reconstructs solver proposals and tests them against the reference bounds.
"""
from pathlib import Path as P
import sys
if not __debug__:
    raise RuntimeError("Run Python without -O to keep the checks active.")
ROOT = P(__file__).resolve().parents[1]
d = ROOT / 'code'
import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=P, nargs="?", default=ROOT/"rebuilt")
parser.add_argument("--collect", action="store_true", help="Re-solve and archive new proposals under the output directory.")
args=parser.parse_args()
out=args.out.resolve()
if out in (ROOT,ROOT/"code",ROOT/"results",ROOT/"paper"):
    parser.error("Choose a separate output directory.")
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(d))
from fractions import Fraction as F
from hashlib import sha256
from itertools import product,combinations
import csv, json
V = ROOT/'results'/'lattice-vectors.jsonl'
D = 10**12
raw = (d/'enclosures.csv').read_bytes()
t=list(csv.DictReader(raw.decode('utf8').splitlines()))
def key(a):return [int(F(a['width'])*8),int(a['tau']),int(a['b']),a['name'],int(F(a['lam'])*16)]
if args.collect:
    V = out/'lattice-vectors.jsonl'
    import experiment as E
    def ints(v):return [round(float(x)*D) for x in v]
    with V.open('w',encoding='utf8',newline='\n') as f:
        for a,(h,tau,b,name,lam,contrast) in zip(t,E.generate(),strict=True):
            assert key(a)==[8*h,tau,b,name,16*lam]
            x,z=E.lattice(h,tau)
            r=E.solve(x,z,E.Q,contrast,b,E.SIGMA)
            weights=ints(r.weights);weights[0]-=sum(weights)
            arcs=[[int(i),int(j),v] for (i,j,_),v in zip(r.edges,ints(r.flow),strict=True) if v]
            f.write(json.dumps(dict(key=key(a),f=ints(r.f),g=ints(r.g),w=weights,transport=arcs),separators=(',',':'))+'\n')
# Everything below is independent of the optimizer and of the paper supplement's verification functions.
contrasts={'endpoint':[0,-16,0,16,0],'arm':[0,0,-16,16,0],'asymmetry':[16,-16,0,16,-16],
    'curvature':[0,8,-16,8,0],'outer':[0,0,0,-16,16]}
bydesign=[(0,1),(1,1),(1,0)]
keys={(h,tau,b,n,0) for h,tau in bydesign for b in [2,4,8,16,32,64,128,162] for n in contrasts}
keys.update((h,tau,16,'partial',i)for h,tau in bydesign for i in range(17))
assert set(tuple(key(a))for a in t)==keys and len(t)==len(keys)==171
# Source coordinates and proxy observations in eighths. Query points belong to the lattice.
X=list(product(range(-8,9,2),repeat=2))
I=[X.index((s,s))for s in (-4,-2,0,2,4)]
def dx(i,j):return max(abs(u-v)for u,v in zip(X[i],X[j],strict=True))
def check(a,p):
    h,tau,b,name,i=key(a);assert p['key']==key(a)
    coeff=contrasts[name] if name!='partial' else [0,-16,-i,16+i,0]
    assert sum(coeff)==0
    Z=[(r if tau else min(r,8-r))+s*h for x in X for r in [max(map(abs,x))] for s in (-1,1)]
    Z0=sorted(set(Z));ind=[Z0.index(z)for z in Z]
    lo,hi=F(a['lower']),F(a['upper'])
    assert 0<lo<=hi and hi-lo<F(2,10**10)
    # Scale the candidate until the objective is the recorded lower endpoint, then test all Lipschitz inequalities.
    f,g,w=p['f'],p['g'],p['w']
    assert (len(f),len(g),len(w))==(81,len(Z0),162) and sum(w)==0
    val=sum(c*f[j]for c,j in zip(coeff,I,strict=True))
    scale=16*lo/val
    assert scale*val/16==lo
    n,q=abs(scale.numerator),scale.denominator
    for u,v in combinations(range(81),2):assert 8*n*abs(f[u]-f[v])<=q*dx(u,v)
    for u,v in combinations(range(len(Z0)),2):assert 8*n*abs(g[u]-g[v])<=q*abs(Z0[u]-Z0[v])
    energy=sum(sorted(((f[t//2]+g[z])**2 for t,z in enumerate(ind)),reverse=True)[:b])
    assert 1024*n*n*energy<=q*q
    # Complete a primal transport of each discrepancy by routing residuals to their own base points.
    need=[0]*(81+len(Z0))
    for v,c in zip(I,coeff,strict=True):need[v]+=c*(D//16)
    for row,m in enumerate(w):
        need[row//2]-=m;need[81+ind[row]]-=m
    seen=[0]*len(need);cost=0
    def route(u,v,m):
        assert 0<=u<len(need) and 0<=v<len(need) and (u<81)==(v<81)
        seen[u]+=m;seen[v]-=m
        return abs(m)*(dx(u,v)if u<81 else abs(Z0[u-81]-Z0[v-81]))
    for arc in p['transport']:cost+=route(*arc)
    for j,c in enumerate(need):
        if j not in (0,81):cost+=route(j,0 if j<81 else 81,c-seen[j])
    assert seen==need
    bias=F(cost,8*D)
    # For any feasible mask 0<=s_i<=1, sum s_i<=b, Cauchy gives |w'mu|² <= sigma² sum w_i²/s_i.
    # Produce a mask explicitly. No closed-form dual-norm equality is needed for this upper bound.
    left=b
    free={i:abs(v)for i,v in enumerate(w) if v}
    mask={}
    while free:
        mass=sum(free.values())
        hits=[j for j,y in free.items() if y*left>=mass]
        if not hits:
            mask.update({j:F(y*left,mass) for j,y in free.items()});break
        for j in hits:mask[j]=F(1);del free[j]
        left-=len(hits)
    assert all(0<s<=1 for s in mask.values()) and sum(mask.values())<=b
    assert all(v==0 or i in mask for i,v in enumerate(w))
    bound=sum(F(w[j]**2,s)for j,s in mask.items())/(D*D*1024)
    assert hi>=bias and (hi-bias)**2>=bound
    return [str(hi-lo),str(1-F(1024*n*n*energy,q*q)),str((hi-bias)**2-bound)]
with V.open(encoding='utf8')as f:
    gaps=[check(a,json.loads(row))for a,row in zip(t,f,strict=True)]
report={'scope':'Lattice in Appendix D.2 only. Integer/rational tests at both archived endpoints, without relying on solver optimality.',
 'input_sha256':sha256(raw).hexdigest(),'raw_vector_sha256':sha256(V.read_bytes()).hexdigest(),'intervals':len(gaps),
 'all_primal_witnesses_feasible':True,'all_dual_masks_and_transport_plans_feasible':True,
 'largest_width':str(max(F(s[0])for s in gaps)),'source_pair_inequalities':len(gaps)*81*80//2,
 'min_relative_signal_slack':str(min(F(s[1])for s in gaps)),'min_squared_upper_slack':str(min(F(s[2])for s in gaps))}
(out/'lattice-check.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8',newline='\n')
print(report)
