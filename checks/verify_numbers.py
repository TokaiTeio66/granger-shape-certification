"""Check the reported numbers and run the independent Gaussian simulation of Appendix D.3."""
from pathlib import Path as P
import sys
if not __debug__:
    raise RuntimeError("Run Python without -O to keep the checks active.")
ROOT = P(__file__).resolve().parents[1]
d = ROOT / 'code'
out = P(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'rebuilt'
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(d))
from fractions import Fraction as F
from hashlib import sha256
from statistics import NormalDist
from math import exp,sqrt
import csv,json,re,sys
import numpy as np

T = ROOT / 'paper'
C = d
read = lambda p: p.read_text(encoding='utf-8-sig')
res = {}
def csv_rows(n):
    with (C/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
# The exponents in Table 1, using W and the inversion in B.6.
app=read(T/'applications.tex')
rates=re.findall(r'(?m)^(\d) & (.*?)\\\\$',app)
price=[]
for d,s in rates:
    delta,lb,avg,cond=s.split(' & ')
    d=int(d)
    a={r'$\rho$':1,r'$\rho^2$':2}[delta]
    b=F(2*(1+a)); single=b+max(d-2,0)
    history=max(single,d+2);near=F((1+a)*(d+2),2)
    def expr(q,log=False):
        return r'$\rho^{-'+str(q)+'}'+(r'\ell' if log else '')+'$'
    assert lb==expr(b)
    assert avg==expr(history,d==2 and single>=d+2)
    assert cond==expr(max(near,history),d==2 and single>=max(d+2,near))
    price.append((d,a,str(b),str(history),str(max(near,history)),d==2))
assert len(price)==5
res['budget_exponents_d_noise_b_A_C_log']=price
# Table 2, the three types of quotient. Constant thresholds change the lower tolerance.
exps=[]
for k,(a0,a1) in enumerate(((1,1),(0,1),(0,0))):
    z=max(5,7*a0,6*a1)
    fixed=4 if a1 else 0
    line=next(x for x in app.splitlines() if x.startswith('('+chr(97+k)+')'))
    assert ('$\\rho^'+str(z)+'$') in line
    assert line.endswith((' $\\rho^'+str(fixed)+'$' if fixed else ' $1$')+r'\\')
    exps.append((z,fixed))
res['loss_exponents_zero_fixed']=exps
# Finite comparison, 512 histories, D.1. Fractions are deliberatively separate from the supplement.
V0=(2+F(2,80))/128**2; V=F(2,80)*F(160,159*16)+V0
short=3*(9/10)**512+2*exp(-9)
pairs=F(512*511,2*8*2**24)
numbers=[V0,V,V/(V+F(1,64)),1-F(1,4000)-2*V/(V+F(9,64)),2*V/(V+F(9,256)),
         1-F(1,4000)-V/(V+F(25,256)),2*V0/(V0+F(9,256)),pairs]
assert 3+2*80==163 and short<0.00025 and pairs<F(1,1000)
assert numbers[2]<.10 and numbers[3]>.975 and numbers[4]<.10 and numbers[5]>.982 and numbers[6]<.008
res['D1']={'shortage_bound':short,**{name:float(x) for name,x in zip(['V0','V','U_size','U_power','departure_size','departure_power','axis_size','double_proxy_bound'],numbers,strict=True)}}
assert F(1,10)+pairs<F(101,1000)
res['D1']['diagonal_upper']=float(F(1,10)+pairs)
for part in ['163','512',r'$0.10$',r'$0.982$',r'$0.101$',r'$\rho=1/2$',r'$\sigma=1/128$',r'$d=25$']:
    assert part in app,part
# Check the equal-score split by graph feasibility after collapsing positive scores and equal scores.
# The star contains two vertices per positive radius. A loop in the quotient forbids acyclicity.
from itertools import product
def compatible(signs,by_radius):
    buckets={}
    for i,v in enumerate(signs):buckets.setdefault(i//2 if by_radius else 0,set()).add(v)
    return all(len(x)==1 for x in buckets.values())
signs_count={}
for k in range(1,7):
    count=[0,0,0]
    for pat in product([-1,1],repeat=2*k):
        first,second=compatible(pat,False),compatible(pat,True)
        exponent=max(5,7*int(first),6*int(second))
        count[exponent-5]+=1
        if sum(v<0 for v in pat)==1:
            assert exponent==5 and not second
        if all(v>0 for v in pat):assert exponent==7
    assert count==[2**(2*k)-2**k,2**k-2,2]
    signs_count[k]=count
res['fixed_orientations_by_exponent_5_6_7']=signs_count
# Check the continuous and the binary examples.
assert all(x in app for x in (r'$\rho^{-13}$',r'$\rho^{-14}$',r'$\rho^{-15}$',r'\ref{app:moving}',r'\ref{app:sites}'))
assert sum((2**(2*(m-1))-1)*2**(m-1) for m in range(3,7))==37380
# Verify all aligned design keys and table rounding, keeping repeated endpoints.
en=csv_rows('enclosures.csv');dv=csv_rows('divergence.csv')
assert len(en)==171 and len(dv)==78
assert len({(x['N'],x['p'],x['null']) for x in dv})==78
assert len({(x['width'],x['tau'],x['b'],x['name'],x['lam']) for x in en})==171
for z,eps in [(en,F(2,10**10)),(dv,F(1,10**15))]:
    assert all(0<=F(x['upper'])-F(x['lower'])<eps for x in z)
    assert all(abs(float(x['value'])-float((F(x['upper'])+F(x['lower']))/2))<=2e-14*max(1,abs(float(x['value']))) for x in z)
arms=[]
for row in en:
    if row['b']=='16' and row['name'] in ('endpoint','arm'):
        expected='0.03125' if row['name']=='endpoint' else ('0.25000' if row['width']=='0' else '0.03911' if row['tau']=='1' else '0.03494')
        assert all(format(float(F(row[k])),'.5f')==expected for k in ('lower','upper'))
        assert expected in read(T/'verification.tex')
        arms.append([row[k] for k in ['name','width','tau']]+[expected])
assert len(arms)==6
res['D2_rounded']=arms
# The printed D.3 probabilities use a single boundary and distinct alternative events.
tex=read(T/'power.tex')
rows=csv_rows('power.csv')
db={(int(x['N']),int(x['b']),x['design']):x for x in rows}
assert len(rows)==len(db)==18
printed=[]
for line in tex.splitlines():
    if not re.match(r'^\d+\s*&',line):continue
    fields=[s.strip().strip('$').strip('()').strip() for s in line.removesuffix(r'\\').split('&')]
    n,b=map(int,fields[:2]);a=db[n,b,'minimax_variance'];u=db[n,b,'uniform']
    counts=tuple(map(int,fields[2].split(',')))
    assert counts==tuple(map(int,a['counts'].split('/')))
    assert sum(counts)==b and all(0<v<=cap for v,cap in zip(counts,[n//6,2*n//3,n//6],strict=True))
    use=['false_at_tie','power','abstain']
    assert fields[3:]==[f'{float(t[k]):.3f}' for t in [a,u] for k in use]
    for row in (a,u):
        assert all(0<=float(row[k])<=1 for k in use+['wrong_sign'])
        assert abs(sum(float(row[k]) for k in ['power','abstain','wrong_sign'])-1)<2e-11
        assert float(row['wrong_sign'])<4e-6 and float(row['false_at_tie'])<=0.1
    assert float(a['power'])>=float(u['power'])
    if b==n:assert all(a[k]==u[k] for k in use+['wrong_sign'])
    printed.append((n,b))
assert len(set(printed))==len(printed)==9
res['D3_printed_probabilities']=len(printed)*6
# A check using observed labels. Do not use the integration functions or the solver.
# Apply the same errors at the selected boundary and alternative for each replicate.
rng=np.random.default_rng(20261220)
reps=200_000;chunk=5000
z=NormalDist().inv_cdf(.95)
trial=[]
trial_masks=[]
for (n,b,method),row in db.items():
    design=np.repeat(np.arange(3),[n//6,2*n//3,n//6])
    result=np.zeros(3,dtype=np.int64)
    missing=0
    masks_one_design=[]
    for _ in range(reps//chunk):
        if method=='uniform':
            indices=rng.random((chunk,n)).argpartition(b-1,axis=1)[:,:b]
            groups=design[indices]
        else:
            groups=np.broadcast_to(np.repeat(np.arange(3),[int(t) for t in row['counts'].split('/')]),(chunk,b))
        e=rng.standard_normal((chunk,b))/16
        masks=[groups==g for g in range(3)]
        counts=np.column_stack([m.sum(axis=1) for m in masks])
        ok=(counts>0).all(axis=1);missing+=int((~ok).sum())
        w=np.maximum(1,counts)
        m=np.column_stack([(g*e).sum(axis=1) for g in masks])/w
        deviations=m[:,[0,2]]-m[:,[1]]
        threshold=z*np.sqrt(1/w[:,[0,2]]+1/w[:,[1]])/16
        def decision(levels):
            y=deviations+np.array(levels)
            return (y>threshold).all(axis=1)&ok,(-y>threshold).all(axis=1)&ok
        aa,bb=decision([0,1/8]);cc,dd=decision([1/8,1/8])
        assert not np.any((aa&bb)|(cc&dd))
        # Retain one byte per replication. Bit 0 flags an empty group, bits 1-4 are
        # U and peak reports at the boundary, then U and peak reports at the alternative.
        flags = sum((v.astype(np.uint8) << j) for j,v in enumerate((~ok,aa,bb,cc,dd)))
        masks_one_design.append(flags.astype(np.uint8))
        result+=[(aa|bb).sum(),cc.sum(),(~(cc|dd)).sum()]
    trial_masks.append(np.concatenate(masks_one_design))
    p=result/reps;q=np.array([float(row[k]) for k in use])
    err=np.abs(p-q)
    assert np.all(err<=7*np.sqrt(q*(1-q)/reps)+2/reps)
    trial.append(dict(N=n,b=b,design=method,missing=missing/reps,simulated=p.tolist(),integral=q.tolist(),max_abs_difference=float(err.max())))
res['simulation']={'purpose':'cross-check only, not used for manuscript estimates','per_design':reps,'seed':20261220,
                    'fields':use,'largest_absolute_gap':max(t['max_abs_difference'] for t in trial),'runs':trial}
res['checked_probabilities_and_displays']='passed'

(out/'numbers.json').write_text(json.dumps(res,indent=2)+'\n',encoding='utf8',newline='\n')
np.save(out/'trial_flags.npy', np.stack(trial_masks), allow_pickle=False)
with (out/'simulation.csv').open('w',encoding='utf8',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['N','b','design','seed','n_draws','missing']+use)
    for z in trial:
        writer.writerow([z['N'],z['b'],z['design'],res['simulation']['seed'],reps,z['missing'],*z['simulated']])
print(len(trial),'designs,',reps,'replications per design. Largest simulation discrepancy:',res['simulation']['largest_absolute_gap'])
