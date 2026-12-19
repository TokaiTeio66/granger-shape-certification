"""Export the constructed archive and exact rounding checks for lag calculations."""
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
from math import isqrt
import csv, unittest
import bridge_example as b
with (out/'bridge-means.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f);w.writerow(['row','x1','x2','x3','z','U','tied_source','tied_proxy','tied_sum','U_minus_tied'])
    x,z=b.archive(8192)
    for i,(u,v) in enumerate(zip(x,z,strict=True)):
        s=b.alternative(u);p=b.null_source(u);q=b.null_proxy(v)
        w.writerow([i,*u,v,s,p,q,p+q,s-p-q])
        assert s==p+q
    assert i+1==32768
import target,test_target
events={}
active=''
def ret(frame,event,value):
    if event=='return' and frame.f_code is target._upper_root.__code__ and value is not None:
        state=frame.f_locals
        n,k,j=state['t'],state['k'],state['j']
        assert k==10**18 and j==isqrt(int(n*k*k))
        assert value*value>=n and (value<F(1,k) or (value-F(1,k))**2<n)
        y=frame.f_back
        r=(active,P(y.f_code.co_filename).name,y.f_lineno,k,n,j,n*k*k-j*j,value,value**2-n,
           str(n-(value-F(1,k))**2) if value>=F(1,k) else '')
        events[r]=events.get(r,0)+1
def cases(q):
    for x in q:
        if isinstance(x,unittest.TestSuite):yield from cases(x)
        else:yield x
def trace(f,ev,arg):
    if ev=='call' and f.f_code is target._upper_root.__code__:
        f.f_trace_lines=False
        return ret
for c in cases(unittest.TestLoader().loadTestsFromModule(test_target)):
    active=c.id()
    res=unittest.TestResult()
    sys.settrace(trace)
    try:c.run(res)
    finally:sys.settrace(None)
    assert res.wasSuccessful() and not res.skipped,(res.errors,res.failures)
active='target.example'
sys.settrace(trace)
try:
    x,p=target.example()
    y=F(0);obs={}
    for i,row in enumerate(x):
        y=y/3+F(abs(row[0]),2)+F((-1)**i,4096)
        if i in p.indices:obs[i]=y
    for sign in (1,-1):
        p.evaluate({i:sign*y for i,y in obs.items()})
finally:sys.settrace(None)
assert any(r[0]==active and r[2]==143 for r in events)
with (out/'target-root-trace.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f);w.writerow(['test','caller','line','scale','argument_t','j','t_times_scale_squared_minus_j_squared','upper','upper_squared_minus_t','t_minus_previous_squared_if_nonnegative_previous','calls'])
    for key,count in events.items():w.writerow([*key,count])
print('target rows',len(x),'archive rows',len(z),'root arguments with call site',len(events),'calls',sum(events.values()))
