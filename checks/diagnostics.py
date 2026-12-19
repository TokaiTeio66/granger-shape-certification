"""Collect diagnostic counts, alternate quadrature and uniform-grid shape orders."""
from pathlib import Path as P
import sys
if not __debug__:
    raise RuntimeError("Run Python without -O to keep the checks active.")
ROOT = P(__file__).resolve().parents[1]
d = ROOT / 'code'
out = P(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'rebuilt'
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(d))
import json, csv, unittest
ev = out
from test_shape_margin import ShapeMargin
import test_feedback, test_comparison_graph
t=unittest.TestLoader()
def cases(suite):
    for item in suite:
        if isinstance(item,unittest.TestSuite):yield from cases(item)
        else:yield item
cs=[ShapeMargin('test_turn_failures_including_ties')]
for m in [test_feedback,test_comparison_graph]:
    cs.extend(x for x in cases(t.loadTestsFromModule(m)) if '.test_all_small_' in x.id())
assert len(cs)==3
with (ev/'enumeration.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.writer(f)
    w.writerow(['module','test','event','count','comparisons_checked','errors','failures'])
    for c in cs:
        seen=[]
        eq,neq=c.assertEqual,c.assertNotEqual
        def record_equal(x,y,*a,**kw):
            z=eq(x,y,*a,**kw)
            if type(x)==type(y)==int and x>=100:seen.append(('assertEqual',x))
            return z
        def record_unequal(x,y,*a,**kw):
            z=neq(x,y,*a,**kw)
            seen.append(('assertNotEqual',1))
            return z
        c.assertEqual=record_equal;c.assertNotEqual=record_unequal
        result=unittest.TestResult();c.run(result)
        assert result.wasSuccessful(),(result.errors,result.failures)
        if c is cs[0]:observed=sum(q for e,q in seen if e=='assertNotEqual');kind='assertNotEqual events'
        else:kind,observed=seen[-1]
        w.writerow([type(c).__module__,c._testMethodName,kind,observed,len(seen),len(result.errors),len(result.failures)])
print((ev/'enumeration.csv').read_text(encoding='utf8'))
from test_power import via_correlation
import power,sites
from itertools import product
from math import fsum
from fractions import Fraction as F
from test_finite_shapes import systems,slack
from prediction import maximum_loss_order
with (ev/'correlation.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f)
    w.writerow(['N','b','design','false_at_tie','power','abstain','wrong_sign'])
    for n,b,opt in product(power.POOLS,power.BUDGETS,[True,False]):
        dist=[(power.allocate(n,b),1)] if opt else list(power.counts(n,b))
        r=power.MARGIN/power.SIGMA
        prob=lambda l,h:fsum(float(m)*via_correlation(c,l,h)for c,m in dist)
        a=prob(0,r)+prob(0,-r);u=prob(r,r);z=prob(-r,-r)
        w.writerow([n,b,'minimax_variance' if opt else 'uniform',a,u,1-u-z,z])
with (ev/'finite_shapes.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f)
    w.writerow(['levels','d','noise_power','shape_index','shape','positive_witness_slack','loss_power','loss_log_power'])
    for m in [1,2,3,4,5]:
        x=tuple(F(i,m+1) for i in range(-m,m+1))
        q=[(s,)*3 for s in x]
        for j,rows in enumerate(systems(x)):
            for pw in [2,0]:
                v=maximum_loss_order(q,[rows],noise_power=pw)
                u=[(F(t!=0),t*t,t)[j] for t in x]
                w.writerow([','.join(map(str,x)),len(q[0]),pw,j,['minimum','convexity','increase'][j],slack(rows,u),v.power,v.log_power])
params={m.__name__:{k:v for k,v in vars(m).items() if k.isupper() and k not in ['F']} for m in (power,sites)}
params['sites']['d']=len(sites.site_coordinates(0))
params['sites']['boundary_rivals_rho']=sites.boundary_rivals.__defaults__[-1]
(ev/'config.json').write_text(json.dumps(params,indent=2,default=str),encoding='utf8')
