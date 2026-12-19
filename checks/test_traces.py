"""Export selected test outcomes before their stack frames disappear."""
from pathlib import Path as P
import sys
if not __debug__:
    raise RuntimeError("Run Python without -O to keep the checks active.")
ROOT = P(__file__).resolve().parents[1]
d = ROOT / 'code'
out = P(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'rebuilt'
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(d))
from hashlib import sha256
from collections import Counter
import importlib, csv, json, unittest
def cases(suite):
    for item in suite:
        if isinstance(item,unittest.TestSuite):yield from cases(item)
        else:yield item
jobs={
    'test_refine':['test_ties_arbitrary_heights_and_unions','test_both_sides_of_a_fold','test_saturated_arms'],
    'test_prediction':['test_reference_lp'],
    'test_lag_paths':['test_against_direct_lp_and_witness','test_nonconsecutive_path_windows'],
    'test_faces':['test_four_vs_three_labels'],
    'test_target':['test_paid_index_set_and_constants','test_all_innovation_corners_both_orientations'],
    'test_boundary':['test_minimum_list_for_saturated_null']
}
records=[];refine=[];lp=[];vectors=[]
def handle(f,ev,arg):
    if ev!='return':return
    local=f.f_locals
    if f.f_code.co_name=='cross':
        if arg is None:return
        for i in range(max(1,len(arg.shifts))):
            shift=arg.shifts[i] if arg.shifts else None
            other=local['b'].shifts[i] if shift else None
            refine.append([test,call,str(local['curve']),str(local['family']),len(arg.shifts),i+1 if shift else '',
              str(shift.gap) if shift else '',int(shift.active) if shift else '',
              str(shift.omega) if shift else '',str(other.comparison.omega) if shift else ''])
    if f.f_code.co_name==test:
        if mod in ('test_target','test_faces'):
            obj=local.get('model')
            if test=='test_paid_index_set_and_constants':obj=local['p'].study.faces
            if obj:
                for j,(_,ds) in enumerate(obj.indexed):
                    for i,u in enumerate(ds):
                        vectors.append([mod,test,j,i,u.i,u.j,str(u.weights),str(u.bias_low),str(u.bias_high)])
        metrics={k:v for k,v in local.items() if k in ('checked','active','cases','total','probes','sets') and type(v)==int}
        records.append([mod,test,json.dumps(metrics)])
def capture(f,ev,arg):
    global call
    if ev=='call' and f.f_globals.get('__name__')==mod and f.f_code.co_name in (test,'cross'):
        if f.f_code.co_name=='cross':call+=1
        f.f_trace_lines=False
        return handle
for mod,methods in jobs.items():
    m=importlib.import_module(mod)
    tests={t._testMethodName:t for t in cases(unittest.TestLoader().loadTestsFromModule(m))}
    for test in methods:
        call=0
        c=tests[test]
        old=c.assertAlmostEqual
        def record(x,y,*a,**kw):
            r=old(x,y,*a,**kw)
            if mod in ('test_prediction','test_lag_paths'):
                f=sys._getframe(1)
                v=f.f_locals
                lp.append([mod,test,f.f_lineno,str(v.get('k','')),len(v.get('Q',v.get('q',[]))),str(v.get('w','')),x,y,kw['places']])
            return r
        c.assertAlmostEqual=record
        res=unittest.TestResult()
        sys.settrace(capture)
        try:c.run(res)
        finally:sys.settrace(None)
        assert res.wasSuccessful() and not res.skipped,(res.errors,res.failures)
        assert records[-1][1]==test
        records[-1].extend([res.testsRun,len(res.failures),len(res.errors),sha256((d/(mod+'.py')).read_bytes()).hexdigest()])
        print(*records[-1][:3],flush=True)
def rows(name,headers,values):
    with (out/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(headers.split());w.writerows(values)
rows('test-runs.csv','module test integer_locals runs failures errors source_sha256',records)
rows('crossings.csv','test call curve family n_shifts shift_i gap active omega_reduced omega_full',refine)
rows('direct-lp.csv','module test line k n_queries w computed direct places',lp)
rows('face-weights.csv','module test face direction i j weights bias_low bias_high',vectors)
print(len(refine),Counter((r[0],r[4],r[7]) for r in refine))
print(len(lp),Counter(t[1] for t in lp))
print(len(vectors),Counter(t[1] for t in vectors))
print(len(list(out.iterdir())), 'files')
assert all((a[-2]==a[-1]) for a in refine)
assert len(lp)==219 and len(vectors)==60
