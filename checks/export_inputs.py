"""Export the finite inputs and the tabular displays of the anonymous manuscript.

These are readable exports of the specifications embedded in code/. Calculations
can always be repeated directly from those specifications.
"""
import ast
import csv
import re
import sys
from fractions import Fraction as F
from pathlib import Path
from random import Random

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
OUT = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/"rebuilt"
data, tables = OUT/"inputs", OUT/"tables"
for folder in (data,tables):
    folder.mkdir(exist_ok=True,parents=True)

import allocation
import bridge_example as be
import experiment as e
import feedback
import local_step
import population
import power
import refine
import target
from prediction import maximum_loss_order
from test_finite_shapes import systems, slack

def save(folder,name,header,rows):
    with (folder/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        header=header.split()
        w.writerow(header)
        count=0
        for row in rows:
            assert len(row)==len(header),(name,row)
            w.writerow(row)
            count+=1
    assert count>0
    print(name,count)

def get_spec(p,key):
    tree=ast.parse((ROOT/"code"/p).read_text("utf8"))
    value=next(n.value for n in tree.body if isinstance(n,ast.Assign) and
               len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id==key)
    return ast.literal_eval(value)

def example_sources():
    domains=[(0,1),(F(1,8),1),(F(1,8),0)]
    rows=[]
    for width,tau in domains:
        X,Z=e.lattice(float(width),tau)
        for i,(x,z) in enumerate(zip(X,Z,strict=True)):
            rows.append([width,tau,i,*[F(float(v)) for v in x],F(float(z))])
    save(data,"lattice","width tau row x1 x2 proxy",rows)
    save(data,"lattice-jobs","width tau b name lambda at_minus_half at_minus_quarter at_zero at_quarter at_half sigma",
         ([F(w),t,b,k,F(j),*map(F,vec),F(e.SIGMA)] for w,t,b,k,j,vec in e.generate()))
    save(data,"power-pools","N row level common_proxy boundary_mean alternative_mean sigma",
         ([n,i,(-F(1,2),0,F(1,2))[k],0,F(power.MARGIN)*int(k==2),F(power.MARGIN)*int(k!=1),F(power.SIGMA)]
          for n in power.POOLS for i in range(n)
          for k in [0 if i<n//6 else 2 if i>=n-n//6 else 1]))
    def counts():
        for n in power.POOLS:
            for b in power.BUDGETS:
                choice=power.allocate(n,b)
                for triple,mass in power.counts(n,b):
                    yield [n,b,*triple,mass,int(triple==choice),int(min(triple)==0)]
    save(data,"power-counts","N b left center right uniform_mass chosen missing",counts())
    sites=(-F(1,2),-F(1,4),0,F(1,4),F(1,2))
    cases=get_spec("order_figure.py","cases")
    save(data,"order-signs","panel case level sign zero_threshold_loss_exponent",
         ([panel,name,x,s,z] for panel,(name,signs,z) in zip("abc",cases,strict=True)
          for x,s in zip(sites,signs,strict=True)))
    _,curves,_=refine.folded_example()
    save(data,"fold-knots","curve x score shown",
         ([k,x,y,int(0<=x<=F(1,2))] for k,curve in zip("AB",curves,strict=True) for x,y in curve))
    save(data,"cost-curves","noise_exponent_s labels average conditional",
         ([s,2+2*s,max(5,3+2*s),max(5,3+2*s,F(5,2)*(s+1))] for s in (0,1,3)))
    # These are the exact unit-test grids. The other diagnostic in finite_shapes.csv
    # uses equally spaced levels and serves as a separate check.
    grids=((F(1,3),),(F(1,4),F(3,4)),(F(1,8),F(1,3),F(4,5)),
           (F(1,13),F(1,3),F(5,12),F(4,7)),(F(1,20),F(1,7),F(1,4),F(2,5),F(5,7)))
    rows=[]
    for radii in grids:
        levels=tuple(-r for r in reversed(radii))+(F(0),)+radii
        for j,system in enumerate(systems(levels)):
            for pw in (2,0):
                h=maximum_loss_order([(s,)*3 for s in levels],[system],noise_power=pw)
                witness=[(F(v!=0),v*v,v)[j] for v in levels]
                delta=slack(system,witness)
                witness[len(radii)]=witness[len(radii)+1]
                assert slack(system,witness)==0 and delta>0
                assert h.power==(5 if pw==0 else [7,7 if len(levels)==3 else 6,5][j])
                rows.append([len(levels),",".join(map(str,levels)),["minimum","convexity","increase"][j],
                             pw,delta,h.power,h.log_power])
    save(data,"test-grids","m levels shape noise_power positive_witness_slack loss_power loss_log_power",rows)

def examples():
    plan=allocation.example().draw(Random(42))
    save(data,"allocation","row x proxy paid U_label peak_label tie_label",
         ([i,F(i//8-1,2),0,int(i in plan.indices),F(int(i//8!=1),4),-F(int(i//8!=1),4),0]
          for i in range(24)))
    # Only the selected labels are seen by the rule. Full trajectories describe the example.
    x,p=target.example()
    prior=F(0)
    trajectory=[]
    for i,row in enumerate(x):
        y=prior/3+F(abs(row[0]),2)+F((-1)**i,4096)
        trajectory.append([i,row[0],0,int(i in p.indices),prior,y,-y])
        prior=y
    save(data,"target-path","row x proxy paid lagged_U U_label peak_label",trajectory)
    rows,t,spec=local_step.example()
    w=local_step.local_weights(rows,0,t,spec)
    save(data,"local-step","row source proxy phase weight response",
         ([i,a,b,"pilot" if i<24 else "fresh",w.get(i,F(0)),10**23+b]for i,(a,b) in enumerate(rows)))
    h=F(1,16)
    first=(0,h,h,h)
    last=(0,0,0,h)
    cases=[(first,(-h,-h)),(last,(0,-h)),(first,(0,-h)),(last,(0,0))]
    design=[(0,0),(F(1,3),F(1,4)),(F(2,3),0),(1,F(1,4))]
    def alternatives():
        for alt,(r,g) in enumerate(cases):
            for i,(x1,x2) in enumerate(design):
                nu=g[int(x2>0)]
                assert (r[i]+nu!=0)==(i==alt)
                yield [alt+1,i+1,x1,x2,F(1+x2)/2,-x1,r[i],nu,-x1+r[i]+nu]
    save(data,"four-rows","alternative row x1 x2 proxy null_mean R nuisance alternative_mean",alternatives())
    m=17
    rho=F(1,m-1)
    grid=tuple(-1+2*i*rho for i in range(m))
    table={(-1,1)}
    cap=feedback.caps(m,table,rho,rho/64)
    points=[(k,) for k in grid for _ in range(2*cap.needs[1])]
    study=feedback.prepare(points,[0]*len(points),grid,table,rho,rho/64)
    ranks=[]
    for mode in (False,True):
        decision=study.decide(lambda i:10**30+abs(points[i][0])/2,feedback=mode)
        assert decision.report
        ranks.append({i:j for j,i in enumerate(decision.indices,1)})
    assert [len(t) for t in ranks]==[2304,1124]
    save(data,"feedback","row x proxy response fixed_purchase_order adaptive_purchase_order",
         ([i,x[0],0,10**30+abs(x[0])/2,ranks[0].get(i,''),ranks[1].get(i,'')]for i,x in enumerate(points)))
    n=8192
    X,Z=be.archive(n)
    settings=(be.Settings(F(1,16),1),be.Settings(F(1,16),0))
    src=be.source_plan(X,be.Q,4*n,F(1,512),1,F(1,4),0,settings=settings)
    selection=src.draw(Z,gamma=F(1,10),rng=Random(709))
    assert len(selection.indices)==18432
    save(data,"bridge-purchases","row response",
         ([i,10**21+be.alternative(X[i])] for i in selection.indices))
    Q=[[-1],[0],[1]]
    X=Q+Q
    Z=[[0,0]]*3+[[0,1]]*3
    A=[population.pair_row(3,i,1)for i in (0,2)]
    observed=[i%6 for i in range(n)]
    p=population.known_design(X,Z,[F(n,6)]*6,Q,A,n,F(1,32),G=F(1,16)).draw(observed,Random(21))
    paid=set(p.indices)
    save(data,"known-law","row atom x proxy1 proxy2 paid response",
         ([i,k,*X[k],*Z[k],int(i in paid),10**20+abs(X[k][0])]for i,k in enumerate(observed)))

def table_exports():
    # The columns retain the TeX notation and paper references. Only row markup is removed.
    mapping={
        "applications": [("1","lags delta labels average_size per_pool_size"),
                         ("2","pattern eta_zero eta_positive")],
        "main":[("3","object meaning argument page_ref")],
        "verification":[("4","claim average_size_average_power conditional_size_average_power conditional_size_uniform_power"),
                        ("5","claim diagonal_endpoints axis_endpoints site_i proxy_slope"),
                        ("6","contrast at_minus_half at_minus_quarter at_zero at_quarter at_half"),
                        ("7","quantity row1 row2 row3 row4")],
        "power":[("8","N b counts false_chosen power_chosen abstain_chosen false_uniform power_uniform abstain_uniform")],
        "intro":[("risk-definitions","rule size power")],
        "proof_direction":[("history-bounds","size_power proxy_law histories errors_lower_bound")]
    }
    sizes={"1":5,"2":3,"3":11,"4":3,"5":3,"6":5,"7":2,"8":9,"risk-definitions":4,"history-bounds":3}
    for name,settings in mapping.items():
        text=(ROOT/"paper"/(name+".tex")).read_text("utf-8")
        blocks=re.findall(r"\\begin\{(?:tabular\*|array)\}.*?\\midrule(.*?)\\bottomrule",text,flags=re.S)
        for (identifier,header),block in zip(settings,blocks,strict=True):
            rowlist=[]
            for row in block.splitlines():
                if "&" not in row:
                    continue
                assert row.rstrip().endswith(r"\\")
                rowlist.append([z.strip().strip("$") for z in row.strip()[:-2].split("&")])
            assert len(rowlist)==sizes[identifier]
            save(tables,"table-"+identifier,header,rowlist)

if __name__=="__main__":
    table_exports()
    example_sources()
    examples()
