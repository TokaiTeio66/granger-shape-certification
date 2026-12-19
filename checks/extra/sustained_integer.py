"""Integer grid check for the two score profiles of Appendix B.7, including all transverse axes."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,itertools,json,math,re
import numpy as np

here=Path(__file__).resolve().parent
tex=here.parents[1]/'paper'/'proof_sustained.tex'
source=tex.read_text(encoding='utf8')
def profile(letter):
    seq=re.search(r'2H_'+letter+r'.*?=\(([\d,]+)\)',source)[1]
    levels=tuple(map(int,seq.split(',')))
    assert len(levels)==13 and levels[0]==0 and levels[6]==2
    assert all(abs(i-j)==1 for i,j in zip(levels,levels[1:]))
    assert all(sum(min(i,j)==k for i,j in zip(levels,levels[1:]))==6 for k in (0,1))
    return levels
ha,hb=profile('A'),profile('B')

# Integer score units 1/16 at scalar coordinates j/96.
def score(levels,j):
    a,b=divmod(abs(int(j)),8)
    return (8-b)*levels[a]+b*levels[min(12,a+1)]
def smooth(y):
    # S(u)=10u^3-15u^4+6u^5 with u=(y-2)/4, clamped. Units 1/1024.
    k=min(4,max(0,y-2))
    return 160*k**3-60*k**4+6*k**5
assert [smooth(x) for x in range(2,7)]==[0,106,512,918,1024]
u=288
scale=u*u*2**26
assert 64*scale < 2**63
# All knots plus six coordinates in the first segment on either side.
values=sorted(set(range(-96,97,8))|set(range(-6,7)))
grid=np.array(list(itertools.product(values,repeat=3)),dtype=np.int64)
x,y,z=grid.T.copy()
t=x+y+z
d1,d2,d3=(3*v-t for v in [x,y,z])
r=np.maximum(np.maximum(abs(d1),abs(d2)),abs(d3))
# All transverse coordinates are included. Dropping z3 weakens the test.
dc=(u*d1,u*d2,u*d3,r*t)
f0=((8*u-r)*np.minimum(abs(t),u//2))*(2**23)
scores=np.array([score(ha,i) for i in range(-96,97)],dtype=np.int64)
h=np.maximum(np.maximum(scores[x+96],scores[y+96]),scores[z+96])
f1=f0-u*u*np.array([smooth(i) for i in h],dtype=np.int64)
# Check the units separately at every diagonal site.
for pos in np.flatnonzero(r==0):
    i=int(x[pos])
    assert F(int(f0[pos]),scale)==min(F(abs(i),96),F(1,2))
    assert F(int(f0[pos]-f1[pos]),scale)==F(smooth(score(ha,i)),2**26)
# Compare every second vertex to representatives of the first vertex under
# coordinate permutations and simultaneous sign reversal of both endpoints.
# The metric with all transverse axes, f0 and f1 are invariant.
representatives=np.flatnonzero((x<=y)&(y<=z)&(t>=0))
keys={tuple(map(int,grid[i])) for i in representatives}
for a,b,c in grid.tolist():
    chosen=1 if a+b+c>=0 else -1
    assert tuple(sorted((chosen*a,chosen*b,chosen*c))) in keys
hard=[0,0]
off=[0,0]
nondiag_min=[None,None]
for i in representatives:
    norm=np.maximum(np.maximum(abs(x-x[i]),abs(y-y[i])),abs(z-z[i]))*(3*u*(2**26))
    D=np.maximum(np.maximum(abs(dc[0]-dc[0][i]),abs(dc[1]-dc[1][i])),
                 np.maximum(abs(dc[2]-dc[2][i]),abs(dc[3]-dc[3][i])))
    rhs=norm-D*(2**22)
    for j,v in enumerate((f0,f1)):
        margin=rhs-abs(v-v[i])
        assert margin.min()>=0,(i,j,margin.min())
        ids=np.flatnonzero(margin==0)
        hard[j]+=len(ids)-1
        off[j]+=int(np.count_nonzero(D[ids]))
        # Minimum after excluding the row itself and pairs on the diagonal.
        mask=D>0
        val=int(np.min(margin,where=mask,initial=np.iinfo(np.int64).max))
        nondiag_min[j]=min(nondiag_min[j] or val,val)
# Wrong substitution of B for A makes the same ramp violate the slope.
def diag(levels,i):
    return min(F(abs(i),96),F(1,2))-F(smooth(score(levels,i)),2**26)
violation=diag(hb,32)-diag(hb,24)-F(8,96)
assert violation==F(1,65536) and diag(ha,32)-diag(ha,24)==F(8,96)
assert F(45,65536)<=F(1,8)*F(1,48)/2
assert F(1,16)+F(45,65536)+F(1,16)<F(1,3)
receipt=dict(input_sha256=hashlib.sha256(tex.read_bytes()).hexdigest(),
   parameter_values=dict(a="1/8",c="1/65536",c0="1/16",Rstar="1/48",L=1),
   ramp="C2 endpoint-flat quintic on [1/8,3/8]",denominator=scale,
   lattice_96=values,vertices=len(grid),first_vertex_representatives=len(representatives),
   checks_per_function=len(grid)*len(representatives),functions_checked=2,
   unordered_pairs_covered_by_symmetry=math.comb(len(grid),2),
   off_diagonal_equalities_in_reduced_check=off,
   positive_D_min_margin=[str(F(n,scale)) for n in nondiag_min],
   negative_control=dict(points=["1/4","1/3"],B_slope_excess_in_increment=str(violation)),
   scope="Finite-grid verification of explicit functions for A, plus a falsification under B. Separate analytical argument for the continuum.")
(here/'sustained_integer.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8',newline='\n')
print(json.dumps(receipt))
