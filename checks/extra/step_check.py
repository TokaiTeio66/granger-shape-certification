"""Independent geometric and interval check for one step.

Pass a supplement directory and the center offset in units of the coded width.
A source rule on actual (score, proxy) values is computed before consulting code.
"""
from pathlib import Path
from fractions import Fraction as F
import sys,json
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import calibration as c
q=int(sys.argv[2])
if q not in (4,8):
    raise ValueError("expected 4 or 8")
d,t,R,h=F(1,2),F(1,8),F(1),F(3,8)
pairs=[]
for j,(hi,lo) in enumerate(((-1,-1),(1,-1),(-1,1),(1,1))):
    p=(t+d+hi*3*d/32,t+lo*3*d/32)
    pairs.append(p if j%2==0 else p[::-1])
pairs.append((h,h))
def sign(z):
    if abs(z-t)<=d/8:
        return -1
    if abs(z-t-d)<=d/8:
        return 1
    return 0
actual=[sign(x) if sign(x)*sign(y)==-1 else 0 for x,y in pairs]
mapped=[tuple(F(1,2)+(z-h)/(2*R) for z in row) for row in pairs]
width=d/(2*R*q)
start=F(1,2)+(t-h)/(2*R)-width/2
v=c.short_step(mapped,[(start,start)]*len(pairs),width,2)
coded=[c._location(x,start,width)[0] if
       c._location(x,start,width)[0]*c._location(y,start,width)[0]==-1 else 0 for x,y in mapped]
if q==4:
    assert all(c.step_coordinates(h,z,t,d,R)==(v1,start,width)
               for row,rr in zip(pairs,mapped) for z,v1 in zip(row,rr))
    assert tuple(F(s,4) for s in actual)==v and coded==actual
if q==8:
    assert v is None and coded!=actual
print(json.dumps(dict(source_signs=actual,code_signs=coded,width=str(width),
        signed_weights=None if v is None else list(map(str,v)))))
