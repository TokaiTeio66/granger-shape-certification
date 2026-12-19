"""Optional PDF path check. Pass the anonymous manuscript PDF and an output directory."""
from pathlib import Path as P
import csv, json, math, sys, pymupdf
from fractions import Fraction as F
from hashlib import sha256
if not __debug__:
    raise RuntimeError("Run without -O")
root=P(__file__).resolve().parents[1]
if len(sys.argv) < 2:
    raise SystemExit("Usage: python checks/plot.py review.pdf [out]")
pdf=P(sys.argv[1])
A=P(sys.argv[2]) if len(sys.argv)>2 else root/'rebuilt'
A.mkdir(exist_ok=True,parents=True)
d=pymupdf.open(pdf)
dr={i:d[i-1].get_drawings() for i in (2,6,41,71)}
err=[];checks=[]
def point(p,k,x,y,q):
    dx,dy=abs(x-q.x),abs(y-q.y)
    assert dx<0.0005 and dy<0.0005,(p,k,x,y,q)
    err.append(max(dx,dy))
def path(p,i):
    lines=dr[p][i]['items']
    assert lines and all(k[0]=='l' for k in lines)
    assert all(a[2]==b[1]for a,b in zip(lines,lines[1:]))
    return [lines[0][1]]+[m[2] for m in lines]
def box(p,i,l,r,b,t):
    v=dr[p][i]['rect'];h=dr[p][i+1]['rect']
    assert v.width==0 and h.height==0 and abs(h.x0-v.x0)<.001 and abs(h.y0-v.y1)<.001
    return lambda x,y:(h.x0+h.width*(x-l)/(r-l),v.y1-v.height*(y-b)/(t-b))
def curve(p,i,axis,xys,name):
    n=len(err)
    for (x,y),dot in zip(xys,path(p,i),strict=True):
        point(p,i,*axis(x,y),dot)
    checks.append([p,i,name,len(err)-n])
def table(n):
    with (root/'code'/(n+'.csv')).open(encoding='utf8',newline='')as stream:
        return list(csv.DictReader(stream))
def mid(v):return float((F(v['lower'])+F(v['upper']))/2)
# The 15 vertical sign segments and equally spaced levels of Figure 1.
signs=[[1,1,0,1,1],[-1,1,0,1,-1],[-1,-1,0,1,1]]
dy=dr[2][4]['rect'].height
assert 12<dy<13
for code,row in zip([3,15,27],signs,strict=True):
    b=dr[2][code]['rect']
    for j,sign in enumerate(row):
        a,z=path(2,code+j+1)
        x=b.x0+(j+.35)/4.7*b.width
        point(2,code,x,b.y0,a);point(2,code,x,b.y0-dy*sign,z)
    checks.append([2,code,'signed endpoints',5])
# The three cost lines and the four midpoint series in Figure 2.
a=box(6,22,-.07,3.08,1.65,10.45)
for i,f in [(17,lambda x:max(5,3+2*x)),(18,lambda x:max(5,2.5*(1+x))),(19,lambda x:2+2*x)]:
    curve(6,i,a,[(u,f(u))for u in (0,1,3)],'budget exponents')
raw=table('divergence')
for h,u,blue,red in [(70,'1/7',42,56),(118,'2/15',90,104)]:
    a=box(6,h,5.8,58.2,-5,math.log10(1.2))
    for i,n in [(blue,'ramp'),(red,'isolated')]:
        dots=[(int(r['log2_N']),math.log10(mid(r))) for r in raw if r['p']==u and r['null']==n]
        assert len(dots)==13
        curve(6,i,a,dots,u+' '+n)
# Figure 3, both knot sets from the paper plus triangle position, direction and fill.
for h,i,vals in [(19,17,[0,1,2,1,2,1,2]),(40,36,[0,1,2,1,0,1,2])]:
    a=box(41,h,-.009,.509,-.06,1.053)
    curve(41,i,a,[(j/12,v/2)for j,v in enumerate(vals)],'piecewise linear knots')
    marks=[(j,u<v)for j,(u,v)in enumerate(zip(vals,vals[1:])) if min(u,v)==0]
    assert len(marks)==h-i-1
    for n,(j,up)in enumerate(marks,i+1):
        data=dr[41][n];node=data['rect'];tip=path(41,n)[0]
        assert up==(tip.y<node.y0+.001) and (data['fill']!=(1,1,1))==up
        point(41,n,*a((j+.5)/12,.25),(node.tl+node.br)/2)
    checks.append([41,i,'crossings and directions',len(marks)])
# Figure 4: the noisy-radius imbalance series occurs in two panels with different scales.
raw=table('enclosures')
for idx,h,name,tau,width in [(15,42,'arm',1,.125),(24,42,'arm',0,.125),(33,42,'endpoint',1,.125),
                             (56,76,'partial',1,.125),(66,76,'partial',0,.125),(90,110,'partial',1,0),(100,110,'partial',1,.125)]:
    series=[r for r in raw if r['name']==name and int(r['tau'])==tau and float(r['width'])==width]
    if h==42:
        a=box(71,h,math.log(1.78),math.log(184),3.04,4.55)
        dots=[(math.log(int(r['b'])),100*mid(r))for r in series]
        assert len(dots)==8
    else:
        a=box(71,h,-.045,1.045,*((2.9,6.15)if h==76 else(0,30)))
        dots=[(float(r['lam']),100*mid(r))for r in series]
        assert len(dots)==17
    curve(71,idx,a,dots,f'{name} tau={tau} width={width}')
assert sum(n for p,i,kind,n in checks if p==71)==92
result={'pdf_sha256':sha256(pdf.read_bytes()).hexdigest(),'pymupdf':pymupdf.VersionBind,
  'lines':'Plotted coordinates versus functions and rational interval midpoints. Accuracy refers only to graphics in PDF space.',
  'plot_coordinates_compared':len(err),'maximum_absolute_axis_deviation_pdf_points':max(err),'tolerance_pdf_points':.0005,
  'page_path_object_series_count':checks}
(A/'plot-check.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8',newline='\n')
print(result)
