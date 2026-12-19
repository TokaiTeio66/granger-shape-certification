"""One step of the finite procedure in BRIDGE.md, on fixed disjoint pairs.

Residuals are rescaled to [0,1]. The two proxy intervals have normalized
width w and centers 4w apart. For each row, start is the left endpoint of
the low interval in that row's residual coordinates. Inputs can be rational.
Returned weights multiply the anchor response minus its partner response.
"""
from fractions import Fraction as F
from numbers import Integral
from collections import defaultdict
from verify import number


def _unit(v):
    v=number(v)
    if not 0<=v<=1:
        raise ValueError("normalized residual outside its support")
    return v


def lengths(data):
    """Nearest-point probabilities, with ties resolved by first index."""
    u=tuple(_unit(v) for v in data)
    if not u:
        raise ValueError("empty column")
    first={}
    for i,v in enumerate(u):
        first.setdefault(v,i)
    seq=sorted(first)
    edges=[F(0)]+[(a+b)/2 for a,b in zip(seq,seq[1:])]+[F(1)]
    result=[F(0)]*len(u)
    for j,v in enumerate(seq):
        result[first[v]]=edges[j+1]-edges[j]
    return tuple(result)


def areas(points):
    """Euclidean nearest regions in the unit square by rational clipping."""
    z=tuple((_unit(x),_unit(y)) for x,y in points)
    if not z:
        raise ValueError("no successful pair")
    out=[]
    for i,(x,y) in enumerate(z):
        cell=[(F(0),F(0)),(F(1),F(0)),(F(1),F(1)),(F(0),F(1))]
        for j,(v,w) in enumerate(z):
            if (x,y)==(v,w):
                if j<i:
                    cell=[]
                    break
                continue
            # Keep points no further from i than from j.
            a,b,c=2*(v-x),2*(w-y),v*v+w*w-x*x-y*y
            new=[]
            for (r,s),(t,u) in zip(cell,cell[1:]+cell[:1]):
                p=a*r+b*s-c
                q=a*t+b*u-c
                if p<=0:
                    new.append((r,s))
                if (p<=0)!=(q<=0):
                    ratio=p/(p-q)
                    new.append((r+ratio*(t-r),s+ratio*(u-s)))
            cell=new
        twice=sum((r*u-s*t for (r,s),(t,u) in zip(cell,cell[1:]+cell[:1])),F(0))
        out.append(abs(twice)/2)
    if sum(out)!=1:
        raise ArithmeticError("rectangle mass not conserved")
    return tuple(out)


def step_coordinates(score,proxy,low_center,step,support_radius):
    """Map one (h(X), Z) to the unit residual axis for BRIDGE.md.

    support_radius is sqrt(3)*delta, step is Delta, low_center is t_{j-1}.
    Pass the support radius directly to preserve rational inputs exactly.
    Returns normalized residual, low interval start and common width.
    """
    h,z,t,d,r=map(number,(score,proxy,low_center,step,support_radius))
    if d<=0 or r<=0:
        raise ValueError("the step and support radius must be positive")
    u=_unit(F(1,2)+(z-h)/(2*r))
    start=F(1,2)+(t-d/8-h)/(2*r)
    w=_width(d/(8*r))
    _location(u,start,w)  # Reject support violations before either rule is used.
    return u,start,w


def _location(v,left,w):
    if not 0<=left<=1-5*w:
        raise ValueError("both target intervals must lie in the support")
    x=(v-left)/w
    if 0<=x<=1:
        return -1,x
    if 4<=x<=5:
        return 1,x-4
    return 0,None


def _width(w):
    w=number(w)
    if not 0<5*w<=1:
        raise ValueError("invalid normalized interval width")
    return w


def long_step(anchors,starts,width):
    w=_width(width)
    u=tuple(_unit(v) for v in anchors)
    return tuple(m*_location(v,number(l),w)[0]/w
                 for v,l,m in zip(u,starts,lengths(u),strict=True))


def short_step(residuals,starts,width,bins):
    """Return signed pair weights, or None if no pair succeeded."""
    if not isinstance(bins,Integral) or isinstance(bins,bool) or bins<1:
        raise ValueError("positive integer cell count per dimension required")
    bins=int(bins)
    w=_width(width)
    data=tuple((_unit(u),_unit(v)) for u,v in residuals)
    n=len(data)
    col1=lengths(u for u,v in data)
    col2=lengths(v for u,v in data)
    selected=[]
    for i,((u,v),(l,r)) in enumerate(zip(data,starts,strict=True)):
        s,x=_location(u,number(l),w)
        t,y=_location(v,number(r),w)
        if s*t==-1:
            z=(x,y) if s==1 else (y,x)
            selected.append((i,s,z,n*col1[i]*col2[i]/(2*w*w)))
    if not selected:
        return None
    q=areas(z for _,_,z,_ in selected)
    cell=defaultdict(list)
    for j,(_,_,z,_) in enumerate(selected):
        cell[tuple(min(bins-1,int(t*bins)) for t in z)].append(j)
    out=[F(0)]*n
    for members in cell.values():
        P=sum(selected[j][-1] for j in members)
        Q=sum(q[j] for j in members)
        for j in members:
            i,s,_,p=selected[j]
            if P>Q:
                mass=p*Q/P
            elif P<Q:
                mass=p+(Q-P)*q[j]/Q
            else:
                mass=p
            out[i]=s*mass
        if sum(abs(out[selected[j][0]]) for j in members)!=Q:
            raise ArithmeticError("wrong cell mass")
    return tuple(out)


if __name__=="__main__":
    w=F(1,32)
    a=F(27,64)
    u=[(a+w*(4+x),a+w*y) if j%2==0 else (a+w*y,a+w*(4+x))
       for j,(x,y) in enumerate(((F(1,4),F(1,4)),(F(3,4),F(1,4)),
                                 (F(1,4),F(3,4)),(F(3,4),F(3,4))))]
    print("signed weights",short_step(u,[(a,a)]*len(u),w,2))
    print("absolute sum",sum(map(abs,short_step(u,[(a,a)]*len(u),w,2))))
