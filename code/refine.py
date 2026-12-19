"""Exact score refinement and gap activity for Appendix B.7.

The curve is the restriction t -> h(t,...,t) supplied by its piecewise
linear graph. The theorem assumes a continuous finite piecewise affine
score on the full cube as well as the specified design assumptions.
The implementation certifies the geometry only, never a rejection level.
"""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction as F
from numbers import Integral

from shape_margin import _bounded_lp, _center, _dot, _failures, _family, _gamma
from shapes import pair_row
from verify import number


@dataclass(frozen=True)
class Refinement:
    grid: tuple
    levels: tuple
    original: tuple

    @property
    def gaps(self):
        u=sorted(set(self.levels))
        return tuple(zip(u,u[1:]))

    def lift(self,branches):
        """Write the original claim on the enlarged grid, ignoring added sites."""
        family=_family(branches,len(self.original))
        def lifted(a):
            w=[F(0)]*len(self.grid)
            for i,b in zip(self.original,a,strict=True):
                w[i]=b
            return tuple(w)
        return tuple(tuple((lifted(a),b) for a,b in branch) for branch in family)


@dataclass(frozen=True)
class FoldShift:
    gap: tuple
    omega: F
    step: F
    u: tuple | None
    v: tuple | None

    @property
    def active(self):
        return self.omega>0


@dataclass(frozen=True)
class FoldResult:
    refined: Refinement
    shifts: tuple
    programs: int


def refine(grid,knots):
    """Clip, add knots, then fill intervening levels, exactly over rationals."""
    s=tuple(map(number,grid))
    p=tuple((number(x),number(y)) for x,y in knots)
    if (len(s)<2 or -1>s[0] or s[-1]>1 or any(a>=b for a,b in zip(s,s[1:]))
            or len(p)<2 or any(a[0]>=b[0] for a,b in zip(p,p[1:]))
            or p[0][0]>s[0] or p[-1][0]<s[-1] or min(y for x,y in p)<0):
        raise ValueError("use an increasing grid in the cube and a covering nonnegative graph")
    positions=tuple(x for x,y in p)

    def evaluate(x):
        k=bisect_left(positions,x)
        b,v=p[k]
        if x==b:
            return v
        a,u=p[k-1]
        return u+(v-u)*(x-a)/(b-a)

    target=tuple(map(evaluate,s))
    lo,hi=min(target),max(target)
    keep=set(s)
    points=keep|{x for x,y in p if s[0]<x<s[-1]}
    for (a,u),(b,v) in zip(p,p[1:]):
        for y in (lo,hi):
            if min(u,v)<y<max(u,v):
                x=a+(b-a)*(y-u)/(v-u)
                if s[0]<x<s[-1]:
                    points.add(x)
    # A knot strictly outside the score range is on a flat clipped piece.
    stack=[]
    for x in sorted(points):
        y=min(hi,max(lo,evaluate(x)))
        while len(stack)>=2 and stack[-1][0] not in keep:
            (a,u),(b,v)=stack[-2:]
            if (v-u)*(x-b)!=(y-v)*(b-a):
                break
            stack.pop()
        stack.append((x,y))
    levels=sorted(set(y for x,y in stack))
    out=stack[:1]
    for (a,u),(b,v) in zip(stack,stack[1:]):
        for y in (levels if v>u else reversed(levels)):
            if min(u,v)<y<max(u,v):
                out.append((a+(b-a)*(y-u)/(v-u),y))
        out.append((b,v))
    x,y=zip(*out,strict=True)
    ids=tuple(bisect_left(x,t) for t in s)
    if (any(evaluate(t)!=z for t,z in out) or tuple(x[i] for i in ids)!=s or
            any(abs(bisect_left(levels,a)-bisect_left(levels,b))>1 for a,b in zip(y,y[1:]))):
        raise ArithmeticError("inconsistent score refinement")
    return Refinement(x,y,ids)


def _extend(r,v,changes,L):
    """Recover a witness on all added nodes from the reduced interval tests."""
    y=[v[0]]
    for i,(a,b) in enumerate(zip(r.original,r.original[1:])):
        intervals=[]
        for j in range(a,b):
            h=L*(r.grid[j+1]-r.grid[j])
            c=changes[j+1]-changes[j]
            intervals.append((-h+max(-c,0),h-max(c,0)))
        rest=v[i+1]-v[i]-sum(lo for lo,hi in intervals)
        for lo,hi in intervals:
            if hi<lo or rest<0:
                raise ArithmeticError("invalid edge bounds")
            inc=min(rest,hi-lo)
            y.append(y[-1]+lo+inc)
            rest-=inc
        if rest or y[-1]!=v[i+1]:
            raise ArithmeticError("invalid total change")
    return _center(y)


def fold_activity(grid,knots,branches,L,*,max_programs=4096):
    """Find every active gap with at most m+2 variables per linear program.

    v and u in each positive witness are on the refined grid. The step
    is signed. The displayed omega is the largest margin obtainable by
    that gap alone at any feasible step, not a statistical critical value.
    """
    r=refine(grid,knots)
    s=tuple(r.grid[i] for i in r.original)
    m=len(s)
    L=number(L)
    if L<=0 or not isinstance(max_programs,Integral) or isinstance(max_programs,bool) or max_programs<1:
        raise ValueError("use positive L and a positive integer cap")
    cap=int(max_programs)
    family=_family(branches,m)
    fail=_failures(family,cap)
    used=0
    edges=[(pair_row(m,i+1,i),L*(s[i+1]-s[i])) for i in range(m-1)]
    box=[(tuple(c*x for x in a),h) for a,h in edges for c in (-1,1)]

    def solve(rows,cost):
        nonlocal used
        if used>=cap:
            raise ValueError("LP cap exceeded; no partial result returned")
        used+=1
        return _bounded_lp(rows,cost)

    # A free translation allows all m original null values to be nonnegative.
    if not any(solve([*box,*bad],(0,)*m) is not None for bad in fail):
        raise ValueError("empty null")
    def possible(branch):
        rows=[((*a,0),h) for a,h in box]
        rows.extend(((*(-x for x in a),1),-b) for a,b in branch)
        ans=solve(rows,(*([0]*m),1))
        return ans is not None and ans[0]>0
    if not any(map(possible,family)):
        raise ValueError("shape never holds")
    shifts=[]
    for gap in r.gaps:
        best=FoldShift(gap,F(0),F(0),None,None)
        for sign in [-1,1]:
            mask=tuple(sign*int(y>=gap[1]) for y in r.levels)
            orig=tuple(mask[i] for i in r.original)
            if len(set(orig))==1:
                continue
            jumps=tuple(z-y for y,z in zip(mask,mask[1:]))
            limit=min(2*L*(r.grid[j+1]-r.grid[j]) for j,c in enumerate(jumps) if c)
            # Variables: original v, unsigned step t, margin.
            rows=[((*(0 for _ in s),1,0),limit)]
            for i,(a,h) in enumerate(edges):
                j,k=r.original[i:i+2]
                for c in (-1,1):
                    rows.append(((*(c*x for x in a),jumps[j:k].count(c),0),h))
            for bad in fail:
                null=[((*a,0,0),b) for a,b in bad]
                for branch in family:
                    alt=[((*(-x for x in a),-_dot(a,orig),1),-b) for a,b in branch]
                    result=solve([*rows,*null,*alt],(*([0]*m),0,1))
                    if result is None or result[0]<=best.omega:
                        continue
                    value,x=result
                    dv=tuple(x[m]*z for z in mask)
                    v=_extend(r,x[:m],dv,L)
                    u=_center([a+b for a,b in zip(v,dv,strict=True)])
                    extended=r.lift(family)
                    if (_gamma(extended,v)>0 or _gamma(extended,u)<value
                         or any(abs(w[i+1]-w[i])>L*(r.grid[i+1]-r.grid[i])
                                for w in (v,u) for i in range(len(v)-1))):
                        raise ArithmeticError("invalid refined witnesses")
                    best=FoldShift(gap,value,sign*x[m],u,v)
        shifts.append(best)
    return FoldResult(r,tuple(shifts),used)


def folded_example():
    """Three sustained sites at -1/2, 0, 1/2. The two scores have the same reference law."""
    tables=((0,1,2,1,2,1,2,1,0,1,0,1,0),(0,1,2,1,0,1,2,1,0,1,2,1,0))
    curves=tuple(tuple((F(j,12),F(H[abs(j)],2)) for j in range(-12,13)) for H in tables)
    grid=(-F(1,2),0,F(1,2))
    family=tuple(((pair_row(3,1,i),-F(1,2)),) for i in (0,2))
    return grid,curves,family


if __name__=="__main__":
    s,graphs,shape=folded_example()
    for name,curve in zip("AB",graphs,strict=True):
        ans=fold_activity(s,curve,shape,1)
        print("score",name,"refined sites",len(ans.refined.grid),
              "active",[g.active for g in ans.shifts],
              "margins",*(str(g.omega) for g in ans.shifts))
