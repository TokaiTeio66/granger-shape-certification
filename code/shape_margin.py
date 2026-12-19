"""Joint shape margin from Theorem 3 on small, fixed, rational grids.

Positive claim: some branch has all its slacks strictly positive. The null
includes ties. Inputs are deterministic widths of a comparison body. This
module computes a rate functional, not a finite-sample rejection threshold.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from numbers import Integral
from shapes import pair_row, turns
from verify import max_distance, number


def _dot(x,y):
    return sum((a*b for a,b in zip(x,y,strict=True) if a and b),F(0))


def _bounded_lp(system,c,*,with_dual=False):
    """Solve max c'x, Ax <= b, x >= 0. Check optimality or Farkas exactly.

    A dictionary has only k+1 nonbasic columns even when many constraints
    bind. One common auxiliary variable suffices to obtain an initial basis.
    Bland's rule resolves ties. An unbounded objective is a caller error.
    """
    rows=[(tuple(map(number,a)),number(b)) for a,b in system]
    c=tuple(map(number,c))
    k=len(c)
    if not rows or k==0 or any(len(a)!=k for a,b in rows):
        raise ValueError("nonempty conformable LP required")
    aux=k
    basic=list(range(k+1,k+1+len(rows)))
    free=list(range(k+1))
    # basic_i = T[i][-1] - T[i][:-1] . free
    T=[[*a,F(-1),b] for a,b in rows]

    def pivot(i,j,obj=None):
        old=T[i]
        t=old[j]
        new=[x/t for x in old]
        new[j]=1/t
        nonzero=[(l,x) for l,x in enumerate(new) if x]
        for r in T if obj is None else [*T,obj]:
            if r is old or not r[j]:
                continue
            factor,r[j]=r[j],F(0)
            for l,x in nonzero:
                r[l]-=factor*x
        T[i]=new
        basic[i],free[j]=free[j],basic[i]

    def maximize(cost,phase_one):
        obj=[-cost[i] for i in free]+[F(0)]
        for i,r in zip(basic,T,strict=True):
            if cost[i]:
                obj=[p+cost[i]*q for p,q in zip(obj,r,strict=True)]
        while True:
            enter=[(col,j) for j,col in enumerate(free)
                   if obj[j]<0 and (phase_one or col!=aux)]
            if not enter:
                break
            _,j=min(enter)
            leave=[(r[-1]/r[j],basic[i],i) for i,r in enumerate(T) if r[j]>0]
            if not leave:
                raise ValueError("objective unbounded")
            pivot(min(leave)[-1],j,obj)
        y=[F(0)]*len(rows)
        for j,col in enumerate(free):
            if col>aux:
                y[col-aux-1]=obj[j]
        # Verify the dual independently in the original variables.
        if (min(y)<0 or _dot(y,(b for a,b in rows))!=obj[-1]
                or any(_dot(y,(a[j] for a,b in rows))<cost[j] for j in range(k))):
            raise ArithmeticError("invalid LP dual certificate")
        return obj[-1],tuple(y)

    i=min(range(len(T)),key=lambda l:T[l][-1])
    if T[i][-1]<0:
        pivot(i,k)
        phase=[F(0)]*(k+1+len(rows))
        phase[aux]=F(-1)
        value,_=maximize(phase,True)
        if value<0:
            return None  # y >= 0, A'y >= 0, b'y < 0
        if value!=0:
            raise ArithmeticError("invalid auxiliary objective")
        if aux in basic:
            i=basic.index(aux)
            pivot(i,next(j for j in range(len(free)) if T[i][j]))
    value,dual=maximize([*c]+[F(0)]*(1+len(rows)),False)
    x=[F(0)]*k
    for col,r in zip(basic,T,strict=True):
        if col<k:
            x[col]=r[-1]
    if (min(x)<0 or _dot(x,c)!=value or
            any(_dot(a,x)>b for a,b in rows)):
        raise ArithmeticError("invalid LP primal certificate")
    return (value,tuple(x),dual) if with_dual else (value,tuple(x))


def _family(branches,m):
    result=[]
    for branch in branches:
        items=[]
        for a,threshold in branch:
            a=tuple(map(number,a))
            if len(a)!=m or sum(a)!=0:
                raise ValueError("each contrast must have length m and sum exactly to zero")
            items.append((a,number(threshold)))
        if not items:
            raise ValueError("empty branch")
        result.append(tuple(dict.fromkeys(items)))
    if not result:
        raise ValueError("empty union")
    return tuple(dict.fromkeys(result))


def _failures(family,cap):
    """Minimal hitting sets of rows. Each chosen row fails weakly."""
    sets=[frozenset()]
    for branch in sorted(family,key=len):
        next_sets=set()
        for current in sets:
            if current.intersection(branch):
                next_sets.add(current)
                if len(next_sets)>cap:
                    raise ValueError("null enumeration cap exceeded; no partial result returned")
            else:
                for row in branch:
                    next_sets.add(current|{row})
                    if len(next_sets)>cap:
                        raise ValueError("null enumeration cap exceeded; no partial result returned")
        sets=[]
        for S in sorted(next_sets,key=lambda p:(len(p),sorted(p))):
            if not any(T<=S for T in sets):
                sets.append(S)
    return tuple(tuple(sorted(S)) for S in sets)


@dataclass(frozen=True)
class Margin:
    omega: F
    u: tuple
    v: tuple
    steps: tuple
    programs: int
    infeasible: int


def _center(u):
    offset=sum(u,F(0))/len(u)
    return tuple(value-offset for value in u)


def _gamma(family,u):
    return max(min(_dot(a,u)-theta for a,theta in B) for B in family)


def _solve(Q,family,L,local,levels,widths,pair_bounds,cap,nulls):
    Q=tuple(tuple(map(number,q)) for q in Q)
    m=len(Q)
    L=number(L)
    if (m<2 or not Q[0] or len(set(Q))!=m or any(len(q)!=len(Q[0]) for q in Q)
            or L<=0):
        raise ValueError("distinct queries of fixed positive dimension and L>0 required")
    if not isinstance(cap,Integral) or isinstance(cap,bool) or cap<1:
        raise ValueError("max_programs must be a positive integer")
    family=_family(family,m)
    if nulls is None:
        nulls=_failures(family,cap)
    if len(nulls)*len(family)>cap:
        raise ValueError("LP cap exceeded; no partial value returned")
    dist=tuple(tuple(max_distance(q,s) for s in Q) for q in Q)
    if pair_bounds is None:
        local=number(local)
        levels=tuple(map(number,levels)) if levels is not None else (F(0),)*m
        cuts=sorted(set(levels))[:-1]
        widths=tuple(map(number,widths))
        if (local<0 or len(levels)!=m or len(widths)!=len(cuts)
                or any(x<0 for x in widths)):
            raise ValueError("one level per query and one nonnegative width per gap required")
        bound=tuple(tuple(min(local,d) for d in row) for row in dist)
    else:
        if local is not None or levels is not None or tuple(widths):
            raise ValueError("pair_bounds replaces the entire local-plus-steps body")
        bound=tuple(tuple(map(number,row)) for row in pair_bounds)
        if (len(bound)!=m or any(len(row)!=m for row in bound)
                or any(bound[i][i]!=0 for i in range(m))
                or any(bound[i][j]<0 or bound[i][j]!=bound[j][i]
                       for i,j in combinations(range(m),2))):
            raise ValueError("a symmetric nonnegative m by m matrix with zero diagonal is required")
        widths=cuts=()
    # Work at baseline u[0]=v[0]=0, then center for the returned witness.
    # Variable order: u[1:], v[1:], gap heights, common margin.
    n=m-1
    R=tuple(L*d for d in dist[0])
    margin_bound=max(_dot(map(abs,a),R)+abs(t) for B in family for a,t in B)
    shift=(*R[1:],*R[1:],*widths,margin_bound)
    zero=(F(0),)*n
    gaps=(F(0),)*len(widths)
    common=[]

    def shifted(row,b):
        return row,b+_dot(row,shift)

    def both(row,b):
        common.append(shifted(row,b))
        common.append(shifted(tuple(-x for x in row),b))

    for i,j in combinations(range(m),2):
        diff=pair_row(m,i,j)[1:]
        neg=tuple(-v for v in diff)
        flags=tuple(F(int(levels[j]>t)-int(levels[i]>t)) for t in cuts)
        both((*diff,*zero,*gaps,0),L*dist[i][j])
        both((*zero,*diff,*gaps,0),L*dist[i][j])
        both((*diff,*neg,*flags,0),bound[i][j])
    for k,w in enumerate(widths):
        # The other side is the lower bound after translation.
        e=tuple(F(j==k) for j in range(len(widths)))
        common.append(shifted((*zero,*zero,*e,0),w))
    objective=(*zero,*zero,*gaps,1)
    best=None
    infeasible=0
    for B in family:
        require=[shifted((*(-a_i for a_i in a[1:]),*zero,*gaps,1),-t) for a,t in B]
        for fail in nulls:
            reject=[shifted((*zero,*a[1:],*gaps,0),t) for a,t in fail]
            result=_bounded_lp((*common,*require,*reject),objective)
            if result is None:
                infeasible+=1
                continue
            if best is None or result[0]>best[0]:
                best=result
    if best is None:
        raise ValueError("empty null on the Lipschitz class")
    point=tuple(x-r for x,r in zip(best[1],shift,strict=True))
    u=_center((F(0),*point[:n]))
    v=_center((F(0),*point[n:2*n]))
    steps=point[2*n:-1]
    if (_gamma(family,v)>0 or _gamma(family,u)!=point[-1]
            or any(abs(h)>w for h,w in zip(steps,widths,strict=True))):
        raise ArithmeticError("invalid null, margin or step witness")
    residual=[x-y-sum(h for h,t in zip(steps,cuts,strict=True) if levels[i]>t)
              for i,(x,y) in enumerate(zip(u,v,strict=True))]
    for i,j in combinations(range(m),2):
        if (max(abs(u[i]-u[j]),abs(v[i]-v[j]))>L*dist[i][j]
                or abs(residual[i]-residual[j])>bound[i][j]):
            raise ArithmeticError("invalid centered Lipschitz or body witness")
    return Margin(max(F(0),point[-1]),u,v,steps,len(nulls)*len(family),infeasible)


def shape_margin(Q,branches,L,*,local=None,levels=None,widths=(),pair_bounds=None,
                 max_programs=4096):
    """Maximize the joint margin on the specified body with rational inputs.

    Each branch is a nonempty list of pairs (a,theta), testing a'f>theta.
    Q is a sequence of coordinate tuples with maximum distance. Use local=r0
    for the scalar proxy body and omit levels for a single level. Alternatively
    pass the full matrix of bounds on differences of u-v for a custom region.
    That mode has no shared gap variables. The outer region in Appendix B.1
    can give a strictly larger optimum than the original Omega.
    No test of the theorem's slack or anchor condition is made here.
    """
    if local is None and pair_bounds is None:
        raise ValueError("supply local or pair_bounds")
    return _solve(Q,branches,L,local,levels,widths,pair_bounds,max_programs,None)



def _turn_failures(grid,eta,inverted):
    # Measure increments in the orientation that calls the pattern a valley.
    m=len(grid)
    def weak(i,sign):
        # sign * oriented increment <= required magnitude
        factor=-sign if inverted else sign
        a=pair_row(m,i+1,i)
        return tuple(factor*x for x in a),eta*(grid[i+1]-grid[i])
    yield (weak(0,-1),)
    yield (weak(m-2,1),)
    for i in range(1,m-2):
        yield (weak(i,-1),weak(i,1))
    for i in range(1,m-3):
        yield (weak(i,-1),weak(i+1,1))


def turn_margin(grid,L,*,eta=0,inverted=False,local=None,levels=None,widths=(),
                pair_bounds=None,max_programs=4096):
    """A valley or peak at an unknown interior node of a sustained grid.

    Each expected signed edge must exceed eta times the level spacing.
    There are O(m) null polyhedra, hence O(m^2) LPs in total.
    """
    if type(inverted) is not bool or (local is None and pair_bounds is None):
        raise ValueError("use a Boolean orientation and supply a body")
    s=tuple(map(number,grid))
    eta=number(eta)
    family=turns(s,eta,inverted)
    fail=tuple(_turn_failures(s,eta,inverted))
    return _solve(tuple((x,) for x in s),family,L,local,levels,widths,pair_bounds,
                  max_programs,fail)



@dataclass(frozen=True)
class Containment:
    report: bool
    point: tuple | None
    counterexample: tuple | None
    programs: int


def _check(region,family,nulls):
    """Find a feasible point or show infeasibility by a rational dual."""
    m=len(region.coord_bounds)
    if m<2 or not region.halfspaces:
        raise ValueError("use a simultaneous query region from a decision")
    family=_family(family,m)
    base=_family((region.halfspaces,),m)[0]

    def feasible(extra):
        # Baseline zero, each coordinate a difference of nonnegative numbers.
        system=[((*a[1:],*(-x for x in a[1:])),b) for a,b in (*base,*extra)]
        got=_bounded_lp(system,(0,)*(2*m-2))
        if got is None:
            return None
        _,x=got
        u=_center((F(0),*(p-q for p,q in zip(x[:m-1],x[m-1:],strict=True))))
        if any(_dot(a,u)>t for a,t in (*base,*extra)):
            raise ArithmeticError("point fails a region inequality")
        return u

    point=feasible(())
    if point is None:
        return Containment(False,None,None,1)
    if _gamma(family,point)<=0:
        return Containment(False,point,point,1)
    count=1
    for fail in nulls:
        count+=1
        candidate=feasible(fail)
        if candidate is not None:
            if _gamma(family,candidate)>0:
                raise ArithmeticError("counterexample passes the claim")
            return Containment(False,point,candidate,count)
    return Containment(True,point,None,count)


def exact_decision(region,branches,*,max_programs=4096):
    """Test containment of a simultaneous region, including exact ties.

    Empty regions give no report. A nonempty region that fails containment
    returns a centered null witness. The search cap includes the initial LP.
    """
    if not isinstance(max_programs,Integral) or isinstance(max_programs,bool) or max_programs<2:
        raise ValueError("max_programs must be an integer at least two")
    family=_family(branches,len(region.coord_bounds))
    return _check(region,family,_failures(family,max_programs-1))


def turn_decision(region,grid,*,eta=0,inverted=False):
    """Exact containment in an unknown-turn claim, at most O(m) LPs."""
    grid=tuple(map(number,grid))
    eta=number(eta)
    if type(inverted) is not bool or len(grid)!=len(region.coord_bounds):
        raise ValueError("Boolean orientation and one level per region coordinate required")
    family=turns(grid,eta,inverted)
    return _check(region,family,_turn_failures(grid,eta,inverted))


def rate_body(Q,N,b,delta,kappa=1.,*,levels=None,profile=None):
    """Evaluate widths using rates.price. Calculated widths use binary64."""
    from rates import price
    from math import sqrt
    Q=tuple(tuple(map(number,q)) for q in Q)
    if levels is None:
        values=tuple(max(map(abs,q)) for q in Q)
    else:
        levels=values=tuple(map(number,levels))
    # The profile returns every gap even if this particular row cancels.
    result=price(Q,pair_row(len(Q),1,0),N,b,delta,kappa,levels,profile)
    return dict(local=max(int(N)**(-1/(len(Q[0])+2)),1/sqrt(int(b))),
                levels=values,
                widths=tuple(max(g.purchase,g.ordinary,g.pair) for g in result.gaps))


def four_point(t):
    """Appendix B.6 with r=1/4, tau=t^2 and 0<t<=1/2."""
    t=number(t)
    if not 0<t<=F(1,2):
        raise ValueError("use a positive square root of tau at most one half")
    tau=t*t
    r=F(1,4)
    grid=(-2*r,-r,r,2*r)
    x=pair_row(4,2,1)
    z=pair_row(4,3,0)
    y=pair_row(4,3,2)
    rows=(tuple(q+tau*a for q,a in zip(z,y)),
          tuple(tau*(1+tau**2)*a-q for q,a in zip(z,x)),
          tuple(a+q for a,q in zip(x,y)))
    result=shape_margin(tuple((s,) for s in grid),[[(a,0) for a in rows]],1,
                        local=tau**3,levels=tuple(map(abs,grid)),widths=(t**3/2,))
    # Each row radius is r0 * ||a||_1 / 2 + W * |a[1]+a[2]|.
    largest=max(tau**3*sum(map(abs,a))/2+t**3/2*abs(a[1]+a[2]) for a in rows)
    return result,largest


if __name__=="__main__":
    for k in (2,4,8,16):
        t=F(1,k)
        ans,row=four_point(t)
        if ans.omega!=(1+t*t)*t**6+t**5/2 or row!=t**6+t**3/2:
            raise ArithmeticError("four-point identity failed")
        print("tau",t*t,"joint",ans.omega,"largest",row,"normalized",ans.omega/t**5)
    grid=(F(-1,2),F(-1,4),0,F(1,4),F(1,2))
    for inv in (False,True):
        w=turn_margin(grid,1,eta=F(1,4),inverted=inv,local=F(1,64),
                      levels=tuple(map(abs,grid)),widths=(F(1,16),F(1,32)))
        print("peak" if inv else "valley","margin",w.omega,"programs",w.programs)
