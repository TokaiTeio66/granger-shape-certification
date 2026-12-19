"""Which score gaps can change a finite shape decision? Theorem 3 and Appendix B.4.

All tests use rational linear programs with checked dual certificates.
The output is a geometric diagnostic on a fixed grid and shape. It is
independent of the pool and it cannot be used as a rejection threshold.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from numbers import Integral
from shape_margin import Margin, _bounded_lp, _center, _failures, _family, _gamma, _solve
from shapes import pair_row, turns
from verify import number, max_distance


@dataclass(frozen=True)
class Shift:
    indices: tuple
    label: tuple
    comparison: Margin

    @property
    def active(self):
        return self.comparison.omega>0


@dataclass(frozen=True)
class Diagnosis:
    shifts: tuple
    obstruction: tuple | None
    programs: int

    @property
    def closure_holds(self):
        return self.obstruction is None


def fixed_shape(Q,branches,L,*,levels=None,sites=None,max_programs=4096):
    """Certify the fixed-null closure condition and identify active shifts.

    Use either scalar levels (all queries above each gap) or vector projected
    sites (all queries at each site). Returns the actual shifted indices.
    An obstruction is a feasible null that cannot be approached by nulls
    with strict Lipschitz slack. The procedure checks the entire union,
    including cases where one null component is covered by several others.
    """
    Q=tuple(tuple(map(number,q)) for q in Q)
    m=len(Q)
    L=number(L)
    if (m<2 or not Q[0] or len(set(Q))<m or
        any(len(q)!=len(Q[0]) for q in Q) or L<=0):
        raise ValueError("distinct fixed-dimensional queries and positive L required")
    if not isinstance(max_programs,Integral) or isinstance(max_programs,bool) or max_programs<1:
        raise ValueError("max_programs must be a positive integer")
    cap=int(max_programs)
    if (levels is None)==(sites is None):
        raise ValueError("choose scalar levels or projected sites")
    if levels is not None:
        y=tuple(map(number,levels))
        if len(y)!=m:
            raise ValueError("one level per query required")
        distinct=sorted(set(y))
        masks=[((a,b),tuple(i for i,z in enumerate(y) if z>=b))
               for a,b in zip(distinct,distinct[1:])]
    else:
        y=tuple(tuple(map(number,site)) for site in sites)
        if len(y)!=m or not y[0] or any(len(s)!=len(y[0]) for s in y):
            raise ValueError("one site vector per query required")
        masks=[(s,tuple(i for i,z in enumerate(y) if z==s))
               for s in sorted(set(y))] if len(set(y))>1 else []
    family=_family(branches,m)
    fails=_failures(family,cap)
    pairs=[(pair_row(m,a,b),max_distance(Q[i],Q[j]))
           for i,j in combinations(range(m),2) for a,b in ((i,j),(j,i))]
    # A common translation makes all u_i nonnegative without changing
    # any constraint. The extra variable is a nonnegative common slack.
    used=0

    def optimize(weak,positive=None):
        nonlocal used
        used+=1
        if used>cap:
            raise ValueError("LP cap exceeded; no partial result returned")
        rows=[((*a,d if positive is None else 0),L*d) for a,d in pairs]
        rows.extend(((*a,0),t) for a,t in weak)
        if positive is not None:
            rows.extend(((*(-x for x in a),1),-t) for a,t in positive)
        return _bounded_lp(rows,[0]*m+[1])

    if not any((sol:=optimize((),branch)) is not None and sol[0]>0
               for branch in family):
        raise ValueError("shape never holds on the feasible set")
    good,bad=[],[]
    for fail in fails:
        sol=optimize(fail)
        if sol is not None:
            if sol[0]>0:
                good.append(fail)
            else:
                bad.append((fail,_center(sol[1][:m])))
    if not good and not bad:
        raise ValueError("empty null on the feasible set")
    obstruction=None
    if not good:
        obstruction=bad[0][1]
    elif bad:
        # To be outside every good piece, violate at least one defining
        # weak inequality in each. Enumerate only minimal hitting sets.
        violations=_failures(good,cap)
        for fail,_ in bad:
            for choice in violations:
                sol=optimize(fail,choice)
                if sol is not None and sol[0]>0:
                    obstruction=_center(sol[1][:m])
                    break
            if obstruction is not None:
                break
    if obstruction is not None:
        if (_gamma(family,obstruction)>0 or
            any(all(sum(x*y for x,y in zip(a,obstruction,strict=True))<=t
                    for a,t in fail) for fail in good)):
            raise ArithmeticError("invalid boundary obstruction")
    shifts=[]
    # If both values are feasible, the step is at most 2 L diam(Q).
    width=2*L*max(d for _,d in pairs)
    for label,indices in masks:
        if used>=cap:
            raise ValueError("LP cap exceeded; no partial result returned")
        binary=tuple(int(i in indices) for i in range(m))
        pair=_solve(Q,family,L,F(0),binary,(width,),None,cap-used,fails)
        shifts.append(Shift(indices,label,pair))
        used+=pair.programs
    return Diagnosis(tuple(shifts),obstruction,used)


if __name__=="__main__":
    q=((-1,),(0,),(1,))
    levels=(1,0,1)
    for name,branches in [("U",turns((-1,0,1))),("endpoint",(((pair_row(3,2,0),0),),))]:
        result=fixed_shape(q,branches,1,levels=levels)
        print(name,"closure",result.closure_holds,"active gaps",
              [tuple(map(int,r.label)) for r in result.shifts if r.active])
    edge=[[(pair_row(2,1,0),-1)]]
    result=fixed_shape([(0,),(1,)],edge,1,levels=(0,F(1,3)))
    print("saturated boundary","obstruction",result.obstruction)
