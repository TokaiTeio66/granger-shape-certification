"""Finite unions of strict polyhedra on one simultaneous query region.

SciPy proposes witnesses. Every positive decision requires exact inequalities
checked independently of the floating-point optimizer's status or tolerance.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from math import isqrt
from numbers import Integral
import numpy as np
from scipy.optimize import linprog
from verify import number


def root_upper(q):
    """Outward rational rounding at a fixed absolute precision."""
    q=number(q)
    if q<0:
        raise ValueError("negative squared radius")
    d=10**18
    a=q.numerator*d*d
    r=isqrt(a//q.denominator)
    return F(r+int(r*r*q.denominator<a),d)


def pair_row(m,i,j):
    """Return the row for f(q_i) - f(q_j)."""
    if not (0<=i<m and 0<=j<m and i!=j):
        raise ValueError("distinct query indices required")
    row=[F(0)]*m
    row[i],row[j]=F(1),F(-1)
    return tuple(row)


def turns(grid,eta=0,inverted=False):
    """One branch for each interior turn of a finite ordered exposure grid."""
    s=tuple(map(number,grid))
    eta=number(eta)
    if len(s)<3 or eta<0 or any(r<=l for l,r in zip(s,s[1:])):
        raise ValueError("use increasing levels, at least three, and nonnegative eta")
    m=len(s)
    def arm(i,k):
        j,l=(i,i+1) if (i<k)!=bool(inverted) else (i+1,i)
        return pair_row(m,j,l),eta*(s[i+1]-s[i])
    return tuple(tuple(arm(i,k) for i in range(m-1)) for k in range(1,m-1))


def _minus(row):
    return tuple(-v for v in row)


def _dot(a,b):
    return sum((v*w for v,w in zip(a,b,strict=True)),F(0))


@dataclass(frozen=True)
class Geometry:
    """A zero-sum row list and known query Lipschitz constraints."""
    rows: tuple
    queries: tuple
    L: F

    @classmethod
    def build(cls,rows,queries,L):
        return cls(tuple(tuple(map(number,a)) for a in rows),
                   tuple(tuple(map(number,q)) for q in queries),number(L))

    def region(self,decision):
        # Use f(q_0)=0 throughout. All inequalities have a zero-sum normal.
        # Each pair (row,bound) in halfspaces denotes row*u <= bound.
        m=len(self.queries)
        def dist(i,j):
            return self.L*max(abs(x-y) for x,y in zip(self.queries[i],self.queries[j],strict=True))
        halfspaces=[]
        for i,j in combinations(range(m),2):
            row=pair_row(m,i,j)
            bound=dist(i,j)
            halfspaces.extend(((row,bound),(_minus(row),bound)))
        bias=decision.bias or (0,)*len(self.rows)
        for row,u,q,b in zip(self.rows,decision.estimates,decision.radius_sq,bias,strict=True):
            radius=number(b)+root_upper(q)
            halfspaces.extend(((row,u+radius),(_minus(row),-u+radius)))
        return Region(tuple(halfspaces),tuple(dist(0,i) for i in range(m)))


def _proposal(system,feasible):
    """Maximize common slack or seek an infeasibility multiplier."""
    try:
        A=np.array([row[1:] for row,b in system],float)
        b=np.array([bound for row,bound in system],float)
        n,k=A.shape
        if feasible:
            # Enforce the first coordinate as zero by omitting it.
            res=linprog(np.r_[np.zeros(k),-1.],A_ub=np.column_stack((A,np.ones(n))),
                        b_ub=b,bounds=(None,None),method="highs")
        else:
            res=linprog(b,A_eq=np.vstack((A.T,np.ones(n))),b_eq=np.r_[np.zeros(k),1.],
                        bounds=(0,None),method="highs")
        if not res.success or not np.isfinite(res.x).all():
            return None
        if feasible:
            return (F(0),)+tuple(map(number,res.x[:-1]))
        return tuple(max(F(0),number(x)) for x in res.x)
    except (ValueError,OverflowError,FloatingPointError,RuntimeError):
        return None


def _excluded(system,M):
    y=_proposal(system,False)
    if y is None:
        return False
    residual=[F(0)]*len(M)
    value=F(0)
    for w,(row,bound) in zip(y,system,strict=True):
        if w:
            value+=w*bound
            residual=[r+w*a for r,a in zip(residual,row,strict=True)]
    # For any feasible u, y^T b >= (A^T y)^T u >= -sum_i |residual_i| M_i.
    return value+_dot(map(abs,residual),M)<0


@dataclass(frozen=True)
class Region:
    halfspaces: tuple
    coord_bounds: tuple

    def contains_only(self,branches,max_checks=512):
        """True certifies a union of conjunctions. False always means abstain.

        branches = [[(a,theta),...], ...] with strict tests a^T f > theta.
        Equality violates a row. The grid and simultaneous region are fixed
        before choosing branches. max_checks caps dual LP calls per request.
        """
        m=len(self.coord_bounds)
        if not isinstance(max_checks,Integral) or isinstance(max_checks,bool) or max_checks<1:
            raise ValueError("positive integer search budget required")
        alternatives=[]
        for branch in branches:
            items=[]
            for a,theta in branch:
                row=tuple(map(number,a))
                if len(row)!=m or sum(row)!=0:
                    raise ValueError("each shape row must have length m and exact zero sum")
                items.append((row,number(theta)))
            if not items:
                raise ValueError("empty branch")
            alternatives.append(tuple(items))
        if not alternatives:
            raise ValueError("empty shape")
        point=_proposal(self.halfspaces,True)
        if point is None or any(_dot(row,point)>b for row,b in self.halfspaces):
            return False  # no verified witness that the original region is nonempty
        # A point outside the union fails at least one row in every branch.
        # A certified contradiction prunes all extensions of a partial choice.
        stack=[(0,self.halfspaces)]
        budget=int(max_checks)
        while stack:
            depth,system=stack.pop()
            for row,bound in alternatives[depth]:
                if budget==0:
                    return False
                budget-=1
                child=system+((row,bound),)
                if _excluded(child,self.coord_bounds):
                    continue
                if depth+1==len(alternatives):
                    return False
                stack.append((depth+1,child))
        return True


if __name__=="__main__":
    from design import fixed_claim
    s=[F(i,4) for i in range(-2,3)]
    Q=[[x] for x in s]
    arms=[pair_row(len(s),i,0) for i in range(1,len(s))]
    rule=fixed_claim(Q,[0]*5,Q,arms,range(5),sigma=F(1,256))
    for sign in (1,-1,0):
        y={i:sign*abs(x)/2 for i,x in enumerate(s)}
        region=rule.simultaneous(y,gamma=F(1,10)).region()
        print("sign",sign,"unknown valley",region.contains_only(turns(s)),
              "unknown peak",region.contains_only(turns(s,inverted=True)))
