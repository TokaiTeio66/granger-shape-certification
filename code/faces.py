"""One round for every face of a finite Lipschitz polytope (Appendix A.5).

Rational arithmetic throughout. One joint nuisance, max metrics, fixed pool.
Fix the grid and draw a single purchase plan before inspecting any labels.
Testing different shapes on its region is valid at one simultaneous level.
For small grids only. All failure limits stop without a partial decision.
"""
from dataclasses import dataclass
from collections.abc import Mapping
from fractions import Fraction as F
from bisect import bisect_right
from itertools import accumulate, permutations
from math import lcm
from numbers import Integral
from random import SystemRandom

from boundary import _ceiling_root, _dyadic_cut, _mask, _positive_int
from shape_margin import _bounded_lp, _center, _dot, _failures, _family, _gamma
from shapes import pair_row
from verify import max_distance, number, proxy_point


def _metric(x,L):
    return tuple(tuple(L*max_distance(a,b) for b in x) for a in x)


def _closure(d,tight,lower=()):
    # Matrix entry i,j bounds value[i]-value[j] from above. An equality
    # fixes the reverse bound as well. Include statistical lower bounds last.
    A=[list(row) for row in d]
    for i,j in tight:
        A[j][i]=-d[i][j]
    for i,j,v in lower:
        A[j][i]=min(A[j][i],-v)
    m=len(A)
    for k in range(m):
        for i,row in enumerate(A):
            if row[i]<0:
                return None
            c=row[k]
            for j in range(m):
                row[j]=min(row[j],c+A[k][j])
    if any(row[i]<0 for i,row in enumerate(A)):
        return None
    return tuple(map(tuple,A))


def _forced(d,B):
    return frozenset((i,j) for i,j in permutations(range(len(d)),2) if B[j][i]==-d[i][j])


def _faces(d,cap):
    seen={frozenset()}
    queue=[frozenset()]
    pairs=list(permutations(range(len(d)),2))
    for a in queue:
        for pair in pairs:
            if pair in a:
                continue
            m=_closure(d,a|{pair})
            if m is not None:
                f=_forced(d,m)
                if f not in seen:
                    if len(seen)>=cap:
                        raise ValueError("face cap exceeded")
                    queue.append(f)
                    seen.add(f)
    return queue


def _potential(d,supply,tight=()):
    """Exact support in the original source or proxy variables."""
    if sum(supply)!=0:
        raise ArithmeticError("free intercept is not canceled")
    if len(d)==1:
        return F(0)
    R=d[0][1:]
    a=supply[1:]
    C=_closure(d,tight)
    if C is None:
        raise ArithmeticError("empty potential set")
    rows=[]
    for i,j in permutations(range(len(d)),2):
        p=pair_row(len(d),i,j)[1:]
        rows.append((p,C[i][j]+_dot(p,R)))
    ans=_bounded_lp(rows,a)
    if ans is None:
        raise ArithmeticError("infeasible potential verification")
    return ans[0]-_dot(a,R)


@dataclass(frozen=True)
class Direction:
    i: int
    j: int
    width_lower: F
    width_upper: F
    weights: tuple
    bias_low: F
    bias_high: F


def _directed(X,Z,Q,dx,dz,face,b,sigma,cap):
    # X and Z are indices into the two sets of unique sites. The first
    # len(Q) source sites are the queries. Both sources start at zero.
    h,k,n=len(dx)-1,len(dz),len(X)
    dim=2*h+k
    rx=dx[0][1:]
    shift=(*rx,*rx,*([sigma+2*max(rx)+1]*k))
    def vec(*terms):
        a=[F(0)]*dim
        for i,c in terms:
            if i is not None:
                a[i]+=c
        return tuple(a)

    def source(i,base):
        return base*h+i-1 if i else None

    def diff(i,j,base):
        return vec((source(i,base),1),(source(j,base),-1))

    rows=[]
    def append(p,rhs):
        rows.append((p,rhs+_dot(p,shift)))

    for i,j in permutations(range(h+1),2):
        for base in (0,1):
            append(diff(i,j,base),dx[i][j])
    for i,j in sorted(face):
        append(diff(j,i,1),-dx[i][j])
    for i,j in permutations(range(k),2):
        append(vec((2*h+i,1),(2*h+j,-1)),2*dz[i][j])
    residual=[vec((source(i,0),1),(source(i,1),-1),(2*h+j,1)) for i,j in zip(X,Z,strict=True)]
    masks=[]
    def cut(normal,rhs):
        p=tuple(_dot(normal,col) for col in zip(*residual,strict=True))
        append(p,rhs)
        masks.append(normal)

    for l in range(n):
        a=tuple(F(i==l) for i in range(n))
        cut(a,sigma)
        cut(tuple(-x for x in a),sigma)

    for i,j in permutations(range(len(Q)),2):
        objective=tuple(a-c for a,c in zip(diff(i,j,0),diff(i,j,1),strict=True))
        for step in range(cap+1):
            ans=_bounded_lp(rows,objective,with_dual=True)
            if ans is None:
                raise ArithmeticError("the common model must be feasible")
            value,point,multipliers=ans
            upper=value-_dot(shift,objective)
            x=tuple(v-r for v,r in zip(point,shift,strict=True))
            e=tuple(_dot(p,x) for p in residual)
            mask,S=_mask(e,[F(1)]*n,b)
            if S<=4*sigma*sigma:
                break
            if step==cap:
                raise ArithmeticError("increase max_cuts")
            cut(*_dyadic_cut(e,mask,S,sigma*sigma))
        # Halving the first model's difference about the second one gives
        # a feasible pair at sigma. Every cut is valid at that scale.
        if upper<0 or _dot(objective,x)!=upper:
            raise ArithmeticError("directed optimum disagreement")
        lower=upper if S<=sigma*sigma else upper/2
        weights=tuple(_dot(multipliers[-len(masks):],col) for col in zip(*masks,strict=True))
        # Check the two biases independently on the original geometry.
        a=list(pair_row(h+1,i,j))
        c=[F(0)]*k
        for xi,zi,w in zip(X,Z,weights,strict=True):
            a[xi]-=w
            c[zi]+=w
        proxy=_potential(dz,c)
        Bplus=_potential(dx,a)+proxy
        Bminus=-_potential(dx,tuple(-v for v in a),face)-proxy
        cost=upper-(Bplus-Bminus)
        proxy_norm=max(_dot(weights,weights),sum(map(abs,weights))**2/b)
        if (sum(weights) or Bplus<Bminus or cost<0 or cost**2<sigma*sigma*proxy_norm):
            raise ArithmeticError("invalid directed weight certificate")
        yield Direction(i,j,lower,upper,weights,Bminus,Bplus)


@dataclass(frozen=True)
class Piece:
    tight: frozenset
    bounds: tuple


@dataclass(frozen=True)
class FaceRegion:
    distances: tuple
    pieces: tuple
    size: F

    def counterexample(self,branches,*,max_programs=4096):
        """Return one centered null in a retained relative interior, else None.

        None also occurs for an empty region. Use report() for decisions.
        """
        cap=_positive_int(max_programs,"max_programs")
        d=self.distances
        m=len(d)
        family=_family(branches,m)
        nulls=_failures(family,cap)
        if len(nulls)*len(self.pieces)>cap:
            raise ValueError("feasibility cap exceeded")
        R=(*d[0][1:],F(0))
        goal=(*([F(0)]*(m-1)),F(1))
        for part in self.pieces:
            # Optimize a common slack on exactly the non-tight constraints.
            rows=[(goal,F(1))]
            for i,j in permutations(range(m),2):
                a=pair_row(m,i,j)[1:]
                t=_dot(a,R[:-1])
                rows.append(((*a,0),part.bounds[i][j]+t))
                if (i,j) not in part.tight:
                    rows.append(((*a,1),d[i][j]+t))
            for fails in nulls:
                extra=[((*a[1:],0),v+_dot(a[1:],R[:-1])) for a,v in fails]
                ans=_bounded_lp([*rows,*extra],goal)
                if ans is not None and ans[0]>0:
                    v=_center((F(0),*(x-r for x,r in zip(ans[1][:-1],R[:-1],strict=True))))
                    if (_gamma(family,v)>0 or any(v[i]-v[j]>part.bounds[i][j] or
                        ((v[i]-v[j]==d[i][j])!=((i,j) in part.tight))
                        for i,j in permutations(range(m),2))):
                        raise ArithmeticError("invalid null witness")
                    return v
        return None

    def report(self,branches,*,max_programs=4096):
        return bool(self.pieces) and self.counterexample(branches,max_programs=max_programs) is None


@dataclass(frozen=True)
class FaceStudy:
    distances: tuple
    indexed: tuple
    sigma: F
    b: int
    oscillation: F
    probabilities: tuple
    size: F

    def draw(self,rng=None):
        """Use exactly one independent draw for a study."""
        n=len(self.probabilities)
        if self.b==n:
            return FacePlan(self,tuple(range(n)),())
        if self.b==1 or not any(self.probabilities):
            return FacePlan(self,(),())
        if rng is None:
            rng=SystemRandom()
        d=lcm(*(p.denominator for p in self.probabilities))
        table=tuple(accumulate(int(p*d) for p in self.probabilities))
        if table[-1]!=d:
            raise ArithmeticError("bad purchase distribution")
        def sample():
            return bisect_right(table,rng.randrange(d))
        pairs=tuple((sample(),sample()) for _ in range(self.b//2))
        return FacePlan(self,tuple(sorted({i for pair in pairs for i in pair})),pairs)


@dataclass(frozen=True)
class FacePlan:
    study: FaceStudy
    indices: tuple
    pairs: tuple

    def _estimate(self,y,w):
        # Return the estimate and a bound on its unconditional squared error
        # on this fixed pool (including all randomness of the purchase plan).
        g=self.study
        V=g.sigma**2*_dot(w,w)
        if g.b==len(w):
            return _dot(w,(y[i] for i in self.indices)),V
        if g.b==1 or not any(w):
            return F(0),(g.oscillation*sum(map(abs,w))/2)**2
        p=g.probabilities
        if any(x and not q for x,q in zip(w,p,strict=True)):
            raise ArithmeticError("missing mass at a required row")
        S=sum((w[i]/p[i]-w[j]/p[j])*(y[i]-y[j]) for i,j in self.pairs)
        A=sum((v**2/q for v,q in zip(w,p,strict=True) if q),F(0))
        h=2*len(self.pairs)
        return S/h,V+(g.oscillation**2+2*g.sigma**2)*A/h

    def region(self,labels):
        """Give exactly one number per distinct purchased row by integer key."""
        if (not isinstance(labels,Mapping) or any(not isinstance(i,Integral) or isinstance(i,bool) for i in labels)
                or set(labels)!=set(self.indices)):
            raise ValueError("labels must have exactly the purchased indices as integer keys")
        y={int(i):number(labels[i]) for i in labels}
        return self._region(y)

    def _region(self,y,inflation=()):
        # target.py uses the same realized weights on each purchased lag.
        # Only add nonnegative allowances to the base calculation.
        if any(delta<0 for _,delta in inflation):
            raise ValueError("uncertainty radii must be nonnegative")
        d=self.study.distances
        J=sum(len(ds) for _,ds in self.study.indexed)
        kept=[]
        common=[]
        for face,ds in self.study.indexed:
            # The full polytope comes first. Its inequalities hold on every
            # face, so intersect them with each face's further restrictions.
            lower=list(common)
            for direction in ds:
                t,v=self._estimate(y,direction.weights)
                allowance=_ceiling_root(v*J/self.study.size)
                for values,delta in inflation:
                    allowance+=delta*abs(self._estimate(values,direction.weights)[0])
                lower.append((direction.i,direction.j,t+direction.bias_low-allowance))
            if not face:
                common=lower
            B=_closure(d,face,lower)
            # Each non-forced inequality is strict in some feasible vector.
            # Average these finitely many vectors to get a common strict one.
            if B is not None and _forced(d,B)==face:
                kept.append(Piece(face,B))
        return FaceRegion(d,tuple(kept),self.study.size)


def prepare_faces(X,Z,Q,b,sigma,*,L=1,G=1,size=F(1,10),max_faces=128,max_cuts=128):
    """Prepare every ordered pair on every face. Use small finite pools."""
    cap=_positive_int(max_faces,"max_faces")
    cuts=_positive_int(max_cuts,"max_cuts")
    b=_positive_int(b,"b")
    sigma,L,G,size=map(number,(sigma,L,G,size))
    if min(sigma,L,G,size)<=0 or size>=1:
        raise ValueError("positive bounds and a level strictly between zero and one required")
    X=tuple(tuple(map(number,x)) for x in X)
    Z=tuple(map(proxy_point,Z))
    Q=tuple(tuple(map(number,q)) for q in Q)
    if (b>len(X) or len(X)!=len(Z) or len(Q)<2 or len(set(Q))!=len(Q) or not Q[0]
            or any(len(x)!=len(Q[0]) for x in (*Q,*X))
            or any(len(z)!=len(Z[0]) for z in Z)):
        raise ValueError("invalid budget, dimensions, or repeated queries")
    sites=tuple(dict.fromkeys((*Q,*X)))
    proxy=tuple(dict.fromkeys(Z))
    ix=tuple(sites.index(x) for x in X)
    iz=tuple(proxy.index(z) for z in Z)
    dx=_metric(sites,L)
    dz=_metric(proxy,G)
    d=_metric(Q,L)
    faces=_faces(d,cap)
    study=[]
    prob=[F(0)]*len(X)
    for M in faces:
        dirs=tuple(_directed(ix,iz,Q,dx,dz,M,b,sigma,cuts))
        study.append((M,dirs))
        for direction in dirs:
            w=direction.weights
            mass=sum(map(abs,w))
            if mass:
                prob=[max(p,abs(x)/mass) for p,x in zip(prob,w,strict=True)]
    z=sum(prob)
    prob=tuple((p/z if z else F(0)) for p in prob)
    osc=max(map(max,dx))+max(map(max,dz))
    return FaceStudy(d,tuple(study),sigma,b,osc,prob,size)


if __name__=="__main__":
    from shapes import turns
    s=F(1,4)
    x=[(0,0),(F(1,3),s),(F(2,3),0),(1,s)]
    z=[(1+F(t[1]))/2 for t in x]
    study=prepare_faces(x,z,(x[0],x[-1]),4,F(1,1024))
    plan=study.draw()
    y={i:-F(15,16)*x[i][0] for i in plan.indices}
    reg=plan.region(y)
    print("faces",len(study.indexed),"purchases",len(plan.indices),
          "positive slack",reg.report([[((-1,1),-1)]]))
    query=[(-1,),(0,),(1,)]
    study=prepare_faces(query,[0]*3,query,3,F(1,256))
    plan=study.draw()
    for sign in (1,-1):
        y={0:F(sign,2),1:0,2:F(sign,2)}
        reg=plan.region(y)
        print("faces",len(study.indexed),"sign",sign,
              "U",reg.report(turns((-1,0,1))),
              "peak",reg.report(turns((-1,0,1),inverted=True)))
