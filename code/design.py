"""One-round design and shape decisions for a finite list of contrasts.

Direction weights and radius calculations use rational arithmetic. A numerical
optimizer only proposes candidates. Defaults use a fresh random generator.
For a demonstration or reproducible test, pass random.Random(seed) to draw().
"""
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import accumulate
from random import SystemRandom
import numpy as np
from modulus import solve
from shapes import Geometry
from verify import DEN, verify_candidates, number, checked_float, proxy_blocks, max_distance


def dot(x,y):
    return sum((a*b for a,b in zip(x,y,strict=True)), F(0))


def reduce_matrix(rows, width):
    """Exact Gauss-Jordan on the first width columns. Returns pivot indices."""
    data=[list(row) for row in rows]
    pivots=[]
    for j in range(width):
        r=len(pivots)
        i=next((i for i in range(r,len(data)) if data[i][j]),None)
        if i is None:
            continue
        data[i],data[r]=data[r],data[i]
        pivot=data[r][j]
        data[r]=[a/pivot for a in data[r]]
        for i in range(len(data)):
            if i==r or not data[i][j]:
                continue
            t=data[i][j]
            data[i]=[a-t*b for a,b in zip(data[i],data[r])]
        pivots.append(j)
    return data,pivots


def information_inverse(x,counts):
    """Return exact inverse information and leverage of every direction."""
    r=len(x[0])
    total=sum(counts)
    matrix=[]
    for i in range(r):
        row=[sum(c*a[i]*a[j] for c,a in zip(counts,x))/total for j in range(r)]
        matrix.append(row+[F(i==j) for j in range(r)])
    data,pivots=reduce_matrix(matrix,r)
    if len(pivots)!=r:
        raise ArithmeticError("singular design")
    inverse=tuple(tuple(row[r:]) for row in data)
    leverages=tuple(dot(a,[dot(row,a) for row in inverse]) for a in x)
    if sum(c*h for c,h in zip(counts,leverages))!=r*total:
        raise ArithmeticError("invalid leverage trace")
    return inverse,leverages


def direction_counts(x):
    """Damped multiplicative D-optimal design, then exact finite verification.

    The resulting interval uses the achieved leverages, including if the
    iteration stops early. Exact optimality of the design is not required.
    """
    q,_=np.linalg.qr(np.asarray(x,dtype=float),mode="reduced")
    n,r=q.shape
    p=np.full(n,1/n)
    for _ in range(600):
        m=q.T@(p[:,None]*q)
        h=np.einsum('ij,ji->i',q,np.linalg.solve(m,q.T))
        if h.max()<=1.0001*r:
            break
        p=p*(.5+.5*h/r)
        p=p/p.sum()
    return tuple(1+round(float(z)*10**8) for z in p)


def choose(cumulative,rng):
    """All masses are integers. Repeated values represent zero weights."""
    return bisect_right(cumulative,rng.randrange(cumulative[-1]))


def check_inputs(X,Z,Q,A,b,sigma,L,G,*,N=None):
    def geometry(vals):
        data=np.asarray(vals,dtype=object)
        return np.array([checked_float(v) for v in data.flat],dtype=float).reshape(data.shape)
    X,Z,Q=map(geometry,(X,Z,Q))
    sigma,L=map(checked_float,(sigma,L))
    dims=(2,3) if isinstance(G,(tuple,list)) else (1,2)
    if Z.ndim not in dims or not Z.size or X.ndim!=2 or Q.ndim!=2 or len(Z)!=len(X) or len(Q)<2:
        raise ValueError("use source and proxy arrays plus at least two queries")
    if (not isinstance(b,(int,np.integer)) or isinstance(b,bool) or not 1<=b<=(len(X) if N is None else N)
        or not all(np.isfinite(v).all() for v in [X,Z,Q,sigma,L]) or min(sigma,L)<=0):
        raise ValueError("invalid budget, bounds or observations")
    if not len(X) or not X.shape[1] or X.shape[1]!=Q.shape[1] or len(set(map(tuple,Q)))!=len(Q):
        raise ValueError("use a common positive source dimension and distinct queries")
    proxy_blocks(Z,G)
    rows=tuple(tuple(map(number,row)) for row in A)
    if not rows or any(len(a)!=len(Q) or not any(a) or sum(a)!=0 for a in rows):
        raise ValueError("nonempty list of nonzero contrasts with exact zero sums required")
    return X,Z,Q,rows


def certify_directions(X,Z,Q,A,b,sigma,L,G):
    for a in A:
        proposal=solve(X,Z,Q,a,b,sigma,L,G)
        yield verify_candidates(proposal,X,Z,Q,a,b,sigma,L,G)


@dataclass(frozen=True)
class Decisions:
    estimates: tuple
    radius_sq: tuple
    bias: tuple=()
    geometry: object=None

    def region(self):
        """Build the common polytope used to evaluate finite shape formulas."""
        if self.geometry is None:
            raise ValueError("use a simultaneous result with its design geometry")
        return self.geometry.region(self)

    def passes(self,thresholds):
        """Simultaneous strict lower inequalities. Equality never passes."""
        if len(thresholds)!=len(self.estimates):
            raise ValueError("one threshold per contrast required")
        bias=self.bias or (0,)*len(self.estimates)
        return tuple((gap:=u-number(t)-b)>0 and gap**2>r2
                     for u,t,r2,b in zip(self.estimates,thresholds,self.radius_sq,bias,strict=True))


@dataclass(frozen=True)
class Plan:
    design: object
    draws: tuple

    @property
    def indices(self):
        return tuple(sorted({i for _,i1,i2 in self.draws for i in (i1,i2)}))

    def evaluate(self,labels,gamma=F(1,10)):
        """Labels is a mapping from purchased index to its unique outcome.

        Coverage is over the entire one-round procedure, including draw().
        Do not redraw based on labels or condition on the selected indices.
        """
        d=self.design
        gamma=number(gamma)
        if not 0<gamma<F(1,2):
            raise ValueError("confidence parameter must be between 0 and 1/2")
        rhs=[F(0)]*d.rank
        for j,ip,im in self.draws:
            rise=number(labels[ip])-number(labels[im])
            den=d.denominators[j] if d.denominators else DEN
            scale=d.samplers[j][0][-1]*rise/(den*d.certificates[j].upper*(d.b//2))
            rhs=[v+scale*w for v,w in zip(rhs,d.directions[j])]
        beta=[dot(row,rhs) for row in d.inverse]
        estimates=tuple(c.upper*dot(x,beta) for c,x in zip(d.certificates,d.directions))
        if d.b==1:
            radius=tuple(c.upper**2*d.bound for c in d.certificates)
        else:
            radius=tuple(c.upper**2*h*d.bound/gamma for c,h in zip(d.certificates,d.leverages))
        return Decisions(estimates,radius,geometry=d.geometry)


@dataclass(frozen=True)
class Design:
    contrasts: tuple
    b: int
    certificates: tuple
    directions: tuple
    counts: tuple
    inverse: tuple
    leverages: tuple
    samplers: tuple
    bound: F
    geometry: Geometry
    denominators: tuple=()

    @property
    def rank(self):
        return len(self.inverse)

    def draw(self,rng=None):
        """Prepare all purchases before accessing any label."""
        rng=SystemRandom() if rng is None else rng
        direction_cdf=tuple(accumulate(self.counts))
        chosen=[]
        for _ in range(self.b//2):
            j=choose(direction_cdf,rng)
            plus,minus=self.samplers[j]
            if plus[-1]:
                chosen.append((j,choose(plus,rng),choose(minus,rng)))
        return Plan(self,tuple(chosen))


def prepare(X,Z,Q,A,b,sigma,L=1.,G=1.):
    """Optimize and verify a design using only pool geometry and the contrasts."""
    sigma,L=map(checked_float,(sigma,L))
    X,Z,Q,A=check_inputs(X,Z,Q,A,b,sigma,L,G)
    b=int(b)
    certs=tuple(certify_directions(X,Z,Q,A,b,sigma,L,G))
    # Pivot columns give exact coordinates on the row span, not necessarily
    # orthonormal. The prediction and leverage are invariant to this choice.
    pivots=reduce_matrix(A,len(Q))[1]
    x=tuple(tuple(a[j]/c.upper for j in pivots) for a,c in zip(A,certs))
    counts=direction_counts(x)
    inv,leverage=information_inverse(x,counts)
    Xf=[tuple(map(number,row)) for row in X]
    blocks=proxy_blocks(Z,G)
    L,sigma=map(number,(L,sigma))
    def osc(i,j):
        return (L*max_distance(Xf[i],Xf[j])+
                sum(g*max_distance(col[i],col[j]) for g,col in blocks))
    samplers=[]
    bound=F(0)
    for prob,c,h in zip(counts,certs,leverage):
        w=c.integer_weights
        plus=tuple(accumulate(max(u,0) for u in w))
        minus=tuple(accumulate(max(-u,0) for u in w))
        if plus[-1]!=minus[-1]:
            raise ArithmeticError("intercept would not cancel")
        samplers.append((plus,minus))
        if b==1:
            continue
        # Conditional-on-Y mean square and within-pair second moment bounds.
        pair=sum((-u*v*(osc(i,j)**2+2*sigma**2)
                  for i,u in enumerate(w) if u>0 for j,v in enumerate(w) if v<0),F(0))/DEN**2
        bound+=F(prob,sum(counts))*(c.bias**2+c.squared_noise+h*pair/(b//2))/c.upper**2
    if b==1:
        diameter=L*max(max(v)-min(v) for v in zip(*Xf))
        diameter+=sum(g*max(max(v)-min(v) for v in zip(*col)) for g,col in blocks)
        bound=max(F(1),diameter/(2*sigma))**2
    return Design(A,b,certs,x,counts,inv,leverage,tuple(samplers),bound,Geometry.build(A,Q,L))


@dataclass(frozen=True)
class FixedClaim:
    indices: tuple
    certificates: tuple
    geometry: Geometry

    def simultaneous(self,labels,gamma=F(1,10)):
        """Conditional-on-subset bounds for all rows, allowing later choices.

        The radius is bias plus sqrt(radius_sq).  The reported error rate
        applies to this method alone. Use separate error budgets if combining
        it with the one-round estimator or the prespecified conjunction test.
        """
        gamma=number(gamma)
        if not 0<gamma<1:
            raise ValueError("invalid confidence parameter")
        y=tuple(number(labels[i]) for i in self.indices)
        weights=[tuple(F(v,DEN) for v in c.integer_weights) for c in self.certificates]
        rank=len(reduce_matrix(weights,len(y))[1])
        return Decisions(tuple(dot(w,y) for w in weights),
                         tuple(rank*c.squared_noise/gamma for c in self.certificates),
                         tuple(c.bias for c in self.certificates),self.geometry)

    def report(self,labels,thresholds,alpha=F(1,10)):
        """Intersection-union test for ONE prespecified conjunction."""
        alpha=number(alpha)
        if not 0<alpha<1 or len(thresholds)!=len(self.certificates):
            raise ValueError("invalid size or threshold count")
        y=tuple(number(labels[i]) for i in self.indices)
        for c,t in zip(self.certificates,thresholds):
            gap=dot(c.integer_weights,y)/DEN-c.bias-number(t)
            if gap<=0 or gap**2<=c.squared_noise*(1-alpha)/alpha:
                return False
        return True


def fixed_claim(X,Z,Q,A,indices,sigma,L=1.,G=1.):
    """Prepare one claim using a subset chosen without labels. No redraws."""
    indices=tuple(indices)
    if (not indices or len(set(indices))!=len(indices)
        or any(not isinstance(i,(int,np.integer)) or isinstance(i,bool) or i<0 or i>=len(X)
               for i in indices)):
        raise ValueError("indices must be distinct rows in the given pool")
    sigma,L=map(checked_float,(sigma,L))
    X,Z,Q,A=check_inputs(X,Z,Q,A,len(indices),sigma,L,G)
    sub=list(indices)
    certs=tuple(certify_directions(X[sub],Z[sub],Q,A,len(sub),sigma,L,G))
    return FixedClaim(indices,certs,Geometry.build(A,Q,L))
