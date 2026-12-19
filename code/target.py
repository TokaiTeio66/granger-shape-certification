"""A paid lag is a paid response. Fixed-pool inference for Appendix C.7.

Indices are candidate times starting at zero. Reading label t buys Y[t+1].
For lag l at this time buy index t-l. The plan is fixed before any reading.
All bounds are rational finite-sample bounds. The caller supplies a valid
uniform bound |psi[j]| <= envelope * decay**j for the stable causal inverse,
a domain for ALL proxy values (including the remote past), and the original
innovation standard-deviation bound. Only one scalar joint proxy is used.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt
from numbers import Integral

from faces import FacePlan,FaceStudy,FaceRegion,Piece,_closure,prepare_faces
from shape_margin import _dot
from verify import max_distance,number
from boundary import _positive_int


def _upper_root(t):
    """Rational upward approximation, at most 1e-18 above the root."""
    if t<0:
        raise ValueError("nonnegative square required")
    k=10**18
    j=isqrt(int(t*k*k))
    return F(j+(j*j<t*k*k),k)


def _inv(G):
    """Gauss-Jordan inverse. Return None exactly at singularity."""
    n=len(G)
    rows=[list(row)+[F(i==j) for j in range(n)] for i,row in enumerate(G)]
    for j in range(n):
        k=next((i for i in range(j,n) if rows[i][j]),None)
        if k is None:
            return None
        rows[k],rows[j]=rows[j],rows[k]
        pivot=rows[j][j]
        rows[j]=[v/pivot for v in rows[j]]
        for i in range(n):
            if i!=j and rows[i][j]:
                a=rows[i][j]
                rows[i]=[v-a*w for v,w in zip(rows[i],rows[j],strict=True)]
    inv=tuple(tuple(r[n:]) for r in rows)
    if any(_dot(a,b)!=int(i==j) for i,a in enumerate(inv)
               for j,b in enumerate(zip(*G,strict=True))):
        raise ArithmeticError("invalid inverse")
    return inv


def _remove(y,basis):
    """Orthogonal projection away from the stored, unnormalized columns."""
    v=list(y)
    for b in basis:
        z=_dot(v,b)/_dot(b,b)
        v=[x-z*q for x,q in zip(v,b,strict=True)]
    return tuple(v)


def _bins(X,Z,pairs,width,L,G):
    # Use the first observed proxy as each nonempty bin's representative.
    index={i:Z[i]//width for pair in pairs for i in pair}
    centers={}
    for i,h in index.items():
        centers.setdefault(h,Z[i])
    basis=[]
    for h in centers:
        d=tuple(F(int(index[i]==h)-int(index[j]==h)) for i,j in pairs)
        v=_remove(d,basis)
        if any(v):
            basis.append(v)
    bias2=F(0)
    for i,j in pairs:
        ci,cj=centers[index[i]],centers[index[j]]
        diff=abs(Z[i]-Z[j]) if ci==cj else abs(Z[i]-ci)+abs(Z[j]-cj)
        bias2+=(L*max_distance(X[i],X[j])+G*diff)**2
    if any(_dot(x,y) for i,x in enumerate(basis) for y in basis[:i]):
        raise ArithmeticError("bin basis is not orthogonal")
    return tuple(basis),bias2


@dataclass(frozen=True)
class ARInterval:
    estimate: tuple
    radii: tuple
    gram: tuple
    score_bounds: tuple


@dataclass(frozen=True)
class Answer:
    region: FaceRegion
    autoregression: ARInterval | None


@dataclass(frozen=True)
class TargetStudy:
    order: int
    rows: tuple
    pairs: tuple
    calibration_indices: tuple
    basis: tuple
    bias2: F
    linear2: F
    offdiag2: F
    diagonal: F
    purchase_cap: int
    faces: FaceStudy
    size: F

    def draw(self,rng=None):
        plan=self.faces.draw(rng)
        bought=set(self.calibration_indices)
        bought.update(self.rows[i]-l for i in plan.indices for l in range(self.order+1))
        if len(bought)>self.purchase_cap:
            raise ArithmeticError("purchase cap violation")
        return TargetPlan(self,plan,tuple(sorted(bought)))


@dataclass(frozen=True)
class TargetPlan:
    study: TargetStudy
    faces: FacePlan
    indices: tuple

    def _fit(self,y):
        study=self.study
        p=study.order
        columns=[_remove([y[i-l]-y[j-l] for i,j in study.pairs],study.basis)
                 for l in range(p+1)]
        H=columns[1:]
        G=tuple(tuple(_dot(h,v) for v in H) for h in H)
        inv=_inv(G)
        if inv is None:
            return None
        rhs=tuple(_dot(h,columns[0]) for h in H)
        estimate=tuple(_dot(row,rhs) for row in inv)
        # Half of size for fitting. Split its half between the diagonal
        # and the other centered noise terms, across all coordinates.
        q=study.size/(4*p)
        err=_upper_root((study.linear2+study.offdiag2)/q)+study.diagonal/q
        bound=tuple(_upper_root(study.bias2*G[i][i])+err for i in range(p))
        radii=tuple(_dot(map(abs,row),bound) for row in inv)
        return ARInterval(estimate,radii,G,bound)

    def evaluate(self,labels):
        """Return all-face region. Singular fits retain the entire polytope."""
        if (not isinstance(labels,Mapping) or set(labels)!=set(self.indices) or
                any(not isinstance(i,Integral) or isinstance(i,bool) for i in labels)):
            raise ValueError("one label for each purchased time, using integer keys")
        y={int(i):number(v) for i,v in labels.items()}
        st=self.study
        ar=self._fit(y)
        if ar is None:
            d=st.faces.distances
            return Answer(FaceRegion(d,tuple(Piece(M,_closure(d,M)) for M,_ in st.faces.indexed),
                                     st.size),None)
        history=[{i:y[st.rows[i]-l] for i in self.faces.indices} for l in range(1,st.order+1)]
        target={i:y[st.rows[i]]-_dot(ar.estimate,(h[i] for h in history))
                for i in self.faces.indices}
        reg=self.faces._region(target,tuple(zip(history,ar.radii,strict=True)))
        return Answer(FaceRegion(reg.distances,reg.pieces,st.size),ar)


def prepare_target(X,Z,Q,b,sigma,*,order,pairs,rows,take,proxy_range,
                   decay,envelope=1,L=1,G=1,size=F(1,10),bin_width=None,
                   max_faces=128,max_cuts=128):
    """Build an exogenous plan for a stable linear autoregression.

    pairs: disjoint (earlier,later) calibration times in the archive.
    rows: distinct candidate times for shape testing, possibly overlapping.
    take: maximum number of regression rows BEFORE adding their paid lags.
    b: total budget including calibration, main responses and all their lags.
    """
    p=_positive_int(order,"order")
    b=_positive_int(b,"b")
    take=_positive_int(take,"take")
    sigma,r,C,L,G,size=map(number,(sigma,decay,envelope,L,G,size))
    if not (0<r<1 and C>=1 and min(sigma,L,G)>0 and 0<size<1):
        raise ValueError("need stable inverse bounds, positive scales and level in (0,1)")
    X=tuple(tuple(map(number,x)) for x in X)
    Z=tuple(map(number,Z))
    Q=tuple(tuple(map(number,q)) for q in Q)
    n=len(X)
    lo,hi=map(number,proxy_range)
    if (not X or not X[0] or not Q or len(Z)!=n or b>n or
            any(not lo<=z<=hi for z in Z) or
            any(len(x)!=len(X[0]) or max(map(abs,x))>1 for x in (*X,*Q))):
        raise ValueError("check archive, budget and domain bounds")
    pairs=tuple((i,j) for i,j in pairs)
    rows=tuple(rows)
    times=tuple(i for pair in pairs for i in pair)
    if (not pairs or take>len(rows) or len(set(rows))!=len(rows) or
            any(isinstance(i,bool) or not isinstance(i,Integral) or not p<=i<n
                for i in (*rows,*times)) or len(set(times))!=len(times)
            or any(int(j)-int(i)<p+1 for i,j in pairs)):
        raise ValueError("need disjoint ordered pairs and eligible distinct shape rows")
    pairs=tuple((int(i),int(j)) for i,j in pairs)
    rows=tuple(map(int,rows))
    k=len(pairs)
    width=_upper_root(F(1,k)) if bin_width is None else number(bin_width)
    if width<=0:
        raise ValueError("positive bin width required")
    paid={int(i)-l for i in times for l in range(p+1)}
    potential=paid|{i-l for i in rows for l in range(p+1)}
    cap=min(len(potential),len(paid)+(p+1)*take)
    if cap>b:
        raise ValueError("purchase cap including paid lags exceeds b")
    directions,bias2=_bins(X,Z,pairs,width,L,G)
    S=C/(1-r)
    D0=2*L+G*(hi-lo)
    linear2=2*k*(sigma*S*D0)**2
    offdiag2=8*(k-len(directions))*sigma**4*S**2
    diagonal=sigma**2*(C*sum(r**(j-i-p) for i,j in pairs)+2*S*len(directions))
    faces=prepare_faces([X[i] for i in rows],[Z[i] for i in rows],Q,take,sigma,L=L,G=G,
                        size=size/2,max_faces=max_faces,max_cuts=max_cuts)
    return TargetStudy(p,rows,pairs,tuple(sorted(paid)),directions,bias2,linear2,offdiag2,
                       diagonal,cap,faces,size)


def example():
    x=[(1,),(0,),(-1,),(1,),(0,),(0,),(0,)]
    q=[(-1,),(0,),(1,)]
    study=prepare_target(x,[0]*7,q,6,F(1,4096),order=1,pairs=[(1,6)],rows=[1,2,3],
                         take=3,proxy_range=(-1,1),decay=F(1,2))
    return x,study.draw()


if __name__=="__main__":
    from shapes import turns
    x,plan=example()
    obs={}
    y=F(0)
    for index,row in enumerate(x):
        y=y/3+F(abs(row[0]),2)+F((-1)**index,4096)
        if index in plan.indices:
            obs[index]=y
    print("distinct paid indices",plan.indices)
    for s in (1,-1):
        ans=plan.evaluate({i:s*y for i,y in obs.items()})
        ar=ans.autoregression
        print("sign",s,"coefficient",round(float(ar.estimate[0]),6),
              "radius",round(float(ar.radii[0]),6))
        for inverted in (False,True):
            print("peak" if inverted else "U",
                  ans.region.report(turns((-1,0,1),inverted=inverted)))
