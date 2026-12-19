"""One-round contrast design by the largest-b modulus.

solve accepts source and proxy arrays, an array of distinct source queries
and one zero-sum contrast. Use masses to specify a finite reference measure
instead of a realized pool. Distances use the maximum norm on each space.
"""
from dataclasses import dataclass
from itertools import product
from math import prod
import numpy as np
import scipy.sparse as sp
import clarabel as cl
from verify import measure, checked_float, proxy_blocks, number


@dataclass
class Result:
    omega: float
    weights: np.ndarray
    f: np.ndarray
    g: np.ndarray
    nodes: np.ndarray
    levels: np.ndarray
    ix: np.ndarray
    iz: np.ndarray
    iq: np.ndarray
    edges: list
    flow: np.ndarray
    status: str


def source_edges(x):
    """On a full equal-mesh Cartesian product, king moves realize d_infty."""
    axes = [np.unique(col) for col in x.T]
    # Binary64 subtraction can hide a short or a long step on a nearly
    # regular grid. Test equality exactly on the supplied binary values.
    mesh = [number(y)-number(z) for col in axes for z,y in zip(col,col[1:])]
    if (mesh and len(x)==prod(len(v) for v in axes)
            and all(u==mesh[0] for u in mesh) and x.shape[1]<=4):
        # x is unique, lexicographically sorted by np.unique in solve().
        ix=list(product(*(range(len(v)) for v in axes)))
        rank={s:i for i,s in enumerate(ix)}
        edges=[]
        for i, loc in enumerate(ix):
            for step in product((-1,0,1),repeat=x.shape[1]):
                j=rank.get(tuple(v+ds for v,ds in zip(loc,step)))
                if j is not None and i<j:
                    edges.append((i,j,float(mesh[0])))
        return edges
    return [(i, j, float(np.max(abs(x[i]-x[j]))))
            for i in range(len(x)) for j in range(i+1, len(x))]


def solve(X, Z, Q, a, b, sigma, L=1., G=1., *, masses=None):
    X, Q = (np.array(v, dtype=float) for v in (X, Q))
    Z=np.asarray(Z,dtype=float)
    a=np.asarray(a,dtype=float).reshape(-1)
    dims=(2,3) if isinstance(G,(tuple,list)) else (1,2)
    if Z.ndim not in dims or not Z.size:
        raise ValueError("use scalar or vector observations per proxy component")
    blocks=proxy_blocks(Z,G)
    n=len(Z)
    pi=measure(masses,n)
    sigma,L=map(checked_float,(sigma,L))
    if X.ndim != 2 or Q.ndim != 2 or len(X) != n or X.shape[1] != Q.shape[1]:
        raise ValueError("use N by d histories and m by d queries")
    if X.shape[1]<1 or len(Q)<2 or len(a) != len(Q) or abs(a.sum()) > 1.e-11 or len(np.unique(Q,axis=0)) < len(Q):
        raise ValueError("provide unique queries and a zero-sum contrast")
    if (not np.all(np.isfinite([sigma,L])) or min(sigma,L)<=0
           or isinstance(b,bool) or not isinstance(b,(int,np.integer)) or not 1<=b<=sum(pi)):
        raise ValueError("invalid cap, scales or noise")
    if not all(np.isfinite(v).all() for v in [X,Z,Q,a]):
        raise ValueError("finite data required")
    a = a.copy()
    a[-1] = -a[:-1].sum()
    nodes, ind = np.unique(np.vstack([X,Q]), axis=0, return_inverse=True)
    ix, iq = ind[:n], ind[n:]
    nx=len(nodes)
    edges=[(i,j,L*d) for i,j,d in source_edges(nodes)]
    # Within each additive block, keep a local grid and a separate anchor.
    axes=[]
    indices=[]
    anchors=[]
    nz=0
    for bound,column in blocks:
        levels,loc=np.unique(np.asarray(column,dtype=float),axis=0,return_inverse=True)
        shift=nx+nz
        axes.append(levels)
        indices.append(nz+loc.reshape(-1))
        anchors.append(shift)
        if levels.shape[1]==1:
            edges += [(shift+i,shift+i+1,float(bound)*float(levels[i+1,0]-levels[i,0]))
                      for i in range(len(levels)-1)]
        else:
            edges += [(shift+i,shift+j,float(bound)*d) for i,j,d in source_edges(levels)]
        nz+=len(levels)
    levels=np.concatenate(axes,axis=0)
    if levels.shape[1]==1:
        levels=levels[:,0]
    iz=indices[0] if len(indices)==1 else np.column_stack(indices)
    # f absorbs the intercept. Every g_l at its first knot is zero.
    # Use v_i >= 0, t>=0, mu_i^2<=v_i+t and sum pi_i v_i + b*t<=sigma^2.
    u=nx+nz
    t=u+n
    size=t+1
    rhs, rows, cols, vals = [], [], [], []
    def add(bound, items):
        for c, val in items:
            rows.append(len(rhs)); cols.append(c); vals.append(float(val))
        rhs.append(float(bound))
    for vertex in anchors:
        add(0, [(vertex,1)])
    for i,j,d in edges:
        add(d, [(i,1),(j,-1)])
        add(d, [(j,1),(i,-1)])
    for j in range(u,t+1):
        add(0, [(j,-1)])
    add(sigma*sigma, [(u+i,float(p)) for i,p in enumerate(pi)]+[(t,b)])
    offset = len(rhs)
    count=len(anchors)
    cones = [cl.ZeroConeT(count), cl.NonnegativeConeT(offset-count)]
    # (s + v/s, s - v/s, 2 mu) in Q3 <=> mu^2 <= v.
    scale = sigma / np.sqrt(b)
    for i in range(n):
        add(scale, [(t,-1/scale),(u+i,-1/scale)])
        add(scale, [(t,1/scale),(u+i,1/scale)])
        add(0, [(ix[i],-2)]+[(nx+col[i],-2) for col in indices])
        cones.append(cl.SecondOrderConeT(3))
    mat = sp.csc_matrix((vals,(rows,cols)), shape=(len(rhs),size))
    q = np.zeros(size)
    q[iq] = -a
    settings = cl.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.max_iter = 300
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1.e-10
    sol = cl.DefaultSolver(sp.csc_matrix((size,size)),q,mat,np.array(rhs),cones,settings).solve()
    status = str(sol.status)
    if status not in {'Solved','AlmostSolved'}:
        raise ArithmeticError(status)
    x, z = np.array(sol.x), np.array(sol.z)
    flow = z[count:count+2*len(edges)].reshape(-1,2)
    w = -2*z[offset+2::3]
    w[np.argmax(abs(w))] -= w.sum()
    return Result(float(a@x[iq]),w,x[:nx],x[nx:u],nodes,levels,ix,iz,iq,
                  edges, flow[:,0]-flow[:,1],status)


def sample(w, b, rng):
    """Select rows before seeing labels. Returned weights combine duplicates."""
    w = np.asarray(w, dtype=float)
    if (w.ndim!=1 or not np.all(np.isfinite(w)) or not isinstance(b,(int,np.integer))
           or not 2<=b<=len(w) or abs(w.sum())>1.e-10*np.abs(w).sum()):
        raise ValueError("need at least two purchases and weights summing to zero")
    z = np.zeros(len(w))
    mass = abs(w).sum()/2
    if not np.isfinite(mass):
        raise ValueError('finite total variation required')
    if mass == 0:
        return z
    n = b//2
    for sign in (+1,-1):
        p = np.maximum(sign*w, 0)
        rows = rng.choice(len(p), n, p=p/p.sum(), replace=True)
        z += sign*mass/n*np.bincount(rows, minlength=len(p))
    return z
