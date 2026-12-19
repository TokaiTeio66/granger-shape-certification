"""Independent rational post-check for the Lipschitz finite examples.
Floating-point conic iterates are candidates only. All inequalities used to
enclose the exact modulus below are evaluated with integers or Fractions.
"""
from fractions import Fraction as F
from math import isqrt
from typing import NamedTuple
from numbers import Integral, Rational

DEN = 10**12


def number(x):
    """Exact arithmetic on labels, thresholds and contrast coefficients."""
    if isinstance(x,bool):
        raise TypeError("Boolean values are not measurements")
    if isinstance(x,Integral):
        return F(int(x))
    if isinstance(x,Rational):
        return F(int(x.numerator),int(x.denominator))
    # Python and NumPy floats, or Decimal. Keep every bit present at entry.
    ratio=getattr(x,"as_integer_ratio",None)
    if ratio is None:
        raise TypeError("use finite integers, fractions, decimals or binary floating-point values")
    try:
        n,d=ratio()
        return F(int(n),int(d))
    except (ValueError,OverflowError,ZeroDivisionError) as exc:
        raise ValueError("a finite real value is required") from exc


def checked_float(x):
    """Geometry and bounds must be represented exactly in binary64."""
    value=number(x)
    approx=float(value)
    if F(approx)!=value:
        raise ValueError("geometry or bound loses precision in binary64; rescale explicitly")
    return approx


def proxy_point(z):
    """Use the maximum norm for vector proxies, absolute distance for scalars."""
    if isinstance(z,(str,bytes)):
        raise TypeError("a proxy must be a number or a numeric vector")
    try:
        it=iter(z)
    except TypeError:
        return (number(z),)
    values=tuple(map(number,it))
    if not values:
        raise ValueError("empty proxy dimension")
    return values


def max_distance(x,y):
    return max(abs(a-b) for a,b in zip(x,y,strict=True))


def proxy_blocks(Z,G):
    """Return independent Lipschitz domains, with exact observations per block.

    Scalar G gives one possibly vector-valued domain. A tuple/list gives
    separate additive terms in the corresponding scalar or vector columns.
    """
    if isinstance(G,(tuple,list)):
        if not G:
            raise ValueError("at least one proxy bound required")
        rows=tuple(tuple(proxy_point(z) for z in row) for row in Z)
        if any(len(row)!=len(G) for row in rows):
            raise ValueError("one proxy bound for each additive component required")
        columns=tuple(zip(*rows,strict=True))
        bounds=G
    else:
        columns=(tuple(proxy_point(z) for z in Z),)
        bounds=(G,)
    blocks=[]
    for g,column in zip(bounds,columns,strict=True):
        cost=F(checked_float(g))
        if cost<=0 or not column or any(len(z)!=len(column[0]) for z in column):
            raise ValueError("invalid proxy bound or coordinate dimension")
        blocks.append((cost,column))
    return tuple(blocks)


def measure(masses,n):
    if masses is None:
        return (F(1),)*n
    pi=tuple(map(number,masses))
    if len(pi)!=n or any(p<=0 for p in pi) or sum(pi,F()).denominator!=1:
        raise ValueError("positive masses summing to an exact integer required")
    return pi


def weighted_top_sq(values,masses,b):
    """Greedy primal mask on the largest squares, allowing fractional mass."""
    remaining=F(b)
    square=F()
    for val,p in sorted(zip(map(abs,values),masses,strict=True),reverse=True):
        take=min(p,remaining)
        square+=take*val*val
        remaining-=take
        if not remaining:
            return square
    raise ValueError("budget exceeds the total measure")


def weighted_dual_sq(values,masses,b):
    """Exact dual with aggregate signed weights, one per support point.

    For 0<=s_j<=pi_j and sum s_j<=b, Cauchy-Schwarz gives the squared
    upper bound sum w_j^2/s_j. Allocate s proportional to |w|, saturating
    the largest |w|/pi first. Equality is witnessed by w_j/s_j scaled to
    signal norm one. Terms with w=s=0 contribute zero.
    """
    x=sorted(((F(abs(v))/p, F(abs(v)),p) for v,p in zip(values,masses,strict=True)),
             reverse=True)
    tail=sum(v for _,v,_ in x)
    k=F(b)
    sq=F()
    for rate,v,p in x:
        if tail==0:
            return sq
        if k*rate<=tail:
            return sq+tail**2/k
        # k*rate>tail>=v implies k>p.
        sq+=v*v/p
        tail-=v
        k-=p
    return sq


def ceil_fraction(q):
    return -(-q.numerator//q.denominator)


def isqrt_up(n):
    if n < 0:
        raise ValueError("negative radicand")
    return isqrt(n) + int(isqrt(n)**2 != n)


def dual_up(w, b):
    """Upper integer enclosure of the b-support norm, inputs integers."""
    x = sorted(map(abs,w),reverse=True)
    tail = sum(x)
    sq = 0
    for j in range(b):
        k = b-j
        if k*x[j] <= tail:
            return isqrt_up(sq+(tail*tail+k-1)//k)
        tail -= x[j]
        sq += x[j]**2
    raise AssertionError("invalid norm split")


def rounded(values):
    return [int(round(float(x)*DEN)) for x in values]


class Certificate(NamedTuple):
    lower: F
    upper: F
    bias: F
    integer_weights: tuple
    squared_noise: F


def verify_candidates(sol, X, Z, Q, a, b, sigma, L=1., G=1., *, masses=None):
    """Use exact binary values for the floating-point input geometry."""
    L=F(checked_float(L))
    blocks=proxy_blocks(Z,G)
    if L<=0 or len(sol.flow)!=len(sol.edges):
        raise ValueError("positive bounds and aligned transport candidates required")
    nodes = [tuple(F(float(x)) for x in row) for row in sol.nodes]
    levels = [proxy_point(x) for x in sol.levels]
    pi=measure(masses,len(X))
    a = [number(x) for x in a]
    sigma = F(checked_float(sigma))
    if (sum(a)!=0 or sigma<=0 or not isinstance(b,Integral) or isinstance(b,bool)
            or not 1<=b<=sum(pi) or len(a)<2):
        raise ValueError("invalid certificate data")
    b=int(b)
    # Reject negative offsets, even if they retrieve the right vertex from
    # a Python list. The dual balance check uses one combined vertex array.
    def valid(i,limit):
        return isinstance(i,Integral) and not isinstance(i,bool) and 0<=i<limit
    # Reconstruct the exact, ordered block boundaries from the inputs, not
    # from the solver. Equal numerical coordinates in two different blocks
    # refer to unrelated function values.
    verts=[]
    groups=[]
    owners=[]
    expected=[[] for _ in X]
    for k,(bound,col) in enumerate(blocks):
        start=len(verts)
        axis=sorted(set(col))
        lookup={z:i+start for i,z in enumerate(axis)}
        verts.extend(axis)
        owners.extend([k]*len(axis))
        groups.append((bound,start,len(verts)))
        for row,z in zip(expected,col,strict=True):
            row.append(lookup[z])
    if levels!=verts:
        raise ValueError("invalid proxy block structure")
    try:
        iz=[(j,) if len(blocks)==1 else tuple(j) for j in sol.iz]
    except TypeError as exc:
        raise ValueError("invalid proxy vertex map") from exc
    if (not levels or not nodes or not nodes[0] or len(set(nodes))!=len(nodes)
            or any(len(v)!=len(nodes[0]) for v in nodes)
            or not all(valid(i,len(nodes)) for i in sol.ix)
            or not all(valid(i,len(nodes)) for i in sol.iq)
            or not all(valid(i,len(levels)) for row in iz for i in row)
            or len(set(map(int,sol.iq)))!=len(sol.iq)):
        raise ValueError("invalid source or proxy vertex map")
    if not (len(sol.ix)==len(X)==len(sol.iz)==len(Z)==len(sol.weights)
            and len(sol.iq)==len(a)==len(Q) and len(sol.f)==len(nodes)
            and len(sol.g)==len(levels)
            and all(nodes[i]==tuple(number(v) for v in row) for i,row in zip(sol.ix,X))
            and all(nodes[i]==tuple(number(v) for v in row) for i,row in zip(sol.iq,Q))
            and all(tuple(ref)==row for ref,row in zip(expected,iz))):
        raise ValueError("candidate does not encode this input")
    nf = len(nodes)
    f,g = rounded(sol.f),rounded(sol.g)
    # Use all pairs, even when the solver used a sparse subgraph.
    scale = F(DEN)
    for i,u in enumerate(nodes):
        for j in range(i):
            dist = max(abs(x-y) for x,y in zip(u,nodes[j]))
            scale = max(scale, abs(f[i]-f[j])/(L*dist))
    for bound,start,end in groups:
        for i in range(start+1,end):
            # In one dimension the sorted path is exact. Otherwise check all pairs.
            for j in ([i-1] if len(levels[i])==1 else range(start,i)):
                scale=max(scale,abs(g[i]-g[j])/(bound*max_distance(levels[i],levels[j])))
    values = [f[i]+sum(g[j] for j in row) for i,row in zip(sol.ix,iz)]
    ss = ceil_fraction(weighted_top_sq(values,pi,b))
    scale = max(scale, isqrt_up(ss)/sigma)
    lo = abs(sum(c*f[i] for c,i in zip(a,sol.iq)))/scale
    # Upper bound by any zero-sum weights and any balanced transport.
    w = rounded(sol.weights)
    w[0] -= sum(w)
    rem = [F(0)]*(nf+len(levels))
    for i,c in zip(sol.iq,a):
        rem[i] += c*DEN
    for i,row,h in zip(sol.ix,iz,w):
        rem[int(i)] -= h
        for j in row:
            rem[nf+int(j)] -= h
    cost = F(0)
    for (i,j,_),h in zip(sol.edges,rounded(sol.flow)):
        if not valid(i,len(rem)) or not valid(j,len(rem)) or (i<nf)!=(j<nf):
            raise ValueError("invalid edge")
        i,j=int(i),int(j)
        if i<nf:
            cost+=abs(h)*L*max_distance(nodes[i],nodes[j])
        else:
            if owners[i-nf]!=owners[j-nf]:
                raise ValueError("transport edge crosses additive components")
            cost+=abs(h)*groups[owners[i-nf]][0]*max_distance(levels[i-nf],levels[j-nf])
        rem[i] -= h
        rem[j] += h
    # Balance every residual to an anchor on its own axis.
    if not sum(rem[:nf])==sum(rem[nf:])==0:
        raise ArithmeticError("unbalanced residual")
    for i,u in enumerate(nodes):
        cost += L*abs(rem[i])*max(abs(x-y) for x,y in zip(u,nodes[0]))
    for bound,start,end in groups:
        if sum(rem[nf+start:nf+end]):
            raise ArithmeticError("unbalanced component residual")
        for j in range(start,end):
            cost += bound*abs(rem[nf+j])*max_distance(levels[j],levels[start])
    norm=(dual_up(w,b) if masses is None else isqrt_up(ceil_fraction(weighted_dual_sq(w,pi,b))))
    hi = (cost+sigma*norm)/DEN
    if not F(0)<=lo<=hi:
        raise ArithmeticError("empty enclosure")
    return Certificate(lo,hi,cost/DEN,tuple(w),sigma**2*sum(x*x/p for x,p in zip(w,pi))/DEN**2)


def certify(sol,X,Z,Q,a,b,sigma,L=1.,G=1.,*,masses=None):
    result=verify_candidates(sol,X,Z,Q,a,b,sigma,L,G,masses=masses)
    return result.lower,result.upper
