"""Finite labels for strict shape tests with or without feedback (Theorem 7).

Only a callback for a purchased index is given to the rule. Planning, sorting
and matching do not request labels. Every vote uses fresh positions. All
thresholds, bias checks, caps and votes use exact input values. This method
requires errors independent given the full archive. Its power guarantee is
conditional on the indicated number of reserved pairs and a sufficient cap.
"""
from dataclasses import dataclass
from bisect import bisect_left
from fractions import Fraction as F
from numbers import Integral
from verify import number


def integer(x):
    if not isinstance(x,Integral) or isinstance(x,bool):
        raise ValueError("integer expected")
    return int(x)


def ceiling(x):
    return -(-x.numerator//x.denominator)


def levels(base,x):
    """Smallest nonnegative h such that base**h >= x for exact x."""
    x=number(x)
    if x<=1:
        return 0
    if base==2:
        h=x.numerator.bit_length()-x.denominator.bit_length()
        return h+int(2**h<x)
    h,y=0,1
    while y<x:
        h+=1
        y*=base
    return h


def check_table(m,allowed):
    m=integer(m)
    table=frozenset((integer(s),integer(j)) for s,j in allowed)
    if m<3 or not table or any(abs(e)!=1 or not 0<=j<=m-2 for e,j in table):
        raise ValueError("at least 3 sites and a nonempty set of (first sign, turn count)")
    return table


def depth(m,allowed):
    """R_A, based on changes two counts apart, not consecutive counts."""
    t=check_table(m,allowed)
    J=m-2
    return 1+max((min(j,J-2-j) for e in (-1,1) for j in range(J-1)
                  if ((e,j) in t)!=((e,j+2) in t)),default=0)


def pattern(signs):
    """Return None on a tie, otherwise the starting sign and turn count."""
    if len(signs)<2 or any(integer(v) not in (-1,0,1) for v in signs):
        raise ValueError("supply at least two signs")
    if not all(signs):
        return None
    return signs[0],sum(a!=b for a,b in zip(signs,signs[1:]))


def completion(J,R,first,last,zeros,ones,table):
    """Check the entire set of possible completions in O(m) time.

    A short list prescribes its exact set. A full list only gives witnesses.
    Return relations to validate, or None to abstain. The two end signs and
    strictness of all increments will be checked separately.
    """
    zero,one=map(set,(zeros,ones))
    all_pos=set(range(J))
    if (first not in (-1,1) or last not in (-1,1) or zero&one or
            max(len(zero),len(one))>R or not (zero|one)<=all_pos):
        return None
    if len(zero)<R:
        if len(one)<R and zero|one!=all_pos:
            return None
        one=all_pos-zero
    elif len(one)<R:
        zero=all_pos-one
    feasible=[j for j in range(len(one),J-len(zero)+1) if first*(-1)**j==last]
    if not feasible or any((first,j) not in table for j in feasible):
        return None
    return tuple((i,int(i in one)) for i in sorted(zero|one))


@dataclass(frozen=True)
class Caps:
    R: int
    group: int
    gamma: F
    hm: int
    hr: int
    h0: int
    endpoint: int
    batch: int
    walk: int
    total: int
    needs: tuple     # reserved pairs per edge (one round, feedback)
    budgets: tuple   # sufficient label caps in the same order


def caps(m,allowed,rho,sigma,gamma=F(1,10)):
    """Explicit conservative constants from Appendix C.6."""
    m=integer(m)
    R=depth(m,allowed)
    rho,sigma,gamma=map(number,(rho,sigma,gamma))
    if rho<=0 or sigma<=0 or not 0<gamma<=F(1,4):
        raise ValueError("positive margin and noise scale, 0 < gamma <= 1/4")
    group=ceiling(1024*sigma**2/(9*rho**2))
    hm=levels(3,64*m/gamma)
    hr=levels(3,64*R/gamma)
    h0=levels(3,4/gamma)
    endpoint=6*levels(2,64/gamma)
    batch=6*levels(2,16*m/gamma)
    walk=6*(hm+levels(2,64*m/gamma))
    H=2*R*hm+2*(m-2)*hr+(2*m+2)*h0
    total=6*(H+levels(2,8/gamma))
    needs=(batch*group,(endpoint+8*walk)*group)
    budgets=(2*group*(m-1)*batch,2*group*(2*endpoint+2*total))
    return Caps(R,group,gamma,hm,hr,h0,endpoint,batch,walk,total,needs,budgets)


def matching(left,right,width):
    """Maximum cardinality for an interval of allowable proxy differences."""
    left=sorted(left)
    right=sorted(right)
    i=j=0
    while i<len(left) and j<len(right):
        x,u=left[i]
        z,v=right[j]
        if x<z-width:
            i+=1
        elif z<x-width:
            j+=1
        else:
            yield u,v
            i+=1
            j+=1


@dataclass(frozen=True)
class Outcome:
    """trials counts completed search and verification walk steps only.

    The endpoint and batch majorities do not use walks. A label cap can
    interrupt a two-edge step. Use indices for the full purchase record.
    """
    report: bool
    status: str
    indices: tuple
    edges_used: tuple
    trials: int


class Abstain(Exception):
    pass


@dataclass(frozen=True)
class Study:
    grid: tuple
    rho: F
    table: frozenset
    pairs: tuple
    caps: Caps

    def ready(self,feedback):
        need=self.caps.needs[int(feedback)]
        return all(len(p)>=need for p in self.pairs)

    def decide(self,fetch,*,feedback,budget=None):
        """One invocation is a test. The cap is set before the first label.

        This example uses the full reservation criterion for power. Smaller
        caps remain valid for size. Supply fetch(i) returning exactly one
        label at pool position i. Do not retry after observing the result.
        """
        if type(feedback) is not bool:
            raise ValueError("choose a Boolean feedback mode")
        c=self.caps
        budget=c.budgets[int(feedback)] if budget is None else integer(budget)
        if budget<0:
            raise ValueError("nonnegative label cap required")
        spent=[]
        used=[0]*len(self.pairs)
        steps=0
        J=len(self.grid)-2
        def end(status):
            return Outcome(status=="reported",status,tuple(spent),tuple(used),steps)
        if not self.ready(feedback):
            return end("insufficient matching")
        if not feedback and budget<c.budgets[0]:
            return end("budget")

        def vote(i):
            if len(spent)+2*c.group>budget:
                raise Abstain("budget")
            j=used[i]
            group=self.pairs[i][j:j+c.group]
            if len(group)!=c.group:
                raise ArithmeticError("pair reservation violated")
            total=F()
            for left,right in group:
                spent.extend((left,right))
                low=number(fetch(left))
                high=number(fetch(right))
                total+=high-low
            used[i]+=len(group)
            return int(2*total>self.rho*c.group)-int(-2*total>self.rho*c.group)

        def majority(i,n):
            values=[vote(i) for _ in range(n)]
            return int(2*values.count(1)>n)-int(2*values.count(-1)>n)

        def walk(check,verify=False):
            nonlocal steps
            height=0
            for _ in range(c.walk):
                if steps>=c.total:
                    raise Abstain("global walk cap")
                height+=1 if check() else -1
                steps+=1
                if height>=(c.h0 if verify else c.hm):
                    return True
                if not verify and height<=-c.hr:
                    return False
            raise Abstain("individual walk cap")

        def ask_pair(i,v):
            a,b=vote(i),vote(i+1)
            return bool(a and b and int(a!=b)==v)

        try:
            if not feedback:
                # No short circuits. All outcomes have fixed positions.
                signs=[majority(i,c.batch) for i in range(J+1)]
                return end("reported" if pattern(signs) in self.table else "no certificate")
            first,last=majority(0,c.endpoint),majority(J,c.endpoint)
            if not first or not last:
                return end("endpoint")
            lists=([],[])
            for v in (0,1):
                for i in range(J):
                    if walk(lambda:ask_pair(i,v)):
                        lists[v].append(i)
                    if len(lists[v])>=c.R:
                        break
            check=completion(J,c.R,first,last,*lists,self.table)
            if check is None:
                return end("no certificate")
            # Verification uses disjoint fresh pairs from the same archive.
            for i,s in ((0,first),(J,last)):
                walk(lambda:vote(i)==s,True)
            for i in range(J+1):
                walk(lambda:vote(i)!=0,True)
            for i,v in check:
                walk(lambda:ask_pair(i,v),True)
            return end("reported")
        except Abstain as stopped:
            return end(str(stopped))


def prepare(X,Z,grid,allowed,rho,sigma,L=1,G=1,*,gamma=F(1,10),stride=1):
    """Reserve disjoint pairs for all increments at sustained query levels.

    Pass stride=d on a time series with d overlapping lags. For a pool,
    only independence given all histories is needed for conditional size.
    """
    s=tuple(map(number,grid))
    rho,L,G=map(number,(rho,L,G))
    stride=integer(stride)
    m=len(s)
    table=check_table(m,allowed)
    c=caps(m,table,rho,sigma,gamma)
    if (not len(X) or len(X)!=len(Z) or stride<1 or L<=0 or G<=0 or
        min(s)<-1 or max(s)>1):
        raise ValueError("source, proxy, grid or slope bound invalid")
    radius=rho/(32*L)
    width=rho/(16*G)
    if any(v-u<=2*radius for u,v in zip(s,s[1:])):
        raise ValueError("strictly increasing grid with disjoint source balls required")
    d=len(X[0])
    if d<1:
        raise ValueError("nonempty source vectors required")
    groups=[([],[]) for _ in range(m-1)]
    for row in range(0,len(X),stride):
        x=tuple(map(number,X[row]))
        z=number(Z[row])
        if len(x)!=d or max(map(abs,x))>1:
            raise ValueError("source outside the common cube")
        i=bisect_left(s,x[0]-radius)
        if i>=m or max(abs(v-s[i]) for v in x)>radius:
            continue
        side=(i+row//stride)%2
        edge=i-side
        if 0<=edge<m-1:
            groups[edge][side].append((z,row))
    pairs=tuple(tuple(matching(left,right,width)) for left,right in groups)
    return Study(s,rho,table,pairs,c)

def demo(m=17):
    """A fixed archive to exercise both algorithms, not a power experiment."""
    rho=F(1,m-1)
    sigma=rho/64
    grid=tuple(-1+2*i*rho for i in range(m))
    table={(-1,1)}
    c=caps(m,table,rho,sigma)
    count=c.needs[1]
    x=[(s,) for s in grid for _ in range(2*count)]
    # Every comparison uses equal proxy values. The fitted intercept is huge.
    study=prepare(x,[0]*len(x),grid,table,rho,sigma)
    print("grid",m,"available",len(x),"R",c.R)
    for mode in (False,True):
        order=[]
        def get(i):
            order.append(i)
            return 10**30+abs(x[i][0])/2
        out=study.decide(get,feedback=mode)
        if (not out.report or len(set(order))!=len(order) or tuple(order)!=out.indices or
            len(order)>c.budgets[int(mode)]):
            raise ArithmeticError("test failed")
        print("feedback",mode,"purchases",len(order),"cap",c.budgets[int(mode)],out.status)


if __name__=="__main__":
    demo()
