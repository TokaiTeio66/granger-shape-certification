"""Check all column orders of a narrow-grid example independently."""
import sys,itertools,math
sys.path.insert(0,sys.argv[1])
from rates import price
s=2.**-40
A=2**33
x=[[-.5+s],[.5-s],[-.5],[.5]]
a=[1-A,A-1,A,-A]
r0=max(1000**(-1/3),1000**(-.5))
for scale in (1,1/A):
    values=[price([x[j] for j in perm],[a[j]*scale for j in perm],1000,1000,.1).total
            for perm in itertools.permutations(range(4))]
    expected=scale*(2*(A-1)*s+r0)
    print(f"scale={scale!r} value={values[0]:.17g} expected={expected:.17g}",
          "negative",sum(v<0 for v in values),"matching",
          sum(math.isclose(v,expected,rel_tol=1e-14) for v in values),"/",len(values))
