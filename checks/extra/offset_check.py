import sys
sys.path.insert(0,sys.argv[1])
from design import fixed_claim,prepare
from fractions import Fraction as F
from random import Random
from experiment import Q,SIGMA,lattice
import numpy as np
x,z=lattice(.125,1)
indices=[next(i for i,u in enumerate(x) if (q==u).all() and z[i]==.125) for q in Q[1:4]]
a=[[0,1,-1,0,0],[0,0,-1,1,0]]
claim=fixed_claim(x,z,Q,a,indices,SIGMA,L=5)
shift=2**53+1
for numeric in (int,F,np.int64):
    y=dict(zip(indices,map(numeric,[shift+1,shift,shift+1])))
    print(numeric.__name__,claim.report(y,[1,1]),claim.simultaneous(y).passes([1,1]),
          list(map(float,claim.simultaneous(y).estimates)))
x2=[[0],[1]];z2=[0,0];a2=[[-1,1]]
c=fixed_claim(x2,z2,x2,a2,[0,1],SIGMA,L=2)
p=prepare(x2,z2,x2,a2,2,SIGMA,L=2).draw(Random(11))
for numeric in (int,F,np.int64):
    y={0:numeric(shift),1:numeric(shift+1)}
    print(numeric.__name__,c.report(y,[1]),float(p.evaluate(y).estimates[0]))
