"""Exercise the fixed-grid implications in Appendix C.3, including nonuniform spacing."""
from fractions import Fraction as F
from unittest import TestCase
from shapes import pair_row
from prediction import maximum_loss_order, Order
from activity import fixed_shape


def systems(x):
    """Center minimum, strict discrete convexity and strict increase."""
    m=len(x)
    center=x.index(0)
    lowest=[(pair_row(m,i,center),0) for i in range(m) if i!=center]
    up=[(pair_row(m,i+1,i),0) for i in range(m-1)]
    slopes=[[v/(x[i+1]-x[i]) for v in row] for i,(row,_) in enumerate(up)]
    convex=[(tuple(b-a for a,b in zip(lo,hi,strict=True)),0)
            for lo,hi in zip(slopes[:-1],slopes[1:],strict=True)]
    return lowest,convex,up


def slack(rows,u):
    return min(sum(a*x for a,x in zip(row,u,strict=True))-t for row,t in rows)


class TestFiniteShapes(TestCase):
    def test_radial_loss_and_activity(self):
        for radii in ((F(1,3),),(F(1,4),F(3,4)),(F(1,8),F(1,3),F(4,5)),
                      (F(1,13),F(1,3),F(5,12),F(4,7)),(F(1,20),F(1,7),F(1,4),F(2,5),F(5,7))):
            x=tuple(-v for v in reversed(radii))+(F(0),)+radii
            Q=[(t,)*3 for t in x]
            levels=list(map(abs,x))
            for j,rows in enumerate(systems(x)):
                with self.subTest(length=len(x),shape=j):
                    class_exp=(7,7 if len(x)==3 else 6,5)[j]
                    self.assertEqual(maximum_loss_order(Q,[rows]),Order(class_exp,0))
                    self.assertEqual(maximum_loss_order(Q,[rows],noise_power=0),Order(5,0))
                    u=[(F(t!=0),t*t,t)[j] for t in x]
                    self.assertGreater(slack(rows,u),0)
                    v=u.copy()
                    v[x.index(0)]=u[x.index(0)+1]
                    self.assertEqual(slack(rows,v),0)
                    # Scale both witnesses together for strict unit Lipschitz slack.
                    c=min(b-a for a,b in zip(x[:-1],x[1:],strict=True))/4
                    for z in [u,v]:
                        self.assertTrue(all(c*abs(z[i]-z[k])<x[k]-x[i]
                                            for i in range(len(x)) for k in range(i+1,len(x))))
                    if len(x)<=7:
                        proof=fixed_shape(Q,[rows],1,levels=levels)
                        self.assertTrue(proof.closure_holds)
                        self.assertTrue(proof.shifts[0].active)

    def test_convex_vs_full_order(self):
        # Positive curvature along a nonuniform grid permits a turn.
        x=tuple(map(F,(-3,-1,0,1,3)))
        lowest,convex,up=systems(x)
        y=[t*t for t in x]
        self.assertTrue(slack(lowest,y)>0 and slack(convex,y)>0 and slack(up,y)<0)
        self.assertEqual(slack(convex,x),0)
        # A step from zero to the other levels fails this curvature test for both signs.
        for s in (1,-1):
            self.assertLess(slack(convex,[s*int(t!=0) for t in x]),0)
