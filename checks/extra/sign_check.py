"""Compare the radial feasibility rule with independent exact difference constraints."""
from itertools import combinations, product


def rule(levels, signs, num, den):
    if num >= den:
        return False
    return all(num * (abs(x) + abs(y)) < den * abs(x-y)
               for i, x in enumerate(levels) for j, y in enumerate(levels[:i])
               if x*y > 0 and signs[i] != signs[j])


def graph(levels, signs, num, den):
    # Units: 1/(8*den) on grids with radii r/8 and L=1. For any simple cycle,
    # integral slack is either nonpositive or at least one. Subtract 1/(n+1)
    # on strict arcs to test strict feasibility with integer lengths.
    points = [0, *levels]
    n = len(points)
    d = [[den*abs(x-y)*(n+1) for y in points] for x in points]
    for i, s in enumerate(signs, 1):
        a,b = (i,0) if s>0 else (0,i)
        d[a][b] = -num*abs(points[i])*(n+1)-1
    for k in range(n):
        for i in range(n):
            row = d[i]
            c = row[k]
            for j in range(n):
                value = c + d[k][j]
                if value < row[j]:
                    row[j] = value
        if any(d[i][i]<0 for i in range(n)):
            return False
    return True


def run():
    total = count = boundary = 0
    for k in (1,2,3):
        for radii in combinations(range(1,8), k):
            levels = [-r for r in reversed(radii)] + list(radii)
            for signs in product([-1,1], repeat=2*k):
                slopes = {(q, 6) for q in range(8)}
                slopes.update((b-a,b+a) for a,b in combinations(radii,2))
                for p,q in sorted(slopes):
                    actual = graph(levels, signs, p, q)
                    assert rule(levels, signs, p, q)==actual, (levels, signs, p, q)
                    total += 1
                    count += int(actual)
                    boundary += int(not actual and p<q and any(
                        p*(abs(x)+abs(y))==q*abs(x-y) for i,x in enumerate(levels)
                        for j,y in enumerate(levels[:i]) if x*y>0 and signs[i]!=signs[j]))
    assert not graph([-4,-2,2,4], (1,1,1,-1), 1, 2)
    return dict(cases=total, feasible=count, infeasible=total-count,
                failed_including_a_tight_opposite_pair=boundary)


if __name__=='__main__':
    print(run())
