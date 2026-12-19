# Reproducing the shape certification calculations

All data in this folder are deterministic specifications or outputs. No external series, trained weights or language model are needed. The four figures check mathematical mechanisms. They do not report empirical forecasting accuracy or a Monte Carlo power estimate.

## Fixed finite sets beyond comparisons

The tests in `test_finite_shapes.py` evaluate three zero-threshold systems on fixed symmetric grids with 3, 5, 7, 9 and 11 sites. These require a strict center minimum, strictly increasing consecutive slopes, or strict increase of the values. The exact projection programs check the loss exponents for the radius proxy. They also distinguish the three-site curvature case and fixed positive noise. Direct witnesses check that changing the center reverses feasibility of the strict claim. For up to seven sites the activity programs independently check the first score gap and closure condition. See Appendix C.3.

## Reproduce the finite Gaussian comparison

Run `python power.py` for the power and abstention table in Appendix D.3. The script prints the values in `power.csv`. It enumerates allocations on the same fixed pool, compares the minimum of the larger arm variance with uniform purchases without replacement, and uses the same Gaussian threshold for both designs. The boundary risk is for one specified null. The probability of a wrong sign is separate from abstention. The tests integrate a bivariate Gaussian by a second method, verify the design objective and check that buying every label gives the same result.

## Run from this folder

The recorded run used CPython 3.14.7 on Windows and the four versions in `requirements.txt`. In a new Python environment run

```sh
python -m pip install -r requirements.txt
python isolation.py
python experiment.py
python comparison_graph.py
python order_figure.py
python fold_figure.py
python pair_figure.py
python figure.py
tectonic --untrusted orders.tex
tectonic --untrusted paircost.tex
tectonic --untrusted folds.tex
tectonic --untrusted contrasts.tex
python -m unittest discover -v
python demo.py
python allocation.py
python power.py
python population.py
python sites.py
python shapes.py
python shape_margin.py
python activity.py
python boundary.py
python faces.py
python target.py
python refine.py
python prediction.py
python local_step.py
python calibration.py
python rates.py
python lag_paths.py
python bridge.py
python bridge_example.py
python feedback.py
```

To check the existing CSV tables without overwriting them, run only `python -B -m unittest discover -v` from this folder. The tests solve all 171 lattice problems again in memory, check that every new enclosure intersects its archived interval, and recheck all 78 divergence intervals at higher precision, including 26 zero controls. They also compare the local transport calculation with exhaustive assignment on small cases and with an analytical value in every permutation of a tightly clustered grid. The first two commands after installation in the full sequence regenerate the lattice and divergence CSV files. The plot scripts write vector paths, TeX labels, editable SVG previews and 600 dpi PNG previews using the Matplotlib off-screen backend. Run the four TeX commands for the final vector panels with embedded Type 1 fonts. The standalone diagrams use the fonts of the paper. They require Tectonic (tested with 0.14.1) or XeLaTeX with the standard Times, color and graphics packages. Compilation may require a TeX bundle on first use. Preview text has different metrics. Tests and calculations do not need TeX. For a manuscript rebuild copy the four compiled PDF files, `orders.pdf`, `paircost.pdf`, `folds.pdf` and `contrasts.pdf`, beside `main.tex` in the separate source package. The separate source package includes the ICML 2027 style and bibliography style from the conference distribution and a build guide. All versions of the application code use paths relative to the scripts. A source installation of a solver dependency may require a compiler where binary wheels are unavailable.

## What to look for

* `order_figure.py` checks the example signs against the cycle criterion and a feasible assignment of values. `fold_figure.py` counts exact crossings of the two score graphs and checks whether the first gap is active. Both figures show analytic examples.

* `isolation.py` integrates the all-label Gaussian divergences in the three-dimensional example. For 13 pool sizes and two margin scalings, `divergence.csv` encloses 78 values using integer roots, a polynomial and Bonferroni inequalities. The recorded maximum width is below 1e-15. The column `p` stores the exponent u in the paper. At N = 2^56 and u = 1/7, the fixed ramp null has value about 0.03109175, compared with about 0.0000396434 for the pool-specific null. The additional zero control has value 8. `pair_figure.py` uses the 52 ramp and pool-specific entries and the theoretical budget exponents.
* `experiment.py` calculates 171 finite-pool optimization intervals in `enclosures.csv`. The settings include three duplicated endpoints of the lambda sweep. At cap 16 the endpoint value is 0.03125 in each design. The right-arm values round to 0.03911 for the noisy radius, 0.03494 for the return map and 0.25000 for the exact radius. `figure.py` uses interval midpoints. Solver iterates, statuses and enclosure widths can vary by platform. The relevant check is agreement of valid intervals or a prescribed numerical tolerance, not byte identity of iterates across solvers.
* Both tables store exact rational lower and upper endpoints as strings, plus floating-point midpoints and widths. The reported lattice run has maximum width below 2e-10. `verify.py` converts proposed potentials, flows and weights to integers and verifies primal and dual bounds independently of solver stopping tests. A failure raises an exception. The optional plot audit hook is for editorial QA only. Leave the environment variable `PANEL_AUDIT` unset for ordinary reproduction.
* `test_checks.py` includes reflection, an analytical entire curve, short gaps, finite-list rank, coverage arithmetic, intercept cancellation, sampling moments, deliberate damage to numerical candidates and independent quadrature. Seeds used in sampling checks are local. These checks cannot establish a minimax statement.

* `test_extensions.py` checks the 32-level rare contamination example for ranks one and two.

## Working with your own pool

Let X be an N by d array of source histories, Z a length-N vector of scalar proxies or a matrix with one vector proxy per row, Q an m by d array of distinct queries and A a list of nonzero rows of length m with zero sums. Distances are maximum norm on each space, reducing to absolute value for a scalar. The order of the columns of A is the order of Q. L and G are positive Lipschitz bounds and sigma is a positive upper bound for the conditional noise standard deviation. Provide finite real inputs at a numerically reasonable scale. The binary64 conic-solver interfaces require geometry and bounds exactly representable as binary64 inputs. For other values rescale explicitly, keeping all Lipschitz and noise bounds valid. Labels, thresholds and contrast entries preserve supplied integers (including NumPy integer scalars), fractions, finite decimals and the exact ratios of already supplied finite binary floats. A previous lossy conversion by the caller cannot be undone. Avoid a mixed NumPy array that silently casts large integers to floats. For non-dyadic contrast coefficients use `fractions.Fraction` consistently. Verification and reporting require exact zero sums after input conversion.

### Keeping other sources additive

A scalar `G` gives one joint Lipschitz function of all proxy coordinates. To keep several sources additive, pass their separate bounds as a tuple or list. Then Z has shape (rows, components) for scalar terms or (rows, components, coordinates) for vector terms. Append fixed zero coordinates to shorter blocks if necessary. The sum contains no interactions between blocks. Each has its own intercept anchor and its own transport residual check. Appendix A.1 explains why allowing interactions can change which contrasts are identifiable.

```python
from design import fixed_claim
from fractions import Fraction as F

X = [[0], [1], [1], [0]]
Z = [[0,0], [0,1], [1,0], [1,1]]
Q = [[0], [1]]
for G in [(1,1), 2]:
    test = fixed_claim(X, Z, Q, [[-1,1]], range(4), F(1,32), G=G)
    print(float(test.certificates[0].upper), test.report([0,1,1,0],[0]))
```

The endpoint modulus is 1/32 for two separate terms with unit slope bounds, and 1 for the larger joint class. The first test reports a positive endpoint difference and the second abstains. The sum of the two individual bounds is a valid joint bound for maximum distance. This illustrates why one must check the structural assumption before using the sharper certificate.

### A budget check for the U and inverted U

Run `python allocation.py` for the 24-row example in Section 3, the proof guide and Appendix D.3. This rule answers a question before any labels are available. Does the proposed plan have a small enough uniform error bound to guarantee power on this pool? Failure of the check is inconclusive.

```python
from allocation import allocate
from fractions import Fraction as F
from random import Random

q = [[-.5], [0.], [.5]]
x = [v for v in q for _ in range(8)]
arms = [(1,-1,0), (0,-1,1)]
w = [[F(s,8) for s in arm for _ in range(8)] for arm in arms]
d = allocate(x, [0]*24, q, arms, b=16, sigma=F(1,32),
             gamma=F(1,10), weights=w)
assert d.sufficient(F(1,4))
p = d.draw(Random(42))  # fixed for this example only
print(p.indices)         # get one response per distinct index
y = {i: F(int(i//8 != 1),4) for i in p.indices}  # example U
result = p.evaluate(y)
assert all(result.passes([0,0]))
```

Here the two weights attain (6). Each arm has zero bias, variance bound 3/4096 and squared allowance 15/1024. There are four draws within each sign of each arm. The 16 draws with this seed hit 10 distinct rows. Repeated appearances retain their multiplicities and share the same response. Only the cap of 16 is guaranteed. Negate both estimates to test the inverted U with the same allowances. If either arm fails a strict inequality, abstain from that claim.

For a new fixed pool omit `weights` to obtain candidates by (6), or supply zero-sum weights chosen from the histories alone. Exact transport recomputes (5) for either choice. For (24) the code uses the larger within-sign range bound, summing Lipschitz constants times the corresponding maximum-norm diameters. Set gamma to the smaller of the desired size and miss probabilities. The comparison with twice the allowance uses exact rational arithmetic. The allowance uses a union bound for the J predeclared contrasts with b at least 2J. It can be conservative for large lists. The rank-based plan below is a separate option.

Draw once with private randomness independent of the labels. The guarantee conditions on the exogenous archive and averages over the selection and measurement errors. A fixed seed illustrates one purchase pattern. The guarantee need not hold conditional on that pattern. Never draw repeatedly to select a favorable plan. Allocate error separately if using other tests on the same data.

### A purchase plan for a finite list

```python
from design import prepare
from fractions import Fraction as F
from random import Random

X = [[-.5], [0.], [.5], [-.5], [0.], [.5]]
Z = [0.] * 6
Q = [[-.5], [0.], [.5]]
A = [[1,-1,0], [0,-1,1], [-1,0,1]]
design = prepare(X, Z, Q, A, b=4, sigma=.03, L=1., G=1.)
plan = design.draw(Random(11))  # a reproducible illustration
labels = {i: abs(X[i][0]) for i in plan.indices}  # replace with paid outcomes
result = plan.evaluate(labels, gamma=F(1,10))
passed = result.passes([0,0,0])
print(plan.indices, passed, all(passed[:2]))
```

Call `draw()` once before seeing any outcome. Omit the fixed demonstration seed for independent private randomization. The guarantee averages over this draw. The plan buys each distinct selected index once. `design.certificates` gives rational enclosures on the largest-b moduli. `design.leverages` gives the achieved direction leverages. Damped multiplicative updates produce a candidate design. The exact calculation uses its actual probabilities and leverages, even if they are suboptimal. The implementation works in the row span. It does not search over the entire polar surface. The rank factor applies to the requested list. The generic interval can be conservative on small pools.

### Alternative rules on a chosen subset

`fixed_claim(X,Z,Q,A,indices,sigma,L,G)` prepares weights using any subset chosen without labels. For one prespecified conjunction call `report(labels,thresholds,alpha)`. This uses a one-sided variance inequality on each row. For a simultaneous choice among rows, use `simultaneous(labels,gamma).passes(thresholds)`. Every gap must strictly exceed the allowance. The latter equals bias plus the square root of the stored squared noise radius. Sign reversal of both rows gives the inverted U when the thresholds are zero. Each API has its own error budget. Do not take a union of their successes at the same nominal size. An empty subset calls for abstention.

`demo.py` shows both designs on the same lattice using deterministic example labels. The seed 42 fixes the displayed purchase plan. It is deliberately possible for the generic bound to abstain even when the focused subset test reports a turn. With the same three purchases and observed arm differences of 0.17, the prespecified U test reports a turn at size 0.10. The simultaneous rule for the six rows abstains at the same nominal size. These are separate decision examples, each with its own error budget.

### An independent pool from a known finite law

Use `population.known_design` to fix the population weights and simultaneous radii **before** seeing the pool. Give expected counts equal to N times the atom probabilities. They may be fractional but must be positive and sum exactly to N. Use one support row per distinct atom. This procedure guarantees average coverage for independent observations from that law. It also allows independent nonidentical rows if their laws sum to the supplied measure. The theoretical extension to conditional density ratios in Appendix A.6 is not implemented.

```python
from population import known_design
from fractions import Fraction as F
from shapes import turns
from random import Random

Q = [[-1], [0], [1]]
X = Q + Q
Z = [[0,0]]*3 + [[0,1]]*3
A = [[1,-1,0], [0,-1,1]]
N = 8192
study = known_design(X, Z, [F(N,6)]*6, Q, A, b=N,
                     sigma=F(1,32), G=F(1,16))
# Deterministic demonstration only. Replace by the actual observed sequence
# of N atom indices, and omit the seed for private randomization.
observed = [i % 6 for i in range(N)]
plan = study.draw(observed, Random(21))
labels = {i: 10**20 + abs(X[observed[i]][0]) for i in plan.indices}
region = plan.evaluate(labels, gamma=F(1,10)).region()
print(region.contains_only(turns([-1,0,1])))
```

In the recorded software example the fixed seed selects 4,993 distinct rows. The two estimates are approximately 1.000122 and 1.000000, both radii are about 0.539379 and the code certifies the strict U. The test suite also checks the reverse direction. These deterministic labels check the code path only. The random experiment behind the average guarantee would draw each new history from the specified law. Do not condition on observed frequencies, redraw a pool or choose the input rows of A after inspecting the pool. Labels are indexed by position in the observed sequence even when atom indices repeat. The region can be reused for post-observation shape questions on Q.

Under the hood, `modulus.solve(..., masses=pi)` treats the support as a weighted measure. Supply the same masses to `verify.verify_candidates`. Candidate weights are aggregate weights per atom. The certificate verifies the fractional budget, includes a transport residual penalty and a rational upper bound for the weighted dual norm. Empirical design uses unit masses. These two calculations agree under integer replication. They can give very different answers when the realized counts differ from their expectations.

### Any finite union of strict linear shapes

Call `region()` on the result of `plan.evaluate` or `fixed.simultaneous`. A region can be reused for simultaneous questions on the same grid. The contrasts that created the region, their order and the query Lipschitz constraints are stored with it. New questions can use other zero-sum rows. They will be informative only when the original measurements constrain those rows.

```python
from fractions import Fraction as F
from design import fixed_claim
from shapes import pair_row, turns

grid = [F(i,4) for i in range(-2,3)]
Q = [[s] for s in grid]
rows = [pair_row(5,i,0) for i in range(1,5)]
study = fixed_claim(Q, [0]*5, Q, rows, range(5), sigma=F(1,256))
labels = {i: abs(s)/2 for i,s in enumerate(grid)}
region = study.simultaneous(labels, gamma=F(1,10)).region()
print(region.contains_only(turns(grid)))                  # True
print(region.contains_only(turns(grid, inverted=True)))   # False
```

Here every row is measured against the first level. The example uses five deterministic labels and a constant proxy. The code checks every interior split, allowing the location of a strict valley to be unknown. For a single three-point turn use `turns([s_left,s_mid,s_right], eta)` on a region with exactly those three columns. The default threshold is zero. The argument `eta` multiplies the exposure gap on each side. For custom questions pass `[[(a,theta),...], ...]`. Inner lists require all inequalities a^T f > theta. The outer list requires at least one inner list. For example on a three-point region with `left=([1,-1,0],0)` and `right=([0,-1,1],0)` representing the rows and thresholds, `[[left],[right]]` asks for at least one rising arm, whereas `[[left,right]]` requires both.

A `True` result certifies containment. A `False` result means abstention. On top of the exact rational band bounds, `shapes.py` rounds each square root outward, adding less than 10^-18. It checks a feasible witness, then seeks contradictions for all choices of a failed row from each branch. The solver only proposes coefficients. Every contradiction is checked by a rational inequality that pays explicitly for the residual. The search can be exponential in the number of branches. If the default cap of 512 dual searches is exhausted or numerical certificates cannot be verified, the procedure abstains. Increase `max_checks` as needed. A union can hold even when neither member can be confirmed separately.

### Pricing a contrast before seeing a pool

`rates.price(Q,a,N,b,delta,kappa)` evaluates the theoretical scale for one contrast under a radius proxy. Its output gives the local transport cost, cumulative coefficient at every gap and all three competing gap costs. Use kappa=1 for conditional validity and kappa=0 for the known-law average rate. In the average model kappa bounds the total variation distance between the conditional residual laws of any two source histories whose noiseless proxy levels differ by at most delta. An unknown common residual distribution has kappa equal to zero. To price another score provide `levels` in query order and a `Profile` of positive nondecreasing power segments. A two-dimensional return example uses `Profile.return_map_2d(tau)`. The local transport calculation uses integer capacities and distances after exact scaling of the supplied coordinates and the computed truncation radius. It checks nonnegative flow, both sets of marginals, dual feasibility and equality of costs. Contrast coefficients must sum exactly to zero. For example, use fractions for the row [1/10, 2/10, -3/10]. The gap endpoints are kept as exact rational inputs. At delta = 0 the exact-redundancy extension charges the entire length for each gap through `purchase`. The other two fields are set to zero as placeholders. Only the maximum is used at this endpoint. Integrals first compute the exact relative width of a short interval. The displayed gap costs, radius and reported total use binary64 arithmetic. Rescale if any intermediate power, multiplier or integral approaches the floating-point range limits. They describe rates up to unknown multiplicative constants and cannot be used as calibrated critical values.

### Joint price and exact shape decisions

`shape_margin.py` computes the quantity Omega in Theorem 3. Given a list of branches in the format of `contains_only`, it checks the primal and dual certificates of each rational LP, including certificates of infeasibility. The scalar-proxy inputs are the cap r0 (`local`), the score at each site (`levels`) and the widths W in increasing gap order (`widths`). The helper `rate_body` computes those inputs. Its widths and cap involve binary64 rounding. `Price.local` and `Gap.cost` for a particular row already include its coefficients. Do not use them as the cap or widths. For the exact Omega of the scalar-proxy formula retain the shared steps in all three inputs.

The separate `pair_bounds` mode accepts a symmetric, nonnegative matrix bounding the pair differences of u−v, with zero diagonal. It computes the optimum on exactly that custom region. There is no shared step variable in this mode. Using the sum of the local distances and intervening gap widths gives the **outer set** of Appendix B.1 under “Arbitrary query spacing”. Its comparison up to dilation does not imply equality of the two optima. For example, take Q = (−5,−4,4,5)/16, score |x|, L = 2, N = b = 64, delta = 1/8 and the row (1,−1,1,−1) at zero threshold. The two outer points receive the same step and their coefficients cancel. The exact margin is 1/8 with the common step and 1/4 with the pairwise outer bounds. See `test_shared_gap_cannot_be_replaced_by_pairwise_bounds`.

```python
from fractions import Fraction as F
from shape_margin import rate_body, shape_margin, turn_margin
from shapes import turns

grid = [F(i,4) for i in range(-2,3)]
Q = [(s,) for s in grid]
body = rate_body(Q, 2**30, 2**16, F(1,8))
generic = shape_margin(Q, turns(grid), 1, **body)
fast = turn_margin(grid, 1, **body)
assert fast.omega == generic.omega == F(3,256)
assert fast.programs == 15
```

The two centered vectors `u` and `v` attain the maximum of the positive part of the shape slack, with `v` in the null. For a nonpositive optimum, the original slack at `u` can be negative. An empty null raises an error. `turn_margin` handles all interior splits for the same orientation at a common minimum slope `eta` (default zero). Set `inverted=True` to ask about peaks. The specialized routine uses O(m²) LPs. The generic solver removes redundant choices of failed rows by set inclusion. The work can be exponential and the default cap of 4,096 applies also to intermediate collections of null choices. Increase `max_programs` if feasible. Exceeding a cap raises an error without returning a partial optimum. The LP arithmetic is exact for the inputs as supplied, including already rounded binary data. **Omega is a rate scale.** For a sharp comparison, check either the common slope slack and anchor assumptions, or the fixed-shape conditions of Theorem 3. Different slope thresholds across branches may violate the anchor condition. The fixed-shape result has constants that can depend on the grid and the margin function. A rate alone cannot determine whether to report on observed data.

On a simultaneous region returned by a purchase decision, use `exact_decision(region, branches)` for a fully rational containment check. For a valley at any interior level, `turn_decision(region, grid, eta=0)` needs only O(m) feasibility programs. Both return `.report`, `.point`, `.counterexample` and `.programs`. If the region is empty there is no report and both witnesses are absent. Otherwise `.point` belongs to the region. If the region meets the null, `.counterexample` is a centered null vector in the region. Such a point challenges containment but need not be the true model. A positive decision inherits the coverage guarantee of the original region. Use the same ordered grid and never redraw a purchase.

Run `python shape_margin.py` for the four-point identity in Appendix B.6 and both five-point orientations. At tau = 1/64 the joint value is 321/16777216 and the largest row radius is 257/262144. The tests include comparisons to a separate LP with explicit local residuals, all 39,050 combinations of the five edge states on three through seven sites for both orientations, and the sharp factor of two in Appendix B.4.

### Strict comparisons on a common graph

Use zero-based query indices. An arrow (i,j) means f(q_j) must exceed f(q_i). Give each branch one acyclic orientation of every edge of the same nonempty simple graph. Isolated vertices are fine. A tie defeats every branch. If required edge sets differ or slopes have nonzero thresholds, use the general interface above. The following example has a long path that forces a rise on a third edge.

```python
from fractions import Fraction as F
from comparison_graph import analyze, demands, graph_margin, metrics

Q = [(-1,), (0,), (1,)]
order = ((0,1), (1,2), (0,2))
a = {(0,1): 1, (1,2): 1, (0,2): F(1,10**6)}
d, w = metrics(Q, 1, F(1,3))
p = analyze(d, w, [order], targets=a)
assert p.cap.value == 1
assert p.shortened.value == F(1,3)
assert p.simultaneous.value == F(1,6)
assert graph_margin(Q, [order], 1, local=F(1,3), targets=a).omega == F(1,3)
assert (0,2,2) in demands([0,1,2], order, a).paths
```

This is deterministic metric arithmetic. The tiny direct target does not override the path through 1. Each capacity certificate gives a maximizing orientation, a centered vector attaining the multiplier and a cycle certifying its upper bound on that orientation. Every orientation in the explicit list is examined to compute a capacity. The list may itself be exponentially long. For equal targets the code groups comparisons with the same tail, minimizes the connector cost over the available heads, and runs the fixed-source minimum cycle mean recurrence. It finds the cycle among tight arcs. For unequal targets it uses a rational linear program with a separate cycle check. A target scales the **power requirement** on a rise. The claim itself still requires strict signs at zero.

* `metrics(Q,L,local,levels,widths)` builds the source metric and the pairwise widths of the local-plus-steps body. `analyze` gives the feasibility cap, the maximum raw edge width, the best capacity after shortening one edge (P in the code output) and the capacity using the widths on all pairs. The latter describes the scale in Theorem 6 under its two maximum scores, buffer and innovation assumption, with b=N and the widths at index zero. Neither output is a calibrated confidence interval.
* `graph_margin` keeps the shared gap variables in the exact Omega calculation. It needs one rational program per orientation and possible tie. `graph_decision(region,allowed)` checks a single convex simultaneous region in at most 1+|E| such programs. It takes a region from the ordinary simultaneous rule. For a union of face regions, use the dedicated face interface below.
* `contractions(scores,allowed)` returns the two acyclicity indicators and the active gaps on fixed sites. `demands(scores,order,targets)` treats one orientation. The path entries are maximum total rises. Use targets normalized by their maximum in the path price. For the deletion loss use actual small positive rises. The outputs `largest`, `zero_cycle`, `equal_cycle` are x, x0, x1 in Appendix C.3. A mapping supplies one strictly positive value per undirected edge, keyed by the pair in either order.
* `test_comparison_graph.py` covers all 568 nonempty labelled directed acyclic graphs on two through four vertices, compares independent optimizers and enumeration, includes zero pseudodistances and coalescing sites, and checks radial stars up to 101 sites. Growing the examples tests finite identities. It does not give constants uniform in the number of queries.

### One fixed-pool procedure before choosing the shape

The simultaneous part of Theorem 1 for a single joint nuisance can use a face-specific confidence region. It is useful for small grids when the null forces some slopes to saturate. Fix the pool, grid, valid slope and standard deviation bounds, budget and risk first. Use exactly one random purchase plan from that study. A shape need not be fixed for false-report control.

```python
from fractions import Fraction as F
from faces import prepare_faces
from shapes import turns

sites = [(-1,), (0,), (1,)]
study = prepare_faces(sites, [0,0,0], sites, b=3, sigma=F(1,256), size=F(1,10))
plan = study.draw()
print(plan.indices)
# These fixed values illustrate a possible input. Use only purchased labels.
labels = {0:F(1,2), 1:0, 2:F(1,2)}
region = plan.region(labels)
valley = turns((-1,0,1))
peak = turns((-1,0,1), inverted=True)
print(region.report(valley), region.report(peak))
print(region.counterexample(peak))
```

A report requires a nonempty region with no retained null point. A counterexample is a centered vector in the region where the proposed shape fails. None means the intersection is empty. It does not by itself check nonemptiness of the region. The example prints True then False. The same region permits further measurable choices of sets of strict linear inequalities on these queries. The power statement applies at the specified separation for a designated shape. Do not combine separately constructed regions at their full nominal levels.

The inputs are scalar or vector proxy histories with the maximum norm and one joint nuisance. The implementation below accepts rational geometries and uses the exact values of binary floats supplied. A face is encoded by every tight ordered constraint, including those implied by other equalities. Given proposed equalities, all-pairs shortest paths detect contradictions and all other forced equalities. Traversing these closed sets of indices by adding one equality at a time enumerates all nonempty faces, starting at the full polytope. After intersecting with measured inequalities, a piece meets the required relative interior exactly when no further constraint is forced. Average the individual strict witnesses to prove sufficiency. The final LPs maximize strict slack while enforcing a failure in every branch of the proposed claim. They never replace a strict inequality with a tolerance.

For each ordered contrast and face, `faces.py` takes cut multipliers from an outer linear program as proposed weights. It never assumes those weights have the advertised properties. It verifies cancellation, checks both one-sided biases in the original variables by separate rational programs and checks the variance norm bounds. The first model's query vector is unrestricted in the polytope, the second is on the designated face. An outer optimum with residual norm at most 2 sigma gives a lower certificate by moving halfway toward the second model. The directional price is bracketed within a factor of two. The weights on all faces are prepared together before any labels. The number of faces can be exponential. The defaults are at most 128 faces and 128 additional cuts per direction. Cuts can be reused. The decision search allows 4,096 programs and bounds intermediate collections of null choices as above. An exceeded cap stops the computation.

For b = N there is no random sampling. At b = 1 < N the implementation uses the deterministic zero estimate and an oscillation bound. Otherwise, if any weights are nonzero, the common sampling rule of Appendix D.3 draws two indices with replacement per pair, paying once for each distinct hit. Every direction uses that same list of pairs. Duplicate indices within a pair make its contribution zero. Pass a fresh independent random generator or use the default. Supplying a fixed seed is for reproducible illustrations. Do not select or discard a seed based on the outcome. The level averages over the purchase lottery and errors at fixed histories. It is not a guarantee given the resulting subset.

In the four-row example from Appendix B.6, take a = 0, s = 1/4, b = 4 and sigma = 1/1024. The increment null at −1 saturates a slope. At displayed labels −15 x₁/16, the face-specific comparison reports a strict improvement over −1. A confidence bound based on the global endpoint weights alone admits a tie. The face-specific weight is (−1,−1,1,1), its bias correction is 1/3 and its simultaneous allowance is 31/2048. At size 0.10 and margin 1/16, Appendix D.3 gives a power lower bound of 29/30 for this four-label plan. Every three-label policy has power at most 31/40 on at least one of the four specified alternatives. The test suite checks all 41 ordered observation lists of lengths zero to three. The bounds follow analytically from the projection and coupling arguments. Tests include exact enumeration of sampling and noise outcomes, repeated and unobserved sites, degenerate faces, a strict threshold separated from the boundary by 2⁻¹⁰⁰, both turn directions, and an empty region.

**Saturated slopes.** The separate function `boundary.boundary_margin` computes an enclosure for Psi(t) from Appendix A.5. It retains the two source functions and the difference of their nuisance terms, including the intercept difference. Use one joint nuisance with a scalar or vector proxy. Give `budget2=t*t` in squared mean units and the label budget `b`. Pass `masses` only to specify a finite known measure Pi. These are its positive atom masses summing to N, not probabilities summing to one unless N is one. For a pool, list each available history once. Repeated input values at distinct rows are allowed.

```python
from fractions import Fraction as F
from boundary import boundary_margin

s, a, t = F(1,4), F(1,16), F(1,32)
X = [(-a,0),(F(1,3),s),(F(2,3),0),(1,s)]
Z = [(1+F(x[1]))/2 for x in X]
decision = [[((-1,1),-1)]]
ans = boundary_margin(X,Z,[X[0],X[-1]],decision,4,t*t,tol=F(1,10**9))
assert ans.lower <= a+2*t <= ans.upper
print(ans.pair.residual)
```

The above interval contains 1/8, as derived in Appendix B.6. The result holds for two risks on the same fixed pool, or both averaged under a known law. At t = 0 the calculation measures exact observational ambiguity. The comparison with the optimal statistical margin uses t = sigma > 0, up to constants that can depend on the grid, margin function, risk levels and the ratio of the oscillation bound to sigma. It does not equate a single realized distance with the power of a rule averaged across pools. The calculation can be expensive and is intended for small exact examples.

All computations here use rational input arithmetic. Each LP enforces both source bounds on the union of observed and queried sites and the full nuisance-difference bound 2G on observed proxy sites. The source values are anchored at the first query, retaining a free common offset in the nuisance difference. An initial box bounds each residual by a rational upper bound for sqrt(budget2/min(b,mass)). At a candidate residual vector e, a maximizing mask q fills masses from largest to smallest absolute residual. Write S for the masked sum of squares. If S exceeds the budget, round e to a dyadic direction y with masked squared error at most (S − budget2)/4. For a feasible vector v, the inequality

```text
2 sum_i q_i y_i v_i <= budget2 + sum_i q_i y_i²
```

follows by completing squares. It cuts off e. All LP optima or infeasibility claims are checked using the rational certificates in `shape_margin.py`. For a lower bound, leave the null fixed and take the convex combination with weight budget2/S on the proposed alternative when S exceeds the budget. Its squared norm is then at most budget2. Evaluate the actual maximum over branches again after mixing. The returned pair gives the two anchored sources at Q followed by X, the nuisance difference and the resulting mean residuals in row order. Divide the nuisance difference equally with opposite signs to recover two admissible nuisances. The code raises an exception if the per-piece cut limit or the bound on the number of pieces is exceeded before reaching the requested absolute tolerance. The latter bound also applies to intermediate collections of null choices before pruning. Their size can depend on branch order. It never silently substitutes a numerical solution.

`null_signs(k)` generates the minimum representative list from the example in Appendix A.5, for k equally spaced edges with all source inputs in the same interval. The claim there requires at least one slope of absolute value strictly below one. Across k = 1 through 14, the tests check 32,752 switching sets for coverage and 1,797,558 pairs of a null sign string and a lower-bound design for the counting obstruction. The count concerns null query values. It gives no exponential lower bound on label purchases.

### Which gaps matter on a fixed grid?

`activity.fixed_shape` checks the fixed-shape hypothesis in Theorem 3. Pass scalar `levels` to test translations above each consecutive gap or pass vectors `sites` to test translations at each distinct projected location as a separate geometric diagnostic. The geometric calculation uses no pool or labels.

```python
from fractions import Fraction as F
from activity import fixed_shape
from shapes import pair_row
s = (0,F(1,4),F(1,2))
Q = [(x,)*3 for x in s]
A = [[(pair_row(3,2,1),0), (pair_row(3,1,0),-F(1,2))]]
r = fixed_shape(Q,A,1,levels=s)
assert r.closure_holds
assert [g.active for g in r.shifts] == [False,True]
```

The first increment always exceeds its threshold. Counting that row would incorrectly charge the cost of the gap starting at zero. For an active shift, `.comparison.u` and `.comparison.v` give an alternative and a null related by the shift. Their amount of separation tests activity only. It does not set a statistical threshold. A single projected site gives an empty list of shifts.

For closure, the program splits the null into weak systems. Each piece that contains a point with strict slope slack is the closure of its points with such slack, by convexity. It tests whether the union of those pieces covers the entire null, including every piece lying on the slope boundary. If coverage fails, `.obstruction` is a centered null outside that union. The closure argument then no longer applies. Check the refinement clause of Theorem 3 for sustained grids or the separate contraction condition. The code raises an exception for an empty null or an empty positive class, or if a search exceeds the supplied cap. The default cap of 4,096 covers the total number of LPs and bounds each intermediate family of minimal hitting sets. The search may be exponential.

### Folds between sustained queries

With a fixed finite piecewise affine score, Appendix B.7 permits closed nulls supported entirely on saturated slopes. Supply the exact polygonal graph of the score along the diagonal, covering the query interval. A list of values at the queries alone can miss folds between them. The theorem assumes the stated regularity of the full score on the cube and its distribution. These assumptions cannot be checked from the diagonal restriction alone.

```python
from refine import fold_activity, folded_example
grid, (A,B), family = folded_example()
for graph in (A,B):
    ans = fold_activity(grid, graph, family, L=1)
    print(ans.refined.grid, ans.refined.levels)
    print([(r.gap,r.active,r.omega) for r in ans.shifts])
```

Both examples use the same three-point claim. In A, only the lower gap is active and its one-step maximum is 1/6. B has one gap and no active shift. Only the original sites enter the margin. The extra sites check what is possible between them when the Lipschitz bound is attained. The programs count crossings to keep the number of variables at most m+2. A positive result includes both extended witnesses and the signed step. Tests compare reduced and full programs on 36 empty gap lists and 108 single-gap cases. On a further 216 systems they check both solutions against the forced slopes at a saturated null. All 432 gap maxima agree, including 168 zeros. The suite separately checks both illustrated examples. For conditional validity, one may use the face procedure on the original sites without giving it the score or its knots.

`test_capacity.py` compares the slope calculation with an independent one using upper and lower step densities and polygonal marginal costs. It also checks the finite-query decomposition and `rates.prediction_width(s,d,N,delta)` from Appendix C.3. This returns the radial scale up to constants. It does not estimate a deletion loss from data.

### Which shapes can persist as predictive loss vanishes?

The comparison in Section 6 uses `maximum_loss_order` for a fixed innovation law with a positive absolutely continuous part. Supply `score="radius"` or `score="affine-maximum"`. All maximum query scores must be strictly below one. Among homogeneous systems with a positive alternative, test whether it can be attained by assigning equal values at equal scores, and whether values need only distinguish score zero. In contrast, `activity.fixed_shape` asks whether a shift can change the decision. For instance

```python
from activity import fixed_shape
from prediction import maximum_loss_order
from shapes import pair_row
s = (-.25,0,.25,.5)
Q = [(x,)*3 for x in s]
for rows in ([(0,1),(2,1)], [(0,1),(2,1),(3,2)], [(1,0),(2,1),(3,2)]):
    family = [[(pair_row(4,i,j),0) for i,j in rows]]
    result = fixed_shape(Q,family,1,levels=tuple(map(abs,s)))
    assert result.closure_holds and result.shifts[0].active
    print(maximum_loss_order(Q,family).power)  # 7, 6, 5
```

`prediction.projection(Q, branches, L=1, omit=k)` drops the first k coordinates, merges values at coincident projected sites through zero-width inequalities and computes the **maximum signed margin**. It returns an attaining centered vector. All input values and the LP certificates are evaluated over the rationals. Nonzero thresholds are allowed for this calculation.

```python
from fractions import Fraction as F
from shapes import turns
from prediction import projection, loss_order
s = [-F(1,4),0,F(1,4)]
Q = [(x,0,0) for x in s]
U = turns(s)
print(projection(Q,U,omit=1).margin)  # 0
for j in range(3):
    print(loss_order(Q,U,innovation="singular",delay=j))
```

For the recent-coordinate proxy in Appendix C.4, `loss_order` gives the exponent of rho and then of log(e/rho) for the infimum of excess risk upon source deletion. The grid, homogeneous union, innovation law and Lipschitz bound are fixed. With the default noise scale rho squared, the three pairs in this example are (8,0), (7,-1) and (7,0). A delay j omits the j most recent targets. Change to `Q = [(x,x,x) for x in s]`. Now the projection margin with one omitted coordinate is 1/4. The first two infima are zero, indicated by `zero_infimum=True`. For `innovation="ac-part"` (any positive absolutely continuous mass), both grids give (7,0) for every delay. This classification concerns an infimum over components that can vary with the margin. No single fixed nonconstant component has zero loss. It assumes exact observations. The code does not implement decoding for arbitrary singular distributions.

`test_prediction.py` compares 144 exact signed maxima with a separate LP that merges projected sites explicitly. It checks the plateau boundaries of the loss formula and the indices of single and double overlaps in the proof.

### Exact intervals on the means

`lag_paths.region(X,Z,Q,y,e,L=1,G=1)` uses one joint nuisance. Supply per-row intervals for the means, centered at y with nonnegative half-widths e. The two optional lists default to zero. A negative cycle raises `Infeasible`. For exact observations use e = 0 on every row. The exact rational graph method uses cubic time and quadratic memory in the number of distinct sites, intended for modest pools. Distances are in maximum norm.

```python
from lag_paths import region
Q = [(-1,)*3, (0,)*3, (1,)*3]
r = region(Q, [1,0,1], Q, [1,0,1])
print(r.pair(1,2))            # 0 through 1 for the right arm
print(r.bound([1,-2,1]))      # largest second difference is 2
f,g = r.extend([0,0,0])       # constant source also explains the labels
```

For a zero-sum row a the lower bound is `-r.bound([-t for t in a])`. Use each row's lower bound for a strict conjunction. A turn requires both arms strictly above their thresholds. `r.pair(i,j)` uses query j minus query i. Feasible query values need no prior centering for `extend`. No probability statement is implied by a deterministic input interval. A noisy observed label is not an exact mean.

Tests compare 75 bounds to a separate direct linear program and verify rational extensions, close queries, negative cycles and overlapping windows.

### A signed comparison from Appendix B.2

`local_step.py` evaluates the weights in Appendix B.2 under “Correction on fresh pairs” for supplied disjoint pairs. Use units of sqrt(3) times delta divided by two, so the proxy residual lies in [−2,2]. This makes the uniform integration factor four. Each row is a pair (score, proxy) in these units. Supply a target `Density(lo,hi,heights)` with equal-width cells and signed heights summing to zero. The offset j centers its interval. Use a list of disjoint anchor and partner indices in each group and set both groups before looking at proxy noise. The caller is responsible for checking source distances and for choosing thresholds in advance. In `Local(pilot,correction,cells,min_edge,min_partners)` use zero cells and an empty pilot for a long comparison. An invalid target, repeated row, unsupported interval or failed count check raises an exception. Treat a failed check as an abstention.

```python
from local_step import example, local_weights, purchase, evaluate
rows, target, groups = example()
w = local_weights(rows, 0, target, groups)
paid = purchase(w, 40)
value = evaluate(paid, lambda i: 10**23 + rows[i][1])
assert value == 1 and len(paid) == 8
```

The constructed example has 12 preliminary pairs and 8 correction pairs. Each of the four preliminary cells sees three destinations. In the given coordinates the signal is the proxy plus a constant. The preliminary integral is 3/4. The correction raises it to 1. Eight weights are nonzero after combining terms. The tests also compare the transpose calculation against direct common-neighbor averages with a different nonuniform table, check support and counts, reverse signs and ensure each paid label is read just once. This module computes linear weights for one local target. It does not turn asymptotic constants into confidence thresholds or implement the full multi-step rate procedure.

### A finite two-column variant

`calibration.py` implements a step of the finite procedure in `BRIDGE.md` on a supplied list of disjoint matched pairs. It has no label or random-number input. Map the residual interval to [0,1] by u = (V + sqrt(3))/(2 sqrt(3)). The low proxy interval starts at a row-specific location in u coordinates. Both target intervals have normalized width w, and their centers are 4w apart. The physical intervals have half-width Delta/8, so w = Delta/(8 sqrt(3) delta). Call `step_coordinates(score,proxy,low_center,step,support_radius)` with h(X), Z, the lower center, Delta and sqrt(3) times delta. It returns the normalized residual, lower interval start and width w. Give the support radius directly for exact rational geometry.

Use `long_step(anchors, starts, width)` with one normalized residual and one low starting location per anchor. Use `short_step(residuals, starts, width, bins)` with pairs of normalized residuals, pairs of starting locations and B = ceil(Delta/a) bins per axis. The output weights multiply anchor outcome minus partner outcome. A `None` output means that every pair failed its interval checks. In the short case the code computes the preliminary weights from both full columns, including failed rows. It then clips Euclidean nearest-point polygons with exact rational arithmetic and restores the specified mass of each cell. Euclidean and maximum norms give the same bounds up to constants on this square. Rational inputs are useful for checking identities. The example uses four pairs and the tests also check repeated locations and a failed pair. These are deterministic checks of the construction. This script alone cannot certify an average-risk claim.

### From raw sources to an archive decision

Use [BRIDGE.md](BRIDGE.md) for the end-to-end scalar-proxy procedure. It selects disjoint pairs by source-only integer flow, constructs the terminal and interior weights, charges for distinct purchases, and checks strict shape systems on a common confidence region. It gives both a pool-conditional interval and a second interval that averages over independent proxy draws given the sources. Each comes with a finite bound using the observed geometry. A permutation calculation can help when the residual laws are identical within an anchor column. The default design uses the rate as a guide. The finite certificates apply without assuming that the design achieves the smallest possible width.

The file `bridge_example.py` constructs a specified archive with a U and a rival with three equal query values agreeing on every observed forecast. With the supplied coordinates the first rule abstains and the second confirms the U. This demonstrates a difference in the conditioning requirements on a controlled input. It is not a power estimate. `test_bridge.py` checks both signs, small exact matching problems, the permutation calculations, a five-point grid, empty matches and support restrictions.

## Scope and scaling

`modulus.solve` builds a second-order cone program. It uses nearest grid edges on an equal-mesh Cartesian product (up to dimension four) and all pairs in general. Verification always checks all source pairs. The rational design code targets modest finite pools. Dense pair matrices, rational Gaussian elimination and repeated solves can be costly on large inputs. Arbitrary shape sets are theoretical objects. Implemented decisions cover finite unions of systems of strict linear inequalities with simultaneous calibration. The continuous lower-bound priors are analytical. The finite design in `bridge.py` uses a separate, explicit error calculation. It does not compute the unspecified constants in the minimax comparisons. The known finite-law procedure is a separate finite-sample method based on Appendix A.6.

## A known binary proxy with 512 histories

This experiment in Appendix D.1 uses one law for both grids. Each of 512 independent rows visits one of five landmarks with probability 1/10 each. The diagonal triple is encoded by "-", "0" and "+" and the first-axis triple by "a-", "0" and "a+". The proxy is 0 at their common origin and 1 at all endpoints. With the remaining probability 1/2, draw a uniform integer ID between 0 and 2^24 − 1 and a fresh fair binary proxy. The ID bits select signs at ±1/4 in the first 24 coordinates. The final coordinate is the negative of the first. The dimension is 25. See `sites.coordinates` for the landmark vectors and sites.

Choose a single grid, sign and claim in advance. Set `p = sites.draw(data, grid="axis")` or replace axis by diagonal. Supply all (source ID, proxy) tuples. Purchase only the labels in `p.indices`, at most 163, then use `p.report(labels, sign=1, departure=True)` with a mapping from indices to labels. For an inverted U set sign to −1. With `departure=True` test for departure from full slope on either arm. With `departure=False` test for an ordinary U or peak at threshold zero. The rule abstains on insufficient counts. Do not choose a different study after seeing the results.

Assume unit Lipschitz bounds. Given the full pool the errors must be centered and pairwise uncorrelated with standard deviations at most 1/128. For the ordinary U the size bound is 0.098 averaged over pools and power is at least 0.976 for both arms at height 1/2 or more. For departure the average size bound is 0.093 and average power exceeds 0.982 at deficit 1/2 or more on at least one arm. **Only the axis departure test here provides conditional size on every pool**, below 0.008. All four power statements concern one fixed model at a time. These are separate tests with no combined risk guarantee.

`sites.bounds()` uses exact marginal binomial tails and a union bound. With probability above 0.999 no site has been seen with both proxies. On that event the complete mean vector of a fixed ordinary U matches some null, constructed by `rival`. The routine `boundary_rivals` returns an alternative source table, its proxy slope, a null source table, its proxy slope, and the squared discrepancy. For diagonal departure it keeps the alternative fixed. For axis departure it keeps the null fixed. This reversal prevents uniform conditional power on typical pools even for the axis test. Tests include all five landmarks in comparing the means and verify the spacings, both signs, variance identity, rounding and input conventions.

## Unknown linear target dynamics on a fixed archive

`target.py` adds the finite-sample allowance in Appendices C.7 and D.3 to the simultaneous face procedure. At candidate time t the paid index t gives the response Y[t+1]. For an order-p model all p lags used in a regression row must also be bought. The plan charges the union of all these indices exactly once. The example uses the rows (1,2,3), fitting pair (1,6) and index set (0,1,2,3,5,6).

```python
from fractions import Fraction as F
from target import prepare_target
from shapes import turns

study = prepare_target([(1,), (0,), (-1,), (1,), (0,), (0,), (0,)], [0]*7,
    [(-1,), (0,), (1,)], b=6, sigma=F(1,4096), order=1,
    pairs=[(1,6)], rows=[1,2,3], take=3, proxy_range=(-1,1),
    decay=F(1,2), envelope=1, L=1, G=1, size=F(1,10))
plan = study.draw()
result = plan.evaluate({t: fetch(t) for t in plan.indices})
print(result.autoregression)
print(result.region.report(turns((-1,0,1))))
print(result.region.report(turns((-1,0,1), inverted=True)))
```

Here `fetch` reads a purchased label. Only the pairs, candidate rows, grid and bounds enter the study. Fix all choices using the exogenous archive alone. Take disjoint response pairs with later index exceeding earlier index by at least p+1. Distinct candidate rows may overlap the pairs. The face procedure randomizes only when `2 <= take < len(rows)` and some direction has nonzero weights. Use a single draw and a single response value for each index. An upper bound on the union size is checked before any purchase. The conservative cap can reject a design even if some draws fit the budget. Inspect `plan.indices` to read exactly the required labels, including lags. A singular Gram matrix returns `None` for the coefficient interval and retains every shape. An interval containing zero is allowed.

For conditional size assume a stationary causal solution, independent and identically distributed centered innovations independent of the complete exogenous process, second moment at most sigma squared, source inputs in the unit cube [−1,1]^d, one scalar joint proxy and valid bounds in the entire past. In particular `proxy_range` is a domain, not an empirical range. The causal inverse must satisfy |psi[j]| ≤ envelope × decay^j for every j, with 0 < decay < 1. The program cannot infer this from the archive. No excitation bound is needed for size. Small variation can prevent a useful interval. This is a small-pool implementation, with no claim that arbitrary input pairs or rows attain the path rates.

The demonstration builds one bounded trajectory per orientation. The proof treats all bounded trajectories in this example. `test_target.py` checks the two extreme initial states, 128 innovation sign vectors and both orientations (512 runs), exact projection and coefficient arithmetic, lag reuse, a skewed innovation law, singular fits, and invalid inputs.

## A prescribed turn pattern on a growing grid

`feedback.py` implements both rules in Appendix C.6. An allowed pair (e, j) gives the first sign and the number of sign changes. The set `{(-1, 1)}` describes a strict valley with an unspecified bottom. Use `{(1, 1)}` for a peak. A tie invalidates every pattern, including those with a parity restriction alone. The grid, table, margin, confidence level and feedback mode must be fixed in advance.

```python
from fractions import Fraction as F
from feedback import prepare

study = prepare(X, Z, grid, {(-1, 1)}, rho, sigma, L, G, gamma=F(1, 10))
outcome = study.decide(fetch, feedback=True, budget=b)
print(outcome.report, outcome.status, len(outcome.indices))
```

Supply source vectors in the d-dimensional cube, real proxy values and strictly increasing scalar grid levels in [−1,1]. For a lag path pass `stride=d`. For the i.i.d. case keep the default stride of one. The function `fetch(i)` must return one response from the requested archive index and have no access to future labels. As in the theorem, errors have to be centered and independent given the entire pool with variances at most sigma squared. Pairing is performed in advance, alternating the rows available for even and odd edges. The rule compares matched pairs using exact rational arithmetic. A failed search, lack of pairs or a cap reached before validation yields no report. A smaller prespecified cap preserves size and can reduce power. Do not repeat the test on the same labels to obtain a favorable report.

`study.caps.needs` gives the sufficient reservations of disjoint pairs per edge for the two modes. `study.caps.budgets` gives sufficient label budgets. Their order is one round, then feedback. The conditional probability of any false report in this test is at most gamma on every pool. Power applies to a pattern in the table with **every** adjacent increment of magnitude at least rho. Given enough disjoint pairs and the stated budget, the proof bounds the miss probability on this margin class. Theorem 7 (Appendix C.6) gives average power at least 1 − gamma by also bounding the chance of insufficient matches. That last step needs the source density and proxy assumptions, spacing of at least a sufficiently large constant times rho and neighboring score differences bounded by (2 sqrt(3) − tau) delta for fixed positive tau. The input check for disjoint source balls is weaker. A tie is always a null, and small nonzero increments need not be detected. The field `outcome.trials` counts completed search and verification walk steps only. Use `len(outcome.indices)` to count all labels, including majorities and any interrupted step. The comparison in Theorem 7 concerns the orders of the worst-case budgets. Finite sufficient constants can be large.

The script runs both rules separately on a fixed archive with 17 equally spaced points from −1 to 1. There are 2,328 rows per point, all with proxy zero. Take unit Lipschitz bounds, rho = 1/16, sigma = rho/64 and gamma = 1/10. Each label equals 10^30 + |x|/2 exactly. Both tests report a valley. One round spends its full 2,304 labels. The feedback run spends 1,124 out of a cap of 9,768. This single path checks the purchasing interface, arithmetic and stopping conditions. It does not estimate average use or show a finite worst-case improvement. The examples are separate tests, with no combined error guarantee.

`test_feedback.py` checks all 37,380 combinations of nonempty tables and strict sign sequences for three through six points. It also checks completions of proposed certificates, turn-count switches for the lower bound, elementary binomial shifts, exact pairing, abstentions, absence of repeated purchases and the numerical budgets.

