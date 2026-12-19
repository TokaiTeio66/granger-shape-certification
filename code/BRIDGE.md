# Source matching and finite confidence bounds

This note gives a finite-sample variant of the scalar-proxy comparison. It shares the one-column integration argument of Appendix B.2. For short matches it balances a rectangle of ordered pairs directly. The signed comparison in Appendix B.2, under “Correction on fresh pairs”, is available in `local_step.py`. The separate procedure in `calibration.py` and `bridge.py` uses the two-column rule below. The short-pair proof and the finite two-column procedure use different estimators. The paper proves the rate independently of these programs. This implementation uses actual match distances and quotas, accounts for all purchases, and offers explicit finite bounds. The bounds can be conservative. The program does not claim that its settings minimize interval width.

## Which risk does each result cover?

Choose a finite grid before looking at data. Let $X_i$ be the sources, $h$ a known score and $R=\sqrt3\,\delta$ the known half-width of the proxy support. Suppose that given all sources the proxies are independent. Each $U_i=1/2+(Z_i-h(X_i))/(2R)$ has a density on $[0,1]$ at least $l>0$. Whenever the two scores differ by at most $\delta$, the laws of their unit residuals have total variation distance at most $\kappa$. In the path case the conditional kernels use only their own source windows. Error moments, slope bounds, exogeneity and measurement access are those of Section 2. The score is the center of the support. It need not equal the conditional mean. A common unknown density permits $\kappa=0$.

* **given_pool** controls any false report with probability at most $\gamma$ given all sources and proxies. Average over randomized purchases and errors. The direct bias argument is valid for any supported observations under the additive mean and conditional moment assumptions. It does not use the proxy density bounds.
* **given_sources** controls any false report with probability at most $\gamma$ given the sources, averaging also over proxies. This needs the stated conditional assumptions. For each fixed model the bound holds on almost every source realization. The smaller intervals need not cover given all proxies.

The same labels and error event are shared by the two outputs. A report using the smaller intervals has only the second guarantee. Neither guarantee conditions on the realized set of purchases when resampling is used. No output is a test of interventional effects or of the curve between grid points.

## Calling the software

Run from the code directory in an environment with the dependencies in `requirements.txt`. Use this small reproducible illustration before working with new data.

```python
from fractions import Fraction as F
from random import Random
from bridge import source_plan, fixture

X, Z, Q, setting = fixture(short=True)
d = source_plan(X, Q, b=24, sigma=F(1,32), support_radius=F(1,2),
                lower=F(1,2), kappa=F(1,8), settings=[setting])
plan = d.draw(Z, gamma=F(1,10), rng=Random(17))
y = {i: 10**24 + X[i][0] + Z[i] for i in plan.indices}
out = plan.evaluate(y)
print(out.given_pool.estimates, out.given_sources.passes([0]))
```

For real use omit the demonstration seed. Provide source rows and queries as vectors in $[-1,1]^d$ and the proxies as scalars. The default score is the maximum absolute coordinate. Alternative nonnegative scores are functions of one source vector. Use exact rational inputs when possible. Exact checks use the values supplied, including all bits of a binary floating-point input. This is a numerical property. Rounding or binning the proxies generally produces a discrete conditional law and can destroy the continuous-density and permutation arguments. Do not assume the source-conditional guarantee for quantized or censored data without a justified observation model. The pool-conditional calculation still requires the stated regression and moment model for the actual measured inputs. The lower density and total variation assumptions cannot be tested by these commands. Never increase the asserted lower density or decrease the variation bound just to make an interval narrower.

1. Prepare with `source_plan` before inspecting any proxies or responses. Use at least four histories and at least two distinct queries. Choose $L,G,\sigma$ and the error budget in advance. The inputs X, Q determine their respective scores. For known varying conditional densities one may first use `thin` on a separate pass as described below.
2. Bind all proxies and draw once. Supply one observed outcome for each distinct original row in `plan.indices`. Evaluate the two results. The radius of a contrast equals its bias allowance plus the square root of the squared stochastic allowance. Use a result's `region()` to test a union of strict linear systems or a U on the original query grid. The output contrast order is consecutive differences in increasing **score** order, breaking ties by original index. The region translates them back to the original query order.
3. Never redraw after seeing outcomes or proxy matches. At most $b$ distinct labels are paid for. If the per-link allowance is less than two, use the zero estimate and the deterministic Lipschitz bound. If matching is impossible, use terminal differences with a common target interval. On failure of a short-step rectangle use the direct pool bound alone. Such fallbacks can be uninformative. Abstain if the region cannot verify the requested claim.

### Choosing the links

Use the same grid for both results. A chain connects the $m$ queries in score order. Reusing rows across the $m-1$ comparisons is allowed. Each link reserves $\lfloor b/(m-1)\rfloor$ labels. Within a link, split the ordered histories by index modulo four into low terminal, high terminal, anchor and partner groups. In a time series, one may retain every $d$th window first as in Appendix C.1 and map the returned purchase indices back to the retained windows. Use the retained sample size and cap the budget at that size. The finite conditional arguments below do not require independence between the source histories.

Default settings take the terminal tolerance $v$ from the local scale and gap terms of the rate formula. For another score supply `profile` as a `rates.Profile` with the required density pieces, or choose settings for each link without reference to observed proxies. Profile and slope computations are floating-point design aids only. The radius cutoff itself uses the exact inequality $N(c d_X)^d\le1$, with $c=8$ for short and $c=1$ for long matches. If a default positive gap is below the local scale or the purchase term has saturated, the program directly compares the terminals. A failed numerical scale calculation can also select the direct comparison. A change in them changes the design and cannot turn a rate into a confidence radius.

For an override pass one `Settings(tolerance, steps, matches, priority)` per link. A zero step count forces direct comparison. A positive count $K$ moves the first terminal up by $v$ and divides the remaining score gap into $K$ steps of positive length $\Delta\le\delta$. The centers are $s+v,\ldots,t$, each interval of width $\Delta/4$. The low and high intervals for an interior step have centers one step apart. An anchor lies in the strip from $3\Delta/8$ through $5\Delta/8$ above the lower center. In unit residual coordinates each interval has width $w=\Delta/(8R)$ and their centers are $4w$ apart.

A finite matching scale $a_j\le\Delta$ gives a short step. Partners must fit both intervals and the column score range must not exceed $\delta$. The search uses source radius $\min(N^{-1/d},a_j)/8$ and $\lceil\Delta/a_j\rceil$ cells per axis. A larger scale gives a long step with search radius $\min(N^{-1/d},a_j)$. A null entry in the list of scales permits any distinct partner for that long step. The default at $\kappa=0$ uses this option, since the long-step bias then needs no bound on match distance for its order. These choices are made from sources alone. The variance and bias certificates use the actual distances. The proof of the asymptotic rate in B.2 uses its own choice of groups, counts and scales.

`matching.disjoint` enforces joint quotas by integer maximum flow. It maximizes a common integer multiplier for relative priorities, rounding up each quota, and verifies distinct anchors and partners. Priorities default to the predicted order of counts for a supplied profile, and otherwise to equal weights. With unrestricted partners and enough rows use every eligible anchor. The direct fallback does not depend on which proxies were observed.

### Known laws and thinning

If the density ratio $r_x(u)$ to uniform is fully known, draw independent indicators with probabilities $l/r_x(U)$ using `thin(X,Z,R,l,density,score)`. Use the returned indices once and map all subsequent purchase positions back to them. Within the retained sequence use the same score with $l=1,\kappa=0$. The retained residuals are independent uniforms given all sources and the indicator vector by direct conditional integration. Prepare using retained sources and indicators only, before looking at any residual values again. If too few rows remain, abstain. In particular do not repeat thinning conditional on an unsatisfactory pool.

## Why the numerical allowances suffice

Fix one link and its source plan. In the next calculations all responses are replaced by their means. The random errors are included only at the final purchase step. The target high-minus-low source difference is estimated by the corresponding terminal difference minus the estimated changes of the nuisance mean over the successive intervals. Let $W$ be the resulting vector of row weights before label resampling. Its sum is zero, including when a step contributes no mass.

### Two deterministic calculations

A terminal with probability weights $p_i$ costs $L\sum p_i d_X(X_i,q)$ in source error. Assign equal weights to nearby sources when the support is narrow, or use the one-dimensional nearest-point volumes of proxies inside the target interval on the wide-support branch. The implementation uses the closest source in its group if the ball is empty and unweighted averaging if the restriction is empty. The exact nuisance discrepancy from the target uniform average is bounded by $G$ times the one-dimensional transport distance. Integrate the absolute discrepancy of the two quantile functions over each mass segment. The two target averages coincide for a direct link and otherwise telescope with the interior changes.

Without using any probabilistic proxy assumptions a second calculation gives a bound $B_D$. Sum the two terminal source costs and add $L$ times the sum of the absolute pair weights times their source distances. For the entire nuisance contribution add
$$
 G\int_{\mathbb R}\left|\sum_i W_i\,{\bf1}\{Z_i\le z\}\right|\,dz .
$$
The integral is the transport norm of a zero-mass signed measure on the line. The sorted cumulative sum formula follows by summation by parts and is exact. This direct bound is valid even when a planned step fails.

### Explicit column bounds

The following bounds allow products of one or two columns. For $e=1$ or $2$ independent columns with $n$ observations each, write $w_{ij}$ for the one-dimensional nearest-point masses within each column and $A_i=n^{e-1}\prod_j w_{ij}$. Suppose each $F_i$ is bounded by $M$, is $K'$-Lipschitz in sum distance inside the cells of a partition with at most $H'$ cuts per coordinate, and uses only its own row of residuals. Write $T=\sum A_i F_i$, and $I$ for the average integral under independent unit uniforms. With $c=6/l$ the bounds used are
$$
 |\mathbb E T-I|\le 4e c^e\kappa M+
 \frac{e(K'+4H'M)}{ln},\qquad
 {\rm Var}(T)\le\frac{16 e M^2 c^{2e}}n .
$$

To verify them, fix a residual and at most one other in its column. For $n\ge4$, each distance to the next residual or the boundary has survival at most $\exp(-l(n-2)t)$, hence second moment at most $2/[l(n-2)]^2$. The volume is bounded by the sum of the two distances. The conditional second moment of $nw_{ij}$ is therefore at most $32/l^2$. At $n<4$ use the unit bound on the volume. Conditional claims about continuous residuals hold almost surely.

The weighted measure for one row in one column has mass at most $c$. Interchanging two observations as in B.2 costs at most $4c\kappa$ against a unit bounded function. Replace one column at a time by the average measure, with the other factors of mass at most $c$. The average is a uniform point moved to its nearest residual. The mean displacement is at most $1/(ln)$ and a fixed cut is crossed with probability at most $2/(ln)$ by integrating the empty-interval bound. The jump in the function is bounded by $2M$. These facts give the first formula. On replacing one observation, the conditional root mean square change given that column and its replacement is at most $2 M c^{e-1}$ times the sum of the replaced point's two volumes, by deletion and insertion. Its squared expectation bound is $16 M^2 c^{2e}/n^2$. Sum the independent replacement bounds over $ne$ observations.

### Short matches

On a successful pair write $s_i$ for the sign of the anchor, $D_i=f(X_i)-f(X_i')$, and $\Gamma=g(z^+)-g(z^-)$ in the ordered high-low rectangle. Define $\Gamma_B$ by moving both coordinates to their cell centers in the $B$ by $B$ grid. Put $u=\Delta/4$ and $c_0=1/(2w^2)$. The preliminary weights on success are $P_i=c_0 A_i$. Compute nearest-point area fractions $Q_i$ over the ordered high-low rectangle among successful pairs. In a cell with totals $P_C>Q_C$, multiply each $P_i$ by $Q_C/P_C$. For $P_C<Q_C$, add $(Q_C-P_C)Q_i/Q_C$ to each weight. Otherwise keep $P_i$. The final nonnegative weights $P'_i$ sum to $Q_C$ on that cell, are bounded by $P_i+Q_i$ individually, and change the weights by $|P_C-Q_C|$ in total absolute value there. The actual pair coefficient is $s_iP'_i$.

Apply the two-column bound to
$$
 F_i=c_0{\bf1}_{\rm success}\{s_iD_i+\Gamma-\Gamma_B\}.
$$
Under uniform residuals the source piece integrates to zero by assignment symmetry and the remaining target is the uniform average of $\Gamma-\Gamma_B$. One can take $M=c_0(L\max_i d_X(X_i,X_i')+Gu/B)$, $K'=2RGc_0$ and $H'=2(B+1)$. Each coordinate of the transformation to physical proxies has slope $2R$ inside a cell.

For the observable correction add to the bias
$$
 \sum_{\rm success}|P'_i-P_i|\{L d_X(X_i,X_i')+Gu/B\}
$$
and the two transport costs for $\Gamma_B$. The latter use $G$ times the distances between the final marginal cell-center probabilities and uniform cell-center probabilities. The code sums cumulative discrepancies across successive cuts, with an arithmetic progression on empty runs. This accounts for all terms by adding and subtracting the preliminary integral of the centered function. The calculation of the random term uses every residual, including unsuccessful rows. It is never conditioned on at least one success.

### Long matches

Condition also on the partner proxies. Write $z_i'$ for the partner value and $u=\Delta/4$ for the physical width. Use the one-column bound with signed indicator $s_i$ for the high or low interval, zero outside, and
$$
 F_i=\frac{s_i}{w}\{D_i+g(Z_i)-g(z_i')\}.
$$
The uniform integral is the change of the two nuisance averages. Use the largest of $(L d_X(X_i,X_i')+G\max_z|z-z_i'|)/w$ over pairs as $M$, the maximum in $z$ over the two intervals. Use $K'=2RG/w$, $H'=4$. This covers partners whose supports do not meet the target intervals.

### Conditioning on an unordered residual sample

When $\kappa=0$ every anchor in a step has the same residual law. Given the unordered anchor values $u_j$ the assignment is a uniform permutation, independent across disjoint steps. Ties have probability zero. The code uses the general calculation if ties occur in a diagnostic input. Let $p_j$ be the residual nearest-point mass and $z_{ij}=h(X_i)+R(2u_j-1)$. Set
$$
 C_{ij}=p_j s_i(u_j)\{D_i+g(z_{ij})-g(z_i')\}/w .
$$
The estimator with mean responses is $\sum_i C_{i,\pi(i)}$. Its conditional mean is the sum of the matrix entries divided by $n$. Its variance for $n>1$ is the sum of squared entries after double centering, divided by $n-1$. To see this, subtract row and column means and add the grand mean. This changes the permutation sum by a constant. For the centered matrix, the diagonal contribution to the second moment is the squared entry sum divided by $n$. In the cross term the sum over distinct rows and distinct columns equals that same squared entry sum, since each row and column sums to zero. Divide the cross sum by $n(n-1)$. At $n=1$ the variance is zero. Double centering is an orthogonal projection, so the code bounds this variance by using the uncentered squares with each bracket replaced in absolute value by $L d_X(X_i,X_i')+G|z_{ij}-z_i'|$.

To bound the conditional mean discrepancy, fix a row. The mass $p_j/w$ in each interval sums to $m_+$ or $m_-$. The source contribution costs at most $|m_+-m_-|L d_X(X_i,X_i')$. For either interval of center $t$ and mass $m$, compare the positive empirical measure with uniform probability on that interval. The discrepancy for $g(z)-g(z_i')$ is at most
$$
 G\{m W_1(\widehat P,U_{\rm interval})+
                  |m-1|(|t-z_i'|+u/2)\}.
$$
Here $\widehat P$ is the normalized empirical measure. Omit the transport term at $m=0$. This follows by adding and subtracting $m$ times the uniform integral. Average these row bounds over the $n$ rows.

### Combining the bounds and purchases

Put $a=\gamma/[2(m-1)]$. Conditional on the sources, the long-step partner proxies and any unordered samples used in the common-law calculation, the centered step terms for one link are independent by row disjointness. Add their variance bounds and call the result $V_Z$. Add the two terminal discrepancies and all step bias and correction bounds to obtain $B_X$. The random residual term is controlled by $\sqrt{V_Z/a}$ using Chebyshev. The deterministic corrections can be evaluated at the realized proxies because their inequalities hold pointwise. We charge no event to the number of failed steps. If a short step has no success, the program drops the entire link's interior corrections and uses only the direct bound for that terminal difference. A failure of the calibrated bound on the success event is included in a failure of the unrestricted centered-sum bound.

If all nonzero entries of $W$ can be purchased, use all and put $V_Y=\sigma^2\|W\|_2^2$. Otherwise make $\ell$ pairs, the integer part of half the link allowance, by drawing from each sign independently with probabilities proportional to magnitude. The estimate is the average difference of these draws times $\|W\|_1/2$. Use the resampling second moment and variance bounds in Appendix A.2 with the actual pool oscillation bound $D_0$ to set
$$
 V_Y=\sigma^2\|W\|_2^2+
       (2\sigma^2+D_0^2/2)\frac{\|W\|_1^2}{4\ell}.
$$
A repeated index costs one label and uses its same error on every draw. All label indices are selected before purchase. Conditional on the pool, the noise and sampling term is within $\sqrt{V_Y/a}$ except with probability $a$. The reported allowances are
$$
 B_D+\sqrt{V_Y/a}\quad\text{and}\quad
 \min(B_D,B_X+\sqrt{V_Z/a})+\sqrt{V_Y/a}.
$$
The minimum is valid because $B_D$ bounds the mean contribution deterministically. The probability of any missed interval is at most $\gamma$ by a union bound over the links and the two risks per link. This uses no independence between links. The software rounds square roots outwards when forming the region. The sign of a strict inequality is checked with the exact threshold.

## A fully specified comparison

Run `python bridge.py` for two-step checks using short matches, long matches and the common-law permutation formula. Run `python bridge_example.py` for a separate three-point example. All numerical results below use a deterministic archive. They are neither draws from a continuous law nor a measurement of frequentist power.

The latter example uses $n=8192$ groups of four rows in three dimensions and queries at $-9/16,0,9/16$ sustained over the three coordinates. Set $R=1$, $l=1/4$, $\kappa=0$, $\sigma=1/512$, $L=G=1$ and $\gamma=0.10$. The first comparison is the negative endpoint minus the center and the second is the positive endpoint minus the negative endpoint. The proxy step links intervals centered at $1/16$ and $9/16$ of width $1/8$. The program uses exact rational midpoint grids. The source schedule is fixed by row index. The supplied anchor residuals are in increasing order and are deliberately aligned with that schedule.

The source $f=3\|x\|_\infty/8$ with zero proxy term gives a U. Define the rival proxy term by
$$
 g_0(z)=\frac9{16}\min\{3/8,\max(0,z-1/8)\}.
$$
The rival source is zero at all three queries and $15/128-3x_2/4$ on the additional source line $x=(5/16,x_2,0)$, $0\le x_2\le9/32$. The line slope is bounded by $3/4$ and the line values have magnitude at most $15/128$. Each line point has distance at least $5/16$ to every query. The finite assignment thus has a unit Lipschitz extension. On the declared archive, the program checks
$$
 f(X_i)=f_0(X_i)+g_0(Z_i)
$$
at all 32,768 positions. Adding the same large intercept on both sides leaves this equality intact. This is a statement about the chosen support points only. The two functions need not agree on another archive. The second rule may legitimately have a high conditional false-report probability at this archive while controlling it after averaging over the proxies.

With a cap of 32,768, 18,432 distinct rows contribute. Both estimates are $(27/128,0)$. The first allowance is approximately 0.2824975 given the whole pool and 0.1821610 given sources. The second is approximately 0.0061808 under either guarantee. The first region admits the tied null, while the second certifies a strict U. Negation verifies the peak. This controlled case does not support a conclusion about the probability of encountering these exact sources or this alignment in a time series.

### What happens near the specified archive?

There is a simple check on the permutation calculation. Under the tied rival, permute only the anchor residuals and let $v_i$ denote the second source coordinate of anchor $i$. Each of the two selected groups has 512 members. The first mean-response estimate is $3/4$ times the high group's average $v_i$ minus $3/4$ times the low group's average. Its permutation mean is zero. Its variance, by the disjoint-sample identity of Appendix D.1, is
$$
 \frac9{16}\frac2{512}\frac{\sum_i(v_i-9/64)^2}{8191}
 =\frac{2675441583}{70360154243072}.
$$
In the specified ordering the high group has $v_i=9/32$ throughout and the low group has $v_i=0$ throughout.

For a prespecified U one can test the two arms directly, using the first link estimate and the sum of both estimates. Subtract the corresponding single allowance and sum of allowances, respectively, and require both lower endpoints to be strictly positive. This follows from simultaneous coverage without any numerical feasibility search. At the stated mean responses both lower endpoints for the source-conditional rule exceed 0.0225. No resampling is needed. The two label variances are bounded by
$$
 \frac{17}{536870912},\quad \frac{2051}{2147483648}.
$$
Consequently both errors have magnitude at most 0.01 except with probability at most $10^4$ times the sum of these bounds, less than 0.01. This gives a report probability above 0.99 at that archive for the direct two-arm test, under either model. This conclusion about the statistical rule does not require a floating-point optimizer to return any particular solution.

The distinction also holds throughout some open neighborhood. Fix a unit Lipschitz extension of the rival constructed above and independent Gaussian errors of the stated variance. Each source is in the interior of the cube and each proxy is in the interior of its support. The used terminal memberships, strip memberships, anchor order and interval decisions have strictly positive clearance from their boundaries. The assignment is unchanged by small perturbations, with unrestricted partners. All active weights and the real-valued allowances before outward rounding are continuous there. One can reserve $10^{-12}$ for rounding at the displayed inequalities. Both mean-response estimates are continuous under each fixed model. The preceding strict inequalities therefore persist. Meanwhile the Gaussian divergence for the entire vector of labels between these two fixed models tends to zero. By Pinsker, in a sufficiently small neighborhood any pool-conditional rule of size 0.10 has report probability at most 0.11 at this alternative. Such a neighborhood has positive probability under independent uniform sources and residuals. Its probability may be extremely small. The separate 512-history experiment in Appendix D.1 gives power bounds averaged over pools.

## Numerical limits

The matching network and the two-dimensional area routine can take quadratic space or time on large candidate sets. Exact rational polygons can be costly. The permutation bound may use a quadratic number of terms with continuously varying scores. The test suite includes all permutations of a five-anchor sample, small exhaustive matchings, sparse grids with many bins, support errors, budget edge cases, both signs of the flat-rival example, and reuse of a five-point grid. These computations check selected implications of the analysis. The statistical assumptions must be justified independently of the software.
