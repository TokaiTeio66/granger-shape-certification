# Data dictionary and provenance

All inputs are defined by the mathematical examples and included generators. No observation from an external repository is required. [INDEX.csv](INDEX.csv) maps pages to files. Its path columns contain space-separated relative paths. Paths in this archive contain no spaces.

## Reading conventions

Files use UTF-8. CSV has a header, comma delimiters and quoted fields. Unless a display uses one-based indexing, code indices start at zero. Rational numbers such as `1/16` and very large integers are exact text. Read them with `fractions.Fraction` or an arbitrary-precision integer parser. Automatic conversion by a spreadsheet may turn fractions into dates or round a large intercept. Vector and family fields in test traces use Python representations for inspection. The programs construct those objects directly. No evaluation of CSV text is required.

All coordinates and means use the dimensionless units of the paper. Probabilities are fractions of one. N counts histories, b counts distinct purchased labels, d is dimension, m counts sites, and sigma is the noise standard deviation or its bound for the example. A purchased label is observed once even when a sampling plan reuses the index. The exported programs show counterfactual alternatives for comparison. Methods only use the observations selected by their own plans.

## Three primary result tables

| File | Rows | Keys and values |
| --- | ---: | --- |
| `code/divergence.csv` | 78 | N, log2_N, p (the exponent u), null. The three null codes are zero, ramp (fixed), and isolated (pool-specific). Figure 2 uses the last two. |
| `code/enclosures.csv` | 171 | width, tau, b, name and lam. The three pairs (width,tau) are (0,1) for exact radius, (1/8,1) for noisy radius and (1/8,0) for return. 120 cap/contrast settings and 51 imbalance settings include repeated limiting contrasts. |
| `code/power.csv` | 18 | N, b, design. Each of the nine printed rows in Table 8 combines two designs. counts are left/center/right or a mixture. false_at_tie uses the specified null (0,rho). power, abstain and wrong_sign are disjoint outcomes at (rho,rho). |

The first two tables store exact rational endpoints in lower and upper, the floating midpoint in value and interval width in gap. The solver status describes a numerical proposal. Feasibility checks establish the enclosures. The large values of N in Figure 2 are integration parameters. The calculation does not draw and store N histories.

For Table 8, `minimax_variance` minimizes the larger arm variance among the specified group-mean comparisons. The uniform rule samples without replacement. The reported probabilities use deterministic quadrature over Gaussian errors. Missing groups lead to abstention. The script `power.py` prints CSV to standard output. The runners compare its output directly with the archived values.

## Inputs and display exports

[export_inputs.py](checks/export_inputs.py) materializes 15 readable files under `inputs/`. They are reproducible exports of fixed designs and seeded examples. Rerunning the original programs does not require feeding these exports back into their generators.

| File stem | Rows | Interpretation |
| --- | ---: | --- |
| order-signs | 15 | Three sign patterns across five sustained levels in Figure 1, with zero-threshold exponents |
| cost-curves | 3 | Knots for the three piecewise linear exponent curves in Figure 2a |
| fold-knots | 50 | Symmetric piecewise linear knots for Figure 3. shown indicates the plotted right arm |
| lattice | 486 | 162 (x1,x2,proxy) rows in each of the three Figure 4 designs |
| lattice-jobs | 171 | Optimization settings and contrast vectors in Table 6 query order. lambda is lam in the output |
| power-pools | 168 | Three pools of 24, 48 and 96 histories. A common proxy and the center mean are set to zero without loss for these contrasts |
| power-counts | 600 | Feasible count triples, exact probability mass for uniform sampling, chosen-rule indicator and missing-group indicator |
| test-grids | 30 | The second set of 3, 5, 7, 9 and 11 site examples, including nonuniform spacings from test_finite_shapes.py |
| allocation | 24 | Pre-purchase illustration with three hypothetical responses, b = 16, seed 42 and ten distinct purchases |
| target-path | 7 | Source, proxy, paid index indicator, lagged value and two signed target paths. The recursion starts at zero |
| local-step | 40 | Pilot and fresh matched rows, signed weights and constructed responses. Zero weights cost no label |
| four-rows | 16 | Four alternatives of Table 7 evaluated on four rows each. This file uses one-based row and alternative numbers |
| feedback | 39,576 | The 17-site example. Orders start at 1 for each procedure. Blank cells denote unpurchased rows |
| bridge-purchases | 18,432 | Selected indices and constructed responses with intercept 10^21. Join on row to results/bridge-means.csv. Seed 709 |
| known-law | 8,192 | The six-atom demonstration, realized deterministic sequence, two proxy coordinates, paid indicator and labels. Seed 21 |

`tables/table-1.csv` through `table-8.csv` are direct transcriptions of the LaTeX table bodies in `paper/`. The extra risk definitions and history bounds are unnumbered displays. Table 3 retains cross-reference commands. Table 8 retains its printed rounding. For computation use the three primary CSV files. Analytic rates and model specifications are distinct from numerical outputs.

## Independent checks and traces

The archive contains the recorded results and portable versions of the checks. The full runner records all new results separately.

| File under results/ | What the entries measure |
| --- | --- |
| config.json | Power and binary-proxy parameters, labels and design names |
| numbers.json | Recomputed exponents, fixed-orientation counts, D.1 bounds, D.2 rounding and D.3 diagnostics |
| correlation.csv | 18 calculations by the independent correlation integral in test_power.py |
| simulation.csv | Diagnostic frequencies on 18 designs. missing is the fraction of replicates missing a group |
| finite_shapes.csv | 30 evaluations on evenly spaced sites. Compare with inputs/test-grids.csv for the second set of spacings. noise_power is the exponent in delta = rho^noise_power. The loss and logarithmic powers describe orders |
| bridge-means.csv | 32,768 constructed rows with three coordinates, proxy z, U mean and the source-plus-proxy components of the tied rival. U_minus_tied is zero as a rational number in every row |
| direct-lp.csv | 144 older-coordinate checks and 75 lag-distance checks with computed and direct values and the test's decimal places |
| crossings.csv | 579 trace rows for the folded and refined systems. Each shift has reduced and full prices. A zero-shift case has blank shift fields |
| face-weights.csv | 60 direction weights and bias endpoints from the four-row and paid-lag examples |
| target-root-trace.csv | 23 grouped calls by test, location and rational argument. The calls column totals 1,121. The two squared slacks check the upper rounding and previous grid value |
| enumeration.csv | Counts of 39,050 shape checks, 37,380 acceptance-table and sign cases, and 568 directed graphs. Event fields describe how the counts were captured |
| test-runs.csv | Ten instrumented test methods, selected integer counters, outcomes and source hashes |
| tests/unittest.txt | Complete reference log of 198 tests. Timings vary |
| console/ | Text output from the 23 calculation and example programs. Filenames follow the Python module names |
| extra/ | Additional finite checks on cycles, signs, motion, folded scores, offsets, transport and calibration. Step 8 is the deliberately misscaled negative control. Step 4 is the prescribed scale |

For the binary comparison in Appendix D.1, `numbers.json` evaluates the conservative displayed bound. `console/sites.txt` uses a tighter binomial tail computation. These give slightly different valid bounds. The trial comparisons in the paper use the stated conservative values.

## Simulation records

The simulation uses one NumPy generator initialized with 20261220, visits designs in the order of `code/power.csv`, and uses 40 chunks of 5,000 replicates per design. Boundary and alternative decisions within a replicate share the same errors. The original calculation retained the 18 summaries. A replay with the same generator exported the individual decision flags and exactly reproduced those summaries. The seed, distribution and generation logic are in [verify_numbers.py](checks/verify_numbers.py). No trained model or observed dataset enters the simulation.

Load `results/trial_flags.npy` with `numpy.load(path, allow_pickle=False)`. Its shape is (18, 200000), its type is uint8, and a row corresponds to the same row in `simulation.csv`. The following masks recover the recorded events.

| Mask | Meaning when set |
| ---: | --- |
| 1 | A group was missing |
| 2 | U reported at the boundary |
| 4 | Peak reported at the boundary |
| 8 | U reported at the alternative |
| 16 | Peak reported at the alternative |

For an array row f, `(f & 6) != 0` is a false boundary report, `(f & 8) != 0` is correct detection, and `(f & 24) == 0` is abstention under the alternative. Error draws are regenerated by the script. The 3.6 million simulated outcomes serve only as a cross-check of the integrations.

## Rechecking numerical certificates and graphics

The 171 newline-delimited objects in `results/lattice-vectors.jsonl` are ordered like `code/enclosures.csv`. Each key contains width times 8, tau, b, contrast name and lambda times 16. The integers in f, g, w and the sparse transport arcs use scale 10^12. The verifier first rescales a candidate to the archived lower endpoint, then checks Lipschitz and energy constraints. For the upper endpoint it balances transport and constructs an explicit mask. `results/lattice-check.json` reports exact slacks. Run `python -B reproduce.py --check` to repeat that verification without a solver.

Graphics stems are orders, paircost, folds and contrasts in figure order. Under `figures/`, each stem has a TeX label layer, a paths-only PDF, a combined PDF, an editable SVG and a PNG preview. The reference build and the panels actually used under `paper/` can have different PDF identifiers and metadata. The recorded text and 180 dpi pixels agree. The optional `checks/plot.py` verifies the positions in the submitted PDF and records its tolerance in PDF points.
