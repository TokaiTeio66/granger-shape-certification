# Which Shapes Can a Proxy Hide?
## Certification on Finite Sets in Additive Granger Models

This repository reproduces the numerical examples in *Which Shapes Can a Proxy Hide? Certification on Finite Sets in Additive Granger Models*.

The finite-set examples ask when labels can certify a shape constraint and how much prediction accuracy can be lost by deleting a source. The code includes tests on nonuniform grids, exact certificate checks and Gaussian power calculations. Start with [INDEX.csv](INDEX.csv) to find a paper item by page or number. [DATA.md](DATA.md) explains the columns, the test cases and where each file comes from.

### Data and code availability

All finite examples are specified by formulas, finite grids, seeded selections or explicit constructed histories. The inputs and their generators are in `inputs/` and `code/`. [The equal-mean archive](results/bridge-means.csv) gives the actual 32,768 rows used in the matched comparison. Large analytic designs are specified by their distributions and integration parameters. The paper uses no external time series, pretrained parameters or proprietary data. The computations run locally without a language model.

For a first check of the main distinction, see [finite_shapes.csv](results/finite_shapes.csv). On five fixed symmetric levels with the three-lag radius proxy and noise power 2, the rows for minimum, convexity and increase have loss powers 7, 6 and 5, respectively. [The unit-test grids](inputs/test-grids.csv) exercise additional spacings. The proofs give the general statements and their assumptions.

### Quick verification

From the repository root, run

```sh
python -B reproduce.py --check
```

This requires only the Python standard library. It checks the SHA-256 manifest and then verifies the archived lower and upper endpoints of all 171 lattice intervals using integer and rational arithmetic. No solver is required for this step. Keep assertions enabled.

### Reproduce the computations

Use a clean Python environment. The reference run used 64-bit CPython 3.14.7 on Windows. Binary wheels are convenient for the four dependencies. The full numerical run needs no TeX installation.

```sh
python -m pip install -r code/requirements.txt
python -B reproduce.py
```

The runner creates a fresh `replay-*` directory under the current working directory. To choose its name, add `--out my_new_directory` and give a path that does not yet exist. Outputs include `summary.json`, command logs, freshly generated datasets, tests, numerical checks and graphics. The reference files are checked before and after a run. The numerical calculations and tests use no network access once dependencies are installed.

* The runner executes 198 unit tests, 23 calculation and demonstration programs, and the four drawing programs. It also exports all tables and finite input files.
* It recomputes 78 divergence intervals, 171 finite-lattice intervals and 18 design rows for Table 8. Recomputed enclosures must intersect the archived intervals. Solver iterates can differ by platform. The independent rational verification always uses the archived vectors and bounds together.
* It checks the second numerical integration, exact row-by-row identities, program traces and the seeded Gaussian simulation. Table 8 uses deterministic integration. The simulation is a separate diagnostic.
* The summary distinguishes numerical checks from byte comparisons. Inspect any entries in `console_text_differences` and `reference_checks_differ`. Fonts, floating-point libraries and PDF metadata can affect some output bytes. Command logs contain real outputs from the current run.

### Figures and optional PDF checks

The exact four figures used in the manuscript are in `paper/`. The independent build products, vector paths, labels and previews are in `figures/`. If Tectonic is available, use `--tex` to compile new panel PDFs. The reference build used Tectonic 0.17.0. An initial TeX run may need to cache packages. The `--only-cached` option restricts Tectonic to an existing cache.

An additional, optional check compares 201 plotted coordinates to the separately supplied manuscript PDF. Install PyMuPDF for this check only. The reference graphics check used PyMuPDF 2.2. Path indexing is specific to this PDF and renderer. Replace the example path below with the location of the original submission PDF.

```sh
python -m pip install PyMuPDF
python -B reproduce.py --tex --pdf ../review.pdf
```

The option `--pdf` also works without `--tex`. The file [plot-check.json](results/plot-check.json) records the expected manuscript hash and path indices. Its tolerances describe positions on the rendered page.

### Directory guide

| Directory | Contents |
| --- | --- |
| [code](code/) | Original 54 Python files including 20 test modules, pinned requirements, three primary result files, [method examples](code/README.md) and [matched-pair calculations](code/BRIDGE.md) |
| [inputs](inputs/) | Explicit design rows, grids, contrasts and seeded purchase records exported by [export_inputs.py](checks/export_inputs.py) |
| [results](results/) | Reference outputs, test log, rational certificates, independent integrations, simulation, numerical traces and additional finite checks |
| [figures](figures/) | Source layers, labels, builds and previews for Figures 1 to 4 |
| [tables](tables/) | CSV exports of Tables 1 to 8 and two additional mathematical displays |
| [checks](checks/) | Reproducible integrity checks, input exporters and diagnostic code |
| [paper](paper/) | Table bodies, formula excerpts and the four original figures used as reference inputs. |

The original method guide in `code/` describes commands relative to that directory. Some of its individual scripts overwrite generated files when called directly. Use the root runner to work on copies. The optional alignment hook mentioned in the plotting scripts is disabled during reproduction. It has no role in the calculations or the figures.

### Reference material

The files in [paper/](paper/) contain only the parts of the manuscript read by the verification programs. The two source hashes in the geometry and integer-grid checks refer to the included excerpts. The numerical results are unchanged. The complete manuscript and the optional PDF used for the page-coordinate check are separate from this repository.

Keep the original line endings when copying files. The SHA-256 manifest checks bytes, including line endings.

### Scope

Constructed histories illustrate specific distinctions between rules. No frequency of disagreement in an observational population is inferred from them. The finite checks verify the reported calculations within the stated assumptions. Mathematical proofs remain in the manuscript.
