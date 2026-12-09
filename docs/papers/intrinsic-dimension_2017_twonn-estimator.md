# TwoNN: intrinsic dimension from two neighbors - Facco et al., 2017

> **Title:** Estimating the intrinsic dimension of datasets by a minimal neighborhood information.  
> **Authors:** Elena Facco, Maria d'Errico, Alex Rodriguez, Alessandro Laio.  
> **Venue:** Scientific Reports **7**, article **12140**, published **22 September 2017**; DOI [10.1038/s41598-017-11873-y](https://doi.org/10.1038/s41598-017-11873-y).  
> **Affiliation:** SISSA, Department of Molecular and Statistical Biophysics, Trieste, Italy.  
> **arXiv:** [1803.06992v1](https://arxiv.org/abs/1803.06992v1), posted **19 March 2018**, the only listed version. The filename uses the earlier journal publication year.  
> **Primary sources:** [published full text at PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5610237/) and [arXiv's journal PDF](https://arxiv.org/pdf/1803.06992v1). Source locations below refer to the journal's named subsections, equations, and figures.

## TL;DR

**TwoNN** estimates a dataset's intrinsic dimension from the ratio of each point's second-nearest to nearest **other-point** distance. Under a locally homogeneous sampling model on a $d$-dimensional manifold, that ratio has a density-independent distribution, so its empirical survival curve becomes a straight line whose slope is $d$. The paper fits that line after trimming the largest 10% of ratios, then repeats the procedure on smaller, freshly recomputed neighborhoods to find scale-dependent dimension plateaus that distinguish meaningful variation from small-scale noise. This is neither a dimensionality-reduction map nor a certificate that a vector or model can be compressed to exactly the reported number of coordinates.

## Problem & motivation

### Ambient dimension can greatly exceed relevant geometric dimension

A dataset can have $D$ recorded coordinates while varying primarily along a manifold of much smaller dimension $d$. A curved two-dimensional surface can occupy three-dimensional space, and images controlled by a few physical variables can have thousands of pixel coordinates.

The intrinsic-dimension question asks how many directions are needed to describe variation **locally**, rather than how many coordinates were stored. A nonlinear manifold can have low intrinsic dimension even when no equally small linear subspace describes it.

This makes intrinsic dimension different from:

- **PCA rank or participation ratio:** these describe linear covariance structure or spectral concentration, not necessarily nonlinear manifold dimension.
- **Embedding width:** the number of components emitted by an encoder is a design choice, not an estimate of the geometry of the samples.
- **Task-adaptation parameter dimension:** the dimension of an effective parameter-update subspace concerns a learning problem in parameter space, not the nearest-neighbor geometry of observations.

TwoNN provides a scalar geometric diagnostic. It does not recover coordinates, reconstruct points, train a model, or prove that downstream task performance will survive a particular compression.

### Density and curvature interfere with neighborhood-based estimates

For locally uniform points on a $d$-dimensional space, the volume of a radius-$r$ ball grows as $r^d$. Counting points at multiple radii can therefore reveal dimension, but the counts also depend on sampling density.

Large neighborhoods can cross density gradients, manifold folds, sharp boundaries, or distinct subpopulations. The resulting estimate can reflect those effects instead of the dimension of a local tangent space.

TwoNN uses the smallest neighborhood that supports a **distance ratio**: the first two neighbors. It reduces the spatial range over which density must be approximately constant. It does not eliminate all finite-sample, boundary, curvature, or high-dimensional sampling problems.

### At sufficiently small scales, noise is also a dimension

A noisy manifold may have more dimensions in a strict support-based sense than are useful for an application. In molecular dynamics, many possible atomic motions are strongly constrained but not completely absent; sufficiently dense sampling can eventually resolve them.

The paper therefore asks two related questions:

1. What dimension is visible at the current sampling scale?
2. Is there a stable range of scales at which a smaller set of meaningful directions describes the data?

The second question motivates the block analysis. More data does not necessarily mean a lower or more practically relevant estimate.

## Key idea

### Two successive shell volumes share the same density

Let $x_i$ be a query point, $r_{i,1}$ and $r_{i,2}$ its first and second **non-self** neighbor distances, and $r_{i,0}=0$. Write $\omega_d$ for the volume of a unit ball in $d$ dimensions.

The successive local shell volumes are

$$
\Delta v_{i,\ell}
=\omega_d\left(r_{i,\ell}^{d}-r_{i,\ell-1}^{d}\right),
\qquad \ell=1,2.
$$

This is the paper's Equation 1. Under a homogeneous local Poisson-process model with density $\rho_i$, the increments have independent exponential distributions:

$$
p(\Delta v\mid\rho_i)
=\rho_i e^{-\rho_i\Delta v},
\qquad \Delta v\geq0.
$$

This is Equation 2's model. On a curved, nonuniformly sampled manifold, it is a local approximation: density must vary little within the second-neighbor scale and ball volume must be approximately proportional to $r^d$.

### Form a ratio that removes the unknown density

Define

$$
R_i=\frac{\Delta v_{i,2}}{\Delta v_{i,1}},
\qquad
\mu_i=\frac{r_{i,2}}{r_{i,1}}\geq1.
$$

The shell-volume relation gives

$$
R_i=\mu_i^d-1.
$$

For two independent exponential increments with the same rate, their ratio has density

$$
g(R)=\frac1{(1+R)^2},
\qquad R\geq0.
$$

Neither $\rho_i$ nor $\omega_d$ appears. This is the key cancellation in Equations 3-4.

Changing variables from $R$ to $\mu$ gives

$$
f(\mu\mid d)
=d\mu^{-d-1},
\qquad \mu\geq1,
$$

and

$$
F(\mu\mid d)=1-\mu^{-d},
\qquad \mu\geq1.
$$

These are Equations 5-6, with density zero and CDF zero below one. The law is the same at different local densities **if the local dimension is the same and the model assumptions hold**.

### Turn the survival curve into a slope

Equation 7 rewrites the CDF as

$$
-\log(1-F(\mu))=d\log\mu.
$$

Thus points with horizontal coordinate $a=\log\mu$ and vertical coordinate $b=-\log(1-F(\mu))$ should lie on a line through the origin with slope $d$.

The probability model can be exact while a finite-sample fitted slope is imperfect. The paper's finite estimates are not guaranteed to equal the true integer dimension.

## How it works

![Figure 1: ratio-survival fits for a periodic hypercube, Swiss roll and heavy-tailed dataset.](_assets/intrinsic-dimension_2017_twonn-estimator/ratio-cdf-and-tail-trimming.jpg)

*Original Figure 1, Facco et al. (2017).* The lower panels plot transformed ratios; gray tail points are excluded from the robust fit. The Cauchy example shows why a few large ratios can dominate an untrimmed origin-constrained regression.

### 1. Derive the ratio law explicitly

Write $V_1=\Delta v_{i,1}$ and $V_2=\Delta v_{i,2}$. For $R=V_2/V_1$, the transformation $V_2=RV_1$ contributes Jacobian $V_1$:

$$
\begin{aligned}
g(R)
&=\int_0^\infty
\rho_i^2e^{-\rho_i(1+R)v}v\,dv\\
&=\frac1{(1+R)^2}.
\end{aligned}
$$

The second change of variables has derivative
$dR/d\mu=d\mu^{d-1}$, so

$$
f(\mu)
=g(\mu^d-1)d\mu^{d-1}
=d\mu^{-d-1}.
$$

The CDF follows by integration from one. This demonstrates why no density estimate or explicit unit-ball volume is required in the actual estimator.

It also identifies the assumptions: a common local dimension, a locally homogeneous neighborhood, and a distance whose small balls have the intended geometric volume scaling. Density cancellation is not a guarantee under arbitrary metrics or arbitrarily irregular sampling.

### 2. Compute two distances per point, excluding self

Input can be an $N\times D$ real coordinate matrix or an appropriate pairwise-distance representation. For each point:

1. Exclude the entry whose index is the query itself.
2. Find the nearest and second-nearest **other** points.
3. Record $r_{i,1}>0$ and $r_{i,2}\geq r_{i,1}$.
4. Form $\mu_i=r_{i,2}/r_{i,1}$.

At least **three distinct points** are required. The self-distance is not the first neighbor; using it makes the denominator zero.

A library request for three returned entries often includes self plus two neighbors, but this depends on its API. Confirm the returned indices rather than assuming the first zero is always the only self/duplicate issue.

### 3. Sort ratios and build the empirical CDF

Let $\mu_{(j)}$ be the $j$th sorted ratio, with one-based rank $j=1,\ldots,N$. The paper assigns

$$
F_{\mathrm{emp}}(\mu_{(j)})=\frac{j}{N},
$$

and constructs

$$
a_j=\log\mu_{(j)},\qquad
b_j=-\log\left(1-\frac{j}{N}\right).
$$

The last rank has $F_{\mathrm{emp}}=1$, giving an infinite $b_N$. It cannot be included in a finite regression.

At tied ratios, rank-based plotting positions and the right-continuous empirical CDF require an explicit convention. The paper's continuous-data model assigns probability zero to exact ties; substantial quantization can invalidate that approximation.

### 4. Retain the lowest 90% of ratios, not a new 90%-sample CDF

After its initial examples, the paper discards the **10% largest $\mu$ values** and fits the first 90%. A concrete integer convention is

$$
M=\min\left(\lfloor0.9N\rfloor,N-1\right).
$$

The floor convention makes implementation explicit; the paper's central requirement is the retained fraction. Fit the ranks $j=1,\ldots,M$ but keep the CDF denominator equal to the **original $N$**.

Do **not** replace $j/N$ by $j/M$. That would redefine the CDF on a truncated distribution and is not the paper's algorithm.

Also do not discard 10% of the original coordinates before neighbor search. Trimming excludes ratios from the regression, after neighborhoods were computed using the full current dataset or block.

### 5. Fit an origin-constrained line

The paper's least-squares slope has a direct solution:

$$
\hat d_{\mathrm{OLS}}
=\frac{\sum_{j=1}^{M}a_jb_j}
{\sum_{j=1}^{M}a_j^2}.
$$

No intercept is fitted. Adding a free intercept changes the estimator; it may be useful as a diagnostic, but its slope should not be labeled as an identical reproduction.

Use stable numerical operations: compute $b_j$ as `-log1p(-j/N)`. If distances are very close, compute $\log(r_2/r_1)$ with appropriate precision; `log1p((r2-r1)/r1)` avoids some cancellation when the difference is accurately represented.

The estimate is a real number and need not be rounded to an integer. A value such as 13.4 is an empirical effective dimension, not proof of an exactly 13- or 14-dimensional smooth manifold.

### 6. Validate degenerate input explicitly

These are practical guardrails, not extra steps claimed in the original five-step algorithm:

- **Nonfinite coordinates/distances:** reject or resolve them under an explicit preprocessing policy; they must not silently enter neighbor ordering.
- **Duplicate points:** an off-diagonal zero makes $r_1=0$. Deduplication changes the sample's weighting and should be declared, not hidden by skipping all zeros.
- **Insufficient points:** require enough distinct points for two other neighbors, including within every block.
- **All ratios equal one:** all $a_j$ vanish, giving a zero denominator. The regression does not produce a meaningful finite estimate.
- **Many tied distances:** report their prevalence and investigate quantization or geometry. Artificial epsilon offsets/jitter can alter the scale and estimated dimension.
- **Precomputed distances:** check the interpretation, symmetry/diagonal convention, finite nonnegative entries, and whether entries are actual distances or squared distances.

Filtering all zero distances is not the same operation as excluding the self index. A dataset with repeated points retains repeated query weights unless the points themselves are deduplicated.

### 7. Squared distances and feature normalization can change the answer

TwoNN is exactly invariant to a common positive scaling of all distances: both distances in a ratio change by the same factor. Euclidean translation and orthogonal transformations also preserve the ratios.

It is not invariant to every distance transformation. If
$q_1=r_1^2$ and $q_2=r_2^2$, then

$$
\log(q_2/q_1)=2\log(r_2/r_1).
$$

Fitting the original vertical coordinates against this doubled horizontal coordinate yields **half** the original slope. Either take square roots, compute half the log squared-distance ratio, or explicitly apply the corresponding factor-of-two correction.

More generally, replacing a distance by its $\alpha$th power rescales the fitted dimension by $1/\alpha$. Such a transformed dissimilarity need not itself be a metric.

For unit vectors,

$$
\|u-v\|_2^2=2(1-u^\top v).
$$

Raw cosine dissimilarity is therefore proportional to squared Euclidean chord distance, not chord distance. This distinction matters when comparing estimates labeled simply as "cosine" versus "Euclidean."

Anisotropic feature scaling, whitening, nonlinear transformations, and unit-normalizing every sample alter neighborhoods. Smooth invertible changes can preserve ideal asymptotic manifold dimension while changing finite-scale estimates. Unit normalization can remove a radial degree of freedom; it is not merely a common scalar rescaling of all pairwise distances.

### 8. Understand why heavy tails hurt the regression

The OLS denominator weights a point by $a_j^2$. A very large ratio creates a large horizontal coordinate, while the empirical vertical coordinate is bounded by the finite plotting rank.

Such a point can have disproportionate leverage and greatly lower the fitted slope. In the paper's Cauchy example, trimming changes the estimate from 6.05 to 22.16, much closer to the target 20 but still not exact.

Trimming is a robustness choice validated empirically in the paper. It does not repair every boundary, mixture, correlation, metric, or density-gradient problem, and 90% should not be presented as a universally optimal threshold.

### 9. Distinguish the original regression from likelihood variants

The ratio law implies a simpler transformed distribution. For $T=\log\mu$,

$$
p_T(t)=de^{-dt},\qquad t\geq0.
$$

Under an **independent-ratio** model,

$$
\mathcal{L}(d)=d^N
\exp\left(-d\sum_{i=1}^{N}\log\mu_i\right).
$$

Maximizing it gives

$$
\hat d_{\mathrm{ML}}
=\frac{N}{\sum_i\log\mu_i}.
$$

An independent-exponential finite-sample bias correction gives

$$
\hat d_{\mathrm{corrected}}
=\frac{N-1}{\sum_i\log\mu_i}.
$$

These are useful **derived likelihood comparisons**, not the origin-constrained 90%-trimmed regression used for the paper's reported results. Later libraries expose related choices.

Ratios computed from one point cloud are not generally independent: neighboring queries can share neighbors. The independence assumption cannot be used blindly to certify standard errors.

Applying $M/\sum_{j\leq M}\log\mu_{(j)}$ to the lowest 90% without accounting for truncation is also not an equivalent likelihood implementation or the paper's regression.

### 10. Find dimension plateaus by recomputing block neighborhoods

To measure scale dependence:

1. Choose block/subsample sizes $n$, each at least three and large enough for a meaningful fit.
2. Randomly partition the dataset into blocks of size $n$, or repeatedly sample without replacement under a declared protocol.
3. **Recompute each point's two neighbors using only its own block.**
4. Perform ratio sorting, 90% trimming, and OLS separately within each block.
5. Average the block estimates to obtain $\bar d(n)$ and report their variability.
6. Repeat across $n$ and inspect stable ranges rather than selecting an isolated low value.

If a full distance matrix was saved, extract the block's submatrix and find its neighbors anew. Merely selecting rows of already computed full-dataset $(r_1,r_2)$ values does not enlarge neighborhoods and does not implement the intended scale analysis.

For block estimates $\hat d_1,\ldots,\hat d_B$,

$$
\bar d(n)=\frac1B\sum_{b=1}^{B}\hat d_b.
$$

A useful companion scale statistic is the typical second-neighbor radius,

$$
\bar r_2(n)=
\frac1{Bn}\sum_{b=1}^{B}\sum_{i=1}^{n}r_{b,i,2}.
$$

The paper plots dimension against sample count; recording actual radii makes the physical scale more interpretable. Some later implementations instead report the average of both neighbor distances.

Smaller blocks usually have larger neighbor distances. They can ignore tiny orthogonal fluctuations, but excessively small blocks can cross folds, see boundaries, or have poor statistics.

Bootstrapping point rows with replacement creates duplicate coordinates and needs special handling. Repeated subsampling without replacement avoids that particular problem. Neither procedure automatically removes serial correlation from a molecular trajectory.

### 11. Interpret noisy manifolds and heterogeneous populations

As an illustrative model, let points have two meaningful manifold coordinates plus $q$ orthogonal noise directions with standard deviation $s>0$. At distances much larger than the noise thickness, geometry can look two-dimensional; sufficiently small neighborhoods can resolve the additional directions.

The paper labels its noise parameter $\sigma$ as a **variance** but also compares it directly with length scales. To avoid conflating units, the illustration above uses $s$ explicitly as a standard deviation. The paper's numerical $\sigma$ values below are transcribed with its own notation, not silently reinterpreted as $s$.

If local dimensions differ across subpopulations, even perfect density cancellation does not create one universal dimension. Under a mixture of ideal components,

$$
1-F(\mu)=\sum_k w_k\mu^{-d_k},
\qquad \sum_k w_k=1.
$$

$w_k$ is a component weight and $d_k$ its local dimension. The log-survival curve is generally not a straight line. A single fitted slope compresses heterogeneous geometry into one number, not necessarily a weighted arithmetic mean of component dimensions.

### 12. Implementation provenance matters

| Implementation | Fit and fraction | Important distinction |
|---|---|---|
| Facco et al.'s reported algorithm | Origin-constrained empirical-CDF regression; retain the smallest 90% of ratios after the initial comparison. | Use $j/N$ from the original current sample, not a renormalized trimmed CDF. |
| [DADApy, inspected snapshot](https://github.com/sissa-data-science/DADApy/blob/947c05da90dfcffa8e642bf9ce4a238286ef2edc/dadapy/id_estimation.py) | `compute_id_2NN(algorithm="base", mu_fraction=0.9, data_fraction=1)`; origin-constrained fit in the base path. | This is a later SISSA-maintained implementation, not the exact 2017 experiment environment. Its ML branch uses $(N-1)/\sum\log\mu$. |
| [Francesco Mottes' community implementation](https://github.com/fmottes/TWO-NN/blob/ae48b074f1ee86e9524dc521fef8bb8af8343145/TwoNN/twonn_dimension.py) | Fits all finite ranks after removing the final CDF endpoint; no 90% trimming option in the inspected function. | It skips all zero distances, including duplicates, and its docstring labels the output an integer although the fitted result is floating point. This is not author-released 2017 code. |

In the inspected DADApy version, setting `mu_fraction=1` while requesting the base algorithm switches to the ML path with a printed notice. ML uses all log ratios, irrespective of the reduced prefix calculated by the helper.

For the full-data call, the returned error field is **0.0** without repeated estimates. That is a sentinel for the absence of resampling variability, not a proof that the dimension is known exactly. Its scale statistic averages both neighbor distances.

Coordinate-based DADApy subsampling recomputes neighbors. Its cached-neighbor-list path can retain only points having enough cached neighbors in the chosen subset; adequate cached coverage is therefore needed for equivalence to a fresh exact block search.

### 13. Self-authored data flow

```mermaid
flowchart TD
    X["Coordinates or declared distance matrix"] --> V["Validate finite data, duplicates and metric convention"]
    V --> P["Choose full dataset or a block"]
    P --> NN["Find two other-point neighbors inside this sample"]
    NN --> R["Ratio mu = r2 / r1"]
    R --> S["Sort all ratios and assign rank j / N"]
    S --> T["Keep lowest 90 percent; preserve original N"]
    T --> F["Fit log-ratio versus negative log survival through origin"]
    F --> D["Real-valued dimension estimate and fit diagnostics"]
    D --> B{"Additional block sizes?"}
    B -->|Yes| P
    B -->|No| O["Dimension versus scale; inspect plateaus and variability"]
```

The block loop changes the reference population for neighbor search, not just the regression's number of rows.

## Training / data

### No neural training recipe

TwoNN is a statistical estimator applied to existing point clouds. Its fitted parameter is a slope; there is no optimizer schedule, model pretraining, label loss, or learned encoder in the method itself.

The relevant reproduction choices are the dataset, distance convention, neighbor-search accuracy, retained ratio fraction, regression constraint, block sizes, and random sampling protocol.

### Synthetic tests

The **Benchmark** subsection and Figure 1 use three datasets of **2500 points**:

- A uniform hypercube with intrinsic dimension **14**, using periodic boundary conditions.
- A Swiss roll, intrinsically **two-dimensional**, embedded in three dimensions.
- A Cauchy-type dataset with target dimension **20**.

The paper describes the Cauchy dataset through a radial-norm density proportional to $1/(1+r^2)$. It should not be assumed to be a product of independently Cauchy-distributed coordinates; reproducing its exact construction requires the source generator/supplement.

Figure 2's convergence study tests dimensions **2, 5, and 10**, with dataset sizes from **20 to 25,000**. For each distribution and size it generates **200 independent dataset instances**, then averages estimates. The distributions are a periodic hypercube, Gaussian, Cauchy-type sample, and a uniform hypersphere.

Figure 3 uses **50,000 points**, a meaningful two-dimensional plane or a Gaussian distribution wrapped around a Swiss roll, and noise along **20 independent directions**. Reported noise parameters are **$\sigma=0$, $0.0001$, and $0.0002$**.

Those 200 independent synthetic instances and the real-data block analysis are different uncertainty protocols. Neither justifies treating individual fitted CDF ranks as independent observations.

### Image datasets

Per **Analysis of image datasets**:

- **ISOMAP faces:** **598** vectors with **4096** components, from **64x64** brightness images varying in pose and lighting. The expected controlling dimension is approximately **3**.
- **MNIST digit "2":** **1032** vectors with **784** components. The estimate concerns this digit subset, not the full ten-class MNIST dataset.

The paper does not train a neural image embedding for these experiments. Their large ambient coordinate counts should not be interpreted as encoder output widths.

### RNA dynamics and metric choice

The **Estimating the ID of trinucleotide AAA dynamics** subsection analyzes **9512** configurations of RNA trinucleotide AAA, sampled every **6 ns**, at **300 K**, simulated with **GROMACS 4.6.7** in explicit water.

Two distances are used:

1. RMSD between trinucleotide atom configurations.
2. Euclidean distance in time-lagged independent component analysis (**TICA**) coordinates.

These metrics reflect different representations of molecular variation. Their comparable estimates are an empirical finding, not a theorem of invariance to arbitrary coordinate transformations.

**Duration discrepancy:** the source says the trajectory lasted **57 ms**, but 9511 intervals of 6 ns imply about **57.1 microseconds**, not 57 milliseconds. The original trajectory metadata should be checked before reproducing that duration; the recap preserves the stated sampling/count and flags the inconsistent unit rather than silently rewriting the paper.

### Computational cost and reproducibility checklist

A straightforward exact implementation computes $O(N^2D)$ coordinate-distance work. It need not store all $N^2$ distances: two running minima per query are sufficient. Ratio sorting costs $O(N\log N)$ and regression is linear in retained sample count.

Dedicated neighbor-search algorithms can be much faster in suitable geometries. The Discussion describes nearly linearithmic search using dedicated algorithms, not a worst-case guarantee for arbitrary high-dimensional data. Tree-based acceleration can degrade, and approximate neighbors must be checked because the estimator is sensitive to ratios near one.

For a reproducible report, record:

- The coordinate/distance source and all preprocessing.
- Whether the metric contains square roots, periodic wrapping, alignment, whitening, or per-vector normalization.
- Self/duplicate handling and tie prevalence.
- Exact versus approximate search and its accuracy checks.
- Fraction retained, CDF plotting positions, and fit constraint.
- Block sizes, actual neighbor radii, repetitions/seeds, and handling of incomplete blocks.
- Variability across blocks or independent datasets, with correlation assumptions stated.

## Results

### Tail trimming changes the heavy-tailed benchmark

| Dataset, 2500 points | Target dimension | All finite ratios | Lowest 90% of ratios |
|---|---:|---:|---:|
| Periodic uniform hypercube | 14 | 14.09 | 13.91 |
| Swiss roll | 2 | 2.01 | 2.01 |
| Cauchy-type sample | 20 | 6.05 | 22.16 |

*Source: Benchmark subsection and Figure 1. The exact fitted numbers are reported in the text; the plotted hypercube slope is labeled approximately 14.*

Trimming barely changes the hypercube and Swiss-roll examples but substantially changes the heavy-tailed case. It brings the Cauchy estimate much closer to 20 without establishing exact recovery: **22.16 still overestimates the target**.

The difference is consistent with high-ratio leverage in the origin-constrained fit. It does not establish that every outlier distribution should be handled with precisely 10% trimming.

### Convergence and comparison with DANCo

Figure 2 reports convergence toward the target with increasing sample count for dimensions 2, 5, and 10 across its four distributions. Convergence is faster at lower dimension; Cauchy-type data have substantial variability at small sample counts even after trimming.

The main-text comparison with **DANCo** is qualitative except for approximate examples:

| Geometry | TwoNN behavior | DANCo comparison | Source |
|---|---|---|---|
| Sharp-boundary datasets | Boundary neighborhoods violate local uniformity; TwoNN can overestimate. | DANCo performs marginally better in these cases. | Benchmark subsection, after Figure 1. |
| Periodic hypercubes | Periodic wrapping reduces sharp-boundary effects, although large neighbor radii can introduce periodic-distance correlations. | No universal superiority claim follows. | Benchmark subsection. |
| Cauchy-type sample, dimension 20 | Approximately 22. | Approximately 13. | Main-text summary of supplementary benchmarks. |

The detailed supplementary benchmark tables are linked but were not independently retrieved for this recap; the comparison above uses the main text and should not be mistaken for a transcription of every supplementary result.

### Noisy manifolds: a stable plateau can be more meaningful than the full-data estimate

![Figure 3: block-size dependence reveals the two-dimensional plateau before noise dimensions become resolved.](_assets/intrinsic-dimension_2017_twonn-estimator/noise-scale-plateaus.jpg)

*Original Figure 3, Facco et al. (2017).* Larger block sizes create smaller neighbor distances and eventually reveal weak noisy directions. Both the flat and curved examples have an intermediate region near dimension two.

| Dataset | Reported noise parameter | Approximate plateau block size | Plateau dimension |
|---|---|---:|---:|
| Uniform plane with noise | $\sigma=0.0001$ or $0.0002$ | Around 1000 | 2 |
| Gaussian wrapped around Swiss roll | $\sigma=0.0002$ | Around 100 | 2 |
| Gaussian wrapped around Swiss roll | $\sigma=0.0001$ | Around 500 | 2 |

*Source: Estimating a scale-dependent intrinsic dimension subsection and Figure 3. These are approximate ranges described in the prose, not exact detected breakpoints.*

At larger block sizes, the estimated dimension rises as smaller noise scales become sampled. At excessively small sizes, the estimate can instead be distorted by insufficient local sampling.

The paper's qualitative remark that two points lie on a line does not define a usable TwoNN estimate for two samples: two non-self neighbors require at least three distinct points.

### Faces and handwritten digits

![Figure 4: face and MNIST digit-subset dimension versus block size.](_assets/intrinsic-dimension_2017_twonn-estimator/face-and-mnist-dimension.jpg)

*Original Figure 4, Facco et al. (2017).* The plateau, not necessarily the full-data endpoint, is used to identify relevant dimension.

| Dataset | Samples | Recorded coordinates | Plateau block sizes | Reported dimension |
|---|---:|---:|---|---:|
| ISOMAP faces | 598 | 4096 | Greater than roughly 400 | 3.5 |
| MNIST handwritten "2" | 1032 | 784 | Roughly 300-500 | 13.4 |

*Source: Analysis of image datasets and Figure 4.*

The face result is somewhat above the expected three controlling variables; the paper describes it as consistent with the expected geometry, not as an exact integer recovery or a formally specified confidence test.

For the digit subset, prior estimates cited by the paper lie between **12 and 14**. The whole-dataset estimate is higher than the plateau and is interpreted as resolving additional noisy variation. The result is not the intrinsic dimension of all MNIST classes.

### RNA: comparable metrics, but text and figure rounding differ

![Figure 5: RNA dimension increases with block size under RMSD and TICA distances.](_assets/intrinsic-dimension_2017_twonn-estimator/rna-rmsd-tica-dimension.jpg)

*Original Figure 5, Facco et al. (2017).* Panel A is RMSD; panel B is TICA. The curves continue rising across the tested range rather than showing a perfectly flat full-data plateau.

| Metric | Approximate full-data value described in text | Horizontal reference labeled in Figure 5 |
|---|---:|---:|
| RMSD | About 9.5 | 9.7 |
| TICA | About 8.5 | 8.6 |

*Source: Estimating the ID of trinucleotide AAA dynamics subsection and Figure 5. The main text reports the approximate pair 9.5/8.5; the metric assignment follows the figure's ordering and relative levels.*

The results support comparable effective dimensions under these two metric choices, differing by about one dimension. They do not establish exact metric invariance or a known asymptotic limit. The paper suggests further extrapolation could refine the estimate but does not report a fitted extrapolated value.

## Limitations & follow-ups

### Locality reduces assumptions; it does not remove them

TwoNN only needs density approximately constant out to the second neighbor, but that radius can still be large in a sparse high-dimensional sample. Sharp boundaries, close manifold folds, strongly varying density, and nonlocal metrics can violate the derivation.

Periodic wrapping is appropriate only when it matches the data's actual geometry. It is not a general fix that can be added to arbitrary nonperiodic observations.

### A plateau is an empirical scale diagnostic

A flat range can indicate meaningful soft directions, but noisy curves, undersampling, mixtures, or limited block-size coverage can produce ambiguous apparent plateaus. Report the curve and its variability rather than selecting one favorable scalar.

An absence of a clear plateau is informative. Do not report a confidently identified "true dimension" merely because the algorithm returns a number.

### Correlation and heterogeneity complicate uncertainty

Overlapping neighborhoods make per-point ratios dependent. Adjacent molecular configurations can also be serially correlated despite thinning. Standard OLS covariance formulas, independent-exponential likelihood intervals, and resampling summaries are not automatically calibrated uncertainty statements for these datasets.

Mixtures of dimensions bend the transformed survival curve. Stratified or explicitly local analyses can be preferable, but a per-point reciprocal log ratio is not a reliable local-dimension estimator from one observation.

### Metric and numerical conventions are scientific choices

Squared distances halve the naive slope; cosine dissimilarity has the same issue on unit-normalized vectors. Duplicates, ties, finite precision, and preprocessing can change results substantially.

Approximate search should be checked against exact neighbors on representative samples. Incorrect first/second neighbors can bias ratios in either direction; a fast returned value is not evidence of a valid estimate.

### Dimension is not a reconstruction or task-performance guarantee

A scalar estimate does not supply a globally valid low-dimensional chart, prove linear rank, choose a safe bottleneck, or determine the rank of a useful parameter update. These questions require separate reconstruction, representation, or task-level tests.

[Matryoshka Representation Learning](representation_2022_matryoshka-learning.md) trains useful prefixes of a representation. It addresses deployed feature capacity, not the same estimation problem as TwoNN, and a TwoNN plateau should not automatically be converted into an MRL width.

### Later implementations and related estimators

[DADApy](https://github.com/sissa-data-science/DADApy) incorporates TwoNN and other data-geometry tools. Its explicit method choices, resampling paths, and return conventions should be checked rather than assuming every function named TwoNN reproduces the 2017 plots.

[Levina and Bickel's maximum-likelihood estimator](https://papers.nips.cc/paper_files/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html) uses larger nearest-neighbor neighborhoods to estimate dimension. [DANCo](https://doi.org/10.1016/j.patcog.2014.02.013) combines distance and angle concentration and is the comparator discussed in this paper; the main-text evidence favors different methods under different geometries.

The next distinct question in the broader intrinsic-dimension literature is task adaptation in parameter space, as in [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](intrinsic-dimension_2020_lm-finetuning.md). That quantity should not be equated with the dimension of a hidden-state or pixel point cloud.

## Links

- **arXiv:** [abs, v1](https://arxiv.org/abs/1803.06992v1) | [PDF, v1](https://arxiv.org/pdf/1803.06992v1). arXiv HTML is unavailable for this version; [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC5610237/) supplies the published HTML.
- **Published paper / DOI:** [Scientific Reports](https://www.nature.com/articles/s41598-017-11873-y) | [DOI](https://doi.org/10.1038/s41598-017-11873-y).
- **Supplement:** [published supplementary information](https://pmc.ncbi.nlm.nih.gov/articles/instance/5610237/bin/41598_2017_11873_MOESM1_ESM.pdf). This retrieval returned an HTML response rather than a PDF; unchecked supplementary tables are not used for numerical claims.
- **Code:** [DADApy](https://github.com/sissa-data-science/DADApy), a later SISSA-maintained implementation | [inspected snapshot](https://github.com/sissa-data-science/DADApy/tree/947c05da90dfcffa8e642bf9ce4a238286ef2edc).
- **Alternative community code:** [fmottes/TWO-NN](https://github.com/fmottes/TWO-NN) | [inspected snapshot](https://github.com/fmottes/TWO-NN/tree/ae48b074f1ee86e9524dc521fef8bb8af8343145). This is not the original authors' 2017 code.
- **Hugging Face:** not applicable; this paper does not release a neural checkpoint.
- **Project page:** [DADApy documentation](https://dadapy.readthedocs.io/), for later software rather than the original experiment environment.
- **Blog posts / talks / videos:** no secondary blog or recording used for numerical claims.
- **OpenReview / venue page:** [Scientific Reports article](https://www.nature.com/articles/s41598-017-11873-y).
- **Papers-with-Code:** not used as a primary source.
- **Figure provenance:** [Figure 1](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/5e24/5610237/b0986c9f43a8/41598_2017_11873_Fig1_HTML.jpg), [Figure 3](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/5e24/5610237/d7c8a043c4c0/41598_2017_11873_Fig3_HTML.jpg), [Figure 4](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/5e24/5610237/facb2e8bc45d/41598_2017_11873_Fig4_HTML.jpg), [Figure 5](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/5e24/5610237/a1fc47aa4b4d/41598_2017_11873_Fig5_HTML.jpg).
- **Figure attribution:** reproduced from Facco et al. (2017), copyright the authors, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original figure content is unchanged; explanatory Markdown captions are new.
- **Related:** [Matryoshka Representation Learning](representation_2022_matryoshka-learning.md), [Levina-Bickel MLE](https://papers.nips.cc/paper_files/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html), [DANCo](https://doi.org/10.1016/j.patcog.2014.02.013), [intrinsic dimension of language-model finetuning](intrinsic-dimension_2020_lm-finetuning.md).

**BibTeX:**

```bibtex
@article{facco2017twonn,
  title = {Estimating the intrinsic dimension of datasets by a minimal
           neighborhood information},
  author = {Facco, Elena and d'Errico, Maria and Rodriguez, Alex
            and Laio, Alessandro},
  journal = {Scientific Reports},
  volume = {7},
  pages = {12140},
  year = {2017},
  doi = {10.1038/s41598-017-11873-y},
  eprint = {1803.06992},
  archivePrefix = {arXiv}
}
```
