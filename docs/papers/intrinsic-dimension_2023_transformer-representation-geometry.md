# The geometry of transformer representations - Valeriani et al., 2023

> **Title:** The geometry of hidden representations of large transformer models.  
> **arXiv:** [2302.00294v2](https://arxiv.org/abs/2302.00294v2), revised 30 October 2023; first posted 1 February 2023.  
> **Venue:** NeurIPS 2023, *Advances in Neural Information Processing Systems* 36, pages 51234-51252; [proceedings record](https://papers.nips.cc/paper_files/paper/2023/hash/a0e66093d7168b40246af1cddc025daa-Abstract-Conference.html).  
> **Authors:** Lucrezia Valeriani, Diego Doimo, Francesca Cuturello, Alessandro Laio, Alessio Ansuini, Alberto Cazzaniga. Valeriani and Doimo contributed equally.  
> **Affiliations:** AREA Science Park, University of Trieste, SISSA, and ICTP, Trieste, Italy.  
> **Sources:** [versioned HTML](https://arxiv.org/html/2302.00294v2), [versioned PDF](https://arxiv.org/pdf/2302.00294v2), and the [authors' code snapshot](https://github.com/diegodoimo/geometry_representations/tree/05a2e2a9594d796ce0774e7002c5ee129fdd18f7). Section and figure references below refer to arXiv v2, including Appendices A-E. The main experiments concern protein language models and image transformers; natural-language LLMs appear in a preliminary appendix.

## TL;DR

Valeriani et al. measure how **intrinsic dimension and nearest-neighbor relationships change across transformer layers**, finding an early expansion followed by compression into representations whose neighbors better reflect protein homology or image classes. In ESM-2 protein models, the useful representations occupy a broad low-dimensional plateau; in larger image GPT models, they occur near a local dimension minimum after the first peak. This suggests a label-free way to shortlist feature-extraction layers, subsequently validated with labels, without training an additional representation model. It is an empirical relationship for particular pooled representations and datasets, not a theorem that the lowest-dimensional layer always has the best semantics or a measurement of every LLM's hidden-state dimension.

## Problem & motivation

### Why should the last layer be the best feature extractor?

A self-supervised transformer is optimized to predict missing or future tokens, not necessarily to place semantically equivalent **whole examples** near each other in Euclidean space. Late layers must support that token-level prediction objective. Intermediate layers may therefore expose biological relationships or object classes more directly than the final hidden layer.

This matters operationally: a frozen model can supply many candidate embeddings, one per layer. Choosing the final layer by convention can throw away useful information even when no further training is possible.

The paper asks three connected questions:

1. How does the geometry of the dataset representation change with depth, even when every hidden layer has the same tensor shape?
2. Do geometric changes coincide with changes in which examples are neighbors?
3. Can a geometric statistic computed **without task labels** identify layers where downstream labels are particularly well organized?

### Equal width does not mean equal geometric complexity

For a fixed model, each sequence position has the same hidden width throughout the transformer. That width is an ambient coordinate count; the observed examples may vary along far fewer effective directions.

In the paper's main protein experiments, hidden widths range from **480 to 2560**, while the compressed-region TwoNN estimates lie around **5-7** (per Appendix A, Table 1, and Section 3.1). These quantities describe different things: the former is a model tensor dimension, the latter an estimate from distances among **mean-pooled protein representations**.

Nor is geometric dimension the same as the number of linear principal components needed to explain a fixed variance fraction. A curved low-dimensional manifold can occupy many linear directions.

Finally, this is not [intrinsic dimension of finetuning](intrinsic-dimension_2020_lm-finetuning.md). That work counts coordinates needed to optimize a task-specific weight update. Here the network weights are frozen and the objects being measured are sample representations.

### Main scope, and the natural-language qualification

Most evidence comes from **ESM-2**, trained on protein sequences, and **iGPT**, trained to predict quantized image pixels. These provide very different data domains with comparable transformer stacks and self-supervised objectives.

The authors also examine other protein models, pooling and extraction choices, neighborhood sizes, and training checkpoints. Appendix E adds a preliminary **Llama-2-70B / Stanford Sentiment Treebank** example. It supports a more complicated multi-peak profile, not a universal two-peak rule for text LLMs.

## Key idea

### Measure geometry, rearrangement, and semantic organization separately

For a dataset of $N$ examples, let

$$
X^{(\ell)}
=
\begin{bmatrix}
(x_1^{(\ell)})^\top\\
\vdots\\
(x_N^{(\ell)})^\top
\end{bmatrix}
\in\mathbb{R}^{N\times D}
$$

be the pooled representations at layer $\ell$, with hidden width $D$. The paper builds three depth profiles:

1. **Intrinsic dimension** $\widehat d_\ell$, inferred from first- and second-neighbor distance ratios using [TwoNN](intrinsic-dimension_2017_twonn-estimator.md).
2. **Interlayer neighborhood overlap** $\chi_k^{\ell,m}$, the fraction of $k$ nearest neighbors shared between two layers.
3. **Label overlap** $\chi_k^{\ell,\mathrm{gt}}$, the fraction of neighbors with the same semantic label.

Only the third requires labels. The proposed selection principle is to use the first profile to find a promising region and use the third to demonstrate that this region is semantically useful.

### Geometry from minimal local distances

Let $r_{i,1}^{(\ell)}$ and $r_{i,2}^{(\ell)}$ be the distances from example $i$ to its nearest and second-nearest **other examples**. Define

$$
\mu_i^{(\ell)}
=
\frac{r_{i,2}^{(\ell)}}{r_{i,1}^{(\ell)}}\geq 1.
$$

Under the locally uniform sampling assumptions of TwoNN, the density and cumulative distribution of $\mu$ are

$$
p(\mu\mid d)=d\mu^{-d-1},
\qquad
F(\mu\mid d)=1-\mu^{-d},
\qquad \mu\geq1.
$$

Consequently,

$$
-\log(1-F(\mu))=d\log\mu.
$$

The slope of this relation estimates dimension. The unknown local density cancels from the ratio distribution, which is why the statistic can compare regions with different sampling densities. This cancellation still depends on density being approximately constant **within the small neighborhood used at each point**; it does not make the estimator assumption-free.

### Neighbor identity connects geometry to meaning

Let $\mathcal N_k^{(\ell)}(i)$ contain the $k$ nearest eligible neighbors of example $i$ at layer $\ell$. For aligned examples in two layers,

$$
\chi_k^{\ell,m}
=
\frac{1}{Nk}
\sum_{i=1}^{N}
\left|
\mathcal N_k^{(\ell)}(i)
\cap
\mathcal N_k^{(m)}(i)
\right|.
$$

With semantic labels $y_i$, the corresponding label statistic is

$$
\chi_k^{\ell,\mathrm{gt}}
=
\frac{1}{Nk}
\sum_{i=1}^{N}
\sum_{j\in\mathcal N_k^{(\ell)}(i)}
\mathbf 1[y_i=y_j].
$$

Both lie between zero and one, but they answer different questions. A high interlayer overlap means neighborhoods are stable, not necessarily meaningful; a high label overlap means local neighbors agree with the chosen label taxonomy.

### The computational interpretation

The authors interpret the observed profiles as a sequence of **expansion, compression into abstract features, and decoding toward the self-supervised output task**. This resembles an autoencoder's organization but is not an explicit autoencoder architecture or a newly trained bottleneck.

Crucially, the candidate layer is a **post-expansion local minimum or plateau**, not necessarily the global minimum. An input representation can be geometrically simple while lacking the desired semantic organization.

## How it works

### 1. Extract one vector per example at each layer

For example $i$ with sequence length $T_i$, write its selected token activations as

$$
H_i^{(\ell)}\in\mathbb{R}^{T_i\times D}.
$$

The paper takes representations after the first normalization layer of each transformer block, then pools along the token axis:

$$
x_i^{(\ell)}
=
\frac{1}{T_i}
\sum_{t=1}^{T_i} H_{i,t}^{(\ell)}
\in\mathbb{R}^{D}.
$$

For variable-length proteins, this makes distances between different sequences well defined without aligning their token matrices. For images, it avoids computing distances in the much larger flattened token-by-channel space.

This is **mean pooling**, not final-token extraction, maximum pooling, concatenation of tokens, or a separately trained projection. It also does not imply per-example unit normalization: the reported analysis uses Euclidean distances among the selected pooled activations.

The exact extraction point matters. The inspected iGPT implementation returns `x_norm` immediately before attention inside each block, averages it over tokens, and additionally records a final-normalized pooled representation. Its layer index therefore should not be casually equated with an arbitrary model library's post-block hidden-state index. Padding masks and treatment of special tokens must be recorded when reproducing protein extraction; the public image-focused scripts are not a complete specification of every protein preprocessing choice.

```mermaid
flowchart TD
    A["Fixed examples in a fixed order"] --> B["Frozen pretrained transformer"]
    B --> C["Selected activations at every block: tokens x width"]
    C --> D["Mean pool tokens: one vector per example"]
    D --> E["Euclidean nearest neighbors at each depth"]
    E --> F["TwoNN dimension at several sample scales"]
    E --> G["Overlap of neighbor identities between layers"]
    F --> H["Find post-peak minimum or low-ID plateau without labels"]
    G --> H
    H --> I["Candidate layers for feature extraction"]
    E --> J["Label overlap and remote-homology checks"]
    K["Labels used only for semantic evaluation"] --> J
    J --> L["Test whether candidate region preserves useful semantics"]
    I --> L
```

The diagram separates label-free geometric selection from label-dependent evaluation. The paper does not train a classifier to discover its principal ID profiles.

### 2. Compute Euclidean neighbors with consistent sample identity

At layer $\ell$, the metric is

$$
\delta_{ij}^{(\ell)}
=
\left\|x_i^{(\ell)}-x_j^{(\ell)}\right\|_2.
$$

Exclude self-neighbors by **example identity**. Two different examples can share a zero-distance representation, and such a duplicate is not simply another self entry.

For TwoNN, a zero first-neighbor distance makes the ratio undefined or uninformative. Detect and report duplicate representations, choose an explicit policy, and check its effect on the estimate. Silently replacing zero by a tiny constant can create huge ratios and distort the fit.

For interlayer overlap, neighbor IDs must refer to the same examples in both layers. Sorting or subsampling independently and then intersecting raw row numbers produces meaningless agreement.

Euclidean distance and squared Euclidean distance have the same ordering, so they give the same neighbor sets in the absence of numerical ties. But they do **not** give the same TwoNN dimension: squaring doubles $\log\mu$ and halves the fitted slope.

The released distance helper computes squared distances internally and then takes square roots before returning distances and distance ratios. That step is essential for reproducing the stated estimator.

### 3. Fit TwoNN at a specified sampling scale

Sort the $n$ ratios used in a particular fit:

$$
\mu_{(1)}\leq\mu_{(2)}\leq\cdots\leq\mu_{(n)}.
$$

With empirical CDF ranks $j/n$, define

$$
a_j=\log\mu_{(j)},
\qquad
b_j=-\log\left(1-\frac{j}{n}\right).
$$

For a retained fraction $f<1$, use $M=\lfloor fn\rfloor$ points and fit a line **through the origin**:

$$
\widehat d
=
\underset{d}{\operatorname{argmin}}
\sum_{j=1}^{M}(b_j-da_j)^2
=
\frac{\sum_{j=1}^{M}a_jb_j}
{\sum_{j=1}^{M}a_j^2}.
$$

The closed-form expression here makes the paper's regression prescription explicit; it is algebraically equivalent to unweighted least squares through the origin. It requires a positive denominator.

Three details are especially important:

- The CDF denominator remains $n$, **not $M$**, after discarding the upper tail.
- The final rank $j=n$ has an infinite transformed CDF ordinate and cannot be included in this regression.
- A slope fit with a free intercept is a different estimator.

Appendix B describes the CDF regression and DADApy-based analysis. The inspected released helper `_compute_id_2NN` uses **$f=0.98$**. That is a code-snapshot detail, not a reason to silently substitute a different library's default tail fraction.

For comparison, assuming independent ratios gives a log-likelihood

$$
\log\mathcal L(d)
=
n\log d-(d+1)\sum_i\log\mu_i,
$$

and hence

$$
\widehat d_{\mathrm{ML}}
=
\frac{n}{\sum_i\log\mu_i}.
$$

This explains the maximum-likelihood alternative mentioned in Section 2.1, but it is not identical to the trimmed CDF fit. The released helper's `algorithm="ml"` branch instead returns $(n-1)/\sum_i\log\mu_i$, a bias-corrected form under the idealized independent-ratio model. Real nearest-neighbor ratios can be dependent because neighborhoods share samples.

### 4. Check sample scale instead of trusting one nearest-neighbor fit

TwoNN probes the local scale set by the sample density. Fine-scale noise can inflate estimated dimension; curvature, nonuniformity, and distinct structures can change the answer at other scales.

Appendix B evaluates progressively smaller random subsets,

$$
n\in\{N,N/2,N/4,\ldots\},
$$

and looks for a region where the estimate is relatively stable. The authors report the most stable range between **$N/2$ and $N/8$** and use **$N/4$** for the main-text TwoNN values.

Subsampling changes who the nearest neighbors are. A correct fresh-data reproduction recomputes neighbors **within each subset**; randomly selecting entries from full-dataset ratio arrays does not generally reproduce the same geometric scale.

The paper also compares a higher-neighbor-order multiscale estimator, **Gride**, which uses farther-neighbor ratios instead of repeatedly discarding samples. Agreement between these approaches is a robustness check for these experiments, not an identity between their finite-sample estimates.

To check the local-density premise, Appendix B uses **Point Adaptive kNN (PAk)**, as implemented in DADApy. It reports an average constant-density neighborhood extending to the first **six neighbors**, larger than the first two required by TwoNN. This provides empirical support at the tested scale; an average does not certify every point or every layer.

### 5. Measure layer-to-layer neighborhood rearrangement

Define a directed adjacency matrix

$$
A_{ij}^{(\ell)}
=
\mathbf 1[j\in\mathcal N_k^{(\ell)}(i)],
\qquad
A_{ii}^{(\ell)}=0.
$$

Then

$$
\chi_k^{\ell,m}
=
\frac{1}{Nk}
\sum_{i,j}A_{ij}^{(\ell)}A_{ij}^{(m)}.
$$

This is the average shared-neighbor fraction, not a Jaccard index. If two size-$k$ neighborhoods share $q$ points, their contribution here is $q/k$; their Jaccard similarity would be $q/(2k-q)$.

The main diagnostic compares neighboring layers, $\chi_k^{\ell,\ell+1}$. A dip indicates rapid changes in local sample relationships; a high plateau indicates that subsequent blocks preserve much of the local organization.

The statistic is insensitive to an overall rotation, translation, or positive uniform rescaling that leaves neighbor rankings unchanged. It can therefore reveal stable relational geometry despite large changes in raw coordinates.

Neither stability nor low dimension alone proves semantic usefulness. A collapsed or otherwise uninformative representation can have low apparent complexity; the label-based checks are what distinguish useful organization in the reported experiments.

### 6. Evaluate semantic organization with labels

For ordinary image classes, define

$$
A_{ij}^{(\mathrm{gt})}
=
\mathbf 1[y_i=y_j].
$$

Using this matrix in the same overlap expression gives $\chi_k^{\ell,\mathrm{gt}}$. Although the ground-truth matrix has variable row degree, the statistic remains an average of $k$ label comparisons per query, so it remains in $[0,1]$.

It is **not**:

- the test accuracy of a trained linear classifier;
- the fraction of samples correctly classified by majority vote;
- a mutual-information estimate;
- an embedding similarity score between class centroids.

For context, a balanced dataset with $C$ classes of $s$ examples has a random eligible-neighbor label-match probability

$$
p_{\mathrm{chance}}
=
\frac{s-1}{Cs-1},
$$

assuming self is excluded and no other restrictions apply. For the paper's image subset, $C=300$ and $s=300$, giving $299/89999\approx0.00332$. This is an explanatory chance calculation, **not an additional benchmark reported by the paper**.

#### Remote protein homology requires excluding easy family matches

SCOPe organizes proteins hierarchically into folds, superfamilies, and families. The main semantic label is **superfamily**, but neighbors from the query's own **family** are excluded so that the task emphasizes remote relationships rather than close family similarity.

If $g_i$ denotes the family, the eligible candidate set is

$$
\mathcal E_i
=
\{j:j\ne i,\ g_j\ne g_i\}.
$$

Find the nearest $k$ points **within $\mathcal E_i$**, then compare superfamily labels. Removing same-family matches only after taking an unrestricted top-$k$ list can leave fewer than $k$ candidates and changes the metric.

The paper uses **$k=10$** for its main protein-superfamily analysis and **$k=30$** for image-label analysis (per Section 2.2). Small classes can limit the attainable label overlap for large $k$; Figure S5 discusses this effect. Absolute overlaps from different datasets or neighborhood sizes should not be treated as directly interchangeable task scores.

### 7. Use the profile as a label-free layer-selection heuristic

A practical procedure consistent with the paper is:

1. Hold the model, sample population, distance metric, and pooling convention fixed.
2. Compute the layerwise ID profile at multiple sample scales.
3. Locate the first substantial expansion peak.
4. Inspect the following compression region for a local minimum or extended low-ID plateau.
5. Shortlist that region for embedding extraction; inspect neighborhood stability as complementary evidence.
6. If labels are available for evaluation, compare semantic overlap and actual downstream performance against the last layer.

The authors do not provide a universal numerical prominence threshold, smoothing rule, or tie-breaker for selecting exactly one block. A broad protein plateau leaves several plausible layers. The paper motivates an unsupervised diagnostic, not a fully specified optimizer guaranteed to pick the best layer on any future task.

In particular, choosing a layer using labeled validation accuracy and then calling that entire procedure unsupervised would overstate the claim.

### 8. Interpret the two main profile shapes

![Protein intrinsic dimension across ESM-2 layers, original Figure 1 left panel](_assets/intrinsic-dimension_2023_transformer-representation-geometry/protein-intrinsic-dimension.svg)

*Original Figure 1, left panel. ESM-2 protein representations first expand, then compress into a long plateau, then expand toward the output. The low plateau is approximately shared across model sizes even though hidden widths differ substantially. The initial peak, rather than the plateau, grows markedly with model size.*

For proteins, the broad stages are:

1. Early rapid expansion and neighbor rearrangement.
2. Compression into a low-ID plateau with stable local relationships.
3. Final expansion associated with the masked-token prediction role of late layers.

The authors connect the plateau's dimension to earlier estimates obtained from protein sequence-alignment distances. That is a cross-method empirical correspondence, not a derivation that evolutionary variation has one exact dimension.

![Image intrinsic dimension across iGPT layers, original Figure 1 right panel](_assets/intrinsic-dimension_2023_transformer-representation-geometry/image-intrinsic-dimension.svg)

*Original Figure 1, right panel. The larger iGPT models exhibit a first peak, a local compression region, and a second shallower peak before the final reduction. The smallest model has a simpler hunchback-shaped curve. A post-peak local minimum, rather than the smallest value anywhere in the model, is the useful candidate region.*

Image profiles share the early expansion/compression but differ near the output. The authors discuss input resolution, brightness variation, preprocessing, data modality, and objective as possible contributors. The proposed interpretation is qualitative; the paper does not isolate a causal contribution from each factor.

## Training / data

### Frozen pretrained backbones, not a new training method

The principal analysis uses existing pretrained models. It does not introduce an additional training objective to make dimensions smaller or a learned bottleneck to enforce the observed shapes.

The underlying protein pretraining objective is masked language modeling. In generic notation,

$$
\mathcal L_{\mathrm{MLM}}
=
-\mathbb E_{s,\mathcal M}
\sum_{t\in\mathcal M}
\log p_\theta(s_t\mid\widetilde s),
$$

where $s$ is an amino-acid sequence, $\mathcal M$ the masked positions, and $\widetilde s$ the corrupted input. This equation explains the task; the recap does not infer a new masking schedule or optimizer recipe from it.

The image objective is autoregressive prediction:

$$
p_\theta(c_1,\ldots,c_T)
=
\prod_{t=1}^{T}p_\theta(c_t\mid c_{<t}),
\qquad
\mathcal L_{\mathrm{AR}}
=
-\sum_{t=1}^{T}
\log p_\theta(c_t\mid c_{<t}),
$$

where $c_t$ is a quantized pixel-color token in raster order. Unlike protein MLM, this objective is causal.

The paper summarizes ESM-2 pretraining on UniRef50 and iGPT pretraining on ImageNet; Appendix A labels the protein training collection **UR50/D**. Full original-model optimizer, learning-rate schedule, and corpus-construction details must be taken from those models' own publications rather than invented as part of this geometry analysis.

### Model sizes used in the main comparisons

All entries below are from **Appendix A, Table 1**.

| Model | Blocks | Hidden width | Attention heads | Parameters | Pretraining dataset label |
|---|---:|---:|---:|---:|---|
| ESM-2 small | 12 | 480 | 20 | 35M | UR50/D |
| ESM-2 medium | 33 | 1280 | 20 | 650M | UR50/D |
| ESM-2 large | 36 | 2560 | 40 | 3B | UR50/D |
| iGPT-S | 24 | 512 | 8 | 76M | ImageNet |
| iGPT-M | 36 | 1024 | 8 | 455M | ImageNet |
| iGPT-L | 48 | 1536 | 16 | 1.4B | ImageNet |

Protein inputs use an alphabet of approximately **20 amino acids**; iGPT uses **512 quantized RGB color codes** (per Sections 2.3 and Appendix A). Color codes are discrete vocabulary entries, not the transformer hidden width.

Appendix A describes image resolutions of **$32^2$, $48^2$, and $64^2$** pixels for S, M, and L. The inspected public extraction script, however, defaults to `--n_px 32` and does not change it when selecting a larger model. Record the actual dataset and checkpoint resolution rather than assuming that switching the model-size flag automatically implements every resolution described in the appendix.

### Analysis datasets and their roles

| Dataset | Population used | Role | Source |
|---|---|---|---|
| ProteinNet | 25,299 protein sequences; analysis uses the training set | Main protein ID and consecutive-layer overlap profiles | Section 2.3 |
| Astral SCOPe v2.08 | 10,256 sequences across 288 superfamilies after filtering | Main remote-homology semantic-overlap analysis | Section 2.3 |
| ImageNet training subset | 90,000 images: 300 classes, 300 images per class | Main image ID and label-overlap analysis | Section 2.3 |
| CIFAR10 | Representations in Wide-ResNet28-8; sample count not specified in the appendix text | Pooling robustness illustration, not an iGPT benchmark | Appendix D, Figure S3 |
| Stanford Sentiment Treebank | Sample count and exact split not specified in Appendix E | Preliminary Llama-2-70B sentiment geometry | Appendix E, Figure S6 |

The SCOPe construction requires superfamilies with **at least ten members** and **at least two families**, after the cited sequence-filtering procedure (per Section 2.3). Same-family exclusion during neighbor search is a further restriction; it is not equivalent to this dataset filtering.

The supplemental ProtT5 nearest-neighbor comparison uses a different inclusion rule: superfamilies with **at least two sequences** and **$k=1$** (per Appendix C, Figure S2). Do not merge it with the main SCOPe protocol.

For images, the manuscript describes randomly selecting classes and retaining images per class. The released script loads a supplied class list and takes the **first** requested examples in each selected class. Reproducing the public artifact therefore requires its class list and dataset ordering, not merely the same total sample count.

### Checkpoints used to study training dynamics

The authors analyze existing intermediate checkpoints; they do not retrain all these models from scratch as part of the representation comparison.

| Model | Checkpoints in training steps | Source and qualification |
|---|---|---|
| ESM-2 650M | 0; 10,000; 30,000; 100,000; 500,000 | Section 3.1 and Figure 3; checkpoint weights were supplied by Roshan Rao |
| iGPT-L | 0; 130,000; 260,000; 520,000; 1,000,000 | Section 3.1 and Figure 3 |

These are optimizer-update counts, not epochs or token budgets. The source does not give enough information here to convert them into a common pretraining-compute comparison.

### Hardware, released workflow, and what was actually checked

Section 2.3 reports a machine with **two Intel Xeon Gold 6226 processors, 256 GB RAM, and two NVIDIA V100 GPUs with 32 GB memory each**. The released README describes Ubuntu 22.04.

The public repository offers two distinct workflows:

1. Download supplied summary arrays and selected neighbor statistics, then reproduce some ID/overlap plots.
2. Download iGPT checkpoints and data, extract pooled activations, and compute neighbor distances.

The README describes a modern Python environment for plotting and a separate legacy **Python 3.7.3 / TensorFlow-GPU 1.13.1** environment for iGPT extraction. These are not one interchangeable environment.

For iGPT-S, the README estimates about **one hour** to extract representations for **90,000 examples** on a **32 GB V100** with **batch size 8**, plus about **30 minutes** to compute the **24 distance matrices**. These are repository-reported runtime estimates, not timings measured for this recap.

This recap inspected the paper, its four local figure assets, and code at commit `05a2e2a9594d796ce0774e7002c5ee129fdd18f7`. It did **not** rerun GPU feature extraction or claim to reproduce the empirical curves.

### Reproduction differences that should not be hidden

The paper and repository agree on the broad pipeline, but the inspected snapshot is not a turnkey exact recreation of every manuscript panel:

| Surface | Manuscript or stated protocol | Released snapshot | Consequence |
|---|---|---|---|
| Image semantic neighborhood | $k=30$ in Section 2.2 | `plot_id_overlap.py` calls `compute_overlaps(..., k=10)` and loads `k10` neighbor arrays | Exact image overlap magnitudes can differ |
| Main ID sample scale | Decimation by four in Appendix B | Main plotting input filenames contain `dec32`; optional distance helper defaults to decimation 32 | Do not assume these inputs are the manuscript's quarter-sample estimates; filenames alone do not prove their full generation history |
| CDF tail fraction | Not specified numerically in Appendix B | Helper uses `fraction=0.98` | Pin this choice rather than inheriting an unrelated DADApy default |
| Depth axis | Block index divided by block count in the paper | Plotter uses `arange(len(values))/len(values)`, including for sparse overlap samples | Track actual extracted block IDs when comparing minima |
| Extraction resolution | Appendix A describes model-dependent resolutions | Extraction defaults to 32 pixels per side for all model-size selections | Check data/checkpoint compatibility explicitly |
| Software version | DADApy implementation cited | Requirements use an unpinned DADApy Git URL | Library/API behavior is not frozen by the requirements file |
| Optional plotter path | A flag is declared as `compute_id_from_distances` | Bottom-of-file condition checks singular `compute_id_from_distance` | As inspected, the plotting script needs repair before being treated as an executable end-to-end reproduction |

The optional branch also references other arguments not declared by that parser. These are observations about the cited external snapshot, not modifications to that repository.

The distance helper stores nearest-neighbor arrays rather than retaining an entire dense pairwise matrix. It explicitly square-roots internal squared distances. One higher-order-ratio branch also replaces tiny first distances with an epsilon-scale value; a careful rerun should audit duplicates instead of assuming this numerical patch has no statistical effect.

## Results

### 1. Protein geometry: a shared compressed plateau despite different widths

| Observation | Reported value or comparison | Interpretation | Source |
|---|---|---|---|
| Early peak, ESM-2 35M | Approximately 20 | Expansion before compression | Section 3.1; Figure 1 |
| Early peak, ESM-2 650M | Approximately 25 | Higher peak in the larger model | Section 3.1; Figure 1 |
| Early peak, ESM-2 3B | Approximately 32 | Largest early peak among the main protein models | Section 3.1; Figure 1 |
| Compressed plateau | Approximately 5-7 | Similar low-ID range across the main protein sizes | Section 3.1 |
| Early consecutive-layer overlap | Around 0.5 over roughly the first 40% of layers | About half the neighbors are replaced at each step | Section 3.1; Figure 2 |
| Plateau consecutive-layer overlap | More than 0.9 in the larger models | Local relationships become much more stable | Section 3.1; Figure 2 |

The profile is not simply a monotonic decline in dimension. It expands, compresses, and expands again. Larger models increase the early peak more than the low-ID plateau, suggesting that intermediate semantic organization is constrained by the represented data rather than just hidden width.

Appendix C, Figure S1 reports the same qualitative peak/plateau/final-ascent pattern for **ProtBert, ProtT5-XL-U50, ESM-1v, and ESM-1b**, despite differences in architectures and training collections. The authors do not provide a numeric table of every layer's dimension, so this recap does not invent exact extrema for those curves.

### 2. Image geometry: a local minimum, and a second peak in larger models

| Observation | iGPT-S | iGPT-M | iGPT-L | Source |
|---|---:|---:|---:|---|
| Initial peak ID | Approximately 25 | Approximately 28 | Approximately 32 | Section 3.1; Figure 1 |
| Compressed-region ID | No exact comparable minimum stated in the text | Approximately 22 | Approximately 22 | Section 3.1 |
| Additional later peak | Absent | Present | Present | Sections 3.1-3.2; Figure 1 |
| Maximum image-label overlap | Approximately 0.15 | Approximately 0.27 | Approximately 0.35 | Section 3.2; Figure 4 |

The compressed image region is described around **relative depth 0.3-0.4**, with the label-overlap peak around **0.4** (per Sections 3.1-3.2). These are approximate depth locations, not exact universally optimal layer indices.

Consecutive-layer neighbor overlap is approximately **0.7** in the early rearrangement region and **0.9** later, with another substantial change near the output (per Section 3.1, Figure 2). The transition is more gradual than in the protein models.

Larger iGPT models yield sharper, higher image-label-overlap peaks. Their larger initial ID peaks do not contradict their useful compressed layers: the important pattern is the **sequence of stages**, not a blanket claim that lower dimension is always better across models.

### 3. Remote homology is much clearer before the final layer

![Protein semantic overlap across layers, original Figure 4 left panel](_assets/intrinsic-dimension_2023_transformer-representation-geometry/protein-remote-homology.svg)

*Original Figure 4, left panel. Neighbors from the same protein family are excluded, then overlap is evaluated against superfamily labels. Remote-homology organization rises toward the low-ID plateau and deteriorates near the final layer. This is a label-overlap probe on frozen features, not a newly trained supervised classifier.*

Section 3.2 describes the main protein semantic overlap as rising to approximately **0.8** in the plateau and falling to approximately **0.4** in the last hidden layer. This is an approximate description of the reported curves, not a separate exact score for every ESM-2 size.

That comparison concerns **$k=10$ neighbor-label overlap**. It should not be translated into a claim that the accuracy of an arbitrary downstream classifier doubles.

Appendix C, Figure S2 separately reports an improvement of approximately **6%** for **ProtT5-XL-U50** remote-homology **1-nearest-neighbor** search when using a plateau layer instead of the final hidden layer, with **no further training**. The text gives the gain as approximately 6% without a complete tabulated pair of endpoint accuracies or a precise relative-versus-percentage-point convention. The safest report is therefore the source's approximate improvement, not invented absolute scores.

### 4. Image semantic overlap peaks where geometric compression occurs

![Image semantic overlap across layers, original Figure 4 right panel](_assets/intrinsic-dimension_2023_transformer-representation-geometry/image-label-overlap.svg)

*Original Figure 4, right panel. On the ImageNet training subset, the fraction of same-class neighbors is highest near the post-expansion compressed region. The larger models produce more class-consistent neighborhoods. The plotted quantity is not ImageNet validation top-1 accuracy.*

The reported maxima of approximately **0.15, 0.27, and 0.35** for S, M, and L are explicitly given in Section 3.2. These are measured with image class labels, whereas the candidate compressed region can be identified without them.

The analysis is performed on a subset of the **training set**. It establishes a relationship between geometry and local label organization in that sample, not a held-out classification benchmark with error bars and a fully trained probe.

### 5. Training first develops expansion, then semantic compression

For **ESM-2 650M**, the early peak develops before the final low-ID plateau. Between **10,000 and 30,000** steps, the plateau compresses substantially; later checkpoints mainly refine the peak and plateau while late layers increasingly resemble the input's dimension (per Section 3.1, Figure 3).

For **iGPT-L**, an initial peak appears early, before about **130,000** steps. Later training strengthens the local minimum near **0.4 relative depth** and develops a second peak in the last third of the model (per Section 3.1, Figure 3).

The authors interpret these observations as a staged acquisition of the final geometry. The figures do not by themselves prove that expansion is a causal prerequisite for semantic learning, or that all pretraining runs must pass through the same stage boundaries.

### 6. Robustness checks support shape, not metric-independence

| Check | Finding | Important limit | Source |
|---|---|---|---|
| Different protein backbones | Similar three-stage ID shape | Not a controlled architecture-only ablation | Appendix C, Figure S1 |
| Pooling versus flattened features | Average pooling lowers dimension while preserving the broad bell shape in the tested CNN | Demonstrated with CIFAR10 / Wide-ResNet28-8, not full-token distances for every transformer | Appendix D, Figure S3 |
| Extraction location | iGPT-L ID and semantic profiles remain consistent for the displayed normalized and post-attention representations | Does not establish invariance to every hook or normalization convention | Appendix D, Figure S4 |
| Neighborhood size | Qualitative profiles persist for $k\in\{1,2,5,10,20,50\}$ | Absolute overlaps change; small classes affect large-$k$ values | Appendix D, Figure S5 |
| Sample scale / estimator | TwoNN and higher-order-neighbor approaches give similar behavior; quarter-sample estimates selected for main text | No universal scale-independent dimension is guaranteed | Appendix B |

The discussion also mentions representations after MLP blocks, but the displayed Figure S4 specifically compares normalized and post-attention features. Its visual evidence should not be overstated as a complete numeric sweep over every extraction point.

### 7. Preliminary text result: Llama-2-70B is more complicated

Appendix E, Figure S6 studies sentiment-labeled SST representations in **Llama-2-70B**. The text describes **three peaks and two local minima**, with the highest sentiment-label overlap at the **first local minimum, around relative depth 0.3**.

The discussion reports that an earlier GPT-2-XL / SST exploration did not show an iGPT-like second peak. The Llama result reinforces the idea that a useful compressed region can occur after an initial expansion, while warning against exporting the exact protein or image curve to all natural-language models.

The appendix does not provide a full reproduction recipe: exact SST sample selection, split, label mapping, and several extraction details are not specified there. Its graph is not a quantitative survey of multiple NLP tasks, and it does not supply estimates for other contemporary model families.

## Limitations & follow-ups

### A local statistic of pooled samples is not the dimension of the whole network

The measured object is a sample cloud after a particular normalization hook, pooling rule, metric, and dataset selection. Pooling is many-to-one and can erase token-level information; its dimension need not match that of the flattened activations or token-wise clouds.

The expression "compression" refers to a reduction in **estimated geometric dimension**, not a decrease in tensor width, checkpoint bytes, activation tensor size, or decoding compute. No compressed student or smaller deployment model is produced.

Noninteger estimates are finite-sample effective statistics. They should not be mistaken for an exact count of latent semantic factors or an exact manifold dimension established by proof.

### Low dimension is not automatically semantic or sufficient

Dimension measures variability, not label quality. A nuisance factor can dominate a representation, and a low-dimensional collapse can lose the task signal entirely.

The empirical result is that **particular post-expansion minima/plateaus** coincide with useful label organization in the reported models. The input and output can also have low dimension without maximizing the chosen semantic probe.

Likewise, a good overlap for superfamily or object class does not prove that the same layer is best for every task. Token prediction, spatial detail, syntax, sentiment, and remote homology may require different information and different pooling.

### The semantic validation is label-dependent and mostly not held out

Layer geometry can be computed without labels, but judging semantic overlap requires them. This is a legitimate evaluation separation, not evidence that labels are unnecessary for verifying usefulness.

Image overlaps use an ImageNet training subset. The manuscript does not report a general held-out sweep of classifiers for every layer and every task, nor a universal improvement in test accuracy after selecting the ID minimum.

Protein labels are hierarchical; same-family exclusion, superfamily sizes, and filtering all affect the result. Across datasets, label imbalance changes chance overlap. Reporting only the raw overlap without the candidate restrictions and $k$ can make comparisons misleading.

### Finite sample scale and estimator assumptions matter

TwoNN requires informative nonzero distances and approximately locally uniform density. Noise, duplicates, high-dimensional distance concentration, mixtures of different local dimensions, and insufficient sample size can affect the fit.

The paper's decimation, Gride comparison, and PAk check address some concerns. They do not prove that every layer is equally well estimated, nor that one scalar captures heterogeneous local geometry.

PAk's average neighborhood size is not a pointwise guarantee. Standard errors from repeated subsets also do not automatically account for all uncertainty from sample selection, checkpoint variation, or correlated neighbor ratios.

### Mechanistic interpretation remains an interpretation

The encoder/decoder analogy is useful because late layers refocus on token reconstruction. But the transformer has no explicit learned low-width bottleneck at the ID minimum.

The results are observational. There is no intervention that selectively removes the early expansion, fixes dimension while varying labels, or proves that the measured compression causes semantic generalization. Matching intermediate transformer representations to supervised models is explicitly proposed as a future direction in Section 4.

The differences between protein and image profiles are also not causally disentangled: architecture size, modality, preprocessing, objective, and pretraining conditions vary together.

### Source and implementation qualifications

The inspected public repository exposes image extraction and partial plot reproduction, plus supplied protein statistics; it is not a complete public archive of every checkpoint and extraction choice used in the article. Its defaults differ from the main-text protocol in ways listed above.

There are also small textual inconsistencies. Section 3.1 refers once to "ESM-2 35B" while discussing the **35M** model. Figure S3's caption reverses the panel descriptions relative to its panel titles and plotted ranges: the image labels identify the lower-ID panel as average pooling and the higher-ID panel as full features. The substantive conclusion that pooling reduces ID is consistent with the discussion; reproductions should follow the actual representation definitions rather than the swapped prose.

### Related and follow-up directions

- **[TwoNN](intrinsic-dimension_2017_twonn-estimator.md)** supplies the local-distance estimator. Its derivation, tail trimming, squared-distance effects, duplicates, and subsampling cautions are directly relevant to interpreting these profiles.
- **[Intrinsic dimension of LM finetuning](intrinsic-dimension_2020_lm-finetuning.md)** measures the dimension of a weight-update optimization problem. It is complementary, not evidence that a low-dimensional hidden-state manifold determines an adaptation budget.
- **[Matryoshka Representation Learning](representation_2022_matryoshka-learning.md)** explicitly trains embeddings whose coordinate prefixes remain useful. Here low geometric dimension emerges in a frozen full-width representation; it does not imply that simply retaining the first coordinates will work.
- **[DADApy](https://github.com/sissa-data-science/DADApy)** provides the distance-based analysis machinery. A carefully pinned rerun can compare TwoNN, Gride, local density diagnostics, and neighborhood overlap under the same sample and metric conventions.
- The paper cites **[Bridging Information-Theoretic and Geometric Compression in Language Models](https://arxiv.org/abs/2310.13620)** for NLP representation geometry. It is a useful adjacent study, but the methods and claims should be checked independently rather than treating every geometric compression measure as interchangeable.
- A natural extension is a held-out, multi-task comparison of label-free layer selection against final-layer and validation-selected baselines, with repeated sample subsets and explicit hook/pooling ablations. This is a proposed evaluation direction, not a result claimed by the paper.

## Links

- **arXiv:** [abs, v2](https://arxiv.org/abs/2302.00294v2); [HTML, v2](https://arxiv.org/html/2302.00294v2); [PDF, v2](https://arxiv.org/pdf/2302.00294v2).
- **Code:** [authors' repository](https://github.com/diegodoimo/geometry_representations); [inspected snapshot](https://github.com/diegodoimo/geometry_representations/tree/05a2e2a9594d796ce0774e7002c5ee129fdd18f7).
- **Implementation details:** [TwoNN/overlap helpers](https://github.com/diegodoimo/geometry_representations/blob/05a2e2a9594d796ce0774e7002c5ee129fdd18f7/id_overlap_helpers.py); [plot generation](https://github.com/diegodoimo/geometry_representations/blob/05a2e2a9594d796ce0774e7002c5ee129fdd18f7/plot_id_overlap.py); [extraction entry point](https://github.com/diegodoimo/geometry_representations/blob/05a2e2a9594d796ce0774e7002c5ee129fdd18f7/src/run.py); [iGPT model hooks](https://github.com/diegodoimo/geometry_representations/blob/05a2e2a9594d796ce0774e7002c5ee129fdd18f7/src/model.py); [distance computation](https://github.com/diegodoimo/geometry_representations/blob/05a2e2a9594d796ce0774e7002c5ee129fdd18f7/src/pairwise_distance.py).
- **Model projects:** [ESM](https://github.com/facebookresearch/esm); [image-gpt](https://github.com/openai/image-gpt).
- **Hugging Face:** no paper-specific model or dataset release identified; the analysis uses existing backbones.
- **Project page:** the authors' repository serves as the reproduction hub.
- **Blog posts:** no dedicated author blog identified in the checked paper/repository sources.
- **Talks / videos:** [NeurIPS poster entry](https://neurips.cc/virtual/2023/poster/71102); no separate video was verified for this recap.
- **OpenReview / venue page:** [NeurIPS proceedings](https://papers.nips.cc/paper_files/paper/2023/hash/a0e66093d7168b40246af1cddc025daa-Abstract-Conference.html); [conference PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/a0e66093d7168b40246af1cddc025daa-Paper-Conference.pdf).
- **Papers-with-Code:** no separate record verified; use the directly linked author implementation.
- **Related papers:** [TwoNN](intrinsic-dimension_2017_twonn-estimator.md); [intrinsic finetuning](intrinsic-dimension_2020_lm-finetuning.md); [Matryoshka representations](representation_2022_matryoshka-learning.md).

**BibTeX:**

```bibtex
@inproceedings{valeriani2023geometry,
  title     = {The geometry of hidden representations of large transformer models},
  author    = {Valeriani, Lucrezia and Doimo, Diego and Cuturello, Francesca
               and Laio, Alessandro and Ansuini, Alessio and Cazzaniga, Alberto},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {36},
  pages     = {51234--51252},
  year      = {2023},
  url       = {https://papers.nips.cc/paper_files/paper/2023/hash/a0e66093d7168b40246af1cddc025daa-Abstract-Conference.html},
  eprint    = {2302.00294},
  archivePrefix = {arXiv}
}
```
