# Intrinsic dimension of language-model finetuning - Aghajanyan et al., 2020

> **Title:** Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning.  
> **arXiv:** [2012.13255v1](https://arxiv.org/abs/2012.13255v1), posted 22 December 2020; the only listed arXiv version.  
> **Venue:** ACL-IJCNLP 2021, long papers, pages 7319-7328; DOI [10.18653/v1/2021.acl-long.568](https://doi.org/10.18653/v1/2021.acl-long.568).  
> **Authors:** Armen Aghajanyan, Sonal Gupta, Luke Zettlemoyer, in the final ACL record's order. The arXiv PDF lists Aghajanyan, Zettlemoyer, Gupta.  
> **Affiliation:** Facebook.  
> **Primary sources:** [versioned arXiv HTML](https://arxiv.org/html/2012.13255v1), [arXiv PDF](https://arxiv.org/pdf/2012.13255v1), [final ACL record](https://aclanthology.org/2021.acl-long.568/), and [ACL PDF](https://aclanthology.org/2021.acl-long.568.pdf). Section references below follow the paper; equation references use arXiv v1 where numbering differs.

## TL;DR

Aghajanyan et al. show that pretrained language models can adapt to several NLP tasks by learning a surprisingly small vector whose **fixed random projection updates the full model**, including its classifier. Their structure-aware method reaches 90% of RoBERTa-Large's full-finetuning accuracy on MRPC with **207 trainable scalars**, and continued pretraining empirically reduces the dimension needed for downstream adaptation. This is an optimization- and threshold-dependent measure of task adaptation, not hidden-state manifold dimension, matrix-update rank, or proof that ordinary SGD always follows the same low-dimensional subspace. The compression-based generalization argument applies to explicitly compressed subspace-trained predictors, conditional on a shared pretrained model and projection description.

## Problem & motivation

### Why can a huge pretrained model adapt with little labeled data?

Finetuning changes hundreds of millions of model parameters using datasets that may contain only a few thousand examples. Parameter count alone appears to predict a much harder estimation problem than the practical results suggest.

The paper investigates a different quantity: how many free numbers are needed to describe a task-specific update **given the pretrained initialization**? If a useful update can be specified by a short vector, then full parameter count overstates at least one relevant measure of downstream complexity.

This is not a claim that the pretrained model itself is tiny. Its weights provide a large shared framework within which the task-specific description is small.

### Intrinsic dimension of an objective is not geometric dimension of samples

Here, intrinsic dimension concerns an **optimization problem in parameter space**:

- Fix an architecture, pretrained initialization, downstream task, projection family, optimization procedure, and target performance.
- Restrict training to a small random parameterization.
- Measure how large that parameterization must be before training meets the target.

This differs from [TwoNN](intrinsic-dimension_2017_twonn-estimator.md), which estimates local geometric dimension from sample distances. A hidden-state cloud can have one geometric dimension estimate while a task update has a different random-subspace dimension; neither determines the other.

It also differs from the rank of one update matrix. A random projection of a small vector can produce dense, high-matrix-rank changes throughout a Transformer.

### Why random rather than hand-picked update coordinates?

Hand-selecting layers, neurons, or adapters can encode useful task-specific structure into the choice of parameters. Random subspaces ask whether many distributed directions already contain enough task-relevant freedom.

The paper builds on [Li et al., Measuring the Intrinsic Dimension of Objective Landscapes](https://arxiv.org/abs/1804.08838). Its extension centers the subspace on **pretrained language-model weights**, introduces structure-aware scaling, and examines how pretraining and model scale change downstream adaptation dimension.

## Key idea

### Learn a short vector, reconstruct the full parameter vector

Let $\theta_0\in\mathbb{R}^{D}$ contain the original model parameters, including the initialized task head. Let $u\in\mathbb{R}^{d}$ be a trainable intrinsic vector, with $d\ll D$, and let $P:\mathbb{R}^{d}\to\mathbb{R}^{D}$ be a fixed random linear projection.

The direct parameterization is

$$
\theta(u)=\theta_0+P(u),
\qquad u_0=0.
$$

This is Equation 1, written with column vectors. If $P(u)=Au$ for $A\in\mathbb{R}^{D\times d}$, training solves

$$
\min_{u\in\mathbb{R}^{d}}
\frac1n\sum_{i=1}^{n}
\ell\bigl(f(x_i;\theta_0+Au),y_i\bigr).
$$

$n$ is the downstream training-set size, $f$ the model, and $\ell$ its task loss. $\theta_0$ and $A$ remain fixed; only $u$ is optimized. The paper calls this **Direct Intrinsic Dimension (DID)**.

The predictor still evaluates a full model with $D$ effective parameters. Its **trainable coordinate count** is $d$.

### Measure the smallest tested dimension that reaches a target

Let $a_{\mathrm{full}}$ be the accuracy of ordinary full finetuning and $a_d$ the subspace-trained accuracy. The paper's operational criterion is

$$
d_{90}
=\min\{d:\ a_d\geq0.9a_{\mathrm{full}}\}.
$$

The minimum is over dimensions searched by the experimental procedure, not all conceivable parameterizations. Successful runs give feasible low-dimensional solutions, but failed runs do not prove that no solution exists.

The source's example is explicit: if full finetuning attains **85% accuracy**, the target is **76.5%**, not 90% absolute accuracy and not retention of 90% of improvement over chance (Section 3).

### Make the parameterization structure-aware without increasing its budget

For $m$ parameter groups/layers, split the trainable budget into
$v\in\mathbb{R}^{d-m}$ and scales $\lambda\in\mathbb{R}^{m}$. With fixed block projections $A_i$, define

$$
\theta_i(v,\lambda_i)
=\theta_{0,i}+\lambda_iA_iv,
\qquad i=1,\ldots,m.
$$

This is the structure-aware idea of Equation 3. There are **$(d-m)+m=d$ trainable scalars**, not $d$ projected coordinates plus uncounted layer scales.

The method is called **Structure-Aware Intrinsic Dimension (SAID)**. Shared intrinsic coordinates influence every block, while trainable scales allow different update magnitudes in different groups.

Unlike DID, SAID is bilinear in $(v,\lambda)$ and is not generally one fixed affine $d$-plane. It is a structured low-dimensional parameterization whose measured dimension should be named explicitly.

## How it works

### 1. Include the randomly initialized task head

The experiments project updates into both the pretrained backbone and the sentence-classification head. The head's initial random weights are part of $\theta_0$.

If the head were trained freely outside the intrinsic vector, the true number of trainable parameters would exceed $d$. This would be a different experiment and would invalidate a literal "207 parameters total" comparison.

The base model's randomness and task-head initialization must be reproducible when decoding a compact task representation. The decoder needs more than an unidentified checkpoint name.

### 2. Direct training changes all weights but couples their updates

For DID, the chain rule gives

$$
\nabla_u\mathcal{L}
=A^\top\nabla_\theta\mathcal{L}.
$$

With a plain SGD step of size $\eta$,

$$
\begin{aligned}
u_{t+1}&=u_t-\eta A^\top g_t,\\
\theta_{t+1}-\theta_t&=-\eta AA^\top g_t,
\end{aligned}
$$

where $g_t=\nabla_\theta\mathcal{L}(\theta_t)$.

If columns of $A$ are orthonormal, $AA^\top$ is an orthogonal projector. For a general Gaussian or structured random matrix, it is not an orthogonal projector; it also changes geometry/scaling within its range.

Adaptive optimization in $u$ introduces an additional coordinate-space preconditioner. Thus random-subspace training is not identical to ordinary full-model optimization followed by compressing its final delta.

### 3. Fastfood avoids storing a dense projection

A dense $D\times d$ matrix can be larger than the language model. Section 3 gives **1.42 TB** for a RoBERTa-Large projection with $d=1000$ in its storage convention.

The paper uses a structured random projection based on **Fastfood**, schematically

$$
M=HG\Pi HB.
$$

Here:

- $H$ is a Hadamard transform.
- $G$ is diagonal with independent standard-normal entries.
- $\Pi$ permutes coordinates.
- $B$ is diagonal with independent signs in $\{-1,+1\}$.

Its row-vector notation writes the update as $uM$; column-vector implementations must use a consistent transpose/order rather than copying both conventions simultaneously.

The Fast Walsh-Hadamard Transform computes $Hx$ with additions/subtractions instead of materializing $H$. For a power-of-two transform length $L$, its cost is $O(L\log L)$ and working storage is $O(L)$.

The paper quotes **$O(D\log d)$** for its Fastfood construction, rather than dense $O(Dd)$ work. That requires an appropriate blocked construction: it is not the complexity of every implementation labeled Fastfood.

### 4. Specify shapes, padding, and normalization

The displayed product $HG\Pi HB$ describes the structured mixing, but by itself does not specify every detail of a rectangular map from $d$ to $D$. A reimplementation must declare:

1. Transform lengths and power-of-two padding.
2. Whether the intrinsic vector is reused across multiple output blocks.
3. Random signs, Gaussian scales, permutations, and their seeds.
4. Output slicing/concatenation and parameter-vector ordering.
5. Normalization of each Hadamard transform and final projection.

For example, one valid column-vector block construction pads $u$ to a chosen power-of-two length $L$, then applies fixed random diagonal/permutation/Hadamard operations and concatenates blocks until enough output coordinates exist. This is an implementation pattern, not a claim that a particular undocumented block size was used in every published run.

A normalized Hadamard transform satisfies

$$
H^\top H=I,
$$

whereas the unnormalized length-$L$ transform satisfies

$$
H^\top H=LI.
$$

The scale choice affects gradient magnitudes and learning-rate selection even when the reachable subspace is unchanged.

### 5. Fast transforms still require the correct backward map

For a fixed column-vector map
$A=HG\Pi HB$, its vector-Jacobian product is

$$
A^\top g
=BH\Pi^\top GHg,
$$

using symmetry of $H$, $G$, and $B$. Reverse the permutation and operation order; the full Fastfood product is not generally symmetric.

A custom Hadamard backward must match the forward normalization. If the forward computes unnormalized $Hx$, the backward is $Hg$, not $Hg/\sqrt L$ unless that factor was present in the forward.

Check with finite differences on tiny transforms before scaling to a language model. Changing backward scale can preserve the set of representable weights but alter the optimization and therefore the measured $d_{90}$.

### 6. SAID learns allocation across groups

Write $g_i=\nabla_{\theta_i}\mathcal{L}$. Then

$$
\nabla_v\mathcal{L}
=\sum_i\lambda_iA_i^\top g_i,
\qquad
\frac{\partial\mathcal{L}}{\partial\lambda_i}
=g_i^\top A_iv.
$$

A practical initialization is **$v=0$ and $\lambda_i=1$**. It reproduces $\theta_0$, allows $v$ to receive gradients immediately, and initially gives zero scale gradients.

Setting both $v=0$ and $\lambda=0$ instead produces zero gradients for both factors in the pure bilinear parameterization. The paper's broad statement that the intrinsic vector is zero-initialized therefore requires care for the scale coordinates; it cannot safely be read as initializing every SAID factor to zero.

The source describes scales as layer-wise. Later software can assign them per parameter tensor, including biases and normalization vectors. The number of groups and corresponding budget subtraction must be reported.

There is a scale symmetry:

$$
v\mapsto cv,\qquad
\lambda_i\mapsto\lambda_i/c,
\qquad c\ne0,
$$

which preserves the effective weights. Counting $d$ trainable scalars is therefore an operational optimization-budget convention, not a proof of an identifiable manifold of exactly dimension $d$.

### 7. Search dimension, not just model weights

For each model/task pair:

1. Finetune the full model to obtain the reference metric.
2. Pick a candidate $d$ and construct a fixed random projection.
3. Initialize the intrinsic vector and task-head base state reproducibly.
4. Train only the intended intrinsic coordinates and any scales already included in the budget.
5. Evaluate against the $0.9a_{\mathrm{full}}$ threshold.
6. Repeat over dimensions and hyperparameters; return the smallest successful tested value.

Section 4 searches logarithmically spaced dimensions. Later studies use binary search. Binary search assumes the best attainable performance is approximately monotone in dimension; finite training runs, new random projections, and optimizer instability can break observed monotonicity.

The resulting number is an **experimental upper-bound-style estimate**, conditional on the target, projection family, grouping, learning-rate search, seeds, and training budget. It is not a directly computed exact mathematical minimum.

![Figure 1, MRPC panel: random-subspace dimension versus evaluation accuracy.](_assets/intrinsic-dimension_2020_lm-finetuning/mrpc-random-subspace-accuracy.svg)

*Original Figure 1's MRPC panel.* These curves use **DID**, not SAID. Horizontal lines mark each model's 90%-of-full target, not one shared 90% accuracy level. Table 1 separately reports both methods.

### 8. Interpret task storage conditionally

For a DID/SAID-trained model, reconstructing the predictor requires:

- The pretrained checkpoint and exact architecture.
- The task-head base initialization.
- The intrinsic vector, including SAID scales.
- Fixed projection randomness and its generation convention.
- Parameter ordering/grouping, tokenizer/preprocessing, and output-label interpretation.

If the large shared components and deterministic decoder are already available, the incremental task payload can be very small.

For **207 FP32 scalars**, the coordinate payload is

$$
207\times4=828\ \text{bytes}.
$$

This derived count excludes seeds, serialization metadata, and the shared model. It explains the paper's "less than a kilobyte" example but does not mean that an executable language model or a universally self-contained task specification occupies 828 bytes.

At finite precision, a more informative description length is

$$
B_{\mathrm{task}}
\approx db+B_{\mathrm{seed}}+B_{\mathrm{metadata}},
$$

where $b$ is bits per scalar. Parameter count and code length are related only after specifying precision and the shared decoder.

### 9. Low trainable dimension does not make the forward pass small

Projected updates can affect dense weights throughout the network. The complete model, intermediate activations, and backpropagation through it remain necessary.

Low-dimensional optimizer state and per-task storage can be much smaller than full finetuning. Projection buffers, reconstructed parameters, and activations can still be large. The paper does not establish a universal end-to-end memory or training-speed reduction equal to $D/d$.

For inference, one can materialize $\theta_0+P(u)$ once and run the ordinary architecture, assuming the chosen parameterization is additive and all needed state is available. If weights are reconstructed every forward call, projection overhead remains.

### 10. Compression-based generalization: what is actually bounded?

The paper defines the multiclass margin loss

$$
L_\gamma(f)
=\Pr_{(x,y)\sim\mathcal{D}}
\left[f(x)_y\leq\gamma+\max_{j\ne y}f(x)_j\right].
$$

$\mathcal{D}$ is the population distribution, $f(x)_j$ the score for class $j$, and $\gamma$ a margin. $\widehat L_\gamma$ is the empirical version on the downstream training sample. With $\gamma=0$, ties count as errors under this definition.

Its Theorem 1 states the asymptotic form

$$
L_0(f)\leq\widehat L_0(f)
+O\left(\sqrt{\frac{d}{n}}\right),
$$

with full-model parameter count $D$ absent. The appendix connects this to finite-state compression with fixed helper information.

A concrete finite-class union-bound illustration makes hidden requirements visible. If a decoder has at most $2^B$ possible task codes, is fixed independently of the labeled downstream sample, and losses are bounded in $[0,1]$, then with probability at least $1-\delta$,

$$
L(f)\leq\widehat L(f)
+\sqrt{\frac{B\ln2+\ln(1/\delta)}{2n}}.
$$

$B$ counts code bits and $\delta\in(0,1)$ is a failure probability. This is an explanatory finite-class bound, not an extra exact constant claimed by the paper.

Substituting a fixed $b$-bit encoding per coordinate gives the paper's qualitative $\sqrt{d/n}$ dependence after precision and fixed-code overhead are hidden in constants. It does **not** show that arbitrary real parameters require no bits, that the numerical bound is tight, or that all helper information is free.

### 11. Lossless reconstruction and quantization are distinct

The appendix calls a subspace-trained predictor $(0,S)$-compressible when its intrinsic parameters plus the fixed helper reconstruct its weights exactly. The helper contains the pretrained model and projection description.

For an original floating-point implementation, exact restoration of the same stored values and deterministic computation can justify that notion. Re-encoding a real-valued or higher-precision solution with fewer bits can perturb outputs.

If a quantized predictor $g$ satisfies

$$
\max_j|f(x)_j-g(x)_j|\leq\varepsilon
$$

on relevant points, then a margin larger than $2\varepsilon$ preserves the predicted label. Without such control, quantization can change zero-margin loss.

The appendix invokes discretization but does not provide a complete task-specific quantization-error analysis or numerical certified bound. Its asymptotic statement should be read with these finite-precision and margin requirements in mind.

The helper must also be appropriately independent of downstream labels, or its label-dependent choices must be accounted for. A projection chosen after unlimited validation search is not automatically a cost-free seed.

### 12. The theorem does not automatically transfer to full finetuning

The authors explicitly state that their bounds apply to models trained using DID/SAID. They leave open a theoretical demonstration that ordinary SGD optimizes within an equivalent low-dimensional space.

Finding a good random-subspace predictor proves such a compact predictor exists under the experiment. It does not show that:

- The full-finetuned model has the same weights or predictions.
- Its update lies in the same fixed random subspace.
- Every ordinary finetuning solution admits the same short encoding.
- The size of an optimizer trajectory's span equals $d_{90}$.

These are separate claims requiring additional evidence.

### 13. Self-authored reconstruction

```mermaid
flowchart TD
    C["Pretrained weights plus initialized task head"] --> W["Effective full model weights"]
    U["Trainable intrinsic coordinates"] --> P["Fixed random Fastfood projection"]
    P --> S["Optional learned per-group SAID scales"]
    S --> W
    W --> F["Full model forward on downstream batch"]
    F --> L["Task loss"]
    L --> G["Backpropagate through model and projection"]
    G --> U
    G --> S
    E["Full-finetuning reference accuracy"] --> T["Threshold: 0.9 times reference"]
    F --> V["Validation metric"]
    V --> D{"Meets threshold?"}
    T --> D
    D -->|No| N["Try another dimension or training configuration"]
    N --> U
    D -->|Yes| O["Smallest successful tested d, with protocol recorded"]
```

In DID, omit the scale block. The pretrained weights and random projection are fixed even though effective model weights change during training.

## Training / data

### Sentence-pair experiments

Section 4 studies **BERT-Base, BERT-Large, RoBERTa-Base, and RoBERTa-Large** on:

- **MRPC:** binary paraphrase-equivalence classification, roughly **3700 training examples**.
- **QQP:** binary question-pair equivalence, roughly **363,000 examples**.

For every dataset/model pair, the paper reports **100 subspace trainings** with dimensions from **10 to 10,000** on a logarithmic scale, and a small search across **four learning rates**. This does not mean 100 independent random seeds at each dimension.

It uses Hugging Face Transformers, zero-initialized projected coordinates, and projected updates to the randomly initialized classifier as well as the backbone. Both DID and SAID are evaluated.

The source does not give a complete numerical list of those learning rates or an exhaustive run recipe for every task/model. Epoch counts, seed replication, exact projection blocking/normalization, parameter-group definitions, and all optimizer settings should not be invented.

The source's plot axes extend beyond the explicitly stated 10-to-10,000 sweep range. The numerical Table 1 and stated protocol are firmer evidence than inferring additional tested dimensions from empty axis space.

### Controlled pretraining trajectory

Section 5.1 retrains **RoBERTa-Base from scratch** using the RoBERTa setup except for:

- **200,000 pretraining updates** rather than 500,000.
- Batch size approximately **1000**, described as half the comparison setup's batch.
- Intrinsic-dimension measurement every **10,000 updates**.

The six downstream datasets are **MRPC, QQP, Yelp Polarity, SST-2, MNLI, and ANLI**, combining all ANLI rounds.

For each checkpoint, full finetuning establishes that checkpoint's own reference metric. SAID $d_{90}$ is searched by binary search over **100 to 4,000,000** parameters. The best small-dimension learning rates from Section 4 are reused below 10,000 dimensions, with a fixed rate beyond that range.

The full-model target therefore changes during pretraining; the study does not hold a single absolute downstream accuracy threshold fixed.

The Figure 2 caption explicitly omits points where full finetuning cannot outperform the majority class or SAID cannot be stabilized. Missing points are not zero dimension, infinite dimension, or confirmed absence of a task solution.

### Cross-model size study

Section 5.2 examines available sizes from **BERT, RoBERTa, BART, ELECTRA, ALBERT, XLNet, T5, and XLM-R**, using public Transformers checkpoints.

It measures SAID on MRPC with the binary-search method and additional learning-rate searches. Figure 3 includes a **T5-3B** point; the paper's headline small-dimension example is RoBERTa-Large, not a 7B-model result.

The authors explicitly say the ideal controlled architecture-scaling study would be too expensive. Their actual cross-model comparison does **not** hold pretraining method, data, architecture, compute, or number of pretraining updates fixed across all model families.

### Generalization plots

Section 5.3 uses the RoBERTa checkpoint experiments to compare intrinsic dimension with evaluation accuracy and the **relative generalization gap**

$$
g_{\mathrm{rel}}
=\frac{a_{\mathrm{train}}-a_{\mathrm{eval}}}
{1-a_{\mathrm{eval}}}.
$$

This is not simply train-minus-evaluation accuracy. It rescales by evaluation error and is undefined when evaluation accuracy is exactly one.

The paper chooses the training accuracy associated with the best evaluation metrics. This is a validation-selected empirical diagnostic, not an untouched test-set certificate.

### Later public code: useful, but not a full reproduction recipe

The [Compacter repository's intrinsic module](https://github.com/rabeehk/compacter/blob/e123daaaee59488e305297b9685c084edc07b5c0/seq2seq/projections/intrinsic.py) credits code from Armen Aghajanyan. It is a later integration, not an independently verified archive of every original paper run.

Its implementation illustrates:

- Frozen initial parameter copies and a forward hook that reconstructs effective weights.
- A zero intrinsic vector and one-initialized SAID scales.
- Per-parameter-tensor scaling rather than an unambiguous Transformer-block definition of "layer."
- Output-sized power-of-two padding for Fastfood; that path's cost follows the actual output-sized transforms rather than automatically matching a $D\log d$ blocked implementation.

The inspected SAID bookkeeping subtracts `said_size + 1` from the requested intrinsic budget and also includes an intrinsic parameter in parameter traversal. A reproduction must audit the actual trainable count and group mapping rather than trust the configuration name.

Its custom Hadamard backward also applies a normalization factor that is not visibly paired with the same factor in its unnormalized forward. Treat gradient checking as required before using this code to claim a faithful numerical reproduction; the mathematical derivative above is the reference, not an assumed correctness guarantee for a third-party integration.

The repository's example configuration uses **T5-Base**, **20,000 intrinsic parameters**, **20 epochs**, and learning rate **0.03**. Those values are not the original RoBERTa/MRPC recipe and do not substantiate the 207-dimensional result.

## Results

### Exact Table 1: the key small-dimension evidence

| Model | MRPC SAID $d_{90}$ | QQP SAID $d_{90}$ | MRPC DID $d_{90}$ | QQP DID $d_{90}$ |
|---|---:|---:|---:|---:|
| BERT-Base | 1608 | 8030 | 1861 | 9295 |
| BERT-Large | 1037 | 1200 | 2493 | 1389 |
| RoBERTa-Base | 896 | 896 | 1000 | 1389 |
| RoBERTa-Large | 207 | 774 | 322 | 774 |

*Source: Table 1 in arXiv v1 and the final ACL paper. Each entry is a searched trainable dimension at the model/task's own 90%-of-full target, not an accuracy percentage.*

The abstract's "200 parameters" rounds the **207** SAID result. The corresponding DID result is **322**; confusing Figure 1's DID curves with Table 1's SAID minimum would merge different methods.

For RoBERTa-Large on QQP, both methods report **774**. Thus the statement that structure-awareness helps consistently includes ties, not strict improvement in every cell.

Structure-awareness reduces BERT-Large's MRPC count from 2493 to 1037, about **2.40-fold** (derived from Table 1). For RoBERTa-Large MRPC it reduces 322 to 207, about **1.56-fold**.

Larger model size alone does not monotonically improve every method-specific pair: BERT-Large's MRPC **DID** value, 2493, exceeds BERT-Base's 1861. The SAID results show the cleaner trend discussed by the authors.

### What 90% of full accuracy does and does not say

The criterion is multiplicative accuracy, not excess accuracy above chance. With a full reference of 85%:

| Interpretation | Target |
|---|---:|
| Paper's $0.9a_{\mathrm{full}}$ | 76.5% |
| 90% absolute accuracy | 90% |
| Retain 90% of improvement over a hypothetical 50% baseline | 81.5% |

*The first two numbers are the source's definition/example in Section 3; the final row is a derived contrast using an explicitly hypothetical baseline, not a paper result.*

Threshold dependence matters when comparing tasks or checkpoints. A lower full-model reference can make $d_{90}$ easier to satisfy; it does not necessarily mean the underlying task requires fewer bits at one fixed absolute quality level.

### Pretraining lowers adaptation dimension in the measured setting

![Figure 2: continued RoBERTa pretraining reduces downstream SAID dimension.](_assets/intrinsic-dimension_2020_lm-finetuning/pretraining-dimension-trajectory.svg)

*Original Figure 2.* The six task curves are measured every 10K pretraining updates; omitted points follow the failure/exclusion conditions in the caption.

Section 5.1 reports a decreasing dimension trajectory as pretraining progresses. Easier tasks such as Yelp Polarity generally need fewer coordinates than adversarial NLI.

The plot supports the interpretation that pretrained weights increasingly facilitate compact task updates. The paper does not provide a machine-readable table of every checkpoint value or an independent fixed-accuracy scaling law, so exact curve coordinates are not invented here.

This is empirical evidence from the chosen training trajectory, not proof that any extra pretraining update must strictly lower every task's measured dimension.

### Model size correlates with lower MRPC dimension, with confounds

![Figure 3: model parameter count versus MRPC SAID dimension across pretrained families.](_assets/intrinsic-dimension_2020_lm-finetuning/model-size-versus-dimension.svg)

*Original Figure 3.* Each point combines its architecture, size, pretrained checkpoint, and searched task threshold; it is not a controlled fixed-pretraining-compute experiment.

Section 5.2 reports a strong overall inverse trend between parameter count and SAID dimension. Within similar size ranges, pretraining method still matters; the authors highlight RoBERTa's performance relative to comparable-size alternatives.

The study is consistent with larger pretrained models providing more useful shared structure for compact adaptation. It does not establish that scaling parameter count alone causes the reduction or that the relationship extends unchanged to arbitrary modern 7B-class models.

The main text refers to additional per-dataset trends in an appendix, but the inspected arXiv/ACL appendices contain the compression proof rather than those additional empirical plots. Only the displayed MRPC comparison and the authors' qualitative statement are used here.

### Generalization correlations and the scope of the bound

![Figure 5: relative generalization gap versus measured adaptation dimension.](_assets/intrinsic-dimension_2020_lm-finetuning/relative-generalization-gap.svg)

*Original Figure 5.* Lower measured dimension correlates with smaller relative generalization gap across the checkpoint/task study. Its vertical quantity uses evaluation error as the denominator.

Figure 4 separately plots evaluation accuracy against $d_{90}$ and reports the complementary trend: more advanced checkpoints tend to have lower dimension and better evaluation accuracy.

These correlations are not an intervention that changes only dimension while holding all other model properties fixed. Pretraining progress changes representations, reference quality, and downstream optimization simultaneously.

The theorem gives the qualitative complexity dependence
$O(\sqrt{d/n})$ for subspace-trained compressed predictors. It is not a numerical accuracy prediction for each curve point, and the paper reports no certified nonvacuous per-task bound.

### What is actually compressed?

| Quantity | Paper-supported conclusion | Not implied |
|---|---|---|
| Trainable task coordinates | Hundreds can suffice for the reported relative MRPC target. | The entire model has hundreds of weights. |
| Incremental storage | Coordinate vector and reproducible decoder can be tiny relative to a full model. | Shared pretrained weights, tokenizer, and projection metadata vanish. |
| Adaptation geometry | A low-dimensional random/structured parameterization contains a usable solution. | Every full-model update has low matrix rank or lies in that same subspace. |
| Generalization | Compression-based reasoning can depend on task code size rather than full parameter count. | A bound for all ordinary full-finetuning solutions follows automatically. |
| Model scaling | Larger public pretrained models show a broad favorable correlation in this study. | A controlled causal scaling law or a specific 7B result has been established. |

## Limitations & follow-ups

### The estimate depends on the experiment

$d_{90}$ depends on the initialization, task, reference model quality, metric, target fraction, projection distribution, SAID grouping, optimizer, hyperparameter search, and training duration. Report these together with the scalar.

A successful low-dimensional run is evidence of a feasible compact solution. An unsuccessful dimension can reflect optimization failure, poor random geometry, or inadequate search rather than a hard lower bound.

### SAID changes the geometry being measured

Learned scales exploit architecture structure and make the map bilinear. Its nominal parameter count is comparable to DID's, but its reachable set and optimization behavior differ.

Careful parameter counting is especially important when head parameters, biases, normalization terms, or group scales are trained outside the advertised budget.

### There is no automatic training-speed or inference-width reduction

The effective model remains large. Activations and projection/reconstruction can dominate memory or runtime even when optimizer state and stored task codes are small.

Fastfood is a computational tool for parameterizing updates, not a replacement for the Transformer forward pass. Quoting only trainable-parameter reduction overstates end-to-end efficiency.

### Storage claims are conditional descriptions

The pretrained checkpoint, architecture, and deterministic projection decoder act as shared side information. Their storage and the choice of precision must be included when comparing self-contained artifacts.

Seed-only reconstruction also depends on random-number-generator version, parameter ordering, task-head initialization, and any framework-specific sharing/tied-weight rules.

### Bounds do not settle ordinary SGD or guarantee tightness

The paper explicitly limits its theorem to intrinsic-subspace methods. Extending it to arbitrary full finetuning requires showing an appropriate compressible representation of the resulting predictor.

Finite precision, quantization-induced prediction changes, margins, confidence, data dependence of helper choices, and model-selection costs matter. Hiding them in an asymptotic expression does not make them zero.

### Later PEFT methods are related, not identical

[LoRA](peft_2021_lora.md) learns low-rank matrix updates rather than a globally fixed random projection. Both support compact task adaptation, but a small $d_{90}$ neither proves the optimal LoRA rank nor identifies which matrices should be adapted.

[QLoRA](peft_2023_qlora.md) additionally reduces base-model storage through quantization while learning adapters. That addresses a different resource bottleneck from the original random-subspace experiment.

[RoBERTa](bert-training_2019_roberta.md) provides the pretrained backbone and training framework in the controlled trajectory. [TwoNN](intrinsic-dimension_2017_twonn-estimator.md) measures sample geometry, while [Matryoshka Representation Learning](representation_2022_matryoshka-learning.md) trains useful feature prefixes; neither is an interchangeable estimator of task-update dimension.

The direct conceptual predecessor remains [Li et al. (2018)](https://arxiv.org/abs/1804.08838). The present paper's central advance is relating compact subspace adaptation to **pretrained language models**, pretraining progress, model size, and conditional compression.

## Links

- **arXiv:** [abs, v1](https://arxiv.org/abs/2012.13255v1) | [HTML, v1](https://arxiv.org/html/2012.13255v1) | [PDF, v1](https://arxiv.org/pdf/2012.13255v1).
- **Venue / final paper:** [ACL Anthology](https://aclanthology.org/2021.acl-long.568/) | [ACL PDF](https://aclanthology.org/2021.acl-long.568.pdf) | [official BibTeX](https://aclanthology.org/2021.acl-long.568.bib).
- **Code:** no standalone original experiment repository was verified. [Compacter's later intrinsic implementation](https://github.com/rabeehk/compacter/blob/e123daaaee59488e305297b9685c084edc07b5c0/seq2seq/projections/intrinsic.py) explicitly credits Armen Aghajanyan's code; [example configuration](https://github.com/rabeehk/compacter/blob/e123daaaee59488e305297b9685c084edc07b5c0/seq2seq/configs/intrinsic_said.json) is a later T5 integration, not the paper's full run recipe.
- **Hugging Face:** the paper uses Transformers checkpoints; no dedicated intrinsic-vector checkpoint release was verified.
- **Project page:** [ACL record](https://aclanthology.org/2021.acl-long.568/).
- **Blog posts / talks / videos:** no secondary blog or recording used for numerical claims.
- **OpenReview / venue page:** [ACL-IJCNLP 2021](https://aclanthology.org/2021.acl-long.568/).
- **Papers-with-Code:** not used as a primary source.
- **Figure provenance:** [MRPC panel of Figure 1](https://arxiv.org/html/2012.13255v1/mrpc_id.svg), [Figure 2](https://arxiv.org/html/2012.13255v1/roberta_trajectory.svg), [Figure 3](https://arxiv.org/html/2012.13255v1/mrpc_parameter_id.svg), [Figure 5](https://arxiv.org/html/2012.13255v1/roberta_gen_rel_gap.svg). Original SVG content is unchanged; explanatory captions are new.
- **Related / successor papers:** [objective-landscape intrinsic dimension](https://arxiv.org/abs/1804.08838), [Fastfood](https://proceedings.mlr.press/v28/le13.html), [compression and generalization](https://arxiv.org/abs/1802.05296), [LoRA](peft_2021_lora.md), [QLoRA](peft_2023_qlora.md), [RoBERTa](bert-training_2019_roberta.md), [TwoNN](intrinsic-dimension_2017_twonn-estimator.md), [Matryoshka representations](representation_2022_matryoshka-learning.md).

**BibTeX:**

```bibtex
@inproceedings{aghajanyan-etal-2021-intrinsic,
  title = {Intrinsic Dimensionality Explains the Effectiveness of
           Language Model Fine-Tuning},
  author = {Aghajanyan, Armen and Gupta, Sonal and Zettlemoyer, Luke},
  booktitle = {Proceedings of ACL-IJCNLP 2021 (Volume 1: Long Papers)},
  year = {2021},
  month = aug,
  publisher = {Association for Computational Linguistics},
  pages = {7319--7328},
  doi = {10.18653/v1/2021.acl-long.568},
  url = {https://aclanthology.org/2021.acl-long.568/},
  eprint = {2012.13255}
}
```
