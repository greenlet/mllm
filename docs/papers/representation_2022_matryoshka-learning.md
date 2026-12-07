# Matryoshka Representation Learning - Kusupati et al., 2022

> **arXiv:** [2205.13147v4](https://arxiv.org/abs/2205.13147v4), revised 8 February 2024; first posted 26 May 2022.  
> **Venue:** NeurIPS 2022.  
> **Authors:** Aditya Kusupati, Gantavya Bhatt, Aniket Rege, Matthew Wallingford, Aditya Sinha, Vivek Ramanujan, William Howard-Snyder, Kaifeng Chen, Sham Kakade, Prateek Jain, Ali Farhadi.  
> **Affiliations:** University of Washington, Google Research, Harvard University.  
> **Primary sources:** [versioned manuscript](https://arxiv.org/html/2205.13147v4), [PDF and appendices](https://arxiv.org/pdf/2205.13147v4), [conference record](https://proceedings.neurips.cc/paper_files/paper/2022/hash/c32319f4868da7613d78af9993100e42-Abstract-Conference.html), and [official code snapshot `7ccb42d`](https://github.com/RAIVNLab/MRL/tree/7ccb42df6be05f3d21d0648aa03099bba46386bf).

## TL;DR

Matryoshka Representation Learning (**MRL**) trains several nested **prefixes of one embedding** to solve the representation-learning task, making shorter vectors useful without running a different encoder. The resulting coarse-to-fine representation supports fixed-width deployment, confidence-based classification cascades, and cheap retrieval shortlisting followed by higher-width reranking. Its headline savings concern embedding storage and downstream classification/search work, not a proportionate reduction in encoder cost; accuracy and robustness gains are empirical and are not uniform across widths, tasks, or the weight-tied MRL-E variant.

## Problem & motivation

### A fixed representation is a deployment commitment

A conventional encoder emits a vector $z\in\mathbb{R}^{D}$, often trained only through a full-width objective. Useful information can be distributed across its coordinates, so keeping its first $m<D$ components need not preserve enough information to classify or retrieve accurately.

Deployment requirements may be unknown during training. A small device, a large nearest-neighbor database, a difficult query, and a simple classification example can all need different accuracy/storage/compute trade-offs.

Training a separate encoder for every width incurs model maintenance and potentially repeated database encoding. Post-hoc PCA/SVD, random feature selection, and quantization address different parts of the problem but need not preserve accuracy at small dimensions.

MRL moves the ordering requirement into training: **important coarse information must be accessible in early coordinates**, while later coordinates can refine the representation.

### Separate feature computation from feature use

The paper distinguishes:

1. The expensive encoder forward pass.
2. Downstream use of its embedding in classification or search.

With $N$ database items and $L$ labels, dense downstream work typically contains factors proportional to $Nm$ or $Lm$, where $m$ is the deployed width. Reducing $m$ does not automatically reduce the encoder's layers, attention, or convolutional work.

For the paper's ResNet50 setup, Section 4.3 reports about **4 GFLOPs** for encoding an image, versus about **2.6 GFLOPs** for full-width exact ImageNet-1K search and **8.6 GFLOPs** for ImageNet-4K search. These are the paper's accounting convention, not portable measured latency estimates.

The distinction is essential: a 128-fold reduction in search-coordinate work is not a 128-fold speedup for an end-to-end system that still runs the full encoder.

### Nested vectors, not nested networks

All supported prefixes come from **the same forward pass** and share the same coordinate order. MRL does not train an independently executed smaller network for every width. It is also not equivalent to arbitrarily permuting, selecting, or dropping coordinates from an ordinary pretrained vector.

The name refers to nested Matryoshka dolls: the first 16 coordinates include the first eight, the first 32 include the first 16, and so on.

## Key idea

### Optimize the original task at multiple prefix widths

Let $f_\theta:\mathcal{X}\to\mathbb{R}^{D}$ be an encoder, $z=f_\theta(x)$ its output, and
$\mathcal{M}=\{m_1,\ldots,m_G\}$ an increasing set of supported widths. Each prefix
$z_{1:m}=f_\theta(x)_{1:m}$ contains the first $m$ coordinates.

For supervised classification with $L$ labels, each width has a classifier
$W^{(m)}\in\mathbb{R}^{L\times m}$. With nonnegative loss weights $c_m$, the paper's Equation 1 is

$$
\min_{\theta,\{W^{(m)}\}}
\frac{1}{N}\sum_{n=1}^{N}
\sum_{m\in\mathcal{M}}c_m
\mathcal{L}_{\mathrm{CE}}
\left(W^{(m)}f_\theta(x_n)_{1:m},y_n\right).
$$

$N$ is the number of training examples, $y_n$ the label, and $\mathcal{L}_{\mathrm{CE}}$ the usual multiclass cross-entropy. The released heads additionally support biases $b^{(m)}\in\mathbb{R}^{L}$:

$$
s^{(m)}=W^{(m)}z_{1:m}+b^{(m)},\qquad
\mathcal{L}_{\mathrm{CE}}(s,y)
=-s_y+\log\sum_{\ell=1}^{L}e^{s_\ell}.
$$

The main recipe sets **$c_m=1$ for every trained width**, summing rather than averaging the prefix losses. With a logarithmic width schedule, only a small set of widths is explicitly supervised.

### The trained width schedules

For **ResNet50**, $D=2048$ and

$$
\mathcal{M}_{\mathrm{R50}}
=\{8,16,32,64,128,256,512,1024,2048\}.
$$

For **ViT-B/16 and BERT-Base**, $D=768$ and

$$
\mathcal{M}_{768}
=\{12,24,48,96,192,384,768\}.
$$

These are the Section 4.1 schedules, not mandatory values for every application. The $O(\log D)$ description refers to the number of trained granularities in a geometric schedule, not a universal restriction on user-selected widths.

### Efficient MRL ties classifier weights

**MRL-E** uses one shared matrix $W\in\mathbb{R}^{L\times D}$:

$$
W^{(m)}=W_{:,1:m},\qquad
s^{(m)}=W_{:,1:m}z_{1:m}+b.
$$

The shared bias is added once to each prefix's logits. Ordinary MRL uses independent matrices and biases and is generally more flexible; MRL-E reduces head storage and allows incremental reuse of classification work.

Neither formulation gives a theorem that every shorter prefix matches a separately trained model. The paper measures that trade-off empirically.

## How it works

![Figure 1: one encoder produces an embedding whose nested prefixes are trained with the original task loss.](_assets/representation_2022_matryoshka-learning/nested-prefix-training.png)

*Original Figure 1's substantive diagram.* One representation contains several trained granularities. Deployment can select a prefix or use successive prefixes; the decorative doll image is not needed to understand the computation.

### 1. One encoder, several heads, one joint update

For a batch of size $B$, compute $Z=f_\theta(X)\in\mathbb{R}^{B\times D}$ once. For each $m\in\mathcal{M}$, slice $Z_{:,1:m}$, compute $B\times L$ logits, apply the task loss, weight it by $c_m$, and sum all losses before backpropagation.

All losses update the **same encoder**. Smaller heads are not trained on disconnected copies of the features. For a scalar feature coordinate $z_j$, the chain rule gives

$$
\frac{\partial\mathcal{L}_{\mathrm{MRL}}}{\partial z_j}
=\sum_{\substack{m\in\mathcal{M}\\m\geq j}}
c_m\frac{\partial\mathcal{L}_m}{\partial z_j}.
$$

Early coordinates receive supervision from more objectives. In the nine-width ResNet schedule, coordinates 1-8 participate in nine losses, while coordinate 2048 participates only in the full-width loss.

This encourages information ordering but does not prove that each coordinate contains an independent semantic concept or a fixed number of bits of information. The encoder and head gradients remain coupled.

### 2. Head storage and compute are not identical concerns

Ignoring biases, ordinary MRL stores
$L\sum_{m\in\mathcal{M}}m$ head parameters, versus $LD$ for MRL-E.

For the ResNet schedule,

$$
\sum_{m\in\mathcal{M}}m=4088,
$$

so ordinary MRL uses **4,088,000** classifier weights for 1000 classes, versus **2,048,000** for MRL-E. Bias counts are 9000 and 1000, respectively. These are derived parameter counts, not total model sizes.

The geometric sum remains below $2D$, but each prefix still has a loss and softmax evaluation. The released MRL-E module loops over prefix matrix products; it does not automatically implement every possible cumulative-logit optimization.

During inference, shared weights permit

$$
s^{(m_{i+1})}
=s^{(m_i)}
+W_{:,m_i+1:m_{i+1}}z_{m_i+1:m_{i+1}},
$$

where the bias is already included in $s^{(m_i)}$. This identity does **not** hold between independent ordinary-MRL heads.

### 3. Normalize each prefix when the objective requires it

For cosine-based contrastive learning or retrieval, use

$$
u^{(m)}(x)
=\frac{f_\theta(x)_{1:m}}
{\|f_\theta(x)_{1:m}\|_2}.
$$

Truncating a full-width unit vector does not usually leave a unit vector:

$$
\left(\frac{z}{\|z\|_2}\right)_{1:m}
\ne\frac{z_{1:m}}{\|z_{1:m}\|_2}.
$$

If only a full-width normalized vector was stored, renormalizing its prefix recovers the same direction as normalizing the raw prefix, provided the prefix has nonzero norm. Thus existing full-vector storage can still support prefix retrieval.

For unit vectors, squared Euclidean distance and cosine similarity rank equivalently:

$$
\|u-v\|_2^2=2-2u^\top v.
$$

Check for nonfinite or zero-norm vectors rather than assuming every prefix is usable. Ordinary supervised linear classification does not require inserting normalization if its original training recipe did not use it.

### 4. Extend the original objective, not just cross-entropy

**Multilabel vision:** preserve the original multilabel objective at each prefix rather than replacing it indiscriminately with a single-label softmax.

**Image-text contrastive learning:** truncate **both** image and text embeddings to the same width and independently normalize both prefixes. A representative batch contrastive term is

$$
\mathcal{L}^{(m)}_{I\to T}
=-\frac1B\sum_{i=1}^{B}
\log
\frac{\exp(u_i^{(m)\top}v_i^{(m)}/\tau)}
{\sum_{j=1}^{B}\exp(u_i^{(m)\top}v_j^{(m)}/\tau)}.
$$

$u_i^{(m)}$ and $v_i^{(m)}$ are paired image/text prefixes and $\tau$ is the original contrastive temperature. Apply the analogous reverse-direction term when the base framework uses it, then sum losses across widths. This equation makes the adaptation explicit; the paper does not propose a new contrastive loss.

**Masked language modeling:** apply the masked-token prediction objective at each width. BERT's input/output embedding weight tying naturally yields the efficient formulation. The Transformer still computes its ordinary hidden states; changing the output prefix is not the same as running a smaller BERT.

The BERT experiment measures **masked-token accuracy**, not a sentence-retrieval benchmark. Modern Matryoshka sentence embeddings require their own sentence-level objective and should not be presented as the exact experiment of this paper.

For zero-shot image classification, the ALIGN experiment compares an image prefix with text representations of candidate classes at the same width. This is a cross-modal classifier without a newly fitted supervised image head. It is distinct from image-to-image 1-NN evaluation and depends on the underlying ALIGN text/prompt protocol.

### 5. Fixed-width deployment and interpolation

If a deployment needs width $m$, keep the first $m$ coordinates and apply the appropriate classifier or normalization. An index built at one width must receive queries represented at that same width and with the same normalization convention.

The paper observes useful interpolation at widths that were not explicitly trained, including web-scale ViT/ALIGN experiments in Appendix Table 5. That is empirical behavior, not a guarantee for all intermediate or smaller dimensions.

An ordinary MRL classifier exists only at its trained head widths. A new-width vector can be used for nearest-neighbor tasks, but classification may require a new probe. MRL-E can slice its shared head at an intermediate width, yet its quality there must still be evaluated.

Coordinate order is part of the model contract. Randomly reordering a Matryoshka vector generally destroys its trained prefix semantics.

### 6. Confidence-based adaptive classification

Compute the full embedding once, then start with a small classifier. At stage $i$, let

$$
p_i=\max_{\ell}\operatorname{softmax}(s^{(m_i)})_\ell.
$$

Accept its prediction if $p_i\geq t_i$; otherwise continue to a larger prefix. Force a prediction at the final width.

Appendix D.1 learns thresholds using **10,000** ImageNet validation images, evaluates on the remaining **40,000**, and repeats over **30 random splits**. It searches **100 thresholds between zero and one** and picks the smallest threshold attaining the best tuning-set accuracy at each stage. It also uses test-time augmentation.

The appendix alternates inclusive acceptance and inclusive escalation at equality. A reproduction should declare one boundary convention; the rule above accepts at equality rather than silently treating both descriptions as consistent.

Two costs must remain distinct:

$$
\begin{aligned}
\mathbb{E}[m_{\mathrm{final}}]
&=\sum_i\Pr(\text{exit at }i)m_i,\\
\mathbb{E}[m_{\mathrm{cumulative}}]
&=\sum_i\Pr(\text{exit at }i)\sum_{j\leq i}m_j.
\end{aligned}
$$

The headline approximately **37** dimensions is the first quantity. Appendix D.1 reports about **62** when counting cumulative ordinary-MRL head widths: roughly **8.2-fold**, rather than 14-fold, against a 512-dimensional head. Shared MRL-E weights can avoid repeated prefix work, but at some accuracy cost.

![Figure 6: adaptive classification trades expected final width against accuracy.](_assets/representation_2022_matryoshka-learning/adaptive-classification-cascade.svg)

*Original Figure 6.* Its horizontal measure is expected representation size. It should not be relabeled as total encoder FLOPs or literal end-to-end latency.

### 7. Two-stage adaptive retrieval

Let $D_s$ be the **shortlisting width**, $D_r$ the **reranking width**, $N$ the database size, and $K$ the shortlist length:

1. Encode the query once.
2. Search a low-width database index with its normalized $D_s$ prefix.
3. Fetch the higher-width representations of the $K$ shortlisted candidates.
4. Recompute distances at $D_r$ and sort those candidates.
5. Return the required top $k\leq K$ results.

The main experiments use **$K=200$**, with **$D_s=16,D_r=2048$** for ImageNet-1K and **$D_s=64,D_r=2048$** for ImageNet-4K.

The paper's approximate coordinate-work model is

$$
C_{\mathrm{AR}}\approx ND_s+KD_r,
\qquad
C_{\mathrm{full}}\approx ND,
$$

using the same convention as its MFLOPs tables. The ratio $D/D_s$ ignores reranking. For ImageNet-1K, including $200\times2048$ extra coordinate operations gives a ratio nearer **125** than exactly 128; this is a derivation, not an additional measured speedup.

The shortlist is a hard bottleneck: reranking cannot recover a relevant item that was not retained. ANN approximation and low-width geometry can change which candidates survive, so the resulting top-$k$ list is not guaranteed to equal full-width exact search.

Store or otherwise retain access to the high-width candidate vectors. A small shortlisting index does not imply that all high-width database storage has disappeared.

### 8. Funnel retrieval reduces the candidate count repeatedly

A funnel alternates wider representations with smaller candidate sets. The main-text example uses dimensions

$$
16\to32\to64\to128\to256\to2048
$$

with shortlist progression

$$
200\to100\to50\to25\to10.
$$

An explicit execution of that main-text example is:

| Stage | Scoring width | Candidates scored | Candidates retained for next stage |
|---|---:|---:|---:|
| Initial search | 16 | Entire database | 200 |
| Rerank | 32 | 200 | 100 |
| Rerank | 64 | 100 | 50 |
| Rerank | 128 | 50 | 25 |
| Rerank | 256 | 25 | 10 |
| Final rerank | 2048 | 10 | 10 |

The final jump goes to full width rather than merely doubling 256, and the 25-to-10 reduction is not exact halving. These are the example's operational choices, not a requirement that every funnel must use this schedule.

For candidate counts $K_i$ scored at widths $m_i$, the cost is approximately

$$
C_{\mathrm{funnel}}
\approx ND_s+\sum_i K_i m_i.
$$

$K_i$ counts candidates **before** that stage's reranking, not its retained output. In the explicit schedule above, the reranking terms sum to **46,080 coordinate-work units**, in addition to the initial search (derived from the listed stage sizes). Every pruning stage can permanently remove useful candidates.

The released retrieval README uses somewhat different illustrative schedules and reverses the $D_s/D_r$ names in places. The definitions in this recap follow the paper's main text, not those inconsistent README labels.

Appendix K.2 finds ImageNet-1K quality saturating around a shortlist of **200**, whereas ImageNet-4K continues improving through larger shortlists, up to **2048** in its experiments. That is not a universal FAISS limit or a universal optimal shortlist.

### 9. Retrieval metrics and released implementation details

Relevance in these image retrieval benchmarks means **same class as the query**. For indicator $r_j$ at rank $j$, the metric notebook implements

$$
\operatorname{AP}@k
=\frac1k\sum_{j=1}^{k}
r_j\frac{\sum_{i=1}^{j}r_i}{j},
\qquad
\operatorname{mAP}@k
=\frac1{N_q}\sum_{q=1}^{N_q}\operatorname{AP}_q@k.
$$

$N_q$ is the number of queries. This fixed-$k$ denominator matches the benchmark setup with abundant relevant database images; do not silently replace it with normalization by retrieved hits. Precision@k is $\sum_jr_j/k$, and top-k accuracy indicates whether any of those results is relevant.

The notebook's recall calculation divides by **1300**, rather than using each class's true relevant count. It should not be reused as a general recall implementation, especially for the constructed ImageNet-4K classes with 1000 database examples each.

The released reranker renormalizes candidate prefixes, while its query can be a slice of a vector normalized at a larger width. For a fixed nonzero query and unit-length candidates, positive query scaling does not change distance ranking; nevertheless, renormalize both sides when unit-cosine scores or comparable distances are required.

The official `MRL.py`:

- Returns a tuple of $B\times L$ logits, one tensor per width.
- Uses independent `nn.Linear` heads for MRL or sliced columns of one head for MRL-E.
- Sums individually reduced cross-entropies; its default loss weights are all one.
- Constructs explicitly supplied loss weights as a fresh CPU tensor. Custom weights therefore need device/dtype alignment for GPU use; the default all-one path uses the losses' device.
- Assumes a valid nesting list whose last entry is the maximum width for the efficient head. A robust caller should validate widths, order, shape compatibility, and finite nonnegative weights.

The paper's Algorithm 2 contains executable-code inconsistencies, including tuple append operations and a mismatched efficient-variable name. The pinned module is the implementation reference, not that pseudocode copied literally.

The released unit tests cover CPU loss shapes and equivalence cases, not complete GPU training or retrieval reproduction. The README also requires `--old_ckpt` when evaluating its uploaded ResNet checkpoints and notes that ordinary classification scores omit TTA while the adaptive classification cascade uses it.

### 10. End-to-end data flow

```mermaid
flowchart TD
    X["Training batch"] --> E["One encoder forward: full D-dimensional features"]
    E --> S["Slice trained nested prefixes"]
    S --> H["Independent heads or shared MRL-E weight columns"]
    H --> L["Original task loss at each width"]
    L --> J["Weighted sum and one backward update"]
    Q["Deployment query"] --> F["Same full encoder"]
    F --> P["Select and normalize a prefix"]
    P --> C["Small classifier or low-width retrieval index"]
    C --> A{"Sufficient confidence / candidate quality?"}
    A -->|Accept| O["Prediction or ranked results"]
    A -->|More capacity| R["Larger head or higher-width candidate rerank"]
    F --> R
    R --> O
```

*Self-authored reconstruction.* Prefix selection changes downstream work. It does not skip the ordinary encoder forward.

## Training / data

### Datasets and evaluation meaning

Per Appendix B:

- **ImageNet-1K:** 1,281,167 training/database images and 50,000 validation/query images across 1000 classes.
- **ImageNet-4K:** 4202 classes selected from ImageNet-21K, non-overlapping with ImageNet-1K, with at least 1050 examples each; select 1000 database and 50 query images per class. The construction implies **4,202,000 database images and 210,100 queries**, described approximately as 4.2M/200K in the paper.
- **JFT-300M:** 300 million images across 18,291 multilabel categories.
- **ALIGN:** 1.8 billion noisy image-text pairs.
- **BERT MLM:** English Wikipedia and BooksCorpus.

ImageNet-4K is a transfer-retrieval setting for a model pretrained on ImageNet-1K, not simply a larger in-distribution database with identical labels. The paper's class-based relevance task differs from open-domain semantic text retrieval.

The robustness evaluation uses ImageNetV2, ImageNet-R, ImageNet-A, ImageNet-Sketch, and ObjectNet. Few-shot evaluation uses nearest class means; FLUID additionally examines sequential long-tail classes, distinguishing pretraining/novel and head/tail categories.

For a nearest-class-mean classifier, represent support examples at the chosen width, average the support vectors for each class, and classify a query by its nearest centroid:

$$
\mu_\ell^{(m)}
=\frac1{n_\ell}\sum_{i:y_i=\ell}\phi_m(x_i),
\qquad
\hat y(q)=\arg\min_\ell
\|\phi_m(q)-\mu_\ell^{(m)}\|_2^2.
$$

Here $n_\ell$ is the support count for class $\ell$ and $\phi_m$ is the chosen prefix representation with its evaluation normalization. This defines the classifier, not an additional MRL training loss. Appendix G evaluates 10-way and 1000-way ImageNetV2 episodes with **1, 3, 5, 7, or 9 support examples** per class; the dataset has ten images per class, so support selection leaves query examples.

### Paper training recipe versus released configuration

| Setting | Manuscript Appendix C |
|---|---|
| ResNet50 | 40 epochs; two A100 GPUs; SGD, momentum 0.9, weight decay 1e-4; cyclic learning rate 0.475; batch size 256 per GPU. |
| JFT ViT-B/16 | 8x8 TPU pod; batch size 128 as stated; 300,000 steps; Adafactor; linear learning-rate decay from 1e-3. |
| ALIGN | 8x8 TPU pod; batch size 64 per TPU; 1,000,000 steps; Adafactor; linear decay from 1e-3. |
| BERT-Base | 4x4 TPU pod; total batch size 1024; 450,000 steps; AdamW; linear decay from 1e-4. |

The paper says it reuses the independently trained baselines' hyperparameters rather than conducting a fresh best-hyperparameter search for every MRL model. Normalization follows each original framework, applied separately at each prefix.

**Released ResNet differences:** the README's two-GPU commands use learning rate **0.425**, not Appendix C's 0.475. The pinned 40-epoch YAML contains **0.2125** before CLI overrides, batch size **512**, world size **8**, momentum **0.9**, weight decay **0.0001**, and label smoothing **0.1**. Code excludes batch-normalization parameters from weight decay.

That YAML also uses progressive training resolution **160 to 192**, with its ramp from epochs **29 to 34**, and validation resolution **256** with left-right test-time augmentation. The paper's 224x224 explanatory example should not be substituted for the released data pipeline.

The unconfigured script has other defaults, including 30 epochs; the cited 40-epoch experiment depends on loading its configuration. None of these source differences should be silently reconciled into a supposedly unique reproducible command.

### Classification, retrieval, and systems protocols

Linear classification uses the trained heads or probes, while 1-NN uses the training set as a database and validation examples as queries. They measure different properties; their scores are not interchangeable.

Retrieval uses prefix-normalized embeddings and L2 distance. Exact search runs on **two A100-SXM4 GPUs with 40 GB each, CUDA 11.0**. HNSW32 runs on an **Intel Xeon 2.20 GHz CPU with 24 cores** (Appendix I). Timings below cover the **entire query set**, not one query and not the encoder or complete reranking pipeline.

Index construction, graph overhead, vector loading, and high-width candidate access also consume resources. Lower dimensions need not yield proportionate RAM savings once HNSW graph metadata dominates.

### Finetuning and ablations

Appendix K.1 adds MRL heads to a pretrained FF-2048 encoder and finetunes for **10 epochs** with learning rate **0.1**. Finetuning only the linear head is inadequate for strong tiny prefixes; unfreezing nonlinear convolutional blocks substantially helps.

Other ablations boost small-prefix losses, start at smaller bottlenecks, compare logarithmic/uniform schedules, and vary retrieval shortlist lengths. They show that the default equal weighting and geometric widths are useful choices, not mathematically optimal for every application.

## Results

### ImageNet classification: full width is not uniformly better

| Width | Linear FF | Linear MRL | Linear MRL-E | 1-NN FF | 1-NN MRL | 1-NN MRL-E |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 65.29 | 66.63 | 56.66 | 58.93 | 62.19 | 57.45 |
| 16 | 72.85 | 73.53 | 71.94 | 66.77 | 67.91 | 67.05 |
| 32 | 74.60 | 75.03 | 74.48 | 68.84 | 69.46 | 68.60 |
| 64 | 75.27 | 75.82 | 75.35 | 69.41 | 70.17 | 69.61 |
| 128 | 75.29 | 76.30 | 75.80 | 69.35 | 70.52 | 70.12 |
| 256 | 75.71 | 76.47 | 76.22 | 69.72 | 70.62 | 70.36 |
| 512 | 76.18 | 76.65 | 76.36 | 70.18 | 70.82 | 70.74 |
| 1024 | 76.63 | 76.76 | 76.48 | 70.34 | 70.89 | 71.07 |
| 2048 | 76.87 | 76.80 | 76.51 | 71.19 | 70.97 | 71.21 |

*Source: Appendix Tables 1 and 2; accuracy percentages. FF denotes a separately trained fixed-feature baseline at that width.*

![Figure 3: nearest-neighbor quality versus prefix width for MRL and compression baselines.](_assets/representation_2022_matryoshka-learning/nearest-neighbor-prefix-quality.svg)

*Original Figure 3.* MRL is particularly useful at small widths. The full-width endpoint does not establish dominance over every baseline, and MRL-E's smallest bottleneck loses substantial accuracy.

At width eight, MRL exceeds FF by **1.34 points** in linear classification and **3.26 points** in 1-NN, derived from Tables 1-2. Yet its full-width linear score is **0.07 points lower** than FF, and full-width 1-NN is **0.22 points lower**. MRL-E's width-eight linear score is **8.63 points below** FF (Table 1 arithmetic).

Post-hoc compression behaves differently: at width eight, Table 1's SVD linear score is **2.34**, while Table 2's SVD 1-NN score is **19.14**. Do not compare those two metrics as if they were the same evaluator.

### Adaptive classification: actual mean-width/accuracy pairs

| Expected final width | Classification accuracy (%) |
|---|---|
| $13.43\pm0.81$ | $73.79\pm0.10$ |
| $18.32\pm1.36$ | $75.25\pm0.11$ |
| $25.87\pm2.41$ | $76.05\pm0.15$ |
| $36.26\pm4.78$ | $76.28\pm0.16$ |
| $48.00\pm8.24$ | $76.43\pm0.18$ |
| $64.39\pm12.55$ | $76.53\pm0.19$ |
| $90.22\pm20.88$ | $76.55\pm0.20$ |
| $118.85\pm33.37$ | $76.56\pm0.20$ |

*Source: Appendix Table 3, averaged over 30 random 10K/40K tuning/evaluation splits. The source's reported plus/minus quantities are preserved, not relabeled as confidence intervals.*

The main text rounds the approximately 36-37 width result to **76.3%** and compares it with a 512-dimensional FF model to obtain the approximately **14-fold** reduction. That comparison uses the cascade/augmentation protocol; it should not be mixed blindly with Table 1's raw FF-512 value of 76.18.

Expected final width is not cumulative classification-head work, encoder width, or an exact fractional physical embedding stored for every example.

### Web-scale vision and masked language modeling

| Width | ALIGN 1-NN | ALIGN-MRL 1-NN | JFT ViT 1-NN | JFT ViT-MRL 1-NN | JFT ViT-MRL-E 1-NN |
|---:|---:|---:|---:|---:|---:|
| 12 | 11.90 | 43.57 | 27.07 | 53.61 | 51.54 |
| 768 | 68.00 | 67.85 | 72.10 | 71.85 | 71.31 |

*Source: Appendix Table 4, top-1 1-NN accuracy (%) on ImageNet-1K. Low-width baseline features come from the full-capacity web-scale model; they are not all independently trained low-width encoders.*

The large gains at small prefixes coexist with small full-width regressions. Appendix Table 5 additionally documents useful intermediate-width interpolation.

| Width | BERT FF MLM accuracy | BERT MRL MLM accuracy |
|---:|---:|---:|
| 12 | 60.12 | 59.92 |
| 24 | 62.49 | 62.05 |
| 48 | 63.85 | 63.40 |
| 96 | 64.32 | 64.15 |
| 192 | 64.70 | 64.58 |
| 384 | 65.03 | 64.81 |
| 768 | 65.54 | 65.00 |

*Source: Appendix Table 7, masked-language-modeling accuracy percentages. MRL is slightly below FF in every displayed row; this demonstrates feasibility and flexibility, not a uniform language-accuracy improvement.*

For ALIGN, Appendix Table 6 reports average positive text-image cosine similarity **0.27 to 0.49**, while random text-image similarity changes from **0.008 to -0.004**. Those similarities are not retrieval accuracy or proof of calibrated cross-model scores.

| ALIGN zero-shot setting | ImageNet-V1 | ImageNet-V2 | ImageNet-A | ImageNet-R | ObjectNet |
|---|---:|---:|---:|---:|---:|
| MRL, width 12 | 30.57 | 23.98 | 14.59 | 24.24 | 25.52 |
| MRL, width 768 | 62.26 | 55.15 | 37.84 | 76.73 | 49.26 |
| Original ALIGN baseline | 66.39 | 59.57 | 39.97 | 80.49 | 51.60 |

*Source: Appendix Table 18, zero-shot top-1 image classification accuracy (%). Its baseline is a full model, not an independently trained baseline for every prefix width.*

The full-width V1 score is **4.13 points below** that baseline (Table 18 arithmetic). The stronger positive-pair cosine separation therefore does not establish zero-shot non-regression, and Table 4's image 1-NN scores must not substitute for these cross-modal results.

### Retrieval: quality, coordinate work, and wall time

| Width | ImageNet-1K FF mAP@10 | ImageNet-1K MRL mAP@10 |
|---:|---:|---:|
| 16 | 61.63 | 62.94 |
| 64 | 63.26 | 64.69 |
| 2048 | 62.90 | 65.20 |

*Source: Appendix Table 8, static exact-search retrieval, percentages.*

![Figure 7: retrieval mAP@10 versus representation size.](_assets/representation_2022_matryoshka-learning/retrieval-quality-versus-width.svg)

*Original Figure 7.* Useful small prefixes support the shortlisting stage; retrieving class-relevant neighbors is distinct from reproducing a linear classifier's predictions.

| Dataset / retrieval rule | Shortlist width | Rerank width | MFLOPs | Top-1 (%) | mAP@10 (%) |
|---|---:|---:|---:|---:|---:|
| ImageNet-1K, full MRL | 2048 | n/a | 2624 | 70.97 | 65.20 |
| ImageNet-1K, adaptive MRL | 16 | 2048 | 21 | 70.90 | 65.27 |
| ImageNet-4K, full MRL | 2048 | n/a | 8606 | 30.87 | 17.20 |
| ImageNet-4K, adaptive MRL | 64 | 2048 | 269 | 30.81 | 17.10 |

*Sources: static rows from Tables 8 and 10; adaptive rows from Tables 11 and 12 with shortlist length 200. Costs use the paper's rounded accounting. Slightly higher adaptive mAP on 1K does not mean the shortlist reproduces the full ranking exactly.*

| Width | 1K ExactL2 seconds | 1K HNSW32 seconds | 4K ExactL2 seconds | 4K HNSW32 seconds |
|---:|---:|---:|---:|---:|
| 8 | 0.60 | 0.14 | 35.70 | 1.17 |
| 16 | 0.57 | 0.18 | 36.16 | 1.65 |
| 32 | 0.60 | 0.20 | 36.77 | 1.75 |
| 64 | 0.66 | 0.24 | 27.88 | 2.21 |
| 128 | 0.86 | 0.32 | 30.10 | 4.15 |
| 256 | 1.29 | 0.46 | 34.97 | 3.39 |
| 512 | 2.17 | 0.68 | 46.97 | 4.83 |
| 1024 | 3.89 | 1.05 | 70.59 | 7.14 |
| 2048 | 7.31 | 2.05 | 117.78 | 13.43 |

*Source: Appendix Table 19, total search time over each dataset's query set. ExactL2 and HNSW use different GPU/CPU platforms; these are not isolated single-query latencies.*

Section 4.3.1 advertises approximately **128-fold theoretical / 14-fold practical** gains for ImageNet-1K and **32-fold / 6-fold** for ImageNet-4K. Table 19's HNSW search-only numbers imply **$2.05/0.18\approx11.4$** for width 16 versus 2048, **$2.05/0.14\approx14.6$** for width eight, and **$13.43/2.21\approx6.1$** for 4K width 64.

Therefore the stated 16-dimensional 14-fold headline is not reproduced literally by that timing row, and the table does not supply a complete encoder-plus-rerank timing. Preserve the reported claim and measured components separately rather than declaring a verified universal 14-fold end-to-end speedup.

### Long-tail and robustness trade-offs

| ImageNetV2 few-shot, 1000-way | 1-shot | 3-shot | 5-shot | 7-shot | 9-shot |
|---|---:|---:|---:|---:|---:|
| FF, width 8 | 35.41 | 45.73 | 49.23 | 50.89 | 51.72 |
| MRL, width 8 | 35.37 | 45.69 | 49.25 | 50.85 | 51.73 |
| FF, width 2048 | 41.18 | 55.09 | 58.77 | 60.38 | 61.34 |
| MRL, width 2048 | 41.16 | 55.10 | 58.77 | 60.40 | 61.28 |

*Source: Appendix Table 15, nearest-class-mean accuracy (%). Ordinary few-shot accuracy is comparable to FF, not uniformly higher.*

In this experiment lower-shot accuracy saturates at smaller widths; the appendix notes that 32-dimensional 1-shot representations are already comparable to 2048-dimensional ones. This differs from FLUID's sequential long-tail protocol, where MRL improves the novel-tail subgroup:

| FLUID, width 2048 | Pretrain head | Novel head | Pretrain tail | Novel tail | Mean per class | Overall |
|---|---:|---:|---:|---:|---:|---:|
| FF | 86.40 | 37.09 | 71.74 | 10.77 | 37.04 | 52.67 |
| MRL | 85.60 | 36.83 | 70.34 | 12.88 | 37.46 | 52.18 |
| MRL-E | 83.01 | 29.99 | 65.37 | 7.60 | 31.97 | 47.16 |

*Source: Appendix Table 16, accuracy percentages; head/tail threshold is 50 examples. The novel-tail gain for MRL is 2.11 points, while overall accuracy falls 0.49 points. These are table-derived differences.*

At width 128, novel-tail accuracy changes from **5.54 to 8.41** for FF versus MRL (Table 16). Tail improvements are not blanket improvements in all FLUID groups, and the efficient variant is markedly weaker in this comparison.

| Dataset, width 2048 | FF | MRL-E | MRL |
|---|---:|---:|---:|
| ImageNet-V1 | 77.10 | 76.65 | 76.95 |
| ImageNet-V2 | 64.69 | 64.17 | 64.93 |
| ImageNet-R | 37.10 | 34.29 | 35.07 |
| ImageNet-A | 2.93 | 3.49 | 3.59 |
| ImageNet-Sketch | 24.05 | 23.01 | 23.70 |

*Source: Appendix Table 17, top-1 accuracy percentages under that table's robustness protocol. Do not mix its V1 figures with Table 1's classification values.*

MRL's ImageNet-A gain is **0.66 points**, but ImageNet-R falls **2.03 points** and Sketch falls **0.35 points**, derived from Table 17. The abstract's robustness description is thus not a universal non-regression guarantee.

### What the ablations establish

Section 5 and Figures 9-11 interpret the information ordering. At tight bottlenecks, an image can still be assigned to a plausible superclass while its fine-grained category is wrong; the paper evaluates **31-way superclass classification** as well as ordinary fine labels. Coarse hierarchy is observed in representations trained for the original task, not imposed by a separate superclass-training objective.

Grad-CAM examples sometimes focus on the wrong object or confuse related subclasses at low width. Additional coordinates can improve fine discrimination, but other examples become less accurate at higher widths. This supports a coarse-to-fine aggregate interpretation, not a guarantee of semantic purity or per-example monotonic improvement.

Appendix Table 26 and K.1 show that ordering can be induced through finetuning, but changing only the last linear layer is insufficient at the smallest widths. This is not a free post-hoc truncation operation on an unchanged ordinary encoder.

Table 27's width-eight loss-boosted model improves linear accuracy from **66.63 to 69.53** compared with default MRL. Its weighting changes the trade-off; no single weighting is established as optimal for all tasks.

Tables 28-29 investigate smaller initial widths and uniform spacing. Tables 30-31 vary candidate count. The paper also observes examples/classes that become less accurate with larger widths and an oracle routing gain up to **4.6 points** (Section 5): this is an upper-bound thought experiment, not a deployable label-free routing policy.

## Limitations & follow-ups

1. **The encoder is still full-sized.** Short vectors reduce downstream storage/work, not automatically the model's forward pass, attention, convolutional cost, or parameter count.

2. **Training matters.** An arbitrary model's first coordinates are not a Matryoshka representation. Finetuning can induce ordering, but the nonlinear encoder usually needs to adapt for strong small prefixes.

3. **Quality is not monotone or uniformly dominant.** Some classes favor smaller widths; full-width MRL can regress against FF. MRL-E saves head parameters but can lose badly at tiny dimensions or on long-tail tasks.

4. **Intermediate widths are empirically useful, not guaranteed.** They were not all directly optimized. Classification also needs a compatible head, unlike direct nearest-neighbor use.

5. **Normalization and coordinate order are part of the contract.** Both query and database must use the intended prefix and metric. Prefixes of normalized vectors generally need renormalization for unit-cosine scoring.

6. **Adaptive routing needs validation and calibration.** Softmax confidence is not guaranteed to identify every error, and an oracle choice of width is not an available inference algorithm.

7. **Shortlisting/funnels lose candidates irreversibly.** Larger rerank embeddings cannot recover omitted items. ANN behavior, candidate count, dataset difficulty, and width all interact.

8. **Search savings do not equal total storage or end-to-end savings.** Higher-width vectors, graph metadata, encoding, and data access remain. Approximate-search complexity and latency are implementation/data dependent, not guaranteed by a dimension ratio.

9. **Protocol and source inconsistencies matter.** Training LR/batch defaults, final versus cumulative cascade cost, timing provenance, and metric denominators must be specified rather than silently guessed.

10. **The original language experiment is MLM, not modern sentence retrieval.** Do not transfer ImageNet class-retrieval gains or masked-token scores directly to a multilingual sentence-embedding benchmark.

**Modern sentence-embedding use.** [Jina Embeddings v3](retrieval_2024_jina-embeddings-v3.md), [mGTE](retrieval_2024_mgte.md), and [Nomic Embed v2 MoE](retrieval_2025_nomic-embed-v2-moe.md) use related prefix-training ideas with their own objectives, datasets, adapters, and width schedules. They are useful application examples, not identical reproductions of the original ResNet/ALIGN/BERT study.

**Evaluation breadth.** [MTEB](benchmark_2022_mteb.md) evaluates diverse text-embedding tasks. Such task-level testing is needed when selecting a deployed sentence-embedding width; a single training loss or full-width average cannot certify every smaller prefix.

**Other compression and indexing methods remain complementary.** MRL orders features during learning; quantization, ANN indexing, and post-hoc projection alter different parts of the retrieval system. Combining them requires measuring the resulting quality and memory trade-off, not assuming their separate speedup factors multiply.

## Links

- **arXiv:** [abs, v4](https://arxiv.org/abs/2205.13147v4) | [HTML, v4](https://arxiv.org/html/2205.13147v4) | [PDF, v4](https://arxiv.org/pdf/2205.13147v4).
- **Code:** [official RAIVNLab/MRL repository](https://github.com/RAIVNLab/MRL) | [inspected snapshot](https://github.com/RAIVNLab/MRL/tree/7ccb42df6be05f3d21d0648aa03099bba46386bf).
- **Implementation:** [loss and heads](https://github.com/RAIVNLab/MRL/blob/7ccb42df6be05f3d21d0648aa03099bba46386bf/MRL.py) | [training](https://github.com/RAIVNLab/MRL/blob/7ccb42df6be05f3d21d0648aa03099bba46386bf/train/train_imagenet.py) | [40-epoch configuration](https://github.com/RAIVNLab/MRL/blob/7ccb42df6be05f3d21d0648aa03099bba46386bf/train/rn50_configs/rn50_40_epochs.yaml).
- **Retrieval implementation:** [README](https://github.com/RAIVNLab/MRL/blob/7ccb42df6be05f3d21d0648aa03099bba46386bf/retrieval/README.md) | [reranking](https://github.com/RAIVNLab/MRL/blob/7ccb42df6be05f3d21d0648aa03099bba46386bf/retrieval/reranking.ipynb) | [metrics](https://github.com/RAIVNLab/MRL/blob/7ccb42df6be05f3d21d0648aa03099bba46386bf/retrieval/compute_metrics.ipynb).
- **Hugging Face:** no Hugging Face release used to substantiate the original experiments; official model-release instructions are in the repository.
- **Project page / pretrained models:** [official README](https://github.com/RAIVNLab/MRL#readme).
- **Blog posts:** no secondary blog used for numerical claims.
- **Talks / videos:** no separate recording used as a source.
- **OpenReview / venue page:** [NeurIPS 2022 proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/c32319f4868da7613d78af9993100e42-Abstract-Conference.html).
- **Papers-with-Code:** not used as a primary source.
- **Original figure sources:** [Figure 1 diagram](https://arxiv.org/html/2205.13147v4/teaser_nested.png), [Figure 3](https://arxiv.org/html/2205.13147v4/knn_classification-dim-x-acc.svg), [Figure 6](https://arxiv.org/html/2205.13147v4/CASCADE-vs-MRL.svg), [Figure 7](https://arxiv.org/html/2205.13147v4/MAP_10-dim-x-acc.svg).
- **Related local recaps:** [MTEB](benchmark_2022_mteb.md), [Jina Embeddings v3](retrieval_2024_jina-embeddings-v3.md), [mGTE](retrieval_2024_mgte.md), [Nomic Embed v2 MoE](retrieval_2025_nomic-embed-v2-moe.md).

**BibTeX:**

```bibtex
@inproceedings{kusupati2022matryoshka,
  title = {Matryoshka Representation Learning},
  author = {Kusupati, Aditya and Bhatt, Gantavya and Rege, Aniket
            and Wallingford, Matthew and Sinha, Aditya and Ramanujan, Vivek
            and Howard-Snyder, William and Chen, Kaifeng and Kakade, Sham
            and Jain, Prateek and Farhadi, Ali},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2022},
  eprint = {2205.13147},
  archivePrefix = {arXiv}
}
```
