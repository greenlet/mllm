# A high-dimensional abstraction phase in language models - Cheng et al., 2024

> **Title:** Emergence of a High-Dimensional Abstraction Phase in Language Transformers.  
> **arXiv:** [2405.15471v4](https://arxiv.org/abs/2405.15471v4), revised 30 April 2025; first posted 24 May 2024. The filename follows the original publication year.  
> **Venue:** ICLR 2025; [OpenReview record](https://openreview.net/forum?id=0fD3iIBhlV).  
> **Authors:** Emily Cheng, Diego Doimo, Corentin Kervadec, Iuri Macocco, Jade Yu, Alessandro Laio, Marco Baroni.  
> **Affiliations:** Universitat Pompeu Fabra, Area Science Park, University of Toronto, SISSA, and ICREA.  
> **Primary sources:** [versioned HTML](https://arxiv.org/html/2405.15471v4), [versioned PDF](https://arxiv.org/pdf/2405.15471v4), and [author code snapshot](https://github.com/chengemily1/id-llm-abstraction/tree/4a170a2d8195729a3337a54392f054780b385225). Section, figure, and appendix references below refer to v4. Code observations refer to this snapshot, not an assumed exact archive of every published experiment.

## TL;DR

Across five causal language models and three text corpora, Cheng et al. find an early-to-middle-layer **peak in the intrinsic dimension of last-token representations**, coinciding with a transition from surface-form information toward syntactic and semantic features. Representations in this phase have related neighborhood structures across models and are the first to approach their eventual probing and frozen-feature transfer performance, which generally remains high afterward. An earlier peak onset correlates with lower next-token surprisal, while the evidence linking peak height to prediction quality is weaker and not conventionally significant. The findings characterize an empirical processing phase, not a proof of a thermodynamic phase transition, causal necessity of high dimension, or a ready-made pruning algorithm.

## Problem & motivation

### A low-dimensional language manifold can still expand inside a model

Every layer of an autoregressive transformer transforms the context into features useful for predicting the next token. Hidden width alone does not explain where the model extracts word identity, syntax, semantics, or prediction-specific information.

The paper starts from two ideas that can initially appear contradictory:

- Natural-language representations occupy far fewer effective dimensions than the model's hidden width.
- Within that already compressed space, a **relative increase** in geometric dimension may support richer linguistic processing.

These are compatible. The main models have hidden width **4096**, while the reported intrinsic dimensions are of order **tens**, not thousands (per Sections 3.1 and 4.1). Calling one region "high-dimensional" means high relative to other layers' estimated manifold dimensions, not close to filling the entire ambient space.

The question is therefore not simply whether representations compress, but **where they expand or contract, and what those changes imply about their function**.

### Why compare geometry with behavior?

A layerwise dimension curve by itself cannot establish what a representation contains. A peak could reflect meaningful linguistic distinctions, sensitivity to nuisance variation, or measurement artifacts.

The authors triangulate with several forms of evidence:

1. Compare ordinary text with corpus-level token shuffles.
2. Observe how the curve develops during pretraining.
3. Measure directional neighborhood similarity between layers and models.
4. Train probes for surface, syntactic, and semantic properties.
5. Test frozen-feature transfer to sentiment and toxicity classification.
6. Relate peak characteristics to next-token prediction quality.

The contribution is the convergence of these observations. No single diagnostic alone proves the proposed abstraction mechanism.

### A direct contrast with the preceding transformer-geometry study

[Valeriani et al.](intrinsic-dimension_2023_transformer-representation-geometry.md) associate semantic organization with a low-ID intermediate region, primarily in protein and image transformers. Cheng et al. instead associate the **first substantial linguistic abstraction** with an ID expansion in text models.

The papers do not measure identical objects. Valeriani et al. average token representations and evaluate nearest-neighbor semantic organization; this paper uses the **last contextual token** and learned linguistic/transfer probes. Domains, extraction points, and dimension estimators also differ.

The contrast is scientifically important: it rules out treating "lower ID is always more semantic" as a general law. It does not establish that one study invalidates the other.

## Key idea

### Follow one contextual vector per input through the residual stream

For model $m$, textual context $c_i$, and hidden-state index $\ell$, let

$$
x_i^{(m,\ell)}
=
h_{t_i}^{(m,\ell)}(c_i)
\in\mathbb R^{D_m},
$$

where $t_i$ is the position of the final non-padding model token and $D_m$ is the hidden width. For $N$ aligned contexts,

$$
X^{(m,\ell)}
=
\begin{bmatrix}
(x_1^{(m,\ell)})^\top\\
\vdots\\
(x_N^{(m,\ell)})^\top
\end{bmatrix}
\in\mathbb R^{N\times D_m}.
$$

The last position can attend to the whole preceding context under causal attention. This does not guarantee that it preserves every detail of that context; it gives it access to the full input available for next-token prediction.

The study then measures three different properties:

- **Intrinsic dimension:** how many local geometric degrees of freedom the sample cloud exhibits.
- **Information imbalance:** whether nearest neighbors in one representation remain nearby in another, with an explicit direction.
- **Probe/transfer performance:** whether supervised readouts can recover specific labels from frozen representations.

The high-ID phase is meaningful because these properties change together, not because dimension is itself a semantic label.

### Estimate dimension across neighborhood scales with GRIDE

Let $r_{i,k}$ and $r_{i,2k}$ be the distances from sample $i$ to its $k$th and $2k$th nearest **other** samples. Define

$$
\mu_{i,2k,k}
=
\frac{r_{i,2k}}{r_{i,k}}
\geq1.
$$

The Generalized Ratios Intrinsic Dimension Estimator, **GRIDE**, models these ratios using

$$
f(\mu\mid d,k)
=
\frac{d(\mu^d-1)^{k-1}}
{B(k,k)\mu^{d(2k-1)+1}},
\qquad \mu\geq1,
$$

where $d>0$ is dimension, $k$ is the neighbor scale, and $B(k,k)$ is the beta function. The estimator numerically maximizes the ratio likelihood over $d$ (per Section 3.4).

For $k=1$, this becomes the Pareto density of [TwoNN](intrinsic-dimension_2017_twonn-estimator.md):

$$
f(\mu\mid d,1)=d\mu^{-d-1}.
$$

Larger $k$ probes farther neighbors. It does **not** eliminate the local-density assumption; it requires that the approximation remain useful over the neighborhood extending to rank $2k$.

### Compare representations directionally with information imbalance

For two aligned representation spaces $A$ and $B$, let $r_{ij}^{A}$ and $r_{ij}^{B}$ be the neighbor **ranks** of example $j$ relative to query $i$. Self is excluded, and the nearest other point has rank one.

The paper's information imbalance is

$$
\Delta(A\to B)
=
\frac{2}{N^2}
\sum_{\substack{i,j\\r_{ij}^{A}=1}}
r_{ij}^{B}.
$$

This is Equation 1. There is one selected neighbor per query: find the nearest neighbor in $A$, then ask where that same example ranks in $B$.

- A small value means an $A$-neighbor tends also to be close in $B$.
- A value near one is the random-ranking baseline.
- In general, $\Delta(A\to B)\ne\Delta(B\to A)$.

The direction matters. Symmetric similarity measures cannot distinguish a representation whose neighborhoods predict another space from the reverse relationship.

The authors call low imbalance evidence of directional "information containment." Operationally, it is **predictability of local neighbor ranks**, not Shannon mutual information, a proof of recoverability by a decoder, or a theorem about all information in the input.

## How it works

### 1. Build aligned ordinary and shuffled context samples

For each of three source corpora, sample **50,000 distinct contexts of 20 typographic tokens**, without replacement, then divide them into **five partitions of 10,000** contexts (per Section 3.2).

"Typographic tokens" here means corpus-text tokens, not necessarily the subword tokens produced by each model's tokenizer. The same text can therefore produce different model-token lengths across model families.

Contexts need not end at a sentence boundary. They are generic local windows, not carefully curated complete sentences.

For the shuffled condition, randomize token order in the **source corpus first**, then sample contexts using the same procedure. This preserves the corpus unigram distribution while disrupting ordinary syntactic and semantic structure. It is not the same intervention as permuting only the words inside each original window.

The repository's text files contain a tab-separated **21st target token** for surprisal evaluation. The representation extractor reads only the first field: the target must not leak into the context used to predict it.

### 2. Extract last-real-token hidden states from frozen models

Run each base model in evaluation mode with hidden states enabled, without updating its parameters. For each layer, gather the representation at the final real input token:

$$
X^{(m,\ell)}_{i,:}
=
H^{(m,\ell)}_{i,t_i,:},
\qquad
H^{(m,\ell)}
\in\mathbb R^{b\times T_{\max}\times D_m}
$$

for a batch of size $b$ padded to $T_{\max}$ positions.

This is **not mean pooling** and not necessarily the representation of an EOS token. The relevant index follows the tokenizer's actual non-padding positions.

The paper uses the Hugging Face `hidden_states` sequence and describes the vectors as residual-stream states after attention and MLP updates. Reproductions must record the exact library version and index convention: hidden-state outputs commonly also include an embedding-stage entry, and the final returned state may include the model's final normalization. A numerical layer index is not automatically interchangeable with another implementation's pre-attention normalization hook.

```mermaid
flowchart TD
    A["Three corpora: ordinary and corpus-shuffled text"] --> B["Aligned 20-word contexts; target kept separate"]
    B --> C["Five frozen causal LMs"]
    C --> D["Last non-padding token at every hidden-state index"]
    D --> E["Five partitions of 10000 contexts"]
    E --> F["Euclidean neighbor distances and ranks"]
    F --> G["GRIDE at multiple neighbor scales"]
    G --> H["Select stable scale per model/corpus/condition"]
    H --> I["ID profile and first peak boundaries"]
    F --> J["Directional information imbalance across layers/models"]
    D --> K["Frozen-feature linguistic and transfer probes"]
    I --> L["Compare geometry with abstraction and prediction quality"]
    J --> L
    K --> L
    M["Next-token surprisal"] --> L
```

The diagram distinguishes the label-free geometric computations from supervised probes. It also distinguishes repeated data partitions from repeated probe-training seeds.

### 3. Compute Euclidean geometry within each partition

The distance is

$$
\delta_{ij}
=
\|x_i-x_j\|_2.
$$

For ID estimation, each partition supplies its own neighbors. For cross-model or interlayer imbalance, the rows must refer to the **same contexts in the same order**.

Equal row counts are not enough to establish alignment. A jointly applied permutation of rows preserves the comparison; independent permutations destroy it.

Self-neighbors, exact duplicates, and distance ties require explicit treatment. The released ID script calls DADApy's `remove_identical_points()` before estimation. Independently removing rows from two spaces and then comparing rank arrays without a common identity mapping would be invalid.

Squared Euclidean distances preserve neighbor rankings, and hence rank-based imbalance, but change the GRIDE distance ratios. If

$$
\mu'=\mu^q
$$

because a distance is raised to a positive power $q$, then the same ideal ratio distribution corresponds to dimension $d/q$. In particular, accidentally using squared distances halves the estimated dimension. This is a geometric-estimator issue even if every nearest-neighbor index remains correct.

### 4. Fit GRIDE with a stable likelihood

For fixed $k$, use all valid ratios in the selected sample. Assuming ratios are independent across points gives

$$
\widehat d
=
\underset{d>0}{\operatorname{argmax}}
\sum_{i=1}^{N}\log f(\mu_i\mid d,k).
$$

Neighbor ratios actually share observations, so this is a working likelihood, not an assertion that the sample contains $N$ independent geometric experiments.

For implementation, let $a_i=\log\mu_i$. An algebraically equivalent log-likelihood is

$$
\mathcal L(d)
=
N\log d
-N\log B(k,k)
-(kd+1)\sum_i a_i
+(k-1)\sum_i\log(1-e^{-da_i}).
$$

This form avoids constructing $\mu_i^d$ directly. A stable numerical implementation evaluates the final logarithm using an `expm1`-based expression when $da_i$ is small.

The score equation is

$$
\frac{\partial\mathcal L}{\partial d}
=
\frac{N}{d}
-k\sum_i a_i
+(k-1)\sum_i\frac{a_i}{e^{da_i}-1}.
$$

For informative strictly positive $a_i$, its derivative is

$$
\frac{\partial^2\mathcal L}{\partial d^2}
=
-\frac{N}{d^2}
-(k-1)\sum_i
\frac{a_i^2e^{da_i}}{(e^{da_i}-1)^2}
<0.
$$

Thus a bracketed positive-root search for the score is a useful implementation strategy. These expanded equations make the paper's numerical maximum-likelihood prescription explicit; they are derivations of the stated density, not additional methods claimed as contributions by the authors.

For $k=1$, the solution simplifies to

$$
\widehat d
=
\frac{N}{\sum_i\log\mu_i},
$$

the uncorrected TwoNN maximum-likelihood estimate. It is not the same finite-sample estimator as a trimmed CDF regression.

An equivalent distributional interpretation is

$$
U=\mu^{-d}\sim\operatorname{Beta}(k,k).
$$

Under a locally uniform point process, this follows from ratios of cumulative neighbor volumes. It explains both the beta-function normalization and the reduction to TwoNN.

Input validation should require enough non-self samples to reach rank $2k$, positive denominator distances, and a documented policy for ties or duplicates. A numerical optimizer cannot repair a geometrically invalid ratio sample.

### 5. Select a meaningful neighborhood scale

Small neighborhoods can reflect sampling noise; very large ones can cross density changes or manifold curvature. The paper therefore inspects dimension as a function of $k$ and chooses a reasonably stable region.

An important qualification is that **one scale is selected for all layers of each model/corpus/condition**, not an independently optimized scale for every layer (per Appendix C.1). The selected scales are not identical across all models or across ordinary and shuffled text.

The authors inspect powers-of-two scales, with **$k=32$** a typical choice, and test nearby scales such as **16, 32, and 64** for shape robustness. The released computation requests a maximum range of **$2^{13}$**; that range setting is not the chosen scale used in every published curve.

A nearest-neighbor scale is also not a sample-decimation factor. GRIDE changes the neighbor ranks used in the ratio while retaining the sample population.

### 6. Delimit the first ID peak

Section 3.4 gives a conventional definition:

- Find the relevant ID maximum.
- Place the end of the peak at the closest subsequent inflection point.
- Use the ID value at that endpoint as the threshold for locating the beginning before the maximum.

The text describes the beginning as the last pre-maximum layer with a value equal to or above the endpoint value. It does not provide complete smoothing, inflection detection, crossing-selection, or tie-breaking code. Treat the displayed peak intervals as an operational convention, not a uniquely specified automatic detector recoverable from that sentence alone.

This matters because peak onset is used in the correlation analysis. Changing the smoothing or boundary rule can move the estimated onset even when the broad curve is unchanged.

### 7. Interpret information imbalance with its finite-sample normalization

For $N$ examples, identical nearest-neighbor relations give

$$
\Delta(A\to A)=\frac{2}{N},
$$

not exactly zero. For $N=10000$, this floor is **0.0002**, an explanatory consequence of Equation 1 rather than a reported empirical score.

If the target-space rank of each selected source neighbor is uniformly random over $1,\ldots,N-1$, its expected value is $N/2$, so

$$
\mathbb E[\Delta(A\to B)]=1.
$$

The maximum possible normalized value is

$$
\Delta_{\max}
=
\frac{2(N-1)}{N},
$$

which approaches two. Therefore **one is the random baseline, not a hard upper bound**.

With average target rank $\overline r_B$ among the source-neighbor pairs,

$$
\Delta(A\to B)=\frac{2\overline r_B}{N}.
$$

For the paper's $10000$-sample partitions, a threshold of **0.1** corresponds to an average target rank at most **500**. This does not mean that 90% of the exact nearest-neighbor identities are preserved.

A natural $q$-neighbor generalization is

$$
\Delta_q(A\to B)
=
\frac{2}{N^2q}
\sum_i\sum_{j:r_{ij}^{A}\leq q}r_{ij}^{B}.
$$

This clarifies the role of the code's neighbor-count argument. The principal formula and released command use **$q=1$**; this $q$ is separate from the GRIDE scale $k$.

### 8. Use directional profiles to detect functional changes

The analysis asks:

- **How well does layer $\ell$ predict initial-layer neighborhoods?** A peak in $\Delta(\ell\to\mathrm{first})$ indicates that locally similar examples at $\ell$ are relatively distant in the initial representation.
- **How well does it predict final-layer neighborhoods?** $\Delta(\ell\to\mathrm{last})$ characterizes a different relation; the paper does not find a comparably clear link between this curve and the first ID peak.
- **How many subsequent layers remain locally predictable?** The forward scope counts contiguous future layers before the imbalance exceeds a threshold.

For layer $\ell$ among $L$ analyzed layers, the forward scope can be formalized as

$$
S_\tau(\ell)
=
\max\left\{
s\in\{0,\ldots,L-\ell\}:
\Delta(\ell\to\ell+t)\leq\tau
\text{ for every }1\leq t\leq s
\right\}.
$$

The paper uses **$\tau=0.1$** (per Section 4.1 and Figure 3). The word **contiguous** is important: a later return below threshold does not extend the initial uninterrupted scope.

A scope dip around the peak means that the peak region's neighborhood relations cease to predict some subsequent representations, consistent with a processing transition. It does not mean that the whole model literally destroys its input information.

### 9. Compare different models without aligning coordinate axes

Construct a matrix of

$$
\Delta\bigl(X^{(m,\ell)}\to X^{(n,j)}\bigr)
$$

for source layers $\ell$ of one model and target layers $j$ of another, using aligned contexts. Compute both directions.

Because ranks are used, the comparison does not require the two models' neurons or coordinate systems to line up. Low imbalance is invariant to transformations that preserve within-space neighbor ordering.

Cross-model peak intersections often have low imbalance, but low values also occur outside them. The paper's own interpretation is that high ID might be a sufficient rather than necessary signature of cross-model similarity in the observed setting; it is not a proven sufficiency theorem.

![Cross-model directional information imbalance for Llama and Pythia, original Figure 4 left panel](_assets/intrinsic-dimension_2024_lm-abstraction-phase/cross-model-information-imbalance.svg)

*Original Figure 4, left panel. Shaded layer intervals mark the ID peaks; symbols distinguish the two directions and low-imbalance ranges. Pythia-to-Llama and Llama-to-Pythia need not agree. Missing high-imbalance pairs should not be read as missing experiments, and low rank imbalance does not imply equality of hidden vectors.*

The authors also compare linear CKA, obtaining broadly coherent cross-model structure (Appendix H). Neighborhood overlap and representational similarity analysis were considered, but did not yield interpretable results in their analysis. This is not a universal rejection of those metrics.

### 10. Probe frozen representations rather than finetuning the backbone

For a linguistic label $y$, fit a small MLP to each layer's last-token vectors. With a one-hidden-layer probe,

$$
z_i
=
\sigma(W_1x_i+b_1),
\qquad
p(y\mid x_i)
=
\operatorname{softmax}(W_2z_i+b_2),
$$

where $\sigma$ is logistic activation and $z_i$ has **200 dimensions** (per Appendix I.2).

For the two binary downstream tasks, use a linear readout, for example

$$
p(y_i=1\mid x_i)
=
\sigma(w^\top x_i+b).
$$

Only the readout parameters are trained. Updating the language model would alter the geometric object whose ID is being related to performance.

These probes measure **accessible information for particular readouts and datasets**. A poor probe score is not a formal proof that the underlying representation contains no information about the label.

## Training / data

### Main pretrained models

All five main models have **32 transformer layers and hidden width 4096**, with approximately **6.5-8 billion parameters** (per Section 3.1).

| Model used in the study | Identifier in the released README | Important qualification |
|---|---|---|
| Llama-3-8B | `meta-llama/Meta-Llama-3-8B` | Base pretrained model, not an instruction-tuned variant |
| Mistral-7B | `mistralai/Mistral-7B-v0.1` | Base v0.1 checkpoint |
| OLMo-7B | `allenai/OLMo-7B` | Public model family and training-data description |
| OPT-6.7B | `facebook/opt-6.7b` | Learned absolute positions, unlike the rotary-position main alternatives |
| Pythia-6.9B | `EleutherAI/pythia-6.9b` | Appendix B instead links the `pythia-6.9b-deduped` checkpoint; exact reproduction must resolve this discrepancy |

Source: Section 3.1, Appendix B, and the pinned repository README. The identifiers describe the inspected materials, not a claim that the two Pythia variants are identical.

Architecture differences include sequential versus parallel attention/MLP updates, positional encoding, nonlinearities, and attention implementations. Equal layer count and width help compare depth profiles but do not make this a controlled experiment varying only one design feature.

The underlying pretraining objective is causal next-token prediction:

$$
\mathcal L_{\mathrm{LM}}(\theta)
=
-\sum_t\log p_\theta(w_t\mid w_{<t}).
$$

The paper analyzes existing pretrained models and checkpoints; it does not prescribe or rerun a common pretraining optimizer, schedule, or token budget for all five.

### Geometry corpora and repetition structure

| Corpus | Source used | Sampling per condition | Source location |
|---|---|---|---|
| Bookcorpus | Hugging Face Bookcorpus | 50,000 distinct 20-typographic-token windows; five 10,000-window partitions | Section 3.2 |
| Pile | Hugging Face `NeelNanda/pile-10k` document subset | Same window/partition construction | Section 3.2 and Appendix B |
| WikiText-103 | Hugging Face Wikitext | Same window/partition construction | Section 3.2 |

Each has both ordinary and corpus-shuffled conditions. "Pile-10k" describes the source document collection, not the total number of sampled windows.

The principal geometry averages combine **three corpora and five partitions each**, giving **15 partition-level results per model**, not 15 independently pretrained models. The displayed geometry bands are **plus/minus two standard deviations** over these results (per Figures 1-3), not confidence intervals or standard errors of model training.

The paper additionally checks **128-token** contexts for Pythia and OPT on Pile and reports very similar results (Section 3.2, footnote 2). This is a useful limited context-length check, not a comprehensive analysis of long-context processing.

### Exact GRIDE scales for the main experiments

Each entry is the rank $k$ in the ratio $r_{2k}/r_k$, held fixed across layers for that combination. Values are from **Appendix C, Table C.1(a)**.

| Model | Bookcorpus ordinary | Bookcorpus shuffled | Pile ordinary | Pile shuffled | Wikitext ordinary | Wikitext shuffled |
|---|---:|---:|---:|---:|---:|---:|
| Llama | 32 | 128 | 64 | 128 | 64 | 16 |
| Mistral | 64 | 128 | 128 | 256 | 64 | 32 |
| OLMo | 32 | 8 | 32 | 128 | 32 | 16 |
| OPT | 16 | 16 | 32 | 16 | 16 | 16 |
| Pythia | 32 | 32 | 32 | 64 | 32 | 16 |

The selected $k$ is not always 32. In particular, ordinary and shuffled conditions can be evaluated at different scales after their respective scale analyses.

The Pythia checkpoint plot uses steps **512, 4000, 16000, 64000, and 143000** (per Figure 1). Additional checkpoint scales are from **Table C.1(b)**:

| Corpus | Step 512 | Step 4000 | Step 16000 | Step 64000 |
|---|---:|---:|---:|---:|
| Bookcorpus | 32 | 32 | 32 | 32 |
| Pile | 4 | 32 | 32 | 64 |
| Wikitext | 4 | 32 | 32 | 32 |

The main final-checkpoint scale choices are given in the preceding main-experiment table.

Appendix D also tests **Pythia-2.8B** and **Pythia-12B** on Wikitext. Their hidden widths are **2560** and **5120**, respectively; the main **6.9B** model has width **4096**. Table C.1(c) uses **$k=32$** for 2.8B and **$k=16$** for 12B.

### Linguistic probing tasks

The five retained tasks come from the SentEval probing collection (per Appendix I.1):

| Task | Target | What it is intended to probe |
|---|---|---|
| Sentence Length | Sentence length binned into five intervals | Surface-form information |
| Word Content | Which of 1000 designated words occurs | Lexical content |
| Bigram Shift | Whether two adjacent tokens were swapped | Sensitivity to local syntactic well-formedness |
| Coordination Inversion | Whether coordinated clauses were reordered | Plausibility of event/state order |
| Odd Man Out | Whether a noun or verb was replaced by a random same-part-of-speech word | Semantic coherence |

These are operational probes, not exhaustive definitions of syntax or semantics. Clause-order and word-replacement labels can depend on regularities beyond the intended abstract category.

The authors exclude **Past Present, Subject Number, and Object Number** because of ceiling effects, and **Top Constituents and Tree Depth** because their results were hard to interpret and might depend on mismatched automatic parse assumptions (Appendix I.1). Thus the retained suite is not an unfiltered survey of every linguistic property.

The probe recipe, from **Appendix I.2**, is:

| Setting | Value |
|---|---|
| Hidden layers | One |
| Hidden width | 200 |
| Activation | Logistic |
| L2 regularization coefficient | 0.0001 |
| Seeds | 1, 2, 3, 4, 5 |
| Other settings | Scikit-learn defaults |
| Data | Training and test splits supplied by Conneau et al. |

The paper does not pin the scikit-learn version or list every default optimizer parameter. A modern library installation is not, by itself, an exact reconstruction of the training environment.

The control repeats experiments with shuffled labels at training and test time. The prose/caption elsewhere says "shuffled corpora," but Appendix I.3 describes **label shuffling** as the intended selectivity control. These interventions should not be silently conflated.

The source says chance-level control accuracy makes ordinary accuracy equivalent to selectivity. Strictly, if selectivity is accuracy minus control accuracy, a constant chance baseline preserves trends/rankings but shifts numerical values; it does not make the two quantities numerically identical.

### Downstream frozen-feature transfer

The two tasks and the recipe are from **Appendix J**:

| Task | Sample | Split | Readout |
|---|---|---|---|
| Toxicity detection | Random balanced Jigsaw subset, **30,588 comments** | Random 80% train / 20% validation | One binary linear probe per layer |
| Sentiment classification | **25,000 IMDb reviews** from the Hugging Face training split | Random 80% train / 20% validation | One binary linear probe per layer |

Training uses **1000 epochs**, learning rate **0.0001**, and seeds **32, 36, 42, 46, 52**. The language model remains frozen.

The text says it reports the "best validation accuracy over 5 random seeds," while Figures 7 and J.1 show curves with **plus/minus two standard deviations over five seeds**. These statements do not unambiguously specify whether "best" refers to checkpoint/epoch selection within each run or selection across seeds. The recap therefore does not invent an aggregation rule.

The appendix also does not specify the linear-probe optimizer, loss implementation, batching, all text truncation choices, or a held-out test evaluation. A standard binary cross-entropy objective is

$$
\mathcal L_{\mathrm{bin}}
=
-\frac1n\sum_i
\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right],
$$

but this equation describes the usual binary readout problem, not an independently verified implementation detail of the unreleased transfer-training code.

Validation accuracy after repeated epoch selection is not an unbiased test-set estimate. No new state-of-the-art sentiment or toxicity classifier is claimed.

### Surprisal and model-quality comparison

The paper correlates model/corpus peak statistics with average next-token **surprisal in bits**:

$$
s(w\mid c)=-\log_2p(w\mid c),
\qquad
\overline s=\frac1N\sum_i s(w_i\mid c_i).
$$

For a consistently defined event/tokenization unit, perplexity is

$$
\operatorname{PPL}=2^{\overline s}.
$$

Because exponentiation is monotonic, replacing surprisal with perplexity preserves the Spearman ranking for those same values (per Section 4.2, footnote 4).

This does not solve cross-tokenizer comparability automatically. A typographic target word may require multiple model tokens; likelihood aggregation and boundary conventions must be controlled when reproducing the cross-family comparison. The released four-script workflow does not provide a complete surprisal implementation.

### Compute and release boundaries

Appendix A reports a cluster with **12 nodes**, each containing **five NVIDIA A30 GPUs and 48 CPUs**. Representation extraction takes a few wall-clock hours per model/dataset combination; ID computation about **0.5 hours**; information imbalance about **two hours**; probes/transfer classifiers up to **two days per task**. The authors estimate about **20 days total wall-clock time**, including preliminary and failed experiments after accounting for parallelization.

These are the paper's compute estimates, not timings measured for this recap. They are not equivalent to adding all available GPU capacities into a single reported GPU-hour budget.

The public snapshot contains context samples and scripts for extraction, ID, distance ranks, and imbalance. It does not include the full plotting/scale-selection workflow, every probe/transfer training script, or a pinned dependency environment.

This recap checked the source equations, result statements, scale tables, four original figure panels, and the public scripts. It did **not** rerun GPU extraction or reproduce the empirical language-model/probe curves.

### Implementation details that affect exact reproduction

| Surface | Inspected implementation | Consequence |
|---|---|---|
| Model numerical precision | Extractor loads with `load_in_8bit=True` | Record quantization and library versions; no sensitivity comparison to full-precision extraction is reported |
| Last-token indexing | Finds the first zero in the attention mask and takes the preceding position | Assumes right padding; left padding needs a different index rule |
| Pythia checkpoint identity | README uses non-deduplicated model name; Appendix B links deduplicated model | Pin the actual checkpoint, not just the family name |
| ID partition selection | `random_seed % 5` selects a contiguous 10,000-row segment | One invocation processes one partition; seeds with the same remainder do not create independent partitions |
| ID deduplication | Calls `remove_identical_points()` separately for each representation | Sample counts may change; preserve sample identity for any later cross-space comparisons |
| File paths | ID script contains literal `~/...` strings passed to Python `open` | Paths need configuration or explicit home expansion; shell tilde expansion does not happen inside `open` |
| Checkpoint option | ID script's `--step` appears in the output filename, not in input selection | Supplying that option alone does not load a different model/checkpoint representation |
| Distance ranks | Computes all 9999 non-self neighbors per 10,000-point segment | Full ranking is much more memory-intensive than a two-neighbor-only analysis |
| Imbalance layer indices | Script loops from index 1, excluding embedding-stage index 0 | Match matrix axes to saved hidden-state indices |
| Reverse imbalance matrix | `_ba.dat` is indexed on the same source/target grid as `_ab.dat` | Transpose when interpreting it as a matrix with the reverse model on the row axis |
| Reproducibility coverage | README explicitly says plotting code is not included | Published smoothing, scales, and peak intervals cannot all be regenerated from one released command |

The code checks equal lengths for imbalance inputs, but not actual context identity. Its random-number generator is also not explicitly seeded in the imbalance script; the effect depends on the DADApy implementation's tie-handling behavior.

## Results

### 1. A relative high-ID phase appears across models and corpora

![Average layerwise intrinsic dimension across five language models, original Figure 1 left panel](_assets/intrinsic-dimension_2024_lm-abstraction-phase/layerwise-intrinsic-dimension.svg)

*Original Figure 1, left panel. Each curve averages the three corpora's five partitions. The first large peak occurs relatively early for most models but much later for OPT. These dimensions are far below ambient width 4096; the shaded uncertainty is plus/minus two standard deviations, not a confidence interval over independently trained models.*

| Observation | Reported finding | Source |
|---|---|---|
| Absolute geometric scale | ID of order tens, versus hidden width 4096 | Section 4.1 |
| Main high-ID phase in most models | Begins around layer 6 or 7 and is mostly over by layer 20 | Section 4.1; Figure 1 |
| OPT phase | Approximately layers 17-23 | Section 4.1 |
| Later secondary peak | Present in all main models; as high as the first for OLMo | Section 4.1 |
| Corpus dependence | Bookcorpus peaks are lower than Pile/Wikitext, with broadly similar onset | Appendix C.2; Figure C.3 |
| Additional model sizes | Similar peak/probe patterns in Pythia-2.8B and Pythia-12B | Appendix D; Figure D.1 |

The approximate layer ranges are descriptions of the main curves, not a universal fixed abstraction block. The paper does not tabulate every exact ID maximum, and this recap does not estimate precise maxima from plot pixels.

The authors suggest that Bookcorpus's lower-case novel text may be less representative of the models' overall pretraining distributions. This is an interpretation, not a controlled demonstration that genre or casing causes the magnitude difference.

### 2. The peak depends on learned structure and coherent input

On corpus-shuffled input, the characteristic middle-layer expansion is strongly reduced and ID stays lower (Figure 1, center). Since unigram frequencies are preserved, the difference is evidence that the ordinary-text profile is not just a word-frequency signature.

For Pythia training checkpoints, the curve grows in magnitude and becomes peaked as pretraining progresses (Figure 1, right). The source describes a flat profile early in training rather than a pre-existing fully formed peak in an untrained architecture.

Neither control isolates "semantics" alone: shuffling changes many sequential statistics, and pretraining changes every learned component together. The supported conclusion is that the profile reflects learned sensitivity to structured language.

### 3. Neighborhood dynamics change around the peak

The first ID peak largely overlaps a peak in $\Delta(\ell\to\mathrm{first})$ (Figure 2), indicating departure from the input-stage neighborhood organization.

Forward scope shows a dip around the high-ID phase (Figure 3), suggesting that peak-layer neighborhood relations are not simply the same ones propagated unchanged through all later layers. The paper leaves the less clear relationship between $\Delta(\ell\to\mathrm{last})$ and the first peak for future analysis.

Appendix E additionally plots an "information plane": $\Delta(\mathrm{first}\to\ell)$ versus $\Delta(\ell\to\mathrm{last})$. The peak region marks a change in trajectory. The two axes have explicit directions; reversing one changes its interpretation.

These results support a change in **representational organization**, not a proof that literal input information has been irreversibly erased. Every layer is still a deterministic transformation of its inputs under frozen inference.

### 4. Models share peak-phase neighborhood organization

Cross-model comparisons show low imbalance concentrated at intersections of the high-ID phases (Figure 4 and Appendix G).

The paper highlights asymmetry: Pythia and OPT, with the largest absolute ID peaks in these comparisons, tend to have peak-layer neighborhoods that directionally predict other models' neighborhoods. Pythia and OPT themselves exhibit more symmetric low values.

This is stronger than merely aligning curves by relative depth, but weaker than proving that two models implement the same algorithm or have isomorphic representation manifolds. Low-imbalance regions also occur outside the highlighted intersections.

Linear CKA broadly confirms cross-model similarity structure (Appendix H), without reproducing imbalance's directional containment interpretation.

### 5. Surface-form accessibility falls while linguistic probe performance rises

![Llama syntactic and semantic probe accuracy with the ID profile, original Figure 5b left panel](_assets/intrinsic-dimension_2024_lm-abstraction-phase/linguistic-probe-transition.svg)

*Original Figure 5b, left panel. Llama's Bigram Shift, Coordination Inversion, and Odd Man Out probes reach near-asymptotic performance in the first high-ID region. This is one displayed example; the article reports comparable analyses for OPT, Pythia, Mistral, and OLMo, with model/task variation.*

| Task group | Layerwise observation | What it supports | Source |
|---|---|---|---|
| Sentence Length | Accuracy drops at or shortly before peak onset | Less accessible surface-length information | Section 4.2; Figure 5a |
| Word Content | Large early decrease, especially during expansion; some later recovery | An abstraction phase followed by renewed prediction-related lexical detail | Section 4.2; Figure 5a |
| Syntax/semantics probes | Near-asymptotic accuracy generally reached during the first ID peak | First broadly useful linguistic abstraction occurs by this phase | Section 4.2; Figure 5b |
| Shuffled-label controls | Approximately chance-level performance | Readouts do not show the same apparent success on arbitrary labels | Appendix I; Figure I.2 |

OPT's later probe transition tracks its later geometric peak. OLMo sometimes has a later accuracy maximum associated with its second expansion, illustrating that the first peak is not guaranteed to be the unique best layer for every probe.

Once high syntactic/semantic probe accuracy is reached, it usually remains fairly stable afterward. The claim is about **when good readout performance first becomes available**, not that every later representation is worse.

The source provides curves rather than a numerical score table for all layer/task combinations. Exact per-layer accuracies and differences are therefore not invented here.

### 6. Earlier peak onset is the stronger prediction-quality association

![Surprisal versus ID peak height and relative onset, original Figure 6](_assets/intrinsic-dimension_2024_lm-abstraction-phase/surprisal-versus-peak.svg)

*Original Figure 6. Each point is a model/corpus combination, using 50,000 contexts per corpus. Higher peaks have a weak negative association with surprisal; later onset has a clearer positive association. The line fits are visual summaries; the reported statistics are Spearman rank correlations.*

| Peak statistic versus average surprisal | Spearman correlation | Reported p-value | Careful interpretation | Source |
|---|---:|---:|---|---|
| Maximum ID | -0.46 | 0.09 | Higher peaks trend toward lower surprisal, but this is not significant at the conventional 0.05 level | Section 4.2; Figure 6 left |
| Relative ID peak onset | 0.65 | 0.01 | Earlier onset is associated with better next-token prediction in the tested sample | Section 4.2; Figure 6 right |

There are **five models by three corpora**, or **15 model/corpus combinations** by construction. The **50,000 contexts** define each corpus evaluation population; they are not 50,000 independent models in the correlation.

The repeated appearances of the same model and corpus also mean these 15 points are not a clean sample of independent architecture interventions. The reported p-values are those of the source; they do not establish that advancing a peak will causally improve a new model.

A plausible interpretation is that earlier extraction leaves more layers to refine predictions. This is proposed reasoning, not an intervention that moves the peak while holding model quality determinants fixed.

### 7. Frozen-feature transfer becomes viable during the peak

For sentiment and toxicity, validation performance converges within the first high-ID region and generally stays high in later layers (Figure 7; Appendix J, Figure J.1).

The ID profiles are computed from Bookcorpus, Pile, and Wikitext, not from the task-specific sentiment/toxicity labels. The correspondence therefore relates a generic geometric profile to downstream accessibility on different datasets.

It does **not** demonstrate improved transfer from newly training a high-ID representation, nor prove that peak layers strictly outperform all later layers. The source does not supply a complete exact accuracy table or a held-out test benchmark for every layer.

### 8. Robustness and boundaries

| Check | Result | Boundary | Source |
|---|---|---|---|
| GRIDE scale changes near a plateau | Broad profiles and values change little for the displayed neighboring scales | Selected scales remain analysis choices, not a universal constant | Appendix C.1; Figure C.2 |
| Three corpora | Similar peak structure and near-aligned onset, with magnitude differences | All are proxies for reasonably in-distribution text | Appendix C.2 |
| Longer windows | Similar Pile-based results for 128-token Pythia/OPT windows | Only those two models/corpus combinations are checked | Section 3.2, footnote 2 |
| Smaller/larger Pythia | Peak and probing pattern persist at 2.8B and 12B | Not a controlled scaling-law fit | Appendix D |
| Alternative similarity | Linear CKA broadly agrees with cross-model structure | It is symmetric and lacks directional imbalance's meaning | Appendix H |

## Limitations & follow-ups

### Geometry is conditional on the measurement protocol

The estimated dimension belongs to **last-token hidden-state sample clouds** under a particular corpus, context construction, extraction convention, Euclidean metric, and neighborhood scale. It is not the dimension of all possible language, all tokens, all prompts, or every model activation.

Quantization, hidden-state normalization, tokenizer differences, and special-token handling can change distances. The release's eight-bit extraction is a concrete numerical choice; the paper does not give a full sensitivity analysis across precision settings.

GRIDE's local-density and sample-size assumptions are still important. A scale plateau is useful evidence of stability, not proof that the estimated value is the exact topological dimension.

### Information imbalance is not literal information theory

The term "information containment" is an interpretation of directed neighbor-rank preservation. It does not establish mutual information, semantic entailment, reconstruction loss, or a complete order of which model knows more.

High imbalance to initial representations does not prove that input features are absent. They may be encoded nonlocally or in a form that the Euclidean neighborhood probe and small supervised readouts do not expose.

Likewise, low cross-model imbalance need not imply equal hidden vectors, equal intrinsic dimension, or the possibility of directly stitching models without a learned interface.

### "Phase transition" is descriptive, not a demonstrated singularity

The paper observes a relatively concentrated change across a finite number of discrete layers. It does not supply an order parameter with a thermodynamic limit or prove a discontinuous mathematical phase transition.

The peak interval also depends on a convention involving smoothing and inflection points. Published qualitative agreement should not be confused with a fully released, deterministic peak detector.

### Functional evidence is correlational

Probe transitions, shuffled-text controls, checkpoint trajectories, and cross-model rank similarity all support the abstraction interpretation. They do not prove that an ID peak is necessary or sufficient for language understanding.

The authors explicitly call for interventions such as ablating layers inside versus outside the peak or constraining layer dimension. Pruning, finetuning-layer selection, and model stitching are proposed applications, **not algorithms evaluated as successful contributions in this paper**.

The later layers still contribute to next-token prediction even if the selected readouts plateau. Their continued usefulness cannot be judged from frozen sentiment probes alone.

### The quality correlation is small-sample and partly confounded

Only five main model families are compared, and each occurs with three corpus measurements. Different corpora, tokenizers, pretraining data, architecture details, and numerical choices affect both geometry and surprisal.

Peak-height evidence is weak at the reported sample size: **p=0.09** is not conventionally significant. The earlier-onset association is stronger, but does not support a universal model-ranking law or a causal design prescription.

### Probe design and validation selection constrain the conclusion

The retained linguistic tasks were selected partly by interpretability and ceiling behavior. Small fixed probes reveal accessible information under their own inductive biases, not every possible decoder's capability.

Downstream experiments use random validation splits and report validation curves, with ambiguity about best-run versus per-run selection. They do not establish held-out benchmark gains over end-to-end trained classifiers.

The source has a label-shuffling versus corpus-shuffling wording inconsistency in the probe control. Reproductions should name the intervention explicitly rather than treating those experiments as identical.

### No universal preference for low or high dimension follows

This paper's last-token linguistic probes favor a **high-ID transition**, while the preceding protein/image study favors **low-ID pooled layers** for nearest-neighbor organization. Different representations and readouts can favor different geometries.

It is therefore unsafe to infer that deliberately increasing every layer's ID will improve language modeling, or that decreasing ID necessarily removes semantics. Reconciling these effects across tasks, pooling strategies, and modalities is itself an open problem highlighted in Section 5.

### Related and follow-up directions

- **[TwoNN](intrinsic-dimension_2017_twonn-estimator.md)** explains the minimal-neighbor ratio estimator recovered at GRIDE scale one. Its cautions about squared distances, duplicates, and sample scale remain relevant.
- **[Transformer representation geometry](intrinsic-dimension_2023_transformer-representation-geometry.md)** provides the main low-ID comparison. A controlled last-token-versus-mean-pooling and nearest-neighbor-versus-MLP experiment would help distinguish measurement effects from domain effects.
- **[Intrinsic dimension of LM finetuning](intrinsic-dimension_2020_lm-finetuning.md)** concerns weight-update coordinates, not representation-manifold dimensions. A low-dimensional adaptation subspace and a high-ID hidden-state phase can coexist.
- **[Matryoshka Representation Learning](representation_2022_matryoshka-learning.md)** explicitly trains useful coordinate prefixes. A low geometric dimension here does not imply that truncating the first coordinates preserves information, nor that an ID peak is a deployable compact embedding.
- **[Bridging Information-Theoretic and Geometric Compression in Language Models](https://arxiv.org/abs/2310.13620)** is the authors' related earlier study. It should be read separately rather than conflating data compression, geometric ID, and parameter-space dimension.
- **[DADApy](https://github.com/sissa-data-science/DADApy)** provides the GRIDE and information-imbalance machinery. Pinning its version and recording actual distance/rank conventions is a prerequisite for a reproducible comparative study.

## Links

- **arXiv:** [abs, v4](https://arxiv.org/abs/2405.15471v4); [HTML, v4](https://arxiv.org/html/2405.15471v4); [PDF, v4](https://arxiv.org/pdf/2405.15471v4).
- **Code:** [authors' repository](https://github.com/chengemily1/id-llm-abstraction); [inspected snapshot](https://github.com/chengemily1/id-llm-abstraction/tree/4a170a2d8195729a3337a54392f054780b385225).
- **Implementation:** [representation extraction](https://github.com/chengemily1/id-llm-abstraction/blob/4a170a2d8195729a3337a54392f054780b385225/scripts/extract_final_representations.py); [GRIDE computation](https://github.com/chengemily1/id-llm-abstraction/blob/4a170a2d8195729a3337a54392f054780b385225/scripts/dadapy_id.py); [distance ranks](https://github.com/chengemily1/id-llm-abstraction/blob/4a170a2d8195729a3337a54392f054780b385225/scripts/precompute_distances.py); [information imbalance](https://github.com/chengemily1/id-llm-abstraction/blob/4a170a2d8195729a3337a54392f054780b385225/scripts/information_imbalance.py).
- **Hugging Face:** [Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B); [Mistral-7B-v0.1](https://huggingface.co/mistralai/Mistral-7B-v0.1); [OLMo-7B](https://huggingface.co/allenai/OLMo-7B); [OPT-6.7B](https://huggingface.co/facebook/opt-6.7b); [Pythia-6.9B](https://huggingface.co/EleutherAI/pythia-6.9b); [deduplicated Pythia variant linked by Appendix B](https://huggingface.co/EleutherAI/pythia-6.9b-deduped).
- **Data:** [Pile-10k](https://huggingface.co/datasets/NeelNanda/pile-10k); [IMDb](https://huggingface.co/datasets/stanfordnlp/imdb); [Jigsaw](https://huggingface.co/datasets/google/jigsaw_toxicity_pred); [SentEval probing tasks](https://github.com/facebookresearch/SentEval/tree/main/data/probing). See Appendix B for the paper's complete asset list and license descriptions.
- **Project page:** the authors' repository is the checked reproduction hub.
- **Blog posts:** no dedicated author blog identified in the checked paper/repository sources.
- **Talks / videos:** no separate recording verified for this recap.
- **OpenReview / venue page:** [ICLR 2025 record](https://openreview.net/forum?id=0fD3iIBhlV).
- **Papers-with-Code:** no separate record verified; use the directly linked author implementation.
- **Related papers:** [TwoNN](intrinsic-dimension_2017_twonn-estimator.md); [transformer geometry](intrinsic-dimension_2023_transformer-representation-geometry.md); [intrinsic finetuning](intrinsic-dimension_2020_lm-finetuning.md); [Matryoshka representations](representation_2022_matryoshka-learning.md).

**BibTeX:**

```bibtex
@inproceedings{cheng2025abstraction,
  title     = {Emergence of a High-Dimensional Abstraction Phase in Language Transformers},
  author    = {Cheng, Emily and Doimo, Diego and Kervadec, Corentin
               and Macocco, Iuri and Yu, Jade and Laio, Alessandro and Baroni, Marco},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  year      = {2025},
  url       = {https://openreview.net/forum?id=0fD3iIBhlV},
  eprint    = {2405.15471},
  archivePrefix = {arXiv}
}
```
