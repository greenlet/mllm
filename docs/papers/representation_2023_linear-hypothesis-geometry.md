# Linear representations and causal geometry - Park et al., 2023

> **Title:** The Linear Representation Hypothesis and the Geometry of Large Language Models.  
> **arXiv:** [2311.03658v2](https://arxiv.org/abs/2311.03658v2), revised 17 July 2024; first posted 7 November 2023. The filename follows the original publication year.  
> **Venue:** ICML 2024, *Proceedings of Machine Learning Research* 235, pages 39643-39666; [venue record](https://proceedings.mlr.press/v235/park24c.html).  
> **Authors:** Kiho Park, Yo Joong Choe, Victor Veitch.  
> **Affiliation:** University of Chicago.  
> **Primary sources:** [versioned HTML](https://arxiv.org/html/2311.03658v2), [versioned PDF](https://arxiv.org/pdf/2311.03658v2), and [author code snapshot](https://github.com/KihoPark/linear_rep_geometry/tree/40bee00b50a6fafcf2ee4db2c01602023aa366cc). Theorems, equations, tables, and figures below refer to v2. Column-vector notation is used unless a row-oriented implementation is explicitly discussed.

## TL;DR

Park et al. formalize three often-conflated meanings of linear concept representation: aligned counterfactual differences, linear measurement, and additive intervention. They distinguish output-token **unembedding directions** from context **embedding directions**, prove conditional connections to probing and steering, and introduce a **causal inner product** under which independently variable concepts are orthogonal. Under strong separability and vocabulary-statistics assumptions, inverse unembedding covariance provides a practical metric that maps a measured concept direction into its steering direction. Experiments on LLaMA-2-7B support these relationships for selected lexical concepts, but the paper does not prove that every concept is linear or that arbitrary steering leaves all off-target output probabilities unchanged.

## Problem & motivation

### Three claims hide behind "a concept is a direction"

Word analogies suggest that related differences point in similar directions: the change from one member of a lexical pair to another resembles the change in another pair. Linear probes suggest that a weighted sum of activations can detect a concept. Activation steering suggests that adding a vector can change model behavior.

These are different propositions:

1. **Subspace:** examples of changing a concept lie along one direction.
2. **Measurement:** a linear function of a representation predicts a concept.
3. **Intervention:** adding a vector changes the intended concept without changing specified, independently variable concepts.

A probe can exploit a correlated nuisance feature. A vector that detects a concept need not be the same coordinate vector that selectively changes it. Observing an analogy does not settle either issue.

The paper asks what assumptions connect these three meanings and what geometry makes their relationship intelligible.

### Why ordinary cosine similarity is not automatically meaningful

A language model's probabilities depend on a pairing between two spaces, not on Euclidean distances within either space. Different coordinate choices can preserve every output probability while changing angles and cosine similarities between concept directions.

Consequently, a claim such as "language and grammatical number are orthogonal" requires specifying an inner product. The training objective alone does not select ordinary Euclidean geometry from all probability-equivalent parameterizations.

The paper proposes a semantic criterion: concepts that can be changed independently should have orthogonal representations. It then derives a metric satisfying that criterion under explicit assumptions.

### Which representations are being studied?

Here, an **embedding** is the final contextual vector used to compute next-token logits. It is not simply the input-token lookup vector, and not an arbitrary intermediate residual-stream activation.

An **unembedding** is the output-head vector assigned to a vocabulary token. The main empirical analysis concerns this output space and its pairing with the final context vector.

This distinction separates the paper from [layerwise intrinsic-dimension studies](intrinsic-dimension_2024_lm-abstraction-phase.md). A concept may have an approximately one-dimensional counterfactual direction even when a cloud of many contexts has a substantially larger geometric dimension. Neither quantity determines the other.

## Key idea

### The model supplies a bilinear pairing, not one shared Euclidean space

Let $\mathcal V$ be the vocabulary and $d$ the representation width. For context $x$ and token $y$, write

$$
\lambda(x)\in\Lambda\simeq\mathbb R^d,
\qquad
\gamma(y)\in\Gamma\simeq\mathbb R^d.
$$

The model's next-token distribution is

$$
P(y\mid x)
=
\frac{\exp(\lambda(x)^\top\gamma(y))}
{\sum_{y'\in\mathcal V}
\exp(\lambda(x)^\top\gamma(y'))}.
$$

This is the paper's model setup. It uses a bias-free output pairing as in the main experimental model; an additional token-dependent output bias would need to be accounted for rather than silently discarded.

The ordinary dot product **between a context vector and an output vector** is the logit pairing. It does not imply that a Euclidean dot product **between two output directions** is the correct semantic metric.

### Define a concept by counterfactual variation

A binary concept $W$ has ordered values $0$ and $1$. A counterfactual pair

$$
(Y(0),Y(1))
$$

changes $W$ while keeping the other relevant properties fixed. An orientation such as English-to-French determines the sign of its direction; reversing the orientation reverses the vector.

Two concepts $W$ and $Z$ are **causally separable** if all four counterfactual outputs

$$
\{Y(w,z):w,z\in\{0,1\}\}
$$

are well defined. English-to-French and the paper's binary male-to-female lexical contrast can be combined in this way. English-to-French and English-to-Russian are not freely variable binary factors in the same sense.

Causal separability is a statement about possible isolated changes. It is **not statistical independence in naturally occurring text**.

The formalism assumes concept values can be read deterministically from the output token in the relevant setup. Ambiguity and polysemy make that idealization imperfect in real vocabularies.

### One concept has two directions, connected by a metric

Let $\bar\gamma_W$ denote an output-space concept direction. Its defining property is

$$
\gamma(Y(1))-\gamma(Y(0))
=
a_Y\bar\gamma_W,
\qquad a_Y>0,
$$

almost surely over the concept's counterfactual pairs (Definition 2.1).

Let $\bar\lambda_W$ denote the corresponding selective context-change direction. The core relationship is

$$
\bar\lambda_W^\top\bar\gamma_W>0,
\qquad
\bar\lambda_W^\top\bar\gamma_Z=0
$$

for causally separable off-target concepts $Z$ (Lemma 2.4).

Now introduce a symmetric positive-definite matrix $M$ defining

$$
\langle u,v\rangle_C=u^\top Mv.
$$

If $M$ makes separable concept directions orthogonal and the theorem's spanning assumptions hold, it maps the output direction to a context intervention direction:

$$
\bar\lambda_W=M\bar\gamma_W
$$

up to the positive scaling convention. The practical choice studied in the paper is

$$
M=\Sigma^{-1},
\qquad
\Sigma=\operatorname{Cov}_{y\sim\operatorname{Uniform}(\mathcal V)}
[\gamma(y)].
$$

Thus a concept direction used for measurement and its coordinate vector used for steering generally differ by **inverse covariance**, not merely by relabeling the same array.

## How it works

### 1. Formalize output-space linear representation

For a nonzero vector $v$, define its positive cone

$$
\operatorname{Cone}(v)=\{av:a>0\}.
$$

Definition 2.1 says $\bar\gamma_W$ represents $W$ when every appropriate counterfactual output difference lies in this cone. It is an **oriented one-dimensional subspace**, with magnitude unspecified.

The use of a positive cone matters. If some examples are oriented in the reverse direction, their mean can cancel the desired relation. Pair preparation must consistently specify which token is value zero and which is value one.

The definition is exact. The experiment instead asks whether finite, noisy lexical differences have substantially positive alignment with a direction estimated from other pairs. Positive alignment supports an approximate common direction; it does not demonstrate exact collinearity of every counterfactual pair.

### 2. Derive measurement from the softmax

For one valid pair $y_0=Y(0)$ and $y_1=Y(1)$,

$$
\log
\frac{P(y_1\mid\lambda)}
{P(y_0\mid\lambda)}
=
\lambda^\top
\bigl(\gamma(y_1)-\gamma(y_0)\bigr).
$$

The softmax denominator cancels. Therefore,

$$
\operatorname{logit}
P\bigl(Y=y_1\mid Y\in\{y_0,y_1\},\lambda\bigr)
=
a_Y\lambda^\top\bar\gamma_W.
$$

This is Theorem 2.2. The same coefficient **direction** works for every valid pair, but its positive scale $a_Y$ can depend on the pair.

There are two important limits:

- The theorem concerns the probability **conditional on the output being in that pair**. It does not state that the total probability of every token expressing $W=1$ is one globally calibrated logistic regression.
- It assumes the pair differs only in the target concept. A real pair that also changes meaning, frequency, capitalization, or tokenization can violate that premise.

This is why a counterfactually constructed direction is conceptually different from an unconstrained supervised probe. A learned probe can use any feature correlated with its labels; the formal direction isolates the intended counterfactual contrast.

No separate probe-fitting loss is needed for this identity: it follows algebraically from the output head and the representation hypothesis.

### 3. Define selective changes in context space

Definition 2.3 considers context-vector pairs $\lambda_0,\lambda_1$ satisfying

$$
\frac{P(W=1\mid\lambda_1)}
{P(W=1\mid\lambda_0)}>1
$$

and, for every separable concept $Z$,

$$
\frac{P(W,Z\mid\lambda_1)}
{P(W,Z\mid\lambda_0)}
=
\frac{P(W\mid\lambda_1)}
{P(W\mid\lambda_0)}.
$$

The second relation is interpreted pointwise on the relevant support. Equivalently, the conditional distributions

$$
P(Z\mid W,\lambda_1)
=
P(Z\mid W,\lambda_0)
$$

remain unchanged while the target distribution changes.

A context-space representation $\bar\lambda_W$ exists when **all such isolated context differences** satisfy

$$
\lambda_1-\lambda_0\in\operatorname{Cone}(\bar\lambda_W).
$$

This is much stronger than taking the average difference between two arbitrarily labeled prompt collections. An ordinary prompt rewrite can affect multiple concepts at once.

The definition concerns a property of the representation system. It does not supply an easy way to enumerate perfectly selective natural-language prompt pairs; that practical difficulty motivates constructing $\bar\lambda_W$ from output differences instead. Existence of suitable context differences matters: if no such changes were possible, the requirement that all of them lie along one ray would be vacuous rather than evidence for a useful intervention.

### 4. Connect selectivity to annihilating off-target directions

Lemma 2.4 gives

$$
\bar\lambda_W^\top\bar\gamma_W>0,
\qquad
\bar\lambda_W^\top\bar\gamma_Z=0.
$$

The first condition increases the target contrast. The second means the linear functional associated with the intervention vanishes on an off-target concept direction.

For the converse and uniqueness, the paper additionally assumes enough off-target concepts to span the remaining dimensions:

$$
\{\bar\gamma_W,\bar\gamma_{Z_1},
\ldots,\bar\gamma_{Z_{d-1}}\}
$$

must form a basis, with each $Z_i$ causally separable from $W$. This is a strong richness/spanning assumption, not something established by testing a few dozen lexical concepts.

The proof uses the pairwise log-odds identity to convert probability changes into linear equalities and inequalities. Once the off-target span is fixed, the remaining admissible direction is unique up to positive scale.

### 5. Derive additive steering and its exact scope

Apply an intervention at the final context representation:

$$
\lambda_c=\lambda+c\bar\lambda_W.
$$

For a target counterfactual pair,

$$
\log\frac{P_c(y_1)}{P_c(y_0)}
=
\lambda^\top\Delta\gamma_W
+c\bar\lambda_W^\top\Delta\gamma_W,
$$

where $\Delta\gamma_W=\gamma(y_1)-\gamma(y_0)$. Under the hypothesis, the slope is positive.

For an off-target pair with difference $a_Z\bar\gamma_Z$,

$$
\log\frac{P_c(z_1)}{P_c(z_0)}
=
a_Z\lambda^\top\bar\gamma_Z
+ca_Z\bar\lambda_W^\top\bar\gamma_Z
=
a_Z\lambda^\top\bar\gamma_Z.
$$

These observations yield Theorem 2.5: target pair-conditional probabilities increase with $c$, while the relevant off-target pair-conditional probabilities remain constant.

This does **not** say every off-target token probability remains fixed. For an arbitrary token,

$$
P_c(y)
=
\frac{
P_0(y)\exp(c\bar\lambda_W^\top\gamma(y))
}{
\sum_{y'}P_0(y')
\exp(c\bar\lambda_W^\top\gamma(y'))
}.
$$

Even tokens sharing the same logit shift can change absolute probability when other tokens change the denominator. Invariance of a ratio is not invariance of each numerator and denominator separately.

Likewise, preserving $P(Z\mid W)$ does not generally preserve marginal $P(Z)$ when the distribution of $W$ changes. The selective claim must be read with its conditioning and separability assumptions intact.

The experimental operation is a **final-vector, one-step logit intervention**. It is not a demonstrated guarantee about arbitrary edits in earlier layers or sustained free-form generation.

### 6. Explain why within-space geometry is not identified

For any invertible $A$ and constant vector $\beta$, transform the output and context representations by

$$
g(y)=A\gamma(y)+\beta,
\qquad
l(x)=A^{-\top}\lambda(x).
$$

Their paired logit becomes

$$
l(x)^\top g(y)
=
\lambda(x)^\top\gamma(y)
+\lambda(x)^\top A^{-1}\beta.
$$

The additional term depends on context but not on output token, so it cancels in the softmax. All next-token probabilities remain unchanged.

However,

$$
(Au)^\top(Av)=u^\top A^\top Av
$$

usually differs from $u^\top v$. Angles between output directions can therefore change while the model's distribution stays exactly the same.

Translations also explain why the paper works on the vector space of **unembedding differences** $\bar\Gamma$, rather than attaching semantic significance to an arbitrary output-space origin.

### 7. Choose a causal inner product

Definition 3.1 requires

$$
\langle\bar\gamma_W,\bar\gamma_Z\rangle_C=0
$$

whenever $W$ and $Z$ are causally separable.

With $\langle u,v\rangle_C=u^\top Mv$ and $M$ symmetric positive definite, define the linear functional

$$
\phi_W(v)
=
\langle\bar\gamma_W,v\rangle_C
=
(M\bar\gamma_W)^\top v.
$$

It has positive value on $\bar\gamma_W$ and zero value on all separable off-target directions. By Lemma 2.4 and the spanning assumption, this is precisely the functional corresponding to the selective context direction.

This is Theorem 3.2's **Riesz isomorphism**:

$$
\bar\gamma_W
\longmapsto
\langle\bar\gamma_W,\cdot\rangle_C
=
\bar\lambda_W^\top.
$$

In coordinates, $\bar\lambda_W=M\bar\gamma_W$. Riesz duality here is a finite-dimensional linear-algebra statement: an inner product converts a vector into a linear functional. It does not posit a new neural component.

### 8. State the vocabulary-statistics assumption explicitly

Assumption 3.3 samples a token **uniformly from the vocabulary**, not in proportion to corpus frequency. For separable $W,Z$, it assumes

$$
\bar\lambda_W^\top\gamma
\quad\text{and}\quad
\bar\lambda_Z^\top\gamma
$$

are independent. The proof of the next result only needs them to be **uncorrelated**.

Let

$$
\mu_\gamma
=
\frac1V\sum_{y\in\mathcal V}\gamma(y),
\qquad
\Sigma
=
\frac1V\sum_{y\in\mathcal V}
(\gamma(y)-\mu_\gamma)
(\gamma(y)-\mu_\gamma)^\top,
$$

where $V=|\mathcal V|$. Then uncorrelatedness means

$$
\bar\lambda_W^\top\Sigma\bar\lambda_Z=0.
$$

This is an additional statistical assumption linking vocabulary geometry and counterfactual concepts. It does not follow merely from the ability to vary two concepts independently. Natural text can have strong correlations between concept values, and even a uniform token vocabulary need not perfectly satisfy the assumption.

### 9. Derive the covariance form and its non-uniqueness

Suppose there are $d$ mutually separable concepts whose **causal-unit-normalized** output directions form the invertible matrix

$$
G=
[\bar\gamma_{W_1},\ldots,\bar\gamma_{W_d}].
$$

Causal orthonormality gives

$$
G^\top MG=I,
\qquad
M=G^{-\top}G^{-1},
\qquad
M^{-1}=GG^\top.
$$

Under Assumption 3.3, the mapped context directions have diagonal covariance:

$$
G^\top M\Sigma MG=D^{-1}
$$

for a positive diagonal $D$. Substitution gives

$$
\Sigma=GD^{-1}G^\top,
\qquad
G^\top\Sigma^{-1}G=D.
$$

These are Theorem 3.4's relationships, including Equation 3.2.

Orthogonality alone does not fix a unique metric. There are $d(d-1)/2$ off-diagonal orthogonality constraints but $d(d+1)/2$ independent entries in a symmetric matrix, leaving **$d$ scale choices** in this basis construction.

The paper chooses **$D=I$** for its practical geometry:

$$
M=\Sigma^{-1}.
$$

This is a convenient member of the characterized family, not a proof that semantic considerations uniquely determine every concept's length.

The basis and separability assumptions are strong. A finite set of approximate lexical relations does not establish that the real model possesses a full, mutually separable concept basis or that every additional concept satisfies all of the exact hypotheses.

### 10. Whiten both spaces with reciprocal transforms

Let $A=M^{1/2}$ be the symmetric positive-definite square root. Transform

$$
g=A\gamma,
\qquad
l=A^{-\top}\lambda.
$$

Then

$$
l^\top g=\lambda^\top\gamma,
\qquad
\bar g_W^\top\bar g_Z
=
\langle\bar\gamma_W,\bar\gamma_Z\rangle_C.
$$

Since $\bar\lambda_W=M\bar\gamma_W$,

$$
\bar l_W
=
A^{-\top}\bar\lambda_W
=
A\bar\gamma_W
=
\bar g_W.
$$

Thus **the transformed concept directions coincide**, and ordinary Euclidean tools are valid for this chosen causal geometry.

For $M=\Sigma^{-1}$,

$$
g=\Sigma^{-1/2}\gamma,
\qquad
l=\Sigma^{1/2}\lambda.
$$

Whitening the output vectors while applying the **same inverse-square-root transform** to context vectors would generally change logits. The context transform must be reciprocal.

The associated dual inner product on context directions is

$$
\langle a,b\rangle_{\Lambda}
=a^\top M^{-1}b
=a^\top\Sigma b,
$$

for the inverse-covariance choice of output metric. Thus the same matrix $M$ should not be used indiscriminately for both spaces. Under an arbitrary output-coordinate change $T$, covariance and metric transform as $\Sigma'=T\Sigma T^\top$ and $M'=T^{-\top}MT^{-1}$, preserving causal inner products of transformed output directions.

The vocabulary covariance is centered, but one need not subtract the vocabulary mean from every output vector before computing logits: a common output translation only changes a context-dependent constant. Concept differences are translation invariant.

![Original Figure 1: the causal inner product unifies input-context and output-token concept directions](_assets/representation_2023_linear-hypothesis-geometry/causal-geometry-unification.png)

*Original Figure 1. Context-space and output-space directions are different in the original coordinates. Reciprocal transforms induced by the causal inner product make corresponding concept directions coincide and make separable concepts orthogonal. This unifies their geometry; it does not assert that every context vector equals an output-token vector.*

### 11. Estimate directions from counterfactual token pairs

For concept $W$ with $n_W$ valid pairs, compute

$$
\widetilde\gamma_W
=
\frac1{n_W}
\sum_{i=1}^{n_W}
\bigl[\gamma(y_i(1))-\gamma(y_i(0))\bigr].
$$

Normalize using the chosen metric:

$$
\bar\gamma_W
=
\frac{\widetilde\gamma_W}
{\sqrt{\widetilde\gamma_W^\top
\Sigma^{-1}\widetilde\gamma_W}}.
$$

The corresponding steering vector is

$$
\bar\lambda_W=\Sigma^{-1}\bar\gamma_W.
$$

Equivalently, work in whitened output coordinates:

$$
\widetilde g_W
=
\frac1{n_W}\sum_i[g(y_i(1))-g(y_i(0))],
\qquad
\bar g_W=\frac{\widetilde g_W}{\|\widetilde g_W\|_2}.
$$

Then add $c\bar g_W$ to the whitened context vector $l$, or add $c\Sigma^{-1/2}\bar g_W$ to the original $\lambda$.

The mean smooths variation across pairs. It does not guarantee that the input pairs are truly counterfactual, that a single direction exists, or that a nearly zero mean can be safely normalized.

### 12. Test alignment without including a pair in its own direction estimate

For each held-out pair $i$, form a leave-one-out direction

$$
\widetilde\gamma_{W,(-i)}
=
\frac1{n_W-1}
\sum_{j\ne i}\Delta\gamma_j,
\qquad
\bar\gamma_{W,(-i)}
=
\frac{\widetilde\gamma_{W,(-i)}}
{\|\widetilde\gamma_{W,(-i)}\|_C},
$$

where $\Delta\gamma_j=\gamma(y_j(1))-\gamma(y_j(0))$. Evaluate

$$
s_i
=
\langle\bar\gamma_{W,(-i)},\Delta\gamma_i\rangle_C.
$$

Compare these scores with projections of random vocabulary-pair differences. Leave-one-out estimation avoids an artificially positive self-contribution to each pair's score.

These are **signed projection magnitudes**, not necessarily cosine similarities: the held-out difference is not normalized in the displayed statistic. Differences in pair length can affect the histogram.

```mermaid
flowchart TD
    A["Frozen output-head matrix: vocabulary x width"] --> B["Uniform-vocabulary mean and covariance"]
    B --> C["Eigendecomposition and inverse square root"]
    A --> D["Whiten output vectors"]
    C --> D
    E["Oriented counterfactual word pairs"] --> F["Keep valid single-token pairs"]
    D --> G["Mean pair difference and causal-unit normalization"]
    F --> G
    G --> H["Leave-one-out alignment and concept Gram matrix"]
    I["Prompts through frozen model"] --> J["Final non-padding context vectors"]
    C --> K["Reciprocal context transform"]
    J --> K
    G --> L["Linear concept score"]
    K --> L
    G --> M["Add scaled concept direction in unified coordinates"]
    K --> M
    M --> N["Recompute next-token logits with whitened output matrix"]
    D --> N
```

The diagram is an implementation view of the existing model, not an additional trainable network. All concept estimation is based on output-head rows; the contexts are used for measurement and intervention tests.

### 13. Implementation shapes and numerical requirements

For the main model, the stored output-head matrix has shape **$32000\times4096$** (per Appendix C). With rows as token vectors:

$$
E\in\mathbb R^{V\times d},
\qquad
E_c=E-\mathbf1\mu_\gamma^\top,
\qquad
\Sigma=\frac1V E_c^\top E_c.
$$

Using

$$
\Sigma=Q\operatorname{diag}(s_1,\ldots,s_d)Q^\top,
$$

construct

$$
S=\Sigma^{1/2}
=Q\operatorname{diag}(\sqrt{s_j})Q^\top,
\qquad
S^{-1}
=Q\operatorname{diag}(s_j^{-1/2})Q^\top.
$$

For a batch of original context rows $L$,

$$
E_{\mathrm{white}}=ES^{-1},
\qquad
L_{\mathrm{white}}=LS,
\qquad
L_{\mathrm{white}}E_{\mathrm{white}}^\top
=LE^\top.
$$

The released `store_matrices.py` follows this population-covariance/eigendecomposition construction and saves whitened outputs, concept directions, and the covariance square root.

A reliable implementation must check that the covariance is numerically positive definite before taking inverse square roots. The original code directly inverts the eigenvalue square roots without a documented floor. Adding shrinkage, truncating eigenvalues, or using a pseudoinverse can be reasonable engineering choices, but they **change the metric** and are not an exact reproduction of Equation 3.3.

Computing the full covariance and its eigendecomposition has substantial cost: approximately $O(Vd^2)$ and $O(d^3)$, respectively, in a dense implementation. These are analytical operation counts, not measured runtimes from the paper.

## Training / data

### A frozen-model analysis, not a new finetuning procedure

The principal testbed is **LLaMA-2-7B**, using a **32,000-token vocabulary** and **4096-dimensional token representations** (per Section 4 and Appendix C). Appendix C describes the underlying model as pretrained on **two trillion SentencePiece tokens**, approximately **90% English**.

Those are properties of the preexisting backbone, not a new training run performed for this method. The analysis does not fit adapters, optimize a steering loss, or train a new language model. There is therefore no new backbone optimizer, learning-rate schedule, or epoch count to reproduce.

The output distribution and the final hidden state are used directly. In the inspected helper, context vectors come from `hidden_states[-1]` at the last non-padding position; padding and tokenizer conventions matter for recovering the correct vector.

### Concept inventory and pair counts

Section 4 summarizes **22 analogy-derived categories, four language contrasts, and one frequency contrast**, for **27 concepts** total. Appendix C gives more specific provenance: several manually assembled or GPT-4-generated lists supplement BATS, and country/capital pairs use an external capitals table. The practical inventory should therefore not be described as 22 untouched BATS files.

The following are the complete **Table 2 pair counts after the paper's filtering**. Arrows below are rendered as `->` to keep the recap ASCII. Some category names are shorthand for lexical relations, not assertions about universal or exhaustive human concept categories.

| # | Concept orientation | Counterfactual pairs used |
|---|---|---:|
| 1 | verb -> third-person singular | 32 |
| 2 | verb -> present participle | 31 |
| 3 | verb -> past tense | 47 |
| 4 | present participle -> third-person singular | 27 |
| 5 | present participle -> past tense | 34 |
| 6 | third-person singular -> past tense | 29 |
| 7 | verb -> verb + able | 6 |
| 8 | verb -> verb + er | 14 |
| 9 | verb -> verb + tion | 8 |
| 10 | verb -> verb + ment | 11 |
| 11 | adjective -> un + adjective | 5 |
| 12 | adjective -> adjective + ly | 18 |
| 13 | small -> big | 20 |
| 14 | thing -> color | 21 |
| 15 | thing -> part | 13 |
| 16 | country -> capital | 15 |
| 17 | pronoun -> possessive | 4 |
| 18 | male -> female lexical contrast | 11 |
| 19 | lowercase -> uppercase | 34 |
| 20 | noun -> plural | 63 |
| 21 | adjective -> comparative | 19 |
| 22 | adjective -> superlative | 9 |
| 23 | frequent -> infrequent | 32 |
| 24 | English -> French | 46 |
| 25 | French -> German | 35 |
| 26 | French -> Spanish | 35 |
| 27 | German -> Spanish | 22 |

Source: Appendix C, Table 2. The small pair counts for some concepts limit how strongly their directions can be generalized beyond the chosen vocabulary examples.

Appendix C specifically attributes categories **13, 17, 19, and 23-27** to GPT-4-generated pairs: size, possessives, casing, frequency, and the four language contrasts. Category **16**, country-to-capital, uses the [world-capitals CSV](https://github.com/jmerullo/lm_vector_arithmetic/blob/main/world_capitals.csv). The remaining categories are based on BATS 3.0.

Only words represented by a **single model token** are retained. The helper specifically expects a beginning-of-sequence token followed by one word token and rejects pairs mapping to the same token ID.

The appendix highlights a remaining problem: a token corresponding to a word can also appear as a piece of another word. Single-token filtering does not remove polysemy or all subword contamination.

### Random-pair comparison

The alignment experiment compares concept-pair projections against **100,000 random token-pair differences** (per Figure 2 and the subspace notebook). The inspected notebook uses sampling with replacement and `torch.manual_seed(100)`.

These are background vocabulary differences, not matched controls equated for token frequency, language, or difference-vector norm. The comparison tests whether the selected concept pairs align more than generic pairs, not whether every possible nuisance explanation has been eliminated.

### Measurement contexts

The study samples variable-length contexts from Wikipedia in different languages. Appendix C uses mutually top-ranked translations from the word2word bilingual lexicon and filters to suitable single-token pairs.

The contexts are **not counterfactual translations of the same sentence**. They are language-specific samples whose next-token conditions relate to the relevant word pairs. The theorem supplies a counterfactual-pair identity; the histogram experiment is an empirical generalization to these ordinary contexts.

| Language contrast | First-language contexts | Second-language contexts | Source |
|---|---:|---:|---|
| English -> French | 209 | 231 | Appendix C, Table 3 |
| French -> German | 278 | 205 | Appendix C, Table 3 |
| French -> Spanish | 218 | 214 | Appendix C, Table 3 |
| German -> Spanish | 214 | 213 | Appendix C, Table 3 |

Concept scores are computed from the estimated output direction and context vector. No language-classifier parameters are fitted for the main demonstration.

The source does not report a held-out classification accuracy, AUROC, or calibrated threshold for these histograms. They should not be converted into invented numerical language-detection benchmark scores.

### Intervention contexts and scales

Appendix C, Table 4 lists **15 prompts** selected so that the original top-ranked next token is the intended baseline token. Candidate prompts were generated with GPT-4; examples failing the baseline-top-1 condition were discarded.

The illustrative contrast uses

$$
\{\text{king},\text{queen},\text{King},\text{Queen}\},
$$

combining the paper's lexical gender contrast with capitalization. The authors also intervene along an unrelated language direction to check the selected pairwise odds.

Figure 5 shows intervention arrows from scale **0 to 0.4** for three directions; Appendix D.4 extends this to all **27** estimated directions. Table 1 evaluates the top-five tokens at

$$
c\in\{0,0.1,0.2,0.3,0.4\}.
$$

Source: Section 4, Figure 5, Table 1, and the intervention notebook. These scale values are tied to the causal-unit normalization of concept directions. They are not portable strengths for arbitrary raw vectors.

No free-form multi-step generation benchmark, human fluency rating, broad off-target preservation suite, or exact intervention-success percentage is reported.

### Covariance, precision, and release boundaries

The practical covariance uses **uniform vocabulary weighting** and divisor $V$, rather than corpus token frequencies or an unbiased sample-covariance divisor $V-1$. The release uses output-head weights and their centered covariance, not the input embedding matrix.

The repository provides a matrix-preparation script, a helper module, five experiment notebooks, word-pair lists, and multilingual context files. It does not pin package versions or give a complete quantitative compute budget in the checked experimental sections.

The snapshot requires local setup: `MODEL_PATH` must be defined, GPU use is assumed, and the matrix output directory must be created. The complete pinned repository tree contains **all 27 pair-list files** referenced by the matrix-preparation script, together with the four multilingual context files. The lexical inputs are available; the remaining setup and numerical choices should not be mistaken for an already configured, version-pinned execution environment.

The saved raw-space `concept_gamma` vectors use Euclidean unit normalization, whereas `concept_g` vectors use Euclidean unit normalization **after whitening**, corresponding to causal-unit normalization in the original space. Applying inverse covariance to the former without accounting for this scale difference does not reproduce the latter's intervention-strength convention.

The measurement helper additionally uses Python's `strip` with the target-word characters. `strip(" " + word)` removes any matching characters from **both ends**, not one exact suffix. For a careful rerun, this must be audited against the intended prompt extraction; silently treating it as exact target removal can alter contexts.

The helper locates the last valid position with a tokenizer attention mask but does not pass that mask into the model call. Its indexing assumes right padding. Tokenizer padding configuration and the final hidden-state/output-head convention should therefore be fixed explicitly when reproducing the context scores, rather than changing batching conventions silently.

This recap checked the paper, its equations and result tables, original figure assets, and the pinned code/notebooks. It did **not** download model weights, rerun GPU covariance computation, or claim to reproduce the empirical plots.

## Results

### 1. Most tested lexical contrasts show a common output direction

![Original Figure 2: leave-one-out concept alignment compared with random token pairs](_assets/representation_2023_linear-hypothesis-geometry/counterfactual-direction-alignment.svg)

*Original Figure 2. Red histograms show held-out counterfactual-difference projections onto directions estimated without that pair. Blue histograms use random token differences. The positive shift supports a shared orientation for the displayed relations; it is not proof of exact one-dimensional support.*

The paper reports stronger positive alignment for the selected concept pairs than for random pairs across the displayed examples and most of the full inventory (Section 4; Appendix D.1, Figure 7).

The explicit counterexample is **thing -> part**, which does not appear to have the same kind of linear representation. This negative result matters: the hypothesis is not verified for every lexical relation.

The article does not provide a complete scalar alignment score, p-value table, or universal threshold for declaring a concept linear. The recap therefore reports the histogram evidence and stated exception rather than inventing a "26/27 accuracy" benchmark.

### 2. The estimated metric approximately respects separability

![Original Figure 3: causal-metric absolute inner products among 27 estimated concept directions](_assets/representation_2023_linear-hypothesis-geometry/concept-causal-orthogonality.png)

*Original Figure 3. The heatmap uses absolute inner products of causal-unit concept vectors. Many off-block entries are small, while related lexical families have nonzero structure. The first ten relations concern verbs, and the final four concern languages. The matrix is not a claim that every off-diagonal pair is causally separable.*

The estimated metric produces near-orthogonality for many plausibly separable concept pairs and block structure for related concepts (Section 4).

Some nonzero relationships are discussed rather than dismissed. For example, capitalization interacts differently with language contrasts involving languages with different capitalization conventions. Such a relationship can reflect limits of separability or of the approximate lexical estimates.

The experiment is evidence consistent with a causal metric for the tested relations. It does not certify the full exact Definition 3.1 over all possible concepts.

### 3. Euclidean geometry partly works in LLaMA-2, but is not universal

| Model / comparison | Observed result | Qualification | Source |
|---|---|---|---|
| LLaMA-2-7B, causal versus Euclidean geometry | Ordinary Euclidean concept similarities already show some sensible structure, but inverse-covariance geometry improves it | Especially discussed for frequency and language contrasts; no single numerical improvement score is supplied | Appendix D.2, Figure 8 |
| Gemma-2B | The authors find the causal metric much more semantically coherent than the Euclidean alternative | Supplementary geometry comparison, not a full replication of every LLaMA experiment | Appendix D.2, Figure 9 |

The paper suggests approximate isotropy might partly explain LLaMA-2's Euclidean behavior, while tied embeddings may matter for Gemma's different behavior. These are possible explanations, not controlled causal ablations.

The message is not that Euclidean cosine must always fail. It is that its apparent success is coordinate- and model-dependent, whereas the proposed metric is motivated by an explicit semantic criterion.

### 4. Estimated output directions behave as context measurements

For French versus Spanish contexts, the corresponding output-space direction separates the score histograms in the expected orientation, while the unrelated lexical-gender direction does not show comparable language discrimination (Section 4; Figure 4).

Appendix D.3 shows all **27** directions applied to the French/Spanish and English/French context collections. The evidence supports using estimated counterfactual directions as measurement coefficients without fitting a new supervised language classifier.

This is not a claim that the sign of one score perfectly classifies every sentence or that the score is a calibrated unconditional language probability. The exact theorem remains the conditional-pair log-odds statement.

### 5. Steering changes target conditional odds with limited off-target movement

![Original Figure 5: interventions on lexical gender, capitalization, and language directions](_assets/representation_2023_linear-hypothesis-geometry/conditional-odds-interventions.svg)

*Original Figure 5. Each arrow tracks one context as an estimated concept direction is added from scale zero to 0.4. The horizontal coordinate is the log probability ratio of "queen" to "king"; the vertical coordinate compares "King" with "king". Targeted directions mainly move the corresponding contrast, while the unrelated language direction leaves both contrasts relatively stable.*

The experiments agree approximately with the predicted slopes: steering along the lexical-gender direction changes the first odds ratio without substantially changing the capitalization ratio; capitalization steering mainly changes the latter (Section 4).

These are selected token ratios, not a complete audit of every off-target behavior. The exact theory assumes perfect concept directions and separability; approximate empirical directions can have residual cross-effects.

### 6. Target concepts can affect the full vocabulary ranking, but the exact target is not guaranteed

For the context **"Long live the"**, Table 1 gives the following:

| Intervention scale | Highest-ranked next token | Position of baseline token "king" | Source |
|---:|---|---|---|
| 0 | king | 1 | Table 1 |
| 0.1 | Queen | 3 | Table 1 |
| 0.2 | queen | 5 | Table 1 |
| 0.3 | queen | Outside top five | Table 1 |
| 0.4 | queen | Outside top five | Table 1 |

These are full-vocabulary rankings, not just a renormalized choice between two tokens. They show that a simple direction can move concept-relevant tokens to the top of the output distribution.

The supplemental examples show the limits of exact lexical control:

- For **"The prince matured and eventually became the"**, the top token is **"em" at scale 0.2** and **"queen" at scales 0.3 and 0.4** (Appendix D.5, Table 5). Prefix tokens can outrank the desired complete word at intermediate strengths.
- For **"In a monarchy, the ruler is usually a"**, the top token is **"woman" at scales 0.3 and 0.4**, while **"queen" ranks second** (Appendix D.5, Table 6). Steering the concept does not force the exact requested lexical realization.

The selected-context construction is important: all baseline prompts were filtered to favor "king" initially. These are illustrative demonstrations, not a population-wide steering success rate.

### 7. A covariance sanity check supports the statistical premise in examples

Appendix D.6, Figure 13 plots pairs of scores

$$
\bigl(\bar\lambda_W^\top\gamma(y),
\bar\lambda_Z^\top\gamma(y)\bigr)
$$

over all **32,000 vocabulary tokens**. The authors report approximate uncorrelatedness for the selected separable example and correlation for a nonseparable example.

This checks a second-moment implication for a small number of chosen concept pairs. It does not test full statistical independence, nor verify the assumption for all concepts in a complete spanning basis.

## Limitations & follow-ups

### The theory is conditional on strong representational assumptions

The theorems connect definitions **if suitable linear representations exist**. They do not prove that real LLMs encode every useful concept by one ray.

The full-dimensional spanning requirements are particularly strong. The tested **27** lexical relations do not establish a basis of a **4096-dimensional** model space, and many of those relations are not mutually separable.

Exact counterfactual collinearity is also more restrictive than positive average alignment. Real lexical pairs can contain different nuisance effects, and mean directions can mask multimodality.

### Selectivity is conditional and local to the specified concept contrasts

The intervention theorem preserves selected off-target **conditional odds**, not every unconditional token probability, all marginal concept probabilities, output quality, or all downstream behavior.

The model's common softmax denominator means absolute probabilities change even when some pairwise odds remain fixed. This is not a flaw in the theorem; it is a boundary that informal "change one thing and nothing else" summaries can obscure.

The intervention is directly before the output head. Earlier-layer interventions pass through nonlinear computation and need a separate analysis. Sustained generation also changes future contexts and is not guaranteed by the one-step theorem.

### "Causal" describes the chosen formal criterion

Causal separability is defined through counterfactual outputs and independently variable concepts. The metric is causal because it respects that criterion under assumptions.

This does not amount to identifying the true data-generating causal graph of language, recovering every mechanism inside a transformer, or resolving all confounding from observational text.

Uniform-vocabulary uncorrelatedness is a modeling premise, not a synonym for causal separability. The empirical sanity plot checks only selected examples and only second moments.

### Metric scale and numerical conditioning are not fully determined

The semantic orthogonality constraints leave scale freedom. Inverse covariance is a principled practical choice in the stated construction, but the paper does not establish one uniquely inevitable metric for all notions of meaning.

Small covariance eigenvalues can amplify noise in counterfactual direction estimates. Adding a regularization floor can stabilize computation but changes the geometry and should be reported explicitly.

The method also assumes an invertible covariance on the analyzed space. If the covariance is singular, Equation 3.3 is not directly available; restricting the space or using a pseudoinverse requires additional choices not justified by simply quoting the full-rank theorem.

### Lexical and tokenizer coverage are limited

Single-token filtering excludes multi-token words and many possible semantic contrasts. Tokens can be polysemous or appear inside unrelated words.

The binary lexical categories are operational datasets, not exhaustive accounts of identity, meaning, or language structure. Some relations, including thing-to-part, do not fit the tested linear pattern.

Context samples and prompts are selected, with some generated by GPT-4. The study is not a representative survey of every model family, language, domain, or open-ended task.

### Empirical diagnostics are not benchmark-wide guarantees

Histograms, heatmaps, and selected interventions are informative but do not supply a general accuracy/confidence table for the hypothesis. Leave-one-out scoring reduces self-inclusion, but does not make the finite pair collection representative of every counterfactual.

The Gemma comparison is supplementary evidence about geometry, not a complete replication of the measurement/intervention suite. No broad utility-versus-side-effect benchmark is reported.

The released snapshot includes the pair lists but requires local-path setup and has a context-stripping issue. An exact reproduction must resolve these details rather than silently assuming the notebooks run unchanged.

### Source qualifications

The statement in Appendix C about filtering translation pairs is awkwardly worded as filtering out pairs that are single tokens; the surrounding methodology and helper make clear that the intended usable cases are the **single-token pairs**.

Appendix B.3, Equation B.18 contains an apparent off-target subscript in the baseline term of the target-logit expansion. Expanding the preceding line gives $\lambda^\top\bar\gamma_W$, not $\lambda^\top\bar\gamma_Z$. The target slope and conclusion use $\bar\gamma_W$ correctly.

Appendix D.6 refers to an "Assumption D.6"; the relevant independence/uncorrelatedness premise in the main paper is **Assumption 3.3**. These minor source inconsistencies do not change the derived relationships but should not be copied as new definitions.

### Related and follow-up directions

- **[High-dimensional abstraction in language models](intrinsic-dimension_2024_lm-abstraction-phase.md)** studies layerwise sample-cloud geometry and functional transitions. Its GRIDE dimensions are not counts of the lexical concept rays formalized here.
- **[Transformer representation geometry](intrinsic-dimension_2023_transformer-representation-geometry.md)** studies pooled representations and neighbor-based semantics. It illustrates how a measurement protocol changes what a geometric statistic means.
- **[Intrinsic dimension of finetuning](intrinsic-dimension_2020_lm-finetuning.md)** concerns weight-update coordinates, a third distinct use of "dimension." The present results do not set a LoRA rank or an adaptation parameter budget.
- **[Matryoshka Representation Learning](representation_2022_matryoshka-learning.md)** explicitly trains useful coordinate prefixes. Having linear semantic directions does not mean they align with the first raw coordinates.
- **[Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)** explores how multiple features can share limited dimensions. This paper instead formalizes selected concept directions, their dual measurements/interventions, and a metric; it does not prove a global disentangled orthogonal feature basis for arbitrary superposed models.
- Natural extensions include intermediate-layer geometry, multiclass or hierarchical concepts, regularized metrics, and controlled tests of side effects under multi-step generation. These are follow-up directions, not experiments established by the current paper.

## Links

- **arXiv:** [abs, v2](https://arxiv.org/abs/2311.03658v2); [HTML, v2](https://arxiv.org/html/2311.03658v2); [PDF, v2](https://arxiv.org/pdf/2311.03658v2).
- **Code:** [author repository](https://github.com/KihoPark/linear_rep_geometry); [inspected snapshot](https://github.com/KihoPark/linear_rep_geometry/tree/40bee00b50a6fafcf2ee4db2c01602023aa366cc).
- **Implementation:** [matrix construction](https://github.com/KihoPark/linear_rep_geometry/blob/40bee00b50a6fafcf2ee4db2c01602023aa366cc/store_matrices.py); [geometry and experiment helpers](https://github.com/KihoPark/linear_rep_geometry/blob/40bee00b50a6fafcf2ee4db2c01602023aa366cc/linear_rep_geometry.py); [subspace experiment](https://github.com/KihoPark/linear_rep_geometry/blob/40bee00b50a6fafcf2ee4db2c01602023aa366cc/1_subspace.ipynb); [measurement experiment](https://github.com/KihoPark/linear_rep_geometry/blob/40bee00b50a6fafcf2ee4db2c01602023aa366cc/3_measurement.ipynb); [intervention experiment](https://github.com/KihoPark/linear_rep_geometry/blob/40bee00b50a6fafcf2ee4db2c01602023aa366cc/4_intervention.ipynb).
- **Hugging Face:** [LLaMA-2-7B](https://huggingface.co/meta-llama/Llama-2-7b-hf), with the model's access and license conditions.
- **Data:** [BATS project](https://vecto.space/projects/BATS/); [released word pairs](https://github.com/KihoPark/linear_rep_geometry/tree/40bee00b50a6fafcf2ee4db2c01602023aa366cc/word_pairs); [released contexts](https://github.com/KihoPark/linear_rep_geometry/tree/40bee00b50a6fafcf2ee4db2c01602023aa366cc/paired_contexts).
- **Project page:** [author publication page](https://yjchoe.github.io/research/park2024linear/).
- **Blog posts:** no separate author blog verified; the publication page includes explanatory figures.
- **Talks / videos:** [workshop slides linked by the author](https://kihopark.github.io/files/NeurIPS%202023%20Workshop%20keynote.pdf); [ICML poster](https://kihopark.github.io/files/ICML%202024%20main%20poster.pdf). No separate recording was verified.
- **OpenReview / venue page:** [ICML / PMLR record](https://proceedings.mlr.press/v235/park24c.html).
- **Papers-with-Code:** no separate record verified; use the directly linked author implementation.
- **Related papers:** [language abstraction phase](intrinsic-dimension_2024_lm-abstraction-phase.md); [transformer geometry](intrinsic-dimension_2023_transformer-representation-geometry.md); [intrinsic finetuning](intrinsic-dimension_2020_lm-finetuning.md); [Matryoshka representations](representation_2022_matryoshka-learning.md).

**BibTeX:**

```bibtex
@inproceedings{park2024linear,
  title     = {The Linear Representation Hypothesis and the Geometry of Large Language Models},
  author    = {Park, Kiho and Choe, Yo Joong and Veitch, Victor},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning},
  volume    = {235},
  series    = {Proceedings of Machine Learning Research},
  pages     = {39643--39666},
  year      = {2024},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v235/park24c.html},
  eprint    = {2311.03658},
  archivePrefix = {arXiv}
}
```
