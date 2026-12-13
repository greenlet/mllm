# Toy Models of Superposition - Elhage et al., 2022

> **arXiv:** [2209.10652v1](https://arxiv.org/abs/2209.10652v1), submitted 21 September 2022; v1 is the latest listed arXiv version.  
> **Publication:** [Transformer Circuits article](https://transformer-circuits.pub/2022/toy_model/index.html), published 14 September 2022; not a conference benchmark report. The article and arXiv dates refer to different publication events.  
> **Authors:** Nelson Elhage, Tristan Hume, Catherine Olsson, Nicholas Schiefer, Tom Henighan, Shauna Kravec, Zac Hatfield-Dodds, Robert Lasenby, Dawn Drain, Carol Chen, Roger Grosse, Sam McCandlish, Jared Kaplan, Dario Amodei, Martin Wattenberg, Christopher Olah.  
> **Affiliations:** Anthropic and Harvard.  
> **Sources:** the original [article](https://transformer-circuits.pub/2022/toy_model/index.html), [versioned PDF](https://arxiv.org/pdf/2209.10652v1), [official demonstration notebook](https://github.com/anthropics/toy-models-of-superposition/blob/562710e079704b84a132b640db134d4cebe22466/toy_models.ipynb), and [analytic prototype notebook](https://github.com/wattenberg/superposition/blob/37ef0d64e31b52219d27ae352991a74abe12a43a/Exploring_Exact_Toy_Models.ipynb). The live article also contains later comments and replications; those are not treated as original 2022 experiments here.

## TL;DR

A narrow neural network can approximately represent more sparse features than it has hidden dimensions by assigning them nonorthogonal directions: **superposition**. In the paper's synthetic reconstruction task, a purely linear model preferentially retains important principal directions, whereas adding just an output ReLU makes it worthwhile to store additional sparse features despite their interference. The resulting representations undergo sharp transitions and organize into surprisingly regular geometries; related models also exhibit polysemantic neurons and approximate absolute-value computation in superposition. These are controlled demonstrations in small synthetic networks, not evidence that every real-model feature has been identified or that real transformers universally use the same polytopes.

## Problem & motivation

### A neuron is not necessarily a feature

Some neurons respond to an understandable input property. Others respond to mixtures of apparently unrelated properties. This **polysemanticity** complicates attempts to understand a model by assigning one meaning to each neuron.

One explanation is that the model needs to track more useful features than its width can accommodate as independent neuron coordinates. If most features are inactive on most inputs, it may be better to represent many of them approximately than to represent only a few perfectly.

The paper tests that explanation in an environment where the underlying features are known. Instead of asking what an unknown language-model activation means, it supplies synthetic features, trains a small bottleneck network, and inspects exactly how each feature is encoded.

### Four representation properties must be separated

The article's opening definitions distinguish the following ideas.

1. **Decomposability:** activations admit independently understandable components. Their meaning does not depend arbitrarily on the values of every other component.
2. **Linearity:** a feature's strength multiplies a representation direction, and simultaneous features add. The feature itself can still be a nonlinear function of the original input.
3. **Non-superposition:** the represented features can be recovered as independent linear coordinates, rather than being compressed into a linearly dependent collection of directions.
4. **Basis alignment:** features correspond to individual neuron coordinates, or perhaps small sets of coordinates, in an architecturally meaningful basis.

These are not equivalent. A rotated orthogonal representation can be distributed across every coordinate without compressing more features than dimensions. Conversely, a representation can remain linear in the feature coefficients while putting more features than dimensions into superposition.

The article acknowledges that defining a real-world feature is difficult. Candidate definitions include arbitrary functions, human-interpretable properties, or properties that a sufficiently large model would reliably dedicate a neuron to. The toy experiment sidesteps that unresolved question by making input coordinates the ground-truth features.

### A privileged basis is a separate issue

Without a hidden nonlinearity, the tied-weight reconstruction model is unchanged by any orthogonal hidden-space rotation:

$$
W'=OW,\qquad O^\top O=I,
\qquad
(OW)^\top(OW)=W^\top W.
$$

Here $O$ is an orthogonal matrix and $I$ is the identity matrix.

Individual hidden coordinates are therefore not intrinsically meaningful in that model. A coordinatewise ReLU breaks this rotational symmetry and creates a **privileged basis**, making neuron-by-neuron interpretations meaningful.

But a privileged basis does not force monosemantic neurons. Whether features align with individual neurons also depends on the incentive to pack features together.

This distinction explains why "every coordinate mixes several features" is not, by itself, a basis-independent test for superposition.

### Why sparse compression is plausible without violating linear algebra

More than $m$ arbitrary independent real-valued coordinates cannot be recovered exactly by a linear map through $\mathbb R^m$. Superposition does not repeal that fact.

It instead combines:

- a restricted, sparse data distribution;
- many directions that are approximately distinguishable on that distribution;
- nonlinear decoding that discards some interference;
- acceptance of reconstruction errors when incompatible features co-occur.

The analogy with compressed sensing is useful: sparse signals can be recovered from fewer measurements than their ambient dimension under suitable assumptions. It is not a guarantee that this particular one-layer ReLU decoder achieves optimal sparse recovery.

## Key idea

### Construct known sparse features

For each feature $i\in\{1,\ldots,n\}$, independently sample

$$
z_i\sim\operatorname{Bernoulli}(p_i),
\qquad
u_i\sim\operatorname{Uniform}[0,1],
\qquad
x_i=z_i u_i.
$$

Here:

- $x\in\mathbb R^n$ is the ground-truth feature vector;
- $p_i$ is the **activation probability**, or density;
- $S_i=1-p_i$ is the probability that feature $i$ is absent;
- $I_i>0$ is its importance in the reconstruction loss.

Most experiments use a common sparsity $S_i=S$ and density $p=1-S$. The source occasionally uses "sparsity" informally for an axis that actually displays density. This recap always distinguishes the two.

### Compress linearly, then reconstruct with or without a ReLU

Let $W\in\mathbb R^{m\times n}$, with $m<n$, and let $w_i=W_{:,i}$ be the hidden-space direction for feature $i$:

$$
h=Wx=\sum_i x_iw_i.
$$

The linear baseline and nonlinear model share tied encoder/decoder weights:

$$
\widehat x_{\mathrm{linear}}
=W^\top Wx+b,
\qquad
\widehat x_{\mathrm{ReLU}}
=\operatorname{ReLU}(W^\top Wx+b),
$$

where $b\in\mathbb R^n$ and ReLU is coordinatewise. Both minimize

$$
\mathcal L
=
\mathbb E_x\left[
\sum_{i=1}^n I_i(x_i-\widehat x_i)^2
\right].
$$

The output preactivation for feature $i$ is

$$
a_i
=
\|w_i\|_2^2x_i
+\sum_{j\ne i}w_i^\top w_j\,x_j
+b_i.
$$

The first term carries the desired signal. The second is **interference** from other represented features.

### Why the nonlinear model can prefer overlap

If feature $i$ is absent, its target output is zero. Negative interference is also mapped to zero by ReLU, so it causes no reconstruction error for that absent output.

Small positive interference can be removed with a negative bias, although the same bias also shrinks or removes weak true signals. Co-occurring features can still cancel each other or create false positives. Sparsity changes how often those costs are paid.

The model therefore trades **benefit from representing another feature** against **expected interference cost**. Different trade-offs produce different representations: omit the feature, give it a dedicated dimension, or share dimensions with other features.

## How it works

### 1. Interpret the weights and Gram matrix

The encoder column $w_i$ directly identifies how ground-truth feature $i$ enters the hidden representation. Tying the decoder to $W^\top$ removes ambiguity about a separate readout direction in the basic experiment.

Define the Gram matrix

$$
G=W^\top W\in\mathbb R^{n\times n},
\qquad
G_{ij}=w_i^\top w_j.
$$

Its diagonal indicates feature strength; its off-diagonal entries indicate signed interference.

- If $w_i=0$, the model has no hidden representation of that feature.
- If a unit-length $w_i$ is orthogonal to every other learned feature, it has a dedicated interference-free direction.
- If nonzero columns overlap, other features can affect its reconstruction.
- If the learned collection has more than $m$ columns, it is necessarily linearly dependent.

The article describes superposition through a noninvertible feature Gram matrix. When applying this intuition, one must distinguish the **represented feature set** from columns that are exactly zero because a feature was dropped. Otherwise, including every omitted input coordinate would make the full Gram matrix singular even in the baseline that simply learns a subset of features.

Also, $G$ is **positive semidefinite**, not positive definite when rank deficient. Its rank is at most $m$. The article's geometric aside sometimes uses "positive-definite, low-rank" loosely; the required mathematical property is semidefiniteness.

![Original reconstruction architecture: a sparse feature vector is compressed and decoded with tied weights](_assets/representation_2022_toy-models-superposition/reconstruction-architecture.png)

*Original diagram from "Demonstrating Superposition / Experiment Setup." Input coordinates are known features; the narrower middle representation is the model being studied. The decoder uses the transpose of the encoder, with an optional output nonlinearity. This controlled setup makes the encoder columns inspectable in a way that real-model features are not.*

### 2. Understand the linear reference solution

For a single feature with common activation probability $p$,

$$
\mathbb E[x_i]=\frac p2,
\qquad
\mathbb E[x_i^2]=\frac p3,
\qquad
v(p)=\operatorname{Var}(x_i)
=\frac p3-\frac{p^2}{4}.
$$

With independent features, the covariance is diagonal. For a fixed $G$, the optimal unconstrained linear bias is

$$
b=(I-G)\mu,
\qquad
\mu=\mathbb E[x].
$$

Writing $v_i=\operatorname{Var}(x_i)$ gives the exact expected linear loss

$$
\mathcal L_{\mathrm{linear}}
=
\sum_i I_i
\left[
(1-G_{ii})^2v_i
+\sum_{j\ne i}G_{ij}^2v_j
\right].
$$

This expression is derived here from the article's weighted MSE and independent-feature distribution. It makes the two forces explicit: reconstructing the diagonal saves error, while off-diagonal responses incur a squared penalty whether they are positive or negative.

For a common density and distinct feature importances, the optimal rank-limited linear solution retains the $m$ most important coordinates and predicts the mean for the others:

$$
\mathcal L_{\mathrm{linear,opt}}
=
v(p)\sum_{i\notin\text{retained}}I_i.
$$

This is the PCA-like behavior seen in the article. Ties in importance/covariance can make the optimal principal subspace non-unique; the statement is not that every equal-importance linear model must select exactly the same named coordinates.

The article also presents a related Gaussian-input analysis, adapted from Saxe et al., in which diagonal reconstruction benefit competes with squared overlap. The moment calculation above is the corresponding direct explanation for the actual sparse-uniform data.

### 3. Decompose the nonlinear loss by active-feature pattern

For a set $A$ of active features, let $\ell_A$ be the expected weighted loss when exactly those coordinates are active, averaging over their uniform amplitudes. Then the exact loss for common density $p$ is

$$
\mathcal L
=
\sum_{A\subseteq\{1,\ldots,n\}}
p^{|A|}(1-p)^{n-|A|}\ell_A.
$$

If

$$
L_k=\sum_{|A|=k}\ell_A,
$$

then

$$
\mathcal L
=
S^nL_0
+pS^{n-1}L_1
+p^2S^{n-2}L_2+\cdots+p^nL_n.
$$

The combinatorial multiplicity is inside $L_k$ here; adding another binomial coefficient would double-count the patterns.

When nothing is active,

$$
L_0=\sum_i I_i\operatorname{ReLU}(b_i)^2.
$$

When only feature $i$ is active with amplitude $u$, the target coordinate reconstructs as $\operatorname{ReLU}(\|w_i\|^2u+b_i)$ and each other output $j$ receives $\operatorname{ReLU}(w_j^\top w_i u+b_j)$. Therefore,

$$
\begin{aligned}
L_1
={}&
\sum_i\int_0^1
I_i
\left[u-\operatorname{ReLU}(\|w_i\|^2u+b_i)\right]^2\,du\\
&+
\sum_i\sum_{j\ne i}\int_0^1
I_j
\operatorname{ReLU}(w_j^\top w_i u+b_j)^2\,du.
\end{aligned}
$$

This reproduces the article's one-sparse loss decomposition. The second term exposes why negative overlap is free **in this case**: with an absent target and nonpositive preactivation, the output is exactly correct.

For fixed $n$, the zero- and one-active-feature patterns dominate as $p\to0$. For a large model, however, "features are sparse" alone does not imply almost all inputs have at most one active feature; that requires a sufficiently small expected active count $np$. Local groups with sparse interference can still make the one-active-feature intuition useful even when the entire input has multiple active features.

### 4. Work through antipodal compression

The simplest useful superposition is

$$
W=\begin{bmatrix}1&-1\end{bmatrix},
\qquad
h=x_1-x_2,
\qquad
\widehat x=
\begin{bmatrix}
\operatorname{ReLU}(h)\\
\operatorname{ReLU}(-h)
\end{bmatrix}.
$$

If only one feature is present, it is recovered exactly. Two features fit into one hidden dimension because the sign distinguishes which one occurred.

If both occur, the smaller value is lost:

$$
x_1-\widehat x_1
=
x_2-\widehat x_2
=
\min(x_1,x_2).
$$

This is why the construction does not allow exact reconstruction of arbitrary two-dimensional inputs. With importances $1$ and $r$, independent density $p$, and zero biases, its expected loss is

$$
L_{\mathrm{pair}}
=(1+r)p^2
\mathbb E_{u,v\sim U[0,1]}[\min(u,v)^2]
=\frac{(1+r)p^2}{6}.
$$

The competing "keep one coordinate" networks can set the discarded coordinate to its mean:

$$
L_{\mathrm{drop}\ 2}=r\,v(p),
\qquad
L_{\mathrm{drop}\ 1}=v(p).
$$

Ignoring a feature incurs an order-$p$ loss for small $p$, while antipodal interference costs order $p^2$. Thus sufficiently sparse inputs favor representing both features in this restricted comparison.

As a worked calculation, at equal importance the three candidate losses cross at $p=4/7$. This is derived from the fixed prototype networks above, **not a reported universal transition density** for all trained networks, bias choices, or feature distributions.

### 5. Turn the trade-off into a phase diagram

The article compares three ways of placing two features into one hidden dimension:

$$
W=[1,0],
\qquad
W=[0,1],
\qquad
W=[1,-1].
$$

Depending on density and relative importance, the extra feature is omitted, replaces the first feature, or joins an antipodal pair.

For three features in two hidden dimensions, it considers four prototype strategies characterized by a discarded direction:

$$
\begin{array}{c|c}
\text{Discarded direction} & \text{Strategy}\\ \hline
(0,0,1) & \text{omit the extra feature}\\
(1,0,0) & \text{omit an original feature}\\
(0,1,1) & \text{pair the extra feature with another}\\
(1,1,0) & \text{pair the original features}
\end{array}
$$

For importances $(1,1,r)$, the analytic notebook's corresponding candidate losses are

$$
r\,v(p),
\qquad
v(p),
\qquad
\frac{(1+r)p^2}{6},
\qquad
\frac{p^2}{3}.
$$

The notebook calls the activation probability `s`; that variable is **$p$**, not $S$, in this recap.

Taking the minimum of these smooth candidate losses can create a kink where the preferred representation changes discontinuously. That establishes a first-order-style transition **within the candidate comparison**, and the trained models show analogous sharp changes.

It is not a complete global classification of every trained-network optimum. In particular, the three-feature comparison explicitly omits the joint triangular strategy with discarded direction $(1,1,1)$, and continuous optimization can adjust norms and biases beyond the fixed prototypes.

![Original empirical and theoretical two-feature superposition phase diagram](_assets/representation_2022_toy-models-superposition/two-feature-phase-diagram.png)

*Original diagram from "Superposition as a Phase Change." The horizontal axis changes relative importance, while the vertical axis is activation density $1-S$. Gray means the extra feature is omitted, blue means it receives the dedicated dimension, and red means it shares the dimension in superposition. The theoretical diagram compares selected exact networks; it is not an exhaustive optimizer for arbitrary weights.*

### 6. Measure how much a feature shares its direction

The paper uses three related diagnostics.

**Feature strength**

$$
\|w_i\|_2.
$$

This is near zero for unrepresented features and often near one for learned features in the basic model. The near-unit convention is empirical; biases and interference can change optimal norms.

**Overlap with other features**

$$
q_i
=
\sum_{j\ne i}
(\widehat w_i^\top w_j)^2,
\qquad
\widehat w_i=\frac{w_i}{\|w_i\|_2}.
$$

This is zero for a dedicated orthogonal direction. It is not a signed overlap: positive and negative contributions both increase this diagnostic even though ReLU treats them differently.

**Feature dimensionality**

$$
D_i
=
\frac{\|w_i\|_2^2}
{\sum_j(\widehat w_i^\top w_j)^2}
=
\frac{\|w_i\|_2^4}
{\sum_j(w_i^\top w_j)^2}.
$$

The self-term is included in the denominator. The second form avoids writing a unit vector explicitly. A zero column is conventionally assigned $D_i=0$; direct evaluation of the ratio would otherwise be undefined.

A dedicated orthogonal feature has $D_i=1$. A unit antipodal pair has $D_i=1/2$ for each member.

This is an interference-based **allocation diagnostic**, not a neighbor-based intrinsic-dimension estimator, a number of trainable parameters, or a universal integer-valued count. Nor does $D_i<1$ by itself prove that the entire learned collection is linearly dependent: nonorthogonal but independent columns can also produce fractional values.

### 7. Explain fractional geometry without treating it as literal fractional coordinates

Suppose $N$ equal-length feature vectors occupy a $q$-dimensional subspace in a symmetric tight-frame arrangement:

$$
\sum_{j=1}^Nw_jw_j^\top
=
\frac Nq I_q
$$

for unit-length vectors. Then

$$
\sum_j(\widehat w_i^\top w_j)^2
=\frac Nq,
\qquad
D_i=\frac qN.
$$

The fraction describes how the group shares its subspace. Each vector still lies in an ordinary integer-dimensional space.

The article reports clustering near the following configurations:

| Structure | Features / subspace dimensions | Feature-dimensionality level | Source |
|---|---|---|---|
| Dedicated direction | One feature in one dimension | $1$ in the isolated orthogonal case | "Feature Dimensionality" |
| Antipodal pair / digon | Two features in one dimension | $1/2$ | "Uniform Superposition" |
| Triangle | Three features in two dimensions | $2/3$ | "Why these geometric structures?" |
| Tetrahedron | Four features in three dimensions | $3/4$ | Same section |
| Pentagon | Five features in two dimensions | $2/5$ | Same section |
| Square antiprism | Eight features in three dimensions | Cluster near $3/8$ | Same section |
| Unrepresented feature | Zero encoder column | $0$ by convention | "Feature Dimensionality" |

These are selected attractors of this synthetic optimization problem. They are not a list of mandatory structures in language models.

The paper also plots an aggregate statistic

$$
D^*=\frac{m}{\|W\|_F^2}.
$$

When learned feature norms are near one, $\|W\|_F^2$ approximates the number of learned features, making $D^*$ approximately "dimensions per represented feature." If norms deviate substantially, it is no longer an exact feature count.

The authors observe that $\sum_iD_i$ approximately equals the hidden width for efficiently packed solutions. That is not an algebraic identity for every $W$. For example, the independent columns $(1,0)$ and $(1,1)$ give $D_1=1/2$ and $D_2=4/5$, summing to $1.3$ rather than the ambient width $2$; this counterexample is derived here to delimit the diagnostic.

![Original geometry plot showing fractional dimensionality levels and feature interference graphs](_assets/representation_2022_toy-models-superposition/fractional-feature-geometry.png)

*Original diagram from "The Geometry of Superposition / Feature Dimensionality." Individual feature-dimensionality values cluster around fractions associated with particular geometric arrangements. Disconnected components of the interference graph indicate groups occupying orthogonal subspaces. The pattern is an empirical property of trained toy models, not a general quantization theorem.*

### 8. Connect the geometry to a generalized sphere-packing problem

In the one-active-feature limit, hold norms fixed at one and biases at zero. The self-reconstruction terms vanish for represented features. The remaining penalty has the form

$$
E_{\mathrm{interference}}
\propto
\sum_i\sum_{j\ne i}
I_j\,\operatorname{ReLU}(w_j^\top w_i)^2.
$$

One is effectively placing feature vectors on a sphere while penalizing certain overlaps. This resembles the Thomson problem, but the energy is not ordinary electrostatic Coulomb repulsion. Negative overlaps are free in this limit, and trainable biases/norms complicate the actual objective.

The analogy explains why regular point arrangements can be useful. For example, a unit triangle has equal negative pairwise dot products, and a unit antipodal pair has the most negative possible mutual dot product.

Larger representations often decompose into smaller groups occupying mutually orthogonal subspaces. The article describes this using **tegum products**: embed component polytopes in orthogonal subspaces and combine their vertices. Cross-component dot products are zero, so their interference graphs disconnect.

This can reduce compound interference. A feature interacts with a small local group rather than every represented feature in the network, making the local sparsity pattern especially important.

The Gram-matrix view is equivalent to the point-configuration view: a collection of columns produces a symmetric PSD Gram matrix, and its off-diagonal entries record the geometry. Different embeddings related by hidden-space orthogonal rotation have the same Gram matrix.

### 9. Break the symmetry with unequal frequency or importance

The elegant polytopes arise from equal importance, equal sparsity, and independent features. Real feature distributions are unlikely to satisfy these symmetries.

The article perturbs one feature in a five-feature/two-dimensional model. Starting from a pentagonal arrangement at common density **0.05**, increasing that feature's frequency pushes other features away; decreasing it allows neighbors to move closer. Eventually the model changes configuration, dropping the least worthwhile feature and using two antipodal pairs.

This suggests a useful organizing picture: non-uniform superposition can involve **continuous deformation within a configuration** followed by **a discontinuous switch between configurations**.

It is not a complete theory of real-model feature arrangements. Importance, frequency, correlations, optimizer behavior, and bottleneck size can all change the solution.

### 10. Add correlations without confusing them with equal amplitudes

The article uses two synthetic dependencies.

**Correlated sets:** all features in a bundle share the same active/inactive gate, but their nonzero amplitudes are sampled independently. Thus they co-occur without being equal-valued duplicates.

**Anticorrelated sets:** a bundle is inactive with probability $S$; otherwise, exactly one randomly selected member receives a uniform nonzero amplitude. For a bundle of size $k$, the marginal activation probability of each member is $p/k$, not $p$.

These choices affect interference:

- Features that frequently co-occur prefer orthogonal directions when available, because overlap is paid repeatedly.
- If orthogonality is unavailable, correlated features may be side-by-side, and eventually merge into a shared principal component rather than maintain two separate directions.
- Mutually exclusive features can beneficially share a direction with opposite signs, since their cancellation case does not occur.

The authors observe **local almost-orthogonal bases**: a correlated bundle can be nearly orthogonal internally even while the full feature collection is globally superposed.

In a six-feature example with three correlated pairs, decreasing sparsity progressively collapses paired features toward their shared principal directions. PCA-like compression and superposition are therefore complementary strategies, not necessarily mutually exclusive descriptions of an entire model.

### 11. Examine learning dynamics without claiming a universal law of training

The article reports two qualitative phenomena.

First, individual feature-dimensionality curves sometimes jump between discrete-looking levels while the loss suddenly decreases. A smooth-looking aggregate training curve can therefore conceal transitions between different local feature geometries.

Second, in a **six-feature/three-dimensional** example with **two correlated bundles of three**, training proceeds through interpretable geometric transformations before reaching an octahedral arrangement with features from different bundles paired antipodally.

The authors observe multiple possible trajectories; they do not prove a unique path or show that every large-model training loss is a sum of such jumps.

The comparisons to energy levels, phase transitions, grokking, and the fractional quantum Hall effect are organizing analogies. They are not claims of a shared physical mechanism.

### 12. Introduce a privileged hidden basis

Add a hidden ReLU while retaining the tied decoder:

$$
h=\operatorname{ReLU}(Wx),
\qquad
\widehat x=\operatorname{ReLU}(W^\top h+b).
$$

Arbitrary hidden rotations no longer preserve the computation. Individual hidden units can now be inspected as neurons.

For dense enough inputs, many units specialize in one feature. As sparsity increases, some units combine several features; a single model can contain both monosemantic and polysemantic neurons.

The article visualizes each hidden neuron's incoming weights as a stack of feature-colored magnitudes. With $W$ defined as $m\times n$ here, a neuron corresponds to a **row** of $W$. Some source visualizations/notebook layouts use transposed storage; the semantic feature-to-neuron mapping matters more than whether an array is called a row or column.

This variant has a weakness: reconstructing nonnegative inputs does not require the hidden nonlinearity. Given a hidden bias, the network can shift into an always-positive, effectively linear regime. Even without that bias, many nonnegative input features can collectively provide an approximate offset.

This motivates a task that genuinely needs nonlinear computation.

### 13. Perform absolute-value computation in superposition

Change the nonzero amplitudes to $\operatorname{Uniform}[-1,1]$ and target

$$
y_i=|x_i|.
$$

Now untie the two weight matrices:

$$
h=\operatorname{ReLU}(W_1x),
\qquad
\widehat y=\operatorname{ReLU}(W_2h+b),
$$

with

$$
W_1\in\mathbb R^{m\times n},
\qquad
W_2\in\mathbb R^{n\times m},
\qquad
\mathcal L_{\mathrm{abs}}
=\mathbb E_x\sum_i I_i(|x_i|-\widehat y_i)^2.
$$

One feature can be processed using two hidden units:

$$
|x_i|
=\operatorname{ReLU}(x_i)+\operatorname{ReLU}(-x_i).
$$

Without superposition, this straightforward implementation uses two hidden neurons per independently processed feature. The paper first verifies it with **three input features and six hidden neurons**, then studies a **100-feature/40-neuron** model with importance $I_i=0.8^i$ while varying sparsity.

In sparse regimes, more features can share the hidden neurons while still receiving useful nonlinear processing. This is stronger than demonstrating storage alone: the limited hidden layer must compute the sign-dependent transformation.

It is still approximate, and it establishes only this simple computation family. It is not a proof that arbitrary algorithms can be compressed into a fixed-width network with negligible cost.

```mermaid
flowchart TD
    A["Known feature values and activation probabilities"] --> B["Sample fresh sparse examples"]
    B --> C["Storage task: nonnegative amplitudes"]
    B --> D["Computation task: signed amplitudes"]
    C --> E["Linear encoder W: features to hidden directions"]
    E --> F["Tied decoder W transpose plus bias"]
    F --> G["Optional output ReLU"]
    G --> H["Importance-weighted reconstruction loss"]
    D --> I["Encoder W1 plus hidden ReLU"]
    I --> J["Independent decoder W2 plus bias and output ReLU"]
    J --> K["Importance-weighted error against absolute values"]
    H --> L["Optimize weights on the synthetic distribution"]
    K --> L
    L --> M["Inspect norms, Gram matrices, neuron weights and geometry"]
```

The computation branch is not obtained merely by changing the target in the nonnegative storage experiment. The inputs must take both signs, and the architecture changes to an untied hidden-ReLU network.

### 14. Interpret asymmetric superposition and inhibition

In the absolute-value model, some neurons represent a strong primary feature and weaker secondary features. The strongest activations can therefore look cleanly interpretable even when lower activations are polysemantic.

The article identifies a motif involving two cooperating neurons:

1. One neuron combines features with unequal encoder magnitudes, illustrated by weights $[2,-1/2]$, and reciprocal decoder magnitudes $[1/2,2]$. Interference becomes asymmetric: one feature is protected more than the other.
2. Another neuron inhibits a problematic downstream response when the first neuron would create a large false positive. This converts costly positive interference into more tolerable suppressed or negative responses, which the output ReLU can clip.

These numbers describe a local explanatory motif, not a full standalone weight specification for the entire trained absolute-value network. The article explicitly leaves some smaller weights only partially explained.

The result cautions against interpreting a polysemantic unit independently of its surrounding circuitry. A second unit may compensate for the first one's apparent errors.

### 15. Relate interference to adversarial sensitivity

For a feature reconstruction whose preactivation has row $g_i^\top$ of $G=W^\top W$, a perturbation $\delta$ changes that preactivation by

$$
\Delta a_i=g_i^\top\delta.
$$

Under an unconstrained Euclidean perturbation budget,

$$
\max_{\|\delta\|_2\le\epsilon}
|g_i^\top\delta|
=\epsilon\|g_i\|_2.
$$

Extra off-diagonal entries create directions that change a target output even when those coordinates correspond to other features. The article uses this observation to construct candidate perturbations and evaluate the most damaging ones for the reconstruction task.

This identity is about a linear preactivation. The full nonlinear reconstruction loss, feature support, and data-distribution constraints introduce additional considerations. It should not be confused with a general proof of the globally optimal nonlinear adversarial example.

The study's observations are summarized in Results below; they do not establish that superposition is the sole source of adversarial behavior in realistic models.

## Training / data

### Ground-truth synthetic data, not a language-model benchmark

All central experiments use synthetic vectors whose feature coordinates are known by construction. The basic nonzero amplitudes are uniform on **$[0,1]$**; the absolute-value task uses **$[-1,1]$**. Importance coefficients weight the loss; they are not sampling probabilities.

There is no pretrained backbone, text corpus, tokenizer, or finetuning stage in the core experiments. Fresh synthetic batches approximate an expected reconstruction objective.

### Published experimental configurations

The article generally reports configurations next to figures rather than in one numbered benchmark table. The following consolidates those source locations.

| Study | Features $n$ | Hidden width $m$ | Importance / distribution / selection | Source |
|---|---:|---:|---|---|
| Main small reconstruction sweep | 20 | 5 | $I_i=0.7^i$; vary common sparsity | "Demonstrating Superposition / Basic Results" |
| Larger reconstruction illustration | 80 | 20 | $I_i=0.9^i$ | Same section |
| Minimal phase diagram | 2 | 1 | Relative importance from **0.1 to 10**; density from **1 to 0.01** | "Superposition as a Phase Change" |
| Three-feature candidate comparison | 3 | 2 | Four retained/paired prototype strategies; not the joint triangle | Same section |
| Uniform feature-geometry sweep | 400 | 30 | Equal importance, equal sparsity, independent inputs | "The Geometry of Superposition / Uniform Superposition" |
| One-feature frequency perturbation | 5 | 2 | Start from common density **0.05**, then vary one feature | "Non-Uniform Superposition / Perturbing a Single Feature" |
| Correlated-pair collapse | 6 | 2 | Three correlated pairs, varying sparsity | "Collapsing of Correlated Features" and its diagram |
| Correlated training-geometry example | 6 | 3 | Two correlated sets of three | "Learning as Geometric Transformations" |
| Hidden-ReLU identity model | 10 | 5 | $I_i=0.75^i$; selected best of **1,000** runs per displayed model | "Superposition in a Privileged Basis" |
| Dense absolute-value circuit | 3 | 6 | Two units per feature in the straightforward solution | "Computation in Superposition / Basic Results" |
| Absolute-value sparsity sweep | 100 | 40 | $I_i=0.8^i$; signed inputs; untied weights | "Computation in Superposition / Superposition vs Sparsity" |

The main two-feature empirical phase diagram trains **ten models per point**, discards the highest-loss run, then averages the remaining results. That is not the same protocol as taking the best of 1,000 runs for the small hidden-ReLU visualizations.

The article also warns that two-dimensional optimizations are unusually difficult. For the perturbed pentagon illustration, clean results required repeated fits and selection by loss. Attractive geometric plots should not be mistaken for guarantees that every random initialization finds the displayed optimum.

### What the official public notebook actually reproduces

The inspected official snapshot is

`562710e079704b84a132b640db134d4cebe22466`.

It contains a reconstruction model, optimization code, and selected visualizations. It is a useful framework, not the complete original internal experiment suite. The article itself says the authors rewrote selected experiments to run outside their internal codebase.

For $K$ parallel independent instances and a batch of size $B$, the notebook stores:

| Tensor | Shape | Meaning |
|---|---|---|
| Input batch | $B\times K\times n$ | Independent examples per configuration |
| Stored weights | $K\times n\times m$ | Transpose of the per-instance $W$ used in this recap |
| Hidden states | $B\times K\times m$ | Compressed feature mixtures |
| Final bias | $K\times n$ | Output thresholds / baseline predictions |
| Reconstructed outputs | $B\times K\times n$ | Nonnegative feature estimates |
| Density / importance | Broadcastable across instances and features | Controls data and per-feature error weights |

Its default optimization recipe is:

| Item | Inspected implementation |
|---|---|
| Weight initialization | Xavier normal |
| Output-bias initialization | Zero |
| Optimizer | PyTorch `AdamW` |
| Learning rate | **$10^{-3}$** |
| Batch size | **1,024** |
| Training steps | **10,000** |
| Default schedule | Constant; alternative linear/cosine helpers are defined but not selected by the shown default calls |
| Data | Fresh independently sampled uniform amplitudes and Bernoulli masks each step |
| Loss reduction | Mean over batch and feature axes for each instance, then sum across instances |
| Seeds | No fixed random seed is set in the inspected notebook |
| Device | Chooses CUDA if available, otherwise CPU |

Source: official notebook, `Config`, `Model`, and `optimize` cells. The optimizer call leaves optional `AdamW` parameters at library defaults; versions and those defaults should be fixed explicitly in a strict reproduction.

The implementation computes an error against `batch.abs()`. Since its supplied generator emits nonnegative values, this is equivalent to the identity reconstruction objective. It does **not** make the supplied tied-weight model a reproduction of the separate signed-input computation experiment.

The notebook's displayed configurations also differ from the main article:

| Released example | Notebook setting | Distinction from the article |
|---|---|---|
| Small point geometry | $n=5$, $m=2$, $K=10$; importance $0.9^i$ | Illustrative configuration, not the article's $20/5$ main sweep |
| Larger reconstruction | $n=100$, $m=20$, $K=20$; importance $100^{-i/(n-1)}$ | Not the article's $80/20$ example |
| Uniform geometry | $n=200$, $m=20$, $K=20$ | Not the article's $400/30$ geometry sweep |
| Density sweep in these examples | Logarithmically from **1 to $1/20$** | Not a claim that every article plot uses this range |

Source: the corresponding configuration cells in the pinned notebook. A nearby comment describes an importance curve from 1 to 1/100 even where the small example actually uses $0.9^i$; use the formula, not that comment, when reproducing it.

The notebook's feature-dimensionality code clamps a norm before forming unit vectors but does not explicitly define every resulting zero-over-zero case. A reimplementation should handle exactly unrepresented columns explicitly and report the tolerance used to classify near-zero columns.

### Reproduction procedure

1. Choose whether the target is linear reconstruction, output-ReLU reconstruction, hidden-ReLU reconstruction, or signed absolute value. These are different models.
2. Specify $n,m$, feature importances, densities, and any shared/exclusive activation gates. Preserve the distinction between gate correlation and amplitude correlation.
3. Sample new batches from the stated synthetic distribution. Keep nonzero values nonnegative except for the absolute-value experiment.
4. Initialize weights and biases, train with the weighted MSE, and log held-out expected-loss estimates from independent synthetic draws.
5. Use multiple seeds where studying low-dimensional geometry. State whether reporting a typical run, a mean after discarding outliers, or a best-of-many run.
6. Inspect column norms, the signed Gram matrix, overlap diagnostics, feature dimensionalities, biases, and per-feature reconstruction errors. A single total loss can conceal a dropped feature.
7. For neuron-level claims, inspect the hidden-ReLU variants rather than assigning intrinsic meaning to arbitrary coordinates in a rotation-symmetric hidden space.
8. For numerical comparisons with the paper, match the specific figure's configuration and selection procedure, not merely the public notebook defaults.

The source does not supply one complete optimizer/compute/seed specification covering every published experiment. No aggregate GPU-hour budget or generalization benchmark score should be invented to fill that gap.

This recap verifies source configurations, original images, equations, and finite-dimensional worked examples. It does not claim to retrain the full article's experiment suite.

## Results

### 1. Output ReLU changes which representations are useful

![Original reconstruction sweep: sparse features produce overlapping learned directions beyond the bottleneck width](_assets/representation_2022_toy-models-superposition/sparsity-driven-superposition.png)

*Original figure from "Demonstrating Superposition / Basic Results," using $n=20$, $m=5$, and importance $0.7^i$. The linear baseline and dense nonlinear model favor a small important subset. As feature activation becomes rarer, the nonlinear model represents additional features with nonorthogonal directions. Antipodal pairs appear before more complex arrangements.*

The main result is not a downstream-task accuracy increase. It is a direct observation of how a trained network's representation changes with the input distribution.

The nonlinear network benefits from representing more features than its bottleneck dimension, while accepting occasional interference. More important features generally remain protected longer as density changes.

### 2. Importance and sparsity jointly determine representation regimes

The two-feature/one-dimensional study finds distinct regions where the extra feature is dropped, represented alone, or represented in superposition. Restricted analytic networks reproduce the same qualitative phase-diagram structure.

The three-feature/two-dimensional comparison reveals additional ways to share dimensions. This is evidence against treating "superposition" as a single undifferentiated state.

Neither figure supplies an exhaustive theorem for all trained-network minima. In particular, optimizer failures and prototype restrictions matter near boundaries.

### 3. Uniform models discover structured fractional allocations

In the **400-feature/30-dimensional** equal-importance experiment, the aggregate statistic $m/\|W\|_F^2$ has persistent regions near **1** and **$1/2$**; inspecting individual features reveals further levels associated with triangles, tetrahedra, pentagons, and other configurations (source: "Uniform Superposition" and "Feature Dimensionality").

The antipodal plateau indicates that placing two mutually interfering-but-oppositely-oriented features into one dimension is especially effective over a substantial range.

The regularity is striking, but it is a property of the symmetric synthetic setup. Unequal frequencies, importance, and correlations deform or replace these structures.

### 4. Dependencies shape which features interfere

Correlated feature bundles preferentially form internally near-orthogonal representations when capacity permits. Mutually exclusive features can share directions with negative interference.

When correlated features cannot all be retained independently, they can collapse into a shared principal component. Thus feature sharing is not random, and comparing polysemantic groupings across models requires accounting for the data's dependence structure.

Source: "Correlated and Anticorrelated Features," including "Local Almost-Orthogonal Bases" and "Collapsing of Correlated Features."

### 5. Basis-aligned and polysemantic neurons can coexist

The hidden-ReLU identity models show neuron specialization in some regimes and multi-feature neurons in others. The signed absolute-value task reproduces this coexistence while giving the hidden nonlinearity a genuine computational purpose.

The strongest activations of a unit can be dominated by one primary feature while smaller activations correspond to secondary features. This offers a concrete toy explanation for why inspecting only top-activating dataset examples can exaggerate apparent monosemanticity.

Source: "Superposition in a Privileged Basis" and "Computation in Superposition / Superposition vs Sparsity." The article does not provide a universal numerical fraction of polysemantic neurons across real models.

### 6. Some nonlinear computation survives compression

The **100-feature/40-neuron** absolute-value experiment learns useful computation for additional sparse features rather than reserving a separate pair of hidden units for every feature.

This demonstrates approximate computation in superposition. It does not show lossless processing of all 100 simultaneously active features, and it does not establish a general compression theorem for arbitrary nonlinear functions.

Source: "Computation in Superposition." The relevant evidence is the trained weight/circuit structure and reconstruction objective, not a language-model benchmark score.

### 7. Adversarial vulnerability increases with feature packing in this setup

| Experiment | Observation | Scope / source |
|---|---|---|
| Reconstruction attacks with maximum $\ell_2$ norm equal to **0.1 times the average input norm** | The article reports a **greater-than-threefold** increase in vulnerability as superposition forms; the curve tracks features per dimension | "Relationship to Adversarial Robustness"; not an accuracy drop or a universal robustness law |
| Adversarial training using a candidate attack for a random feature | Reduced superposition, but eliminating it required attack scales around **80% of input $\ell_2$ norm** | Same section; preliminary experiment, not a tuned defense comparison |
| Direct gradient-based attacks in extremely sparse regimes | Difficult to optimize because many ReLU outputs are inactive, motivating the analytic candidates | Same section; the authors explicitly discuss gradient masking |

These observations support a connection between interference and adversarial sensitivity in the toy setting. Other mechanisms can also produce adversarial examples, and the authors avoid claiming a complete explanation for realistic networks.

### 8. What was not measured

There is no MMLU-style score, large-model scaling-law fit, universal count of model features, real-transformer polytope inventory, or reported percentage of all real-model behavior explained by this method.

The main contribution is an experimentally inspectable mechanism and a set of hypotheses generated from it.

## Limitations & follow-ups

### Ground-truth features are supplied, not discovered in a realistic model

Input coordinates are known and usually independent with simple amplitudes. Natural concepts can overlap, be hierarchical, depend on context, or have multidimensional structure.

The article's real-world feature definition remains provisional. A successful synthetic reconstruction does not solve feature identification in an LLM.

### Symmetry and tied weights simplify the geometry

The equal-importance, equal-density experiments strongly encourage symmetric solutions. Weight tying directly identifies encoder columns with decoder directions.

Real neural networks have untied maps, many layers, nonlinear gates, normalization, residual paths, and complicated correlations. Their representations need not exhibit regular pentagons or tetrahedra.

The hidden-ReLU identity model can also evade its own nonlinearity, limiting its usefulness. The absolute-value task addresses that specific issue but remains a very simple computation.

### Phase changes are not a complete map of all optima

The theoretical phase diagrams minimize over selected candidate networks. They are valuable because they explain how a discontinuous strategy change can occur, not because they exhaust the full continuous parameter space.

Best-of-many visualizations and optimization sensitivity should be kept separate from typical-run behavior. A model's failure to reach a clean polytope can be an optimization issue rather than proof that the theoretical mechanism is absent.

### Feature dimensionality is not intrinsic dimensionality

$D_i$ measures the degree to which a feature shares a Euclidean direction with other feature columns. It is not the intrinsic dimension of a representation sample cloud, and $D^*$ is only approximately a feature-count ratio when learned norms behave as assumed.

The source's empirical sum rule for efficiently packed models is not a universal identity. Near-zero columns also require an explicit numerical convention.

The [linear-representation and causal-geometry recap](representation_2023_linear-hypothesis-geometry.md) addresses a related but distinct issue: how measurement and intervention directions relate under a chosen semantic inner product. The present paper studies capacity and interference in a fixed tied-weight toy model; it does not identify a causal metric for arbitrary real-model features.

### Sparse inputs do not guarantee perfect recovery

The easiest examples work because incompatible features rarely co-occur. At higher simultaneous activity, errors can compound.

Compressed-sensing theory motivates the analysis, but a shallow ReLU decoder is not automatically an optimal compressed-sensing algorithm. The source appendix states a lower-bound connection of the form

$$
m=\Omega\!\left(k\log\frac nk\right)
$$

under strong sparse-recovery/RIP and uniform approximation assumptions, where $k$ is signal sparsity and RIP denotes a restricted-isometry condition.

This is not a bound inferred from the paper's ordinary expected MSE training runs. Uniform recovery, support identification, and distributional reconstruction error are different guarantees; the appendix's reduction should not be used as if all of them follow from a good average reconstruction loss.

### Nonlinear compression is possible in principle

The paper does not prove that feature representations must be linear. Its appendix illustrates a nonlinear code for two values $x,y\in[0,1)$:

$$
t=\frac{\lfloor Zx\rfloor+y}{Z},
$$

where $Z$ is a positive integer. An ideal decoder can recover $y$ from the fractional part of $Zt$ and recover a quantized version of $x$ from its integer part.

This trades precision, discontinuity, and decoding complexity for compression. It is not a continuous lossless embedding of an arbitrary two-dimensional region into one real coordinate.

The authors discuss steep piecewise-linear approximations to the discontinuities and speculate that such codes may be hard to learn and costly to compute with. Those are arguments about plausibility, not a theorem ruling nonlinear representations out.

### Interference is not the only source of polysemanticity or adversarial behavior

The toy model establishes one mechanism capable of producing these phenomena. It does not demonstrate that every polysemantic neuron in a real model is caused by feature packing, or that removing superposition would eliminate all adversarial examples.

The learning-dynamics and physical analogies are similarly suggestive, not validated universal theories.

### Interpretability strategies proposed by the paper

The article outlines three approaches rather than providing a complete real-model solution.

1. **Train models with less superposition.** Hidden-activation penalties such as $\lambda\|h\|_1$, with penalty strength $\lambda\ge0$, can discourage feature packing in the toy setting, at a possible performance cost. Sparse architectures and mixture-of-experts change the relationship between neuron count and active compute, but the paper does not prove that existing MoE models are free of superposition.
2. **Recover an overcomplete dictionary after training.** Infer feature directions and sparse coefficients from activations. An "overcomplete basis" here is more accurately a dictionary: it can contain more vectors than the ambient dimension, so it is not a linearly independent basis in the strict sense. Feature count, identifiability, reconstruction fidelity, and engineering scale remain open challenges.
3. **Use hybrid approaches.** Modify training or architecture to make feature recovery easier without demanding a completely monosemantic model.

Enumerating dictionary elements would be useful for interpretation, but by itself is not a proof of exhaustive feature coverage, correct circuit attribution, or model safety. The paper presents this as a research direction, not a certified solution.

### Subsequent work and related recaps

- **[Towards Monosemanticity: Decomposing Language Models With Dictionary Learning (2023)](https://transformer-circuits.pub/2023/monosemantic-features/index.html)** develops the sparse-autoencoder/dictionary-learning direction on language-model activations. It should be read as later empirical work, not as an experiment already completed by this 2022 toy-model article.
- **[The Linear Representation Hypothesis and the Geometry of Large Language Models](representation_2023_linear-hypothesis-geometry.md)** formalizes concept directions and their measurement/intervention duality. It complements, rather than proves, the superposition hypothesis for arbitrary feature collections.
- **[Transformer representation geometry](intrinsic-dimension_2023_transformer-representation-geometry.md)** and **[the language-model abstraction phase](intrinsic-dimension_2024_lm-abstraction-phase.md)** measure sample-cloud geometry across layers. Their intrinsic-dimension curves are not measurements of the per-feature $D_i$ defined here.
- **[Matryoshka Representation Learning](representation_2022_matryoshka-learning.md)** trains explicitly useful prefixes of representations. Prefix usefulness is different from the emergence of an overcomplete dictionary of sparse features.
- **[Intrinsic dimension of language-model finetuning](intrinsic-dimension_2020_lm-finetuning.md)** studies low-dimensional weight-update parameterizations. It does not establish how many semantic features can coexist in one activation dimension.

## Links

- **arXiv:** [abs, v1](https://arxiv.org/abs/2209.10652v1); [PDF, v1](https://arxiv.org/pdf/2209.10652v1). No arXiv-rendered HTML was available at the checked v1 URL; use the [author HTML article](https://transformer-circuits.pub/2022/toy_model/index.html).
- **Code:** [official repository](https://github.com/anthropics/toy-models-of-superposition); [inspected official snapshot](https://github.com/anthropics/toy-models-of-superposition/tree/562710e079704b84a132b640db134d4cebe22466); [demonstration notebook](https://github.com/anthropics/toy-models-of-superposition/blob/562710e079704b84a132b640db134d4cebe22466/toy_models.ipynb).
- **Analytic prototypes:** [Wattenberg notebook, inspected revision](https://github.com/wattenberg/superposition/blob/37ef0d64e31b52219d27ae352991a74abe12a43a/Exploring_Exact_Toy_Models.ipynb). Its variable `s` is an activation probability, despite being called sparsity.
- **Hugging Face:** no model or dataset download is required for the synthetic experiments; no separate official model card verified.
- **Project page / blog:** [Transformer Circuits article](https://transformer-circuits.pub/2022/toy_model/index.html).
- **Article sections:** [definitions](https://transformer-circuits.pub/2022/toy_model/index.html#motivation); [reconstruction experiments](https://transformer-circuits.pub/2022/toy_model/index.html#demonstrating); [phase changes](https://transformer-circuits.pub/2022/toy_model/index.html#phase-change); [geometry](https://transformer-circuits.pub/2022/toy_model/index.html#geometry); [computation](https://transformer-circuits.pub/2022/toy_model/index.html#computation).
- **Talks / videos:** no separate author recording verified.
- **OpenReview / venue page:** the [original Transformer Circuits publication](https://transformer-circuits.pub/2022/toy_model/index.html); not a conference-proceedings claim.
- **Papers-with-Code:** no separate record verified; use the author repository.
- **Figures:** the four local PNGs are the article's original embedded image payloads, decoded without redrawing or changing their contents. Captions identify the relevant article sections.
- **Related / successor papers:** [causal concept geometry](representation_2023_linear-hypothesis-geometry.md); [layerwise transformer geometry](intrinsic-dimension_2023_transformer-representation-geometry.md); [language-model abstraction](intrinsic-dimension_2024_lm-abstraction-phase.md); [Matryoshka representations](representation_2022_matryoshka-learning.md); [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/index.html).

**BibTeX:**

```bibtex
@article{elhage2022toy,
  title = {Toy Models of Superposition},
  author = {Elhage, Nelson and Hume, Tristan and Olsson, Catherine
            and Schiefer, Nicholas and Henighan, Tom and Kravec, Shauna
            and Hatfield-Dodds, Zac and Lasenby, Robert and Drain, Dawn
            and Chen, Carol and Grosse, Roger and McCandlish, Sam
            and Kaplan, Jared and Amodei, Dario and Wattenberg, Martin
            and Olah, Christopher},
  journal = {Transformer Circuits Thread},
  year = {2022},
  url = {https://transformer-circuits.pub/2022/toy_model/index.html},
  eprint = {2209.10652},
  archivePrefix = {arXiv}
}
```
