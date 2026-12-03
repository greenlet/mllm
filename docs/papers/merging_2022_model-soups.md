# Model Soups - Wortsman et al., 2022

> **Paper:** *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*  
> **arXiv:** [2203.05482v3](https://arxiv.org/abs/2203.05482v3), revised 1 July 2022; first posted 10 March 2022.  
> **Venue:** ICML 2022, PMLR 162:23965-23998.  
> **Authors:** Mitchell Wortsman, Gabriel Ilharco, Samir Yitzhak Gadre, Rebecca Roelofs, Raphael Gontijo-Lopes, Ari S. Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon, Simon Kornblith, Ludwig Schmidt.  
> **Affiliations:** University of Washington; Columbia University; Google Research, Brain Team; Meta AI Research; Tel Aviv University.  
> **Sources:** [versioned manuscript](https://arxiv.org/html/2203.05482v3), [conference record](https://proceedings.mlr.press/v162/wortsman22a.html), and [official code snapshot `d5398f1`](https://github.com/mlfoundations/model-soups/tree/d5398f181ea51c5cd9d95ebacc6ea7132bb108ec). Manuscript results and recipes take precedence over later example-code defaults.

## TL;DR

A hyperparameter sweep already produces multiple fine-tuned checkpoints, so instead of discarding all but the validation winner, **average compatible checkpoints into one model**. The central recipe, a *greedy soup*, starts with the best validation model and retains another ingredient only when its inclusion improves the soup on held-out data; the deployed checkpoint has the original architecture, parameter count, and single-model inference cost. It reaches **90.94% ImageNet top-1 with ViT-G/14** (Table 4), with a later **90.98% BASIC-L** result in this manuscript version (Table C.1), but depends on compatible weight-space solutions and does not inherit all of an ensemble's calibration benefits.

## Problem & motivation

### The discarded output of hyperparameter search

The usual fine-tuning workflow trains several models from a pretrained checkpoint, varying learning rate, optimizer settings, augmentation, training duration, and random seed. Validation chooses one model; the remaining training runs become sunk cost. Different settings can nevertheless produce complementary models: one can be stronger on the nominal task while another is more robust under distribution shift.

A conventional ensemble uses those models by running each at inference and combining their outputs. For $k$ equally sized networks, this requires roughly $k$ times the forward computation. Serial execution can reduce peak device memory, but it does not eliminate the extra forward passes or checkpoint storage; parallel execution trades hardware for latency.

Model Soups asks whether **already-paid-for diversity can be consolidated directly in parameter space**. This is different from training a student to imitate an ensemble, as in [knowledge distillation](distill_2015_hinton-kd.md): uniform and greedy souping perform no extra gradient-based network training. It is also different from stochastic weight averaging, which averages checkpoints along one optimization trajectory rather than independently fine-tuned solutions with different hyperparameters.

### Why naive weight averaging is not generally meaningful

Two networks can compute similar functions while using different internal coordinate systems. Hidden-unit permutations, incompatible heads, or separate random initializations make elementwise averaging unreliable. Even checkpoints descended from one initialization can move into regions separated by high loss.

The paper studies a favorable, practically important setting: **large pretrained models fine-tuned from a shared initialization**. Their weights are already aligned, and moderate fine-tuning often leaves several useful solutions in a connected low-error region. Averaging may move toward a better interior point rather than mixing unrelated representations.

That premise is empirical, not a universal theorem. Very large learning rates can produce both poor ingredients and barriers between them. The failure of uniform averaging in the text experiments is particularly important evidence against an unconditional "averaging always helps" interpretation.

### What "no extra cost" does and does not mean

The claim is about **deployment**, relative to selecting one checkpoint from the same sweep. A materialized soup stores one model and executes one forward pass. Creating the sweep is still expensive; reading and averaging its checkpoints is not free; greedy selection adds validation forward passes; and learned soups additionally optimize mixing coefficients.

The paper's inference comparison in Table 2 should therefore not be read as a claim that the entire construction pipeline costs the same as a single fine-tuning run.

## Key idea

### Average parameters, not predictions

Let $\theta_{\mathrm{pre}}\in\mathbb{R}^{d}$ be a shared pretrained parameter vector, $d$ the number of scalar parameters, and $h_i$ the fine-tuning configuration of run $i$. It includes the seed and data-order choices, not just numerical hyperparameters. The sweep produces

$$
\theta_i=\operatorname{FineTune}(\theta_{\mathrm{pre}},h_i),
\qquad i=1,\ldots,k.
$$

For a nonempty selected set $\mathcal{S}\subseteq\{1,\ldots,k\}$, its soup is

$$
\theta_{\mathcal{S}}
=\frac{1}{|\mathcal{S}|}\sum_{i\in\mathcal{S}}\theta_i,
\qquad
z_{\mathrm{soup}}(x)=f(x;\theta_{\mathcal{S}}).
$$

Here $x$ is an input and $f(x;\theta)\in\mathbb{R}^{C}$ is the vector of pre-softmax logits for $C$ classes. Prediction is the class with largest logit. The uniform soup takes every ingredient; a greedy soup selects a subset using validation data.

In contrast, an equally weighted **logit ensemble** computes

$$
z_{\mathrm{ens}}(x)
=\frac{1}{|\mathcal{S}|}
 \sum_{i\in\mathcal{S}}f(x;\theta_i).
$$

In general,

$$
f\left(x;\frac{1}{|\mathcal{S}|}\sum_i\theta_i\right)
\ne
\frac{1}{|\mathcal{S}|}\sum_i f(x;\theta_i).
$$

The sums here range over $\mathcal{S}$. Equality holds for a model affine in the averaged parameters, such as a linear classifier with fixed features, but not for a general multilayer network. The paper's central observation is that these two functions can behave similarly enough in the relevant fine-tuning region to obtain ensemble-like improvements without ensemble inference.

### Shared-base interpretation

Write each fine-tuned model as a pretrained base plus its update:

$$
\Delta_i=\theta_i-\theta_{\mathrm{pre}},
\qquad
\theta_{\mathcal{S}}
=\theta_{\mathrm{pre}}
 +\frac{1}{|\mathcal{S}|}\sum_{i\in\mathcal{S}}\Delta_i.
$$

This identity is a useful implementation interpretation, not a separate algorithm proposed in the paper. More generally, averaging weights and adding averaged updates agree when mixing coefficients sum to one. If they do not, the coefficient on the base changes as well.

### The observed geometry

For two fine-tuning updates, the angle used in Figure 3 is

$$
\cos\phi
=\frac{
(\theta_1-\theta_{\mathrm{pre}})^{\mathsf T}
(\theta_2-\theta_{\mathrm{pre}})
}{
\|\theta_1-\theta_{\mathrm{pre}}\|_2
\|\theta_2-\theta_{\mathrm{pre}}\|_2
}.
$$

It is **not the angle between the raw parameter vectors**. A large common pretrained component would obscure the diversity of the actual updates. The experiments correlate this angle with the interpolation advantage

$$
\operatorname{Acc}\left(\frac{\theta_1+\theta_2}{2}\right)
-\frac{\operatorname{Acc}(\theta_1)+\operatorname{Acc}(\theta_2)}{2}.
$$

$\operatorname{Acc}$ denotes accuracy on the evaluated data; Figure 3 averages accuracy over ImageNet and its five distribution shifts. The angle calculation in Appendix J.1 focuses on the repeated weight tensors that make up most parameters and excludes gain terms that can skew the comparison. More diverse updates can help, but only when their average remains in a useful region: distance or orthogonality alone is not a selection rule.

![Figure 2: training-loss and test-error contours in a plane through one shared initialization and two fine-tuned solutions.](_assets/merging_2022_model-soups/shared-basin-landscapes.svg)

*Original Figure 2.* The axes form an orthonormal basis for the plane spanned by the two fine-tuning updates; the star is the initialization. The first pair differs by seed, and the second uses a smaller learning rate for one endpoint. Low-loss and low-error interiors motivate averaging. Appendix J.1 shows the counterexample with a much larger learning rate, where the path crosses an error barrier.

## How it works

### 1. Establish a compatible ingredient set

For the main same-task experiments, every ingredient has the same architecture and parameter naming/shapes. A vision batch $x$ has shape $B\times3\times H\times W$; the image encoder produces $B\times D$ features, and a $C\times D$ classification matrix plus optional $C$-vector bias produces $B\times C$ logits. $B$ is batch size, $D$ feature width, and $H,W$ image dimensions. All corresponding tensors, including the task head when compatible, contribute to the average.

Before averaging, preserve the semantic correspondence of tensor elements:

- **Backbone and head alignment.** Same shape is necessary but not sufficient. Class indices, preprocessing, feature normalization, vocabulary order where applicable, and head interpretation must match. A reordered label space is not repaired by elementwise averaging.
- **Shared starting point.** The main recipe concerns related fine-tunes, not arbitrary independently pretrained networks. Linear-probe initialization means the classifier is trained with a frozen encoder before end-to-end fine-tuning; zero-shot initialization constructs the classifier from the pretrained text tower.
- **Non-parameter state.** An implementation must handle normalization state and other buffers according to the architecture. Do not blindly average integer counters or assume that a CLIP ViT example defines a universal BatchNorm policy.
- **Tied tensors.** Appendix J.5 explicitly warns about tied embedding and output weights. If an in-place loop visits both aliases of the same storage, it can average that storage twice. Build the result without mutating ingredient tensors and restore the architecture's tying semantics.

The pinned CLIP release loads a `ModelWrapper` with normalized image features and a learned linear classification head. Its `get_model_from_sd` helper infers head dimensions from the state dictionary, converts model parameters to FP32, loads the state, and evaluates on GPU. The text transformer is not part of this image-classification inference path. Preserving that wrapper is part of reproducing its numbers; averaging checkpoint tensors and then changing feature normalization would be a different model.

These are reproduction requirements, not additional methods for aligning unrelated models.

### 2. Uniform soup: average everything once

The simplest recipe computes

$$
\theta_{\mathrm{uniform}}=\frac{1}{k}\sum_{i=1}^{k}\theta_i.
$$

It needs no validation-guided subset search. It is attractive when all ingredients are strong and mutually compatible, as in the paper's favorable ALIGN setting.

For $d$ scalar parameters, streaming all checkpoints costs $O(kd)$ arithmetic and checkpoint I/O but only $O(d)$ working model storage beyond the current ingredient and accumulator. One can sum each checkpoint with weight $1/k$, as the released script does, or maintain a running mean:

$$
m_1=\theta_1,\qquad
m_j=\frac{j-1}{j}m_{j-1}+\frac{1}{j}\theta_j.
$$

$m_j$ is the mean after $j$ ingredients. Use an adequate accumulation dtype, then cast the finalized checkpoint to the desired deployment dtype. Uniform averaging is order-independent mathematically, apart from floating-point roundoff.

The weakness is equally simple: every model receives equal influence, including a badly trained one. A sweep deliberately containing extreme learning rates can therefore damage the uniform soup.

### 3. Greedy soup: validate every proposed addition

Let $V(\theta)$ be accuracy on a fixed held-out validation set. First compute individual validation scores and sort the ingredients by decreasing $V$. Start with the highest-scoring ingredient, so the procedure has a well-defined nonempty initial soup.

With $n=|\mathcal{S}|$ accepted ingredients, propose adding checkpoint $\theta_j$:

$$
\theta_{\mathrm{trial}}
=\frac{n}{n+1}\theta_{\mathcal{S}}
 +\frac{1}{n+1}\theta_j.
$$

The crucial coefficient is the **accepted count**, not the index of the candidate in the sweep. If a candidate is rejected, neither the soup nor $n$ changes. Repeatedly taking a half-and-half average would give unequal weight to accepted ingredients and would not implement this recipe.

The paper and repository differ slightly at the acceptance boundary:

- **Paper Recipe 1:** accept when $V(\theta_{\mathrm{trial}})\ge V(\theta_{\mathcal{S}})$, allowing ties.
- **Pinned `main.py`:** accept only when $V(\theta_{\mathrm{trial}})>V(\theta_{\mathcal{S}})$, rejecting ties.

The surrounding method prose says "improves," while the displayed paper algorithm uses the non-strict inequality. The pseudocode below follows the paper; change the marked comparison to strict `>` to follow the release. Explicit initialization also avoids the paper recipe's formal reference to averaging an empty ingredient set on its first iteration.

```text
Input: compatible checkpoints theta[1..k], fixed validation set
scores = validation_accuracy(theta[i]) for each i
order = sort indices by scores, descending; use a fixed tie order
soup = independent_copy(theta[order[0]])
accepted = [order[0]]
best_score = scores[order[0]]

for j in order[1:]:
    n = length(accepted)
    trial = (n / (n + 1)) * soup + (1 / (n + 1)) * theta[j]
    score = validation_accuracy(trial)
    if score >= best_score:          # use > for the released main.py
        soup = trial
        accepted.append(j)
        best_score = score

return soup, accepted
```

Each ingredient is considered once in this central variant. A rejected model is not retried later, and the method does not optimize the entire subset jointly. Sorting and candidate order matter; random order is an ablation, not the default.

The validation score cannot decrease during accepted updates, so the final score on that **same validation set** is no worse than the initial winner. This is not a guarantee of higher test accuracy, statistical significance, optimal ingredient selection, or resistance to validation overfitting.

Construction requires the individual validation evaluations plus up to $k-1$ trial evaluations. Ingredients can be streamed, with only the current soup, trial, and candidate in memory. Inference still uses only the finalized model.

```mermaid
flowchart TD
    P["Shared pretrained checkpoint"] --> H["Compatible task-head initialization"]
    H --> A["Fine-tune with configuration 1"]
    H --> B["Fine-tune with configuration 2"]
    H --> C["Fine-tune with configuration k"]
    A --> V["Score on held-out validation data"]
    B --> V
    C --> V
    V --> S["Sort ingredients; start with best"]
    S --> T["Trial mean using accepted count n"]
    T --> Q{"Validation score improves?<br/>Paper also accepts ties"}
    Q -->|Yes| K["Keep trial; increment n"]
    Q -->|No| R["Keep previous soup and n"]
    K --> N{"More ingredients?"}
    R --> N
    N -->|Yes| T
    N -->|No| F["Save one averaged checkpoint"]
    F --> I["One-model inference"]
```

*Self-authored data flow.* Validation decisions happen while constructing the checkpoint, not at inference. The test set and distribution-shift evaluations do not feed the main greedy selection loop.

### 4. Learned soup: optimize coefficients, not ingredient weights

Appendix I relaxes equal weighting. For validation examples $\{(x_j,y_j)\}_{j=1}^{N}$, it learns mixing coefficients $\alpha$ and a logit scale $\beta$:

$$
\min_{\alpha,\beta}
\sum_{j=1}^{N}
\ell\left(
 \beta f\left(x_j;\sum_{i=1}^{k}\alpha_i\theta_i\right),
 y_j
\right).
$$

$N$ is the number of held-out examples, $y_j$ a class label, and $\ell$ cross-entropy. Ingredient checkpoints are fixed; gradients optimize the small set of mixing variables and the scale. In practice the coefficients are parameterized by unconstrained real logits $a_i$:

$$
\alpha_i=\frac{\exp(a_i)}{\sum_{r=1}^{k}\exp(a_r)},
\qquad
\alpha_i>0,\quad\sum_i\alpha_i=1.
$$

Equal initial $a_i$ yield a uniform soup. The convex-combination constraint empirically works better than unconstrained coefficients. It still does not ensure every mixture is accurate.

The *by-layer* variant learns a separate vector for each group $\lambda$:

$$
\theta_{\lambda}^{*}
=\sum_{i=1}^{k}\alpha_{\lambda i}\theta_{i,\lambda},
\qquad
\alpha_{\lambda i}
=\frac{\exp(a_{\lambda i})}
       {\sum_{r=1}^{k}\exp(a_{\lambda r})}.
$$

$\theta_{i,\lambda}$ is ingredient $i$'s tensor group for layer $\lambda$. The example implementation actually assigns a mixing vector to each parameter-tensor position, so "by layer" should not be assumed to mean one shared coefficient vector per entire Transformer block.

$\beta$ multiplies logits and therefore acts as an **inverse temperature**: conventional positive temperature is $T=1/\beta$. A positive scalar does not change the predicted class, but changes probabilities and the optimization objective. The appendix writes an unconstrained real $\beta$, and the supplied example uses a directly learned scalar initialized to one; positivity is not enforced there. Do not infer an unconditional argmax-invariance guarantee for an arbitrarily signed learned scalar.

Once coefficients are fixed, materialize the parameter mixture and retain the logit scale in the inference wrapper, or fold it into a compatible affine output head. There is no need to evaluate all ingredients at inference.

**Cost and manuscript/code distinction.** All ingredient states must be available simultaneously in the supplied learned-soup implementation. It combines parameters on CPU and copies the mixed tensors to GPU for each batch, which is much more demanding than greedy souping. Appendix I describes AdamW, constant learning rate **0.1**, and **three epochs** over held-out data. Although its introductory prose mentions a single pass, its explicit optimization recipe is three epochs; neither should be silently replaced with the example code's **five epochs at 0.05**. The `learned_bylayer.py` header reports a **490 GB RAM / 40 GB GPU** machine and warns that this path is less tested; these are example-development resources, not minimum requirements or the cost of the main greedy method.

Appendix I also notes that sampling ingredients with replacement in greedy construction could produce nonuniform weights. That is an alternative, not what the main one-pass subset recipe does.

### 5. Why soups can resemble ensembles: exact identity, then approximation

Section 4 and Appendix K analyze a two-model soup. To avoid confusing an endpoint with the common pretrained initialization, call the two fine-tuned endpoints $\theta_a,\theta_b$; these correspond to $\theta_0,\theta_1$ in the paper's analysis.

Define

$$
\begin{aligned}
\delta&=\theta_b-\theta_a,\\
\theta_t&=\theta_a+t\delta,\qquad t\in[0,1],\\
g(t,x)&=f(x;\theta_t),\\
g_{\alpha}^{\mathrm{ens}}(x)
  &=(1-\alpha)g(0,x)+\alpha g(1,x),\\
g_{\alpha}^{\mathrm{soup}}(x)&=g(\alpha,x).
\end{aligned}
$$

$\alpha$ is the interpolation weight, distinct from the learned vector of coefficients above. Derivatives below are along this one-dimensional parameter path.

**Exact logit-gap identity.** When the logits are sufficiently differentiable along the path, Appendix K.2 gives

$$
g_{\alpha}^{\mathrm{ens}}(x)-g(\alpha,x)
=\int_0^1 w_\alpha(t)\,g''(t,x)\,\mathrm{d}t,
$$

where

$$
w_\alpha(t)=
\begin{cases}
(1-\alpha)t,&0\le t\le\alpha,\\
\alpha(1-t),&\alpha<t\le1,
\end{cases}
\qquad
\int_0^1w_\alpha(t)\,\mathrm{d}t
=c_\alpha=\frac{\alpha(1-\alpha)}{2}.
$$

The vector $g''(t,x)$ has class-$c$ entry
$\delta^{\mathsf T}\nabla_\theta^2 f_c(x;\theta_t)\delta$.
Thus affine-in-parameters logits have zero gap. Small directional curvature yields a small gap; shared initialization by itself does not establish that curvature condition.

If directional logit curvature varies slowly over the path, replace it by its value at $\alpha$:

$$
g_{\alpha}^{\mathrm{ens}}(x)-g(\alpha,x)
\approx c_\alpha g''(\alpha,x).
$$

This is exact for logits quadratic in $t$, but turning a logit-gap statement into a loss-gap statement introduces further approximations.

**Cross-entropy geometry.** For logits $z\in\mathbb{R}^{C}$ and class $y$,

$$
\ell(z,y)
=\log\sum_{c=1}^{C}\exp(z_c)-z_y,
\qquad
p_c(z)=\frac{\exp(z_c)}{\sum_r\exp(z_r)}.
$$

If $e_y$ is the one-hot label vector,

$$
\nabla_z\ell=p-e_y,\qquad
\nabla_z^2\ell=\operatorname{diag}(p)-pp^{\mathsf T}.
$$

For any class-indexed vector $v$,

$$
v^{\mathsf T}\nabla_z^2\ell\,v
=\operatorname{Var}_{Y\sim p}[v_Y].
$$

$Y$ here is a **model-predicted class sampled from softmax**, not the true label. The variance measures how much the vector varies across classes that the model assigns probability to.

Let

$$
\mathcal{L}^{\mathrm{soup}}_\alpha
=\mathbb{E}_{x,y}\ell(\beta g(\alpha,x),y),
\qquad
\mathcal{L}^{\mathrm{ens}}_\alpha
=\mathbb{E}_{x,y}\ell(\beta g_\alpha^{\mathrm{ens}}(x),y).
$$

Here the scalar $\beta$ is a fixed logit scale while taking derivatives with respect to $\alpha$. The pathwise chain rule is

$$
\frac{\mathrm{d}^2}{\mathrm{d}\alpha^2}
\ell(\beta g(\alpha,x),y)
=\beta^2
 \operatorname{Var}_{Y\sim p(\beta g(\alpha,x))}
 [g'_Y(\alpha,x)]
 +\beta(p-e_y)^{\mathsf T}g''(\alpha,x).
$$

A first-order loss expansion in the soup/ensemble logit gap, followed by the approximately linear-logit substitution
$g'(\alpha,x)\approx\Delta f(x)=f(x;\theta_b)-f(x;\theta_a)$,
gives the central approximation, Equation 1:

$$
\boxed{
\mathcal{L}^{\mathrm{soup}}_\alpha
-\mathcal{L}^{\mathrm{ens}}_\alpha
\approx
c_\alpha\left[
-\frac{\mathrm{d}^2}{\mathrm{d}\alpha^2}
 \mathcal{L}^{\mathrm{soup}}_\alpha
+\beta^2\mathbb{E}_{x}
 \operatorname{Var}_{Y\sim p(\beta g(\alpha,x))}
 [\Delta f_Y(x)]
\right].
}
$$

This separates two effects:

1. **Positive loss curvature favors the soup.** The negative second-derivative term can make the soup loss smaller. In a sufficiently flat region its magnitude is small, helping explain similar losses rather than guaranteeing a large improvement.
2. **Predictive variation favors the ensemble.** The variance term is nonnegative. It becomes small if endpoint logits are similar, or if the soup's softmax is concentrated near one class. A class-independent logit difference also has zero variance because common shifts do not change softmax.

These terms are coupled, not independent knobs. With exactly affine logits, the variance term equals the corresponding loss curvature and the gap vanishes; it would be incorrect to retain only the variance term and predict a nonzero ensemble advantage.

The derivation assumes a small enough logit gap for the loss expansion, slowly varying directional curvature for the integral approximation, and near-linearity for replacing the local logit derivative with the endpoint difference. It is **not a bound on classification error**. Convex loss or error along a path does not even guarantee an interior optimum better than both endpoints.

**How the paper checks it.** Appendix K.4 uses 21 endpoint pairs, interpolation weights from **0 to 1 in steps of 0.1**, and ImageNet plus the five shift datasets. Pairs vary learning rate, augmentation, and seed, and include the initialization. The calibrated approximation tracks loss and error differences much better after excluding models with learning rate $10^{-4}$, which are farther away and often unsuitable for greedy soup.

![Figure K.1, calibrated top row: empirical comparison of the analytical soup/ensemble approximation with measured loss and error differences.](_assets/merging_2022_model-soups/soup-ensemble-theory.svg)

*Original calibrated row of Figure K.1.* The full paper also includes an uncalibrated row, which is not the asset reproduced here. At this manuscript version the surrounding prose/caption and the embedded graphic label the two axes in opposite order: the graphic places measured differences horizontally and approximation-predicted differences vertically. The correlation is the substantive result; excluding high learning rates tightens it. Positive soup-minus-ensemble loss or error means the ensemble is better.

For this explanatory analysis the authors choose $\beta$ separately for each pair, interpolation weight, and evaluated dataset by minimizing soup cross-entropy **on that dataset**. That is a diagnostic calibration protocol, not the held-out-only model-selection procedure used for the main benchmark tables, and should not be copied as a test-set tuning practice.

## Training / data

### Shared objective and split discipline

The main vision ingredients are end-to-end fine-tuned with supervised cross-entropy, except where the large-model sweep explicitly considers binary cross-entropy. For a target distribution $q_{jc}$ on class $c$ of example $j$, the softmax objective is

$$
\mathcal{L}_{\mathrm{CE}}(\theta)
=-\frac{1}{B}\sum_{j=1}^{B}\sum_{c=1}^{C}
q_{jc}\log p_c(f(x_j;\theta)).
$$

Ordinary labels use a one-hot $q$; label smoothing replaces it with a softened target, and mixup/CutMix combine targets according to their mixing proportions. For independent sigmoid outputs, the binary objective is

$$
\mathcal{L}_{\mathrm{BCE}}(\theta)
=-\frac{1}{B}\sum_{j,c}
\left[
q_{jc}\log\sigma(z_{jc})
+(1-q_{jc})\log(1-\sigma(z_{jc}))
\right],
$$

where $z_{jc}=f_c(x_j;\theta)$ and $\sigma$ is sigmoid. The class-sum reduction may be normalized differently in a library; it must be paired with the corresponding training recipe rather than assumed to be interchangeable with softmax CE.

For ImageNet, the paper withholds **2% of the training set** for ingredient selection and coefficient learning (Appendix J.2). The official validation set serves as the benchmark test set. In the release, `ImageNet98p` and `ImageNet2p` read complementary partitions from `imagenet_98_idxs.npy`; matching this saved split and class/image ordering matters. The saved results use 26,000 held-out images, but the general manuscript description is approximately 2%.

The five natural shifts are **ImageNet-V2, ImageNet-R, ImageNet-Sketch, ObjectNet, and ImageNet-A**. "Average shifts" is the unweighted mean of the five dataset accuracies, not accuracy after pooling their examples. Each dataset's class subset and evaluation protocol must be respected; the release uses dataset-specific label/logit projections and ObjectNet's specialized evaluation.

Selection on the ImageNet holdout does not use shift labels. Test-set-oracle rows in Tables 4 and C.1 are explicitly privileged comparisons, not deployable selection recipes.

### CLIP ViT-B/32: the main random sweep

Per Section 3.3.1 and Appendix J.2.1, the headline CLIP experiment uses **72** end-to-end fine-tuned models, initialized from a linear probe unless otherwise noted. Defaults, where a sweep does not override them, are **AdamW**, cosine-annealed learning rate, **10 epochs**, **batch 512**, and **224 x 224** images.

The actual random search varies the following, rather than holding all defaults fixed:

| Choice | Random-search rule, per Appendix J.2.1 |
|---|---|
| Learning rate | $10^{-\lambda_1}$ with $\lambda_1$ uniform on $[4,6]$, i.e. log-uniform from $10^{-6}$ to $10^{-4}$. |
| Weight decay | $10^{-\lambda_2}$ with $\lambda_2$ uniform on $[0.2,4]$. |
| Label smoothing | Zero with probability $1/2$; otherwise uniform on $[0,0.25]$. |
| Epochs | Randomly between 4 and 16, overriding the 10-epoch default. |
| Mixup | Off with probability $1/2$; otherwise strength uniform on $[0,0.9]$. |
| Augmentation | Minimal with probability $1/3$; otherwise RandAugment with magnitude $M$ between 0 and 20 and count $N$ between 0 and 2. |

The manuscript gives these ranges but does not specify every endpoint/discrete-sampling convention. Exact release reproduction can use its checkpoint artifacts instead of inventing missing RNG details.

Minimal augmentation crops **90%-100%** of image area; medium uses the then-current `timm` default; strong is RandAugment with **$N=2,M=15$**. A reference to a historical library default is not an immutable modern configuration.

The standard grid uses learning rates
$\{3\cdot10^{-5},2\cdot10^{-5},10^{-5},3\cdot10^{-6}\}$,
three augmentation strengths, mixup off or strength 0.5, and two seeds. The extreme grid extends learning rates to
$\{3\cdot10^{-4},10^{-4},3\cdot10^{-5},2\cdot10^{-5},10^{-5},3\cdot10^{-6},10^{-6},10^{-7}\}$
and includes the initialization as a candidate. These stress tests expose uniform soup's sensitivity to poor ingredients.

Figure 2's landscape visualization is a separate **10-epoch, minimal-augmentation** experiment. It compares a $3\cdot10^{-5}$ run with either a different seed at the same rate or a $3\cdot10^{-6}$ run. The appendix's high-rate counterexample uses a rate ten times larger instead.

### ALIGN EfficientNet-L2

Appendix J.2.2 uses **AdamW, weight decay 0.1, 25 epochs**, and training resolution **289 x 289**, starting from a linear probe trained without augmentation.

Five runs use standard Inception-style crops and learning rates
$\{10^{-6},2\cdot10^{-6},5\cdot10^{-6},10^{-5},2\cdot10^{-5}\}$.
At rate $5\cdot10^{-6}$, additional runs complete combinations of:

- Inception crops with **5%-100%** area and aspect ratio **0.75-1.33**, or mild crops with **90%-100%** area and aspect ratio **0.95-1.05**.
- RandAugment off or **$N=2,M=15$**.
- Mixup off or **0.5**.

This yields **12 fine-tuned models** in total. The soup candidate pool additionally includes the linear-probe initialization. Evaluation uses **360 x 360** square center crops; comparison with ALIGN results evaluated at a higher resolution must keep that difference visible. Both the main CLIP and ALIGN greedy recipes select **five ingredients** (Section 3.3.1).

### ViT-G/14 pretrained on JFT-3B

Section 3.3.2 and Appendix J.2.3 use **58** fine-tuned runs and select **14** ingredients. Backbones share the JFT-3B initialization, while initial linear probes may have been trained at **224 x 224** or **518 x 518**.

The sweep uses **Adafactor**, **batch 512**, **10,000 or 20,000 steps** (approximately four or eight epochs), learning rate **$3\cdot10^{-5}$ or $5\cdot10^{-5}$**, constant or cosine decay, and softmax or binary cross-entropy. Binary-CE runs use a matching binary-CE linear probe. Minimum crop area ranges over **5%, 70%, 90%, 100%**, with optional RandAugment, mixup, and CutMix. Four runs use sharpness-aware minimization (SAM), including synchronized and unsynchronized perturbation variants.

Training is at **518 x 518**. Evaluation resizes the full image to **550 x 550**, without preserving aspect ratio, and takes a **518 x 518** center crop. Changing that preprocessing changes the reported benchmark.

Each run maintains weight EMAs with decay **0.999** and **0.9999999**. The best individual model usually favors high EMA, while soups and ensembles favor low EMA. The paper reports the best single-model numbers from either EMA but performs greedy soup/ensemble construction on low-EMA checkpoints. Every **1,000 steps**, each EMA is evaluated on held-out data to select its checkpoint.

The validation-selected best individual uses a 224-resolution probe, rate $3\cdot10^{-5}$, constant schedule, softmax CE, minimum crop 90%, and CutMix strength 0.2. The official-test-best ingredient instead uses a 518-resolution probe and SAM. These are different selection criteria, explaining why Table 1's sweep headline and Table 4's held-out-selected row do not have the same baseline number.

### BASIC-L: the version-3 high-accuracy extension

Appendix C adds **20** BASIC-L runs: two rates, **$10^{-5}$ and $2\cdot10^{-5}$**, crossed with ten augmentation settings. Fine-tuning uses a zero-shot head, **Adafactor**, **eight epochs**, **batch 64**, and **500 x 500** images. The smaller batch reflects memory constraints.

The augmentation family covers random crops/flips, mixup or CutMix with strength **0.2 or 0.4**, several AutoAugment settings with `(num_layers, magnitude)` in
`{(2,10), (2,15), (2,20), (2,25), (3,10)}`, and runs without those additions using minimum crop areas of **5% or 90%**. The appendix describes the 20-run pool but does not enumerate every realized configuration as a machine-readable grid; do not generate a full Cartesian product of every phrase in that description.

To compensate for the batch-size difference, EMA factors become
$0.999^{1/8}$ and $0.9999999^{1/8}$. Checkpoint validation occurs every **5,000 steps**. Full-image resizing to **500 x 500** is also used for evaluation.

### Text classification: prompt-compatible fine-tuning

The paper tests BERT-base/large and T5-small/base/large on **MRPC, RTE, CoLA, and SST-2**. Each model/task combination gets **32 runs** varying seed, learning rate log-uniform on **$[10^{-6},10^{-3}]$**, batch size from **$\{8,16,32,64\}$**, and epochs from **$\{2,3,5\}$**.

Per Appendix J.5, training uses **Adam**, $\beta_1=0.9,\beta_2=0.999,\epsilon=10^{-8}$, **gradient clipping 1.0**, **no weight decay**, a linear decay to zero, and **maximum length 128 tokens**. Checkpoints are evaluated at the end, without early stopping; BERT uses uncased pretrained weights.

No newly initialized classifier is added. Instead, BERT treats classification as predicting a label string at masked positions; T5 generates the appropriate answer string. The input supplies named choices such as `"A) positive B) negative"`, and evaluation selects the option with highest model probability. This keeps fine-tuning compatible with the pretrained prediction interface.

For interpretation, MRPC reports the average of accuracy and F1, RTE/SST-2 report accuracy, and CoLA reports Matthews correlation. The numerical table scales these metrics by 100. They are not four interchangeable accuracy columns.

Section 3.3.3 reports GLUE **validation-set** metrics, not hidden-test results. Unlike the explicitly disjoint ImageNet selection/test protocol, the text experiment does not establish a separate untouched test set for these reported numbers. Treat the results as preliminary validation evidence, not a clean estimate of a large-scale language-model merging deployment.

### Other settings and compute accounting

Appendix G applies the random-search approach to CLIP ViT-L/14 on **WILDS-FMoW and WILDS-iWildCam**, reducing the default batch to **128** for the larger backbone, and also examines CIFAR-10/CIFAR-10.1 and ImageNet-22k-pretrained ViT-B/32. The figures show that gains are not confined to ImageNet fine-tuning, while gains with smaller pretraining are less pronounced.

Appendix E forms cross-dataset backbone soups from models trained on ImageNet, CIFAR-10, DTD, Food-101, SUN397, and Stanford Cars. Because class spaces differ, it **freezes the task-specific zero-shot head during fine-tuning and excludes that head from averaging**. Each backbone is fine-tuned with CLIP ViT-B/32, learning rate **$3\cdot10^{-5}$**, **10 epochs**, **batch 512**, and minimal augmentation (Appendix J.3). Evaluation attaches a new zero-shot CIFAR-100 head from the text tower. This controlled exception does not justify averaging unrelated task heads.

The paper does not give a single total GPU-hour figure for all sweeps. Reproduction should budget the ingredient runs separately from:

1. Checkpoint I/O and parameter averaging.
2. Individual validation and greedy trial forward passes.
3. Optional learned-coefficient optimization.
4. Final benchmark evaluation.

The official repository supplies 72 CLIP checkpoints and saved JSONL evaluations. Its minimal `finetune.py`/`zeroshot.py` examples explicitly omit RandAugment, mixup, and LP-FT, so running those defaults alone is not a reproduction of the full random sweep.

## Results

### Main CLIP sweep: strong greedy accuracy, different robustness trade-offs

The following values are from **Table 3**, using CLIP ViT-B/32 and the 72-model random sweep. The first row is the individual with highest ImageNet benchmark accuracy; it is not defined as the same object as the held-out-validation winner. Shift values average the five datasets named above.

| Method | ImageNet top-1 (%) | Average shifts (%) |
|---|---:|---:|
| Best individual model | 80.38 | 47.83 |
| Second-best individual model | 79.89 | 43.87 |
| Uniform soup | 79.97 | 51.45 |
| Greedy soup | 81.03 | 50.75 |
| Greedy soup, random order | 80.79 (0.05) | 51.30 (0.16) |
| Learned soup | 80.89 | 51.07 |
| Learned soup, by layer | 81.37 | 50.87 |
| Logit ensemble | 81.19 | 50.77 |
| Greedy logit ensemble | 81.90 | 49.44 |

*Source: Table 3. Parenthetical values in the random-order row are the table's reported variation over three random orders; the caption does not define them as confidence intervals.*

**Manuscript versus saved release outputs.** The pinned repository's JSONL files reproduce the rounded uniform/greedy ImageNet scores, **79.97 / 81.03**, but recomputing the unweighted five-shift means from those files gives **51.58 / 50.86**, respectively, rather than Table 3's **51.45 / 50.75**. These are source differences, not rounding of the same aggregates. The table above deliberately reports the manuscript; the release numbers are useful for checking that particular saved evaluation, not a byte-for-byte reproduction of every paper result. The inspected sources do not establish the cause of the discrepancy.

The default greedy soup improves ImageNet accuracy by **0.65 percentage points** over the best individual, often rounded to 0.7 in the main text. It improves average shift accuracy by **2.92 points** relative to that same ingredient. These gains are derived from Table 3, not separate experiments.

There is no uniform dominance: the uniform soup is worse in-distribution but stronger on average shifts than the greedy soup. The by-layer learned soup has the highest single-checkpoint ImageNet number in this table, while the greedy logit ensemble scores higher still at ensemble inference cost.

![Figure 1: ImageNet accuracy versus average accuracy on five shifts for the CLIP random hyperparameter sweep and its soups.](_assets/merging_2022_model-soups/accuracy-robustness-soups.svg)

*Original Figure 1.* Green points are ingredients; the gray point is the initialization; the blue uniform soup and purple greedy soup extend the accuracy/robustness frontier in different directions. This is a joint view of two metrics, not evidence that greedy selection directly optimized shift performance.

Section 3.3.1 reports an approximately **0.5-point** improvement over ALIGN's best sweep model, with the greedy soup selecting five ingredients. Appendix B.1's sweep-size curves show the benefit at many candidate-pool sizes; they do not prove improvement for every possible pool or ordering. Figure 4 also finds that pairwise soup and ensemble performance are correlated, with ensembles often slightly better on ImageNet and soups sometimes better on shifts.

### ViT-G/14: distinguish validation selection from the oracle

Table 4 provides the detailed ViT-G comparison:

| Method | ImageNet | ReaL | Multilabel | IN-V2 | IN-R | Sketch | ObjectNet | IN-A | Avg shifts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pretrained ViT-G, reevaluated | 90.47 | 90.86 | 96.89 | 83.39 | 94.38 | 72.37 | 71.16 | 89.00 | 82.06 |
| Best on held-out validation | 90.72 | 91.04 | 96.94 | 83.76 | 95.04 | 73.16 | 78.20 | 91.75 | 84.38 |
| Best on each test set, oracle | 90.78 | 91.78 | 97.29 | 84.31 | 95.04 | 73.73 | 79.03 | 92.16 | 84.68 |
| Greedy ensemble | 90.93 | 91.29 | 97.23 | 84.14 | 94.85 | 73.07 | 77.87 | 91.69 | 84.33 |
| Greedy soup | 90.94 | 91.20 | 97.17 | 84.22 | 95.46 | 74.23 | 78.52 | 92.67 | 85.02 |

*Source: Table 4; all values are percentages. ReaL and Multilabel are alternate label-set evaluations, not additional terms in "Avg shifts."*

The oracle row selects a different best ingredient for each test dataset where necessary. Its average-shifts entry is the best average shift score attained by an individual model, not the mean of the independently maximized shift cells. It is therefore not a single deployable model achieving every value in that row.

Relative to the correctly validation-selected single model, the soup improves ImageNet by **0.22 points** and average shifts by **0.64 points** (derived from Table 4). The paper reports significant improvement on all listed datasets except ObjectNet under its exact McNemar/permutation testing at significance level **0.05**. The soup is not significantly better than the oracle everywhere: ReaL and ObjectNet each have a superior individual ingredient, and the winning ingredient differs.

The **90.94%** headline exceeded the then-cited **90.88% CoAtNet-7** result while requiring **25% fewer inference FLOPs**, per the introduction/Table 1 discussion. This is a historical cross-architecture comparison, not a present-day state-of-the-art claim or a 25% speedup caused by averaging. A soup has the inference architecture of its ingredients.

### BASIC-L: the later update matters

Appendix C reports a further high-accuracy experiment that is absent from the original abstract headline:

| BASIC-L method | ImageNet | ReaL | Multilabel | IN-V2 | IN-R | Sketch | ObjectNet | IN-A | Avg shifts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Best on held-out validation | 90.83 | 90.84 | 98.16 | 84.42 | 95.50 | 76.98 | 78.09 | 93.13 | 85.63 |
| Greedy ensemble | 91.02 | 91.11 | 98.46 | 84.65 | 95.79 | 76.63 | 79.91 | 94.05 | 86.20 |
| Greedy soup | 90.98 | 91.03 | 98.37 | 84.63 | 96.10 | 77.18 | 79.94 | 94.17 | 86.40 |
| Best on each test set, oracle | 90.87 | 91.24 | 98.41 | 84.84 | 95.89 | 77.30 | 80.94 | 94.47 | 86.54 |

*Source: Table C.1, with the same average/oracle conventions as Table 4.*

The soup gains **0.15 ImageNet points** and **0.77 average-shift points** over the held-out-selected ingredient (derived from Table C.1). It is not the ImageNet leader among these methods: the greedy ensemble has **91.02%**.

Table C.1 lists the later CoCa fine-tuned result as **91.0%**, available only to one decimal place. BASIC-L soup's **90.98% rounds to 91.0%**; it is reasonable to describe this as matching to the reported precision, not as establishing a statistically meaningful tie or a higher exact score than CoCa. Oracle selection can also outperform the soup on individual shifts, reinforcing the need to distinguish legitimate validation selection from test tuning.

### Text: modest greedy gains and severe uniform failures

Table J.1 expands the preliminary text results. CoLA is Matthews correlation times 100; MRPC is average accuracy/F1 times 100.

| Model | Method | MRPC | RTE | CoLA | SST-2 |
|---|---|---:|---:|---:|---:|
| BERT-base | Best individual | 88.3 | 61.0 | 59.1 | 92.5 |
| BERT-base | Uniform soup | 76.0 | 52.7 | 0.0 | 89.9 |
| BERT-base | Greedy soup | 88.3 | 61.7 | 59.1 | 93.0 |
| BERT-large | Best individual | 88.8 | 56.7 | 63.1 | 92.2 |
| BERT-large | Uniform soup | 15.8 | 52.7 | 1.90 | 50.8 |
| BERT-large | Greedy soup | 88.8 | 56.7 | 63.1 | 92.3 |
| T5-small | Best individual | 89.7 | 70.0 | 42.2 | 91.7 |
| T5-small | Uniform soup | 82.7 | 61.7 | 10.4 | 91.1 |
| T5-small | Greedy soup | 89.7 | 70.0 | 43.0 | 91.7 |
| T5-base | Best individual | 91.8 | 78.3 | 58.8 | 94.6 |
| T5-base | Uniform soup | 86.4 | 71.8 | 12.3 | 94.6 |
| T5-base | Greedy soup | 92.4 | 79.1 | 60.2 | 94.7 |
| T5-large | Best individual | 93.4 | 82.7 | 61.7 | 96.3 |
| T5-large | Uniform soup | 74.8 | 50.2 | 0.00 | 96.0 |
| T5-large | Greedy soup | 93.4 | 84.8 | 62.7 | 96.3 |

*Source: Table J.1; these are reported GLUE validation metrics, not hidden-test scores.*

Greedy soup improves **10 of 20** model/task combinations and matches the rounded best individual in the others (Appendix J.5). It is not evidence that every ingredient mixture improves language models. Uniform soup can collapse, for example BERT-large MRPC from **88.8 to 15.8**, under the broad sweep.

The main Table 5 has an arithmetic typo: T5-base CoLA is printed as **60.2 (+0.4)** against **58.8**. The raw values, also present in Table J.1, imply **+1.4 points**, not +0.4. The table above preserves the raw results without propagating that erroneous delta.

### Additional baselines: not merely more epochs or mixed augmentations

Appendix L compares three ingredients trained with minimal, medium, and strong augmentation. The following is one controlled learning-rate setting, not the 72-model headline sweep:

| Method, learning rate $3\cdot10^{-5}$ | ImageNet (%) | Avg shifts (%) |
|---|---:|---:|
| Individual, strong augmentation | 79.08 | 43.75 |
| Individual, stochastic augmentation | 78.94 | 45.04 |
| Individual, stochastic augmentation, 3x epochs | 78.38 | 42.18 |
| Distillation from ensemble, no augmentation | 78.59 | 43.45 |
| Distillation from ensemble, stochastic augmentation | 79.79 | 45.63 |
| Soup of minimal/medium/strong ingredients | 80.24 | 47.97 |
| Logit ensemble of the same ingredients | 80.19 | 46.33 |

*Source: Table L.1. Distillation with augmentation evaluates each teacher on newly augmented inputs, so its consolidation cost includes teacher forward passes as well as student training.*

At learning rate **$10^{-5}$**, the corresponding soup scores **80.08 / 49.75**, while the same-ingredient ensemble scores **80.17 / 49.36** and augmented distillation **79.88 / 47.49** (Table L.1). Thus the soup does not always beat an ensemble in-distribution.

Table L.2's fix-augmentation baseline uses strong augmentation except in the final, minimally augmented epoch. At learning rate **$3\cdot10^{-5}$**, that model scores **79.43 / 45.46**, versus **80.24 / 47.97** for the three-augmentation soup and **80.41 / 48.14** when fix-augmentation is also added as an ingredient. Mixing training augmentations is therefore not identical to averaging the resulting solutions.

SAM is complementary as well:

| Method | ImageNet (%) | Avg shifts (%) |
|---|---:|---:|
| Vanilla fine-tuning, seed 0 | 79.32 | 45.09 |
| Vanilla fine-tuning, seed 1 | 79.16 | 45.12 |
| SAM, seed 0 | 79.61 | 43.78 |
| SAM, seed 1 | 79.59 | 43.79 |
| Soup of two vanilla seeds | 79.78 | 46.46 |
| Soup of two SAM seeds | 79.85 | 44.44 |
| Soup of vanilla and SAM, seed 0 | 80.04 | 45.38 |

*Source: Table L.3. SAM improves nominal accuracy in this comparison but not average shifts; the mixed soup has the highest nominal score here without dominating shift performance.*

Figures L.1-L.2 show additional gains on top of within-trajectory EMA/SWA. This separates *which checkpoints are combined*: the ingredients may themselves be trajectory averages, and the soup then averages across fine-tuning configurations.

### Transfer, robustness, and calibration are different claims

**Cross-dataset transfer.** Appendix E's backbone soup, including the original zero-shot model and the six task-fine-tuned backbones, improves zero-shot CIFAR-100 accuracy by **6.4 percentage points** over CLIP. No labeled CIFAR-100 training data is used. Ingredient choice matters, and the target task gets a compatible new zero-shot head rather than an average of incompatible source heads.

**Robust fine-tuning.** Appendix D compares with WiSE-FT, which interpolates a fine-tuned model back toward its initialization. The soups can lie beyond individual models' accuracy/robustness interpolation curves; applying that interpolation to a soup can improve shifts further. These mechanisms are complementary, not synonymous.

**Additional tasks.** Appendix G finds qualitatively similar benefits for WILDS image classification and CIFAR transfer. An ImageNet-22k-pretrained backbone benefits less than the CLIP counterpart. Figure G.4 separately tests up to five seeds of the best hyperparameter configuration and finds CLIP more amenable to both souping and ensembling than the ImageNet-22k-pretrained model. These figure-based findings should not be converted into invented tabular scores.

**Calibration.** Section 5 and Figure B.2 deliberately hold hyperparameters fixed and vary only the seed across **20 models**. Uniform soups improve accuracy but do not show ensembles' corresponding calibration gains.

![Figure B.2: accuracy improves with more seed variants, but uncalibrated soup expected calibration error does not improve in the same way as an ensemble.](_assets/merging_2022_model-soups/accuracy-versus-calibration.svg)

*Original Figure B.2.* Left panels show nominal/shift accuracy; right panels show expected calibration error using equal-mass bins. Temperature-calibrated variants have much lower ECE, but the uncalibrated soup does not inherit that property merely by averaging weights. Accuracy and confidence quality must be evaluated separately.

## Limitations & follow-ups

### What the paper establishes, and what remains conditional

1. **Parameter compatibility is a real requirement.** Matching architecture, coordinate system, and output semantics are prerequisites, not optional metadata. This work does not provide permutation matching, vocabulary alignment, or a method for combining different architectures.

2. **A shared initialization is helpful, not sufficient.** High learning rates can leave the relevant basin. Uniform soup's collapse in several NLP settings is an observed failure, not a corner case to omit. Greedy validation screens many bad additions but cannot guarantee globally good mixtures.

3. **Greedy monotonicity is only on the selection set.** Repeated validation decisions can overfit that set. An unchanged or improved holdout score does not guarantee improvement on unseen data; accepting ties can alter later decisions without improving the current score. Record the comparator, order, split, and final ingredient list.

4. **No exhaustive subset or weight optimization is performed.** One-pass greedy selection is order-dependent and can miss combinations that help jointly but not sequentially. Learned coefficients address a different search space but are more resource intensive and can overfit the same held-out data.

5. **Inference savings do not erase sweep cost.** The most favorable use case already has multiple related checkpoints from tuning. Training a large new sweep solely to create a soup must be justified against other uses of the same compute budget.

6. **Calibration is not an inherited ensemble property.** Evaluate ECE, log loss, and confidence-sensitive behavior separately. If temperature scaling is needed, fit it on appropriate calibration data rather than the final test set.

7. **The theory is explanatory and local.** It analyzes a two-endpoint interpolation with smoothness and small-nonlinearity approximations, not every multi-model soup. It relates cross-entropy differences and empirically correlates them with error differences; it is not a generalization guarantee or a certificate that the soup beats each ingredient.

8. **The evidence is strongest for large pretrained image classifiers.** The language experiments are preliminary task-specific BERT/T5 fine-tunes with validation-set reporting. They do not establish preservation of generative ability, instruction following, reasoning, safety alignment, or every skill of modern language models.

9. **Some reproduction choices are version dependent.** Historical library augmentation defaults, the learned-soup optimizer schedule, tie acceptance, and the extra BASIC-L results must be pinned explicitly. Source checkpoints, preprocessing, state handling, and tied-weight behavior can matter as much as the averaging formula.

### Place in the evolution of model averaging and merging

**SWA** ([Izmailov et al., 2018](https://arxiv.org/abs/1803.05407)) averages points from one optimization trajectory and motivates the broad connection between weight averaging and useful flat regions. Model Soups instead exploits multiple independent fine-tunes, including differing training configurations; the paper shows these two averaging levels can be combined.

**WiSE-FT** ([Wortsman et al., 2021](https://arxiv.org/abs/2109.01903)) interpolates a fine-tuned checkpoint with its original pretrained or zero-shot model to trade off adaptation and robustness. A soup can be the fine-tuned endpoint of that interpolation, as Appendix D demonstrates.

**Task arithmetic** ([Ilharco et al., 2022](https://arxiv.org/abs/2212.04089)) makes fine-tuning deltas explicit and studies adding/subtracting task vectors. The shared-base identity above helps relate it to soups, while task composition and the same-task validation recipe are distinct objectives.

**TIES-Merging** ([Yadav et al., 2023](https://arxiv.org/abs/2306.01708)) targets interference among task updates through trimming, sign election, and sign-consistent merging. It is a follow-up to the broader weight-merging problem, not an ingredient-selection rule already present in Model Soups.

**DARE** ([Yu et al., 2023](https://arxiv.org/abs/2311.03099)) sparsifies and rescales fine-tuning deltas before composition. Its premise and trade-offs concern task-update redundancy, whereas the central soup operation is dense averaging of selected compatible checkpoints.

Finally, [knowledge distillation](distill_2015_hinton-kd.md) remains useful when the goal is to transfer behavior across architectures or into a smaller student. A soup preserves the original architecture; it is consolidation without an extra student-training phase, not architecture compression.

## Links

- **arXiv:** [abs, v3](https://arxiv.org/abs/2203.05482v3) | [HTML, v3](https://arxiv.org/html/2203.05482v3) | [PDF, v3](https://arxiv.org/pdf/2203.05482v3).
- **Code:** [official Model Soups repository](https://github.com/mlfoundations/model-soups) | [inspected snapshot](https://github.com/mlfoundations/model-soups/tree/d5398f181ea51c5cd9d95ebacc6ea7132bb108ec).
- **Implementation entry points:** [uniform and greedy construction](https://github.com/mlfoundations/model-soups/blob/d5398f181ea51c5cd9d95ebacc6ea7132bb108ec/main.py) | [experimental learned-by-layer soup](https://github.com/mlfoundations/model-soups/blob/d5398f181ea51c5cd9d95ebacc6ea7132bb108ec/learned_bylayer.py) | [model wrapper and evaluation](https://github.com/mlfoundations/model-soups/blob/d5398f181ea51c5cd9d95ebacc6ea7132bb108ec/utils.py) | [saved ImageNet partition handling](https://github.com/mlfoundations/model-soups/blob/d5398f181ea51c5cd9d95ebacc6ea7132bb108ec/datasets/imagenet.py).
- **Saved evaluations:** [individual models](https://github.com/mlfoundations/model-soups/blob/d5398f181ea51c5cd9d95ebacc6ea7132bb108ec/individual_model_results.jsonl) | [uniform soup](https://github.com/mlfoundations/model-soups/blob/d5398f181ea51c5cd9d95ebacc6ea7132bb108ec/uniform_soup_results.jsonl) | [greedy soup](https://github.com/mlfoundations/model-soups/blob/d5398f181ea51c5cd9d95ebacc6ea7132bb108ec/greedy_soup_results.jsonl). These support lightweight inspection without downloading or fine-tuning the networks.
- **Checkpoints:** [official v0.0.2 release](https://github.com/mlfoundations/model-soups/releases/tag/v0.0.2). Large downloads are not needed to read the method or inspect the supplied results.
- **Hugging Face:** the paper uses [Transformers](https://github.com/huggingface/transformers) pretrained weights for its text experiments; no dedicated paper-wide Hugging Face model collection is specified.
- **Project page:** the [official repository README](https://github.com/mlfoundations/model-soups#readme) is the implementation/reproduction hub.
- **Blog posts:** not required as a source; the paper and official implementation are the sources used here.
- **Talks / videos:** no separate recording used as a source.
- **OpenReview / venue page:** [ICML 2022 / PMLR record](https://proceedings.mlr.press/v162/wortsman22a.html) | [conference PDF](https://proceedings.mlr.press/v162/wortsman22a/wortsman22a.pdf).
- **Papers-with-Code:** not used as a primary source.
- **Original figure sources:** [Figure 1](https://arxiv.org/html/2203.05482v3/teaser_small.svg), [Figure 2](https://arxiv.org/html/2203.05482v3/avg_fig_small.svg), [Figure B.2](https://arxiv.org/html/2203.05482v3/varied_seed.svg), [Figure K.1, calibrated row](https://arxiv.org/html/2203.05482v3/beta_source_wse_approx1.svg).
- **Related local recaps:** [knowledge distillation](distill_2015_hinton-kd.md), [BERT](bert-encoder_2018_bert-pretraining.md), [T5](backbone_2019_t5-prefix-lm.md).
- **Related / successor papers:** [SWA](https://arxiv.org/abs/1803.05407), [WiSE-FT](https://arxiv.org/abs/2109.01903), [task arithmetic](https://arxiv.org/abs/2212.04089), [TIES-Merging](https://arxiv.org/abs/2306.01708), [DARE](https://arxiv.org/abs/2311.03099).

**BibTeX:**

```bibtex
@InProceedings{pmlr-v162-wortsman22a,
  title = {Model soups: averaging weights of multiple fine-tuned models
           improves accuracy without increasing inference time},
  author = {Wortsman, Mitchell and Ilharco, Gabriel and Gadre, Samir Ya
            and Roelofs, Rebecca and Gontijo-Lopes, Raphael and Morcos, Ari S
            and Namkoong, Hongseok and Farhadi, Ali and Carmon, Yair
            and Kornblith, Simon and Schmidt, Ludwig},
  booktitle = {Proceedings of the 39th International Conference
               on Machine Learning},
  pages = {23965--23998},
  year = {2022},
  volume = {162},
  series = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url = {https://proceedings.mlr.press/v162/wortsman22a.html}
}
```
