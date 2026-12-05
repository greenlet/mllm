# DARE / Language Models are Super Mario - Yu et al., 2023

> **Paper:** *Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch*  
> **arXiv:** [2311.03099v3](https://arxiv.org/abs/2311.03099v3), revised 13 June 2024; first posted 6 November 2023.  
> **Venue:** ICML 2024, PMLR 235:57755-57775. The filename uses the first-publication year.  
> **Authors:** Le Yu, Bowen Yu, Haiyang Yu, Fei Huang, Yongbin Li.  
> **Affiliation:** Alibaba Group.  
> **Sources:** [versioned manuscript](https://arxiv.org/html/2311.03099v3), [PDF](https://arxiv.org/pdf/2311.03099v3), [conference record](https://proceedings.mlr.press/v235/yu24p.html), and [official MergeLM snapshot `6d49ad9`](https://github.com/yule-BUAA/MergeLM/tree/6d49ad96fd69c92013654b837041b868aa806564). Numerical disagreements between the manuscript's prose and tables are identified rather than silently reconciled.

## TL;DR

**DARE, Drop And REscale**, randomly removes entries from a fine-tuning **delta**, then divides surviving entries by their survival probability before adding them back to the original pretrained model. Some tested models tolerate removing **90% or even 99% of their updates**, and applying DARE independently before an existing merging method can improve the combined model; these are conditional empirical findings, not universal sparsity guarantees. The procedure needs no new training for the merge and can run on CPU, but the result is normally a dense model, its full nonlinear outputs are not mathematically preserved in expectation, and using the wrong base checkpoint can destroy performance.

## Problem & motivation

### Can a small portion of fine-tuning changes preserve an ability?

Supervised fine-tuning produces a model specialized for instruction following, mathematical reasoning, code generation, or a classification task. Each result usually requires storing and deploying a separate checkpoint. Existing merging methods try to consolidate related fine-tunes into one model, but updates for different tasks can interfere.

[Model Soups](merging_2022_model-soups.md) shows that averaging compatible fine-tunes can exploit otherwise discarded training runs. [TIES-Merging](merging_2023_ties-merging.md) identifies dilution and opposite-sign cancellation among task updates. DARE asks a complementary question: **how much of each update can be removed at random before either using that model or merging it?**

Its starting observation is substantial redundancy in many small supervised-fine-tuning changes relative to the pretrained backbone. DARE does not rank every update by estimated importance. Instead, it retains an independently sampled subset and compensates for the dropped mass in expectation.

### The object being sparsified is the update, not the model

If a model's fine-tuned parameters are $\theta_{\mathrm{SFT}}$ and its true pretrained initialization is $\theta_0$, the delta is

$$
\delta=\theta_{\mathrm{SFT}}-\theta_0.
$$

A dropped delta entry restores a coordinate to $\theta_0$; it does not set the deployed weight to zero. A checkpoint with 99% of its **updates** removed can therefore still contain essentially the same number of nonzero network weights and require the same dense matrix multiplications.

The distinction is empirically decisive. Section 4.7 reports severe failures when dropping full fine-tuned weights rather than deltas, even at a 10% drop rate. Sparsifying small modifications is not equivalent to pruning the pretrained knowledge-bearing network.

### What the "free lunch" claim means

The core mask-and-rescale operation uses no gradients, labels, optimizer, or new fine-tuning. Its arithmetic can be done on CPU. It does not erase the cost of obtaining the source models, loading their tensors, choosing hyperparameters, evaluating candidates, or serving the final large model.

The supplied end-to-end scripts use GPU-based vLLM for generation, and some merging baselines use data-derived statistics. Thus "no GPUs" describes the feasibility of the **weight manipulation**, not every experiment or the complete reproduction pipeline.

## Key idea

### Drop entries independently, then restore their expected value

For task $t$, let $\theta_0,\theta_{\mathrm{SFT}}^t\in\mathbb{R}^{d}$ be compatible pretrained and fine-tuned parameter vectors, where $d$ is the number of scalar coordinates being processed:

$$
\delta^t=\theta_{\mathrm{SFT}}^t-\theta_0.
$$

Let $p\in[0,1)$ be the **drop probability** and $q=1-p$ the survival probability. The paper's mask uses one to mean *drop*:

$$
\begin{aligned}
m_j^t&\sim\operatorname{Bernoulli}(p),\\
\widetilde{\delta}_j^t&=(1-m_j^t)\delta_j^t,\\
\widehat{\delta}_j^t&=\frac{(1-m_j^t)\delta_j^t}{1-p},\\
\theta_{\mathrm{DARE}}^t&=\theta_0+\widehat{\delta}^t.
\end{aligned}
$$

$j$ indexes a scalar parameter. Masks are sampled elementwise, and independent masks are used across ingredients in the conceptual procedure. The multiplication of mask and delta is elementwise.

At $p=0$, the method returns the original fine-tune. At $p=0.9$, about 10% of mask entries survive and surviving delta values are multiplied by 10. At $p=0.99$, about 1% survive and the multiplier is 100. These are probability/scale calculations, not guarantees of unchanged task performance.

### The precise unbiasedness statement

Conditioned on a fixed delta,

$$
\mathbb{E}_{m}\left[\widehat{\delta}_j\right]
=\frac{q\delta_j+p\cdot0}{q}
=\delta_j.
$$

Consequently, $\mathbb{E}_m[\theta_{\mathrm{DARE}}]=\theta_{\mathrm{SFT}}$. This says that averaging over many possible masks recovers the original **parameter vector**. One sampled checkpoint need not have exactly the original parameter sum, norm, activations, or benchmark accuracy.

The corresponding coordinate variance, derived directly from the Bernoulli construction, is

$$
\operatorname{Var}_m(\widehat{\delta}_j)
=\frac{p}{1-p}\delta_j^2.
$$

Thus high drop rates introduce more sampling noise: the variance multiplier is 9 at $p=0.9$ and 99 at $p=0.99$. This derived identity helps explain why extreme dropping can fail despite exact unbiasedness.

### DARE is preprocessing for a merger, not a complete new fusion rule

Given $K$ task models from a common base, apply DARE to each delta first. For Task Arithmetic, the final result is

$$
\theta_{\mathrm{M}}
=\theta_0+\lambda\sum_{t=1}^{K}\widehat{\delta}^{t}.
$$

$K$ counts ingredient models and $\lambda$ scales their summed update. This is Equation 3 of the paper. Without DARE, replace each $\widehat{\delta}^{t}$ by $\delta^t$.

For fixed coefficients and independent masks, the expected parameter vector equals the unpruned Task Arithmetic result. DARE can still change realized performance because it introduces a particular sparse perturbation before a nonlinear model is evaluated. Its benefits are not a consequence of the expectation identity alone.

## How it works

![Figure 2: DARE first sparsifies each model's fine-tuning changes with random dropping and rescaling, then an existing merger combines the resulting models.](_assets/merging_2023_dare-super-mario/drop-rescale-merge-framework.jpg)

*Original Figure 2.* The upper part contrasts ordinary SFT and a reconstructed model using sparse updates. The lower part applies that operation to multiple task models before fusion. The game-character imagery illustrates capabilities; it is not an architectural change or a quantitative guarantee that every source ability survives.

### 1. Verify the common base and tensor correspondence

All merged ingredients must be homologous: compatible descendants of the **same initialization**, with matching coordinate meaning. Architecture names and parameter counts alone are insufficient.

For example:

- WizardLM-13B-V1.2, WizardMath-13B-V1.0, and `llama-2-13b-code-alpaca` are all based on Llama-2-13b and form the paper's main merging pool.
- WizardCoder-Python-13B-V1.0 is based on **CodeLlama-13b-Python**, not ordinary Llama-2-13b. The paper deliberately does not use it as the code ingredient in that three-model pool.
- WizardLM-7B-V1.0 uses the original LLaMA-7B backbone, whereas WizardMath-7B-V1.0 uses Llama-2-7b. Their shared "7B" label does not make them a valid common-base pair.

Match tokenizer IDs, vocabulary rows, head semantics, tensor names/shapes, and any special-token additions. The official decoder script contains explicit pad-token/embedding resizing, including a special WizardMath-70B case. Such handling is not a general solution for unrelated tokenizers.

Use sufficient arithmetic precision for subtraction and accumulation because the changes of interest may be tiny relative to the base weights. Quantizing the ingredients first can alter or erase those changes; that would be a different experiment.

### 2. Subtract the base without destroying it

For every selected parameter tensor $W$,

$$
\Delta W_t=W_t-W_0.
$$

If a linear layer maps $n$ input features to $m$ outputs, its weight update has shape $m\times n$ and its bias update has shape $m$. DARE samples masks of the **same shape** and processes scalar entries independently.

The base must remain unchanged while all task vectors are formed. Reusing an already merged model as the "base" for subsequent subtraction silently changes the algorithm.

In the pinned implementation, `TaskVector` uses `named_parameters()` rather than indiscriminately processing every buffer in a state dictionary. Exclusion patterns choose which named parameters participate. A fresh implementation must also handle tied storage consistently and avoid processing aliases twice.

### 3. Sample one permanent mask per tensor

For a tensor with $N$ coordinates, the number of dropped mask entries is binomial:

$$
D\sim\operatorname{Binomial}(N,p),
\qquad
\mathbb{E}[D]=Np,\qquad
\operatorname{Var}(D)=Np(1-p).
$$

Independent Bernoulli sampling does not enforce an exact drop count. Already-zero delta entries also mean that "surviving mask density" and "nonzero update density" need not coincide.

The mask is sampled while constructing the checkpoint and is then fixed. It is not resampled per input token, layer invocation, decoding step, or training batch.

The official `mask_input_with_mask_rate` performs
`torch.bernoulli(full_like(delta, p))`, multiplies by `1 - mask`, and, for DARE, divides by `1 - p`. It operates tensor by tensor. This is independent random selection, not top-magnitude trimming.

### 4. Rescale surviving deltas, not the base weights

The rescaling is

$$
\widehat{\Delta W}_t
=\frac{(1-M_t)\odot\Delta W_t}{1-p}.
$$

$M_t$ is the drop mask and $\odot$ denotes elementwise multiplication. The reconstructed tensor is $W_0+\widehat{\Delta W}_t$. Dividing the entire $W_0+\Delta W_t$ by $1-p$ would change the pretrained component and is not DARE.

Without rescaling, **DropOnly** produces

$$
\mathbb{E}[\widetilde{\delta}]
=(1-p)\delta,
$$

systematically pulling the model's average update toward the base. This explains the need for the correction; it does not prove that variance after correction is harmless.

For an authored scalar example, let the base be 10, fine-tuned weight 10.2, and $p=0.5$. DARE returns either **10** or **10.4**, each with probability one half. Their expected weight is 10.2. DropOnly instead returns 10 or 10.2, averaging to 10.1.

### 5. Reconstruct or merge

For standalone sparsification, save $\theta_0+\widehat{\delta}^t$ and evaluate it as one model.

For consolidation, feed the reconstructed ingredient checkpoints or their sparse updates to the chosen merger:

- **Average merging:** with coefficients $a_t$ summing to one,
  $\,\theta_{\mathrm{M}}=\theta_0+\sum_t a_t\widehat{\delta}^t$.
  Equal coefficients recover a uniform soup of reconstructed models.
- **Task Arithmetic:** add $\lambda\sum_t\widehat{\delta}^t$ to the base. Its scaling applies to a sum, not a mean; the same numerical scale has a different interpretation under average merging.
- **TIES-Merging:** apply TIES's magnitude trimming, mass-based sign election, and nonzero disjoint mean to the already sparsified updates, then scale and add the result to the base. DARE does not replace TIES's sign logic.
- **Fisher merging / RegMean:** the paper tests DARE as preprocessing for these statistics-based mergers on encoder models as well. Their information requirements remain; DARE does not make Fisher information or activation statistics available for free.

The pinned library's `mask_merging` first masks each ingredient, writes the reconstructed parameters into it, and dispatches to the selected merger. Its `models_use_deepcopy` flag controls whether ingredient models are copied or modified in place.

The encoder driver uses deep copies, while the decoder driver opts to modify its loaded ingredients. Repeated experiments must reload or independently copy clean checkpoints rather than repeatedly apply DARE to an already modified model.

### 6. Why reduced overlap may help, and why it is not a guarantee

Let $q=1-p$ and assume independent masks across tasks. At a coordinate where two tasks both have nonzero updates, both survive with probability $q^2$. For $K$ such tasks, the number of survivors is binomial, so

$$
\Pr(\text{at least two survivors})
=1-p^K-K(1-p)p^{K-1}.
$$

These are derived mask-overlap facts, not a theorem about successful merging. For example, with three tasks and $p=0.9$, the probability of at least two survivors is **0.028**. Overlap is less common, but important contributions can also be dropped, and the survivors are larger after rescaling.

For a fixed linear Task Arithmetic combination, the variance of coordinate $j$ is

$$
\operatorname{Var}(\theta_{\mathrm{M},j})
=\lambda^2\sum_{t=1}^{K}
\frac{p_t}{1-p_t}(\delta_j^t)^2,
$$

allowing each task to have its own drop probability $p_t$ and assuming independent masks. This additional sampling variance is the cost of sparse overlap. Nonlinear postprocessing such as TIES means that an unbiasedness statement for the input deltas does not automatically transfer to the merged output.

### 7. The paper's linear-layer expectation argument

Section 3.1 considers fixed input $x\in\mathbb{R}^{n}$, pretrained weight $W\in\mathbb{R}^{m\times n}$, pretrained bias $b\in\mathbb{R}^{m}$, and fine-tuning changes $\Delta W,\Delta b$. The original layer output is

$$
h=(W+\Delta W)x+b+\Delta b.
$$

If a surviving delta is rescaled by a general factor $\gamma$, the masked layer satisfies

$$
\begin{aligned}
\mathbb{E}[\widehat h_i\mid x]
&=\sum_{j=1}^{n}W_{ij}x_j+b_i\\
&\quad+(1-p)\gamma
\left(\sum_{j=1}^{n}\Delta W_{ij}x_j+\Delta b_i\right).
\end{aligned}
$$

Choosing $\gamma=1/(1-p)$ gives $\mathbb{E}[\widehat h_i\mid x]=h_i$. This is an exact expectation identity for a linear transformation with a fixed input and the stated mask distribution.

An additional useful consequence, not a separate theorem claimed by the paper, is

$$
\operatorname{Var}(\widehat h_i\mid x)
=\frac{p}{1-p}
\left[
\sum_{j=1}^{n}x_j^2(\Delta W_{ij})^2
+(\Delta b_i)^2
\right],
$$

when the weight and bias masks are independent. The identity shows how input scale, update energy, and drop rate affect the perturbation.

**What the proof does not establish.** In a Transformer, later inputs change after earlier layers are modified. Attention softmax, normalization, gating, and nonlinear activations do not commute with expectation. Therefore,

$$
\mathbb{E}_m[f(x;\theta_{\mathrm{DARE}})]
\ne f(x;\theta_{\mathrm{SFT}})
$$

in general. A scalar counterexample is $f(\theta)=\theta^2$, base zero, delta one, and $p=0.5$: the original output is one, while masked weights zero/two yield expected output two. Unbiased parameters do not imply unbiased nonlinear predictions.

The paper appropriately describes its argument as a rough explanation and empirically measures hidden-state similarity. It does not derive a universal safe drop rate or a guarantee of matching classification accuracy, generated text, or every source capability.

![Figure 6: layerwise token-representation cosine similarity for DARE versus DropOnly.](_assets/merging_2023_dare-super-mario/rescaling-layerwise-similarity.jpg)

*Original Figure 6.* WizardMath-7B on GSM8K and BERT on CoLA retain much higher hidden-state similarity with rescaling. Section 4.4 reports similarities above 0.95 for DARE even at a 90% drop rate in these diagnostics; this is empirical evidence for these models and inputs, not exact equality of whole-network functions.

### 8. Pseudocode, runtime behavior, and edge cases

```text
Input: unchanged common base theta0, compatible fine-tunes theta[1..K],
       drop probabilities p[1..K] with 0 <= p[t] < 1,
       random seed, chosen merger and its hyperparameters

initialize a reproducible random generator
for each task t:
    for each selected parameter name in a fixed order:
        delta = theta[t][name] - theta0[name]
        drop_mask = independent Bernoulli(p[t]) entries shaped like delta
        sparse_delta[t][name] = delta * (1 - drop_mask) / (1 - p[t])

if using one model:
    return theta0 + sparse_delta[1]
else:
    return chosen_merger(theta0, sparse_delta, merger_hyperparameters)
```

In a new implementation, validate names, shapes, bases, mask probabilities, and finite outputs explicitly. $p=1$ is outside the unbiased DARE formula. The pinned helper permits it but skips division, returning a zero delta and hence the base; this is a special endpoint behavior, not an unbiased approximation of the fine-tune.

The CLI's `--use_weight_rescale` is **off by default**. Random delta masking without that flag is DropOnly, not DARE. The intended combination is `weight_format=delta_weight`, random masking, and rescaling enabled.

The same helper also supports a **magnitude** ablation. That branch sorts magnitudes within the individual tensor passed to it, drops entries at or below an order-statistic threshold, and can drop extra values at a tie. Its zero-drop endpoint can request an invalid zeroth order statistic. These are separate implementation semantics from random DARE and from TIES's global flattened-vector trimming.

The pinned MergeLM TIES implementation also differs at one tie boundary from the original TIES repository: if a coordinate sign and its global fallback both remain zero, MergeLM selects neither positive nor negative entries, whereas the original TIES snapshot's fallback selection can retain negative entries. See the [TIES recap](merging_2023_ties-merging.md) for the original-code behavior. Do not expect every package's `dare_ties` label to imply identical endpoint and tie semantics.

Both merge drivers set the random seed to **zero** before masking. Parameter iteration order, device, framework version, dtype, and any preceding random draws still affect the realized mask. For reproducible comparisons, retain the seed and software/artifact versions, and evaluate random-mask variability rather than assuming one seed proves a stable gain.

### 9. Data flow and costs

```mermaid
flowchart TD
    P["Common pretrained base"] --> D["Subtract base from each fine-tune"]
    F["Compatible task fine-tunes"] --> D
    D --> R["Sample independent elementwise drop masks"]
    R --> S["Zero dropped deltas; divide survivors by 1 - p"]
    S --> Q{"One model or merge?"}
    Q -->|One model| A["Add sparse delta to base"]
    Q -->|Multiple models| M["Average / Task Arithmetic / TIES / other merger"]
    P --> M
    M --> C["Materialize one merged checkpoint"]
    A --> C
    C --> I["Ordinary model inference with correct task interface"]
    V["Optional validation search"] -.-> H["Choose p and merger hyperparameters"]
    H -.-> R
    H -.-> M
```

*Self-authored reconstruction.* Masking happens during checkpoint construction, not during token generation. Only a sparse update is required conceptually; a materialized inference checkpoint remains a normal dense model.

Subtracting, sampling, rescaling, and summing $K$ models with $d$ coordinates require $O(Kd)$ arithmetic and checkpoint I/O. A streaming implementation can use $O(d)$ accumulators for a fixed linear merger, but the official scripts load multiple models and use additional tensor dictionaries/copies, so their working memory is much larger.

Saving sparse deltas separately may reduce adaptation storage with an appropriate format. The supplied dense checkpoint saving path does not automatically provide that compression or sparse inference acceleration. Dense KV caches, architecture size, and per-token forward-pass requirements are unchanged by this mathematical construction.

## Training / data

### No new training in the core DARE step

DARE is applied after supervised fine-tuning. Its construction has no training objective and does not consult the labels. For background, decoder SFT normally minimizes conditional token cross-entropy,

$$
\mathcal{L}_{\mathrm{SFT}}(\theta)
=-\sum_{(x,y)}\sum_{\ell=1}^{|y|}
\log P_\theta(y_\ell\mid x,y_{<\ell}),
$$

where $x$ is the task input/instruction and $y$ the target response. This paper largely **reuses released decoder fine-tunes**, rather than retraining every source model with one new common recipe.

Classifier ingredients minimize classification cross-entropy; STS-B is a regression task with a regression head/loss. Do not treat every GLUE task as token generation or apply a classification accuracy metric to STS-B.

### Decoder source models and their correct bases

Per Appendix Table 3:

| Released fine-tune family | Sizes/versions used | Correct base family |
|---|---|---|
| WizardLM | 7B V1.0; 13B V1.2; 70B V1.0 | Original LLaMA-7B for the 7B model; Llama-2-13b/70b for the larger models. |
| WizardMath | 7B, 13B, 70B V1.0 | Corresponding Llama 2 base. |
| WizardCoder-Python | 7B, 13B, 34B V1.0 | Corresponding CodeLlama-Python base. |
| Code Alpaca | `layoric/llama-2-13b-code-alpaca` | Llama-2-13b. |

The first three families support the single-model redundancy experiments across scales. The common-base **13B WizardLM + WizardMath + Code Alpaca** pool supports the main decoder merging table. The larger WizardCoder code scores cannot be substituted into that pool as though the models had the same initialization.

### Decoder tasks, metrics, and generation

Section 4.1 evaluates:

| Ability | Dataset | Metric |
|---|---|---|
| Instruction following | AlpacaEval | Evaluator win rate, not token accuracy. |
| Mathematical reasoning | GSM8K and MATH | Zero-shot answer accuracy. |
| Code generation | HumanEval and MBPP | Functional pass@1. |

Decoding uses **vLLM**, temperature **0.0**, a maximum of **1,024 generated tokens on GSM8K**, and **2,048 on the other four benchmarks**. The official implementation uses task-specific prompts and answer extraction, including step-by-step math prompting and code-generation instructions. These details are part of the evaluation protocol.

The README specifies the historical AlpacaEval `chatgpt_fn` annotator configuration. Its win rates should not be relabeled as modern length-controlled AlpacaEval 2 scores or compared to a different judge/reference configuration without rerunning evaluation.

HumanEval and MBPP require functional-correctness evaluation beyond simply generating text. Executing generated programs should be isolated appropriately; this recap's validation does not execute model-generated code or download/run the source networks.

### Encoder fine-tuning and splits

The encoder study uses **bert-base-uncased** and **roberta-base** on **CoLA, SST-2, MRPC, STS-B, QQP, MNLI, QNLI, and RTE**.

Because hidden GLUE test labels are unavailable, the paper splits each original training set into **90% training / 10% validation** and uses the original GLUE validation set as its test set. Preserve those roles: hyperparameter selection on the internal split is different from selecting on the reported benchmark split.

Section 4.1 uses **10 epochs**, warmup, weight decay **0.01**, and rates **$10^{-5}$ or $5\cdot10^{-5}$**. The pinned training script adds **batch size 16**, **6% warmup**, evaluation/checkpointing each epoch, and best-model selection using `averaged_scores`. It defaults to five runs; that default is not evidence that every paper plot includes a five-seed confidence interval.

| Backbone | CoLA | SST-2 | MRPC | STS-B | QQP | MNLI | QNLI | RTE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT-base uncased | 5e-5 | 1e-5 | 5e-5 | 5e-5 | 1e-5 | 1e-5 | 1e-5 | 1e-5 |
| RoBERTa-base | 1e-5 | 1e-5 | 5e-5 | 1e-5 | 1e-5 | 1e-5 | 1e-5 | 1e-5 |

*Source: Appendix Table 4; entries are selected ingredient learning rates, not benchmark scores.*

CoLA uses Matthews correlation; SST-2/QNLI/RTE use accuracy; MNLI uses matched accuracy; MRPC/QQP use accuracy and F1; STS-B uses Pearson and Spearman correlations.

**Task heads remain task-specific.** The encoder merge driver excludes names matching `.*classifier.*`. For evaluation it restores the relevant source task's classifier onto the shared merged backbone. Its fast search path evaluates the target task, the last dataset in the supplied list. This is a shared-encoder-plus-compatible-head setting, not a universal classifier that infers the label space automatically.

### Search ranges and selected-model reporting

For standalone redundancy, Section 4.2 sweeps
$p\in\{0.0,0.1,\ldots,0.9,0.99\}$.

For encoder merging, Appendix A.4 searches DARE drop rates **0.1 through 0.9 in steps of 0.1** and chooses the best setting. Other ranges are:

| Merger | Hyperparameter search, per Appendix Table 5 |
|---|---|
| Task Arithmetic | Update scale in $\{0.1,0.3,0.5,0.7,0.9,1.0\}$. |
| Fisher merging | Mixing-scale choices in the same set; Fisher statistics from $\{256,512,1024,2048\}$ examples. |
| RegMean | Off-diagonal-statistic reduction factor in the same scale set; activation statistics from $\{256,512,1024,2048\}$ examples. |
| TIES-Merging | Update scale in the same set; magnitude-retention fraction in $\{0.1,0.2,0.3\}$. |

For the decoder merging experiment, Section 4.3 considers Task Arithmetic and TIES, scales **$\{0.5,1.0\}$**, and TIES retained fractions **$\{0.5,0.7,0.9\}$**. The paper does not supply a complete per-row mask seed/drop-rate/scale artifact manifest for its main table; do not infer one from a generic CLI default.

The main decoder results are not a promise that a single unreported configuration simultaneously attains every separately selected number. Reproduction requires preserving the selected configuration and task-specific inference interface, rather than retuning on the reported test labels.

### What the pinned release directly exposes

The official library implements DARE before all five merger families. The supplied **decoder CLI**, however, exposes only average merging and Task Arithmetic as its fusion choices; it does not directly expose the paper's decoder TIES sweep. The encoder CLI has the broader set of options. A stock decoder invocation is therefore not a complete one-command reproduction of Table 1.

The decoder merge code loads weights on CPU for the arithmetic, then the supplied pipeline performs generation with vLLM. The README warns that its generation path can require the number of source models times the tensor-parallel degree in GPUs. That does not contradict CPU-only parameter fusion; it distinguishes fusion from its bundled evaluations.

The documented software includes **PyTorch 2.0.1, Transformers 4.33.1, Datasets 2.13.1, and vLLM 0.1.4**. Pinning these matters for historical reproduction. The study reports experiments on **NVIDIA Tesla V100 and A100 GPUs**, without one comprehensive total training/merge GPU-hour budget.

## Results

### Standalone sparsification: high redundancy, conditional tolerance

![Figure 3: decoder performance as the drop probability increases, across model sizes.](_assets/merging_2023_dare-super-mario/drop-rate-model-scale-results.jpg)

*Original Figure 3.* The left panel is GSM8K for WizardMath and the right is HumanEval for code models. WizardMath-70B tolerates a 99% drop rate much better than the 7B/13B variants, which fail at that endpoint. This is a model/task-specific scale trend, not a universal "all 70B abilities survive 99%" result.

Section 4.2 reports that dropping 90% of updates often preserves comparable performance; some models tolerate 99%. Appendix B.1 supplies an important counterexample to a simplistic size rule: **WizardLM-70B's AlpacaEval performance declines sharply at $p=0.9$**, despite the favorable math result at the larger drop rate.

The encoder GLUE curves in Figure 4 also support redundant updates, but the tolerated drop rate varies by model and task. These are plotted curves, not a table of exact every-rate scores; no guessed point values are supplied here.

### Decoder fusion: full Table 1, without replacing missing entries by zeros

Abbreviations below are **LM = WizardLM-13B-V1.2**, **Math = WizardMath-13B-V1.0**, and **Code = llama-2-13b-code-alpaca**. All three descend from Llama-2-13b.

| Unmerged source | AlpacaEval | GSM8K | MATH | HumanEval | MBPP |
|---|---:|---:|---:|---:|---:|
| LM | 67.20 | 2.20 | 0.04 | 36.59 | 34.00 |
| Math | n/a | 64.22 | 14.02 | n/a | n/a |
| Code | n/a | n/a | n/a | 23.78 | 27.60 |

*Source: Table 1. Scores are percentages in the named metric. `n/a` means the table does not report that evaluation; it does not mean zero.*

| Task Arithmetic ingredients | DARE | AlpacaEval | GSM8K | MATH | HumanEval | MBPP |
|---|---|---:|---:|---:|---:|---:|
| LM + Math | No | 67.04 | 66.34 | 13.40 | 28.66 | 30.60 |
| LM + Math | Yes | 67.45 | 66.26 | 12.86 | 26.83 | 32.40 |
| LM + Code | No | 68.07 | n/a | n/a | 31.70 | 32.40 |
| LM + Code | Yes | 67.83 | n/a | n/a | 35.98 | 33.00 |
| Math + Code | No | n/a | 64.67 | 13.98 | 8.54 | 8.60 |
| Math + Code | Yes | n/a | 65.05 | 13.96 | 10.37 | 9.80 |
| LM + Math + Code | No | 69.03 | 58.45 | 9.88 | 18.29 | 29.80 |
| LM + Math + Code | Yes | 69.28 | 56.48 | 10.16 | 23.17 | 31.60 |

*Source: Table 1, Task Arithmetic block.*

| TIES ingredients | DARE | AlpacaEval | GSM8K | MATH | HumanEval | MBPP |
|---|---|---:|---:|---:|---:|---:|
| LM + Math | No | 68.63 | 15.77 | 2.04 | 37.80 | 35.60 |
| LM + Math | Yes | 68.70 | 36.16 | 4.56 | 36.59 | 37.00 |
| LM + Code | No | 63.63 | n/a | n/a | 0.00 | 0.00 |
| LM + Code | Yes | 67.15 | n/a | n/a | 18.29 | 26.40 |
| Math + Code | No | n/a | 63.23 | 13.56 | 9.76 | 22.40 |
| Math + Code | Yes | n/a | 64.82 | 13.88 | 10.37 | 23.60 |
| LM + Math + Code | No | 65.91 | 62.55 | 9.54 | 21.95 | 30.40 |
| LM + Math + Code | Yes | 72.50 | 58.00 | 9.20 | 29.27 | 31.40 |

*Source: Table 1, TIES-Merging block. The two zeros for unassisted LM + Code are reported failures, not missing measurements.*

The table supports capability transfer, but not universal improvement:

- **A model can gain a capability absent in the source used for another skill.** LM + Math with DARE/Task Arithmetic reaches **66.26 GSM8K**, versus **2.20** for LM alone and **64.22** for Math alone (Table 1). The gain over Math is **2.04 points**, derived from the table.
- **DARE can help some metrics and hurt others in the same merge.** For the three-source TIES merge, AlpacaEval rises from **65.91 to 72.50**, while GSM8K falls from **62.55 to 58.00** and MATH from **9.54 to 9.20** (Table 1).
- **A better merge does not necessarily beat its best source.** DARE/Task Arithmetic LM + Code reaches **35.98 HumanEval**, still below LM's **36.59**; MBPP **33.00** is below LM's **34.00**, even though both exceed the Code ingredient's scores (Table 1).
- **Source quality matters.** Here Code's **23.78 / 27.60** on HumanEval/MBPP is weaker than LM's **36.59 / 34.00**. Adding a nominally task-specialized source is not automatically beneficial (Section 4.3 and Table 1).

**Advertised deltas disagree with the latest table.** The introduction and Section 4.3 claim Task Arithmetic + DARE gains of **3.10** on three-source-versus-LM AlpacaEval, **3.18** on LM + Math versus Math GSM8K, and **19.57** on LM + Code versus Code MBPP. The displayed v3 Table 1 instead implies:

| Claimed comparison | Prose claim | Difference from displayed Table 1 |
|---|---:|---:|
| Three-source DARE/Task Arithmetic vs. LM, AlpacaEval | +3.10 | $69.28-67.20=+2.08$ |
| LM + Math DARE/Task Arithmetic vs. Math, GSM8K | +3.18 | $66.26-64.22=+2.04$ |
| LM + Code DARE/Task Arithmetic vs. Code, MBPP | +19.57 | $33.00-27.60=+5.40$ |

*Source: introduction/Section 4.3 claims contrasted with Table 1 arithmetic. The recap does not invent an explanation or substitute an unverified historical run to reconcile them.*

### Encoder merging: modest and not uniformly positive

Section 4.3 reports average changes from adding DARE to the encoder merging methods:

| Merger | Reported average change from DARE |
|---|---:|
| Average merging | +0.58 |
| Task Arithmetic | +0.36 |
| Fisher merging | +0.37 |
| RegMean | -0.03 |
| TIES-Merging | +0.84 |

*Source: Section 4.3's discussion of Figure 5. These are the paper's aggregate score changes, not newly calculated common-unit accuracy over every GLUE metric.*

Figure 5 shows CoLA and MRPC examples; Appendix Figure 13 gives the broader GLUE view. DARE often helps modestly, but RegMean's negative average is a counterexample to claims of consistent improvements. The merged encoder can also remain worse than a task-specific fine-tune. Multitask-trained comparison models require new training and are not another zero-cost merge.

### Historical 7B leaderboard result and exact merge recipes

| Model | Average | ARC | HellaSwag | MMLU | TruthfulQA | Winogrande | GSM8K |
|---|---:|---:|---:|---:|---:|---:|---:|
| NeuralBeagle14-7B | 74.74 | 72.95 | 88.34 | 64.55 | 69.93 | 82.40 | 70.28 |
| Beagle14-7B | 74.76 | 72.95 | 87.95 | 64.70 | 68.88 | 82.64 | 71.42 |
| supermario_v1 | 74.85 | 73.72 | 88.71 | 64.57 | 68.23 | 85.64 | 68.23 |
| WildMarcoroni-7B | 75.29 | 73.98 | 88.61 | 64.81 | 69.76 | 84.29 | 70.28 |
| WestSeverus-7B | 75.29 | 71.42 | 88.27 | 64.79 | 72.37 | 83.27 | 71.65 |
| supermario_v2 | 75.49 | 72.95 | 88.53 | 64.99 | 71.22 | 83.90 | 71.34 |

*Source: Table 2, the historical six-task Open LLM Leaderboard. Average is the reported six-task mean, not a score from the paper's five-task decoder suite.*

The reported means are preserved rather than recomputed from rounded components. For example, WestSeverus's displayed task scores average **75.295**, while its reported mean is **75.29**. This is a rounding-level difference; the table does not supply the underlying unrounded scores.

Appendix A.5 specifies:

1. **supermario_v1:** merge **NeuralBeagle14-7B and Turdus**, both derived from **Beagle14-7B**. Use DARE drop rate **0.3** and Task Arithmetic scale **0.8**.
2. **supermario_v2:** merge **WildMarcoroni-Variant1-7B and WestSeverus-7B-DPO-v2** against their **Mistral-7B-v0.1** base. Use drop rate **0.5** and Task Arithmetic scale **0.5**.

The correct base for v1 is an important part of the recipe: replacing Beagle14 with raw Mistral would define different deltas. Turdus had no available leaderboard result, so Table 2 substitutes **Beagle14's score** for context; it does not establish that v1 beats both of its actual ingredients.

supermario_v2 improves the displayed average from **75.29 to 75.49** relative to either listed source, but it does not dominate each benchmark. The manuscript dates its first-place **7B** claim to **28 January 2024**. It is a historical claim within that leaderboard/category, not a statement about current rankings or all model sizes.

### Why rescaling matters

Section 4.4's hidden-state diagnostic reports DARE cosine similarities above **0.95** at **90% dropping** for the shown settings, while WizardMath-7B DropOnly similarities fall to about **0.85 at $p=0.5$** and **0.68 at $p=0.9$**. Figure 8 and Appendix Figures 14-15 show corresponding task-performance degradation without rescaling.

These are observations about representational similarity and benchmarks, not exact all-layer identity. In particular, similar cosine direction does not by itself establish matching output probabilities or calibration.

### Random dropping is not magnitude pruning with a scale factor

Section 4.5 compares against magnitude pruning applied to **deltas**, without retraining. It reports DARE outperforming that baseline in most tested cases, especially at high drop rates.

Applying the same inverse-survival correction after deterministically keeping the largest magnitudes is not an unbiased estimator: inclusion probabilities depend on the values. The paper's **7B, $p=0.7$** comparison illustrates the problem:

| Benchmark | Magnitude pruning | Magnitude pruning plus rescaling |
|---|---:|---:|
| AlpacaEval | 43.85 | 10.61 |
| GSM8K | 46.70 | 0.37 |
| HumanEval | 21.34 | 3.05 |

*Source: Section 4.5. These are task-specific 7B comparisons in the paper, not the three-source 13B merge or one universal model scored on every task.*

The inverse-survival factor is justified by random inclusion at a known probability, not by sparsity alone.

### Wrong-base failure and what "small delta" actually means

Section 4.6 deliberately computes WizardCoder-Python-13B's delta relative to **Llama-2-13b**, rather than its true **CodeLlama-13b-Python** initialization. With only **10% of that delta dropped**, HumanEval/MBPP collapse from **63.41 / 55.40** to **0.00 / 0.00**.

The larger delta now includes Code Llama's substantial additional pretraining, not merely WizardCoder's small SFT changes. Architectural ancestry is not the same as the immediate compatible initialization required for the experiment.

![Figure 10: distributions of absolute update magnitudes for 13B models against different possible bases.](_assets/merging_2023_dare-super-mario/shared-base-delta-ranges.jpg)

*Original Figure 10.* WizardCoder measured against ordinary Llama 2 has much larger changes than against CodeLlama-Python. The horizontal axis has unevenly spaced magnitude labels and the plot is a histogram of sampled update values, not a proven safe threshold.

The prose's "within 0.002" is a **typical-range heuristic**, not a maximum bound on every coordinate. Appendix Table 6 makes that distinction visible:

| Fine-tune and comparison base | Minimum | 10th percentile | Median | 90th percentile | Maximum |
|---|---:|---:|---:|---:|---:|
| WizardLM-13B vs. Llama-2-13b | -3.93e-2 | -1.60e-3 | 0.00 | 1.60e-3 | 4.81e-2 |
| WizardMath-13B vs. Llama-2-13b | -6.90e-3 | -6.00e-4 | 0.00 | 6.00e-4 | 7.40e-3 |
| Code Alpaca vs. Llama-2-13b | -8.42e-2 | -3.05e-5 | 0.00 | 3.05e-5 | 7.98e-2 |
| WizardCoder-Python-13B vs. CodeLlama-13b-Python | -1.86e-3 | -1.81e-4 | 0.00 | 1.81e-4 | 1.82e-3 |
| WizardCoder-Python-13B vs. Llama-2-13b | -2.40 | -3.81e-2 | 7.63e-6 | 3.81e-2 | 2.40 |
| BERT CoLA vs. BERT base | -1.10e-2 | -1.99e-3 | 3.08e-5 | 1.99e-3 | 1.08e-2 |
| RoBERTa CoLA vs. RoBERTa base | -3.60e-3 | -4.94e-4 | 1.81e-6 | 4.97e-4 | 3.52e-3 |

*Source: Appendix Table 6, signed delta quantiles; decoder rows are taken from the PDF table because the HTML rendering does not expose all their numeric cells as text. Appendix B.5 states that decoder statistics use a random 10% sample of delta coordinates, whereas encoder statistics use all coordinates. Thus decoder extrema are extrema of the sampled values, not certified full-model extrema.*

Most central values can be small while outliers are much larger. Conversely, observing small magnitudes alone is not a sufficient guarantee of safe dropping: representation scale, input sensitivity, dependence between updates, and drop rate also matter.

### Dropping full weights is a different and destructive experiment

At **10% dropping of full fine-tuned weights**, Section 4.7 reports:

| Model / benchmark | Original | After dropping full weights |
|---|---:|---:|
| WizardLM-13B / AlpacaEval | 67.20 | 8.56 |
| WizardMath-13B / GSM8K | 64.22 | 0.38 |
| WizardMath-13B / MATH | 14.02 | 0.16 |
| WizardCoder-Python-13B / HumanEval | 63.41 | 0.00 |
| WizardCoder-Python-13B / MBPP | 55.40 | 0.20 |

*Source: Section 4.7; do not confuse these numbers with DARE applied to correct-base SFT deltas.*

The result supports preserving the pretrained component when sparsifying an adaptation. It does not logically prove that SFT can only "unlock" preexisting knowledge and can never add knowledge; that is the authors' broader interpretation, beyond what a destructive-weight-removal test establishes.

## Limitations & follow-ups

### Conditions, costs, and claims that should remain separate

1. **The base must be correct and coordinates compatible.** Shared architecture or distant ancestry is not enough. Continued-pretraining changes, tokenizer differences, or a wrong reference checkpoint can make the delta inappropriate for DARE.

2. **The proof preserves a first moment, not a full network.** The linear fixed-input result and parameter unbiasedness are useful but do not imply preserved logits, generation, error rates, or capabilities. Sampling variance grows rapidly as survival probability falls.

3. **High redundancy is model/task dependent.** Some math/code models tolerate 99% dropping, while a large instruction model fails at a lower rate. A nominal model-size scaling trend does not give a capacity-to-safe-drop-rate formula.

4. **Dropping can remove rare but crucial changes.** Random selection does not know which coordinates support an individual task, a minority language, or a rare behavior. Multiple masks and task-level evaluations are needed to characterize reliability; one favorable score is not a guarantee.

5. **Merging does not preserve every source ability.** Table 1 contains clear metric regressions after adding DARE. Source quality, merger choice, scale, and drop rate matter, and success on a short benchmark list is not comprehensive behavioral preservation.

6. **No-data construction and no-data selection differ.** A fixed mask transformation needs no labels; searching drop rates/scales does. Fisher/RegMean need additional statistics in their standard forms. CPU-capable fusion should not be conflated with a GPU-free evaluation pipeline.

7. **Sparse deltas are not automatically sparse inference.** Dense reconstructed weights retain the original forward computation, architecture, and KV-cache requirements. Storage savings require a suitable sparse-delta format and access to the shared base.

8. **Implementation details affect reproducibility.** Seed, traversal order, tensor precision, tokenizer resizing, mutation/copy policy, and boundary handling all matter. The current stock decoder CLI does not expose every decoder method from the paper.

9. **Leaderboard claims are historical and protocol specific.** The January 2024 six-task ranking and old AlpacaEval judge are not current universal quality measures. A higher average can hide losses on individual benchmarks, and the v1 source comparison is incomplete.

10. **Safety, calibration, and knowledge retention are not comprehensively established.** The paper's impact statement notes the difficulty of identifying which fine-tuning changes affect unsafe behavior and the possibility that sparsification can amplify or suppress it. Task-score preservation is not an alignment or safety certificate.

### Relationship to related methods

**Model Soups** ([local recap](merging_2022_model-soups.md)) directly averages compatible checkpoints and can choose ingredients using validation. DARE can preprocess those ingredients, but it is not a substitute for ingredient selection or a proof that their means lie in a low-error basin.

**TIES-Merging** ([local recap](merging_2023_ties-merging.md)) trims by magnitude, resolves sign conflicts, and averages aligned nonzero updates. DARE samples updates randomly and corrects expected magnitude. The combination is a pipeline, and a label such as `dare_ties` requires specifying which implementation's trimming and tie rules are used.

**Task Arithmetic** ([Ilharco et al.](https://arxiv.org/abs/2212.04089)) provides the shared-base update representation and scaled-sum fusion used in the paper's clearest merger equation. DARE changes each task vector before that sum.

**Dropout** ([Srivastava et al.](https://jmlr.org/papers/v15/srivastava14a.html)) also uses random removal and rescaling, but typically perturbs activations during training as regularization. DARE permanently sparsifies adaptation parameters after training and keeps the sampled checkpoint fixed during inference.

**LoRA and other adapter-merging tools** can use related sparsification/fusion ideas, and the official repository records integrations with [PEFT](https://github.com/huggingface/peft) and [MergeKit](https://github.com/arcee-ai/mergekit). Those evolving packages are not identical to the pinned dense-checkpoint study. In particular, averaging low-rank factors is not generally equivalent to averaging their expanded weight updates, so the representation being merged must be explicit.

## Links

- **arXiv:** [abs, v3](https://arxiv.org/abs/2311.03099v3) | [HTML, v3](https://arxiv.org/html/2311.03099v3) | [PDF, v3](https://arxiv.org/pdf/2311.03099v3).
- **Code:** [official MergeLM repository](https://github.com/yule-BUAA/MergeLM) | [inspected snapshot](https://github.com/yule-BUAA/MergeLM/tree/6d49ad96fd69c92013654b837041b868aa806564).
- **Implementation entry points:** [random/magnitude masking and reconstruction](https://github.com/yule-BUAA/MergeLM/blob/6d49ad96fd69c92013654b837041b868aa806564/model_merging_methods/mask_weights_utils.py) | [mergers and DARE dispatch](https://github.com/yule-BUAA/MergeLM/blob/6d49ad96fd69c92013654b837041b868aa806564/model_merging_methods/merging_methods.py) | [task vectors](https://github.com/yule-BUAA/MergeLM/blob/6d49ad96fd69c92013654b837041b868aa806564/model_merging_methods/task_vector.py).
- **Experiment drivers:** [decoder merge](https://github.com/yule-BUAA/MergeLM/blob/6d49ad96fd69c92013654b837041b868aa806564/merge_llms_instruct_math_code.py) | [encoder merge](https://github.com/yule-BUAA/MergeLM/blob/6d49ad96fd69c92013654b837041b868aa806564/merge_plms_glue.py) | [encoder training](https://github.com/yule-BUAA/MergeLM/blob/6d49ad96fd69c92013654b837041b868aa806564/train_plms_glue.py).
- **Hugging Face:** [paper page](https://huggingface.co/papers/2311.03099) | [supermario_v1](https://huggingface.co/vanillaOVO/supermario_v1) | [supermario_v2](https://huggingface.co/vanillaOVO/supermario_v2).
- **Project page:** [official README and reproduction instructions](https://github.com/yule-BUAA/MergeLM#readme).
- **Blog posts:** no secondary blog used as a source for the recap.
- **Talks / videos:** no separate recording used as a source.
- **OpenReview / venue page:** [ICML 2024 / PMLR record](https://proceedings.mlr.press/v235/yu24p.html) | [conference PDF](https://proceedings.mlr.press/v235/yu24p/yu24p.pdf).
- **Papers-with-Code:** [paper entry](https://paperswithcode.com/paper/language-models-are-super-mario-absorbing); not used as a primary source.
- **Original figure sources:** [Figure 2](https://arxiv.org/html/2311.03099v3/figures/framework.jpg), [Figure 3](https://arxiv.org/html/2311.03099v3/figures/llms_drop_rate_scaling_curve.jpg), [Figure 6](https://arxiv.org/html/2311.03099v3/figures/lms_all_layers_embedding_cosine_similarities.jpg), [Figure 10](https://arxiv.org/html/2311.03099v3/figures/llms_absolute_weight_range.jpg).
- **Related local recaps:** [Model Soups](merging_2022_model-soups.md), [TIES-Merging](merging_2023_ties-merging.md), [BERT](bert-encoder_2018_bert-pretraining.md), [RoBERTa](bert-training_2019_roberta.md).
- **Related papers / tools:** [Task Arithmetic](https://arxiv.org/abs/2212.04089), [Fisher merging](https://arxiv.org/abs/2111.09832), [RegMean](https://arxiv.org/abs/2212.09849), [Dropout](https://jmlr.org/papers/v15/srivastava14a.html), [PEFT](https://github.com/huggingface/peft), [MergeKit](https://github.com/arcee-ai/mergekit).

**BibTeX:**

```bibtex
@InProceedings{pmlr-v235-yu24p,
  title = {Language Models are Super Mario: Absorbing Abilities
           from Homologous Models as a Free Lunch},
  author = {Yu, Le and Yu, Bowen and Yu, Haiyang
            and Huang, Fei and Li, Yongbin},
  booktitle = {Proceedings of the 41st International Conference
               on Machine Learning},
  pages = {57755--57775},
  year = {2024},
  volume = {235},
  series = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url = {https://proceedings.mlr.press/v235/yu24p.html}
}
```
