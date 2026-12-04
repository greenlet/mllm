# TIES-Merging - Yadav et al., 2023

> **Paper:** *TIES-Merging: Resolving Interference When Merging Models*  
> **arXiv:** [2306.01708v2](https://arxiv.org/abs/2306.01708v2), revised 27 October 2023; first posted 2 June 2023.  
> **Venue:** NeurIPS 2023.  
> **Authors:** Prateek Yadav, Derek Tam, Leshem Choshen, Colin Raffel, Mohit Bansal.  
> **Affiliations:** University of North Carolina at Chapel Hill; IBM Research; MIT.  
> **Sources:** [versioned manuscript](https://arxiv.org/html/2306.01708v2), [PDF](https://arxiv.org/pdf/2306.01708v2), and [official implementation at `44e7891`](https://github.com/prateeky2806/ties-merging/tree/44e7891fc84f3de7e4caa52664cd864ca3715e91). Paper results, idealized algorithm, and released-code edge behavior are distinguished below.

## TL;DR

TIES-Merging combines fine-tuned models from a shared initialization by operating on their **parameter changes**, rather than blindly averaging complete checkpoints: **trim** small changes, **elect** a sign at each coordinate using total update magnitude, and **merge** only nonzero changes with the elected sign. It creates one multitask checkpoint without gradient-based merge training; with validation, its average scores improve over the strongest compared merging baseline in all five main settings, including **76.9 versus 73.3 for T5-large** and **86.0 versus 84.5 for ViT-L/14** (Table 1). It does not generally recover individual-task or multitask-training performance, and its fixed no-validation recipe fails to beat Task Arithmetic on T5-base.

## Problem & motivation

### One fine-tuned model per task is expensive to maintain

Fine-tuning a pretrained language or vision model is often cheaper than training from scratch, but it produces a separate checkpoint for each task. Serving all of them separately incurs model storage and operational costs; training a new multitask model instead requires access to the task datasets and another optimization run, including decisions about data mixing.

Model merging offers a different deployment path: use the already-trained task checkpoints to construct one set of parameters. This is not an ensemble that invokes every ingredient at inference, and the main TIES procedure does not train a new student. Its favorable use case is a collection of **compatible descendants of the same pretrained model**.

[Model Soups](merging_2022_model-soups.md) demonstrates why weight averaging can exploit related fine-tunes, especially checkpoints from a same-task hyperparameter sweep. TIES focuses on the harder case of combining different tasks, while also testing same-task merging. The issue is not only finding a connected region of weight space: task updates can interfere coordinate by coordinate.

### Two distinct sources of interference

Let a task's parameter update be its fine-tuned checkpoint minus its initialization. The paper identifies two ways ordinary averaging can dilute a useful update:

1. **Small or redundant updates enter the denominator.** Suppose one task needs a large positive change at a coordinate, while other tasks barely change it. Averaging all values, even if they have the same sign, shrinks the important change. Resetting insignificant changes to zero is not enough if those zeros still count in the average.
2. **Opposite signs cancel.** Two tasks may change the same coordinate in opposite directions. A mean can move toward zero even when neither task's useful solution is near zero. This conflict persists after small updates are removed.

These are claims about **changes relative to the base**, not about the signs of the original pretrained weights. A positive final weight can still have a negative task update.

![Figure 2: redundant updates and opposite-sign updates distort a simple mean, while TIES retains the influential aligned contribution.](_assets/merging_2023_ties-merging/redundancy-sign-interference.svg)

*Original Figure 2.* The square illustrates a coordinate with compatible influential changes; the circle shows dilution by a redundant change; the hexagon shows cancellation. Arrow direction denotes update sign and length denotes magnitude, not a complete network's prediction or loss gradient.

### Empirical motivation, not an importance theorem

Section 3 finds that retaining roughly the **largest 20% of task-vector magnitudes** can preserve comparable performance in its eleven-task IA3 study. It also finds sign conflicts after trimming, with conflicts becoming more common as additional models are merged.

"Large magnitude" is the operational importance heuristic. The experiment does not prove that every small coordinate is useless, that the same fraction is optimal in every model, or that a coordinate's update sign is a globally correct descent direction for every task. TIES uses these observations to define a practical merging rule.

## Key idea

### Work in the shared base's update coordinates

Let $\theta_0\in\mathbb{R}^{d}$ be the common initialization, and let $\theta_t\in\mathbb{R}^{d}$ be a checkpoint fine-tuned on task $t$, for $t=1,\ldots,n$. Here $n$ is the number of ingredient checkpoints and $d$ the number of scalar coordinates being merged. Define

$$
\tau_t=\theta_t-\theta_0.
$$

For full fine-tuning, these are changes to the model's parameters. For parameter-efficient fine-tuning, they can be changes only to the compatible trainable adaptation parameters. A coordinate index $p\in\{1,\ldots,d\}$ refers to one scalar, not an entire layer.

Each update decomposes as

$$
\tau_t=\gamma_t\odot\mu_t,\qquad
\gamma_t=\operatorname{sign}(\tau_t),\qquad
\mu_t=|\tau_t|.
$$

$\odot$ is elementwise multiplication, $|\cdot|$ is elementwise absolute value, and $\operatorname{sign}$ returns $-1,0,+1$.

TIES constructs a trimmed update $\hat{\tau}_t$, elects a coordinatewise sign $\gamma_m$, and averages only the surviving values aligned with that sign:

$$
\begin{aligned}
\hat{\tau}_t&=\operatorname{TrimTopMagnitude}(\tau_t,k),\\
\gamma_m^p&=\operatorname{sign}\left(\sum_{t=1}^{n}\hat{\tau}_t^p\right),\\
\mathcal{A}^p
&=\{t:\hat{\tau}_t^p\ne0,\
          \operatorname{sign}(\hat{\tau}_t^p)=\gamma_m^p\},\\
\tau_m^p&=
\begin{cases}
\displaystyle\frac{\sum_{t\in\mathcal{A}^p}\hat{\tau}_t^p}
{|\mathcal{A}^p|},&|\mathcal{A}^p|>0,\\
0,&|\mathcal{A}^p|=0,
\end{cases}\\
\theta_m&=\theta_0+\lambda\tau_m.
\end{aligned}
$$

$k$ is the **percentage retained**, not the percentage removed. $\lambda$ is a scalar applied to the merged update, not to the full pretrained checkpoint. The explicit empty-set branch makes this idealized statement well-defined; exact sign-cancellation handling in the paper and code requires the distinction described below.

The denominator depends on the coordinate. Thus TIES is not simply a weighted soup with one coefficient per ingredient shared across every tensor.

### Sign election is a magnitude-weighted decision

Define positive and negative mass at coordinate $p$:

$$
M_+^p=\sum_{t:\hat{\tau}_t^p>0}|\hat{\tau}_t^p|,
\qquad
M_-^p=\sum_{t:\hat{\tau}_t^p<0}|\hat{\tau}_t^p|.
$$

Then $\gamma_m^p=\operatorname{sign}(M_+^p-M_-^p)$. A single large update can defeat several smaller opposite-sign updates. For example, the values **0.2, 0.3, -1.2** elect the negative sign and produce a disjoint mean of **-1.2**; a majority vote over models would incorrectly elect positive.

That example is an authored arithmetic illustration, not a reported benchmark.

## How it works

![Figure 1: the complete TIES procedure, from task vectors through magnitude trimming, sign election, and aligned disjoint merging.](_assets/merging_2023_ties-merging/trim-elect-disjoint-merge.svg)

*Original Figure 1.* Colored arrows represent the changes contributed by different fine-tunes. Trimming removes small changes; the green sign vector chooses the direction for each coordinate; only aligned surviving arrows contribute to the final mean. The illustration describes update space; the resulting merged update must still be scaled and added to the common base.

### 1. Align checkpoints and choose which parameters to merge

The input checkpoints must agree on architecture, parameter names, shapes, coordinate meaning, and the base initialization. Equal tensor shapes alone do not ensure meaningful correspondence. Tokenizer/vocabulary changes, reordered class heads, independently permuted hidden units, or different pretrained bases are not repaired by TIES.

The official utilities flatten tensors in **sorted state-dictionary-key order**. With $n$ ingredients, the central data structure is a matrix

$$
T=
\begin{bmatrix}
\tau_1^{\mathsf T}\\
\vdots\\
\tau_n^{\mathsf T}
\end{bmatrix}
\in\mathbb{R}^{n\times d}.
$$

Rows index models; columns index parameter coordinates. Trimming acts separately on each complete row; election and disjoint means reduce across rows at each column.

Important architecture-specific details:

- **Full T5 merging:** preserve the encoder/decoder and vocabulary semantics. The release excludes duplicate encoder/decoder embedding entries while vectorizing, uses the shared embedding as their source when reconstructing, and checks vector-to-state-dictionary round trips. It also reconciles vocabulary-row shapes against the checkpoints. This does not constitute a general vocabulary-alignment method.
- **IA3 merging:** merge updates to the learned activation-scaling vectors while retaining the shared frozen T0-3B backbone. The official IA3 vectors initialize to **ones**, so the update is the learned scaling vector **minus one**, not the raw scaling vector. See the [IA3 recap](peft_2022_ia3-t-few.md) for the underlying adaptation mechanism.
- **CLIP vision merging:** combine the visual encoder while retaining the fixed text encoder and task-compatible text-derived output interface. Datasets have different class sets; a multitask image encoder does not mean averaging arbitrary incompatible classifier rows.
- **Buffers and aliases:** non-floating counters, normalization statistics, and tied parameter storage need an explicit architecture-specific policy. Do not average every state-dictionary entry indiscriminately or mutate aliased ingredient tensors in place.

The resulting model still needs the proper task input format, label strings, or class names at inference. "One multitask model" is not automatic task detection.

### 2. Trim low-magnitude task-vector values

For each task vector independently, rank its $d$ coordinates by $|\tau_t^p|$ and keep the largest fraction $\rho=k/100$. Set the rest to zero:

$$
\hat{\tau}_t^p
=\tau_t^p\,\mathbf{1}\{p\in\mathcal{K}_t\},
$$

where $\mathcal{K}_t$ is the selected set of large-magnitude coordinates. The implementation uses **global selection within a flattened model**, not an independent top-$k$ operation within each layer.

Zeroing an update resets the corresponding fine-tuned value to its pretrained initialization:

$$
\theta_0^p+\hat{\tau}_t^p=\theta_0^p
\quad\text{when }\hat{\tau}_t^p=0.
$$

It does **not** set the deployed pretrained weight to zero. Consequently, "80% of changes removed" does not mean an 80%-sparse deployable network or an automatic sparse-kernel speedup.

![Figure 3: task performance after retaining only the largest task-vector changes.](_assets/merging_2023_ties-merging/trimming-task-vector-redundancy.svg)

*Original Figure 3.* The eleven-task diagnostic supports retaining a small fraction of changes, rather than pruning pretrained weights. The caption describes top-20% retention as comparable to the complete update. The graph should not be read as an exact universal threshold, and the manuscript occasionally refers to this diagnostic with an inconsistent figure number.

### 3. Elect one sign at each coordinate

Sum the **trimmed signed values** over models and take the sign. This is equivalent to comparing total positive versus total negative magnitude, not taking the sign of a count of positive and negative votes.

Election happens after trimming, so redundant values no longer influence the mass comparison. It is also local to each coordinate: a model can contribute at one coordinate and be rejected at another.

The paper's idealized formula returns zero under exact cancellation. It does not completely specify a nonzero tie-breaking policy for that case. An all-zero column is simpler: it should remain an unchanged base coordinate.

### 4. Take a disjoint mean, not a mean over all models

Discard every trimmed zero and every nonzero value whose sign disagrees with the elected sign. Average the remaining values using their **own count**.

For example, after trimming, values **6, 0, 0** produce **6**, not **2**. Values **6, 2, -3** elect positive and produce **4**, not their ordinary mean of **5/3**. The first example isolates denominator dilution; the second isolates sign filtering.

"Disjoint" refers to separating aligned from conflicting contributions at each parameter. It does not mean that tasks are assigned disjoint layers or that only one model may contribute.

### 5. Scale the merged update and reconstruct one checkpoint

The final operation is

$$
\theta_m=\theta_0+\lambda\tau_m.
$$

$\lambda=0$ recovers the base, and $\lambda=1$ applies the disjoint-mean update without further scaling. A larger $\lambda$ may compensate for changes in update magnitude induced by merging; it does not have the same numerical interpretation as Task Arithmetic's scaling of a **sum**.

In the special case where every coordinate is retained and all nonzero ingredient updates agree in sign, TIES reduces to an ordinary task-vector mean only if all models contribute nonzero values at those coordinates. With zeros, the disjoint denominator can still differ from the ordinary mean.

The method is not guaranteed to preserve every ingredient's function. Coordinatewise mixtures and post-scaling can lie outside the set represented by a global convex combination of checkpoints.

### 6. A complete small example

Consider three four-coordinate updates. For this **authored exact-top-50% illustration**, retain precisely two coordinates per row, breaking equal-magnitude ties by lower coordinate index:

| Ingredient | Original update | Trimmed update |
|---|---|---|
| Task 1 | $(8,2,-1,0.1)$ | $(8,2,0,0)$ |
| Task 2 | $(-3,4,0,0.2)$ | $(-3,4,0,0)$ |
| Task 3 | $(1,-1,6,0.3)$ | $(1,0,6,0)$ |

The signed column sums are $(6,6,6,0)$, so the nonzero elected signs are positive. Aligned values yield

$$
\tau_m=
\left(
\frac{8+1}{2},
\frac{2+4}{2},
6,
0
\right)
=(4.5,3,6,0).
$$

At $\lambda=1$, add this vector to $\theta_0$. An ordinary mean of the untrimmed updates instead gives $(2,5/3,5/3,0.2)$. The exact-top selection in this example is intentional; the released threshold implementation can retain extra coordinates, as described next.

### 7. Paper-level pseudocode and released-code edge cases

```text
Input: common base theta0, aligned checkpoints theta[1..n],
       retained percentage k, update scale lambda

for each task t:
    delta[t] = flatten(theta[t] - theta0)
    trimmed[t] = keep largest-magnitude k percent of delta[t]

for each coordinate p:
    sign[p] = sign(sum_t trimmed[t,p])
    selected = nonzero trimmed[t,p] with the elected sign
    merged_delta[p] = mean(selected) if selected is nonempty else 0

return theta0 + lambda * unflatten(merged_delta)
```

This is the mathematical procedure with neutral zero-sign handling, not a claim that every implementation produces identical boundary behavior.

**The pinned `topk_values_mask` is threshold-based.** If the supplied value exceeds one it divides by 100. It then computes

$$
q=\lfloor d\rho\rfloor,\qquad
b=d-q,\qquad
a_t=\operatorname{kthSmallest}(|\tau_t|,b),
\qquad
\hat{\tau}_t^p=\tau_t^p\mathbf{1}\{|\tau_t^p|\ge a_t\},
$$

where `kthSmallest` is **one-indexed**. For distinct magnitudes and $0\le q<d$, this retains **$q+1$ entries**, not exactly $q$. Ties at the threshold can retain still more. For example, the magnitudes $(1,2,3,4,5)$ with `K=20` retain both 4 and 5, while an exact top-20% rule retains only 5.

The effect is tiny for a very large dense vector with distinct values, but important in small tests or tie-heavy tensors. The helper also does not implement clean endpoint semantics: zero retention can keep a maximum-magnitude value, while full retention requests the invalid zeroth order statistic. `K=1` is interpreted as fraction one, not 1%. A robust new implementation should define these endpoints explicitly, but reproducing this snapshot requires acknowledging its actual behavior.

**The pinned sign resolver fills zero signs globally.** After computing
$s^p=\operatorname{sign}(\sum_t\hat{\tau}_t^p)$, it computes

$$
g=\operatorname{sign}\left(\sum_{p=1}^{d}s^p\right)
$$

and replaces zero $s^p$ with $g$. This is a majority over the nonzero **coordinate sign decisions**, not a new magnitude-weighted vote across models.

The disjoint selection then uses the condition `value > 0` when the resolved sign is positive, and `value < 0` otherwise. Therefore, if the global sign is also tied and remains zero, an exact-cancellation column selects its **negative** entries. An entirely zero column still produces zero because no entries are selected and the denominator is clamped to at least one.

These details matter when writing fixtures or comparing implementations. The main scientific rule is mass-based election and a nonzero disjoint mean; exact cancellation, order-statistic rounding, and threshold ties are separate reproduction choices.

### 8. Data flow and resource complexity

```mermaid
flowchart TD
    P["Common pretrained base"] --> D["Subtract base from each task checkpoint"]
    F["Compatible task fine-tunes"] --> D
    D --> T["Trim small changes within each task vector"]
    T --> E["Sum signed updates per coordinate"]
    E --> S["Elect direction by total magnitude"]
    T --> A["Retain nonzero updates with elected direction"]
    S --> A
    A --> M["Mean over surviving contributors per coordinate"]
    M --> L["Scale merged update by lambda"]
    P --> R["Add update to base; reconstruct tied tensors"]
    L --> R
    R --> I["One multitask model at inference"]
    V["Optional validation set"] -.-> H["Choose retention and scale"]
    H -.-> T
    H -.-> L
```

*Self-authored reconstruction.* Task labels or prompts still choose the appropriate prediction interface. Validation selects hyperparameters when available; the core arithmetic does not backpropagate through training data.

After trimming, sign election and aggregation require $O(nd)$ arithmetic. Selecting the threshold can use an order-statistic algorithm; fully sorting every row would instead cost $O(nd\log d)$. The released implementation materializes the $n\times d$ stack and makes additional copies/masks, so practical working memory exceeds one model.

One could implement a two-pass streaming form: first accumulate trimmed signed sums; then, with elected signs fixed, revisit trimmed ingredients to accumulate aligned sums and counts. This is an implementation consequence, not the memory behavior of the supplied script. It trades rereading/recomputing ingredients for $O(d)$ accumulators.

The finalized checkpoint has the original model architecture and one-model inference cost. Sparse task updates do not imply sparse deployed weights, fewer dense-layer FLOPs, or ensemble inference.

## Training / data

### Ingredient objectives and inference format

The merge itself has no training loss. Ingredient models are trained on their tasks, and some analysis variants use additional multitask training to estimate signs.

For prompted text input $x$ and correct target string $y=(y_1,\ldots,y_L)$, the usual conditional language-model objective is

$$
\mathcal{L}_{\mathrm{text}}(\theta)
=-\sum_{\ell=1}^{L}
\log P_\theta(y_\ell\mid x,y_{<\ell}).
$$

$L$ is the target length. Appendix C.6 evaluates by **rank classification**: score each candidate label/answer string under the model and choose the highest-probability candidate. With no length normalization, a candidate $c$ with tokens $y^{(c)}$ is scored by

$$
s_c(x)=\sum_{\ell=1}^{L_c}
\log P_\theta(y_\ell^{(c)}\mid x,y_{<\ell}^{(c)}).
$$

The pinned T5/IA3 configurations set `length_normalization=false`. This is not arbitrary free-form generation followed by a semantic grader, and changing the prompt, candidate strings, or length normalization can change the result.

For visual classification, the trained image features and fixed text-derived class interface produce logits $z_c(x)$. The classification objective has the usual form

$$
\mathcal{L}_{\mathrm{vision}}
=-\log
\frac{\exp(z_y(x))}
{\sum_{c=1}^{C}\exp(z_c(x))},
$$

where $C$ is the task's number of classes and $y$ the correct class. The TIES study reuses the vision checkpoints from the Task Vectors release instead of claiming a newly specified end-to-end vision training recipe.

### IA3 on T0-3B: eleven tasks

Section 6 uses [IA3](peft_2022_ia3-t-few.md) on the shared **T0-3B** backbone. The eleven evaluated tasks are:

- **RTE and CB:** natural language inference.
- **ANLI R1, R2, R3:** three separately evaluated adversarial-inference rounds.
- **Winogrande and WSC:** coreference resolution.
- **WiC:** word-in-context disambiguation.
- **COPA, HellaSwag, Story Cloze:** completion/commonsense-choice tasks.

Counting ANLI's three rounds separately gives eleven. Training uses the task train splits. Public Pool of Prompts (**P3**) templates turn labels into answer strings; each dataset's reported score is the **median across templates**, followed by the cross-task average. A prompt median is not a mean across random training seeds.

Appendix C.6 reports learning rate **$10^{-4}$**, effective training batch **16**, evaluation batch **32**, early-stopping patience **10**, and no learning-rate scheduler or weight decay for IA3 training. The frozen backbone is shared; only activation-scaling parameters are task-specific and merged.

### Fully fine-tuned T5-base and T5-large: seven tasks

The seven ingredient tasks are **PAWS, QASC, QuaRTz, Story Cloze, WikiQA, Winogrande, and WSC**. They cover paraphrase identification, multiple-choice/question answering, sentence completion, and coreference. These are not the seven GLUE tasks, despite an inconsistent appendix description near a hyperparameter plot.

Appendix C.6 specifies:

| Setting | Manuscript recipe |
|---|---|
| Maximum training length | 75,000 steps. |
| Effective batch | 1,024. |
| Learning rate | $10^{-4}$. |
| Early stopping | Patience of five evaluation checkpoints. |
| Precision | bfloat16 training. |
| Maximum input sequence length | 128 tokens. |
| Schedule and weight decay | No learning-rate scheduler; no weight decay. |

The pinned full-T5 configuration specifies **AdamW**. It uses per-device batch **256** and gradient accumulation **4**; total effective batch also depends on the GPU count. The configuration is useful evidence of optimizer implementation, not a replacement for the manuscript's stated effective batch.

### CLIP visual encoders: eight tasks

The vision ingredients use **ViT-B/32** and **ViT-L/14** CLIP visual encoders, fine-tuned while keeping the text encoder fixed. The eight datasets are **SUN397, Cars, RESISC45, EuroSAT, SVHN, GTSRB, MNIST, and DTD**, covering scenes, objects, remote sensing, digits, traffic signs, and textures.

The paper obtains these fine-tuned checkpoints from [Task Vectors](https://github.com/mlfoundations/task_vectors#checkpoints). Exact vision-training reproduction should therefore pin that upstream artifact and recipe rather than extrapolate T5's optimizer, learning rate, or sequence-length settings to CLIP.

### Out-of-domain evaluation

The merged seven-task T5 models are evaluated on **CosmosQA, Social IQA, QuAIL, WiC, COPA, and HellaSwag**. These six datasets are held out from the seven-task merging pool; they are not unseen by every possible upstream pretrained model in the world.

The reported quantity is a macro-average of task performances, not accuracy after pooling all examples. The main paper's compact OOD table appears with **Figure 5**; Appendix **Tables 8 and 9** give task-level values.

### Hyperparameters with and without validation

For the fixed recipe, use

$$
k=20,\qquad
\text{mass-based sign election},\qquad
\text{disjoint mean},\qquad
\lambda=1.
$$

The method does not choose these values without evidence: Appendix C.4 develops the recipe on the **eleven IA3 tasks**, searching retained percentages **$\{10,20,30\}$** and $\lambda$ from **0.8 to 3.0 in steps of 0.1**. Retention 20% is selected; scales **0.9, 1.0, 1.1** perform equivalently there, and one is chosen for simplicity.

"Without validation" consequently means **no target-setting validation tuning** after transferring that recipe to full-T5 and CLIP merging, not that no validation data was used anywhere in its development. The main Table 1 leaves the no-validation IA3 entry blank because that setting helped select the recipe. Appendix Table 3 does show additional IA3 fixed-recipe numbers; they should not be described as a clean held-out recipe-transfer experiment.

Task Arithmetic's fixed comparison uses **$\lambda=0.4$** on its **sum** of task vectors. Its tuned comparisons search the scale on validation data. Comparing the same numerical $\lambda$ across a sum and a coordinate-dependent mean would not make their update magnitudes equivalent.

The repository README's example TIES command encodes
`topk20_mass_dis-mean_linear+0.8+2.51+0.1`, which searches approximately **0.8 through 2.5**, using NumPy's exclusive upper endpoint and rounding trial scales to one decimal place in the driver. That is an example command, not the appendix's entire recipe-development grid.

### Released defaults are not exact experimental logs

The pinned IA3 JSON defaults differ from Appendix C.6: they use training batch **8** with accumulation **16**, evaluation batch **16**, maximum sequence length **512**, and early-stopping patience **5**. Its total effective batch is the per-device batch times accumulation times GPU count; it is not the manuscript's effective batch 16. The T5 JSON also exposes runtime choices that can be overridden on the command line.

These differences should be recorded when reproducing a run, not silently harmonized. The README's short training demonstration with two batches is a smoke-test-style invocation, not the paper's training budget.

The official setup also requires local checkpoint paths, the saved datasets/prompts, and separately obtained Story Cloze data. The paper's historical dataset-license summary is not a current license determination; check each dataset's present distribution terms before downloading or redistributing it.

### Compute accounting

Appendix C.1 reports **NVIDIA A6000 GPUs with 48 GB memory**. Single-task IA3 models take approximately **one to two hours each**; the multitask IA3 vector takes about **24 hours on four GPUs**. T5-base/large task runs range from **15 minutes to two hours**, with about **eight hours** for the multitask checkpoint.

The authors report evaluation taking **less than two minutes** in their full-T5/ViT merge experiments, while evaluating IA3 across eleven tasks and multiple prompt templates takes about **one hour**. These are reported setup-dependent timings, not guaranteed end-to-end merge latency on arbitrary hardware. Ingredient training, checkpoint I/O, arithmetic, hyperparameter search, and final evaluation are distinct costs.

## Results

### Main comparison: gains with validation, a real fixed-recipe failure

Values below reproduce the **raw main Table 1 scores**, omitting its bracketed deltas where those deltas are inconsistent. Each number is the average performance for that model's task set, not a single common dataset or one normalized scale across all five columns.

| Method | Validation tuning | IA3 / T0-3B | T5-base | T5-large | ViT-B/32 | ViT-L/14 |
|---|---|---:|---:|---:|---:|---:|
| Task-specific fine-tunes | Reference | 71.4 | 82.8 | 88.8 | 90.5 | 94.2 |
| Multitask training | Reference | 73.1 | 83.6 | 88.1 | 88.9 | 93.5 |
| Simple averaging | No | - | 65.9 | 59.6 | 65.8 | 79.6 |
| Task Arithmetic | No | - | 73.2 | 73.5 | 60.4 | 83.3 |
| TIES | No | - | 69.7 | 74.4 | 72.4 | 86.0 |
| Fisher merging | Yes | 62.2 | 68.9 | 64.6 | 68.3 | 82.2 |
| RegMean | Yes | 58.0 | 71.2 | 73.2 | 71.8 | 83.7 |
| Task Arithmetic | Yes | 63.9 | 73.2 | 73.3 | 70.1 | 84.5 |
| TIES | Yes | 66.4 | 73.9 | 76.9 | 73.6 | 86.0 |

*Source: Table 1, arXiv v2. Scores are expressed in percentage-point-style units. Dashes preserve entries not reported in that table.*

With validation, the improvements over the strongest merging baseline are **2.5, 0.7, 3.6, 1.8, and 1.5 points** for IA3, T5-base, T5-large, ViT-B/32, and ViT-L/14 respectively. The strongest comparator changes by column: for example, ViT-B/32's strongest baseline is RegMean, not Task Arithmetic. The paper's approximately **2.3-point NLP** and **1.7-point vision** aggregate claims summarize these columnwise comparisons rather than one universal task metric.

The fixed recipe is not universally better. T5-base TIES scores **69.7**, below the main table's **73.2** Task Arithmetic value. T5-large and both vision settings improve over their best no-validation baseline, but all main TIES results still trail the task-specific reference averages and multitask-trained references.

**Source inconsistencies worth preserving rather than hiding:**

- Main Table 1 prints the T5-base fixed-recipe TIES delta as **-3.2**, but its displayed raw scores **69.7 versus 73.2** imply **-3.5**.
- Appendix Table 4 instead prints **73.9** for fixed-recipe T5-base Task Arithmetic. Its seven listed task cells average to approximately **73.94**, consistent with that appendix value and a **-4.2-point** gap from TIES, not either main-table delta.
- Therefore, this recap attributes the main scores to Table 1 and the detailed appendix scores to Table 4; it does not invent a single reconciled result. Both sources agree on the substantive fixed-recipe failure for T5-base.

Fisher merging uses diagonal Fisher information to weight coordinates, and RegMean uses layerwise activation inner-product statistics and a least-squares objective. They require information beyond the ingredient checkpoint weights in their usual setup; TIES's fixed arithmetic does not. This is an information-access distinction as well as a performance comparison.

### Full-T5 task-level trade-offs

The following selected rows come from **Appendix Tables 4 and 5**, using validation-tuned merges. They show where an improved macro-average hides regressions on particular tasks.

| T5-base method | PAWS | QASC | QuaRTz | Story Cloze | WikiQA | Winogrande | WSC | Average |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Task-specific fine-tunes | 94.3 | 98.3 | 80.4 | 84.7 | 95.5 | 64.1 | 62.5 | 82.8 |
| Multitask training | 94.0 | 97.9 | 82.5 | 86.7 | 95.0 | 64.1 | 65.3 | 83.6 |
| Task Arithmetic | 73.4 | 93.3 | 67.1 | 71.7 | 94.1 | 52.9 | 59.7 | 73.2 |
| TIES | 79.3 | 88.6 | 71.8 | 72.9 | 82.5 | 61.3 | 61.1 | 73.9 |

*Source: Appendix Table 4. TIES improves the average while losing to Task Arithmetic on QASC and WikiQA.*

| T5-large method | PAWS | QASC | QuaRTz | Story Cloze | WikiQA | Winogrande | WSC | Average |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Task-specific fine-tunes | 94.4 | 98.9 | 87.8 | 90.8 | 96.0 | 74.7 | 79.2 | 88.8 |
| Multitask training | 94.2 | 98.5 | 89.3 | 92.0 | 95.4 | 73.5 | 73.6 | 88.1 |
| Task Arithmetic | 77.8 | 96.0 | 78.6 | 86.4 | 59.1 | 62.3 | 52.8 | 73.3 |
| TIES | 81.5 | 96.2 | 80.1 | 83.6 | 64.9 | 66.5 | 65.3 | 76.9 |

*Source: Appendix Table 5. TIES's largest visible recovery over Task Arithmetic here is WSC, but Story Cloze is worse.*

### Vision: the stronger mean is not a per-task guarantee

| ViT-B/32 method | SUN397 | Cars | RESISC45 | EuroSAT | SVHN | GTSRB | MNIST | DTD | Average |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Task-specific fine-tunes | 75.3 | 77.7 | 96.1 | 99.7 | 97.5 | 98.7 | 99.7 | 79.4 | 90.5 |
| RegMean, validation | 65.3 | 63.5 | 75.6 | 78.6 | 78.1 | 67.4 | 93.7 | 52.0 | 71.8 |
| TIES, validation | 64.8 | 62.9 | 74.3 | 78.9 | 83.1 | 71.4 | 97.6 | 56.2 | 73.6 |

*Source: Appendix Table 6. Relative to the strongest average baseline, TIES gains on several tasks but loses on SUN397, Cars, and RESISC45.*

| ViT-L/14 method | SUN397 | Cars | RESISC45 | EuroSAT | SVHN | GTSRB | MNIST | DTD | Average |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Task-specific fine-tunes | 82.3 | 92.4 | 97.4 | 100.0 | 98.1 | 99.2 | 99.7 | 84.1 | 94.2 |
| Task Arithmetic, validation | 74.1 | 82.1 | 86.7 | 93.8 | 87.9 | 86.8 | 98.9 | 65.6 | 84.5 |
| TIES, validation | 76.5 | 85.0 | 89.4 | 95.9 | 90.3 | 83.3 | 99.0 | 68.8 | 86.0 |

*Source: Appendix Table 7. GTSRB is a counterexample to per-task dominance over Task Arithmetic.*

For the IA3 eleven-task setting, Appendix Table 3 similarly has a higher overall TIES score (**66.4 versus 63.9** for tuned Task Arithmetic) but lower scores on some tasks, including COPA (**81.7 versus 87.5**) and Story Cloze (**90.3 versus 95.3**). Sign filtering resolves one source of interference; it is not preservation of every source task.

### Out-of-domain generalization

| Method | T5-base, six-task average | T5-large, six-task average |
|---|---:|---:|
| Pretrained / zero-shot | 31.1 | 27.6 |
| Simple averaging | 31.7 | 30.4 |
| Fisher merging | 33.8 | 32.0 |
| RegMean | 34.3 | 36.0 |
| Task Arithmetic | 31.9 | 32.3 |
| TIES | 35.3 | 40.4 |

*Source: compact OOD table accompanying Figure 5. Appendix Tables 8 and 9 provide task-level results.*

TIES improves over RegMean by **1.0 point** for T5-base and **4.4 points** for T5-large. These are absolute differences, not relative percentage improvements.

There is a second manuscript inconsistency: **Appendix Table 9 gives T5-large Task Arithmetic as 33.3**, while the compact table gives **32.3**. Its listed task cells average to approximately **33.28**, supporting the appendix aggregate. RegMean remains the strongest baseline in either version, so the TIES-versus-strongest-baseline conclusion is unchanged.

The TIES task-level OOD results also expose uneven transfer:

| Merged model | CosmosQA | Social IQA | QuAIL | WiC | COPA | HellaSwag | Average |
|---|---:|---:|---:|---:|---:|---:|---:|
| T5-base TIES | 21.9 | 25.0 | 25.7 | 50.0 | 65.6 | 23.8 | 35.3 |
| T5-large TIES | 31.2 | 43.8 | 26.6 | 59.4 | 59.4 | 21.9 | 40.4 |

*Source: Appendix Tables 8 and 9. The averages are taken from the paper, not recomputed to extra precision from rounded cells.*

### More tasks still cause degradation

Section 6 normalizes each task's merged accuracy by its individual fine-tuned accuracy:

$$
\operatorname{NormalizedScore}(\mathcal{S})
=\frac{1}{|\mathcal{S}|}
\sum_{t\in\mathcal{S}}
\frac{\operatorname{Acc}_t(\theta_{\mathrm{merge},\mathcal{S}})}
{\operatorname{Acc}_t(\theta_t)}.
$$

$\mathcal{S}$ is the subset of tasks merged and evaluated; $\theta_t$ is task $t$'s individually fine-tuned model. A value near one indicates matching the task-specialist reference on average, not 100% accuracy.

![Figure 6: normalized performance as the number of merged T5-large tasks increases.](_assets/merging_2023_ties-merging/scaling-number-of-tasks.svg)

*Original Figure 6.* TIES declines less rapidly than Task Arithmetic and simple averaging, but still loses performance as the number of tasks increases. Appendix C.5 specifies sampling at most ten distinct subsets per task count from the seven-task T5 setup; a later sentence there says eight tasks, an inconsistent count. The main setup, combination formula, and plotted maximum of seven support the seven-task interpretation.

With two tasks, TIES and Task Arithmetic are near the individually fine-tuned reference; the paper describes simple averaging as roughly **10% lower normalized performance** in this diagnostic (Section 6). Curves and subset scatter do not establish improvement for every possible task combination.

### Same-task checkpoint merging and initialization transfer

The first experiment merges **ten BERT-base checkpoints per target task** from Hugging Face, following the Fisher Merging setup:

| Same-task merge | RTE | MRPC | WNLI |
|---|---:|---:|---:|
| Averaging | 59.9 | 78.2 | 56.3 |
| Fisher | 65.7 | 81.4 | 52.1 |
| Ensembling | 70.8 | 86.0 | 45.1 |
| Task Arithmetic | 71.8 | 86.0 | 59.2 |
| TIES | 72.2 | 86.8 | 58.8 |

*Source: table displayed with Figure 7. TIES wins RTE/MRPC but loses narrowly to Task Arithmetic on WNLI. This experiment's ensemble result is not a general statement that weight merging beats all ensembles.*

The second experiment constructs a better **starting point for further fine-tuning**. From eight GLUE task checkpoints, it merges the seven other tasks, excludes the downstream target, then fine-tunes on that target:

| Initialization before target fine-tuning | RTE | MRPC | WNLI |
|---|---:|---:|---:|
| Original pretrained model | 66.4 | 81.8 | 56.3 |
| Average merge | 75.8 | 86.5 | 56.3 |
| Task Arithmetic merge | 78.3 | 86.2 | 50.7 |
| TIES merge | 80.1 | 88.0 | 54.9 |

*Source: table displayed with Figure 8. The source pool is WNLI, SST-2, RTE, QNLI, MRPC, CoLA, MNLI, and QQP; the chosen target is removed before merging.*

This is an additional-training setting, unlike direct deployment of the main multitask merge. TIES gives the best RTE/MRPC initialization here but does not beat averaging on WNLI.

### Component ablations and oracle signs

| Variant | T5-base validation | IA3 validation |
|---|---:|---:|
| Full TIES | 74.5 | 70.7 |
| Without trimming | 73.0 | 70.6 |
| Without sign election | 73.1 | 69.6 |
| Without disjoint mean | 72.6 | 67.5 |
| Without scale tuning | 72.0 | 65.5 |

*Source: Figure 12's ablation table and Section 7.3. These are validation-set scores, not replacements for the main Table 1 test averages.*

Removing election while keeping a disjoint mean means averaging **all nonzero** trimmed values. Removing the disjoint mean retains filtering but includes the resulting zeros in an ordinary denominator. Removing scale tuning sets $\lambda=1$.

Disjoint averaging and scale tuning have particularly large effects in these tests. Trimming alone has only a **0.1-point** IA3 validation effect here, so "all steps help" should not be embellished into equally large or statistically established effects. The manuscript does not provide confidence intervals for every table difference.

Section 7.2 also flips signs of large versus small task-vector entries, averaged over three independent runs. Flipping the largest 20%-30% causes substantial performance loss, while flipping the remaining smaller entries has much less effect. This is evidence that update directions matter, not proof that mass election always chooses the multitask-optimal direction.

| IA3 sign-estimation variant | Average score |
|---|---:|
| Ordinary TIES | 66.4 |
| Signs from multitask training, 32 examples per task, base initialization | 66.5 |
| Signs from multitask training, 32 examples per task, mean-merge initialization | 67.7 |
| Oracle signs from full multitask training | 72.0 |
| Fully multitask-trained model | 73.1 |
| Individually fine-tuned task specialists | 71.4 |

*Source: Figure 11 and Appendix Table 2. The additional training supplies the elected sign vector; merging still draws magnitudes from task ingredients.*

The oracle gain is **5.6 points** over ordinary TIES, closing much of the gap to multitask training. It is not a training-free result available without access to the multitask model.

The few-shot mean-initialized result **67.7 minus 66.4 equals 1.3 points**. Appendix Table 2 prints a bracketed **+1.2**, whereas its prose describes +1.3; the raw scores support +1.3. "Scratch" in that table means beginning the adaptation from the shared model's ordinary initialization, not training a 3B-parameter backbone from random weights.

## Limitations & follow-ups

### Conditions and failure modes

1. **Common initialization and architecture are fundamental assumptions.** Appendix A explicitly identifies these constraints. TIES has no built-in permutation alignment, architectural conversion, tokenizer reconciliation, or repair for incompatible label heads.

2. **Magnitude is a heuristic for importance.** A small update can still matter. Global trimming can allocate uneven density across layers and tensors, and the best retention rate depends on update distributions. The paper itself cautions that the hyperparameter curve need not transfer unchanged.

3. **Mass election is not a multitask oracle.** It favors larger aggregate movements and can discard changes needed by a minority task. Coordinatewise sign agreement does not capture nonlinear interactions between parameters. Oracle-sign results show substantial room for improvement.

4. **The main merge still loses specialist performance.** The main averages are below the individual and multitask references, and the gap grows with task count. Improved macro-average does not imply preservation of every task; WikiQA, GTSRB, and WNLI examples above make this concrete.

5. **The no-validation recipe is transferred, not universally optimal.** It was developed with IA3 validation evidence, and T5-base is a visible failure case. Calling it parameter-free or claiming that it always beats tuned alternatives would overstate the evidence.

6. **Endpoint and tie semantics matter in software.** Exact-top selection, inclusive threshold selection, zero-sign resolution, and nonzero denominator counting are different choices. Record actual retained density and state how exact cancellation is handled before comparing outputs.

7. **No extra training does not mean no construction cost or data access in every setting.** Validation tuning evaluates models, Fisher/RegMean need extra statistics in their standard forms, and oracle/few-shot signs and better-initialization experiments include additional training. These must not be conflated with the fixed arithmetic recipe.

8. **A sparse update is not a compressed inference graph.** TIES primarily saves deployment multiplicity: one model rather than separate specialists. It does not establish dense-model speedups, calibration improvements, or an instruction-following/safety-preservation guarantee.

9. **Checkpoint selection remains open.** Appendix A notes uncertainty about choosing which models to merge for a desired domain. More ingredients are not automatically better, and model provenance and compatible training interfaces matter.

10. **Theoretical understanding is limited.** The paper offers diagnostics and empirical results, not a theorem guaranteeing low loss after trimming/sign election. The relationship between weight disentanglement, mode connectivity, and reliable merging remains an open direction.

### How it relates to neighboring methods

**Model Soups** ([local recap](merging_2022_model-soups.md)) averages compatible fine-tunes, with validation-guided greedy ingredient selection as its central method. TIES instead filters values coordinatewise, elects signs, and changes each coordinate's averaging denominator. The two address related consolidation problems but are not interchangeable algorithms.

**Task Arithmetic** ([Ilharco et al.](https://arxiv.org/abs/2212.04089)) makes task vectors explicit and adds scaled updates to a base. TIES retains that shared-base representation but alters the aggregation to reduce dilution and cancellation. Its scale multiplies a disjoint mean rather than an unfiltered sum.

**Fisher merging** ([Matena and Raffel](https://arxiv.org/abs/2111.09832)) uses a local importance approximation based on Fisher information. **RegMean** ([Jin et al.](https://arxiv.org/abs/2212.09849)) fits layerwise merged transformations using activation statistics. TIES is attractive when only compatible checkpoint weights and a reusable recipe are available; the information requirements differ.

**DARE** ([Yu et al.](https://arxiv.org/abs/2311.03099)), a subsequent update-sparsification method, randomly drops and rescales task-vector entries before composition. This differs from magnitude trimming and can be used in a broader merging pipeline; it is not part of the original TIES algorithm.

**IA3** ([local recap](peft_2022_ia3-t-few.md)) supplies the parameter-efficient ingredients in this paper. TIES is not a new adapter architecture and does not inherently depend on IA3; it is tested on full-model and PEFT checkpoints.

## Links

- **arXiv:** [abs, v2](https://arxiv.org/abs/2306.01708v2) | [HTML, v2](https://arxiv.org/html/2306.01708v2) | [PDF, v2](https://arxiv.org/pdf/2306.01708v2).
- **Code:** [official repository](https://github.com/prateeky2806/ties-merging) | [inspected snapshot](https://github.com/prateeky2806/ties-merging/tree/44e7891fc84f3de7e4caa52664cd864ca3715e91).
- **Implementation entry points:** [vectorization, trimming, sign resolution, disjoint merge](https://github.com/prateeky2806/ties-merging/blob/44e7891fc84f3de7e4caa52664cd864ca3715e91/src/utils/merge_utils.py) | [merge/evaluation driver](https://github.com/prateeky2806/ties-merging/blob/44e7891fc84f3de7e4caa52664cd864ca3715e91/src/ties_merging.py) | [IA3 implementation](https://github.com/prateeky2806/ties-merging/blob/44e7891fc84f3de7e4caa52664cd864ca3715e91/src/model/ia3.py).
- **Training configurations:** [T5-base](https://github.com/prateeky2806/ties-merging/blob/44e7891fc84f3de7e4caa52664cd864ca3715e91/configs/t5_base.json) | [IA3](https://github.com/prateeky2806/ties-merging/blob/44e7891fc84f3de7e4caa52664cd864ca3715e91/configs/ia3_base.json). Pin run overrides as well as files.
- **Hugging Face:** [T0-3B base model](https://huggingface.co/bigscience/T0_3B) | [P3 dataset collection](https://huggingface.co/datasets/bigscience/P3). The official README links the separate IA3 checkpoint release; no dedicated paper-wide Hugging Face checkpoint collection is required to understand the method.
- **Project page:** [official README and release instructions](https://github.com/prateeky2806/ties-merging#readme).
- **Upstream vision checkpoints:** [Task Vectors](https://github.com/mlfoundations/task_vectors#checkpoints).
- **Blog posts:** no secondary blog used as a source.
- **Talks / videos:** no separate recording used as a source.
- **OpenReview / venue page:** [NeurIPS 2023 OpenReview record](https://openreview.net/forum?id=xtaX3WyCj1).
- **Papers-with-Code:** not used as a primary source.
- **Original figure sources:** [Figure 1](https://arxiv.org/html/2306.01708v2/ties-merging12.svg), [Figure 2](https://arxiv.org/html/2306.01708v2/diagram_conflict1.svg), [Figure 3](https://arxiv.org/html/2306.01708v2/topk.svg), [Figure 6](https://arxiv.org/html/2306.01708v2/t5-large_num_tasks.svg).
- **Related local recaps:** [Model Soups](merging_2022_model-soups.md), [IA3 / T-Few](peft_2022_ia3-t-few.md), [T5](backbone_2019_t5-prefix-lm.md), [BERT](bert-encoder_2018_bert-pretraining.md).
- **Related / successor papers:** [Task Arithmetic](https://arxiv.org/abs/2212.04089), [Fisher merging](https://arxiv.org/abs/2111.09832), [RegMean](https://arxiv.org/abs/2212.09849), [DARE](https://arxiv.org/abs/2311.03099).

**BibTeX:**

```bibtex
@inproceedings{yadav2023tiesmerging,
  title = {{TIES}-Merging: Resolving Interference When Merging Models},
  author = {Prateek Yadav and Derek Tam and Leshem Choshen
            and Colin Raffel and Mohit Bansal},
  booktitle = {Thirty-seventh Conference on Neural Information
               Processing Systems},
  year = {2023},
  url = {https://openreview.net/forum?id=xtaX3WyCj1}
}
```
