# IA3 and T-Few: Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning - Liu et al., 2022

> **arXiv:** [2205.05638v2](https://arxiv.org/abs/2205.05638v2) (26 August 2022; first posted 11 May 2022) | **Venue:** NeurIPS 2022, volume 35, pages 1950-1965 | **Authors:** Haokun Liu, Derek Tam, Mohammed Muqeeth, Jay Mohta, Tenghao Huang, Mohit Bansal, Colin Raffel; the first three contributed equally | **Affiliation:** Department of Computer Science, University of North Carolina at Chapel Hill.

## TL;DR

IA3, styled $(\mathrm{IA})^3$ in the paper, freezes a Transformer and learns vectors that rescale attention keys, attention values, and feed-forward intermediate features; it changes neither sequence length nor the dimensions of the backbone. **T-Few is the larger recipe**, combining IA3 with an instruction-trained T0 backbone, multitask pretraining of the scaling vectors, and language-modeling, incorrect-answer unlikelihood, and length-normalized answer-ranking losses. The 11B recipe achieves **72.4%** on the paper's held-out-task aggregate versus **66.6%** for GPT-3 175B ICL (Table 1), and **75.8%** versus the **73.5%** supplied human baseline on RAFT (Table 2). Its often-quoted roughly **1,000-fold inference FLOP advantage** is a particular cross-model, repeated-demonstration cost estimate, not a measured latency speedup; Appendix H also documents a Banking77 exception to the otherwise fixed RAFT recipe.

## Problem & motivation

### Few examples need not imply in-context learning

In-context learning, or ICL, places labeled demonstrations in the input and asks the pretrained model to continue with the query's answer. It does not update weights, can switch tasks immediately, and naturally supports different tasks in one batch. However, the demonstrations consume context, processing them costs compute, and results can depend strongly on their order and formatting.

Ordinary fine-tuning instead pays an optimization cost once, then predicts without replaying the examples. Its drawback is the need to update, retain optimizer state for, and potentially store a separate copy of the entire model for each task. Parameter-efficient fine-tuning, or PEFT, offers a middle ground: share a frozen backbone and train a small task-specific state.

The paper asks whether this middle ground is actually preferable in the **few-shot** setting, not merely when large fine-tuning datasets are available. Its target is a reusable recipe with a fixed training budget and hyperparameters, rather than a method that secretly needs a large validation set to select its best configuration.

### The adaptation mechanism must also suit serving

The design goals in Section 3.3 are a small task-specific parameter budget, strong few-shot accuracy, and convenient mixed-task batches. Updating a separate dense model for each task satisfies none of the sharing goals. [Prompt tuning](softtoken_2021_prompt-tuning.md) and [prefix-tuning](softtoken_2021_prefix-tuning.md) share the base model and vary task-specific vectors, but introduce extra input or attention positions.

IA3 instead rescales existing channels. A batch can share all expensive matrix multiplications and use a different short vector for each example. For a single deployed task, the scaling can alternatively be folded into existing weights, eliminating even the additional elementwise multiplications.

These are implementation advantages, not a claim that mixed-task serving is mathematically impossible with [LoRA](peft_2021_lora.md) or other adapters. Task-indexed low-rank operations can also be batched with suitable kernels. The paper's argument is about the simplicity of its activation-scaling construction.

## Key idea

### Learn which existing features to inhibit or amplify

For an activation tensor $X\in\mathbb R^{T\times d}$, IA3 introduces a learned vector $\ell\in\mathbb R^d$ and computes

$$
\widetilde X_{t,j}=X_{t,j}\ell_j.
$$

Here $T$ is the sequence length, $d$ the feature dimension, and the same vector is broadcast over token positions. Different layers, attention modules, and tasks receive different vectors. The entries are unrestricted trainable real numbers: they are not probabilities, binary masks, or necessarily positive gates.

All vectors start at $\ell=\mathbf 1$, so adding fresh IA3 modules preserves the pretrained model's function. A vector initialized by the paper's subsequent IA3 pretraining stage need not remain equal to one; identity initialization and the final T-Few initialization are different stages.

The name expands to **Infused Adapter by Inhibiting and Amplifying Inner Activations**. There are three kinds of learned vectors:

1. **Key scaling, $\ell_k$.** Reweights feature contributions to attention matching before softmax.
2. **Value scaling, $\ell_v$.** Reweights the information carried by the attended values.
3. **Feed-forward scaling, $\ell_{\mathrm{ff}}$.** Reweights intermediate features before their projection back into the residual stream.

No query or attention-output scaling vector is added in the paper's IA3 configuration.

### IA3 is not the whole T-Few system

The complete pipeline is

$$
\text{T-Few}
=\text{T0 backbone}
+\text{IA3}
+\text{multitask IA3 initialization}
+\text{three-loss few-shot training}.
$$

Consequently, a comparison between T-Few and GPT-3 is not an isolated comparison of scaling vectors versus demonstrations. It also changes the model family, parameter count, and instruction-training history. The same-backbone PEFT experiments and ingredient ablations are needed to understand what the individual components contribute.

## How it works

### 1. Attention scaling, with explicit tensor shapes

Use row-vector activations. For one attention head, let

$$
Q\in\mathbb R^{T_q\times d_h},\quad
K\in\mathbb R^{T_k\times d_h},\quad
V\in\mathbb R^{T_k\times d_v}.
$$

$T_q$ and $T_k$ are query and key sequence lengths; $d_h$ is the head's query/key width and $d_v$ its value width. With learned vectors $\ell_k\in\mathbb R^{d_h}$ and $\ell_v\in\mathbb R^{d_v}$, write

$$
\widetilde K=K\operatorname{diag}(\ell_k),\qquad
\widetilde V=V\operatorname{diag}(\ell_v),
$$

$$
A=
\operatorname{softmax}_{\text{keys}}
\left(\frac{Q\widetilde K^\top}{\sqrt{d_h}}+B+M\right),
\qquad
H=A\widetilde V.
$$

$B$ denotes any positional attention bias and $M$ the causal/padding mask, with disallowed positions assigned negative infinity. This is the standard scaled-dot-product notation used for the paper's conceptual description. Preserve the backbone's actual attention convention when implementing it: **T5 does not explicitly divide its attention scores by $\sqrt{d_h}$**, and IA3 should not introduce that division into a T0 implementation.

The key change can also be written

$$
Q\widetilde K^\top
=Q\operatorname{diag}(\ell_k)K^\top.
$$

Thus key scaling modifies feature-wise contributions to each query-key dot product; it is not a scalar temperature applied uniformly to the entire attention matrix. Value scaling changes content after the attention probabilities have been formed.

In multihead attention, the released implementation learns vectors over the **entire projected key/value width**, then reshapes into heads. Each head therefore receives its corresponding slice; the vectors are not tied across heads. For $n_h$ heads of width $d_h$, the key vector has $n_hd_h$ entries, not just $d_h$.

IA3 is applied to encoder self-attention, decoder self-attention, and decoder encoder-decoder cross-attention. Decoder masking, relative position biases, head concatenation, output projections, layer normalization, residual paths, and dropout otherwise remain those of T0.

### 2. Feed-forward scaling and the actual gated T5 block

For a simple two-projection feed-forward network, let

$$
W_{\mathrm{in}}\in\mathbb R^{d_{\mathrm{ff}}\times d_{\mathrm{model}}},
\qquad
W_{\mathrm{out}}\in\mathbb R^{d_{\mathrm{model}}\times d_{\mathrm{ff}}}.
$$

With column-vector input $h\in\mathbb R^{d_{\mathrm{model}}}$, the paper's construction is

$$
u=\gamma(W_{\mathrm{in}}h),\qquad
\operatorname{FFN}_{\mathrm{IA3}}(h)
=W_{\mathrm{out}}(\ell_{\mathrm{ff}}\odot u).
$$

$d_{\mathrm{model}}$ is the residual width, $d_{\mathrm{ff}}$ the intermediate width, and $\gamma$ the original nonlinearity. The scaling belongs **after the nonlinearity and before the output projection**. In general, $\gamma(\ell\odot z)$ is not equal to $\ell\odot\gamma(z)$.

T0 uses a gated-GELU feed-forward block, with two input projections:

$$
u=\operatorname{GELU}(W_{i0}h)\odot(W_{i1}h),
\qquad
\operatorname{FFN}_{\mathrm{IA3}}(h)
=W_o(\ell_{\mathrm{ff}}\odot u).
$$

The official configuration targets the linear `wi_1` branch rather than inserting a separate module at `wo`:

$$
\operatorname{GELU}(W_{i0}h)
\odot\left(\ell_{\mathrm{ff}}\odot W_{i1}h\right)
=
\ell_{\mathrm{ff}}\odot u.
$$

This is algebraically the desired post-gating feature scaling. It is not a reason to move the vector through the nonlinear `wi_0` branch. Ordinary elementwise dropout commutes with the scaling for a fixed dropout mask.

### 3. Parameter count: count projected features, not just heads

Let $D_k$ and $D_v$ be the full multihead key/value projection widths. With $L_e$ encoder blocks and $L_d$ decoder blocks, Section 3.3 gives

$$
P_{\mathrm{IA3}}
=L_e(D_k+D_v+d_{\mathrm{ff}})
+L_d(2D_k+2D_v+d_{\mathrm{ff}}).
$$

The decoder has two attention modules, hence the factors of two. This expression assumes the same widths throughout each stack and one feed-forward vector per block; a heterogeneous architecture should sum the actual module dimensions.

For equal encoder/decoder depths $L$ and $D_k=D_v=D$,

$$
P_{\mathrm{IA3}}=L(6D+2d_{\mathrm{ff}}).
$$

The following exact counts are **derived from the released T0 model configurations**, rather than printed as exact integers in the paper:

| Backbone | Encoder / decoder depth | Full key/value width $D$ | FFN width | Trainable IA3 scalars |
|---|---|---|---|---|
| T0-3B | 24 / 24 | $32\times64=2048$ | 5120 | 540,672 |
| T0 11B | 24 / 24 | $64\times64=4096$ | 10240 | 1,081,344 |

This explains the rounded **540K** entry for IA3 in Table 4 and the order of **0.01%** of an 11B model discussed in the paper. Do not mistakenly use the per-head width 64 in place of the complete projection width.

At four bytes per scalar, the 11B adapter contains **4,325,376 bytes**, or **4.125 MiB**, of raw FP32 vector values, excluding serialization metadata. Table 1 calls its task-specific storage approximately **4.2 MB**; its unit/rounding convention should not be read as an exact decimal-byte measurement.

### 4. Freezing the base does not remove backpropagation

Only the selected scaling vectors are optimized; base weights and layer norms stay frozen. For $Z_{b,t,j}=X_{b,t,j}\ell_j$, a local gradient identity is

$$
\frac{\partial\mathcal L}{\partial\ell_j}
=\sum_{b,t}
\frac{\partial\mathcal L}{\partial Z_{b,t,j}}X_{b,t,j}.
$$

The batch index is $b$. Unlike a zero-initialized two-factor low-rank product, an all-ones vector has no deliberately zero partner blocking its first gradient. Actual gradients can of course vanish because of the data or the backbone.

Freezing weights avoids their gradients and optimizer state, but gradients still propagate through intervening frozen operations to reach earlier IA3 vectors. Wrapping the entire backbone in a no-gradient context would therefore break training. Large activations and candidate-answer decoding can still dominate memory.

### 5. Mixed-task batches

For a task-indexed vector bank $L\in\mathbb R^{N_{\mathrm{tasks}}\times d}$ and task IDs $\tau_b$, gather the needed vectors and compute

$$
Z_{b,t,j}=X_{b,t,j}L_{\tau_b,j}.
$$

The dense backbone computation is shared; only the broadcast scaling is task-dependent. Task routing and vector gathering are serving responsibilities, not learned by the paper's classifier. If the same task occurs several times in a training batch, gradients from those examples accumulate into that task's vector.

The official training wrapper uses one active task's vectors. The batched vector-bank expression above explains the method's mixed-task capability; it is not a claim that the released training launcher itself implements a production multi-adapter router.

### 6. Merge the scales for single-task inference

Use PyTorch's linear convention $y=Wx+b$. For an output-channel scale,

$$
\widetilde y=\operatorname{diag}(\ell)(Wx+b)
=W'x+b',
\quad
W'=\operatorname{diag}(\ell)W,\quad
b'=\ell\odot b.
$$

This merges the key/value vectors and, in the released gated implementation, the `wi_1` vector. If scaling is instead placed on the input of an output projection,

$$
y=W(\ell\odot x)+b
=W'x+b,\qquad
W'=W\operatorname{diag}(\ell).
$$

The output bias is unchanged in this second case. T0's relevant projections are bias-free, but the distinction matters when adapting the mechanism to other backbones.

Merge in adequate precision and remove or disable the runtime scale afterward, or it will be applied twice. Folding one task into a shared base is incompatible with simultaneously treating that same modified base as the unmodified backbone for other task vectors.

IA3 is also **not a rank-one additive update**. For output scaling,

$$
\Delta W
=\left(\operatorname{diag}(\ell)-I\right)W.
$$

This correction can have full matrix rank even though only one scalar per output channel is learned. Its restriction is different: rows are rescaled rather than independently rotated or recombined. This observation is an algebraic interpretation, not a general expressivity or convergence theorem from the paper.

### 7. Data flow from shared initialization to a task adapter

```mermaid
flowchart TD
    A["T0: instruction-trained encoder-decoder"] --> B["Freeze all backbone weights"]
    B --> C["Insert all-ones key, value and FFN scale vectors"]
    C --> D["Pretrain only scales on the T0 multitask mixture"]
    D --> E["Copy this shared initialization for each new task"]
    F["Few labeled examples and P3 prompt templates"] --> G["Prompted input plus every candidate answer"]
    E --> H["Frozen T0 with trainable task scales"]
    G --> H
    H --> I["Teacher-forced token log-probabilities for each choice"]
    I --> J["Correct-choice LM loss"]
    I --> K["Incorrect-choice token unlikelihood"]
    I --> L["Cross-entropy over length-normalized choice scores"]
    J --> M["Sum losses; update only task scale vectors"]
    K --> M
    L --> M
    M --> N["Store task vectors, or merge for one-task deployment"]
    N --> O["Inference: select the best length-normalized candidate"]
```

![Original Figure 1: IA3 feature scaling and the three T-Few losses](_assets/peft_2022_ia3-t-few/ia3-scaling-and-objectives.svg)

*Original Figure 1, from arXiv v2. The left half shows where key, value, and feed-forward features are scaled; the right half shows why T-Few requires scoring both correct and incorrect answers. The schematic uses a simple FFN; T0's gated implementation is described above.*

### 8. What the released IA3 configuration actually selects

The [official code snapshot](https://github.com/r-three/t-few/tree/114deced63ae722a368e06cb08ea956b20c393a6) implements IA3 through a more general multiplicative/low-rank wrapper:

| Setting | Released IA3 value | Meaning |
|---|---|---|
| `lora_rank` | `0` | No additive LoRA update. |
| `lora_scaling_rank` | `1` | A multiplicative outer-product parameterization is available in the generic wrapper. |
| `lora_init_scale` | `0.0` | Multiplicative factors initialize exactly to one. |
| `lora_modules` | `.*SelfAttention\|.*EncDecAttention\|.*DenseReluDense` | Cover both stacks, cross-attention, and FFNs. |
| `lora_layers` | `k\|v\|wi_1.*` | Select key/value projections and the linear gated-FFN branch. |
| `trainable_param_names` | `.*lora_b.*` | Train the output-side scaling vectors only; freeze the input-side factors and the backbone. |

Despite the configuration names, this is IA3, not ordinary additive LoRA. The wrapper instantiates both input- and output-side multiplicative factors, but its specialized forward path skips the frozen input-side factor and applies the trainable output-side factor. Count only the trainable vectors for the paper's IA3 budget, not every placeholder tensor a generic wrapper allocates.

## Training / data

### Backbone, task selection, prompts, and repeated few-shot samples

T0 starts from the LM-adapted T5.1.1 encoder-decoder family and is multitask fine-tuned on prompted datasets to improve zero-shot task generalization. T-Few therefore does **not** begin with an untouched generic language model. Recipe development uses T0-3B; the main comparison and RAFT submission use T0 11B (Sections 3.1 and 4).

The development/evaluation collection comprises sentence completion, natural language inference, coreference, and word-sense tasks held out from T0's supervised multitask mixture. ANLI contributes three rounds, giving eleven result columns across the nine named datasets. This is a task-mixture holdout claim, not a proof that no related text appeared anywhere in language-model pretraining.

The exact few-shot counts in the released task configurations are:

| Task | Labeled training examples |
|---|---|
| COPA | 32 |
| HellaSwag | 20 |
| Story Cloze | 70 |
| Winogrande | 50 |
| WSC | 32 |
| WiC | 32 |
| RTE | 32 |
| CB | 32 |
| ANLI R1 / R2 / R3 | 50 each |

Section 3.1 says these match the shot counts used by Brown et al.; the exact GPT-3 example subsets were unavailable. The authors therefore sample five few-shot subsets and report medians and interquartile ranges, or IQRs, rather than claiming a paired comparison on identical labeled examples. The released launch script uses seeds `1024`, `0`, `32`, `1`, and `42`.

P3 templates convert each example and answer choice to text. A prompt template is sampled for each example during training. Evaluation performs rank classification, and the paper reports medians across prompt templates and few-shot subsets for each dataset. It uses test labels where available and otherwise public validation labels, including for SuperGLUE tasks. The endpoint checkpoint is evaluated after the fixed budget, rather than selecting the best endpoint separately for every task.

### The three training objectives

For one prompted input $x$, let the candidate set be

$$
\mathcal Y(x)=\{y^{(0)},\ldots,y^{(C-1)}\},
$$

with $C$ candidates, correct candidate index $c^\star$, and candidate lengths $T_c$. Candidate $c$ is scored under **its own teacher-forced prefix**:

$$
a_{c,t}
=\log p_\theta\left(y^{(c)}_t\mid x,y^{(c)}_{<t}\right),
\qquad
s_c=\sum_{t=1}^{T_c}a_{c,t},\qquad
\beta_c=\frac{s_c}{T_c}.
$$

$\theta$ denotes the active IA3 vectors, with the backbone fixed. Padding does not count toward $T_c$ or the scores. In the released T5 pipeline, ordinary target tokenization includes EOS, while the decoder-start/padding token is not an answer token.

**Correct-answer language modeling.** Increase the likelihood of the correct answer:

$$
\mathcal L_{\mathrm{LM}}
=-\frac{1}{T_{c^\star}}
\sum_{t=1}^{T_{c^\star}}a_{c^\star,t}.
$$

**Incorrect-answer unlikelihood, paper Equation 1.** Lower token probabilities along each incorrect candidate:

$$
\mathcal L_{\mathrm{UL}}
=-\frac{
\displaystyle\sum_{c\ne c^\star}\sum_{t=1}^{T_c}
\log\left(1-\exp(a_{c,t})\right)}
{\displaystyle\sum_{c\ne c^\star}T_c}.
$$

This is the average of token-level complement log-probabilities. It is **not**
$-\log(1-p_\theta(y^{(c)}\mid x))$ applied once per whole sequence. Each incorrect choice uses its own preceding tokens, and shared tokens or EOS are not automatically exempted from the incorrect-choice term. Equation 1's printed token subscript uses $i$ inside a sum over $t$; the expression above uses the consistent token index.

**Length-normalized answer ranking, paper Equation 2.** Treat the mean token log-probabilities as logits over choices:

$$
\mathcal L_{\mathrm{LN}}
=-\log
\frac{\exp(\beta_{c^\star})}
{\sum_{c=0}^{C-1}\exp(\beta_c)}.
$$

Compute this with a stable log-softmax/log-sum-exp operation. A candidate with many tokens can have a lower summed log-probability simply because it is longer; $\beta_c$ mitigates that structural bias. It does not guarantee calibrated probabilities or eliminate all effects of answer wording.

The complete downstream loss is the unweighted sum

$$
\mathcal L
=\mathcal L_{\mathrm{LM}}
+\mathcal L_{\mathrm{UL}}
+\mathcal L_{\mathrm{LN}}.
$$

For inference, evaluate all candidates and select

$$
\widehat c=\operatorname*{arg\,max}_{c}\beta_c.
$$

The released code stores negative log-likelihoods, so it equivalently selects the **minimum** length-normalized negative log-likelihood. No unlikelihood loss is optimized at inference.

### Reproducing the implementation rather than just the ideal equations

The [released encoder-decoder implementation](https://github.com/r-three/t-few/blob/114deced63ae722a368e06cb08ea956b20c393a6/src/models/EncoderDecoder.py) encodes each input once, repeats its encoder states over candidate choices, and flattens the candidate axis for teacher-forced decoder evaluation. If target IDs have shape $B\times C\times T_y$, the decoder operates on $BC$ target sequences; $B$ is batch size and $T_y$ padded target length.

The correct-answer LM loss is token-averaged over the batch's correct targets. The ranking loss is averaged over examples. The unlikelihood denominator counts incorrect, nonpadding tokens over the batch. These reduction rules differ from first averaging every per-example loss independently when examples have different target lengths or choice counts.

There is also a source/implementation distinction: the code computes the UL logarithm with **`1 - exp(log_probability) + 1e-2`**, and uses finite `-100` log-probability sentinels for excluded positions. This is not exactly Equation 1 with a mathematically exact mask: the stabilizer changes the loss, and sentinel positions can contribute a small constant to its numerator. Preserve these details for literal implementation reproduction, or explicitly document a change to exact masking/stable complement-log evaluation.

The task JSON files set `length_norm=1`, `mc_loss=1`, and `unlikely_loss=1`. The generic configuration defaults these to zero, so merely loading the backbone and IA3 JSON without a task configuration does **not** enable the complete downstream recipe.

### IA3 pretraining and the fixed downstream schedule

| Component | Paper setting / released clarification |
|---|---|
| Shared IA3 pretraining data | The same prompted multitask mixture used for T0, not the held-out downstream task labels (Section 3.4). |
| Shared pretraining budget | 100,000 steps, global batch 16 (Section 3.4). The released 11B launcher uses four DDP workers with batch four each. |
| Pretraining objective and rate | Released `pretrain.json` plus the default loss settings use ordinary LM training and learning rate $3\times10^{-4}$; do not infer downstream's three-loss objective or rate for this stage. |
| Downstream budget | 1,000 optimizer steps, effective batch eight, evaluated at the end (Sections 3.1 and 3.5). |
| Downstream optimizer | Adafactor, nominal learning rate $3\times10^{-3}$, linear decay with 60 warmup steps (Section 3.5). |
| Released optimizer details | Weight decay zero, `relative_step=False`, `warmup_init=False`, `scale_parameter=True`; gradient clipping norm one in the generic configuration. Parameter scaling is enabled, so the nominal rate is not a promise of an identical effective scalar rate for every tensor. |
| Released precision / truncation defaults | BF16, `max_seq_len=256`; these are implementation defaults, not separately derived universal requirements. |
| Main 11B launcher | Microbatch one and accumulation eight, evaluation batch two; copies the pretrained IA3 initialization for each task and seed. |

For optimizer-step index $s$, the documented linear warmup/decay is represented by

$$
\eta(s)=3\times10^{-3}
\begin{cases}
s/60,&0\le s<60,\\
(1000-s)/940,&60\le s\le1000.
\end{cases}
$$

This specifies the external learning-rate schedule; the optimizer's parameter-scaling behavior remains as described above. The dataset is revisited many times: 1,000 steps at effective batch eight is 8,000 sampled training-example presentations, not 8,000 distinct labeled examples.

Appendix A reports roughly an hour per T0-3B adaptation on a 48GB A6000, except approximately two hours for Intrinsic SAID and FISH Mask. Shared IA3 pretraining takes about a day on four A6000s for 3B or four A100s for 11B. An 11B downstream adaptation takes roughly half an hour on one 80GB A100 (Appendix A and Section 4.2). The approximately $2 cloud-cost statement in Section 4.2 is a historical price estimate, not a current quotation.

### ICL baselines are not all the same protocol

Appendix F uses **zero-shot T0** as a baseline because adding demonstrations to T0 degraded performance in preliminary experiments. This is consistent with the zero-shot format of its instruction training, and is not evidence that every instruction-tuned model fails at ICL.

For **T5+LM**, the same-size LM-adapted T5.1.1 XXL predecessor, the authors use an ensemble of one-shot ICL predictions, one demonstration at a time, and average predictions for the query. Memory constraints and performance motivated this protocol. They use the EleutherAI evaluation harness to approximate Brown et al.'s setup. Section 2's general ensemble discussion describes multiplying probabilities, whereas Appendix F explicitly describes averaging in this baseline; reproduce the evaluated baseline, rather than silently treating every ensemble description as identical.

The **GPT-3 6.7B, 13B, and 175B** numbers are imported from Brown et al., not fresh evaluations of the authors' five random subsets. The authors state that rerunning all evaluations through the then-commercial API would have cost more than an order of magnitude more than all their own experiments. Thus model pretraining, available examples, prompts, and evaluation histories are not controlled identically across families.

### RAFT: a strong transfer test, with a documented exception

RAFT has eleven economically motivated classification tasks, **50 labeled training examples per task**, no supplied validation set, and hidden test labels (Section 4.3). The paper uses the released standard prompts and reports the leaderboard at the time of writing, not a current ranking.

The high-level claim that T-Few is applied without task-specific changes must be qualified by **Appendix H**:

- For most RAFT tasks, label names are not listed in the input string.
- **Banking77 has 77 classes**, making all-candidate unlikelihood training memory-intensive. The authors disable UL for this task.
- They put all Banking77 labels into the input because some labels are absent from the 50-example training set, and replace periods with commas in the labels.

These are actual per-task recipe/prompt changes, even though no separate hyperparameter search is described. Appendix H's prose list also accidentally omits Semiconductor Org Types; Table 11 includes it and contains all eleven tasks.

## Results

### 1. Main held-out-task comparison

All values below are **as reported in Table 1**. The disk column is incremental task state, not the shared backbone checkpoint; inference FLOPs are the paper's representative per-query estimate.

| Method | Reported aggregate accuracy | Inference FLOPs | Task adaptation FLOPs | Task-specific disk |
|---|---|---|---|---|
| T-Few, T0 11B | 72.4% | $1.1\times10^{12}$ | $2.7\times10^{16}$ | 4.2 MB |
| T0 11B, zero-shot | 66.9% | $1.1\times10^{12}$ | 0 | 0 B |
| T5+LM 11B, ICL | 49.6% | $4.5\times10^{13}$ | 0 | 16 kB |
| GPT-3 6.7B, ICL | 57.2% | $5.4\times10^{13}$ | 0 | 16 kB |
| GPT-3 13B, ICL | 60.3% | $1.0\times10^{14}$ | 0 | 16 kB |
| GPT-3 175B, ICL | 66.6% | $1.4\times10^{15}$ | 0 | 16 kB |

The reported advantage is **5.8 percentage points** over GPT-3 175B and **5.5 points** over zero-shot T0, computed from Table 1, rather than an isolated IA3-only effect. The 11B backbone is about sixteen times smaller than GPT-3 175B.

**Aggregation caveat.** Section 3.1 calls the main-text statistic a median across nine datasets. However, the reported **72.4** is reproduced, to rounding, by the **arithmetic mean of the eleven per-task medians in Table 9**, counting ANLI R1/R2/R3 separately; it is not their median. This recap preserves the reported headline aggregate, while distinguishing it from the per-task median/IQR summaries.

![Original Figure 3: task accuracy versus estimated inference FLOPs](_assets/peft_2022_ia3-t-few/accuracy-inference-cost.png)

*Original Figure 3, rasterized from the authors' `main_results.pdf` in the arXiv v2 source archive. T-Few combines the highest reported aggregate with the lowest plotted inference cost, alongside zero-shot T0. The horizontal axis is modeled FLOPs, not measured seconds, and excludes the task-adaptation and shared pretraining costs.*

### 2. Per-task results show both gains and reversals

The following are from **Appendix F, Table 9**. Parentheses after T-Few medians are **IQR**, not confidence intervals. The GPT-3 values are the imported Brown et al. baselines described above.

| Task | T-Few 11B median (IQR) | Zero-shot T0 | GPT-3 175B ICL |
|---|---|---|---|
| COPA | 93.0 (2.0) | 90.8 | 92.0 |
| HellaSwag | 67.1 (6.0) | 33.7 | 79.3 |
| Story Cloze | 97.9 (0.3) | 94.7 | 87.7 |
| Winogrande | 74.3 (1.5) | 60.5 | 77.7 |
| WSC | 75.0 (5.5) | 64.4 | 75.0 |
| WiC | 62.2 (7.8) | 57.2 | 55.3 |
| RTE | 85.6 (2.9) | 81.2 | 72.9 |
| CB | 87.5 (3.6) | 78.6 | 82.1 |
| ANLI R1 | 59.3 (3.6) | 44.7 | 36.8 |
| ANLI R2 | 49.8 (2.6) | 39.4 | 34.0 |
| ANLI R3 | 44.8 (8.0) | 42.4 | 40.2 |

T-Few's large inference-task gains do not mean it dominates GPT-3 on every dataset: HellaSwag and Winogrande favor GPT-3 in this comparison. The wide ANLI R3 and WiC IQRs also matter when interpreting small differences.

### 3. Isolating IA3 against other adaptation methods

Figure 2 and **Appendix D, Table 4** compare T0-3B methods **with both additional losses**, before the extra IA3 pretraining stage. Parameter counts below are the paper's rounded trainable counts. To make the full comparison readable, the accuracy column is explicitly **recomputed as the mean of Table 4's eleven printed task medians**, rounded to one decimal; it is not a newly measured result or a separate reported confidence statistic.

| Adaptation method | Trainable parameters | Recomputed mean accuracy |
|---|---|---|
| Full-model fine-tuning | 3B | 63.3 |
| BitFit with LayerNorm | 1.3M | 54.0 |
| LayerNorm only | 250K | 54.2 |
| Adapter | 12.9M | 61.6 |
| Compacter | 807K | 61.0 |
| Compacter++ | 540K | 61.5 |
| Prompt tuning, 10 vectors | 41K | 50.9 |
| Prompt tuning, 100 vectors | 409K | 47.7 |
| Prefix-tuning | 576K | 57.8 |
| FISH Mask, 0.2% | 6M | 61.1 |
| FISH Mask, 0.02% | 600K | 59.2 |
| Intrinsic SAID, 500K dimensions | 500K | 57.5 |
| Intrinsic SAID, 20K dimensions | 20K | 57.4 |
| LoRA | 9.1M | 62.8 |
| IA3 | 540K | 64.6 |

IA3 has the best aggregate in this setup, while training fewer parameters than the evaluated LoRA or bottleneck adapter configurations. This does not imply a universal ordering of PEFT methods. In Section 3.3 the authors explicitly acknowledge that their prompt-tuning and Compacter results differ from prior work despite attempts with different hyperparameters; model, dataset, and optimization behavior matter.

![Original Figure 2: accuracy versus fraction of parameters updated for PEFT methods](_assets/peft_2022_ia3-t-few/peft-accuracy-parameter-budget.png)

*Original Figure 2, rasterized from the authors' `peft.pdf` in the arXiv v2 source archive. The IA3 star lies above the full-model baseline while using a small fraction of trainable parameters. Different marker sizes represent alternative budgets where evaluated; the plot concerns T0-3B with the extra losses, not the complete 11B RAFT system.*

### 4. Losses, shared initialization, and 11B ablations

For **full-model T0-3B fine-tuning**, Section 3.2 reports **60.7%** with LM loss alone, **62.71%** after adding the length-normalized ranking loss, and **63.3%** with both additional losses; Appendix C, Table 3 gives the per-task medians/IQRs. Thus improved answer scoring/training is useful even without IA3. These gains should not all be credited to the scaling architecture.

For **IA3 on T0-3B**, shared pretraining improves the reported aggregate from **64.6 to 65.8** (Section 3.4 and Appendix E, Table 8). Not every task improves: Table 8 gives ANLI R3 as **40.83** without and **39.8** with pretraining. The objective is a useful shared initialization, not a task-by-task monotonic guarantee.

The 11B ingredient ablation is **Appendix G, Table 10**:

| 11B configuration | Reported aggregate accuracy |
|---|---|
| Complete T-Few | 72.4 |
| Without IA3 pretraining | 70.8 |
| Without UL and LN losses | 68.3 |
| Without pretraining, UL, and LN | 69.7 |

The effects interact: removing both pretraining and the extra losses is **better** here than retaining pretraining but removing the losses. These rows do not support adding separate ingredient improvements as independent causal quantities.

There are two small source inconsistencies worth preserving rather than silently harmonizing. Table 10's **69.7** is **2.7 points** below **72.4**, although Section 4.4 says a **2.5-point** drop. Also, Table 10 prints complete T-Few WiC as **62.15**, while Table 9 rounds it to **62.2**. Neither difference changes the qualitative result, but table values and narrative deltas should not be conflated.

### 5. RAFT: the supplied human baseline is an aggregate reference

**Table 2** reports the following historical leaderboard:

| Method | Reported RAFT accuracy |
|---|---|
| T-Few | 75.8% |
| Human baseline | 73.5% |
| PET | 69.6% |
| SetFit | 66.9% |
| GPT-3 | 62.7% |

From those rounded values, T-Few is **2.3 percentage points** above the supplied human baseline and **6.2 points** above PET. "Super-human" refers to this benchmark's aggregate human reference, not all human expertise, every RAFT task, or general reasoning ability.

The full per-task breakdown below is **Appendix H, Table 11**; all entries are accuracies:

| RAFT task | T-Few | Human baseline | PET | SetFit | GPT-3 |
|---|---|---|---|---|---|
| Ade Corpus V2 | 80.4 | 83.0 | 82.2 | 72.6 | 68.6 |
| Banking77 | 69.5 | 60.7 | 59.3 | 53.8 | 29.9 |
| NeurIPS Impact Statement Risks | 83.3 | 85.7 | 85.7 | 87.2 | 67.9 |
| One Stop English | 67.6 | 64.6 | 64.6 | 52.1 | 43.1 |
| Overruling | 95.0 | 91.7 | 90.8 | 90.7 | 93.7 |
| Semiconductor Org Types | 91.5 | 90.8 | 81.6 | 68.2 | 76.9 |
| Systematic Review Inclusion | 50.8 | 46.8 | 49.3 | 49.3 | 51.6 |
| TAI Safety Research | 73.6 | 60.9 | 63.8 | 62.8 | 65.6 |
| Terms of Service | 75.0 | 62.7 | 57.6 | 62.0 | 57.4 |
| Tweet Eval Hate | 58.6 | 72.2 | 48.3 | 53.2 | 52.6 |
| Twitter Complaints | 87.9 | 89.7 | 82.4 | 83.7 | 82.1 |

For example, the human reference is substantially stronger on Tweet Eval Hate, while T-Few is stronger on several other tasks. Reproduce this table with the Banking77 exceptions described above, not an assumption of one perfectly unchanged recipe across all eleven tasks.

### 6. What the computational advantage actually counts

Section 4.2 uses a simplified parameter-times-tokens model. Let $N$ be total backbone parameters and $S$ processed tokens:

$$
C_{\mathrm{decoder,infer}}\approx2NS,\qquad
C_{\mathrm{decoder,train}}\approx6NS,
$$

$$
C_{\mathrm{encdec,infer}}\approx NS,\qquad
C_{\mathrm{encdec,train}}\approx3NS.
$$

The encoder-decoder estimate halves per-token parameter use because each token passes through either the encoder or decoder, each approximately half the model. The approximation omits explicit attention-quadratic terms, communication, memory bandwidth, and detailed kernel costs. It does not scale training FLOPs simply by the tiny fraction of trainable parameters.

The paper uses **41 demonstrations**, **98 tokens per demonstration including its correct answer**, and **103 combined tokens for a query and its candidate answers**, described as representative medians in Section 4.2. These cost-model summaries are not the literal lengths and shot counts of every task in the released configurations.

Thus its representative costs are

$$
C_{\mathrm{T\text{-}Few,infer}}
\approx11\times10^9\times103
=1.133\times10^{12},
$$

$$
C_{\mathrm{GPT3,infer}}
\approx2\times175\times10^9(41\times98+103)
=1.44235\times10^{15},
$$

$$
C_{\mathrm{T\text{-}Few,adapt}}
\approx3\times11\times10^9\times1000\times8\times103
=2.7192\times10^{16}.
$$

These reproduce Table 1's rounded entries. For $q$ future queries on one task, under this **repeated-prefill** comparison,

$$
C_{\mathrm{T\text{-}Few,total}}(q)
=C_{\mathrm{adapt}}+qC_{\mathrm{T\text{-}Few,infer}},
$$

$$
q>
\frac{C_{\mathrm{adapt}}}
{C_{\mathrm{GPT3,infer}}-C_{\mathrm{T\text{-}Few,infer}}}
$$

is the break-even condition. The displayed unrounded estimates give roughly **19 queries**, explaining the paper's statement that adaptation costs about **20 GPT-3 ICL predictions**. This calculation excludes backbone training and shared IA3 pretraining.

**Persistent prefix caching changes the denominator.** The formula above counts processing the demonstrations again for each query, while ordinary within-query KV caching avoids recomputing previous positions during answer scoring. If one unchanged demonstration prefix is prefetched once and retained across queries, the simplified alternative becomes

$$
C_{\mathrm{ICL,cached}}(q)
\approx2N_{\mathrm{GPT3}}(41\times98)
+q\left(2N_{\mathrm{GPT3}}\times103\right).
$$

This changes both the ratio and the adaptation crossover substantially; it trades compute for persistent KV memory. The paper itself acknowledges prefix caching in Sections 2.1 and 4.2, and notes that its cross-model size advantage still remains. Neither expression is a contemporary end-to-end serving benchmark.

The **16 kB** ICL storage estimate is token IDs, approximately $41\times98\times4$ bytes (Section 4.2), not the KV cache. The **4.2 MB** IA3 estimate is adapter values, not the 11B backbone or its training activations. These columns describe different task-state representations; model memory, cache memory, training memory, and on-disk state must not be interchanged.

## Limitations & follow-ups

### Scope of the evidence

**Classification and multiple-choice tasks only.** All experiments select among enumerated answer strings. The authors explicitly leave summarization and other generative tasks to future work (Section 5). IA3 itself is not restricted to classification, but the UL/LN recipe depends on a finite set of alternatives and does not directly specify which negative answers to use for open-ended generation.

**The backbone is still large.** Tiny adapters reduce trainable state and per-task storage, not the cost of storing the frozen model or backpropagating through it. The main 11B recipe uses an 80GB A100; large answer sets create enough decoder work and memory pressure that Banking77 requires a loss exception.

**Feature rescaling is a restricted adaptation family.** A scale can amplify, suppress, or reverse an existing channel but cannot learn an arbitrary new projection. The fact that its additive displacement can be full-rank does not make it an unconstrained dense update. A small adapter's usefulness depends on the frozen representation already containing relevant features.

**No universal PEFT ranking.** The paper's few-shot T0 setup favors IA3, but its own discussion acknowledges differing results for prompt tuning and Compacter elsewhere. A fixed recipe is valuable when validation data is scarce; it is not proof that every alternative was optimized equally well on every model and task.

### Protocol and interpretation cautions

**The fixed-recipe claim has an exception.** Banking77 uses no UL and changes how labels appear in the prompt. Any explanation that repeats only the abstract's "no task-specific modifications" language misses the actual RAFT protocol.

**Cross-family ICL comparisons are not fully paired experiments.** GPT-3 scores come from an earlier publication and unknown demonstration subsets; T0 and GPT-3 differ in architecture and supervised instruction training. The five-seed T-Few protocol reduces dependence on one tiny sample but does not make those histories identical.

**Aggregate gains hide task-level variance.** The headline held-out statistic is labeled inconsistently in the source; per-task medians and IQRs are the clearer unit of evidence. A supplied RAFT human-baseline aggregate is also a much narrower claim than unrestricted human-level performance.

**FLOPs are not latency or a current economic guarantee.** The roughly three-order inference difference combines model size, encoder-decoder token accounting, and repeated demonstration processing. Persistent prefix reuse, precision, batching, hardware utilization, and query volume change real deployment trade-offs. Shared IA3 pretraining costs roughly a day on four GPUs and is not included in the per-task adaptation comparison.

**Literal code reproduction differs from the clean equations.** The finite UL stabilizer/sentinel behavior, gated-FFN scaling location, Adafactor parameter scaling, endpoint evaluation, and task JSON overrides all matter. A generic "freeze T5, add three vectors, use cross-entropy" implementation is IA3-like, but is not the full reported T-Few procedure.

### Connections within parameter-efficient adaptation

[Houlsby-style bottleneck adapters](peft_2019_bottleneck-adapters.md) learn additional transformations, whereas IA3 reuses existing feature directions through diagonal scaling. [Prefix-tuning](softtoken_2021_prefix-tuning.md) and [prompt tuning](softtoken_2021_prompt-tuning.md) alter the sequence/attention context instead of the existing channels; their serving and optimization trade-offs differ.

[LoRA](peft_2021_lora.md) provides a complementary additive low-rank parameterization. [DoRA](peft_2024_dora.md) later separates weight magnitude and direction, but its normalized low-rank direction update is not equivalent to IA3's activation scaling. [QLoRA](peft_2023_qlora.md) targets frozen-backbone memory through quantization, addressing a memory component that small IA3 vectors alone do not remove; the IA3 paper does not evaluate that combination.

The lasting contribution is the **system-level comparison** as much as the three scaling locations: few-shot adaptation can be a short, amortizable training job with a tiny per-task checkpoint, rather than automatically a prompt full of demonstrations.

## Links

- **arXiv:** [abstract, pinned v2](https://arxiv.org/abs/2205.05638v2) | [HTML, v2](https://arxiv.org/html/2205.05638v2) | [PDF, v2](https://arxiv.org/pdf/2205.05638v2) | [source archive, including original figure PDFs](https://arxiv.org/src/2205.05638v2).
- **Code:** [official T-Few repository](https://github.com/r-three/t-few) | [inspected snapshot `114deced63ae722a368e06cb08ea956b20c393a6`](https://github.com/r-three/t-few/tree/114deced63ae722a368e06cb08ea956b20c393a6).
- **Implementation entry points:** [IA3 configuration](https://github.com/r-three/t-few/blob/114deced63ae722a368e06cb08ea956b20c393a6/configs/ia3.json) | [multiplicative linear wrapper](https://github.com/r-three/t-few/blob/114deced63ae722a368e06cb08ea956b20c393a6/src/models/lora.py) | [candidate scoring and losses](https://github.com/r-three/t-few/blob/114deced63ae722a368e06cb08ea956b20c393a6/src/models/EncoderDecoder.py) | [main 11B few-shot launcher](https://github.com/r-three/t-few/blob/114deced63ae722a368e06cb08ea956b20c393a6/bin/few-shot-pretrained-11b-100k.sh) | [11B IA3 pretraining launcher](https://github.com/r-three/t-few/blob/114deced63ae722a368e06cb08ea956b20c393a6/bin/pretrain_11b.sh).
- **Released adapter initializations:** [3B and 11B checkpoint directory](https://github.com/r-three/t-few/tree/114deced63ae722a368e06cb08ea956b20c393a6/pretrained_checkpoints).
- **Hugging Face:** [T0 11B](https://huggingface.co/bigscience/T0) | [T0-3B](https://huggingface.co/bigscience/T0_3B) | [P3 prompted datasets](https://huggingface.co/datasets/bigscience/P3).
- **Backbone implementation evidence:** [T0-3B configuration](https://huggingface.co/bigscience/T0_3B/blob/main/config.json) | [T0 11B configuration](https://huggingface.co/bigscience/T0/blob/main/config.json) | [T5 attention and gated FFN in Transformers 4.15.0, the version pinned by T-Few](https://github.com/huggingface/transformers/blob/v4.15.0/src/transformers/models/t5/modeling_t5.py) | [released answer tokenization](https://github.com/r-three/t-few/blob/114deced63ae722a368e06cb08ea956b20c393a6/src/data/data_module.py).
- **Backbone and benchmark papers:** [T0: Multitask Prompted Training Enables Zero-Shot Task Generalization](https://arxiv.org/abs/2110.08207) | [RAFT: A Real-World Few-Shot Text Classification Benchmark](https://arxiv.org/abs/2109.14076).
- **Project page:** the official repository above serves as the project entry point.
- **Blog posts / talks / videos:** no separate source used for this recap.
- **OpenReview / venue page:** [NeurIPS 2022 proceedings entry](https://proceedings.neurips.cc/paper_files/paper/2022/hash/0cde695b83bd186c1fd456302888454c-Abstract-Conference.html) | [published PDF](https://proceedings.neurips.cc/paper_files/paper/2022/file/0cde695b83bd186c1fd456302888454c-Paper-Conference.pdf) | [venue BibTeX](https://proceedings.neurips.cc/paper_files/paper/2022/file/0cde695b83bd186c1fd456302888454c-Bibtex-Conference.bib).
- **Papers-with-Code:** not used as an evidence source.
- **Related / successor recaps:** [bottleneck adapters](peft_2019_bottleneck-adapters.md) | [prefix-tuning](softtoken_2021_prefix-tuning.md) | [prompt tuning](softtoken_2021_prompt-tuning.md) | [LoRA](peft_2021_lora.md) | [QLoRA](peft_2023_qlora.md) | [DoRA](peft_2024_dora.md).
- **Figure provenance:** Figure 1 is the arXiv v2 SVG; Figures 2 and 3 are rasterizations of the original `peft.pdf` and `main_results.pdf` from the pinned source archive. Their images are missing from the HTML conversion, so the source originals, not reconstructed plots, are stored locally.

```bibtex
@inproceedings{liu2022tfew,
  title={Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning},
  author={Liu, Haokun and Tam, Derek and Muqeeth, Mohammed and Mohta, Jay
          and Huang, Tenghao and Bansal, Mohit and Raffel, Colin},
  booktitle={Advances in Neural Information Processing Systems},
  volume={35},
  pages={1950--1965},
  year={2022},
  publisher={Curran Associates, Inc.},
  url={https://proceedings.neurips.cc/paper_files/paper/2022/hash/0cde695b83bd186c1fd456302888454c-Abstract-Conference.html}
}
```
