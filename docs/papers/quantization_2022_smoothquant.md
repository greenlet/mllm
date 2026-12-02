# SmoothQuant: Accurate and Efficient W8A8 Quantization - Xiao et al., 2022

> **arXiv:** [2211.10438v7](https://arxiv.org/abs/2211.10438v7), revised 29 March 2024; originally posted 18 November 2022. **Venue:** [ICML 2023, PMLR 202:38087-38099](https://proceedings.mlr.press/v202/xiao23c.html). **Affiliations:** Massachusetts Institute of Technology and NVIDIA.
>
> **Authors:** Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han. Guangxuan Xiao and Ji Lin contributed equally.
>
> **Full title:** *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*. This recap follows the complete v7 manuscript, including its later Llama-2, Falcon, Mistral, and Mixtral results and its weight-only-quantization appendix. Implementation evidence is pinned separately to [`mit-han-lab/smoothquant` at `c61476d728e42ae0d8a35e7e78494edcac3237b5`](https://github.com/mit-han-lab/smoothquant/tree/c61476d728e42ae0d8a35e7e78494edcac3237b5) and its real INT8 dependency, [`Guangxuan-Xiao/torch-int` at `65266db1eadba5ca78941b789803929e6e6c6856`](https://github.com/Guangxuan-Xiao/torch-int/tree/65266db1eadba5ca78941b789803929e6e6c6856). Today's code defaults are not substituted for the historical experiment settings.

## TL;DR

SmoothQuant is a training-free post-training quantization method that makes **both weights and activations** suitable for INT8 matrix multiplication by transferring some activation-channel magnitude variation into the weights through an exactly equivalent floating-point reparameterization. It obtains per-channel activation maxima from calibration data, balances them against weight-channel maxima with a migration strength $\alpha$, and folds the inverse activation scaling into upstream parameters before inference. The paper demonstrates approximately preserved accuracy across large and later model families, up to **1.56x** measured speedup, approximately halved memory, and 530B-model deployment on one eight-GPU node, under its stated configurations (per abstract and Sections 5.3-5.4). This is a **W8A8 arithmetic and systems** contribution, not merely eight-bit weight storage, and its static/dynamic granularity, actual kernel implementation, workload, and cache policy determine the resulting accuracy and efficiency.

## Problem & motivation

### The two reasons to quantize a large decoder

A model with $P$ parameters needs approximately $2P$ bytes just for FP16 weights. The paper uses GPT-3's 175B parameters to illustrate about **350 GB** of raw FP16 weight storage, before accounting for activations, cache, or runtime buffers (per Section 1). Quantization can lower this capacity barrier and reduce memory traffic.

It can also increase the throughput of compute-intensive matrix multiplications. Hardware with native INT8 matrix instructions can execute an integer weight-and-activation GEMM more efficiently than a floating-point GEMM. To exploit that path, **both operands** must have a suitable integer representation. Storing weights in INT8 while using FP16 activations is a different configuration that does not, by itself, turn the operation into INT8 GEMM.

This distinction matters across serving phases:

- **Context/prefill:** many tokens are processed together, giving relatively dense GEMMs and substantial opportunity to benefit from integer arithmetic.
- **Batch-one decoding:** one new token per sequence is processed at a time; weight traffic and kernel overhead can dominate.
- **Batched decoding:** increasing the number of concurrent sequences reuses weights across more input vectors and can shift the balance toward computation.

SmoothQuant addresses the W8A8 setting, but it does not prove that this setting dominates every weight-only quantizer under every serving workload.

### Why activations, rather than weights, become the bottleneck

For a token-major linear layer, write

$$
Y=XW,
\qquad
X\in\mathbb R^{T\times C_i},
\quad
W\in\mathbb R^{C_i\times C_o},
\quad
Y\in\mathbb R^{T\times C_o}.
$$

$T$ is the number of tokens, $C_i$ the input-channel count, and $C_o$ the output-channel count; the batch dimension is omitted. The weight orientation here matches the paper. PyTorch stores a linear weight transposed, with shape $(C_o,C_i)$.

The paper observes that many weight distributions are comparatively easy to quantize, but activation distributions contain a small set of very large channels. These outliers can be roughly **100 times** larger than typical values, and their channel identities tend to persist across tokens (per Section 3). A quantizer spanning the entire tensor must cover the outliers, leaving very few levels for the other channels.

If channel $j$ has maximum magnitude $m_j$ and the whole tensor has maximum $m$, the paper estimates its effective number of levels as

$$
L_j\approx 2^8\frac{m_j}{m}.
$$

For a 100-fold range mismatch, this gives only about **2-3 effective levels**, rather than the full eight-bit range (per Section 3). This is an approximate range-resolution argument, not a guarantee about the number of codes used by a particular empirical distribution.

Clipping the outliers away is not an adequate general solution: the large channels carry information important to accuracy. The goal is to preserve their contribution while changing the representation in which quantization occurs.

### Why an obvious fine-grained solution is inconvenient for GEMM

Per-token activation quantization gives each **row** of $X$ a separate scale. It helps when different tokens have different overall magnitudes, but does little when each token has the same few very large **channels**.

Per-input-channel activation quantization gives each **column** of $X$ its own scale and handles that pattern much better. Table 1 shows this numerical benefit, but those scales sit on the GEMM's **reduction dimension**. They cannot generally be applied as a simple output epilogue after an ordinary INT8 dot product.

This is the core tension: the numerically useful activation granularity is not the simplest hardware mapping. SmoothQuant changes the model coordinates so the activation can instead use a hardware-friendly quantizer.

## Key idea

### An exact change of coordinates

Let $s\in\mathbb R_{>0}^{C_i}$ be positive input-channel scales and $S=\operatorname{diag}(s)$. Define

$$
\widetilde X=XS^{-1},
\qquad
\widetilde W=SW.
$$

Then

$$
Y=XW=(XS^{-1})(SW)=\widetilde X\widetilde W.
$$

With bias $b\in\mathbb R^{C_o}$,

$$
XW+\mathbf 1b^\top
=\widetilde X\widetilde W+\mathbf 1b^\top,
$$

where $\mathbf 1\in\mathbb R^T$ contains ones. The current linear layer's output bias is unchanged.

The transformation is exact in real arithmetic. It does **not** make quantization exact: after rounding both transformed tensors,

$$
\widehat Y=Q_X(\widetilde X)\,Q_W(\widetilde W)+\mathbf 1b^\top
$$

is generally different from $Y$. Here $Q_X$ and $Q_W$ denote quantize-and-dequantize operators for activations and weights, not just stored integer codes.

By dividing a large activation channel by a larger $s_j$, we reduce its range. Multiplying the corresponding weight row by $s_j$ preserves its unquantized contribution but increases that weight row's magnitude. SmoothQuant deliberately **shares** quantization difficulty between the two operands.

### Choose scales from activation and weight maxima

On calibration inputs, define

$$
a_j=\max_{\text{calibration tokens }t}|X_{tj}|,
\qquad
w_j=\max_{o=1,\ldots,C_o}|W_{jo}|.
$$

For positive maxima, paper Equation 4 chooses

$$
s_j=\frac{a_j^\alpha}{w_j^{\,1-\alpha}},
\qquad 0\leq\alpha\leq1.
$$

$\alpha$ is the **migration strength**: a larger value transfers more activation difficulty into weights. These are **maximum absolute** statistics, not AWQ's mean absolute activation statistic.

The transformed channel maxima satisfy

$$
\widetilde a_j=\frac{a_j}{s_j}
=(a_jw_j)^{1-\alpha},
$$

$$
\widetilde w_j=w_js_j
=(a_jw_j)^\alpha.
$$

At $\alpha=0.5$,

$$
s_j=\sqrt{\frac{a_j}{w_j}},
\qquad
\widetilde a_j=\widetilde w_j=\sqrt{a_jw_j}.
$$

This equalizes the activation and weight maxima **within each corresponding channel**. It does not force every channel to have one common magnitude, since $a_jw_j$ can differ across channels.

The endpoints clarify the trade-off:

- At $\alpha=1$, $s_j=a_j$, so calibrated activation-channel maxima become one; the resulting weight ranges can become difficult to quantize.
- At $\alpha=0$, $s_j=1/w_j$, so weight-channel maxima become one; the activation ranges inherit the difficulty.
- **$\alpha=0$ is not the identity/no-smoothing baseline.** That baseline is $S=I$; do not import AWQ's interpretation of its exponent-zero candidate into this different formula.

The paper finds $\alpha=0.5$ suitable for OPT and BLOOM, and $\alpha=0.75$ for GLM-130B with more severe activation outliers (per Sections 4 and 5.1). Later model-family results use other values and, importantly, different quantization granularities.

![Paper Figure 5: channel maxima determine an offline inverse activation scale and matching weight scale, leaving the floating-point linear function unchanged.](_assets/quantization_2022_smoothquant/offline-smoothing-transform.png)

**Figure 5, main mechanism:** the large second activation channel is reduced while its corresponding weight row is enlarged. The original and transformed products are equal before quantization. The inverse activation scale is folded into upstream model parameters rather than added as a new standalone runtime operation in the supported fusion paths.

### A useful error decomposition, not a loss-minimizing guarantee

Write dequantization errors as

$$
E_X=Q_X(\widetilde X)-\widetilde X,
\qquad
E_W=Q_W(\widetilde W)-\widetilde W.
$$

Then

$$
\widehat Y-Y
=E_X\widetilde W+\widetilde X E_W+E_XE_W.
$$

Making activations easier to quantize reduces one source of error, but making weights larger can worsen another. The closed-form scale rule is a balancing heuristic supported by experiments; it is not an exact minimizer of this full error, much less of downstream task loss.

The paper's OPT-175B LAMBADA ablation identifies a useful region around $\alpha=0.4$ through $0.6$: smaller values leave activations difficult, larger values make weights difficult (per Section 5.5/Figure 10). This interval is not a universal setting for every architecture.

![Paper Figure 4: persistent high-magnitude activation channels become smoother while the previously uniform weights take on more variation.](_assets/quantization_2022_smoothquant/activation-weight-distributions.png)

**Figure 4, distribution evidence:** an OPT-13B layer illustrates the imbalance and its redistribution. Smoothing does not eliminate information or make all weights equal; it changes the coordinate scale in which the same floating-point computation is represented.

## How it works

### 1. Separate channel smoothing from quantizer scales

SmoothQuant's $s_j$ is an **offline graph-reparameterization factor**. A quantizer's step size $\Delta$ maps a floating-point tensor to integer codes. These are different quantities, even though both are often called "scales."

The paper uses symmetric uniform quantization:

$$
\Delta_A=\frac{\max|A|}{2^{N-1}-1},
\qquad
\bar A=\operatorname{Round}(A/\Delta_A),
\qquad
\widehat A=\Delta_A\bar A,
$$

where $A$ is a tensor or the selected granularity slice, $N=8$ in the main setting, $\bar A$ stores integer codes, and $\widehat A$ is its floating-point reconstruction (per Equation 1).

For eight bits the denominator is **127**. A symmetric absmax calibration naturally produces codes from -127 through 127 when inputs remain inside the calibrated range. The INT8 storage type itself also represents -128, and real kernels may saturate to the full range -128 through 127.

For static calibration and robust deployment, rounding must be combined with the backend's defined clipping/saturation behavior when a later input exceeds the calibrated range. Adding a zero point gives an affine quantizer for asymmetric distributions, but this is distinct from the main symmetric derivation. The inspected OPT ReLU kernel uses a signed representation rather than assuming an unsigned ReLU grid.

The current [fake-quantization helpers][fake-code] floor the absmax at $10^{-5}$ before dividing by 127. The low-level [real quantization helpers][torch-quant-code] have different floors or no explicit zero-range floor in particular functions. Therefore, degenerate-tensor handling and saturation should be checked for the chosen backend rather than inferred from the paper's simplified equation.

### 2. Explain which scales can be put outside a GEMM

With per-token activation steps $\Delta_{X,t}$ and per-output-channel weight steps $\Delta_{W,o}$, an integer dot product is

$$
C_{to}=\sum_{j=1}^{C_i}\bar X_{tj}\bar W_{jo}.
$$

It can be accumulated in INT32 and dequantized as

$$
\widehat Y_{to}
=\Delta_{X,t}\Delta_{W,o}C_{to}+b_o.
$$

In matrix form,

$$
\widehat Y
=D_X(\bar X\bar W)D_W+\mathbf1b^\top,
$$

where $D_X=\operatorname{diag}(\Delta_{X,t})$ and $D_W=\operatorname{diag}(\Delta_{W,o})$ (paper Equation 2). Per-tensor steps are simply the special case where the relevant diagonal entries are equal.

Both steps depend on **outer** dimensions, so the scaling can happen after the reduction. In contrast, a step $\Delta_{X,j}$ for each activation input channel gives

$$
\widehat Y_{to}
=\sum_j\Delta_{X,j}\Delta_{W,o}
\bar X_{tj}\bar W_{jo},
$$

and the $j$-dependent factor cannot generally be moved outside that sum.

This is not a claim that no conceivable specialized kernel can support reduction-dimension scales. It is the compatibility argument for ordinary high-throughput INT8 GEMM and its simple epilogue. SmoothQuant removes the need for that expensive activation-side granularity by changing the floating-point graph first.

Also distinguish two meanings of "per-channel":

- Activation **input-channel** scaling: columns of token-major $X$, on the reduction dimension.
- Weight **output-channel** quantization: columns of paper-oriented $W$, or rows of PyTorch's stored weight, on an output dimension.

They have different hardware implications.

### 3. Calibrate original input-channel maxima

The official [`get_act_scales`][calib-code] attaches hooks to linear inputs, flattens batch and token dimensions, and records the largest absolute value for each input channel. Across calibration examples it takes an elementwise maximum, giving one vector $a$ per named linear layer.

The implementation:

1. Sets the model to evaluation mode.
2. Reads a JSON text dataset and shuffles it with seed 42.
3. Processes the requested number of records, default **512**.
4. Tokenizes each record with truncation to default **512 tokens**.
5. Runs the original floating-point model, accumulating maxima.
6. Removes the hooks and saves the channel-statistic vectors.

This is not AWQ's document-filter/concatenate/block construction. There is no fixed-length padding or concatenation in this helper; shorter records can remain shorter. "512 random sentences" is the paper's description, while the executable loader consumes dataset text records and truncates them.

### 4. Pool weight maxima across shared consumers

For a normalization output feeding a set $\mathcal F$ of FCs, the inspected [smoothing helper][smooth-code] uses

$$
w_j=\max_{F\in\mathcal F}\max_o|W^{(F)}_{jo}|.
$$

It clamps $w_j$ to at least $10^{-5}$ and computes

$$
s_j=
\max\left(
\frac{a_j^\alpha}{w_j^{1-\alpha}},
10^{-5}
\right),
$$

then stores the scale in the model's device/dtype. This is a numerical safeguard in the current implementation, not a separate optimization objective.

Pooling matters because a shared normalization output can only receive **one** inverse channel scale. The following consumers must all receive matching weight compensation. Computing independent scales and modifying the same upstream normalization repeatedly would break already-transformed branches.

In PyTorch orientation, weight multiplication is

$$
W_{\mathrm{stored},oj}\leftarrow
W_{\mathrm{stored},oj}s_j.
$$

Scaling columns of the stored weight is equivalent to scaling rows of the paper-oriented $W$.

### 5. Fold the inverse scale into LayerNorm or RMSNorm

Suppose a normalization output is

$$
z_j=\gamma_j n_j(h)+\beta_j,
$$

where $n_j(h)$ is the normalized input, $\gamma_j$ an affine gain, and $\beta_j$ an optional affine bias. Set

$$
\gamma'_j=\gamma_j/s_j,
\qquad
\beta'_j=\beta_j/s_j.
$$

Then $z'_j=z_j/s_j$. Multiplying each downstream FC's input-channel weights by $s_j$ preserves all their floating-point outputs. RMSNorm generally has no $\beta$, so only its gain is divided.

The normalization input and its variance/RMS calculation remain unchanged. Dividing $h$ by a diagonal scale **before** normalization is not the same operation.

The official model mapping includes:

- **OPT:** smooth the self-attention LayerNorm feeding Q/K/V together, and the feed-forward LayerNorm feeding FC1.
- **BLOOM:** smooth the normalization feeding fused QKV and the normalization feeding the first MLP projection.
- **Llama/Mistral:** smooth RMSNorm feeding Q/K/V together, and RMSNorm feeding both gated-MLP gate and up projections.
- **Falcon parallel attention/MLP:** when both branches share a normalization, pool the QKV and first-MLP consumers and transform them together.
- **Mixtral:** smooth the attention input jointly; for the MoE input, include the router and every expert's two input projections in the shared transform.

For Mixtral, failing to compensate the router would change its logits and potentially change which experts run. The code uses the router's input activation statistic to cover the common normalized input, while pooling the weights of the router and experts.

This input-normalization transform is compatible with GQA even when Q and KV output widths differ: their **input** channel width is shared. It does not require an arbitrary value/output-projection rescaling through repeated KV heads.

The default smoothing positions are attention and feed-forward **inputs**. This does not mean every intermediate FC input independently receives the same channel-equalization operation. Other transformer linears are still quantized as part of the selected precision mapping.

For a direct linear producer $u=hA+c$ and consumer $y=uB+d$, the equivalent general fusion is

$$
A'=AS^{-1},\qquad c'=S^{-1}c,\qquad B'=SB.
$$

This requires inverse-scaling the producer bias too, and only applies where intervening operations permit it. A scale cannot be pushed through GELU or SiLU arbitrarily. For inputs produced by a residual sum, the paper discusses adding compensating scaling on the residual branch (per Section 4); the concrete implementation must respect every consumer and branch rather than assume fusion is automatic.

### 6. Recalibrate static quantizer steps after smoothing

Original channel maxima determine $s$. Static **tensor** quantizer steps must describe the transformed model's actual inputs/outputs.

The official [OPT export script][export-code] therefore:

1. Loads the floating-point model and previously collected channel maxima.
2. Calls `smooth_lm` with $\alpha=0.5$.
3. Runs [`get_static_decoder_layer_scales`][calib-code] on the **smoothed floating-point model**.
4. Records scalar input/output absmax statistics for the relevant FCs.
5. Divides those absmax values by 127 to obtain fixed quantizer steps.
6. Exports either a smoothed FP model plus scale records for FasterTransformer, or a real INT8 OPT model for the PyTorch backend.

The static helper bundles steps for attention input, Q/K/V outputs, attention output-projection input, FC1 input, and FC2 input. The fixed steps are reused at inference; calibration is not repeated for every downstream task.

Using original unsmoothed tensor statistics after changing the activation coordinates would be inconsistent. Likewise, simply storing $s_j$ is not enough to produce a real W8A8 checkpoint.

### 7. Choose O1, O2, or O3 deliberately

**Source: Table 2.** All listed SmoothQuant O-levels use per-tensor weight quantization in this main experiment definition.

| Configuration | Weight quantization | Activation quantization |
|---|---|---|
| Naive W8A8 | Per-tensor INT8 | Per-tensor dynamic INT8 |
| ZeroQuant | Group-wise INT8 | Per-token dynamic INT8 |
| LLM.int8() | Per-output-channel INT8 | Per-token dynamic INT8 plus FP16 outliers |
| Outlier Suppression | Per-tensor INT8 | Per-tensor static INT8 |
| SmoothQuant-O1 | Per-tensor INT8 | Per-token dynamic INT8 |
| SmoothQuant-O2 | Per-tensor INT8 | Per-tensor dynamic INT8 |
| SmoothQuant-O3 | Per-tensor INT8 | Per-tensor static INT8 |

**O1** recomputes a step for each token. **O2** recomputes one step for the runtime tensor. **O3** uses a fixed calibration-derived tensor step and avoids runtime range measurement. Coarser granularity and static calibration reduce overhead, but the fixed range is more exposed to calibration/evaluation mismatch.

Offline smoothing is compatible with all three; it is not itself a choice of static versus dynamic quantization. Later Table 7 instead uses per-token activations and per-output-channel weights, so its accuracy results should not be mislabeled as O3.

### 8. Implement the actual integer linear epilogue

For input and weight codes $\bar X,\bar W$, first accumulate

$$
C=\bar X\bar W
$$

in INT32. If the output will be stored as INT8 with step $\Delta_Y$ and bias uses codes $\bar b$ with step $\Delta_b$, an epilogue has the form

$$
\bar Y_{to}
=\operatorname{sat}_{\mathrm{INT8}}
\left(
\operatorname{Round}
\left[
\frac{\Delta_X\Delta_W}{\Delta_Y}C_{to}
+\frac{\Delta_b}{\Delta_Y}\bar b_o
\right]
\right).
$$

$\operatorname{sat}_{\mathrm{INT8}}$ denotes the backend's saturation to the representable INT8 interval. With per-token/per-output steps, the coefficients carry the corresponding $t,o$ indices. A fused ReLU can be included before output conversion when that is the intended graph.

For an output that will be added to a floating-point residual,

$$
\widehat Y_{to}=\Delta_X\Delta_W C_{to}+b_o
$$

can instead be emitted in floating-point.

The [real `torch-int` linear wrappers][torch-linear-code] use these two patterns: Q/K/V and FC1 can have INT8 outputs and separately quantized biases, while output-projection/FC2 modules emit FP32 with FP32 bias. The residual branch then retains the model's floating-point dtype. **INT8 operands do not imply INT8 accumulation or an entirely integer decoder.**

### 9. Map attention, nonlinearities, and the cache explicitly

For one attention head of dimension $d_h$,

$$
L=\frac{QK^\top}{\sqrt{d_h}},
\qquad
P=\operatorname{Softmax}(L+M),
\qquad
O=PV,
$$

where $M$ is the attention mask, $L$ the logits, $P$ the probabilities, and $O$ the attended values.

The real [OPT attention implementation][opt-code] uses INT8 Q/K/V and integer BMMs for both products:

1. Fold $1/\sqrt{d_h}$ into the Q projection's weight, bias, and output step during export. It must not be applied a second time at runtime.
2. Accumulate QK in integer arithmetic and emit dequantized FP32 logits using the product of the Q and K steps.
3. Apply masking and softmax in floating-point.
4. Quantize probabilities with a fixed step

   $$
   \Delta_P=1/127,\qquad \bar P=\operatorname{Round}(127P).
   $$

   Ordinary softmax probabilities lie between zero and one.

5. Compute the probability/value BMM and requantize its output with coefficient

   $$
   \eta_{\mathrm{PV}}=
   \frac{\Delta_P\Delta_V}{\Delta_O}.
   $$

6. Pass that INT8 output into the attention output projection, which returns a floating-point result for the residual add.

Rounding the probabilities generally means their dequantized row sum is not exactly one. This is an actual additional quantization error, not a new normalized softmax distribution.

The inspected OPT implementation caches the quantized K/V projection outputs as INT8 and reuses/concatenates them in later decoding steps. That is direct evidence of an INT8-cache path in this backend. It is **not** a rule that every implementation advertised as W8A8 stores its cache as INT8; cache precision and scale metadata must be checked separately.

![Paper Figure 6: transformer-block precision mapping, with integer compute-heavy paths and floating-point residual, normalization, and softmax work.](_assets/quantization_2022_smoothquant/transformer-precision-map.png)

**Figure 6, precision map:** the heavy linear and attention products are INT8; floating-point paths remain for operations that need them. There is a small source presentation mismatch: Section 4 lists ReLU among lightweight FP16 operations, while the figure colors ReLU green. The inspected OPT backend fuses ReLU into the INT8-output FC1 kernel. The figure/text should therefore not be read as a universal literal dtype assignment for every activation implementation.

The real OPT export retains the embeddings and `lm_head` from the original model. The abstract's "all matrix multiplications" is best understood as the targeted transformer-block GEMM/BMM paths, not a guarantee that every operation in the complete model, including the output vocabulary projection, is integer.

### 10. Distinguish fake quantization, real quantization, and serving

```mermaid
flowchart TD
    A["FP model and calibration text"] --> B["Collect original linear-input channel maxima"]
    B --> C["Pool shared-consumer weight maxima"]
    C --> D["Choose alpha; compute channel smoothing factors"]
    D --> E["Fold inverse factors into norm parameters"]
    E --> F["Scale every matching consumer weight"]
    F --> G["Smoothed FP model: original function preserved"]
    G --> H["Dynamic runtime steps for O1 or O2"]
    G --> I["Offline scalar input/output steps for O3"]
    H --> J["Quantize weights and activation operands"]
    I --> J
    J --> K["Fake-quantized floating-point evaluation"]
    J --> L["INT8 tensors and INT32 matrix products"]
    L --> M["Scale epilogues; floating-point nonlinear and residual work"]
    M --> N["PyTorch CUTLASS or FasterTransformer serving"]
```

**Author's reconstruction:** channel reparameterization, numerical quantization, integer execution, and serving optimization are separate layers. The graph's floating-point equivalence can be checked before any quantization error is introduced.

The current [`W8A8Linear` in `fake_quant.py`][fake-code] stores reconstructed weights as floating-point tensors and calls floating-point `F.linear`. Its activations are rounded and dequantized too. It does not supply INT8 memory compression or INT8 GEMM speedup.

Its `per_tensor` activation option is dynamic: the helper measures absmax on each input. It is not an implementation of fixed-step O3 merely because the granularity is per-tensor.

The fake model mapping also simulates selected BMM-input quantization by rounding Q/K/V projection outputs; it does not replace both attention BMMs with integer kernels or reproduce the real OPT probability-quantization path. For rotary-position models, later operations on those projections further distinguish such a simulation from a complete integer attention implementation.

Actual speed and memory reduction require the real INT8 modules, matching metadata/layout, appropriate epilogues, and a serving runtime. Model-family fake-quantization accuracy coverage should not be mistaken for a single real backend supporting every family.

## Training / data

### No retraining objective or optimizer

SmoothQuant starts from a pretrained or instruction-tuned model and performs offline calibration and parameter reparameterization. It does not train the original weights, add trainable adapters, or optimize a supervised task loss with backpropagation.

There is no AWQ-style 20-candidate module-MSE search prescribed by this paper. Section 5.1 says a suitable $\alpha$ is selected by a quick grid search on a subset of the Pile validation set, but does not give one universal grid resolution or subset size. Do not invent those settings or borrow them from another method.

The main recipe calibrates smoothing factors and static quantizer steps with **512 random Pile examples**, then applies the same model to all downstream tasks (per Section 5.1). The executable default uses 512 text records truncated to at most 512 tokens, as described above.

| Setting | Main paper or inspected implementation |
|---|---|
| Calibration source | Pile/pretraining-domain text; validation subset for selecting migration strength |
| Calibration count | 512 examples in the main recipe |
| Current loader shuffle | Seed 42 |
| Current loader token limit | 512 per record by default, with truncation |
| OPT / BLOOM migration strength | 0.5 in the main experiments |
| GLM-130B migration strength | 0.75 |
| LLaMA Table 6 strength | 0.8 |
| Later families | Model-specific values in Table 7 |
| Static range calibration | After floating-point smoothing |
| GLM-specific static calibration | Clip the top 2% of tokens when calibrating static quantizer steps |
| Weight/channel scale floor | $10^{-5}$ in current smoothing helpers |
| Core symmetric denominator | 127 for eight-bit absmax quantization |
| Optimization | No gradient-based retraining |

The **GLM top-2% token clipping** is a model-specific static-range calibration choice reported in Section 5.2, not a rule to drop 2% of channels or clip every model's weights. The generic OPT static-scale helper collects maxima and does not implement this GLM-specific recipe.

### Benchmark tasks and averages

The paper evaluates OPT and BLOOM using `lm-evaluation-harness`, with tasks drawn from LAMBADA, HellaSwag, PIQA, WinoGrande, OpenBookQA, RTE, and COPA, plus WikiText language modeling. For GLM-130B it uses the official model evaluation path and a different task set, avoiding some benchmarks that appeared in that model's training data (per Section 5.1).

The definitions of "average accuracy" vary:

- **Table 1 and OPT/BLOOM columns of Table 4:** WinoGrande, HellaSwag, PIQA, LAMBADA.
- **Table 3:** seven zero-shot tasks.
- **GLM column of Table 4:** LAMBADA, MMLU, MNLI, QNLI.
- **Table 9:** LAMBADA, HellaSwag, PIQA, WinoGrande.

The averages cannot be mixed into a single column-wise model ranking. A 71.6% OPT baseline in one table and a 66.9% baseline in another do not conflict when the task set changes.

### Perplexity and later evaluation-code boundaries

Table 6 reports LLaMA WikiText-2 perplexity at sequence length **512**. Table 7 reports later model-family perplexity at sequence length **2048**, with per-token activation and per-output-channel weight quantization. These are not the same protocol or O-level.

For next-token language-model evaluation,

$$
\mathrm{PPL}
=\exp\left(
-\frac{1}{N_{\mathrm{pred}}}
\sum_{k=1}^{N_{\mathrm{pred}}}
\log p_\theta(x_k\mid x_{<k})
\right),
$$

where $N_{\mathrm{pred}}$ counts evaluated prediction targets, not prompt tokens that have no corresponding loss. Tokenizer, text joining, context boundaries, BOS handling, and model revision all affect the result.

The current [`ppl_eval.py`][ppl-code] joins WikiText-2-raw test text with blank lines, evaluates complete 2048-token chunks, and excludes each chunk's first token from the shifted-label loss. Its multiplication/division by 2048 cancels for equal-length chunks, leaving the mean next-token cross-entropy. It loads the base in **BF16**, although the manuscript's baseline rows are labeled FP16, and uses the fake-quantization model mapping.

Those code facts describe the pinned current evaluator. They do not justify changing the manuscript's labels or inferring that every historical result used the same dtype and exact preprocessing.

### Reproduction and deployment checklist

1. Pin model/tokenizer versions and calibration data; record actual token lengths/counts after preprocessing.
2. Collect original per-input-channel maxima, pool all consumers of a shared normalization, and choose/report $\alpha$.
3. Apply weight and normalization transformations and verify block-level floating-point equivalence, including biases, residuals, shared branches, and MoE routing.
4. For O3, measure static input/output quantizer steps on the transformed FP model. For dynamic schemes, implement the appropriate runtime reduction.
5. State weight and activation granularity independently. Per-output-channel weights are not per-input-channel activations.
6. Define code range, rounding, saturation, zero-range handling, accumulator dtype, output dtype, bias representation, and attention probability quantization.
7. Save a real integer checkpoint with scales if measuring compression; fake-quantized FP weights do not establish that outcome.
8. Record cache dtype, output head/embedding dtype, batch size, input and output lengths, device count, runtime versions, warmup, timing aggregation, and memory aggregation.
9. Match FP16 and quantized harnesses when reporting accuracy; compare speed against the same runtime unless a cross-runtime comparison is explicitly intended.

No optimizer schedule, calibration GPU-hour budget, or universal complete timing script is reported for all manuscript tables. These details should be recorded in a reproduction, not filled in with guesses.

## Results

### Activation granularity: numerically helpful is not necessarily GEMM-friendly

**Source: Table 1, OPT, four-task average accuracy.** These activation-granularity experiments motivate the representation change.

| Quantization | OPT-6.7B | OPT-13B | OPT-30B | OPT-66B | OPT-175B |
|---|---:|---:|---:|---:|---:|
| FP16 | 64.9% | 65.6% | 67.9% | 69.5% | 71.6% |
| INT8 per-tensor | 39.9% | 33.0% | 32.8% | 33.1% | 32.3% |
| INT8 per-token | 42.5% | 33.0% | 33.1% | 32.9% | 31.7% |
| INT8 per-channel | 64.8% | 65.6% | 68.0% | 69.4% | 71.4% |

Per-input-channel activation quantization preserves most of the accuracy, while per-token scaling alone does not solve persistent channel outliers. SmoothQuant seeks the former's numerical advantage without requiring its reduction-dimension scale inside a standard GEMM.

### OPT-175B: all seven tasks and perplexity

**Source: Table 3.** All task columns and the average are percentages; WikiText is perplexity, lower is better.

| Method | LAMBADA | HellaSwag | PIQA | WinoGrande | OpenBookQA | RTE | COPA | Average | WikiText PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 | 74.7% | 59.3% | 79.7% | 72.6% | 34.0% | 59.9% | 88.0% | 66.9% | 10.99 |
| W8A8 | 0.0% | 25.6% | 53.4% | 50.3% | 14.0% | 49.5% | 56.0% | 35.5% | 93080 |
| ZeroQuant | 0.0%* | 26.0% | 51.7% | 49.3% | 17.8% | 50.9% | 55.0% | 35.8% | 84648 |
| LLM.int8() | 74.7% | 59.2% | 79.7% | 72.1% | 34.2% | 60.3% | 87.0% | 66.7% | 11.10 |
| Outlier Suppression | 0.00% | 25.8% | 52.5% | 48.6% | 16.6% | 53.4% | 55.0% | 36.0% | 96151 |
| SmoothQuant-O1 | 74.7% | 59.2% | 79.7% | 71.2% | 33.4% | 58.1% | 89.0% | 66.5% | 11.11 |
| SmoothQuant-O2 | 75.0% | 59.0% | 79.2% | 71.2% | 33.0% | 59.6% | 88.0% | 66.4% | 11.14 |
| SmoothQuant-O3 | 74.6% | 58.9% | 79.7% | 71.2% | 33.4% | 59.9% | 90.0% | 66.8% | 11.17 |

The starred ZeroQuant result also covers the paper's attempt to keep self-attention input activations in FP16; that did not resolve OPT-175B's degradation (per Table 3 caption).

SmoothQuant-O3's average is close to FP16, **66.8% versus 66.9%**, and its perplexity is **11.17 versus 10.99**. LLM.int8() also preserves accuracy but uses mixed-precision outlier handling; the speed comparisons below show why accuracy alone does not establish an efficient implementation.

No O-level is identical to FP16 on every task, and no monotonic accuracy ranking follows from O1 through O3. The task scores are empirical outcomes with finite evaluation sets.

### Different >100B model families and different average definitions

**Source: Table 4.** OPT/BLOOM use the four-task average; GLM uses its different four-task suite. Columns are not directly comparable as model-quality rankings.

| Method | OPT-175B | BLOOM-176B | GLM-130B |
|---|---:|---:|---:|
| FP16 | 71.6% | 68.2% | 73.8% |
| W8A8 | 32.3% | 64.2% | 26.9% |
| ZeroQuant | 31.7% | 67.4% | 26.7% |
| LLM.int8() | 71.4% | 68.0% | 73.8% |
| Outlier Suppression | 31.7% | 54.1% | 63.5% |
| SmoothQuant-O1 | 71.2% | 68.3% | 73.7% |
| SmoothQuant-O2 | 71.1% | 68.4% | 72.5% |
| SmoothQuant-O3 | 71.1% | 67.4% | 72.8% |

BLOOM is easier to quantize than OPT under some baselines, while GLM is difficult. Static O3 loses **0.8 percentage points** on BLOOM and **1.0 point** on GLM relative to FP16, showing that the faster fixed-range scheme has an accuracy trade-off (per Table 4/Section 5.2). O1 is closer to FP16 for GLM.

### Instruction-tuned OPT-IML

**Source: Table 5, OPT-IML-30B.**

| Method | LAMBADA accuracy | WikiText PPL |
|---|---:|---:|
| FP16 | 69.12% | 14.26 |
| W8A8 | 4.21% | 576.53 |
| ZeroQuant | 5.12% | 455.12 |
| LLM.int8() | 69.14% | 14.27 |
| Outlier Suppression | 0.00% | 9485.62 |
| SmoothQuant-O3 | 69.77% | 14.37 |

The quantized model preserves language-model performance for this instruction-tuned checkpoint. The small LAMBADA increase is not proof that quantization improves instruction following, and these tests are not a conversational preference or instruction-compliance benchmark.

### LLaMA: an explicitly different perplexity protocol

**Source: Table 6, WikiText-2, 512-token sequences, per-token activation quantization, $\alpha=0.8$.**

| Method | LLaMA-7B | LLaMA-13B | LLaMA-30B | LLaMA-65B |
|---|---:|---:|---:|---:|
| FP16 | 11.51 | 10.05 | 7.53 | 6.17 |
| W8A8 SmoothQuant | 11.56 | 10.08 | 7.56 | 6.20 |

The source-reported degradation is small at every size. Preserve these exact reported baselines rather than replacing them with familiar values from another LLaMA paper or evaluator. This table's sequence length and baseline are not interchangeable with the later 2048-token results.

### Llama-2, Falcon, Mistral, and Mixtral

**Source: Table 7, WikiText-2, 2048-token sequences, per-token activations and per-output-channel weights.** These settings are not the main per-tensor-weight O3 scheme.

| Model | FP16 PPL | W8A8 SmoothQuant PPL | Alpha |
|---|---:|---:|---:|
| Llama-2-7B | 5.474 | 5.515 | 0.85 |
| Llama-2-13B | 4.950 | 4.929 | 0.85 |
| Llama-2-70B | 3.320 | 3.359 | 0.9 |
| Falcon-7B | 6.590 | 6.629 | 0.6 |
| Falcon-40B | 5.228 | 5.255 | 0.7 |
| Mistral-7B | 5.253 | 5.277 | 0.8 |
| Mixtral-8x7B | 3.842 | 3.893 | 0.8 |

This broadens the accuracy evidence to GQA, parallel/alternative decoder designs, and MoE. The source calls the results "lossless," but the perplexities are not identical and no statistical equivalence analysis is supplied. Approximately preserved measured performance is the supported reading.

The current official repository also advertises later Llama-3 and additional runtime integrations. Those are not extra rows silently added to the v7 manuscript's Table 7.

### Model scale and PyTorch context-stage efficiency

Figure 7 reports approximately preserved OPT accuracy across model scales under SmoothQuant-O3. Figure 8 reports up to **1.51x** speedup and **1.96x** memory reduction for the PyTorch backend (per Section 5.3/Figure 8).

The protocol generates all hidden states for a batch of **four** input sentences in one forward pass and records peak GPU memory. This is **context-stage latency**, not a single generated-token latency. The PyTorch experiments use OPT-6.7B, 13B, and 30B on one NVIDIA A100-80GB; the headline 1.51x case is OPT-30B at sequence length 256.

The paper reports that LLM.int8() is mostly slower than FP16 in those context tests because its mixed-precision decomposition introduces overhead, even though it also reduces memory. This is a comparison to the historical implementation, not a theorem about every later mixed-precision kernel.

### FasterTransformer: faster context or fewer GPUs

![Paper Figure 9: latency and aggregated memory for FasterTransformer FP16 and SmoothQuant-O3, with reduced device counts for the two largest models.](_assets/quantization_2022_smoothquant/fastertransformer-latency-memory.svg)

**Source: Figure 9 / Section 5.3, NVIDIA A100-80GB.** SQ abbreviates SmoothQuant-O3. The following table transcribes the labeled bars at two representative sequence lengths; the full figure also includes 128 and 1024.

| Model / sequence | FP16 GPUs | SQ GPUs | FP16 latency ms | SQ latency ms | FP16 memory GB | SQ memory GB |
|---|---:|---:|---:|---:|---:|---:|
| OPT-13B / 256 | 1 | 1 | 44 | 33 | 27 | 16 |
| OPT-13B / 512 | 1 | 1 | 87 | 63 | 27 | 17 |
| OPT-30B / 256 | 1 | 1 | 98 | 65 | 60 | 32 |
| OPT-30B / 512 | 1 | 1 | 186 | 119 | 61 | 34 |
| OPT-66B / 256 | 2 | 1 | 122 | 131 | 131 | 67 |
| OPT-66B / 512 | 2 | 1 | 236 | 229 | 134 | 69 |
| OPT-175B / 256 | 8 | 4 | 228 | 194 | 372 | 184 |
| OPT-175B / 512 | 8 | 4 | 432 | 366 | 378 | 189 |

For OPT-30B at 512 tokens, the rounded bars give approximately **1.56x** speedup over the already optimized FasterTransformer FP16 baseline (derived from Figure 9). This is not a comparison against unoptimized Hugging Face FP16.

For the larger models, the resource configuration changes: OPT-66B uses one rather than two GPUs, and OPT-175B uses four rather than eight. That is a capacity/cost result as well as a timing result. It is not an equal-device-count speedup.

The 66B/256 row is slightly **slower** at half the device count, 131 versus 122 ms. The paper's statement of similar or sometimes faster inference should not be rewritten as "every sequence length is faster." Peak-memory bars are aggregated values in this context-stage experiment, not just checkpoint sizes.

### Decoding-stage measurements

**Source: Table 8.** Latency is in ms and memory in GB as reported. Ratios are copied from the source, which can use more precise underlying measurements than the rounded displayed values.

| Model / GPUs | Batch | SeqLen | FP16 latency | SQ latency | Speedup | FP16 memory | SQ memory | Saving |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OPT-30B / 1 | 1 | 512 | 422 | 314 | 1.35x | 57 | 30 | 1.91x |
| OPT-30B / 1 | 1 | 1024 | 559 | 440 | 1.27x | 58 | 31 | 1.87x |
| OPT-30B / 1 | 16 | 512 | 2488 | 1753 | 1.42x | 69 | 44 | 1.59x |
| OPT-30B / 1 | 16 | 1024 | OOM | 3947 | - | OOM | 61 | - |
| OPT-175B / 8 | 1 | 512 | 426 | 359 | 1.19x | 44 | 23 | 1.87x |
| OPT-175B / 8 | 1 | 1024 | 571 | 475 | 1.20x | 44 | 24 | 1.85x |
| OPT-175B / 8 | 16 | 512 | 2212 | 1628 | 1.36x | 50 | 30 | 1.67x |
| OPT-175B / 8 | 16 | 1024 | 4133 | 3231 | 1.28x | 56 | 37 | 1.52x |

The prose calls these per-token decoding latencies and reports up to **1.42x** improvement. The table does not separately state generated-token count or a complete timing-aggregation recipe, so the values should not be converted into a new tokens/second claim without reproducing the benchmark.

The memory aggregation is also not explicitly restated in Table 8. In particular, the 44 GB value for an eight-GPU FP16 175B model cannot represent the model's full aggregate weight memory; the values are consistent with a per-device/sharded measurement. Keep them separate from Figure 9's aggregated peaks rather than treating their numerical difference as a compression improvement.

OOM versus a successful run is a capacity result, not a finite speedup ratio against a missing baseline. Larger batch/context state can also make the memory reduction less than the ideal twofold weight-bit reduction.

### MT-NLG 530B: accuracy

**Source: Table 9, four-task average accuracy.**

| Precision | LAMBADA | HellaSwag | PIQA | WinoGrande | Average |
|---|---:|---:|---:|---:|---:|
| FP16 | 76.6% | 62.1% | 81.0% | 72.9% | 73.1% |
| INT8 | 77.2% | 60.4% | 80.7% | 74.1% | 73.1% |

The reported average is unchanged at one-decimal precision, but individual task scores differ. Equal rounded averages do not establish identical model behavior.

### MT-NLG 530B: one eight-GPU node instead of sixteen GPUs

**Source: Table 10, Section 5.4.** Memory is reported across the serving configuration; the node has eight A100-80GB GPUs.

| SeqLen | Precision | GPUs | Latency ms | Memory GB |
|---|---|---:|---:|---:|
| 128 | FP16 | 16 | 232 | 1040 |
| 128 | INT8 | 8 | 253 | 527 |
| 256 | FP16 | 16 | 451 | 1054 |
| 256 | INT8 | 8 | 434 | 533 |
| 512 | FP16 | 16 | 838 | 1068 |
| 512 | INT8 | 8 | 839 | 545 |
| 1024 | FP16 | 16 | 1707 | 1095 |
| 1024 | INT8 | 8 | 1689 | 570 |

The strongest claim is fitting this >500B model into one eight-GPU node at roughly comparable latency while preserving the evaluated average accuracy. INT8 is not faster in every row: the 128-token case is 253 rather than 232 ms, and the 512-token case is nearly equal. The halved device count changes the systems comparison.

### O1-O3 overhead ablation

**Source: Table 11, PyTorch, batch size four; latency in ms.**

| Method | OPT-13B / 256 | OPT-13B / 512 | OPT-30B / 256 | OPT-30B / 512 |
|---|---:|---:|---:|---:|
| FP16 | 152.6 | 296.3 | 343.0 | 659.9 |
| LLM.int8() | 237.1 | 371.5 | 387.9 | 654.9 |
| SmoothQuant-O1 | 124.5 | 243.3 | 246.7 | 490.7 |
| SmoothQuant-O2 | 120.5 | 235.1 | 240.2 | 478.3 |
| SmoothQuant-O3 | 112.1 | 223.1 | 227.6 | 458.4 |

O3 is faster than O2, which is faster than O1 in these four cases. The result illustrates the cost of runtime range computation and finer granularity after smoothing has made coarse quantization accurate enough.

LLM.int8() is not literally slower in every entry: its OPT-30B/512 latency, **654.9 ms**, is slightly below FP16's **659.9 ms**. The paper appropriately describes it as "mostly" slower.

## Limitations & follow-ups

### Equivalent floating-point transformation is not lossless quantization

The scale transformation preserves the unquantized real-valued function, apart from normal finite-precision rounding when parameters are updated. Subsequent activation, weight, bias, output, and attention-probability quantization all introduce errors.

The term "lossless" in the abstract, conclusion, and later table captions describes small empirical degradation, not bitwise equivalence. Static O3 has measurable average-accuracy losses on BLOOM and GLM, and the later perplexities are not identical. The calibration-based scale heuristic is not a task-loss optimum.

### Calibration and alpha remain model-dependent

Persistent activation channels make offline calibration effective, but their magnitudes can change with input distribution, context, and layer behavior. A static range can clip unseen larger values or waste resolution when the actual values are much smaller.

Dynamic O1/O2 mitigate range mismatch at additional runtime cost. Larger $\alpha$ values used for later models do not contradict the OPT sweet spot: architecture, statistics, and quantization granularity differ. There is no justified universal prescription to use 0.5 or to use the Table 7 values with the main O3 quantizer.

### Graph mapping and fake evaluation are not deployment guarantees

Normalization folding must compensate every consumer, including parallel branches and MoE routers. It must not move nonuniform scaling through a nonlinear activation without a valid graph identity.

The official fake evaluator and real OPT implementation differ materially: floating-point versus integer storage/arithmetic, dynamic versus fixed activation steps, probability quantization, and cache handling. The current base evaluator uses BF16, while manuscript baseline labels say FP16. These boundaries should be explicit in a reproduction.

The real export also retains floating-point embeddings and output head. A backend's supported model classes, bias assumptions, tensor layouts, and saturation behavior need validation; the theoretical reparameterization alone does not wire them.

### Serving phase, kernel quality, and memory aggregation matter

INT8 peak matrix throughput is not end-to-end speedup. Norms, softmax, residuals, cache reads/writes, tensor-parallel communication, scheduling, and kernel launches remain. Static quantization reduces some overhead, not all of it.

The paper's context-stage, decoding-stage, PyTorch, and FasterTransformer results use different workloads and implementations. Some comparisons reduce GPU count, and Table 8 does not use the same clearly aggregated memory presentation as Figure 9. Pooling these numbers into one generic "1.56x faster and half the GPUs" claim would hide the actual conditions.

### KV-cache compression is a separate implementation choice

For $L$ decoder layers, batch $B$, cached length $T_{\mathrm{ctx}}$, $H_{\mathrm{KV}}$ KV heads, head width $d_h$, and $p$ bytes per cache scalar, approximate storage is

$$
M_{\mathrm{KV}}\approx
2LB T_{\mathrm{ctx}}H_{\mathrm{KV}}d_h p.
$$

The factor two counts keys and values. GQA changes $H_{\mathrm{KV}}$, which need not equal the query-head count.

An INT8 cache can reduce the main cache tensor bytes from $p=2$ to $p=1$, but metadata, layout, and dequantization cost remain. The inspected real OPT code has an INT8 cache; a fake-quantized FP model does not gain that storage reduction. A different serving backend may make a different choice.

Appendix A emphasizes that cache memory cannot be ignored for large batch/context workloads. Its illustrative **3 TB** cache at batch 512 and context 2048 comes from cited prior analysis, not an extra measured SmoothQuant result or a universal value for all models.

### Comparison with weight-only quantization

[GPTQ](quantization_2022_gptq.md) and [AWQ](quantization_2023_awq.md) primarily address low-bit weight storage with floating-point activations. They can benefit memory-bound token generation through reduced weight traffic and fused dequantization. SmoothQuant targets integer weight-and-activation arithmetic and can be attractive when more tokens are processed together.

Appendix A deliberately avoids a direct GPTQ speed ranking because the historical GPTQ kernel, supported workloads, model-specific optimization, and serving runtime differed. Its claims about that historical kernel are not restrictions on every modern GPTQ implementation.

The paper proposes investigating a combination with GPTQ and lower-bit weight/activation arithmetic, including W4A4, as future work. It does not demonstrate a generally lossless W4A4 method. Nor does the eight-bit equalization recipe prove that the same accuracy will hold at four bits.

### Later integrations are follow-ups, not new historical baselines

The [official repository](https://github.com/mit-han-lab/smoothquant) documents integrations into TensorRT-LLM, ONNX Runtime, Intel Neural Compressor, and other platforms, plus subsequent model and accelerator coverage. These are useful deployment directions, but their later kernels and measurements should not be mixed into the manuscript's CUTLASS/FasterTransformer results without separate attribution.

For a matched comparison, keep model/tokenizer revisions, bit widths, granularity, cache policy, task harness, batch/context/output lengths, hardware, device count, and runtime version fixed or clearly explain the intentional difference.

## Links

- **arXiv:** [abstract](https://arxiv.org/abs/2211.10438v7) / [HTML](https://arxiv.org/html/2211.10438v7) / [PDF](https://arxiv.org/pdf/2211.10438v7).
- **Official code:** [mit-han-lab/smoothquant](https://github.com/mit-han-lab/smoothquant) / [inspected snapshot](https://github.com/mit-han-lab/smoothquant/tree/c61476d728e42ae0d8a35e7e78494edcac3237b5).
- **Real INT8 dependency:** [Guangxuan-Xiao/torch-int](https://github.com/Guangxuan-Xiao/torch-int) / [inspected snapshot](https://github.com/Guangxuan-Xiao/torch-int/tree/65266db1eadba5ca78941b789803929e6e6c6856).
- **Method/code evidence:** [smoothing and shared-consumer folding][smooth-code], [activation and static calibration][calib-code], [fake quantization][fake-code], [OPT integer model and cache][opt-code], [export stages][export-code], [current perplexity evaluator][ppl-code], [real linear epilogues][torch-linear-code], [real BMM scale coefficients][torch-bmm-code], [normalization/quantization module][torch-fused-code], and [low-level numerical helpers][torch-quant-code].
- **Hugging Face:** [official OPT-30B SmoothQuant checkpoint](https://huggingface.co/mit-han-lab/opt-30b-smoothquant); the README lists additional model sizes and activation-scale files.
- **Project page:** the [official repository overview](https://github.com/mit-han-lab/smoothquant#readme) provides the method, artifacts, and integration news.
- **Blog / deployment follow-ups:** official README integration links, including [ONNX Runtime's SmoothQuant example](https://github.com/microsoft/onnxruntime-inference-examples/tree/main/quantization/language_model/llama/smooth_quant) and [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM).
- **Talks / videos:** [author-linked presentation](https://youtu.be/U0yvqjdMfr0) / [official slides](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/assets/SmoothQuant.pdf).
- **Venue:** [ICML 2023 / PMLR page](https://proceedings.mlr.press/v202/xiao23c.html) / [conference PDF](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf).
- **Papers with Code:** not used as primary evidence; the canonical manuscript, proceedings, and official code provide the sources.
- **BibTeX:** adapted from the official proceedings entry. The conference year is 2023; the filename uses the original preprint year.

```bibtex
@InProceedings{pmlr-v202-xiao23c,
  title = {SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models},
  author = {Xiao, Guangxuan and Lin, Ji and Seznec, Mickael and Wu, Hao and
            Demouth, Julien and Han, Song},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning},
  pages = {38087--38099},
  year = {2023},
  volume = {202},
  series = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url = {https://proceedings.mlr.press/v202/xiao23c.html}
}
```

- **Related local recaps:** [GPTQ](quantization_2022_gptq.md), [AWQ](quantization_2023_awq.md), [QLoRA](peft_2023_qlora.md), [LoRA](peft_2021_lora.md), and [IA3 / T-Few](peft_2022_ia3-t-few.md).
- **Related primary papers:** [LLM.int8()](https://arxiv.org/abs/2208.07339), [ZeroQuant](https://arxiv.org/abs/2206.01861), [Outlier Suppression](https://arxiv.org/abs/2209.13325), and [cross-layer equalization / data-free quantization](https://arxiv.org/abs/1906.04721).

[smooth-code]: https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py
[calib-code]: https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py
[fake-code]: https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py
[opt-code]: https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py
[export-code]: https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/export_int8_model.py
[ppl-code]: https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/ppl_eval.py
[torch-linear-code]: https://github.com/Guangxuan-Xiao/torch-int/blob/65266db1eadba5ca78941b789803929e6e6c6856/torch_int/nn/linear.py
[torch-bmm-code]: https://github.com/Guangxuan-Xiao/torch-int/blob/65266db1eadba5ca78941b789803929e6e6c6856/torch_int/nn/bmm.py
[torch-fused-code]: https://github.com/Guangxuan-Xiao/torch-int/blob/65266db1eadba5ca78941b789803929e6e6c6856/torch_int/nn/fused.py
[torch-quant-code]: https://github.com/Guangxuan-Xiao/torch-int/blob/65266db1eadba5ca78941b789803929e6e6c6856/torch_int/functional/quantization.py
