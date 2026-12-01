# AWQ: Activation-aware Weight Quantization - Lin et al., 2023

> **arXiv:** [2306.00978v6](https://arxiv.org/abs/2306.00978v6), revised 25 April 2026; originally posted 1 June 2023. **Venue:** [MLSys 2024](https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html), Best Paper Award. **Affiliations:** MIT, Shanghai Jiao Tong University, NVIDIA, Tsinghua University, MIT-IBM Watson AI Lab, and UMass Amherst.
>
> **Authors:** Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. The manuscript identifies Ji Lin and Jiaming Tang as algorithm co-leads, and Haotian Tang and Shang Yang as system co-leads.
>
> **Title and version scope:** The arXiv abstract page uses *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*; the manuscript and proceedings add *On-Device*. This recap follows the complete v6 manuscript. Implementation details are separately pinned to official repository commit [`d6e797a42b9ef7778de8ee2352116e0f48a78d61`](https://github.com/mit-han-lab/llm-awq/tree/d6e797a42b9ef7778de8ee2352116e0f48a78d61), rather than treating an evolving codebase as the exact historical experiment configuration.

## TL;DR

AWQ is a post-training, weight-only quantization method: measure which input channels carry large activations, scale their weight columns before low-bit quantization, and compensate with inverse activation scaling so that the original floating-point function is unchanged before rounding. Its calibration search selects channel scales and clipping bounds without backpropagation or freely fitting replacement weights; the final quantized linear weights do **not** retain the motivating 1% of salient channels in FP16. The paper demonstrates strong grouped INT3/INT4 accuracy across language, instruction-following, coding, mathematical, and multimodal tasks, and pairs the algorithm with **TinyChat**, whose fused dequantization and broader runtime optimizations turn reduced weight traffic into measured edge-device speedups. Accuracy preservation, reduced storage, and end-to-end acceleration are related but distinct contributions; none follows automatically from the others.

## Problem & motivation

### Storage and bandwidth, not just arithmetic

An autoregressive decoder repeatedly uses a large set of weights to generate one new token. At batch size one, a matrix-vector operation performs relatively little computation per byte of weight traffic: the same model weights must be read again for successive generated tokens, even when attention reuses a KV cache. Large weight tensors consequently create two barriers: the model may not fit in memory, and a model that fits may still generate slowly because of limited memory bandwidth.

Replacing a selected FP16 weight with four bits reduces its raw storage from two bytes to half a byte. This is the origin of the familiar **fourfold weight-storage reduction**, not a guarantee that the entire model, its runtime memory, or its latency becomes exactly four times smaller. Group metadata, unquantized tensors, temporary buffers, and the attention cache remain.

The paper focuses on **W4A16** and **W3A16**: low-bit integer weights with floating-point activations. Activations are not quantized to INT4/INT3. This makes the method attractive for memory-bound decoding, but it also means a kernel must efficiently combine packed integer storage with floating-point computation. On the target platforms, simply saving a smaller checkpoint and then materializing FP16 weights before each operation does not deliver the intended bandwidth benefit.

### Why ordinary rounding loses important information

For an output row $r$ of a linear layer,

$$
y_r=\sum_{j=1}^{n}W_{rj}x_j+b_r.
$$

Here $W_{rj}$ is the weight connecting input channel $j$ to output channel $r$, $x_j$ is that input activation, and $b_r$ is the bias. If quantization changes the weight by $\epsilon_{rj}$, the output changes by

$$
\delta y_r=\sum_{j=1}^{n}\epsilon_{rj}x_j.
$$

An identical weight-rounding error has a much larger effect when multiplied by a large activation. Therefore, choosing important weights by their own magnitudes alone can miss the channels that matter most to the layer's computation.

AWQ's motivating experiment keeps a small fraction of **input channels' weights** in FP16, selecting channels by activation magnitude, weight magnitude, or randomly. Activation-based selection is dramatically more useful: for OPT-6.7B at INT3-g128, Table 1 reports perplexity **23.54** with ordinary rounding and **11.39** with 1% activation-selected FP16 channels, against **10.86** for FP16. Keeping 1% according to weight magnitude or randomly gives **22.37** and **24.23**, respectively (per Table 1).

That experiment diagnoses the problem, but mixed-precision exceptions complicate a fast low-bit kernel. AWQ's actual solution is to protect important channels through an equivalent change of coordinates, while preserving a uniform low-bit representation for the selected linear weights.

### What AWQ changes relative to earlier approaches

[GPTQ](quantization_2022_gptq.md) minimizes an activation-weighted reconstruction error using approximate second-order information and compensating updates to remaining weights. AWQ instead constrains its choices to channel rescaling and clipping, followed by ordinary grouped quantization. It does not train new free weight values with gradient descent, and it does not perform GPTQ's sequential error-compensation updates.

[SmoothQuant](https://arxiv.org/abs/2211.10438) also uses an exact weight/activation rescaling, but primarily addresses difficult **activation quantization** in a W8A8 setting. AWQ deliberately keeps activations floating-point and uses the reparameterization to improve low-bit **weight** quantization. The mathematical similarity does not make the quantization target, scaling objective, or inference kernel interchangeable.

## Key idea

### An exact transformation before quantization

Use column-oriented activations:

- $W\in\mathbb{R}^{m\times n}$: the original linear weight matrix.
- $X\in\mathbb{R}^{n\times T}$: $T$ calibration token activations.
- $b\in\mathbb{R}^{m}$: optional bias.
- $s\in\mathbb{R}_{>0}^{n}$: a positive scale for each input channel.
- $S=\operatorname{diag}(s)$: the diagonal scaling matrix.
- $Q_{b_{\mathrm{w}}}$: a grouped weight quantizer with weight bit width $b_{\mathrm{w}}$.

The transformation is

$$
WX=(WS)(S^{-1}X).
$$

Thus weight column $j$ is multiplied by $s_j$, while activation channel $j$ is divided by the same factor. With a bias, the full identity is

$$
WX+b\mathbf{1}^{\top}=(WS)(S^{-1}X)+b\mathbf{1}^{\top},
$$

where $\mathbf{1}\in\mathbb{R}^{T}$ contains ones. The current layer's bias is unchanged. The equality is exact in real arithmetic; FP16 execution and folding introduce normal floating-point rounding.

After quantization, the effective weight matrix becomes

$$
\widehat W_{\mathrm{eff}}=Q_{b_{\mathrm{w}}}(WS)S^{-1},
\qquad
\widehat Y=Q_{b_{\mathrm{w}}}(WS)S^{-1}X+b\mathbf{1}^{\top}.
$$

Now the transformation matters: rounding $WS$ is not generally equivalent to rounding $W$ and then multiplying by $S$. Proper scaling can give important channels a finer effective quantization step in the original coordinates.

### Salience is an activation statistic

For input channel $j$, AWQ measures the average absolute activation

$$
a_j=\frac{1}{T}\sum_{t=1}^{T}|X_{jt}|.
$$

The paper's search family is

$$
s_j=a_j^\alpha,
\qquad
\alpha^*=\operatorname*{arg\,min}_{\alpha}\mathcal L(a^\alpha).
$$

$\alpha$ is a shared scalar controlling the contrast between large- and small-activation channels. With $\alpha=0$, all scales are one; larger $\alpha$ gives stronger relative protection to high-activation channels. A shared exponent makes the search small instead of learning a separate arbitrary scale for every channel.

This is **not** a hard threshold that keeps important channels floating-point. Nor is the inspected search based on weight norms: its statistic is mean absolute activation, and its candidate family follows paper Equation 5. Other implementations or later variants may use different scale formulas.

### Why scaling can help, and why it can also hurt

The paper explains the effect using a simplified symmetric quantizer:

$$
Q(w)=\Delta\operatorname{Round}(w/\Delta),
\qquad
\Delta=\frac{\max_{u\in G}|u|}{2^{N-1}},
$$

where $G$ is a quantization group, $N$ is the number of weight bits, and $\Delta$ is the group's quantization step (paper Equation 1). This is an explanatory model, not a complete packed signed-code specification; the practical affine grouped quantizer below uses a different range definition.

Define the signed rounding residual

$$
r(z)=\operatorname{Round}(z)-z.
$$

For one contribution $wx$, before and after a positive channel scale $s$,

$$
\epsilon_{\mathrm{original}}
=\Delta\,r(w/\Delta)x,
$$

$$
\epsilon_{\mathrm{scaled}}
=\frac{\Delta'}{s}\,
r(ws/\Delta')x.
$$

$\Delta'$ is the group step after the affected weights are scaled. If the residuals have similar statistics and the group range changes little, the typical absolute-error ratio is approximately

$$
\frac{\mathbb{E}|\epsilon_{\mathrm{scaled}}|}
{\mathbb{E}|\epsilon_{\mathrm{original}}|}
\approx\frac{\Delta'}{\Delta}\frac{1}{s}.
$$

Scaling a few important channels can therefore reduce their effective step by roughly $s$. However, scaling can enlarge a group's extrema and increase $\Delta'$ for **every** weight in that group. Unscaled channels can become less accurate, and a changed rounding boundary can improve or worsen an individual weight unpredictably.

The paper's stated average rounding error of **0.25** should be understood as the average **absolute** residual under an approximately uniform rounding phase, with absolute residuals between zero and one-half. The signed residual has mean approximately zero under that model. Neither uniform rounding phase nor an unchanged group range is a universal property of trained weights.

Consequently, the error ratio is a heuristic, not a deterministic guarantee or a monotonic theorem about perplexity. The scale-search objective tests actual quantized outputs because this trade-off cannot be resolved from salience alone.

![Paper Figure 2: activation-based mixed-precision protection motivates scaling all selected weights before uniform low-bit quantization.](_assets/quantization_2023_awq/activation-aware-scaling.svg)

**Figure 2, mechanism:** ordinary rounding can damage activation-salient channels; retaining those channels in FP16 helps but complicates deployment; equivalent rescaling aims to preserve their contribution with uniformly low-bit weights. The printed illustrative perplexities are not substituted for the separately reported Table 1-3 measurements.

## How it works

### 1. Define quantization groups and the actual numerical grid

Partition each output row into contiguous groups of $g$ **input-channel weights**. In the main experiments, $g=128$ unless stated otherwise. Each output-row/group pair gets its own quantizer parameters, while the activation-aware scale $s_j$ is shared across output rows of the affected weight matrix.

For a group vector $v$, the inspected [`pseudo_quantize_tensor`][quant-code] uses unsigned affine quantization when `zero_point=True`. Let

$$
K=2^{b_{\mathrm{w}}}-1,\qquad
\ell=\min_j v_j,\qquad
h=\max_j v_j,
$$

$$
d=\frac{\max(h-\ell,10^{-5})}{K},
\qquad
z=\operatorname{clip}\!\left(-\operatorname{Round}(\ell/d),0,K\right).
$$

Then

$$
q_j=\operatorname{clip}\!\left(\operatorname{Round}(v_j/d)+z,0,K\right),
\qquad
\widehat v_j=d(q_j-z).
$$

$d$ is the dequantization scale, $z$ the integer zero point, and $q_j$ the stored code. PyTorch's rounding behavior applies in this implementation. Grouping reshapes the matrix into one row per original output-row/group pair and requires input width divisible by $g$.

The $10^{-5}$ minimum range prevents division by zero; it is not proof that all degenerate groups reconstruct exactly. The unsigned affine grid and its zero-point clamp also matter for groups whose values are entirely on one side of zero. These details distinguish executable quantization from the paper's simplified symmetric error derivation.

Pseudo-quantization returns reconstructed floating-point weights on this grid. It can estimate accuracy without reducing their storage. Actual compression requires integer-code packing and an appropriate runtime.

### 2. Capture full-precision calibration activations

The official [`run_awq`][pre-quant-code] works one transformer block at a time:

1. Tokenize calibration text and obtain the hidden-state input to the first transformer block.
2. Move one block to the GPU and attach hooks to its linear layers.
3. Run that block to cache linear inputs and compute its output for the next block.
4. Search scales using these cached inputs.
5. Apply graph-equivalent scaling, and inverse-scale the affected cached inputs.
6. Search and apply weight clipping.
7. Save scale/clipping records, move the block back to CPU, and continue.
8. Apply the resulting records to a fresh model when needed, then pseudo-quantize for evaluation or replace linears with packed quantized modules.

An important ordering detail: **the next block's hidden-state input is computed before the current block's scaling/clipping updates**. The search does not propagate the newly clipped or finally packed/quantized block's output onward as its calibration trajectory. It is therefore not a progressively quantized-block reconstruction pipeline.

The method keeps the immutable full-precision comparison output for each scale search and restores temporary candidate weight changes. Calibration statistics and the final transformed model are separate stages.

### 3. Search channel scales with a small output-error objective

For a single linear layer, paper Equation 4 is

$$
s^*=\operatorname*{arg\,min}_{s>0}
\left\|Q_{b_{\mathrm{w}}}(W\operatorname{diag}(s))
\operatorname{diag}(s)^{-1}X-WX\right\|.
$$

For a fixed norm, minimizing the norm or its square gives the same ordering. The implementation uses a mean squared difference evaluated in FP32. More generally, if $F$ is the inspected attention or MLP module, the candidate loss is

$$
\mathcal L_{\mathrm{module}}(s)
=\frac{1}{|\mathcal I|}
\sum_{i\in\mathcal I}
\left[F_s(X)_i-F_{\mathrm{original}}(X)_i\right]^2,
$$

where $\mathcal I$ indexes output elements. $F_s$ replaces the selected linear weights by $Q(W_kS)S^{-1}$ but otherwise executes the target module, including its nonlinear operations. The shared candidate can affect several consumers, such as Q/K/V projections or both projections entering a gated MLP.

The literal [`auto_scale_block`][scale-code] search is:

1. Flatten batch and token dimensions and compute $a_j=\operatorname{mean}|X_j|$.
2. Evaluate **20** exponents

   $$
   \alpha_k=k/20,\qquad k=0,1,\ldots,19.
   $$

   These are $0,0.05,\ldots,0.95$. The paper describes the interval $[0,1]$; the inspected loop does **not** include the endpoint one.

3. Construct and normalize each scale:

   $$
   u_j=\max(a_j^{\alpha_k},10^{-4}),
   \qquad
   s_j=\frac{u_j}{\sqrt{(\max_i u_i)(\min_i u_i)}}.
   $$

   The positive floor makes inverse scaling well-defined. The common normalization balances the extremes and gives $\min_j s_j\max_j s_j=1$ in real arithmetic.

4. Temporarily multiply each selected FC's input columns by $s$, pseudo-quantize its weights, and divide those columns by $s$ again. This produces the effective candidate $Q(WS)S^{-1}$ while leaving the target module's external inputs unchanged during the trial.
5. Run the target module and compare its output with the original output using FP32 MSE.
6. Restore the original module state after the trial.
7. Keep the candidate with strictly smaller loss. The first candidate wins a tie.

For an ideal positively homogeneous quantizer, multiplying all $s_j$ by a common positive constant cancels after dequantization and inverse scaling. This motivates the normalization. Actual floating-point arithmetic and the quantizer's minimum-range floor can break perfect invariance in edge cases.

The search is small and has no optimizer, learning rate, or backward pass. Nevertheless, it **does evaluate calibration-dependent reconstruction error**. The abstract's phrase "no reconstruction" should be read as no gradient-based/free-weight reconstruction or GPTQ-style regression, not as "the implementation only reads activation means and never compares outputs." Both scale selection and clipping use more calibration information than a channel average alone.

### 4. Fold the inverse scaling into the actual computation graph

The identity $WX=(WS)(S^{-1}X)$ is easy for an isolated linear layer. Making it true in a transformer requires respecting normalization, branching, nonlinearities, biases, attention heads, and residual connections. The official [fusion helpers][scale-code] provide several cases.

**Normalization followed by one or more FCs.** If a LayerNorm or RMSNorm output is

$$
h_j=\gamma_j\,n_j(x)+\beta_j,
$$

divide $\gamma_j$ and, when present, $\beta_j$ by $s_j$, and multiply every relevant following FC's input column by $s_j$. The normalized statistic $n_j(x)$ is unchanged; only its output affine parameters change. RMSNorm usually has no $\beta$.

The transformation acts on the **normalization output**, not by arbitrarily dividing the normalization input and assuming its variance statistics remain unchanged. If several FCs consume the same normalized activation, they need the same compensation. The inspected Llama-style attention case scales Q, K, and V together; the gated-MLP input case scales both gate and up projections.

**Linear producer followed by a linear consumer.** For

$$
u=Ax+c,\qquad y=Bu+d,
$$

replace

$$
A'=S^{-1}A,\qquad c'=S^{-1}c,\qquad B'=BS.
$$

Then $B'(A'x+c')+d=y$. Both the producer's output rows and its bias must be inverse-scaled. The consumer's output bias remains unchanged.

This case is only valid where the intervening graph preserves the scaling. For a positive-homogeneous activation such as ReLU, positive diagonal scaling commutes with the activation. It does **not** generally commute with GELU or SiLU.

**GELU activation output followed by an FC.** Where applicable, the implementation introduces a [`ScaledActivation`][runtime-code]:

$$
\widetilde\phi(u)=S^{-1}\phi(u),\qquad B'=BS.
$$

The division happens **after** the nonlinearity. One must not replace this with $\phi(S^{-1}u)$, which would change the function for nonhomogeneous activations. This wrapper can retain an activation-scaling operation rather than eliminating every multiplication/division from the runtime.

The same algebra holds for SiLU, but the inspected `scale_gelu_fc` helper asserts a GELU-family activation even though `apply_scale` lists SiLU in its dispatch. That listing alone does not establish a working generic SiLU-folding path. The Llama-style gated-MLP transform below uses the linear up branch instead.

**A gated MLP's up/down pair.** In a Llama-style gated MLP,

$$
h=\operatorname{SiLU}(Gx)\odot(Ux),
\qquad
y=Dh,
$$

$G$ is the gate projection, $U$ the up projection, $D$ the down projection, and $\odot$ denotes elementwise multiplication. Replacing $U$ with $S^{-1}U$ and $D$ with $DS$ gives

$$
\operatorname{SiLU}(Gx)\odot(S^{-1}Ux)
=S^{-1}h.
$$

The gate nonlinearity is not rescaled. This is why inverse-scaling the linear **up branch**, rather than moving a factor through SiLU, can preserve the gated computation. Any up-projection bias needs the same inverse scaling.

**Attention's value/output pair.** If attention probabilities $P$ are unchanged, then

$$
P(VS^{-1})=(PV)S^{-1}
$$

in token-major notation. An inverse scale on value features can be compensated by scaling the output projection's input columns. This assumes compatible head layouts and a consistent feature mapping.

Grouped-query attention complicates the mapping: multiple query heads share a smaller set of KV heads, so arbitrary independent output-head scales cannot always be absorbed into the shared value projection. The inspected Llama-style code only applies its V/O scaling path when the value and output projection weight shapes match; otherwise it skips **that internal transform**, not AWQ for the model. This implementation-level condition is distinct from the paper's broader GQA accuracy experiments.

Across all cases, graph transformations should be verified on the **full block**, not just one FC. Shared consumers and residual branches must preserve the intended unquantized function.

### 5. Search clipping bounds after scaling

The paper additionally clips weights to minimize quantization MSE. The inspected [`auto_clip_layer`][clip-code] implements a local group-contribution objective.

For output row $r$ and input group $G_c$, let the already scaled weights and activations be $W'=WS$ and $X'=S^{-1}X$. Define

$$
M_{rc}=\max_{j\in G_c}|W'_{rj}|,
\qquad
v_{rc}(\tau)=\operatorname{clip}
\left(W'_{r,G_c},-\tau,\tau\right).
$$

For candidate bound $\tau$, the local loss is

$$
\mathcal L_{rc}^{\mathrm{clip}}(\tau)
=\frac{1}{T_s}\sum_{t=1}^{T_s}
\left[
\sum_{j\in G_c}
\left(Q_{b_{\mathrm{w}}}(v_{rc}(\tau))_j-W'_{rj}\right)
X'_{jt}
\right]^2.
$$

$T_s$ is the number of sampled calibration tokens. The comparison target is the **unclipped floating-point group contribution**, not the clipped group itself. Clipping can sacrifice an extreme value to reduce the step and improve many other weights.

The implementation:

- Reshapes weights into output-row/group tiles and inputs into matching input groups.
- Uses `n_grid=20` and `max_shrink=0.5`, giving **10 tested bounds**:

  $$
  \tau_i=M_{rc}(1-i/20),\qquad i=0,1,\ldots,9.
  $$

  Thus the tested fractions are $1,0.95,\ldots,0.55$; **0.50 is not tested**.

- Uses a token stride $\lfloor T/512\rfloor$ with default `n_sample_token=512`. This is approximate subsampling, not a guarantee of exactly 512 tokens; the implementation expects enough tokens for a nonzero stride.
- Processes output channels in chunks of 256 when divisible by 256, otherwise chunks of 64 with a divisibility assertion.
- Keeps a separate best bound for every output-row/group pair.
- Skips names containing `q_`, `k_`, `query`, `key`, or `Wqkv`, reflecting the difficulty of using this simple clipping objective for QK interactions and fused QKV projections.

The clipping threshold is symmetric, but the subsequent quantizer can still be **asymmetric affine**. Symmetric clipping does not imply a signed symmetric integer grid.

The group-contribution objective is a proxy for whole-layer error. If $e_c(t)$ is a group's output error, full output MSE contains

$$
\mathbb E\left[\left(\sum_c e_c(t)\right)^2\right]
=\sum_c\mathbb E[e_c(t)^2]
+2\sum_{c<c'}\mathbb E[e_c(t)e_{c'}(t)].
$$

Optimizing individual groups ignores the cross-group terms. It is therefore not an exact minimization of the full matrix output MSE.

Finally, `apply_scale` updates the cached activation features by inverse scaling before clipping. Searching clipping on scaled weights with **unscaled** cached activations would evaluate the wrong effective computation.

### 6. Keep the algorithm, packed representation, and runtime separate

```mermaid
flowchart TD
    A["FP model and calibration text"] --> B["FP block pass: cache linear inputs"]
    B --> C["Mean absolute activation per input channel"]
    C --> D["20 scale candidates"]
    B --> D
    D --> E["Temporary quantized module outputs; FP32 MSE"]
    E --> F["Restore each trial; retain best scales"]
    F --> G["Graph-equivalent weight and activation scaling"]
    G --> H["Inverse-scale cached inputs"]
    H --> I["Search group clipping; apply selected bounds"]
    I --> J["Save scale and clipping records"]
    J --> K["Grouped affine quantization"]
    K --> L["Fake-quantized weights for accuracy evaluation"]
    K --> M["Integer packing plus group metadata"]
    M --> N["TinyChat fused dequantization and linear kernels"]
    N --> O["Attention, normalization, cache and runtime fusion"]
    O --> P["Generated tokens"]
```

**Author's reconstruction:** calibration search determines a reparameterization and clipping recipe; quantization creates grid values; packing creates a storage format; runtime kernels deliver execution. Neither pseudo-quantization nor a downloaded precomputed scale file, by itself, provides accelerated low-bit inference.

The inspected [`WQLinear`][runtime-code] real-quantized module supports **four-bit** weights, even though the paper studies three-bit and two-bit accuracy configurations too. It packs integer codes into an INT16 tensor with shape $(m/4,n)$, retaining four bits per original weight. The packing combines:

1. A permutation within 32-element input-channel tiles.
2. The eight-element order $[0,2,4,6,1,3,5,7]$ for fast dequantization.
3. A four-output-row, 64-input-column tile arrangement.
4. Four nibbles per INT16 storage element.

This modern layout includes more than the paper's isolated eight-weight permutation. It is a kernel-specific format, not an interchangeable universal "AWQ file format." Dimensions, groups, metadata layout, and packing must match the consuming kernel.

The module stores floating-point `scales` and `scaled_zeros`, with the latter representing $-dz$. Dequantization is

$$
\widehat w=dq+(-dz).
$$

These metadata arrays are transposed and padded for kernel alignment. Their names should not be mistaken for an unpadded array of raw integer zero points. The inspected kernel dispatch uses GEMV for fewer than eight input vectors and GEMM otherwise; this is an implementation choice, not a mathematical feature of AWQ.

For an idealized group of $g$ four-bit weights with two unpadded FP16 metadata values, the storage is

$$
4+\frac{32}{g}\quad\text{bits per weight}.
$$

At $g=128$, that is **4.25 bits**, or about **3.76x** smaller than FP16 for those weights, before padding and remaining tensors. Other formats can encode zero points differently. The whole-model ratio depends on what is quantized and on runtime state.

### 7. TinyChat turns lower traffic into a speedup

**Memory-bound decoding.** For a matrix-vector operation, approximately $2mn$ FLOPs use $2mn$ FP16 weight bytes, giving roughly one FLOP per weight byte. Four-bit weight storage gives approximately four FLOPs per weight byte before metadata and other traffic. The paper's RTX 4090 discussion uses **165 TFLOPS** peak compute and about **1 TB/s** bandwidth, so both intensities remain far below the compute-bound ridge (per Section 4.1).

The paper profiles a 200-token context pass at about **10 ms** and generation of 20 tokens at about **310 ms**, emphasizing different prefill and decode regimes (per Section 4.1). Its prose calls the profiled model LLaMA-7B while Figure 3's caption calls it Llama-2-7B; these labels should not be silently treated as an exact configuration match.

**On-the-fly dequantization.** TinyChat loads packed low-bit weights and dequantizes them inside MM/MV computation. Writing a full FP16 copy to DRAM first would erase much of the traffic reduction. On the described hardware, this is not native INT4-times-FP16 arithmetic: the representation saves memory traffic, then kernels perform the needed floating-point computation.

**SIMD-aware packing on ARM.** A 128-bit register holds 32 four-bit weights. The paper reorders their nibble positions as

$$
w_0,w_{16},w_1,w_{17},\ldots,w_{15},w_{31}.
$$

A mask extracts one set of 16 values, and shifting plus masking extracts the other set. This uses three SIMD instructions to unpack all 32 values rather than repeating scalar extraction for each weight. The paper reports up to **1.2x** kernel improvement from this packing optimization (per Section 4.2/Figure 4), not a separate 1.2x claim about the entire model.

![Paper Figure 4: offline nibble reordering allows vectorized mask-and-shift unpacking, with lower kernel latency.](_assets/quantization_2023_awq/simd-weight-packing.svg)

**Figure 4, packing:** the original and packed layouts contain the same quantized values. Their order changes so the target instruction set can unpack efficiently. This improves execution, not quantization accuracy.

**Fusion beyond quantized linears.** TinyChat also optimizes normalization, QKV projections, positional computations, and attention/cache updates. It preallocates the KV cache and reduces launches and intermediate memory traffic. CPU deployment lowers computation to C++ to reduce framework overhead. Some measured improvement therefore exists even in TinyChat's **FP16** baseline.

The end-to-end system speedup must be attributed to the complete implementation: AWQ's better weight quantization enables a useful low-bit model, low-bit kernels exploit packed storage, and broader fusion removes other overheads.

## Training / data

### No model training, but an explicit calibration procedure

AWQ starts from a pretrained or instruction-tuned model and performs post-training quantization. There are no supervised training labels, task-specific finetuning epochs, optimizer states, learning-rate schedule, or backward pass in the AWQ search. Its losses are calibration output-error objectives, not next-token cross-entropy training objectives.

The paper uses a small **Pile** calibration set to avoid specializing to one downstream domain, grouped quantization with $g=128$ unless otherwise stated, and a 20-point scale search (per Section 5.1). That section does not specify one globally fixed calibration count and sequence length for every result table.

The official [calibration loader][calib-code] and [caller][pre-quant-code] give a more concrete but separately versioned recipe:

| Setting | Inspected implementation behavior |
|---|---|
| Dataset | `mit-han-lab/pile-val-backup`, validation split |
| Shuffle | Seed 42 |
| Accepted text count | `run_awq` defaults to `n_samples=512` |
| Per-document filtering | Strip text; skip empty tokenizations and documents longer than 512 tokens |
| Concatenation | Concatenate accepted token sequences |
| Final blocks | Split into full `seqlen=512` blocks; discard the remainder |
| Scale candidates | 20 exponents, from 0 through 0.95 |
| Scale floor | $10^{-4}$ before normalization |
| Quantizer minimum range | $10^{-5}$ before division by the code range |
| Clip search | Fractions from 1 through 0.55, in steps of 0.05 |
| Clip token sampling | Stride based on a nominal 512-token sample |

**Accepted documents are not final calibration blocks.** If the accepted documents contain $L_{\mathrm{tok}}$ tokens in total, the loader produces

$$
N_{\mathrm{blocks}}=\left\lfloor L_{\mathrm{tok}}/512\right\rfloor
$$

full blocks. `n_samples=512` therefore does not mean exactly 512 blocks, nor exactly 512 sequences of 2048 tokens. The paper's calibration-size Figure 8 explicitly uses **2048-token sequences** and is a different experimental setup.

### Evaluation protocols and their boundaries

- **Language modeling:** WikiText-2 perplexity, principally LLaMA/Llama-2 and OPT, with additional Mistral/Mixtral results in the pinned manuscript. Lower perplexity is better.
- **Instruction tuning:** Vicuna-7B and Vicuna-13B at INT3-g128, compared against FP16 using GPT-4 evaluation on **80 questions**. Each comparison is presented in both answer orders, producing **160 trials** to reduce observed judge ordering bias (per Section 5.2). This reduces one bias; it is not a complete uncertainty analysis.
- **Multimodal captioning:** OpenFlamingo-9B on **5,000 COCO samples**, from zero-shot through 32-shot settings. The paper explicitly quantizes only the language component, which dominates model size (per Section 5.2).
- **Visual-language benchmarking:** VILA-7B/13B on the reported benchmark suite; the metrics have different scales and should not all be interpreted as percentage accuracy.
- **Coding and mathematical reasoning:** CodeLlama-7b-Instruct-hf on MBPP, and Llama-2 models on GSM8K, using INT4-g128 (per Table 8).
- **Calibration-domain robustness:** PubMed Abstracts and Enron Emails from the Pile, with nonoverlapping calibration/evaluation splits and **1,000 evaluation samples** (per Section 5.3).

The inspected files establish defaults and algorithm order, not an exact reproduction of every historical evaluation harness, tokenizer, sampling parameter, or hardware build. Where the manuscript does not report a detail, it should not be inferred from today's defaults.

### Reproduction checklist

1. Record the full model/tokenizer revision, calibration dataset revision, accepted-text filtering, actual final token/block count, and sequence length.
2. Specify weight bits, group size, zero-point policy, the quantized module set, and which tensors remain floating-point.
3. Preserve original outputs during search and restore temporary candidate weights. Record the candidate grid, floors, normalization, and tie behavior.
4. Apply graph-equivalent scales to all required consumers and biases; test block-level equivalence before quantization.
5. Apply clipping **after** scaling using correspondingly inverse-scaled cached inputs.
6. Distinguish a search-record file, a fake-quantized FP model, and a packed low-bit checkpoint. They are not interchangeable artifacts.
7. For actual inference, use a compatible four-bit module/kernel and layout; the inspected real-quantization path does not establish a deployed three-bit/two-bit kernel.
8. Run the same task harness on FP16 and quantized models, and report prompt length, generated length, batch size, hardware, precision, and timing statistic for speed tests.

The official [`awq.entry`][entry-code] supports separate search/save, load/apply, fake-quantization, and real-quantization stages. It defaults to the fake backend and a group-size argument of `-1`, so reproducing the paper's grouped setup requires explicitly selecting the desired group size; do not assume every CLI default matches the paper.

## Results

### Salience ablation: activation-selected channels, not large weights

**Source: Table 1, INT3-g128, WikiText perplexity.** "Act.", "W", and "Rand." identify the criterion for choosing channels retained in FP16; the percentage is the retained fraction. This is the motivating mixed-precision experiment, not final AWQ.

| Model | FP16 | RTN | Act. 0.1% | Act. 1% | Act. 3% | W 0.1% | W 1% | W 3% | Rand. 0.1% | Rand. 1% | Rand. 3% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OPT-1.3B | 14.62 | 119.00 | 25.03 | 16.91 | 16.68 | 108.71 | 98.55 | 98.08 | 119.76 | 109.38 | 61.49 |
| OPT-6.7B | 10.86 | 23.54 | 11.58 | 11.39 | 11.36 | 23.41 | 22.37 | 22.45 | 23.54 | 24.23 | 24.22 |
| OPT-13B | 10.13 | 46.04 | 10.51 | 10.43 | 10.42 | 46.07 | 48.96 | 54.49 | 44.87 | 42.00 | 39.71 |

Most of the activation-selected benefit arrives with a very small retained fraction. The weak and sometimes adverse weight/random selections support the paper's activation-awareness premise; they do not prove that every possible weight-only salience measure is ineffective.

### Fixed scaling ablation: a better salient-channel error factor can still hurt perplexity

**Source: Table 2, OPT-6.7B.** The group-step ratio and the scaled error factor are source-reported averages for the fixed-scaling experiment.

| Quantity | s=1 | s=1.25 | s=1.5 | s=2 | s=4 |
|---|---:|---:|---:|---:|---:|
| Groups with changed step | 0% | 2.8% | 4.4% | 8.2% | 21.2% |
| Mean step ratio | 1 | 1.005 | 1.013 | 1.038 | 1.213 |
| Mean scaled error factor | 1 | 0.804 | 0.676 | 0.519 | 0.303 |
| WikiText-2 perplexity | 23.54 | 12.87 | 12.48 | 11.92 | 12.36 |

The step-ratio-over-scale heuristic improves as scaling grows, yet perplexity is worse at $s=4$ than at $s=2$. The paper attributes the trade-off to damage to nonsalient channels when shared group ranges expand. This directly motivates searching a balanced scale rather than maximizing it.

### OPT: final AWQ versus mixed precision and fixed scaling

**Source: Table 3, INT3-g128, WikiText perplexity.**

| Method | OPT-1.3B | OPT-2.7B | OPT-6.7B | OPT-13B | OPT-30B |
|---|---:|---:|---:|---:|---:|
| FP16 | 14.62 | 12.47 | 10.86 | 10.13 | 9.56 |
| RTN | 119.47 | 298.00 | 23.54 | 46.04 | 18.80 |
| 1% FP16 | 16.91 | 13.69 | 11.39 | 10.43 | 9.85 |
| s=2 | 18.63 | 14.94 | 11.92 | 10.80 | 10.32 |
| AWQ | 16.32 | 13.58 | 11.39 | 10.56 | 9.77 |

AWQ substantially improves RTN and is competitive with retaining salient channels in FP16 while avoiding those mixed-precision exceptions. It is not strictly better than the 1% FP16 ablation for every model: OPT-13B is **10.56** versus **10.43**, and OPT-6.7B ties at **11.39** (per Table 3).

### LLaMA and Llama-2: both three-bit and four-bit grouped quantization

**Source: Table 4, WikiText-2 perplexity.** GPTQ-R is the paper's reordered GPTQ baseline. The two tables below transpose the source for model-by-model comparison.

**INT3-g128**

| Model | FP16 | RTN | GPTQ | GPTQ-R | AWQ |
|---|---:|---:|---:|---:|---:|
| Llama-2-7B | 5.47 | 6.66 | 6.43 | 6.42 | 6.24 |
| Llama-2-13B | 4.88 | 5.52 | 5.48 | 5.41 | 5.32 |
| Llama-2-70B | 3.32 | 3.98 | 3.88 | 3.86 | 3.74 |
| LLaMA-7B | 5.68 | 7.01 | 8.81 | 6.53 | 6.35 |
| LLaMA-13B | 5.09 | 5.88 | 5.66 | 5.64 | 5.52 |
| LLaMA-30B | 4.10 | 4.88 | 4.88 | 4.74 | 4.61 |
| LLaMA-65B | 3.53 | 4.24 | 4.17 | 4.21 | 3.95 |

**INT4-g128**

| Model | FP16 | RTN | GPTQ | GPTQ-R | AWQ |
|---|---:|---:|---:|---:|---:|
| Llama-2-7B | 5.47 | 5.73 | 5.69 | 5.63 | 5.60 |
| Llama-2-13B | 4.88 | 4.98 | 4.98 | 4.99 | 4.97 |
| Llama-2-70B | 3.32 | 3.46 | 3.42 | 3.43 | 3.41 |
| LLaMA-7B | 5.68 | 5.96 | 6.22 | 5.83 | 5.78 |
| LLaMA-13B | 5.09 | 5.25 | 5.23 | 5.20 | 5.19 |
| LLaMA-30B | 4.10 | 4.23 | 4.24 | 4.22 | 4.21 |
| LLaMA-65B | 3.53 | 3.67 | 3.66 | 3.66 | 3.62 |

AWQ is best among the listed quantized methods throughout these tables. Four-bit gaps to FP16 are small; three-bit gaps remain more noticeable. These are comparisons inside the AWQ paper's setup, not universal rankings over all later GPTQ implementations or configurations.

### GQA and MoE architectures

**Source: Table 5, WikiText-2 perplexity.**

| Precision | Mixtral-8x7B | Mistral-7B |
|---|---:|---:|
| FP16 | 5.94 | 4.14 |
| INT4-g128 | 6.05 | 4.30 |
| INT3-g128 | 6.52 | 4.83 |

The named models are Mixtral-8x7B-Instruct-v0.1 and Mistral-7B-Instruct-v0.2. These results extend the empirical scope to MoE and grouped-query-attention models. The table does not include competing quantizers, so it establishes FP16-to-AWQ degradation, not a comparative ranking on those architectures.

### Instruction-following and qualitative visual reasoning

Figure 5 reports more favorable INT3-g128 Vicuna-7B/13B comparisons for AWQ than RTN or GPTQ under the two-order GPT-4 judging protocol. This supports generalization to instruction-tuned models beyond language-model perplexity, but the finite question set and model-judge protocol limit the claim.

Figures 6 and 7 show LLaVA visual-reasoning and OpenFlamingo captioning examples where AWQ avoids incorrect details produced by RTN. Those are illustrative examples, not a separate quantitative proof of general multimodal reasoning robustness.

### OpenFlamingo: COCO captioning across few-shot settings

**Source: Table 6, OpenFlamingo-9B, COCO CIDEr; higher is better.** Only the language component is quantized. The final column is the source-reported difference from FP16 at 32 shots.

| Precision / method | 0-shot | 4-shot | 8-shot | 16-shot | 32-shot | 32-shot delta |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 63.73 | 72.18 | 76.95 | 79.74 | 81.70 | - |
| INT4-g128 RTN | 60.24 | 68.07 | 72.46 | 74.09 | 77.13 | -4.57 |
| INT4-g128 GPTQ | 59.72 | 67.68 | 72.53 | 74.98 | 74.98 | -6.72 |
| INT4-g128 AWQ | 62.57 | 71.02 | 74.75 | 78.23 | 80.53 | -1.17 |
| INT3-g128 RTN | 46.07 | 55.13 | 60.46 | 63.21 | 64.79 | -16.91 |
| INT3-g128 GPTQ | 29.84 | 50.77 | 56.55 | 60.54 | 64.77 | -16.93 |
| INT3-g128 AWQ | 56.33 | 64.73 | 68.79 | 72.86 | 74.47 | -7.23 |

AWQ has the strongest quantized captioning scores in every displayed setting. At four bits the gap is modest; at three bits it remains substantial despite clear improvement over the listed baselines. Quantizing only language weights does not make the complete vision-language model's memory exactly four times smaller.

### VILA: a heterogeneous visual-language benchmark suite

**Source: Table 7, INT4-g128.** These are the reported benchmark scores, with benchmark-specific units.

| Benchmark | VILA-7B FP16 | VILA-7B AWQ | VILA-13B FP16 | VILA-13B AWQ |
|---|---:|---:|---:|---:|
| VQAv2 | 80.3 | 80.1 | 80.5 | 80.4 |
| GQA | 63.1 | 63.0 | 63.6 | 63.6 |
| VizWiz | 59.6 | 57.8 | 63.1 | 63.0 |
| ScienceQA-IMG | 68.0 | 68.0 | 70.5 | 71.2 |
| TextVQA | 62.6 | 61.9 | 64.0 | 63.5 |
| POPE | 86.3 | 85.3 | 86.3 | 87.0 |
| MME | 1489.4 | 1486.3 | 1553.6 | 1552.9 |
| MMBench | 69.8 | 68.8 | 73.8 | 73.6 |
| SEED-Bench | 61.7 | 61.3 | 62.8 | 62.2 |
| LLaVA-Bench | 75.2 | 75.8 | 78.3 | 77.6 |
| MM-Vet | 35.1 | 35.9 | 42.6 | 42.0 |

The source caption calls these results "lossless." The actual scores are not identical: some decrease and some increase, and no uncertainty intervals establish statistical equivalence. The supported interpretation is approximately preserved empirical performance on the tested suite, not zero quantization error or losslessness on every input.

### Programming and mathematics

**Source: Table 8, INT4-g128.** MBPP uses CodeLlama-7b-Instruct-hf; GSM8K uses the listed Llama-2 sizes.

| Method | MBPP pass@1 | MBPP pass@10 |
|---|---:|---:|
| FP16 | 38.53 | 49.77 |
| RTN | 37.51 | 48.49 |
| GPTQ | 31.97 | 44.75 |
| AWQ | 40.64 | 49.25 |

| Method | GSM8K 7B | GSM8K 13B | GSM8K 70B |
|---|---:|---:|---:|
| FP16 | 13.87 | 26.16 | 56.41 |
| RTN | 11.07 | 21.23 | 53.98 |
| GPTQ | 12.13 | 24.26 | 56.03 |
| AWQ | 13.57 | 25.25 | 56.40 |

AWQ is the strongest listed quantized method here. Its higher MBPP pass@1 than FP16 is an empirical evaluation outcome, not a guarantee that quantization systematically improves programming ability. Its pass@10 is still below FP16.

### Extreme low bits: compose AWQ with GPTQ

**Source: Table 9, INT2-g64, OPT WikiText-2 perplexity.**

| Method | OPT-1.3B | OPT-2.7B | OPT-6.7B | OPT-13B | OPT-30B |
|---|---:|---:|---:|---:|---:|
| FP16 | 14.62 | 12.47 | 10.86 | 10.13 | 9.56 |
| RTN | 10476 | 193210 | 7622 | 17564 | 8170 |
| GPTQ | 46.67 | 28.15 | 16.65 | 16.74 | 11.75 |
| AWQ + GPTQ | 35.71 | 25.70 | 15.71 | 13.25 | 11.38 |

AWQ's coordinate transformation is compatible with GPTQ's error-compensating quantization: apply the scaling representation, then quantize in that representation with GPTQ rather than ordinary rounding. The source reports the combination, not a standalone two-bit AWQ row. It improves GPTQ in all shown columns, but the smallest models remain far from FP16, and this accuracy table does not establish a two-bit TinyChat kernel.

### Calibration size and calibration-domain shift

![Paper Figure 8: a small calibration set suffices in the tested setting, and calibration-domain mismatch causes less degradation than the listed GPTQ baseline.](_assets/quantization_2023_awq/calibration-generalization.svg)

**Figure 8 / Section 5.3:** OPT-6.7B, INT3-g128. The left plot labels calibration sequences as **2048 tokens each**. The text compares **16 AWQ sequences with 192 GPTQ sequences**, describing an approximately tenfold reduction; the literal count ratio is twelve. This is an experiment-specific observation, not a universal recommended budget.

**Source: Figure 8(b), perplexity.** Rows identify the calibration domain; columns identify the evaluation domain.

| Calibration domain | GPTQ PubMed | GPTQ Enron | AWQ PubMed | AWQ Enron |
|---|---:|---:|---:|---:|
| PubMed | 32.48 | 50.41 | 32.56 | 45.07 |
| Enron | 34.81 | 45.52 | 33.16 | 44.57 |

Relative to matching-domain calibration, the cross-domain penalty is **2.33** for GPTQ versus **0.60** for AWQ on PubMed, and **4.89** versus **0.50** on Enron (derived from Figure 8(b), matching the plotted annotations). AWQ is more robust to this particular mismatch, although GPTQ is marginally better in the matched PubMed case: **32.48** versus **32.56**.

The low-dimensional scale family helps limit dependence on calibration data; it does not make calibration irrelevant. The loss search, clipping, and activation statistics still depend on the sampled inputs.

### TinyChat: end-to-end token generation and the FP16 fusion baseline

**Source: Figure 9 and Section 5.4.** The reported protocol uses batch size **one**, a **four-token prompt**, **200 generated tokens**, and median latency. Figure 9 presents throughput in tokens/second. These are principally short-prompt decoding measurements, not a long-context prefill benchmark.

![Paper Figure 9: TinyChat's FP16 and W4A16 implementations compared with Hugging Face FP16 on desktop, mobile, and laptop GPUs.](_assets/quantization_2023_awq/tinychat-platform-speedups.png)

The following table transcribes the labeled bars in Figure 9; `OOM` means the shown FP16 implementation cannot fit in the reported configuration.

| Platform / model | Hugging Face FP16 | TinyChat FP16 | TinyChat W4A16 |
|---|---:|---:|---:|
| RTX 4090 / Llama-2-7B | 52 | 62 | 194 |
| RTX 4090 / Llama-2-13B | OOM | OOM | 110 |
| RTX 4090 / MPT-7B | 59 | 63 | 158 |
| RTX 4090 / MPT-30B | OOM | OOM | 49 |
| RTX 4090 / Falcon-7B | 33 | 53 | 124 |
| Jetson Orin / Llama-2-7B | 11 | 12 | 39 |
| Jetson Orin / Llama-2-13B | OOM | OOM | 21 |
| Jetson Orin / MPT-7B | 11 | 12 | 38 |
| Jetson Orin / MPT-30B | OOM | OOM | 9 |
| Jetson Orin / Falcon-7B | 7 | 9 | 22 |
| RTX 4070 laptop / Llama-2-7B | OOM | OOM | 61 |
| RTX 4070 laptop / Llama-2-13B | OOM | OOM | 33 |
| RTX 4070 laptop / MPT-7B | OOM | OOM | 60 |
| RTX 4070 laptop / Falcon-7B | OOM | OOM | 52 |

For RTX 4090 Llama-2-7B, the rounded bars give approximately **1.19x** from FP16 fusion, followed by **3.13x** from W4A16 over the fused FP16 baseline, and **3.73x** total over Hugging Face FP16 (derived from Figure 9). This makes the attribution clear: the complete gain is not solely the result of AWQ's scale search.

Section 5.4 reports **2.7-3.9x** gains on RTX 4090 across the tested families; Figure 9's caption reports up to **3.5x** on Orin. The paper notes an incorrect KV-cache implementation in the historical Falcon baseline, making its FP16 optimization gain larger. Those results compare against the stated historical software, not every modern serving stack.

The laptop example fits Llama-2-13B in **8 GB** and runs at **33 tokens/s** (per Section 5.4/Figure 9). The paper separately highlights 70B deployment on a mobile GPU; memory fit depends on model format, nonquantized tensors, device capacity, and cache length, and should not be extrapolated from a single throughput bar.

### VILA deployment throughput

**Source: Table 10, Section 5.4.** The table is reported as model throughput in the token-generation speedup discussion; it does not separately specify a visual prompt/image workload or a new timing protocol. Do not treat it as image-processing throughput or a complete prefill benchmark.

| Model | Precision | A100 | RTX 4090 | Jetson Orin |
|---|---|---:|---:|---:|
| VILA-7B | FP16 | 81.6 | 58.5 | 11.5 |
| VILA-7B-AWQ | W4A16 | 155.3 | 168.1 | 35.6 |
| VILA-13B | FP16 | 48.5 | OOM | 6.1 |
| VILA-13B-AWQ | W4A16 | 102.1 | 99.0 | 17.5 |

The source reports up to **3.1x** and **2.9x** acceleration for VILA-7B and VILA-13B, respectively (per Table 10 caption). OOM versus fit is a capacity improvement, not a computable latency ratio against the missing baseline.

### Comparisons with other low-bit runtimes

Figure 10 reports **1.2-3.0x** speedups against existing systems for four-bit Llama workloads on Jetson Orin and at least **2.6x** over AutoGPTQ across the displayed broader model workloads. Section 5.4 separately reports up to **1.7x** over llama.cpp on Orin and **0.7 tokens/s** for a 7B model on Raspberry Pi 4B.

These comparisons involve particular system versions, supported model families, packing formats, and workloads. The paper's adaptability argument is that TinyChat supports several model families rather than only one narrowly optimized architecture; it does not establish an architecture-independent speedup guarantee.

## Limitations & follow-ups

### The calibration objective is local, not a universal accuracy guarantee

The scale search evaluates a restricted candidate family, often for a selected module, while clipping optimizes separate group contributions. Neither is a joint optimum over the whole transformer and all possible quantizers. Local MSE does not directly optimize perplexity, instruction-following correctness, pass@k, or multimodal reasoning.

The paper's robustness experiments are useful evidence, not proof that AWQ cannot overfit or that arbitrary domain shifts are harmless. Calibration input choices still affect activation statistics, candidate selection, and clipping. Four-bit empirical preservation also does not imply three-bit or two-bit preservation.

### Graph fusion and deployment support are architecture-specific

The reparameterization itself is general, but folding it safely requires a model-specific graph mapping. Nonhomogeneous nonlinearities, shared branches, packed QKV matrices, residuals, and GQA head sharing must be handled explicitly. A mismatched shape can invalidate a supposedly equivalent transform.

The inspected official real-quantized path is four-bit with particular alignment, grouping, metadata, and packing requirements. Paper accuracy results at other bit widths do not automatically imply runtime support for those formats. Likewise, model-family coverage in an evolving repository is not identical to the manuscript's complete experiment set.

### Weight compression is not activation or KV-cache compression

W4A16 retains floating-point activations. Embeddings, normalization parameters, biases, some model components, and KV cache need not be four-bit. For a standard cache with $L$ layers, batch size $B$, cached length $T_{\mathrm{ctx}}$, $H_{\mathrm{KV}}$ KV heads, head dimension $d_h$, and $p$ bytes per cached scalar, an approximate cache size is

$$
M_{\mathrm{KV}}\approx
2LB T_{\mathrm{ctx}}H_{\mathrm{KV}}d_h p.
$$

The factor two counts keys and values. GQA uses KV-head count, not necessarily query-head count. This growing state can dominate long-context memory even when the weights are compressed.

The short-prompt batch-one speed protocol favors memory-bound decoding. Large batches, long prefill, attention-heavy contexts, and different hardware can shift the bottleneck, reducing the benefit of weight-only compression. Packed dequantization and fusion quality remain essential.

### Source inconsistencies and wording that need qualification

- **RTN values:** Table 1 reports OPT-1.3B RTN perplexity **119.00**; Table 3 reports **119.47**. They are preserved separately rather than silently harmonized.
- **Method illustration:** Figure 2 prints OPT-6.7B illustrative perplexities **43.2** for RTN and **13.0** for protected/scaled weights, whereas Tables 1-3 report different OPT-6.7B values despite the figure caption's INT3-g128 description. The figure explains the mechanism; the result tables remain the numeric references.
- **Table pointer:** the scale-search discussion refers to an OPT ablation as Table 5, while the pinned manuscript's OPT mixed-precision/scaling comparison is Table 3 and Table 5 contains Mistral/Mixtral. This recap follows the actual table contents.
- **"No reconstruction":** there is no backpropagation/free-weight regression, but the code evaluates quantized module-output MSE and group-contribution MSE.
- **"Lossless":** VILA's reported scores are not identical and no statistical equivalence test is supplied.
- **"Tenfold less calibration":** Section 5.3 compares 16 with 192 sequences, a literal ratio of twelve, while using approximately tenfold language.
- **"Fourfold model size" and "threefold speed":** the former is an ideal weight-bit argument; the latter depends on the complete runtime, baseline, workload, and device. Neither is an unconditional consequence of channel scaling.
- **Version boundaries:** the [project page](https://hanlab.mit.edu/projects/awq) advertises subsequent TinyChat updates, including TinyChat 2.0. Later release claims and newer code kernels should not be mixed into the manuscript's historical speedup measurements without separate attribution.

### Related methods and what to study next

[GPTQ](quantization_2022_gptq.md) is the natural comparison for second-order/error-compensating weight quantization and the demonstrated low-bit composition. [SmoothQuant](https://arxiv.org/abs/2211.10438) is the complementary study of equivalent rescaling for weight-and-activation quantization. [QLoRA](peft_2023_qlora.md) concerns finetuning a quantized base with trainable low-rank adapters, rather than AWQ's post-training deployment search; combining quantized storage and adapters introduces separate training and inference considerations.

Later systems should be compared at matched bit widths, group/zero-point formats, model and tokenizer versions, prompt and output lengths, cache behavior, and software baselines. A useful successor needs to improve one or more of numerical accuracy, calibration cost, graph coverage, packed-kernel efficiency, or complete serving behavior; those are distinct axes.

## Links

- **arXiv:** [abstract](https://arxiv.org/abs/2306.00978v6) / [HTML](https://arxiv.org/html/2306.00978v6) / [PDF](https://arxiv.org/pdf/2306.00978v6).
- **Official code:** [mit-han-lab/llm-awq](https://github.com/mit-han-lab/llm-awq); [inspected snapshot](https://github.com/mit-han-lab/llm-awq/tree/d6e797a42b9ef7778de8ee2352116e0f48a78d61).
- **Implementation evidence:** [scale statistics/search and graph folding][scale-code], [clipping search][clip-code], [block calibration/order][pre-quant-code], [affine pseudo/real quantization][quant-code], [packed linear/activation modules][runtime-code], [calibration text loader][calib-code], and [CLI stages][entry-code].
- **Hugging Face data:** [Pile validation backup](https://huggingface.co/datasets/mit-han-lab/pile-val-backup). The official repository/project page documents model caches and releases; no single checkpoint defines the whole method.
- **Project page:** [AWQ at MIT HAN Lab](https://hanlab.mit.edu/projects/awq), including the award, deployment demonstrations, and later TinyChat announcements.
- **Blog / release notes:** the [official repository README](https://github.com/mit-han-lab/llm-awq#readme) and project page distinguish subsequent runtime developments from the paper.
- **Talks / videos:** deployment demonstrations linked from the official project page.
- **Venue:** [MLSys 2024 proceedings abstract](https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html) / [conference PDF](https://proceedings.mlsys.org/paper_files/paper/2024/file/42a452cbafa9dd64e9ba4aa95cc1ef21-Paper-Conference.pdf).
- **Papers with Code:** not used as a primary source; the canonical manuscript, proceedings, and official code provide the evidence here.
- **BibTeX:** [official proceedings entry](https://proceedings.mlsys.org/paper_files/paper/611-/bibtex). The publication year below is the conference year; this recap's filename uses the original preprint year.

```bibtex
@inproceedings{lin2024awq,
  title = {AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration},
  author = {Lin, Ji and Tang, Jiaming and Tang, Haotian and Yang, Shang and
            Chen, Wei-Ming and Wang, Wei-Chen and Xiao, Guangxuan and
            Dang, Xingyu and Gan, Chuang and Han, Song},
  booktitle = {Proceedings of Machine Learning and Systems},
  volume = {6},
  pages = {87--100},
  year = {2024},
  url = {https://proceedings.mlsys.org/paper_files/paper/2024/file/42a452cbafa9dd64e9ba4aa95cc1ef21-Paper-Conference.pdf}
}
```

- **Related local recaps:** [GPTQ](quantization_2022_gptq.md), [QLoRA](peft_2023_qlora.md), [LoRA](peft_2021_lora.md), and [IA3 / T-Few](peft_2022_ia3-t-few.md).
- **Related primary paper:** [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438).

[scale-code]: https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py
[clip-code]: https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_clip.py
[pre-quant-code]: https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/pre_quant.py
[quant-code]: https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/quantizer.py
[runtime-code]: https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/qmodule.py
[calib-code]: https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/utils/calib_data.py
[entry-code]: https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/entry.py
