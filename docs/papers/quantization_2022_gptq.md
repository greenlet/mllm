# GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers - Frantar et al., 2022

> **arXiv:** [2210.17323v2](https://arxiv.org/abs/2210.17323v2) (22 March 2023; first posted 31 October 2022) | **Venue:** ICLR 2023 | **Authors:** Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh | **Affiliations:** IST Austria, ETH Zurich, NeuralMagic.

## TL;DR

GPTQ quantizes a pretrained model without retraining by rounding weights one column at a time and adjusting the remaining weights to compensate for the resulting error on calibration activations. Its main contributions are a shared column order across output rows, lazy block updates, and a stable Cholesky formulation that makes second-order reconstruction practical for hundred-billion-parameter models. With 128 C4 calibration sequences, OPT-175B can be quantized in **4.2 hours** on one 80GB A100, and its WikiText2 perplexity changes from **8.34** to **8.37** at four bits or **8.68** at three bits (Tables 2 and 3). The separate **three-bit** packed inference implementation fits that model on one A100 and reduces batch-one decoding latency from **230 ms** on five A100s to **71 ms** on one A100; this is a memory-bandwidth-oriented kernel result, not a general promise that every GPTQ checkpoint or four-bit workload runs three times faster (Table 6).

## Problem & motivation

### Quantization must work without another expensive training run

Large autoregressive Transformers are expensive to store even before accounting for activations and the attention KV cache. The paper estimates that 175B FP16 parameters require about **326 GB**, explicitly using multiples of 1024 in that introductory figure (Section 1). A single contemporary 80GB A100 therefore cannot hold the uncompressed model.

Quantization-aware training can learn around low-precision weights, but running another large-scale optimization job is an unattractive prerequisite for deploying a pretrained model. Post-training quantization, or PTQ, instead uses a small calibration set and no end-to-end gradient training.

The simplest PTQ baseline, round-to-nearest or RTN, selects a low-bit grid and rounds every weight independently. This is cheap and can work at moderate compression. However, a small weight error does not necessarily imply a small **layer-output** error: correlated or high-energy input features can amplify it.

GPTQ targets this mismatch. Its objective is not to preserve every weight as closely as possible in isolation, but to preserve the linear layer's behavior on representative inputs. That allows one weight to change more if neighboring weights can compensate for its effect.

### Accurate older methods did not scale

Optimal Brain Quantization, or OBQ, uses second-order information and updates unquantized weights after each rounding decision. It is accurate but expensive when each output row follows its own greedy sequence of weight selections and inverse-Hessian updates.

For a weight matrix with $m$ output rows and $n$ input columns, the paper gives OBQ's dominant cost as $O(mn^3)$ (Section 3). GPTQ reduces the corresponding reconstruction cost to $O(mn^2+n^3)$, while also improving GPU utilization and numerical stability. These are the changes that turn an accurate reconstruction strategy into a feasible one-shot LLM quantizer.

### Three separate questions

It helps to keep the following distinct:

1. **Which quantized values should replace the pretrained weights?** GPTQ answers this using calibration-informed reconstruction.
2. **How should those values and their scales be stored?** Integer packing and metadata determine actual checkpoint and memory size.
3. **How should inference use the packed representation?** A suitable kernel determines whether compression also improves latency.

The algorithm can produce low-bit-grid values while still storing them in FP16 tensors for evaluation. Such a model is numerically quantized but is not yet a compact packed checkpoint. The paper's packed three-bit kernel is one deployment realization of GPTQ, not the definition of the reconstruction algorithm.

## Key idea

### Minimize a local output-reconstruction error

For one linear layer, use

$$
W\in\mathbb R^{m\times n},\qquad
X\in\mathbb R^{n\times T},\qquad
Y=WX\in\mathbb R^{m\times T}.
$$

$T$ counts calibration activation vectors, usually token positions concatenated across sequences. GPTQ seeks a quantized matrix $\widehat W$ on a chosen grid:

$$
\widehat W
\approx
\operatorname*{arg\,min}_{\widehat W\in\mathcal G}
\left\|WX-\widehat WX\right\|_F^2.
$$

$\mathcal G$ is the allowed set of quantized weight matrices. This is paper Equation 1, with the Frobenius norm made explicit for matrix outputs. Biases need not appear because the same unchanged bias cancels between the original and quantized layer outputs.

The squared error separates over output rows:

$$
\mathcal L(\widehat W)
=\sum_{r=1}^{m}
\left\|(\widehat w_r-w_r)^\top X\right\|_2^2.
$$

Here $w_r,\widehat w_r\in\mathbb R^n$ denote **column-vector representations** of row $r$. The exact Hessian of this linear-layer quadratic is

$$
H=2XX^\top.
$$

This is not the Hessian of the full model's language-modeling loss. It is an activation Gram matrix for a local reconstruction surrogate. It is exact for that surrogate and only an approximate proxy for end-to-end task quality.

### Rounding one weight need not leave its error uncompensated

Let $F$ be the currently unquantized coordinates and

$$
G_F=(H_{FF})^{-1}.
$$

If coordinate $j\in F$ is rounded from its current value $w_j$ to grid value $q_j$, define the residual $r_j=w_j-q_j$. The optimal continuous adjustment under that one new constraint is

$$
\delta_F
=-\frac{r_j}{(G_F)_{jj}}(G_F)_{:,j}.
$$

Its $j$th component is $-r_j$, so the updated coordinate becomes exactly $q_j$. Other components change according to their input-feature correlations. Those remaining components are still full precision until their own quantization decisions are made.

GPTQ does this for every output row simultaneously, using one shared order of input columns and one shared curvature factor. The final discrete answer is approximate: greedy rounding plus optimal continuous compensation does not solve the global combinatorial quantization problem exactly.

## How it works

### 1. Define the quantization grid

The main experiments use **uniform, per-output-row, asymmetric min-max quantization**. For row $r$, with bitwidth $b$, let

$$
K_b=2^b-1,\qquad
a_r=\min(0,\min_j W_{r,j}),\qquad
c_r=\max(0,\max_j W_{r,j}).
$$

The released implementation includes zero in the fitted range and sets

$$
s_r=\frac{c_r-a_r}{K_b},\qquad
z_r=\operatorname{round}\left(-\frac{a_r}{s_r}\right).
$$

$s_r>0$ is the row scale and $z_r$ an integer zero point. Quantization and dequantization are

$$
k_{r,j}
=\operatorname{clip}\left(
\operatorname{round}(W_{r,j}/s_r)+z_r,\;0,\;K_b
\right),
$$

$$
q_{r,j}=s_r(k_{r,j}-z_r).
$$

$k_{r,j}$ is the integer code; $q_{r,j}$ is the dequantized floating-point grid value used in the reconstruction algorithm. The integer zero point means the endpoints need not equal the raw extrema exactly. The released PyTorch rounding uses ties-to-even behavior.

An all-zero row receives a nondegenerate fallback range of $[-1,1]$ in the grid-fitting code, avoiding division by a zero scale while still representing zero exactly. This is a quantizer edge case, distinct from a dead input feature in the Hessian.

RTN uses the same grid but stops after independent rounding. GPTQ rounds the **updated** current weight values as compensation progresses. The default grid is not an activation-weighted grid search: the curvature enters the error compensation, while the grid itself is initially fitted from weight ranges.

The generic released quantizer also contains symmetric, clipping-search, and ternary options, but the main paper baseline is asymmetric min-max with the clipping-search option disabled.

### 2. Collect local curvature from calibration activations

Run representative sequences through the model and capture each selected linear layer's inputs. If an input batch has shape $B_s\times S\times n$, flatten batch and sequence axes, then transpose to form an $n\times(B_sS)$ activation matrix.

The ideal unnormalized curvature is $H=2XX^\top$. The [released accumulator](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py) instead maintains

$$
H_{\mathrm{acc}}
=\frac{2}{N_{\mathrm{seq}}}
\sum_{\text{calibration batches}}X_{\mathrm{batch}}X_{\mathrm{batch}}^\top,
$$

where $N_{\mathrm{seq}}$ counts sequences, not individual tokens. The supplied fixed-length sequences make this a scalar normalization of the unnormalized matrix.

Multiplying all curvature entries by the same positive constant does not change the compensation ratios. The percentage-based damping must scale with it to retain this invariance. Normalization does change the magnitude of a logged quadratic-error estimate.

The code accumulates curvature and performs reconstruction in FP32, then casts final grid-valued weights back to the layer's original dtype. No training-loss labels or backward pass are required. The output-hook argument is not used to estimate curvature; layer inputs are sufficient for the linear reconstruction Hessian.

### 3. Handle degeneracy and apply damping

A calibration-inactive input feature has a zero diagonal entry in $H_{\mathrm{acc}}$. In the release, its diagonal is set to one and the corresponding weight column is zeroed. This does not change that layer's outputs on the captured calibration inputs, but it is not a guarantee that the feature will remain inactive on unseen data.

The paper uses a damping coefficient equal to **1% of the average Hessian diagonal**:

$$
\lambda=0.01\,\frac{\operatorname{tr}(H_{\mathrm{acc}})}{n},
\qquad
H_\lambda=H_{\mathrm{acc}}+\lambda I.
$$

The implementation applies this after its dead-feature handling. Damping improves conditioning and makes inversion/factorization more robust. It also changes the local quadratic: in unnormalized notation, using $2XX^\top+\lambda I$ corresponds to adding $\lambda\|\delta\|_2^2/2$ to the output-reconstruction loss.

Do not confuse the diagonal with an independently normalized per-channel score: correlations in the off-diagonal entries are central to the compensation. Nor should a failed Cholesky factorization be silently treated as successful quantization; finite activations and appropriate conditioning are prerequisites.

### 4. Derive the OBQ compensation and inverse downdate

At a given step, earlier quantization choices have already been imposed. The current free weights are the continuous minimizer under those constraints. For a new change $\delta_F$, the incremental quadratic cost is

$$
\frac12\delta_F^\top H_{\lambda,FF}\delta_F,
\qquad
e_j^\top\delta_F=-r_j,
$$

where $e_j$ selects the newly rounded coordinate. Introducing a Lagrange multiplier gives

$$
H_{\lambda,FF}\delta_F+\mu e_j=0,
$$

which yields

$$
\delta_F=-\frac{r_j}{(G_F)_{jj}}(G_F)_{:,j},
\qquad
\Delta\mathcal L_j
=\frac{r_j^2}{2(G_F)_{jj}},
\qquad
G_F=(H_{\lambda,FF})^{-1}.
$$

OBQ chooses the next coordinate with the smallest $r_j^2/(G_F)_{jj}$; the omitted factor of two does not affect that ordering (paper Equation 2).

After coordinate $j$ is fixed, the next free-coordinate inverse is

$$
G_{F\setminus\{j\}}
=
\left(
G_F-\frac{(G_F)_{:,j}(G_F)_{j,:}}{(G_F)_{jj}}
\right)_{F\setminus\{j\},F\setminus\{j\}}.
$$

This is the Schur-complement downdate in Equation 3. Importantly, $(H_{FF})^{-1}$ is **not generally equal** to the principal slice $(H^{-1})_{FF}$. Simply slicing the original inverse after every rounding would use the wrong conditional curvature.

For several imposed coordinates $J$ and residual vector $r_J$, the corresponding multi-constraint formulas are

$$
\delta_F=-(G_F)_{:,J}\big((G_F)_{JJ}\big)^{-1}r_J,
$$

$$
G_{F\setminus J}
=\left(
G_F-(G_F)_{:,J}\big((G_F)_{JJ}\big)^{-1}(G_F)_{J,:}
\right)_{F\setminus J,F\setminus J}.
$$

These restate paper Equations 4 and 5 with a consistent column-vector convention. Equation 3's printed final deletion subscript uses $-p$ although the eliminated coordinate is $q$; the intended deletion is the just-quantized coordinate. The equations explain compensation, but GPTQ's practical implementation avoids repeatedly materializing these large downdates.

### 5. Share one column order across all output rows

OBQ can choose a different next coordinate for each output row, because that row's residuals determine its greedy score. Then rows have different free-coordinate sets and require separate inverse-Hessian bookkeeping.

GPTQ instead rounds column $j$ for **all rows at the same step**. Since the Hessian depends on the shared layer inputs, not the output row's weights, every row now has the same free-coordinate set and can reuse one curvature state.

The paper's insight is empirical: a fixed arbitrary order often gives similar final quality to greedy row-specific ordering on large layers. This is not a theorem that every order is equally good, and the later activation-order heuristic illustrates that order can matter.

Reconstruction complexity becomes $O(mn^2+n^3)$ instead of $O(mn^3)$; calibration Gram-matrix construction adds its own $O(n^2T)$ work. GPTQ still needs quadratic curvature storage in the layer's input width.

### 6. Precompute conditional information through Cholesky

Let

$$
G=H_\lambda^{-1}=U^\top U,
$$

where $U$ is **upper triangular** with positive diagonal. The release first Cholesky-factorizes $H_\lambda$, uses that factor to form its inverse, then obtains the upper Cholesky factor of the inverse. It is not merely an upper Cholesky factor of $H_\lambda$ itself.

For processing columns in order, the trailing factor supplies the information needed at each step:

$$
(G_{F_j})_{jj}=U_{jj}^2,\qquad
(G_{F_j})_{j,k}=U_{jj}U_{j,k},\quad k\ge j,
$$

with $F_j=\{j,j+1,\ldots,n-1\}$. Therefore, defining the vector of row residuals

$$
r_j=W_{:,j}-Q_{:,j}\in\mathbb R^m,
\qquad
E_{:,j}=\frac{r_j}{U_{jj}},
$$

the compensation to remaining columns is simply

$$
W_{:,j:}\leftarrow
W_{:,j:}-E_{:,j}U_{j,j:}.
$$

The denominator is $U_{jj}$ because $U$ is a square-root factor. Using $U_{jj}^2$ in this update would mix the raw-inverse formula with the factorized implementation and give the wrong correction.

For a single output row, the step's damped-quadratic increase is

$$
\Delta\mathcal L_j
=\frac{r_j^2}{2U_{jj}^2}.
$$

The release logs the sum of these estimates. It need not equal the undamped original output error because of damping and the accumulator's normalization.

This precomputation avoids repeated large inverse downdates that can accumulate numerical error and become indefinite. It does not eliminate the initial inversion/factorization or make an arbitrarily ill-conditioned calibration matrix harmless.

### 7. Lazy blocks improve GPU utilization without changing rounding

Use reconstruction block width $B=128$. For a block $[a,b)$, with $b=\min(a+B,n)$, maintain a local copy of those weight columns. Sequentially round and compensate within that copy:

$$
Q_{:,j}=\operatorname{quant}(W^{\mathrm{local}}_{:,j}),
\qquad
E_{:,j-a}=
\frac{W^{\mathrm{local}}_{:,j}-Q_{:,j}}{U_{jj}},
$$

$$
W^{\mathrm{local}}_{:,j:b}
\leftarrow
W^{\mathrm{local}}_{:,j:b}
-E_{:,j-a}U_{j,j:b}.
$$

After all columns in the block are decided, propagate their combined effect to the global trailing weights in one matrix multiplication:

$$
W_{:,b:}
\leftarrow
W_{:,b:}
-E_{:,0:(b-a)}U_{a:b,b:}.
$$

The error buffer has shape $m\times(b-a)$; the factor slice has shape $(b-a)\times(n-b)$. Their product updates an $m\times(n-b)$ trailing region.

Future columns' current values cannot affect earlier rounding decisions when the grids are fixed. Their updates can therefore be deferred until the next block without changing those decisions in exact arithmetic. The result is better arithmetic intensity and GPU throughput, not a reduction in asymptotic work.

This is **not** "round 128 columns independently and then compensate." Each column inside the block sees all preceding local corrections. With dynamic grid fitting or different floating-point accumulation order, extra implementation choices can affect exact equality.

```text
Input: floating-point weight W[m,n], captured inputs X[n,T],
       fixed per-row quantizer, reconstruction block width B

1. Fit the row grids; build activation curvature.
2. Handle inactive features, add percentage damping.
3. Compute upper U such that H_damped^{-1} = transpose(U) @ U.
4. Allocate grid-valued output Q[m,n].
5. For a = 0, B, 2B, ...:
     b = min(a+B,n)
     Wlocal = copy(W[:,a:b])
     E = zeros(m,b-a)
     For j = a, ..., b-1:
       q = quantize_to_grid(Wlocal[:,j-a])
       err = (Wlocal[:,j-a]-q)/U[j,j]
       Q[:,j] = q
       E[:,j-a] = err
       Wlocal[:,j-a:] -= outer(err,U[j,j:b])
     W[:,b:] -= E @ U[a:b,b:]
6. Cast Q to the layer's original dtype for numerical evaluation,
   or separately pack integer codes and metadata for inference.
```

![Original Figure 2: blocked GPTQ reconstruction and Cholesky curvature information](_assets/quantization_2022_gptq/blocked-second-order-procedure.svg)

*Original Figure 2 from arXiv v2. Quantization proceeds recursively inside the current block, while the blue trailing columns receive batched compensation afterward. The triangular object stores conditional inverse-Hessian information in Cholesky form; it is not a full-model Hessian.*

### 8. Sequential model calibration is separate from column sequencing

The paper streams **one Transformer block** onto the GPU at a time. An OPT block contains six selected linear projections: query, key, value, attention output, and the two feed-forward projections.

For each block:

1. Keep the incoming calibration hidden states from the already-quantized prefix of the model.
2. Run the current block with its still-unquantized projections and accumulate each projection's local curvature through input hooks.
3. Quantize its selected projections.
4. Run the now-quantized block again to produce calibration inputs for the next block.
5. Move the finished block back to host memory and reuse the activation buffers.

This reduces the mismatch between later layers' calibration inputs and what they will see in the partially quantized model. It also avoids placing the entire FP16 model on the GPU at once.

The original OPT procedure captures all six projection inputs before quantizing them. Thus a downstream projection **within the same block** is not necessarily recalibrated after its upstream projection changes. The repository's later `true-sequential` approach is a finer-grained within-block dependency scheme; it should not be confused with the paper's existing block-by-block sequential procedure.

```mermaid
flowchart TD
    A["Pretrained model on host; no retraining"] --> B["128 tokenized C4 calibration windows"]
    B --> C["Capture inputs to the first Transformer block"]
    C --> D["Move one block onto GPU"]
    D --> E["Run block; capture each linear projection's inputs"]
    E --> F["Build input Gram matrix and add damping"]
    F --> G["Precompute upper Cholesky factor of inverse curvature"]
    G --> H["Round a column across all output rows"]
    H --> I["Compensate later columns inside the current 128-column block"]
    I --> H
    I --> J["At block boundary, apply one trailing matrix update"]
    J --> K["Finish selected projections and restore weight dtype"]
    K --> L["Rerun quantized Transformer block on calibration inputs"]
    L --> M["Use its outputs to calibrate the next Transformer block"]
    M --> D
    K --> N["Numerically quantized model for quality evaluation"]
    N --> O["Separately pack codes, scales and zero points"]
    O --> P["Compatible low-bit kernel for compressed inference"]
```

### 9. Group size is not reconstruction block size

Rowwise quantization uses one grid for an entire output row. Grouped quantization uses separate grids for consecutive groups of $g$ input columns **within each row**.

- **$B=128$** controls lazy reconstruction updates and the working error buffer.
- **$g$** controls scale/zero-point granularity and storage overhead.
- The two may have the same numerical value, but they perform different jobs and need not be equal.

Smaller groups fit local weight ranges more closely, but require more metadata. Under the paper's accounting assumption of one FP16 scale and one $b$-bit zero point per group,

$$
b_{\mathrm{effective}}
\approx b+\frac{16+b}{g}.
$$

For three-bit weights, $g=1024$ adds approximately **0.02 bits per weight** and $g=128$ approximately **0.15**, as described in Section 5. This is an idealized storage accounting, not necessarily the bytes used by every framework's checkpoint representation.

The paper also observes that group grids can be fitted during reconstruction from updated weights rather than solely from the original layer. In the inspected implementation, dynamic groups fit parameters at group boundaries from the global working matrix; lazy local staging matters when a group boundary occurs inside a reconstruction block. Keep grid-fitting order explicit when reproducing or modifying that variant.

### 10. Integer packing and the original three-bit kernel

The [released packed layer](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py) packs **32 three-bit codes into three 32-bit words** for each output channel. Codes crossing word boundaries are split and reconstructed with shifts and masks. Its packed weight shape is

$$
\left(\frac{3n}{32},m\right)
$$

for compatible input widths. Scales, scaled zero points, and biases remain separate buffers.

The kernel computes

$$
y_r=b_r+\sum_j\left(s_r k_{r,j}-s_r z_r\right)x_j,
$$

unpacking and dequantizing weight codes as needed. Activations remain floating point; no integer activation calibration is added. The optimized path uses FP16/half2 input handling and FP32 accumulation.

The speedup comes from moving fewer weight bytes through memory. It does not reduce the number of multiply-adds by a factor corresponding to the bitwidth, and it is not native FP16-by-INT4 tensor-core arithmetic.

The stock `Quant3Linear` is tailored to **a single input vector**, with one scale and zero point per output row. It is not a general batched matrix-multiplication implementation or a universal kernel for every bitwidth/group layout. In particular:

- The reconstruction code can evaluate grouped two-, three-, and four-bit grid values without this kernel.
- Its numerical output remains in a floating-point tensor until separately packed.
- The original rowwise three-bit packer does not contain a complete bank of per-group scales/indices. Do not assume a grouped quality experiment can simply be combined with its `--save` path to produce a correct supported grouped packed model.
- A deployment format and kernel must agree on code packing, scale precision, zero-point convention, grouping, and any column permutation.

These distinctions explain why GPTQ accuracy results and GPTQ deployment speed are related but not interchangeable claims.

## Training / data

### Calibration, not gradient training

The paper's calibration set is **128 random sequences of 2048 tokens from C4**, or **262,144 token positions** before accounting for any overlaps between randomly selected windows (Section 5, Setup). There is no optimizer, learning rate, epoch schedule, task-label fine-tuning, or straight-through gradient estimator in GPTQ.

Calibration is used to estimate local activation statistics. It is not a few-shot demonstration prompt at inference time. Once the model is quantized, those sequences need not be supplied for each query.

The paper calls the generic-text setup zero-shot for downstream tasks. However, **C4 perplexity is not fully dataset-zero-shot**: calibration uses the C4 training distribution and evaluation uses C4 held-out text. Appendix Tables 11 and 12 explicitly acknowledge that qualification. Lack of task labels is not identical to lack of in-domain calibration.

### Paper defaults and inspected implementation

| Item | Setting / clarification |
|---|---|
| Calibration corpus | C4 training text; 128 random windows, length 2048 (Section 5). |
| Random seed | Released CLI default zero; record it along with the exact corpus/tokenizer. |
| Weight grid | Per-output-row asymmetric uniform min-max; shared grid with RTN baseline. |
| Main bitwidths | Four and three; grouped two-bit and ternary extensions also evaluated. |
| Reconstruction block width | 128 columns (Section 4 and `fasterquant` default). |
| Damping | 0.01 times the mean curvature diagonal. |
| Grouping default | Whole row, `groupsize=-1`; grouped results labeled separately. |
| Curvature / reconstruction precision | FP32 in the release; final numerical weights cast back to their original dtype. |
| Quantized components | Transformer-block linear weights; the OPT deployment retains embeddings and output layer in FP16. |
| Calibration GPU | One 80GB NVIDIA A100, including the largest model experiments (Section 5). |
| Model execution order | Calibrate/quantize one Transformer block, rerun it, then pass its outputs to the next block. |
| Clipping search / activation ordering | Not part of the vanilla baseline recipe; optional repository configurations must be named explicitly. |

One GPU for quantization does **not** imply the entire procedure has a small memory footprint. An FP32 curvature matrix alone occupies $4n^2$ bytes, in addition to factorization temporaries, working weights, error buffers, and stored calibration hidden states. The release initially loads the pretrained model on the host and streams blocks to the GPU, so CPU RAM and checkpoint storage remain substantial requirements.

### Evaluation protocol

Appendix A.2.1 describes concatenating corpus text, tokenizing with each model's default tokenizer, splitting into nonoverlapping **2048-token** segments, and averaging next-token negative log-probabilities. In mathematical notation,

$$
\operatorname{PPL}
=\exp\left(
-\frac{1}{N_{\mathrm{pred}}}
\sum_{\text{predicted tokens }t}
\log p(y_t\mid y_{<t})
\right),
$$

where $N_{\mathrm{pred}}$ is the number of evaluated next-token predictions. Context resets at segment boundaries. This is not interchangeable with a sliding-window evaluator, different context lengths, or a different tokenizer.

The inspected repository includes both legacy and revised PTB/C4 loaders. Its README says `--new-eval` enables the revised evaluations used in updated results:

- Legacy PTB uses its validation split and double-newline concatenation; the revised loader uses the test split and space concatenation.
- Legacy C4 evaluation samples 256 held-out windows; the revised loader concatenates held-out documents and truncates to a comparable token budget.
- WikiText2 uses the raw test split.

The paper's generic Appendix description and these loader branches are not a complete substitute for recording the actual evaluation flag. Do not compare values from the different branches as though only the quantizer changed.

For zero-shot LAMBADA, PIQA, ARC-easy, ARC-challenge, and the additional Story Cloze evaluation, the paper follows the EleutherAI evaluation harness's preprocessing and scoring. Samples are evaluated separately without padding (Appendix A.2.1).

### Reproduction commands and scope

The following reflect the official OPT interface, not a modern third-party GPTQ checkpoint format:

```text
# Paper-style calibration, numerical four-bit quality evaluation:
python opt.py facebook/opt-13b c4 --wbits 4

# Same grid with independent RTN rounding:
python opt.py facebook/opt-13b c4 --wbits 4 --nearest

# Grouped numerical GPTQ evaluation:
python opt.py facebook/opt-13b c4 --wbits 3 --groupsize 128

# Explicitly choose revised PTB/C4 evaluation when comparing that protocol:
python opt.py facebook/opt-13b c4 --wbits 4 --new-eval

# For a suitable local OPT-175B checkpoint and the CUDA extension:
python opt.py OPT175B c4 --wbits 3 --save opt175-3bit.pt
python opt.py OPT175B c4 --load opt175-3bit.pt --benchmark 128 --faster-kernel
```

The official README explains that OPT-175B required a suitable accessible checkpoint converted to the Hugging Face layout, rather than assuming a public `facebook/opt-175b` download. The compact inference commands require the compiled CUDA extension and a supported rowwise layout. They are not evidence that the enormous model was run as part of this recap's validation.

### Repository extensions should not be silently folded into vanilla GPTQ

The [inspected repository snapshot](https://github.com/IST-DASLab/gptq/tree/2d65066eeb06a5c9ff5184d8cebdf33662c67faf) contains additions beyond the baseline OPT/BLOOM algorithm:

**Activation order, or `act-order`.** Sort columns by decreasing diagonal entries of the activation curvature, quantize in that order, and undo the permutation in the final weight matrix. This is ordering by activation energy, not OBQ's row-specific residual/error greedy rule. It can matter for outlier models.

**True sequential quantization.** Recalibrate dependent projections inside a Transformer block after preceding groups are quantized, beyond the original block-by-block procedure. The README discusses this especially for its LLaMA integration.

**Static groups.** The README dates this option to July 2023, after the pinned arXiv v2. Fit groups in original feature order before an activation-order permutation, then select each permuted column's original group. This avoids requiring a reordered dynamic group assignment at inference when using a compatible grouped implementation.

**Faster three-bit kernel.** The camera-ready update improves the earlier inference kernel and is selected explicitly by `--faster-kernel`. The updated headline latency results should not be attributed to any unoptimized low-bit matmul.

These are useful developments in the official code, but a result with these switches enabled is not automatically the original fixed-order, rowwise baseline. Checkpoint layout support must still be verified separately.

## Results

### 1. WikiText2 across the complete OPT family

All entries below are perplexities from **Table 3**, lower is better. The two RTN columns use the same per-row grids as their GPTQ counterparts; these are not grouped results.

| OPT model | FP16 | RTN 4-bit | GPTQ 4-bit | RTN 3-bit | GPTQ 3-bit |
|---|---|---|---|---|---|
| 125M | 27.65 | 37.28 | 31.12 | 1.3e3 | 53.85 |
| 350M | 22.00 | 25.94 | 24.24 | 64.57 | 33.79 |
| 1.3B | 14.63 | 48.17 | 15.47 | 1.3e4 | 20.97 |
| 2.7B | 12.47 | 16.92 | 12.87 | 1.6e4 | 16.88 |
| 6.7B | 10.86 | 12.10 | 11.39 | 5.8e3 | 14.86 |
| 13B | 10.13 | 11.32 | 10.31 | 3.4e3 | 11.61 |
| 30B | 9.56 | 10.98 | 9.63 | 1.6e3 | 10.27 |
| 66B | 9.34 | 110 | 9.55 | 6.1e3 | 14.16 |
| 175B | 8.34 | 10.54 | 8.37 | 7.3e3 | 8.68 |

Four-bit GPTQ tracks the larger full-precision models closely, whereas independent rounding has striking failures, including OPT-66B. Three-bit GPTQ is much more usable than RTN, but is not uniformly near-lossless: small OPT models and OPT-66B remain substantially worse.

![Original Figure 1 left: four-bit OPT perplexity versus parameter count](_assets/quantization_2022_gptq/opt-four-bit-perplexity.svg)

*Original Figure 1, OPT panel, from arXiv v2. GPTQ follows the FP16 curve much more closely than RTN, with the OPT-66B RTN outlier explicitly annotated. The trend does not mean every larger model is easier to quantize at every bitwidth.*

### 2. WikiText2 across the complete BLOOM family

All entries are **Table 4** perplexities:

| BLOOM model | FP16 | RTN 4-bit | GPTQ 4-bit | RTN 3-bit | GPTQ 3-bit |
|---|---|---|---|---|---|
| 560M | 22.42 | 25.90 | 24.03 | 57.08 | 32.31 |
| 1.1B | 17.69 | 22.00 | 19.05 | 50.19 | 25.08 |
| 1.7B | 15.39 | 16.97 | 16.48 | 63.59 | 21.11 |
| 3B | 13.48 | 14.76 | 14.20 | 39.36 | 17.40 |
| 7.1B | 11.37 | 12.10 | 11.73 | 17.38 | 13.47 |
| 176B | 8.11 | 8.37 | 8.21 | 571 | 8.64 |

BLOOM is relatively tolerant of four-bit RTN in this setup, but its largest model collapses at three-bit RTN. GPTQ preserves a usable three-bit result, supporting the claim that compensation enables a compression regime unavailable to independent rounding.

![Original Figure 1 right: three-bit BLOOM perplexity versus parameter count](_assets/quantization_2022_gptq/bloom-three-bit-perplexity.svg)

*Original Figure 1, BLOOM panel. The largest-model RTN perplexity of 571 is marked beyond the plotted range; GPTQ remains close to the full-precision result. The smallest models still incur nontrivial losses.*

### 3. The largest models across generation and LAMBADA

The following is **Table 5**, split by model for readability. WikiText2, PTB, and C4 are perplexities; LAMBADA is accuracy in percent. Group sizes apply only to the explicitly grouped rows.

| OPT-175B method | WikiText2 PPL | PTB PPL | C4 PPL | LAMBADA accuracy |
|---|---|---|---|---|
| FP16 | 8.34 | 12.01 | 10.13 | 75.59 |
| RTN 4-bit | 10.54 | 14.22 | 11.61 | 71.34 |
| GPTQ 4-bit | 8.37 | 12.26 | 10.28 | 76.80 |
| RTN 3-bit | 7.3e3 | 8.0e3 | 4.6e3 | 0 |
| GPTQ 3-bit | 8.68 | 12.68 | 10.67 | 76.19 |
| GPTQ 3-bit, g1024 | 8.45 | 12.48 | 10.47 | 77.39 |
| GPTQ 3-bit, g128 | 8.45 | 12.37 | 10.36 | 76.42 |

| BLOOM-176B method | WikiText2 PPL | PTB PPL | C4 PPL | LAMBADA accuracy |
|---|---|---|---|---|
| FP16 | 8.11 | 14.59 | 11.71 | 67.40 |
| RTN 4-bit | 8.37 | 15.00 | 12.04 | 66.70 |
| GPTQ 4-bit | 8.21 | 14.75 | 11.81 | 67.71 |
| RTN 3-bit | 571 | 107 | 598 | 0.17 |
| GPTQ 3-bit | 8.64 | 15.57 | 12.27 | 65.10 |
| GPTQ 3-bit, g1024 | 8.35 | 15.01 | 11.98 | 67.47 |
| GPTQ 3-bit, g128 | 8.26 | 14.89 | 11.85 | 67.86 |

For the largest models, four-bit generation losses are small and three-bit grouping recovers additional quality. Occasional increases in task accuracy are observed, but do not prove that quantization generally improves the model or that each small difference is statistically significant.

**Source qualifications.** The Section 5 prose says four-bit models have "lower" perplexity than the baselines, but the table values are generally slightly **higher**, which is the degradation being discussed. Also, Table 5 lists OPT-175B three-bit PTB as **12.68**, whereas Appendix Table 9 gives **12.86** for the corresponding ungrouped setting. The table above preserves Table 5's value; exact reproduction should not silently merge those conflicting entries.

### 4. Zero-shot tasks beyond LAMBADA

To expose secondary task effects, these rows extract the largest-model columns from **Appendix Tables 15-22**. All values are accuracies in percent, and the GPTQ settings are ungrouped.

| Model / task | FP16 | GPTQ 4-bit | GPTQ 3-bit | Source |
|---|---|---|---|---|
| OPT-175B / PIQA | 81.07 | 81.00 | 80.03 | Table 15 |
| OPT-175B / ARC-easy | 71.04 | 68.69 | 65.36 | Table 17 |
| OPT-175B / ARC-challenge | 43.94 | 42.75 | 41.04 | Table 19 |
| OPT-175B / Story Cloze | 79.82 | 80.08 | 78.04 | Table 21 |
| BLOOM-176B / PIQA | 79.16 | 79.00 | 77.70 | Table 16 |
| BLOOM-176B / ARC-easy | 67.47 | 67.42 | 62.84 | Table 18 |
| BLOOM-176B / ARC-challenge | 44.97 | 44.20 | 40.70 | Table 20 |
| BLOOM-176B / Story Cloze | 76.89 | 76.32 | 75.37 | Table 22 |

The three-bit drop on ARC-easy is more visible than the near-baseline LAMBADA results might suggest. Perplexity preservation is informative, but cannot substitute for checking the intended deployment tasks.

### 5. Grouping and extreme quantization

![Original Figure 4: smaller weight groups reduce four-bit GPTQ losses](_assets/quantization_2022_gptq/group-size-accuracy.svg)

*Original Figure 4 from arXiv v2. For medium-sized OPT models, grids fitted per 1024 or 128 weights move the GPTQ perplexity closer to FP16. Grouping improves range granularity; it is separate from the 128-column lazy reconstruction buffer.*

**Table 7** reports grouped **two-bit GPTQ**:

| Model | FP16 | 2-bit g128 | 2-bit g64 | 2-bit g32 | Ungrouped 3-bit |
|---|---|---|---|---|---|
| OPT-175B | 8.34 | 9.58 | 9.18 | 8.94 | 8.68 |
| BLOOM-176B | 8.11 | 9.55 | 9.17 | 8.83 | 8.64 |

These are WikiText2 perplexities. "Two-bit" describes the weight codes, not the total metadata-inclusive rate. Under the stated FP16-scale/two-bit-zero-point accounting,

$$
2+\frac{18}{128}=2.140625,\qquad
2+\frac{18}{32}=2.5625
$$

bits per weight before format-specific overhead. Section 5 describes these approximately as **2.2** and **2.6 bits**, respectively.

The same section reports **9.20 WikiText2 perplexity** for OPT-175B with ternary quantization and group size eight, compared with **8.34** FP16. Its three allowed levels are described as $(-1,0,+1)$ with group scaling. The release's generic ternary path can express negative-extremum, zero, and positive-extremum grid values; equal magnitudes require a symmetric range.

This is not a demonstrated universal 1.58-bit packed inference format. Small-group metadata reduces the compression advantage, and the paper suggests custom hardware such as FPGAs as a possible execution route rather than supplying its three-bit CUDA timing claims for ternary weights.

### 6. Quantization runtime

**Table 2** reports full-model GPTQ runtimes on one 80GB A100:

| Family | Model | Quantization time |
|---|---|---|
| OPT | 13B | 20.9 minutes |
| OPT | 30B | 44.9 minutes |
| OPT | 66B | 1.6 hours |
| OPT | 175B | 4.2 hours |
| BLOOM | 1.7B | 2.9 minutes |
| BLOOM | 3B | 5.2 minutes |
| BLOOM | 7.1B | 10.0 minutes |
| BLOOM | 176B | 3.8 hours |

These are compression times, not fine-tuning times or per-query latencies. They support the practical scaling claim, but should not be interpreted as a bound independent of input width, activation collection, device, precision, or implementation.

### 7. Single-GPU feasibility and batch-one decoding

For the three-bit OPT-175B deployment, Section 5 reports approximately **63 GB** for the model, including FP16 embeddings and output layer, and approximately **9 GB** for a full 2048-token KV history. The corresponding four-bit model does **not** fully fit the stated one-A100 setup. Therefore the one-GPU headline is not a four-bit 175B demonstration.

For scale, uniformly storing all 175B parameters would require

$$
175\times10^9\times\frac{3}{8}
=65.625\times10^9\text{ bytes}
\approx61.1\text{ GiB}
$$

at three bits, before retained FP16 tensors and metadata. The paper's GB terminology is approximate and should not be read as a byte-exact accounting.

For conventional full multihead KV storage with $L$ layers, hidden width $d$, batch $B_s$, sequence length $S$, and $p$ bytes per element,

$$
M_{\mathrm{KV}}=2LB_sSdp.
$$

The factor two stores both keys and values. This formula is a memory-accounting identity, not a claim that every newer grouped-query-attention architecture has the same KV width.

The measured average decoding latencies are **Table 6**, batch size one, benchmark sequence length 128:

| GPU type | FP16 latency / GPUs | Packed 3-bit latency / GPUs | Reported speedup |
|---|---|---|---|
| A100, 80GB | 230 ms / 5 GPUs | 71 ms / 1 GPU | 3.24x |
| A6000, 48GB | 589 ms / 8 GPUs | 130 ms / 2 GPUs | 4.53x |

The prose/abstract round these to approximately **3.25x** and **4.5x**. They are comparisons between model deployments that require different GPU counts, not between one-GPU FP16 and one-GPU low-bit execution of a model that would fit both ways.

Appendix A.2.2 uses consecutive-layer model splitting in a Hugging Face/Accelerate-like configuration. It reports communication below **5%** of runtime even with eight GPUs, attributing most of the improvement to the quantized-matrix/full-precision-vector kernels rather than removal of a large communication bottleneck. Attention, residual, and normalization overheads remain.

For large batches/prefill, those operations may become matrix-matrix products and compute-bound. The original vector kernel is not directly applicable. Appendix A.2.2 suggests decompressing a layer before a matrix multiplication: it reports decompression below **1.5 ms** on A100 and **3 ms** on A6000, versus **76 ms** and **365 ms** for the subsequent OPT-175B FC2 calculation at a **16-by-1024-token** batch. That is a separate memory-feasibility argument, not the batch-one speedup benchmark.

### 8. Accuracy relative to earlier accurate quantizers

**Table 1** compares vision PTQ accuracy. ResNet18's baseline is **69.76%** and ResNet50's **76.13%**; all following entries are top-1 accuracies:

| Quantizer | RN18 4-bit | RN18 3-bit | RN50 4-bit | RN50 3-bit |
|---|---|---|---|---|
| AdaRound | 69.34 | 68.37 | 75.84 | 75.14 |
| AdaQuant | 68.12 | 59.21 | 74.68 | 64.98 |
| BRECQ | 69.37 | 68.47 | 75.88 | 75.32 |
| OBQ | 69.56 | 68.69 | 75.72 | 75.24 |
| GPTQ | 69.37 | 67.88 | 75.71 | 74.87 |

GPTQ is competitive, not universally the highest-accuracy vision quantizer. The purpose of these rows is to establish that its efficiency changes need not destroy quality, before applying it at a scale where those alternatives are impractical.

**Appendix Table 8** makes a direct OBQ comparison:

| Model / metric | OBQ 4-bit | GPTQ 4-bit | OBQ 3-bit | GPTQ 3-bit |
|---|---|---|---|---|
| BERT-base / SQuAD F1 | 88.23 | 88.18 | 85.29 | 86.02 |
| OPT-125M / WikiText2 PPL | 32.52 | 31.12 | 69.32 | 53.85 |

The baselines printed in that table are **88.53 F1** and **27.66 PPL**. Table 3 prints the OPT-125M FP16 baseline as **27.65**; preserve the source-specific rounding instead of replacing one with the other. The empirical comparison supports similar-or-better quality in these settings, not a proof that fixed-order GPTQ dominates greedy OBQ for all inputs.

## Limitations & follow-ups

### Approximate global quality, exact local algebra

**Calibration representativeness.** The Hessian captures input correlations from only a small collection of text windows. Domain shift, rare features, and outliers can change which rounding errors matter. Dead-feature removal is exact on captured activations but can suppress a feature that activates later.

**No global discrete optimum.** The compensation is optimal for the current continuous quadratic constraint, but quantization decisions are greedy and the layer-output surrogate is not the full model loss. Arbitrary column order is a useful scaling observation, not an order-invariance guarantee.

**Damping and numerical precision matter.** Curvature can be poorly conditioned even with many token vectors. FP32 reconstruction, stable factorization, finite data, and percentage damping are part of the practical method, not incidental implementation preferences.

**Small or unusual models can remain difficult.** The three-bit OPT-125M and OPT-66B results show substantial degradation. Larger models often tolerate more compression, but architecture and feature statistics prevent a simple monotonic rule.

### Compression is not automatic acceleration

**Weight-only compression.** The main work does not quantize activations or KV caches. At long contexts or larger batches, those memory components can dominate even when weights are compact.

**Kernel and format dependence.** The original speedups concern one-vector, rowwise, three-bit OPT-175B execution on specified GPUs. Other bitwidths, grouped layouts, column permutations, model sizes, batch shapes, and hardware need appropriate kernels; merely saving values under a "GPTQ" label does not supply them.

**Quantization still needs resources.** Streaming blocks reduces GPU residency, but curvature is quadratic in input width and full pretrained weights may still occupy large host memory. Four hours on an A100 is far cheaper than retraining a 175B model, not a trivial consumer-device preprocessing cost.

**Evaluation protocol is part of the result.** Tokenizers, sequence segmentation, corpus split, and the revised PTB/C4 loader options change perplexity. C4 calibration is in-domain for C4 evaluation, and Table 5/Table 9 disagree on one OPT-175B PTB entry. Do not present the published numbers as independent of those details.

### Related directions

[Optimal Brain Compression, which supplies the OBQ foundation](https://arxiv.org/abs/2208.11580), explains the older row-specific second-order approach that GPTQ makes scalable. The official repository's activation-order, within-block sequential, and static-group extensions address limitations of the baseline procedure and its deployment layout.

[AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978) later explores activation-informed weight scaling and low-bit deployment through a different calibration strategy. [SmoothQuant](https://arxiv.org/abs/2211.10438) addresses activation outliers by migrating quantization difficulty between weights and activations; its weight-and-activation emphasis is distinct from GPTQ's weight-only reconstruction.

[QLoRA](peft_2023_qlora.md) combines a frozen quantized base with trainable low-rank adapters, but its NF4/double-quantization choices are not GPTQ's second-order solver or the same storage grid. [LoRA](peft_2021_lora.md) and [IA3/T-Few](peft_2022_ia3-t-few.md) address task adaptation by training small added state; GPTQ addresses inference compression without task-adapter training.

The central lasting idea is to treat quantization as **data-aware reconstruction with error feedback**, then engineer the curvature computation and update schedule carefully enough to make that idea practical at LLM scale.

## Links

- **arXiv:** [abstract, pinned v2](https://arxiv.org/abs/2210.17323v2) | [HTML, v2](https://arxiv.org/html/2210.17323v2) | [PDF, v2](https://arxiv.org/pdf/2210.17323v2).
- **Code:** [official GPTQ repository](https://github.com/IST-DASLab/gptq) | [inspected snapshot `2d65066eeb06a5c9ff5184d8cebdf33662c67faf`](https://github.com/IST-DASLab/gptq/tree/2d65066eeb06a5c9ff5184d8cebdf33662c67faf).
- **Implementation entry points:** [curvature accumulation and blocked solver](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py) | [grids, three-bit packing, and packed layer](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py) | [OPT streaming, evaluation, and benchmark driver](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/opt.py) | [calibration and evaluation loaders](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/datautils.py) | [CUDA kernels](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant_cuda_kernel.cu).
- **Hugging Face:** [OPT-13B example backbone](https://huggingface.co/facebook/opt-13b) | [BLOOM](https://huggingface.co/bigscience/bloom). These are backbone resources, not claims of a paper-authored universal packed GPTQ model format.
- **Project page:** the official repository above is the project entry point.
- **Blog posts / talks / videos:** no separate source used for this recap.
- **OpenReview / venue page:** [ICLR 2023 forum](https://openreview.net/forum?id=tcbBPnfwxS); article content for this recap was verified from the pinned arXiv version, as OpenReview retrieval required interactive verification.
- **Papers-with-Code:** not used as an evidence source.
- **Related / successor papers:** [Optimal Brain Compression](https://arxiv.org/abs/2208.11580) | [AWQ](https://arxiv.org/abs/2306.00978) | [SmoothQuant](https://arxiv.org/abs/2211.10438) | [QLoRA recap](peft_2023_qlora.md) | [LoRA recap](peft_2021_lora.md) | [IA3/T-Few recap](peft_2022_ia3-t-few.md).
- **Figure provenance:** all four SVGs are original assets from arXiv v2: Figure 2, both Figure 1 panels, and Figure 4. The implementation/data-flow diagram is authored for this recap.

```bibtex
@article{frantar2022gptq,
  title={GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers},
  author={Frantar, Elias and Ashkboos, Saleh and Hoefler, Torsten and Alistarh, Dan},
  journal={arXiv preprint arXiv:2210.17323},
  year={2022},
  url={https://arxiv.org/abs/2210.17323}
}
```
