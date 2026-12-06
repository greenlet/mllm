# Elastic Weight Consolidation - Kirkpatrick et al., 2016

> **Paper:** *Overcoming catastrophic forgetting in neural networks*  
> **arXiv:** [1612.00796v2](https://arxiv.org/abs/1612.00796v2), revised 25 January 2017; first posted 2 December 2016.  
> **Venue:** PNAS 114(13):3521-3526, 2017, [DOI: 10.1073/pnas.1611835114](https://doi.org/10.1073/pnas.1611835114). The filename uses the first-publication year.  
> **Authors:** James Kirkpatrick, Razvan Pascanu, Neil Rabinowitz, Joel Veness, Guillaume Desjardins, Andrei A. Rusu, Kieran Milan, John Quan, Tiago Ramalho, Agnieszka Grabska-Barwinska, Demis Hassabis, Claudia Clopath, Dharshan Kumaran, Raia Hadsell.  
> **Affiliations:** DeepMind; Imperial College London.  
> **Sources:** [versioned manuscript and appendix](https://arxiv.org/html/1612.00796v2), [PDF](https://arxiv.org/pdf/1612.00796v2), [published article](https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101/), [Huszar's subsequent analysis](https://arxiv.org/abs/1712.03847), and the [original authors' reply](https://pmc.ncbi.nlm.nih.gov/articles/PMC5856563/). Later corrections and implementation advice below are explicitly distinguished from the original algorithm.

## TL;DR

**Elastic Weight Consolidation (EWC)** adds an importance-weighted quadratic penalty when learning a new task, anchoring parameters near their values after earlier tasks; the importance weights are diagonal Fisher-information estimates. It substantially reduces forgetting on permuted MNIST and sequential Atari compared with unconstrained fine-tuning, without expanding the shared network for every task. Its Bayesian motivation is approximate, its Atari system includes replay and task-specific components, and the original multi-anchor extension is **not the same algorithm** as the later single-anchor recursive-Laplace formulation.

## Problem & motivation

### Why sequential fine-tuning forgets

A network trained on task A reaches parameters $\theta_A^*$. Training on B then minimizes B's loss, with no explicit reason to preserve the predictions or features needed for A. Shared weights useful for both tasks can be overwritten, and the old task's score can collapse long before the network runs out of parameters.

Joint training or replay can keep old data in the optimization objective, but they require old examples to remain available. Keeping a separate network for each task avoids parameter interference but grows storage and does not consolidate reusable knowledge into a shared model.

EWC asks whether the old data's effect can be summarized by a compact, parameter-space constraint. The intended compromise is to leave important directions comparatively stable while allowing less constrained directions to adapt.

### Not all weight changes are equally damaging

An isotropic constraint penalizes every parameter displacement equally:

$$
\mathcal{L}_{\mathrm{iso}}(\theta)
=\mathcal{L}_{B}(\theta)
+\frac{\lambda}{2}\sum_{i=1}^{d}(\theta_i-\theta_{A,i}^*)^2.
$$

Here $\theta\in\mathbb{R}^{d}$ contains the trainable scalar weights/biases, $\mathcal{L}_B$ is the new task loss, and $\lambda\geq0$ controls retention strength. This is an $L_2$ penalty **around the old solution**, not ordinary weight decay toward zero.

Treating all coordinates alike can preserve A only by preventing B from being learned. EWC instead estimates which coordinates matter to the old model's predictive distribution and weights the penalty accordingly.

### The biological analogy and its limits

The paper draws inspiration from synaptic consolidation: some synapses supporting an acquired skill become less plastic. Its artificial counterpart is a soft spring pulling a parameter toward a consolidated value, with spring stiffness set by estimated importance.

This is a useful design analogy, not a demonstration that the brain explicitly computes a diagonal Fisher matrix or that every task has a disjoint set of "memory weights." Shared parameters can remain useful for several tasks.

## Key idea

### The two-task objective

After learning A, estimate a nonnegative diagonal importance vector
$F_A=(F_{A,1},\ldots,F_{A,d})$. The paper's central Equation 3 is

$$
\boxed{
\mathcal{L}_{\mathrm{EWC}}(\theta)
=\mathcal{L}_{B}(\theta)
+\frac{\lambda}{2}
\sum_{i=1}^{d}F_{A,i}(\theta_i-\theta_{A,i}^*)^2.
}
$$

$F_{A,i}$ is the diagonal Fisher-information estimate for coordinate $i$ at the old solution, and $\lambda$ sets its strength relative to the new loss. A large product $\lambda F_{A,i}$ discourages movement; a zero value imposes no old-task constraint on that coordinate.

The added gradient is

$$
\frac{\partial\mathcal{L}_{\mathrm{EWC}}}{\partial\theta_i}
=\frac{\partial\mathcal{L}_B}{\partial\theta_i}
+\lambda F_{A,i}(\theta_i-\theta_{A,i}^*).
$$

EWC therefore uses an ordinary differentiable loss and can be trained with standard gradient optimizers. The anchor and Fisher values are **constants during the new task**, not variables optimized to make the penalty disappear.

### Soft anchoring is not freezing or a literal per-weight learning rate

At the instant $\theta=\theta_A^*$, the penalty gradient is zero, even if $F_{A,i}$ is large. It begins opposing the new-task gradient after a displacement develops. EWC does not automatically multiply the first gradient step by an inverse Fisher, and it is not natural-gradient descent.

For an illustrative one-dimensional new loss
$\mathcal{L}_B(\theta)=h(\theta-b)^2/2$, with curvature $h>0$, old anchor $a$, and importance $F\geq0$, the combined optimum is

$$
\theta^*=\frac{hb+\lambda Fa}{h+\lambda F}.
$$

This derived example shows the trade-off precisely: $F=0$ gives the new optimum $b$; a very large $\lambda F$ keeps the result near $a$. Neither a finite penalty nor a low old-task loss guarantees that the two tasks are simultaneously satisfiable.

### What must be remembered

For two tasks, retain the old parameter vector and a matching Fisher-diagonal vector in addition to the live parameters. The old training examples need not be used by the **penalty** during B.

For many tasks, one must also choose how to combine old penalties. The original paper's separate old anchors, their exact algebraic compression, and a recursively updated posterior anchor are three related but distinct constructions explained below.

## How it works

![Figure 1: a schematic parameter-space view of EWC, isotropic anchoring, and unconstrained training.](_assets/continual_2016_ewc-catastrophic-forgetting/importance-weighted-constraint.svg)

*Original Figure 1.* Gray and cream regions correspond to low errors on A and B. The red trajectory illustrates preserving A while reaching B's acceptable region; the blue trajectory forgets A and the green isotropic constraint prevents adequate adaptation. It is an explanatory schematic, not evidence that every task pair has overlapping low-error regions.

### 1. Bayesian evidence accumulation motivates the old-task penalty

For conditionally independent datasets $\mathcal{D}_A,\mathcal{D}_B$ given parameters $\theta$, Bayes' rule gives

$$
\log p(\theta\mid\mathcal{D}_A,\mathcal{D}_B)
=\log p(\mathcal{D}_B\mid\theta)
+\log p(\theta\mid\mathcal{D}_A)
-\log p(\mathcal{D}_B\mid\mathcal{D}_A).
$$

Thus the posterior after A becomes the prior for B. In principle, that posterior contains all information needed from A.

**Small source correction:** original Equation 2 writes the evidence term as
$-\log p(\mathcal{D}_B)$ rather than the conditional evidence above. Huszar points out the distinction: sharing an uncertain $\theta$ induces marginal dependence even when the data are conditionally independent. Both evidence terms are constant with respect to $\theta$, so the correction does not change the EWC optimizer.

The full old posterior is intractable. A second-order expansion of its negative log density around a local mode $\theta_A^*$ gives

$$
-\log p(\theta\mid\mathcal{D}_A)
\approx C+
\frac{1}{2}(\theta-\theta_A^*)^\top
H_A(\theta-\theta_A^*),
$$

where $C$ is independent of $\theta$ and $H_A$ is the Hessian of the negative log posterior at that mode. The linear term vanishes at a stationary point. A Laplace approximation represents the posterior by a Gaussian with that local precision.

EWC makes a further diagonal, Fisher-based approximation and absorbs scale into a tunable $\lambda$. It retains an anisotropic quadratic rather than the complete loss surface, parameter correlations, or multiple posterior modes.

### 2. Define Fisher information before choosing its estimator

For a probabilistic classifier $p_\theta(y\mid x)$, a precise model-Fisher definition is

$$
F(\theta)
=\mathbb{E}_{x}
\mathbb{E}_{y\sim p_\theta(\cdot\mid x)}
\left[
\nabla_\theta\log p_\theta(y\mid x)
\nabla_\theta\log p_\theta(y\mid x)^\top
\right].
$$

The outer expectation uses a chosen old-task input distribution. Its diagonal is

$$
F_i(\theta)
=\mathbb{E}_{x,y}
\left[
\left(\frac{\partial}{\partial\theta_i}
\log p_\theta(y\mid x)\right)^2
\right]\geq0.
$$

This matrix is positive semidefinite because it is an expectation of outer products. Under suitable regularity conditions, the model Fisher equals the **model-expected** negative log-likelihood Hessian. It is not automatically equal to the observed-data Hessian of an arbitrary deep-network loss at every minimum.

For a classifier with $C$ classes and $N$ sampled inputs, the label expectation can be summed exactly:

$$
\widehat F_i
=\frac{1}{N}\sum_{n=1}^{N}
\sum_{c=1}^{C}p_{\theta_A^*}(c\mid x_n)
\left[
\left.\frac{\partial\log p_\theta(c\mid x_n)}
{\partial\theta_i}\right|_{\theta_A^*}
\right]^2.
$$

Alternatively, sampling a model label for each input gives a Monte Carlo estimator. Both define the model Fisher when their stated sampling/weighting rules are followed.

### 3. Distinguish model Fisher, empirical Fisher, and a batching mistake

A frequently used **empirical Fisher** instead inserts observed labels:

$$
\widehat F_i^{\mathrm{emp}}
=\frac{1}{N}\sum_{n=1}^{N}
\left[
\left.\frac{\partial\log p_\theta(y_n\mid x_n)}
{\partial\theta_i}\right|_{\theta_A^*}
\right]^2.
$$

This can be useful as an importance heuristic, but generally differs from the model Fisher. For an authored Bernoulli example parameterized by its logit with predicted positive probability 0.9, the model Fisher is **0.09**; if all observed labels are positive, the empirical estimate is **0.01**. Calling the estimators interchangeable hides a real algorithmic choice.

Also,

$$
\frac{1}{N}\sum_n g_{n,i}^2
\ne
\left(\frac{1}{N}\sum_n g_{n,i}\right)^2
$$

in general, where $g_{n,i}$ is the per-example score gradient. Squaring a batch-averaged gradient can cancel opposing examples. Two gradients $+1,-1$ have average squared value one but squared average zero.

A reimplementation should square **per-example** gradients before accumulation, or use a correctly derived equivalent estimator. Changing batch size should not accidentally redefine parameter importance. The original paper does not document every label-sampling/reduction choice or the exact probabilistic likelihood used for the Atari Fisher, so those details cannot be recovered simply by copying Equation 3.

### 4. Relate Fisher importance to predictive sensitivity

For a small displacement $\Delta\theta$, a local expansion gives

$$
\mathbb{E}_{x}
D_{\mathrm{KL}}\left(
p_{\theta_A^*}(\cdot\mid x)
\,\Vert\,
p_{\theta_A^*+\Delta\theta}(\cdot\mid x)
\right)
\approx
\frac{1}{2}\Delta\theta^\top
F_A\Delta\theta.
$$

Keeping only the diagonal yields the EWC form. This interpretation explains why the penalty is about preserving an old **predictive distribution**, rather than simply preserving large weights.

The approximation is local. Large changes can leave its reliable neighborhood, and preserving local likelihood geometry need not preserve accuracy, long-horizon control, or every rare input.

Ignoring off-diagonal terms also discards compensating parameter changes. For example, the illustrative old loss
$\tfrac12(\theta_1+\theta_2-1)^2$ is unchanged by a displacement $(a,-a)$. Its full quadratic recognizes that flat direction; its diagonal approximation penalizes it. Diagonal geometry can both overconstrain safe directions and miss harmful combinations.

### 5. Loss scaling is part of the algorithm

If $F_A$ is a **per-example mean** Fisher, $N_A$ old observations contribute approximately $N_AF_A$ to likelihood curvature, plus any prior curvature. If the new objective is also a mean over $N_B$ examples, a literal flat-prior local-Bayesian scaling would involve $N_A/N_B$.

The original method instead tunes $\lambda$ as an empirical retention/plasticity parameter. That is a deliberate practical relaxation, not an exact Bayesian sample count.

Consequently, a coefficient copied from another implementation is meaningless without knowing whether the new loss and Fisher are summed or averaged, how many examples were used, which labels were sampled, and whether the coefficient already includes the factor $1/2$.

Very stiff penalties also change optimization curvature. For the one-dimensional quadratic above, plain-gradient stability requires a learning rate $\eta$ satisfying
$0<\eta<2/(h+\lambda F)$. This derived condition illustrates why simply increasing $\lambda$ without adjusting optimization can cause instability rather than reliable retention.

### 6. The original extension to more than two tasks

The paper describes preserving anchors from earlier tasks. A direct formalization for task $T$ is

$$
\mathcal{L}_{T}^{\mathrm{multi}}(\theta)
=\mathcal{L}_{T}(\theta)
+\frac{1}{2}
\sum_{t<T}\sum_i
\lambda_tF_{t,i}(\theta_i-\theta_{t,i}^*)^2.
$$

$t$ indexes a previously learned task, and $\theta_t^*$ is the parameter vector when it was consolidated. Those later anchors were themselves learned under previous constraints.

For Atari, Section 2.2 computes importance at task switches and adds a penalty only after a game has accumulated enough training. Exact bookkeeping on repeated visits, sample reduction, and every tuning decision is not provided as an executable specification.

Naively storing every anchor and Fisher costs $O(Td)$ auxiliary scalars. However, **fixed quadratic penalties can be combined algebraically**. Define

$$
P_i=\sum_{t<T}\lambda_tF_{t,i},
\qquad
u_i=\sum_{t<T}\lambda_tF_{t,i}\theta_{t,i}^*.
$$

The total old penalty equals

$$
\frac{1}{2}\sum_iP_i\theta_i^2-\sum_i u_i\theta_i+C.
$$

Its gradient is $P_i\theta_i-u_i$. Where $P_i>0$, its center is $u_i/P_i$; where $P_i=0$, nonnegative importances imply $u_i=0$ and there is no constraint. No division by zero is necessary.

This exact compression requires only two old-summary vectors, but it does not preserve the ability to replace or retune an individual task contribution unless its statistics are kept separately. More importantly, its weighted-average anchor is **not generally the most recent trained parameter vector**.

### 7. The later recursive-Laplace correction is a different update rule

[Huszar's analysis](https://arxiv.org/abs/1712.03847) shows that a consistent recursive local-posterior approximation uses a **single anchor at the latest joint mode**. With $P_{T-1,i}$ the accumulated old precision,

$$
\theta_T^*
=\operatorname*{arg\,min}_{\theta}
\left[
\mathcal{L}_T(\theta)
+\frac{1}{2}\sum_i
P_{T-1,i}(\theta_i-\theta_{T-1,i}^*)^2
\right],
$$

followed, under the diagonal-curvature approximation, by

$$
P_{T,i}=P_{T-1,i}+\lambda_TF_{T,i}.
$$

The initial precision can encode a prior. This is not obtained by merely summing old Fisher values while leaving an arbitrary choice of old anchors unchanged.

The reason is subtle: $\theta_B^*$ already incorporates A's constraint. Appending a new independent spring centered at that **regularized** B solution while retaining A's original spring is not the same as approximating the joint A+B posterior. It can systematically bias retention toward early tasks.

An authored exact quadratic example makes the distinction concrete. Let

$$
\mathcal{L}_A=\tfrac12\theta^2,\quad
\mathcal{L}_B=\tfrac12(\theta-2)^2,\quad
\mathcal{L}_C=\tfrac12(\theta-4)^2,
$$

with unit curvatures and unit penalty scales. After A, $\theta_A^*=0$; after A+B, $\theta_B^*=1$.

- Original separate anchors at zero and one give C's objective
  $\tfrac12(\theta-4)^2+\tfrac12\theta^2+\tfrac12(\theta-1)^2$,
  minimized at **$5/3$**.
- The recursive old posterior has precision two centered at one, giving
  $\tfrac12(\theta-4)^2+(\theta-1)^2$,
  minimized at **2**, the same result as jointly minimizing the three original losses.

These are illustrative calculations, not a new experiment from Kirkpatrick et al. General neural-network recursive approximations need not match exact joint training.

The [authors' 2018 reply](https://pmc.ncbi.nlm.nih.gov/articles/PMC5856563/) acknowledges that the original and recursive penalties differ for more than two tasks, but argues that retaining old anchors can be empirically helpful when local importance estimates become stale. The correction establishes a distinction in derivation, not universal empirical superiority of one neural-network implementation.

### 8. Reimplementation-grade training loop

```text
Choose and record:
    parameter set, loss normalization, Fisher estimator, old-task coefficient,
    task-boundary rule, and original-multi-anchor or recursive update rule

Train the first task to obtain its parameter vector
At a consolidation boundary:
    freeze a detached copy of the current parameter vector
    fix the model/input/context convention used for importance estimation
    clear the Fisher accumulators
    for each sampled old-task example:
        form model-label or observed-label score gradients as specified
        square per-example score gradients and accumulate their weighted mean
    store/update the appropriate immutable old-task summary

For each minibatch of the new task:
    compute the ordinary new-task loss
    compute the declared old-task quadratic using live parameters
    backpropagate the sum and update only the live parameters

Evaluate every previously seen task without training on its test set
Consolidate again only according to the declared task/boundary protocol
```

An implementation must check tensor names/shapes, finite nonnegative importance, and consistent reductions. Snapshot storage must not alias live weights. Importance must be estimated at the intended anchor, not after many unrelated parameter updates.

Avoid silently including the EWC penalty itself when computing the new task's **likelihood** Fisher; otherwise its old information can be folded into the importance estimate again. Record how dropout, running statistics, inactive task heads, and context-conditioned parameters are handled during consolidation.

### 9. Architecture and data flow

```mermaid
flowchart TD
    A["Task A training data"] --> B["Train shared network on A"]
    B --> C["Freeze parameter anchor"]
    B --> D["Estimate diagonal likelihood Fisher on A"]
    C --> E["Store old-task quadratic summary"]
    D --> E
    N["New task minibatch"] --> L["Compute new task loss"]
    W["Live shared parameters"] --> L
    E --> P["Compute importance-weighted displacement penalty"]
    W --> P
    L --> S["Add losses and update live parameters"]
    P --> S
    S --> W
    S --> V["Evaluate all seen tasks"]
    S -.-> R["At next boundary: consolidate using declared rule"]
    R -.-> E
    O["Atari observations"] --> H["Separate task recognition module"]
    H -.-> G["Select context gains, biases and replay buffer"]
    G -.-> L
```

*Self-authored reconstruction.* The basic penalty only needs old summary statistics during new-task optimization. The optional lower branch makes the additional components of the paper's Atari agent explicit; task recognition is not performed by the quadratic itself.

## Training / data

### Permuted MNIST: same labels, different input coordinates

Each task uses a fixed random pixel permutation of MNIST images, consistently applied to that task's training/validation/test data. The digit labels remain the same. A permutation is fixed for the task, not resampled for every image.

Inputs contain **784 pixels** and the classifier has **10 digit outputs**. These dimensions follow the MNIST setup; the architecture does not require adding a new output head for every permutation.

Training minimizes multiclass cross-entropy plus EWC after the first task:

$$
\mathcal{L}_{T}^{\mathrm{CE}}(\theta)
=-\frac{1}{|\mathcal{B}|}
\sum_{(x,y)\in\mathcal{B}}
\log p_\theta(y\mid x),
$$

where $\mathcal{B}$ is the current-task minibatch. Old-task examples are not interleaved as new training batches in this supervised setup.

Appendix 4.1 uses fully connected ReLU networks with SGD. Its hyperparameter table maps to the three panels of **Figure 2**:

| Hyperparameter | Three-task retention, Figure 2A | Longer sequence, Figure 2B | Fisher overlap, Figure 2C |
|---|---|---|---|
| Learning rate | $10^{-3}$ | $10^{-5}$ to $10^{-3}$ | $10^{-3}$ |
| Dropout | No | Yes | No |
| Early stopping | No | Yes | No |
| Hidden layers | 2 | 2 | 6 |
| Hidden-layer width | 400 | 400 to 2000 | 100 |
| Epochs per dataset | 20 | 100 | 100 |

*Source: Appendix Table 1. Its column labels say "3A/3B/3C," but the permuted-MNIST panels are Figure 2 in arXiv v2; the labels are a source cross-reference error, not a different set of experiments. Epoch counts are scheduled budgets, subject to early stopping where enabled.*

For the dropout comparison, input drop probability is **0.2**, and hidden-layer drop probability is **0.5**. Early stopping observes the average validation error over **all permutations seen so far**, stops after more than **five consecutive increases**, and restores the weights with the best such validation error.

When a range is given, the paper uses random hyperparameter search with **50 combinations per experiment** and reports the best configuration. A full account of the selected MNIST EWC coefficients, Fisher sample counts, batch size, and every random seed is not supplied in Table 1; those should not be invented.

The retained validation sets are significant: training without old-task minibatches is not the same as having no access to any old-task data for model selection.

### Fisher-overlap experiment

The representation-sharing test permutes a central **8 by 8** or **26 by 26** pixel region and compares task importance across a **six-hidden-layer**, width-**100** network (Figure 2C; Appendix Table 1).

For the diagonal Fishers, define positive-trace normalized vectors

$$
a_i=\frac{F_{1,i}}{\sum_jF_{1,j}},
\qquad
b_i=\frac{F_{2,i}}{\sum_jF_{2,j}}.
$$

Appendix 4.3's overlap reduces to

$$
\begin{aligned}
d^2&=\frac12\sum_i(\sqrt{a_i}-\sqrt{b_i})^2,\\
\operatorname{overlap}&=1-d^2=\sum_i\sqrt{a_ib_i}.
\end{aligned}
$$

It lies between zero and one: zero for disjoint importance support, one for proportional original importance vectors. Normalize only positive-trace Fishers; an all-zero vector does not define this distribution.

The appendix's second displayed distance line omits the square on the Frobenius norm; the formula above is consistent with its first trace expression **for the diagonal matrices used here**. A general noncommuting full-matrix covariance distance requires more care and is not obtained by blindly applying the same product/square-root identity.

Overlap compares **where importance lies**, after discarding its overall scale. It is evidence for shared parameter use, not proof that two tasks learn identical representations or functions.

### Atari data and network

Each run selects **10 games** from **19** games where a separate DQN could reach human level within **50 million frames**. Games are presented in extended segments and can recur; the agent is not jointly trained on a freely mixed full dataset.

Appendix 4.2 resizes **210 by 160** RGB emulator observations to **84 by 84**, converts to YUV, and retains the grayscale channel. The state stacks the **four** latest processed frames.

| Component | Architecture, per Appendix 4.2 |
|---|---|
| Input | Four 84 by 84 grayscale frames. |
| Convolution 1 | 32 filters, kernel 8, stride 4. |
| Convolution 2 | 64 filters, kernel 4, stride 2. |
| Convolution 3 | 128 filters, kernel 3, stride 1. |
| Fully connected | 1024 units. |
| Action outputs | All 18 Atari actions in every game. |
| Context adaptation | Task-specific biases and multiplicative gains at each layer. |

Under the standard valid-convolution convention, the derived convolutional shapes are
$20\times20\times32$, $9\times9\times64$, and $7\times7\times128$, then a **6272**-element flattening into the fully connected layer. These shapes are a reconstruction from the stated kernels/strides, not an extra architecture reported in the results table.

The shared network has approximately **four times** the parameters of the reference DQN because the final convolution and fully connected layer are wider. Thus the relevant comparison is to the matched no-penalty agent, not an assumption that all improvements come from applying EWC to an otherwise untouched original DQN.

The context-conditioned layer has the paper's Equation 4 form

$$
y_i=\left(\sum_jW_{ij}x_j+b_i^{c}\right)g_i^{c},
$$

where $c$ is the selected task context and $b^c,g^c$ are its bias and gain. Gains start at one and biases at zero. Shared weights have fixed architecture, but context-specific state and replay memory can grow with the number of contexts; "fixed resources" is not literally constant total system storage.

### Double-DQN learning objective and optimizer

The agent follows the cited Double-Q-learning setup. A conventional statement of its target is

$$
z=r+\gamma_Q(1-d_{\mathrm{term}})
Q_{\theta^-}\left(s',
\operatorname*{arg\,max}_{a}Q_\theta(s',a)\right),
$$

where $s,a,r,s'$ form a transition, $d_{\mathrm{term}}$ indicates termination, $\theta^-$ are target-network parameters, and $\gamma_Q$ is the reward discount. This is the referenced algorithm expressed explicitly, not a new objective proposed by EWC.

The temporal-difference learning loss is augmented by the same old-task quadratic. Table 2 specifies clipping the Q-learning signal at magnitude one and then clipping the overall gradient norm at **50**. Record the precise clipping/Huber implementation and how it interacts with the EWC gradient when reproducing the agent; the paper does not release a complete update routine.

| Atari hyperparameter | Value from Appendix Table 2 |
|---|---|
| action repeat | 4 |
| discount factor | 0.99 |
| no-op max | 30 |
| max. reward | 1 |
| scaled input | 84x84 |
| optimization algorithm | RMSprop |
| learning rate | 0.00025 |
| max. learning rate | 0.0025 |
| momentum | 0.0 |
| decay | 0.95 |
| clip delta | 1.0 |
| max. norm | 50 |
| history length | 4 |
| minibatch size | 32 |
| replay period | 4 |
| memory size | 50000 |
| target update period | 7500 |
| min. history | 50000 |
| initial exploration | 1.0 |
| exploration decay start | 50000 |
| exploration decay end | 1050000 |
| final exploration | 0.01 |
| model update period | 4 |
| model downscaling | 2 |
| size window | 4 |
| num. samples Fisher | 100 minibatches |
| Fisher multiplier | 400 |
| start EWC | 20 million frames |

*Source: Appendix Table 2, which accidentally repeats an MNIST caption although its rows describe Atari. The table's field names are retained where useful for comparison.*

Important details and ambiguities:

- **Frames and steps differ.** Each agent step repeats an action for four emulator frames. The replay update is every four agent steps, or **16 frames**. The tabulated target interval of **7500 steps** corresponds to **30000 frames** under that convention; the appendix prose uses a 30000 "time steps" description without consistently naming the clock.
- **Replay capacity conflicts.** Appendix prose says **$5\times10^5$** past experiences, while Table 2 and its description say **50000**. These are not equivalent units. The table value is transcribed above, but the recap cannot establish which capacity was used in the original runs.
- **Exploration is context-specific.** A separate timer is maintained per task. The source describes an initial epsilon of one, followed by decay over one million units to **0.01**; clock labeling between prose and table should be resolved in an actual reproduction.
- **Consolidation is delayed.** EWC protects a game only after **20 million frames**, equivalent to **5 million agent steps**. It is not active from the first short encounter with every novel game.
- **Fisher estimation uses 100 minibatches**, not 100 individual transitions. With the stated batch size 32, that is **3200 sampled transitions** if each batch is full, not necessarily 3200 unique transitions.
- **Coefficient 400** is the reported Atari Fisher multiplier, selected by tuning. It is not a universal EWC setting or a documented MNIST default.

### Task recognition is a separate learned subsystem

The quadratic penalty does not identify which game is running. The agent additionally uses a context-recognition system inspired by **Forget Me Not (FMN)**.

For context $c$ and current observation $o_t$, a standard HMM filtering statement is

$$
r_t(c)\propto
p(o_t\mid c)
\sum_{c'}\Gamma_t(c\mid c')r_{t-1}(c'),
$$

where $r_t$ is the posterior over task contexts and $\Gamma_t$ is a normalized transition kernel. The most probable context selects the task-specific components.

Each context models pixels with factored categorical distributions and Dirichlet priors. At the start of a window, preserve each model's state; update all models during the window; keep the updates only for the best-explaining model and restore the others. A fresh uniform hold-out model is always available, and selecting it creates a new context.

The tabulated context model observes a **42 by 42** image after downscaling by two, updates every **four** steps, and uses a window width of **four**. The appendix uses a time-decaying switching parameter $\alpha_t=1/t$.

**Transition-equation caveat:** the printed HMM matrix has diagonal $1-\alpha$ and every off-diagonal entry $\alpha$. For more than two fixed contexts, its rows/columns do not sum to one. A normalized uniform-switch choice would use $\alpha/(C-1)$ off diagonal for $C>1$ contexts; that is an explanatory valid kernel, **not a verified claim about the unpublished implementation**. Exact task creation/transition bookkeeping cannot be reconstructed by copying that printed equation literally.

### Replay, evaluation, and compute accounting

The Atari agent keeps separate short-term replay buffers per inferred task. EWC provides longer-term weight consolidation, while replay supports off-policy DQN learning over shorter timescales. The reported Atari system is therefore **not a demonstration of a completely replay-free learner**.

The evaluation uses **10 independently selected game sets** and **four random seeds per set**, giving **40 runs** (Appendix 4.2). Separate single-game networks provide a reference for the performance achievable without sharing or forgetting.

The Breakout perturbation diagnostic evaluates **10 full game episodes**, drawing a fresh parameter perturbation at every time step (Figure 3C caption). That is not the same intervention as drawing one perturbed checkpoint and leaving it fixed for an episode.

The paper does not provide a complete wall-clock/GPU-hour budget or a public checkpoint/seed/configuration bundle sufficient to recreate every plotted point. Linear-time penalty arithmetic is not a measurement of total training cost.

## Results

### Permuted MNIST: retention and plasticity must be measured together

![Figure 2: sequential MNIST retention, longer task sequences, and depth-dependent Fisher overlap.](_assets/continual_2016_ewc-catastrophic-forgetting/permuted-mnist-retention.svg)

*Original Figure 2.* Panel A shows fractions correct, not error rates: larger is better. Panel B evaluates averages over tasks as the sequence grows. Panel C contrasts small and large input permutations; shared output labels are consistent with more similar importance near the output.

| Evaluation | EWC | Comparison | Source and interpretation |
|---|---|---|---|
| Three-task sequence | Retains high accuracy on A while learning B and C. | Plain SGD loses old-task performance; isotropic anchoring restricts learning on new tasks. | Figure 2A; the key result is the retention/plasticity trade-off, not only the current task's score. |
| Average after 10 permutations | About 97% correct. | SGD plus dropout is about 78% correct. | Approximate visual readings of Figure 2B's endpoints, rounded coarsely; not exact tabulated measurements. |
| Small vs. large input permutations | Similar tasks share importance across depth; dissimilar tasks differ more in early layers. | Overlap becomes more similar near the output even for larger permutations. | Figure 2C; central regions of 8x8 vs. 26x26 pixels are permuted. |

Section 2.1 concludes that tuned dropout alone does not scale to the longer sequence in the way EWC does. It does not show that EWC can learn an unlimited number of arbitrary tasks in fixed capacity, or that ten-task permuted MNIST predicts class-incremental performance without task context.

The reported setting preserves the same digit-label semantics across permutations. It is easier to interpret than a setting where every task adds unfamiliar classes to a growing output space; the two should not be treated as interchangeable benchmarks.

### Atari: the metric is a capped score sum, not a game count

For game $g$, let $s_g$ be the agent's score, $r_g$ the random-policy score, and $h_g$ the human score. The source's aggregation can be written

$$
S=\sum_{g=1}^{10}
\min\left(1,\frac{s_g-r_g}{h_g-r_g}\right).
$$

Per Section 2.2, zero represents random-level aggregate performance and ten is the maximum, achieved by human-or-better performance on every game. Only the **upper** clipping is stated; do not silently add lower clipping at zero. A below-random game can contribute negatively.

The scalar is not the number of games solved: several subhuman games can sum to one. It also clips away gains above human level.

![Figure 3: task schedule, aggregate human-normalized Atari performance, and parameter-noise sensitivity.](_assets/continual_2016_ewc-catastrophic-forgetting/atari-sequence-noise-sensitivity.svg)

*Original Figure 3.* Panel A illustrates repeated visits to games. Panel B compares EWC with inferred contexts, EWC with a task oracle, and no penalty; the lower trace counts protected games. Panel C compares different parameter-noise geometries in a single-game Breakout agent.

| Evaluation | Finding | Source |
|---|---|---|
| Sequential 10-game aggregate, no EWC | Total human-normalized score remains below 1. | Section 2.2; substantially below the maximum 10, not literally proof that only one game has any skill. |
| EWC with inferred contexts | Finishes around a total score of 6. | Approximate visual endpoint in Figure 3B, near 500 million frames; not a published exact scalar. |
| EWC with true task labels | Finishes around a total score of 7; a modest improvement over inferred contexts. | Approximate visual endpoint in Figure 3B; Section 2.2 explicitly describes the oracle improvement as modest. |
| Separate single-game DQNs | Better reference performance than the consolidated agent. | Section 2.2 and Appendix Figure 4; EWC does not fully close the gap. |

Those coarse plot readings are included to convey scale, not to manufacture a precision the paper does not provide. Per-game raw score tables and confidence-interval values are not available in the arXiv appendix; the original figures remain the primary record.

### Per-game results reveal the remaining gap

![Figure 4: individual Atari learning curves for separate-game training, EWC, and the unconstrained sequential baseline.](_assets/continual_2016_ewc-catastrophic-forgetting/atari-per-game-results.png)

*Original Appendix Figure 4.* The black curves train a separate network per game; the red EWC and blue no-penalty curves use sequential shared learning. Per-game behavior varies, and EWC's gains should not be summarized as reaching the independent-network reference on every game.

The pool contains 19 candidate games; a particular sequential run uses only ten. The appendix's full set of per-game panels should not be mistaken for a single agent trained on all 19 at once.

### Noise sensitivity validates usefulness, not perfect importance

Figure 3C tests three zero-mean parameter-noise families:

1. **Uniform covariance:** perturb weights isotropically.
2. **Inverse-Fisher-shaped covariance:** use a covariance proportional to $(F+\rho I)^{-1}$, with damping $\rho>0$.
3. **Estimated nullspace:** perturb coordinates regarded as unimportant by the diagonal estimate.

The agent tolerates inverse-Fisher-shaped perturbations better than uniform ones, supporting the usefulness of the importance estimate. But supposedly nullspace perturbations also degrade performance, with a similar pattern to the inverse-Fisher noise.

An estimated zero importance is therefore not a certificate of invariance. The diagonal, locally estimated geometry fails to capture some behaviorally important changes. This is a central limitation identified by the authors themselves, not just a later criticism.

## Limitations & follow-ups

### What EWC does not guarantee

1. **Finite shared capacity and incompatible tasks remain problems.** The soft penalty does not create missing representational capacity or ensure that two task optima have compatible neighborhoods. Persistent consolidation can make further learning increasingly difficult.

2. **The posterior approximation is local and factorized.** One mode and a diagonal precision omit correlations, distant alternatives, and nonquadratic loss geometry. Old estimates can become stale as the network moves.

3. **Fisher and Hessian are not universal synonyms.** Model Fisher, observed-label empirical Fisher, and a squared batch gradient are different objects. A large literature uses the word "Fisher" loosely; reproduce the actual estimator and normalization.

4. **The original multi-task penalty is heuristic beyond two tasks.** It is not equivalent to consistent recursive Laplace inference. The authors acknowledge the distinction while defending its empirical motivation.

5. **Anchors do not infer task boundaries or context.** The supervised setup supplies task switches. Atari adds a learned context system, per-task components, and delayed consolidation. Task-free continual learning requires more than adding Equation 3.

6. **Old-data-free optimization is not the full experimental story.** MNIST model selection consults old validation sets, and Atari uses task-indexed replay buffers. These access patterns matter when comparing to stricter no-memory protocols.

7. **Fixed shared architecture is not constant total memory.** Context biases/gains, replay buffers, and generative task models add state. Separate quadratic summaries grow with tasks unless compressed; compression constrains later replacement/reweighting.

8. **Hyperparameters and reporting matter.** Tuned penalty strength, loss/Fisher reductions, dropout, early stopping, game selection, and clocks all affect results. Main outcomes are curves rather than a reproducible exact score table.

9. **Recipe ambiguities should not be hidden.** The replay-capacity discrepancy, misnumbered panels, missing square in the overlap identity, and unnormalized printed context transition require explicit decisions in a reproduction. An unofficial implementation's defaults are not evidence of the original settings.

10. **The result is not modern general-purpose continual learning solved.** Permuted MNIST and a selected Atari pool demonstrate an important mechanism, not robust retention under arbitrary class growth, distribution shifts, or long sequences of language-model fine-tuning.

### Follow-up work and conceptual distinctions

**Recursive penalties and the original reply.** [Huszar's note](https://arxiv.org/abs/1712.03847) formalizes the single-latest-anchor update and explains potential double-counting in the original multi-anchor construction. The [authors' reply](https://pmc.ncbi.nlm.nih.gov/articles/PMC5856563/) agrees about the difference but emphasizes empirical evaluation under imperfect local approximations. Both positions are needed for an accurate account.

**Online EWC and Progress & Compress.** [Schwarz et al., 2018](https://arxiv.org/abs/1805.06370) develops a scalable continual-learning framework with a consolidated knowledge base and an active learner, using an online EWC variant. Its single-summary update and forgetting/normalization choices should not be retroactively described as the exact 2016 algorithm.

**Empirical-Fisher cautions.** [Kunstner, Balles, and Hennig](https://arxiv.org/abs/1905.12558) analyze why the empirical Fisher generally does not reproduce Fisher/Hessian geometry. Their focus is natural-gradient approximation rather than an EWC benchmark, but the estimator distinction is directly relevant to implementations of importance-based consolidation.

**Parameter importance is different from update redundancy.** [DARE](merging_2023_dare-super-mario.md) sparsifies fine-tuning deltas after training; EWC adds a constraint during subsequent training. One concerns how much of a learned adaptation can be removed or fused, the other how to resist forgetting while adapting. Their empirical findings do not make Fisher-based preservation and random delta dropping equivalent.

**Merging is a different access model.** [Model Soups](merging_2022_model-soups.md) and [TIES-Merging](merging_2023_ties-merging.md) combine already available compatible checkpoints. EWC processes a sequence while attempting to preserve older behavior. Having all task checkpoints and validation data at merge time is a different resource assumption from a strict continual-learning stream.

## Links

- **arXiv:** [abs, v2](https://arxiv.org/abs/1612.00796v2) | [HTML, v2](https://arxiv.org/html/1612.00796v2) | [PDF, v2](https://arxiv.org/pdf/1612.00796v2).
- **Code:** no original implementation repository is linked in the cited manuscript; the method and experiments above follow the article and appendix, not an unofficial implementation's defaults.
- **Hugging Face:** no official model/dataset release used as a source.
- **Project page:** [published article and supplementary methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101/).
- **Blog posts:** no secondary blog used for numerical claims.
- **Talks / videos:** no separate recording used as a source.
- **OpenReview / venue page:** [PNAS DOI](https://doi.org/10.1073/pnas.1611835114) | [open-access article](https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101/).
- **Papers-with-Code:** not used as a primary source.
- **Original figure sources:** [Figure 1](https://arxiv.org/html/1612.00796v2/depiction_ewc.svg), [Figure 2](https://arxiv.org/html/1612.00796v2/permuteMNIST.svg), [Figure 3](https://arxiv.org/html/1612.00796v2/atari10_performance.svg), [Appendix Figure 4](https://arxiv.org/html/1612.00796v2/Atari10-individualGames.png).
- **Multi-task clarification:** [Huszar's arXiv analysis](https://arxiv.org/abs/1712.03847) | [published note](https://doi.org/10.1073/pnas.1717042115) | [authors' reply](https://pmc.ncbi.nlm.nih.gov/articles/PMC5856563/).
- **Related / successor papers:** [Progress & Compress](https://arxiv.org/abs/1805.06370), [limitations of empirical Fisher](https://arxiv.org/abs/1905.12558), [Double Q-learning](https://arxiv.org/abs/1509.06461), [DARE](merging_2023_dare-super-mario.md), [Model Soups](merging_2022_model-soups.md), [TIES-Merging](merging_2023_ties-merging.md).

**BibTeX:**

```bibtex
@article{kirkpatrick2017overcoming,
  title = {Overcoming catastrophic forgetting in neural networks},
  author = {Kirkpatrick, James and Pascanu, Razvan and Rabinowitz, Neil
            and Veness, Joel and Desjardins, Guillaume and Rusu, Andrei A.
            and Milan, Kieran and Quan, John and Ramalho, Tiago
            and Grabska-Barwinska, Agnieszka and Hassabis, Demis
            and Clopath, Claudia and Kumaran, Dharshan and Hadsell, Raia},
  journal = {Proceedings of the National Academy of Sciences},
  volume = {114},
  number = {13},
  pages = {3521--3526},
  year = {2017},
  doi = {10.1073/pnas.1611835114},
  eprint = {1612.00796},
  archivePrefix = {arXiv}
}
```
