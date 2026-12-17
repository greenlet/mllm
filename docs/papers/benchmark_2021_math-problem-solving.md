# MATH: Measuring Mathematical Problem Solving - Hendrycks et al., 2021

> **arXiv:** [2103.03874v2](https://arxiv.org/abs/2103.03874v2), revised 8 November 2021; first posted 5 March 2021.
> **Venue:** NeurIPS 2021, Datasets and Benchmarks Track.
> **Authors:** Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt.
> **Affiliations:** UC Berkeley and the University of Chicago.
> **Sources:** [versioned paper](https://arxiv.org/html/2103.03874v2), [PDF](https://arxiv.org/pdf/2103.03874v2), and [official code at commit 985bdc1](https://github.com/hendrycks/math/tree/985bdc1696e88e8643f081a0ff4719da39f2ae2a). Numerical results below describe the original study, not contemporary model performance. Equations formalize the protocol for clarity; they are not presented as equations printed in the paper.

## TL;DR

**MATH** introduces **12,500 competition mathematics problems**, split into **7,500 training and 5,000 test problems**, with seven subject labels, five difficulty levels, and worked solutions ending in a boxed answer (Section 3.1). It pairs this benchmark with **AMPS**, a mathematics pretraining corpus containing over 100,000 Khan Academy exercises and approximately five million Mathematica-generated exercises (Section 3.2). The strongest original Table 2 baseline reaches only **6.9%**, and generating its own worked solution reduces accuracy to **5.3%**, even though training on human solutions and receiving ground-truth partial solutions both help (Sections 4.2-4.3). The lasting contribution is an automatically scored, explanation-rich test of mathematical problem solving; the paper's pessimistic scaling extrapolation is conditional on its historical models and training procedures, not a timeless limitation of language models.

## Problem & motivation

### Mathematical problem solving is not just calculation

The authors distinguish **choosing and composing useful mathematical ideas** from executing an already-specified algorithm. A system can be excellent at sorting numbers, substituting into formulas, or integrating expressions from a narrow generator without being able to decide which transformations solve an unfamiliar competition problem.

This distinction explains the dataset's design. Problems come from mathematics competitions rather than a single automatically generated problem family. They often require a useful reformulation, a counting argument, a geometric insight, or several intermediate deductions. Difficulty is not supposed to come only from using very large numerical constants.

Section 2 contrasts MATH with two established directions:

- **Formal theorem proving** offers mechanically checked proofs, but requires statements and deductions in a specialized formal language. MATH instead uses the natural language and mathematical notation familiar to human students. Its answer checker is easier to deploy, but it does not certify proofs.
- **Synthetic calculation benchmarks** can test demanding arithmetic or symbolic manipulation, yet often provide the relevant operation implicitly through the problem generator. MATH asks whether a model can identify and combine methods across a broader collection of human-written problems.

The original paper also contrasts MATH with broad multiple-choice knowledge tests such as [MMLU](benchmark_2020_mmlu-multitask-understanding.md). Here the model must generate the answer rather than select among a small list of candidate answers, and the mathematical reasoning collection is the central benchmark rather than a small component.

### Why attach complete solutions?

A final answer supplies very little information about how to solve a problem. A worked solution supplies intermediate transformations, mathematical facts, and a strategy that can supervise many generation steps.

It also permits separate questions that are easy to conflate:

1. Can a model **learn from** expert-written reasoning during training?
2. Can it **use a correct partial solution** supplied at inference time?
3. Can it **generate useful reasoning itself** before answering?
4. Does a correct final answer imply that its explanation is correct?

The paper finds different answers to these questions. Its original models benefit from the first two, perform worse on the third under the tested setup, and provide counterexamples to the fourth.

### Why add AMPS instead of only increasing model size?

Most generic language-model pretraining text is not structured mathematics practice. Before expecting a model to solve competition problems, it is reasonable to teach it mathematical notation and a large range of prerequisite operations.

AMPS provides this intermediate training material. It is not the held-out benchmark and should not be confused with the MATH training split: the intended pipeline is generic language-model initialization, mathematics-specific pretraining on AMPS, and then supervised fine-tuning on MATH.

## Key idea

### A generated answer with a known location

Represent a benchmark record as

$$
d_i=(p_i,s_i,a_i,c_i,\ell_i),
$$

where $p_i$ is the problem, $s_i$ the worked solution, $a_i$ its final answer, $c_i$ one of the seven subject categories, and $\ell_i\in\{1,2,3,4,5\}$ its human-oriented difficulty label. In the released record schema, the answer is embedded in the `solution` field rather than necessarily stored as a separate `answer` field.

The key formatting convention is that the solution's final answer is wrapped in `\boxed{...}`. For a generated response $g_i$, define

$$
\widehat a_i=E(g_i),
\qquad
z_i=\mathbf{1}\!\left[
  \widehat a_i\ne\bot
  \;\land\;
  N(\widehat a_i)=N(a_i)
\right],
$$

where $E$ extracts the answer, $\bot$ denotes extraction failure, $N$ is a specified normalization procedure, and $z_i$ is the correctness indicator.

For $n$ evaluated questions, percentage accuracy is

$$
\operatorname{Acc}
=\frac{100}{n}\sum_{i=1}^{n}z_i.
$$

This is **normalized final-answer matching**, not BLEU, explanation similarity, or formal proof verification. The exact extractor and normalizer are part of the metric: changing them can change the score without changing the model.

### One model, two output modes

The same autoregressive model is fine-tuned to respond to two task cues:

```text
<problem> Final Answer: <boxed final answer>
<problem> Full Solution: <worked solution containing the boxed answer>
```

These are the paper's schematic strings in Section 4.1. The released loader uses uppercase, newline-delimited task labels; the snapshot-specific differences are discussed below.

Training samples the two modes equally. Default evaluation asks for the final answer directly. A separate experiment requests the full solution and then extracts its final answer.

This separation matters: **training with explanations does not imply generating an explanation at test time**. The best original Table 2 GPT-2 result uses solution supervision during training but direct-answer generation at inference.

### A useful three-way comparison

Let $r_i$ denote a reference worked solution, $\widetilde r_i$ a model-generated solution, and $h_i^{(f)}$ a supplied prefix containing fraction $f$ of the reference reasoning before the final answer.

The study compares:

$$
\begin{aligned}
&p_\theta(a_i\mid p_i,\text{answer cue}),\\
&p_\theta(\widetilde r_i,a_i\mid p_i,\text{solution cue}),\\
&p_{\theta_{\mathrm{hint}}}(a_i\mid p_i,h_i^{(f)},\text{answer cue}).
\end{aligned}
$$

Here $\theta$ denotes the usual trained model, while $\theta_{\mathrm{hint}}$ emphasizes that the partial-solution experiment fine-tunes with hints as well as evaluating with hints. It is not simply adding an oracle hint to the unchanged default checkpoint. The paper does not establish a separate independently trained checkpoint for every plotted hint fraction.

## How it works

### 1. Construct and label competition problems

Section 3.1 draws problems from competitions including AMC 10, AMC 12, and AIME, with many available through the Art of Problem Solving competition archive. The collection spans decades of competitions.

Each problem has a natural-language/LaTeX statement, a worked solution, a subject, and an AoPS-derived difficulty label. The seven subjects are:

| Subject | What the category contributes |
|---|---|
| Prealgebra | Foundational numerical and elementary quantitative reasoning. An easy-sounding subject name does not make every problem easy. |
| Algebra | Equations, expressions, and algebraic manipulations that often require choosing a useful representation. |
| Number Theory | Divisibility, modular reasoning, integer structure, and related competition techniques. |
| Counting & Probability | Combinatorial enumeration and probability arguments, where selecting the right cases is often the main challenge. |
| Geometry | Spatial and geometric deductions; some statements include diagrams represented as source code. |
| Intermediate Algebra | More involved algebraic structures and transformations within the competition taxonomy. |
| Precalculus | Advanced school-level mathematical topics under the dataset's subject classification. |

These descriptions explain the categories rather than introduce new annotation rules. The labels and their count come from Section 3.1.

Difficulty levels run from 1 to 5 and are meaningful within the source's human-oriented categorization. Section 3.1 gives early AMC 8 problems as an example of level 1 and AIME problems as level 5. A level label is not a calibrated probability that a particular model or population will solve the problem.

The paper does not provide a complete duplicate-removal algorithm, a full annotation agreement study, or enough collection detail to recreate the exact original selection from the web alone. Exact replication therefore requires a pinned dataset release, not merely scraping the named competitions again.

### 2. Represent diagrams as text, not image embeddings

LaTeX represents mathematical notation. **Asymptote** represents figures through drawing commands, coordinates, paths, and labels. Thus a language model can receive a geometry diagram's construction as part of the text sequence.

This is an important interface choice: the paper does not add a vision encoder or train a multimodal image-language architecture. It sidesteps raster-image understanding by making the diagram's code available.

However, reading code that specifies geometry is not the same task as interpreting a photograph or a rendered diagram. A later model evaluated on rendered MATH images is operating under a different input protocol.

Appendix A.3 and Figure 7 illustrate the code-to-diagram correspondence. Figure 3 also shows that a model can generate drawing commands while still misunderstanding the geometry.

### 3. Standardize answer forms

The intended dataset formatting rules in Section 3.1 include:

- Express probabilities as simplified fractions.
- Use `\frac{x}{y}` for ordinary fractions, with slash notation allowed in matrix entries.
- Write coefficients without an explicit multiplication operator, such as `5x`.
- Put variables in alphabetical order and polynomial terms in decreasing degree order.
- Treat common LaTeX display variants, spaces, and some numeric forms as equivalent.
- Permit omission or inclusion of units and, in the paper's description, alternate orders of factors in a factorized polynomial.

These conventions reduce irrelevant output variation and make answer matching practical. They do **not** make arbitrary mathematical equivalence decidable by string comparison.

### 4. Extract a balanced boxed answer

The reference utility `last_boxed_only_string` searches for the last occurrence of `\boxed`, then scans forward while counting opening and closing braces. It returns the substring ending when the brace count returns to zero. This handles nested expressions such as:

```text
\boxed{\frac{3}{7}}
```

A simple regular expression that stops at the first closing brace would truncate that answer. Conversely, an incomplete final box cannot be treated as a valid complete answer.

There are snapshot-specific details worth preserving:

1. The helper looks for `\fbox` only if no `\boxed` occurs at all. It does not choose the chronologically last occurrence across both command types.
2. The evaluator's separate `remove_boxed` routine accepts the literal `\boxed{...}` wrapper, not `\fbox{...}`. Utility-level recognition therefore does not imply end-to-end support.
3. The last-box convention can select a later correction, but a malformed last box does not cause the helper to fall back to an earlier complete one.

The intended scoring rule is that failed extraction is incorrect. A reproduction must validate the gold answer too: the published `is_equiv` helper returns `True` when both inputs are `None`, which would incorrectly reward two extraction failures if used without guards.

### 5. Distinguish the paper's equivalence claim from the released normalizer

The [pinned normalizer](https://github.com/hendrycks/math/blob/985bdc1696e88e8643f081a0ff4719da39f2ae2a/modeling/math_equivalence.py) is a lightweight string-rewriting routine, not a computer algebra system.

Its transformations include removing line breaks and spaces, removing `\left`/`\right`, mapping `\tfrac` and `\dfrac` to `\frac`, bracing some shorthand fraction and square-root expressions, stripping certain right-side unit annotations, and removing degree and percentage markers. It also removes a short variable-assignment prefix, recognizes integer slash fractions in a restricted form, and specially maps `0.5` to `\frac{1}{2}`.

Some concrete consequences of the checked source are:

| Answer pair | Released helper | Explanation |
|---|---|---|
| `\dfrac{1}{2}` and `\frac{1}{2}` | Equivalent | Both fraction command names normalize to `\frac`. |
| `\frac12` and `\frac{1}{2}` | Equivalent | The shorthand fraction fixer inserts braces. |
| `1/2` and `0.5` | Equivalent | Integer slash conversion and the special half rule meet at the same string. |
| `.1` and `0.1` | Equivalent | A leading zero is inserted. |
| `0.1` and `1/10` | Not equivalent | There is no general decimal-to-rational conversion. |
| `2/4` and `1/2` | Not equivalent | The routine does not reduce fractions. |
| `4(x+1)(x-1)` and `4(x-1)(x+1)` | Not equivalent | It does not reorder polynomial factors, despite the broader paper description. |
| `x+y` and `y+x` | Not equivalent | Commutativity is not checked symbolically. |
| `10\text{ units}` and `10` | Equivalent | A recognized trailing unit annotation is removed. |
| `10\%` and `10` | Equivalent | The percentage marker is stripped; this is a formatting heuristic, not general semantic equivalence. |

The table describes code behavior on illustrative strings, not measured error rates on the dataset. On normalization exceptions, the helper falls back to comparing the original strings.

**Reproduction implication:** pin both the dataset and grader, preserve raw predictions, and distinguish the original normalizer from a modern symbolic grader. Silently replacing one with the other changes the benchmark protocol.

### 6. Train, decode, extract, and report

```mermaid
flowchart TD
    A["Generic pretrained GPT-2"] --> B["AMPS mathematics pretraining"]
    K["Khan Academy: problems and solutions"] --> B
    M["Mathematica: generated problems; some with steps"] --> B
    B --> C["MATH training split"]
    C --> D["Equal-probability task selection"]
    D --> E["Final-answer target"]
    D --> F["Full worked-solution target"]
    E --> G["Shared autoregressive model"]
    F --> G
    T["Held-out MATH problem and optional Asymptote code"] --> H["Final Answer cue by default"]
    G --> H
    H --> I["Beam-search response"]
    I --> J["Extract balanced boxed answer"]
    J --> L["Pinned normalization and answer comparison"]
    L --> N["Overall, subject, and difficulty accuracy"]
    G --> O["Separate experiment: Full Solution cue"]
    O --> P["Generated reasoning then final answer"]
    P --> J
```

*Self-authored reconstruction of Sections 3-4. GPT-3 API baselines omit AMPS pretraining. Ground-truth partial-solution experiments additionally supply a hint during both fine-tuning and evaluation.*

For an evaluated subset $S$, the corresponding score is

$$
\operatorname{Acc}(S)
=\frac{100}{|S|}\sum_{i\in S}z_i.
$$

Subject and difficulty slices reveal behavior hidden by the overall average. The code computes overall correctness over evaluated examples, not an unweighted mean of the seven subject percentages.

The column headed **Average** in Table 2 is retained as the reported overall score below. Do not reconstruct it by averaging the displayed, rounded subject cells: for example, the GPT-2 0.3B row's seven displayed values average to about 6.09%, not its reported 6.2%. Exact reconstruction also needs the evaluated subset counts and unrounded results.

### 7. Preserve historical evaluation settings and code limitations

The paper's default GPT-2 evaluation uses beam search with **20 beams for final-answer generation** and **10 for full-solution generation** (Section 4.1). This selects a model-preferred response; it is not answer voting over independently sampled solutions and is not pass@20 or pass@10.

The inspected evaluator uses `max_length=384` for `gpt2-xl` and 1,024 for the other listed GPT-2 architectures. This is a **total sequence-length cap**, including the prompt, not a uniform budget of that many new output tokens.

The checked loader/evaluator also has limitations that prevent treating it as an exact turnkey specification:

- **Task cue mismatch.** Training constructs uppercase `QUESTION`, `FINAL ANSWER`, and `FULL SOLUTION` headers. The ordinary evaluation branch contains a backslash-prefixed `FULL SOLUTION` cue rather than the paper's default final-answer cue. Use the paper to identify the intended experiment and record the actual prompt bytes used.
- **Length filtering changes coverage.** The loader can reject examples whose input plus label exceed the context limit. The evaluator logs and skips zero-filled sentinel batches, excluding them from its denominator. A reproduction must report skipped items and the exact evaluated set rather than automatically call that score a full 5,000-question result.
- **Hint training needs inspection.** In the checked peeking-training branch, the code truncates the hint token sequence and then builds the target from its now-empty suffix. This does not implement the paper's described final-answer supervision as written. The paper's Figure 5 protocol is described separately below; it should not be inferred from that branch alone.
- **Confidence measurement is disabled in this script.** The probability calculation is commented out and the confidence variable is assigned zero. Reproducing the paper's error-detection result requires restoring a correctly defined confidence calculation, not using those placeholders.
- **Historical dependencies and APIs matter.** The GPT-3 script uses the old completion API, fixed prompts, and an echo-based token-slicing routine. It is not a modern chat-completions evaluator, and historical engine aliases are not immutable checkpoints.

These observations describe the inspected public snapshot. They do not establish which exact local scripts generated every published number, and they are not grounds for silently rewriting the paper's reported results.

## Training / data

### MATH and AMPS have different roles

| Dataset | Size / structure | Role and source |
|---|---|---|
| MATH training | 7,500 competition problems with worked solutions | Supervised task training; Section 3.1. |
| MATH test | 5,000 competition problems | Held-out evaluation; Section 3.1. |
| MATH total | 12,500 problems; seven subjects; five difficulty levels | Benchmark collection; Section 3.1. |
| AMPS: Khan Academy | Over 100,000 exercises from 693 exercise types, with full solutions | Mathematics pretraining; Section 3.2 and Appendix A.3. |
| AMPS: Mathematica | Approximately five million exercises from 100 hand-designed modules; 37 modules also produce full step-by-step solutions | Synthetic mathematics pretraining; Section 3.2 and Table 1. |
| AMPS combined | Approximately 23 GB of problems and solutions | Corpus scale reported in the introduction and Section 3.2; not 23 GB of unique competition problems. |

MATH expands to **Mathematics Aptitude Test of Heuristics**. The original paper specifies train and test splits, not a separate official validation split. A tuning split derived from training should be documented as such.

The basic public record schema is:

```text
problem   : string containing natural language, LaTeX, and possibly Asymptote
solution  : string containing reasoning and a boxed final answer
level     : difficulty string such as "Level 3"
type      : subject-category string
```

This schema is visible in the official loaders and the dataset card linked from the official README. It is not necessary to add an independently authored `answer` column to reproduce the original storage format; an evaluator can derive it from `solution`.

### AMPS construction and scope

Khan Academy exercises range from elementary arithmetic to multivariable calculus. The paper points to the Khan exercise generators and lists module names in supplemental figures. These examples combine a problem with explanations, rather than only an answer.

Mathematica supplies broader symbolic practice through 100 manually designed generators, with around 50,000 generated exercises per module (Table 1). The six broad families in that table are:

| Family | Representative coverage from Table 1 |
|---|---|
| Algebra | Conic sections, polynomial greatest common divisors, De Moivre's theorem, and function inverses. |
| Calculus | Arc length, Jacobians, Laplacians, divergence, curl, gradients, and integrals. |
| Counting / statistics | Expectations, geometric and harmonic means, KL divergence, and variance. |
| Geometry | Triangle area and inradius, polygon angles, and polyhedron diameter. |
| Linear algebra | Characteristic polynomials, eigenvalues, and reduced row echelon form. |
| Number theory | Modular inverses, Euler's totient function, and the Chinese remainder theorem. |

Mathematica's symbolic manipulation supports fractions, analytic functions, and transcendental quantities rather than relying exclusively on large random integer coefficients. Appendix A.3 contrasts this breadth and solution supervision with the narrower DeepMind Mathematics generators.

Not every AMPS example has a full derivation: all Khan modules do, but only the stated 37 Mathematica modules do. The official repository provides separate file lists and loaders for Mathematica examples with and without steps.

### Autoregressive pretraining objective

For a tokenized mathematics sequence $x=(x_1,\ldots,x_T)$, the usual language-model loss is

$$
\mathcal{L}_{\mathrm{LM}}(\theta;x)
=-\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t}).
$$

Here $T$ is sequence length, $\theta$ the model parameters, and $x_{<t}$ the preceding tokens. Section 4.1 states that AMPS uses the standard autoregressive language-modeling objective.

The paper reports:

| Setting | Paper-reported value | Source / qualification |
|---|---|---|
| Initial models | GPT-2 and GPT-3 decoder language models pretrained on natural-language text | Section 4.1. |
| GPT-2 number tokenization | One digit processed at a time | Section 4.1; the repository includes a custom GPT-2 merge file. |
| AMPS pretraining duration | One epoch | Section 4.1. |
| Optimizer | AdamW | Section 4.1. |
| Batch size | 128 | Section 4.1; reused for MATH fine-tuning. |
| Weight decay | 0.05 | Section 4.1; reused for MATH fine-tuning. |
| Khan sampling adjustment | Upsample by a factor of 5 | Section 4.1. |
| Mathematica sampling adjustment | Downsample by a factor of 2 | Section 4.1. |
| Hardware / time | Eight A100 GPUs; each model reported to require less than a day | Section 4.1; no complete FLOP accounting is supplied. |

The sampling adjustments prevent the much larger Mathematica collection from completely dominating Khan Academy explanations. If the respective raw sizes are $N_K$ and $N_M$, a direct weighted-sampling interpretation is

$$
P(K)=\frac{5N_K}{5N_K+\tfrac12N_M},
\qquad
P(M)=1-P(K).
$$

This equation explains the reported relative weighting. It is not a claim that the resulting mixture contains equal amounts of the two sources, or that exact sampled epoch contents can be recovered from rounded corpus sizes.

### Supervised fine-tuning and loss masking

Let $u$ be the problem plus a task cue and $v=(v_1,\ldots,v_m)$ the desired target: either a boxed answer or a complete worked solution.

$$
\mathcal{L}_{\mathrm{target}}(\theta;u,v)
=-\sum_{t=1}^{m}\log p_\theta(v_t\mid u,v_{<t}).
$$

The model sees the problem and cue as context, but their labels are masked with `-100` in the reference implementation. Target tokens, including the end-of-sequence token, supply supervision.

At the sequence-selection level, Section 4.1 describes an equal mixture:

$$
P(\text{answer mode})=P(\text{solution mode})=\tfrac12.
$$

An equal number of selected sequences does not imply an equal number of supervised tokens: complete solutions are usually longer. Actual token averaging, packing, and rejection of overlong examples affect the realized training mixture.

### What the public defaults add, and what they do not prove

The inspected training entry point defaults to a learning rate of $5\times10^{-5}$, one epoch, weight decay 0.05, eight examples per replica, four gradient-accumulation steps, and a constant learning rate when warmup steps are `-1`.

If a nonnegative warmup setting is supplied, its custom schedule warms up linearly and then decays to **0.1 times** the peak learning rate, not to zero. Bias and parameters whose names match `LayerNorm.weight` are excluded from weight decay in the optimizer grouping.

These are **code defaults**, not a recovered command manifest for all reported runs. In particular:

$$
B_{\mathrm{effective}}
=B_{\mathrm{replica}}\times
N_{\mathrm{replicas}}\times
N_{\mathrm{accumulation}}.
$$

The defaults $8\times8\times4$ would imply an effective batch of 256 on eight replicas, not the paper's reported 128. A faithful implementation must choose accumulation and replica settings consistent with the desired experiment instead of treating every default as the published configuration. The paper does not fully specify the fine-tuning epoch schedule and run-by-run learning rates.

The loader samples training examples with replacement and reseeds using process/time information. Consequently an epoch counter alone is not a promise that each original problem is seen exactly once in a reproducible order.

### GPT-3 and alternative-architecture protocols

The paper labels Curie as approximately **13B** parameters and Davinci as approximately **175B** parameters; these are its historical model-size descriptions, not independently verified parameter counts for every later API model with a similar name.

For GPT-3 few-shot evaluation, Section 4.1 specifies:

1. Prepend **eight problem-answer demonstrations**.
2. Do **not** include worked solutions in those demonstrations because of context limits.
3. Decode at temperature **0**.
4. Allow up to **20 output tokens** for the final answer.

The released script formats demonstrations with `Problem:`, `Answer: $...$`, and `###` separators. It extracts the generated answer differently from the GPT-2 boxed-answer path. Prompt and extraction details therefore must be recorded per baseline, not assumed identical across model families.

GPT-3 is not AMPS-pretrained in this study because of API limits. Fine-tuning is available only through the smaller API model at the time. Thus the comparison with AMPS-trained GPT-2 changes more than model size alone.

The authors also tried T5 but report problems with its tokenizer dropping LaTeX symbols and a two-week hyperparameter search that did not produce competitive results (Section 4.1). Appendix A.5 tests BART-Large, whose tokenizer preserves those symbols. These are findings about the tested implementations, not a general impossibility result for encoder-decoder models or all T5 tokenizers.

### Ground-truth partial-solution experiment

Section 4.3 trains and evaluates with a prompt schematically equivalent to:

```text
<problem>
<prefix of the reference solution, without its final answer>
Final Answer:
```

The hint fractions in Figure 5 are **0%, 25%, 50%, 75%, and "99%"**. The last label is special: it means the entire reference solution before the final answer, not a literal rule that leaves precisely one percent of tokens hidden.

For each fraction $f$, the intended prediction problem is:

$$
\widehat a_i^{(f)}
=\operatorname{Decode}_{\theta_{\mathrm{hint}}}
  (p_i,h_i^{(f)},\text{answer cue}).
$$

Here $h_i^{(f)}$ is a prefix of correct human reasoning, and $\theta_{\mathrm{hint}}$ is trained with hint-bearing examples. The observed performance measures **conditional answer completion with oracle reasoning**, not autonomous solution accuracy.

The paper does not fully specify every prefix-boundary convention needed for byte-identical reconstruction. The checked training branch has the implementation issue described earlier, so the intended experiment should be reimplemented from the stated protocol and validated explicitly rather than assumed to work unchanged.

## Results

### Complete original Table 2: subject and overall accuracy

All entries are percentages from **Table 2 of arXiv v2**. All GPT-2 rows use AMPS pretraining and MATH fine-tuning. GPT-3 rows do not use AMPS. An asterisk in the paper indicates a few-shot model; here that distinction is written explicitly.

| Model / protocol | Prealgebra | Algebra | Number Theory | Counting & Probability | Geometry | Intermediate Algebra | Precalculus | Overall |
|---|---|---|---|---|---|---|---|---|
| GPT-2 0.1B, fine-tuned | 5.2 | 5.1 | 5.0 | 2.8 | 5.7 | 6.5 | 7.3 | 5.4 |
| GPT-2 0.3B, fine-tuned | 6.7 | 6.6 | 5.5 | 3.8 | 6.9 | 6.0 | 7.1 | 6.2 |
| GPT-2 0.7B, fine-tuned | 6.9 | 6.1 | 5.5 | 5.1 | 8.2 | 5.8 | 7.7 | 6.4 |
| GPT-2 1.5B, fine-tuned | 8.3 | 6.2 | 4.8 | 5.4 | 8.7 | 6.1 | 8.8 | 6.9 |
| GPT-3 13B, eight-shot | 4.1 | 2.4 | 3.3 | 4.5 | 1.0 | 3.2 | 2.0 | 3.0 |
| GPT-3 13B, fine-tuned | 6.8 | 5.3 | 5.5 | 4.1 | 7.1 | 4.7 | 5.8 | 5.6 |
| GPT-3 175B, eight-shot | 7.7 | 6.0 | 4.4 | 4.7 | 3.1 | 4.4 | 4.0 | 5.2 |

The paper prints relative improvements over the 0.1B baseline of **0%, +15%, +19%, +28%, -44%, +4%, and -4%**, respectively. These are relative changes, not percentage-point changes.

For example:

$$
\Delta_{\mathrm{pp}}=6.9-5.4=1.5,
\qquad
\Delta_{\mathrm{relative}}
=100\frac{6.9-5.4}{5.4}\approx27.8\%.
$$

A 15-fold increase in the nominal GPT-2 parameter count therefore yields only a 1.5-point improvement in this setup. Improvements are not uniform by subject: the larger GPT-2 model actually scores lower on Number Theory than the smallest one in the printed table.

### Pretraining and supervision ablations

| Experiment | Accuracy / comparison | Interpretation and source |
|---|---|---|
| GPT-2 0.1B with AMPS and MATH fine-tuning | 5.4% | Table 2 and Section 4.2. |
| GPT-3 13B fine-tuned without AMPS, prose comparison | 5.2% | Section 4.2's AMPS paragraph; distinct from the 5.6% Table 2 entry. |
| GPT-2 0.3B, AMPS only before MATH fine-tuning | 6.2% | Section 4.2. |
| Same nominal GPT-2 size, AMPS plus approximately 3 GB of Math StackExchange text | 6.0% | Section 4.2; adding this data did not help this run. |
| GPT-2 1.5B, mixed answer/solution supervision, direct answer at test time | 6.9% | Table 2 and Section 4.3. |
| GPT-2 1.5B, final-answer-only supervision | 6.3% | Section 4.3; removing solution supervision loses 0.6 percentage points. |
| GPT-2 1.5B, generate a full solution before answering | 5.3% | Section 4.3; below direct-answer decoding. |
| BART-Large 0.4B, AMPS pretraining then MATH fine-tuning | 4.9% | Appendix A.5. |

The 0.1B-versus-13B comparison is the basis for the paper's **130-fold parameter-size** analogy. It shows the usefulness of targeted mathematical pretraining under the tested procedures; it does not isolate a universal exchange rate between data and parameters.

**Unresolved source discrepancy:** Table 2 gives the fine-tuned GPT-3 13B row an overall 5.6%, whereas Section 4.2 describes the corresponding no-AMPS comparison as 5.2%. The paper does not explain the difference. Both values are preserved here with their source locations rather than silently reconciled.

The improvement from 6.3% to 6.9% is about **9.5% relative**, consistent with the introduction's rounded claim of approximately 10% relative benefit from solution supervision. It is not a ten-point absolute gain.

Likewise, generating full solutions decreases accuracy by **1.6 percentage points**, from 6.9% to 5.3%, or about **23.2% relative**. This is a comparison of the paper's decoding settings, including their different beam widths, not an isolated proof that extra reasoning tokens are intrinsically harmful.

### Generated reasoning can be wrong even when the answer is right

![Original paper Figure 3: model-generated solutions and reference solutions, illustrating invalid reasoning despite a correct answer and a separate geometric failure.](_assets/benchmark_2021_math-problem-solving/generated-solutions-versus-validity.png)

*Source: Figure 3, cropped from page 7 of the versioned paper with its caption retained. The upper example reaches the reference answer through invalid reasoning. The lower example generates graphical content but misidentifies the geometry and computes an incorrect result.*

This distinction is central to the benchmark's interpretation. A final-answer checker can recognize successful outputs without telling us whether the emitted chain of reasoning is valid. An explanation can also be relevant-looking without containing a sound derivation.

The authors propose a snowballing-error explanation for poor self-generated scratch work: an early mistaken step becomes part of the context for later steps. That is a hypothesis supported by qualitative examples, not a measured decomposition of all errors.

### Oracle hints help, but do not solve the benchmark

![Original paper Figure 5: GPT-2 0.7B accuracy increases with the fraction of a reference worked solution supplied as a hint.](_assets/benchmark_2021_math-problem-solving/partial-solution-hints.svg)

*Source: Figure 5 and Section 4.3. Hint conditions are used during both fine-tuning and evaluation. "99%" means all reference reasoning before the final answer. The plot is reproduced rather than converted into a table of invented exact point values.*

GPT-2 0.7B reaches only **approximately 40%** even when supplied that nearly complete reference solution (Section 4.3). Some final answers require nontrivial extraction or completion from the preceding reasoning, although the paper acknowledges that many are immediate.

The important result is the gap between **using supplied correct reasoning** and **producing reliable reasoning**. These are different capabilities. Oracle-hint accuracy must not be reported as if it were the model's ordinary autonomous MATH accuracy.

### Difficulty and subject interact

![Original paper Figure 9: accuracy by difficulty for GPT-2 0.1B and 1.5B.](_assets/benchmark_2021_math-problem-solving/accuracy-by-difficulty.svg)

*Source: Appendix A.4, Figure 9. Both models do better on human-easier questions. Section 4.2 summarizes GPT-2 1.5B as around 15% on level 1 and around 4% on level 5; these are approximate values, not newly digitized measurements.*

The small overall score is not solely a consequence of the hardest AIME-style questions. Even the easiest difficulty group is challenging for the tested models.

![Original paper Figure 10: GPT-2 1.5B accuracy broken down jointly by subject and difficulty.](_assets/benchmark_2021_math-problem-solving/subject-difficulty-profile.svg)

*Source: Appendix A.4, Figure 10. The caption notes that geometry includes problems with Asymptote figures. Joint slices show that one overall difficulty trend can conceal substantial subject-specific differences.*

Appendix A.4 also reports that longer problem statements and longer reference solutions tend to be associated with lower accuracy (Figure 11). These are associations, not a controlled claim that adding irrelevant words causes a particular accuracy drop. Length filtering in an implementation can additionally alter which difficult items are actually evaluated.

### Confidence does not reliably identify correct answers

Section 4.2 defines confidence as the **average prediction probability of the tokens in the generated answer**. A direct formalization is

$$
C(g)=\frac{1}{m}\sum_{t=1}^{m}
 p_\theta(y_t\mid u,y_{<t}),
$$

where $u$ is the input context and $y_1,\ldots,y_m$ the generated answer tokens. This arithmetic mean is not the sequence probability, a length-normalized log probability, or a separately trained verifier score.

For a correct generated answer with confidence $C^+$ and an incorrect one with confidence $C^-$, AUROC can be understood as

$$
\operatorname{AUROC}
=P(C^+>C^-)+\tfrac12P(C^+=C^-).
$$

GPT-2 1.5B obtains **68.8% AUROC** for distinguishing correct from incorrect answers (Section 4.2). Chance ranking is 50%; perfect ranking is 100%. The paper also observes confidence values often near 100%, with substantial overlap between correct and incorrect answers.

AUROC measures ranking discrimination, not calibration. A system can rank two answers correctly while assigning both badly inflated probabilities. The study does not supply a complete calibration table or establish that a high-confidence output is safe to trust.

### Human comparison: useful context, very small study

Section 3.1 and Appendix A.6 use **20 randomly sampled test problems**, **one hour**, and **no calculator**, with six university students studying computer science:

| Participant description in Section 3.1 | Correct / 20 | Accuracy |
|---|---|---|
| Does not like mathematics | 8 | 40% |
| Ambivalent toward mathematics | 13 | 65% |
| Likes mathematics | 14 | 70% |
| Likes mathematics | 15 | 75% |
| Perfect AMC 10 score; attended USAMO several times | 18 | 90% |
| Three-time IMO gold medalist | 18 | 90% |

Four participants are paper authors, and the remaining two are friends or acquaintances (Appendix A.6). Participants volunteered after being offered remuneration.

These results establish a rough reference range for this small convenience sample. They are **not** a representative estimate of all students, all mathematicians, or a full-test expert score. The source's statement that expert performance could theoretically reach 100% with sufficient time is an expectation about solvable competition questions, not a measured result.

For scale, each question in that human study changes a participant's score by **5 percentage points**. On a complete 5,000-question model test, one question changes accuracy by **0.02 percentage points**. These are arithmetic consequences of the respective denominators, not additional paper measurements.

### Historical scaling claim and its scope

The introduction extrapolates a log-linear trend and states that around **$10^{35}$ parameters** would be needed to reach **40%** if that trend continued.

A generic log-linear extrapolation has the form

$$
A(P)=\alpha+\beta\log_{10}P,
\qquad
P_\star=10^{(A_\star-\alpha)/\beta},
$$

where $P$ is parameter count, $A(P)$ accuracy, $\alpha$ an intercept, $\beta$ the fitted gain per decade of parameters, and $A_\star$ a target accuracy.

When $\beta$ is small, projecting far beyond the observations produces an enormous $P_\star$. The paper does not provide enough fitting detail to reconstruct its exact exponent from Table 2's rounded entries alone. The value should therefore be quoted as its conditional historical extrapolation, not independently derived here or treated as a physical lower bound.

### Supplemental contrast with other reasoning tests

Appendix A.2 studies LogiQA with UnifiedQA models and shows a more favorable model-size trend than MATH. Its forecast about future performance is explicitly conditional on continuing those trends.

It also evaluates GPT-3 175B on regenerated C-Test pattern-completion examples with five demonstrations. Letter-sequence performance is described as poor; converting letters to numbers yields approximately **40% on the hardest complexity-13 items**, compared with approximately **20%** for humans cited from earlier work.

Those C-Test human scores are not measurements from the six-person MATH study, and neither the encoding effect nor that cross-study comparison establishes general human-level mathematical reasoning.

## Limitations & follow-ups

### What MATH measures, and what it does not

1. **Final-answer success is not proof validity.** The model can produce a correct box after invalid reasoning, as the paper explicitly illustrates. Proof checking and process evaluation require additional machinery.
2. **The grader is part of the experiment.** String normalization misses valid equivalences and can also erase meaningful distinctions. A modern symbolic grader may improve coverage but must be identified as a protocol change.
3. **Competition mathematics is a particular distribution.** English-language competition problems are not a complete evaluation of research mathematics, applied modeling, statistics practice, or general scientific reasoning.
4. **Diagram source code changes the task.** Asymptote input avoids image understanding; it does not establish visual mathematical reasoning.
5. **The human study is small and nonrepresentative.** It offers intuition about difficulty, not a statistically robust human leaderboard.
6. **Public sources create contamination risk.** The original problems are drawn from public competition material. For a later web-pretrained model, a held-out benchmark file does not itself establish that its contents were absent from pretraining. The paper does not provide a comprehensive contamination audit for arbitrary future models.
7. **Historical implementations are incomplete specifications.** Prompts, context limits, skipped items, stochastic sampling, the peeking branch, and disabled confidence code require explicit attention. The paper does not report multi-seed confidence intervals for Table 2.
8. **Scaling conclusions are conditional.** Neither the $10^{35}$ extrapolation nor the negative scratch-work result proves that other training data, optimization, prompting, or inference methods cannot substantially change performance.

The model comparisons also mix data access and adaptation protocols. A fine-tuned AMPS-trained GPT-2 model and an eight-shot GPT-3 API model are useful baselines, but their scores do not isolate architecture or parameter count while holding everything else constant.

### How later work relates

- **[GSM8K and trained verifiers](benchmark_2021_gsm8k.md)** study a different distribution of grade-school word problems and use learned verification to choose among generated solutions. This directly addresses the gap between generating candidates and identifying a reliable answer; its scores are not interchangeable with MATH scores.
- **[Chain-of-thought prompting](reasoning_2022_chain-of-thought.md)** shows that worked demonstrations can elicit useful intermediate reasoning under later model and prompting conditions. It should not be read as contradicting a universal law established here: the original MATH scratch-work result is specific to its tested models and decoding setup.
- **[Self-consistency](reasoning_2022_self-consistency.md)** aggregates answers across sampled reasoning paths. This differs from selecting a single beam-search response in the original experiments.
- **[DeepSeekMath / GRPO](alignment-rl_2024_deepseekmath-grpo.md)** combines targeted mathematical training and reinforcement learning, illustrating ways to change the training regime rather than extend a fixed 2021 scaling curve.
- **[MMLU](benchmark_2020_mmlu-multitask-understanding.md), [MMLU-Pro](benchmark_2024_mmlu-pro.md), and [GPQA](benchmark_2023_gpqa.md)** provide complementary broad-knowledge or expert-science evaluations. Their multiple-choice answers and selection protocols should not be conflated with generated mathematical expressions.

For new evaluations, retain the original split identity, pin dataset and grader versions, report sample count and skips, specify whether tools or oracle hints are allowed, and distinguish single-answer accuracy from sampling-and-selection metrics. A reduced or repackaged benchmark is not automatically equivalent to the original full test.

## Links

- **arXiv:** [abs, v2](https://arxiv.org/abs/2103.03874v2); [HTML, v2](https://arxiv.org/html/2103.03874v2); [PDF, v2](https://arxiv.org/pdf/2103.03874v2).
- **Code:** [official repository](https://github.com/hendrycks/math); [inspected snapshot](https://github.com/hendrycks/math/tree/985bdc1696e88e8643f081a0ff4719da39f2ae2a).
- **Evaluation details:** [answer normalizer](https://github.com/hendrycks/math/blob/985bdc1696e88e8643f081a0ff4719da39f2ae2a/modeling/math_equivalence.py); [normalizer tests](https://github.com/hendrycks/math/blob/985bdc1696e88e8643f081a0ff4719da39f2ae2a/modeling/math_equivalence_test.py); [answer extraction utilities](https://github.com/hendrycks/math/blob/985bdc1696e88e8643f081a0ff4719da39f2ae2a/modeling/dataset/util.py); [GPT-2 evaluator](https://github.com/hendrycks/math/blob/985bdc1696e88e8643f081a0ff4719da39f2ae2a/modeling/eval_math_gpt.py); [GPT-3 evaluator](https://github.com/hendrycks/math/blob/985bdc1696e88e8643f081a0ff4719da39f2ae2a/modeling/evaluate_gpt3.py).
- **Training implementation:** [MATH loader](https://github.com/hendrycks/math/blob/985bdc1696e88e8643f081a0ff4719da39f2ae2a/modeling/dataset/MATH.py); [training script](https://github.com/hendrycks/math/blob/985bdc1696e88e8643f081a0ff4719da39f2ae2a/modeling/tune_gpt.py); [Mathematica file-list documentation](https://github.com/hendrycks/math/blob/985bdc1696e88e8643f081a0ff4719da39f2ae2a/data_file_lists/README.md).
- **Hugging Face:** [MATH distribution linked by the official README](https://huggingface.co/datasets/qwedsacf/competition_math); check packaging and original split identity before using a mirror.
- **AMPS / project page:** [official README and AMPS download link](https://github.com/hendrycks/math#readme); [Khan exercise generators](https://github.com/Khan/khan-exercises).
- **Blog posts:** no separate author blog used as a source.
- **Talks / videos / venue:** [NeurIPS 2021 presentation page](https://neurips.cc/virtual/2021/poster/36901).
- **Papers-with-Code:** not used as a source.
- **Related / successor papers:** [GSM8K](benchmark_2021_gsm8k.md); [chain-of-thought](reasoning_2022_chain-of-thought.md); [self-consistency](reasoning_2022_self-consistency.md); [DeepSeekMath](alignment-rl_2024_deepseekmath-grpo.md); [MMLU](benchmark_2020_mmlu-multitask-understanding.md); [MMLU-Pro](benchmark_2024_mmlu-pro.md); [GPQA](benchmark_2023_gpqa.md).

**BibTeX:**

```bibtex
@inproceedings{hendrycks2021math,
  title = {Measuring Mathematical Problem Solving With the MATH Dataset},
  author = {Hendrycks, Dan and Burns, Collin and Kadavath, Saurav
    and Arora, Akul and Basart, Steven and Tang, Eric
    and Song, Dawn and Steinhardt, Jacob},
  booktitle = {Proceedings of the NeurIPS 2021 Track on Datasets and Benchmarks},
  year = {2021},
  eprint = {2103.03874},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2103.03874v2}
}
```
