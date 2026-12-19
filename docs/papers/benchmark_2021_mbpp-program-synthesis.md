# MBPP and program synthesis with large language models - Austin et al., 2021

> **Paper:** *Program Synthesis with Large Language Models*  
> **arXiv:** [2108.07732v1](https://arxiv.org/abs/2108.07732v1), 16 August 2021; latest listed version.  
> **Venue:** arXiv preprint. **Affiliation:** Google Research; Maxwell Nye was affiliated with MIT and did this work during a Google internship.  
> **Authors:** Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, and Charles Sutton. Austin and Odena contributed equally.

## TL;DR

This paper introduces **Mostly Basic Programming Problems (MBPP)** and **MathQA-Python**, and studies whether large, generally pretrained language models can synthesize small executable programs, revise them through human dialogue, and predict their execution results. Its largest model solves **59.6% of MBPP tasks using up to 80 sampled programs per task**, rather than getting 59.6% correct on the first attempt; task-specific fine-tuning generally adds about **10 percentage points** (abstract; Sections 3-4). Human feedback raises the dialogue experiment's average solve rate from **30% to over 65%** after four interventions, but execution prediction remains weak even when the model receives the reference source code (Section 5, Figure 13; Section 6, Table 5). A central reporting distinction is that **Table 6 assigns 83.8% to fine-tuned MathQA-DSL and 81.2% to fine-tuned MathQA-Python**, whereas the abstract attributes 83.8% to MathQA-Python.

## Problem & motivation

### From restricted synthesis languages to ordinary Python

Earlier program-synthesis systems often searched a restricted domain-specific language (DSL), a small library of primitives, or a tightly constrained program space. These restrictions make search and verification manageable but limit the programs a system can express. The question here is whether a language model trained largely on ordinary documents can instead generate general-purpose Python, including loops, conditionals, imports, and standard-library calls.

The paper separates several capabilities that are easy to conflate:

1. **Synthesis:** generate code from a description and input-output tests.
2. **Search through samples:** generate many candidates and use executable tests to find a passing one.
3. **Interactive repair:** use a human's natural-language correction to revise a candidate.
4. **Execution prediction:** predict what a specified program returns without actually running it.

A system can be useful at the second capability while remaining unreliable at the first and fourth. This is the paper's main interpretive tension: a collection of plausible programs plus a verifier can solve many tasks even if most individual completions are wrong and the model cannot consistently trace the programs it writes.

### Two deliberately different synthesis datasets

**MBPP** contains short tasks intended for entry-level Python programmers. Descriptions are relatively simple, but implementations can require control flow, collection manipulation, or library knowledge. The original dataset has **974 tasks**, with reference functions averaging **6.8 lines**, a median of **5**, and a maximum of **50** (Section 2.1).

**MathQA-Python** translates the annotated solution programs of [MathQA](https://aclanthology.org/N19-1245/) into Python. Its natural-language mathematical word problems are more complex, but their programs are mostly straight-line arithmetic. The filtered corpus contains **23,914 problems** (Section 2.2). Consequently, strong performance on this corpus need not imply strong general Python programming ability.

The study is not just the introduction of the benchmark now called MBPP. Its MathQA experiments, prompt and sampling ablations, edited-data analysis, human study, and execution experiments are all necessary to understand its conclusions.

## Key idea

### A language model proposes; tests select

Let $x_i$ be the prompt for task $i$, containing its description, supplied tests, and any few-shot demonstrations. A decoder-only language model defines a distribution over candidate programs $y=(y_1,\ldots,y_L)$:

$$
p_\theta(y\mid x_i)
=\prod_{t=1}^{L}p_\theta(y_t\mid x_i,y_{<t}),
$$

where $\theta$ denotes model parameters, $L$ is the candidate's token length, and $y_{<t}$ is its previously generated prefix. The model generates source text; an external interpreter and tests determine whether that text passes.

For MBPP, define a test-based verifier

$$
V_i(y)=
\mathbf{1}\{\text{candidate }y\text{ executes successfully and passes every evaluation assertion for task }i\}.
$$

This verifier does **not** prove the candidate satisfies the entire English specification. Missing edge cases, mistaken tests, or hard-coded answers can cause false acceptance.

With $n=80$ samples per task under the default synthesis protocol, the paper reports two different quantities:

$$
\operatorname{Solved@}n
=\frac{1}{N}\sum_{i=1}^{N}
\mathbf{1}\!\left\{\sum_{j=1}^{n}V_i(y_{ij})>0\right\},
$$

$$
\operatorname{SampleSuccess}
=\frac{1}{Nn}\sum_{i=1}^{N}\sum_{j=1}^{n}V_i(y_{ij}),
$$

where $N$ is the number of evaluation tasks and $y_{ij}$ is sample $j$ for task $i$. Percentages multiply these fractions by 100. The first is a **task-level best-of-budget solve rate**; the second measures how often an individual sampled candidate passes. These are formalizations of the paper's metrics, not names of new estimators introduced by the authors.

If a task has independent, identically distributed samples with per-sample passing probability $p_i$, its probability of being solved within the budget is

$$
\Pr(\text{task }i\text{ solved in }n\text{ draws})
=1-(1-p_i)^n.
$$

For illustration, not as a paper result, a task with $p_i=0.01$ has about a **55.25%** chance of at least one passing candidate after 80 draws. Sample search can therefore produce an impressive task-level score from a much weaker completion distribution.

This is related to the functional-correctness evaluation in [Codex/HumanEval](benchmark_2021_codex-humaneval.md), but the original MBPP paper directly observes whether any of its sampled programs succeeds. It does not introduce HumanEval's combinatorial estimator for pass@$k$. Also, one cannot reconstruct the dataset-level solved rate by substituting the mean sample success into the equation above: the individual $p_i$ values differ substantially across tasks.

## How it works

### 1. Build a prompt that specifies an executable interface

The official [MBPP README, pinned to the inspected release](https://github.com/google-research/google-research/blob/f46ca8374b4cddef97ca4208ad986049d74d296a/mbpp/README.md), gives this prompt format:

```text
You are an expert Python programmer, and here is your task: {prompt} Your code should pass these tests:

{tests}
[BEGIN]
{code}
[DONE]
```

In demonstrations, `{code}` is the example solution. For the target task, the model must complete the solution rather than receive the target reference code. The marker strings delimit a solution; the release does not establish that they were added as special vocabulary entries.

For the reported standard MBPP few-shot setup, the README identifies **three demonstration tasks, IDs 2, 3, and 4**. They come from the separate prompting pool, not the test or fine-tuning pools. Each demonstration includes the description, tests, and solution. The target prompt includes the target description and test assertions, which communicate the function name and expected input-output behavior.

**Visible tests are an intentional part of this original protocol.** These are not the same conditions as withholding all evaluation tests from the model. Later evaluations that change the prompt, hide tests, change the sanitized split, or use one generated program are different experiments.

The paper's prompt ablations require special care: its Table 1 calls its varying quantity "prompt examples," while the neighboring Section 4.2 discusses the number of test assertions. The exact reported values and the unresolved wording/count discrepancy are preserved below rather than silently converted into a different protocol.

### 2. Generate candidates autoregressively

The models are dense, causal, decoder-only Transformers. Attention over a concatenated prompt and generated prefix is causally masked: a position may use preceding tokens but not future completion tokens. There is no separate symbolic planner, program AST decoder, retrieval component, or learned verifier described as part of the synthesis pipeline.

For temperature $T>0$, the usual sampling distribution at a token position is

$$
q_{\theta,T}(v\mid h)
=\frac{\exp(z_v(h)/T)}
{\sum_{u\in\mathcal{V}}\exp(z_u(h)/T)},
$$

where $h$ is the current prefix, $z_v(h)$ is the model logit for token $v$, and $\mathcal{V}$ is the vocabulary. The default synthesis experiments use **$T=0.5$ and 80 samples per problem** (Section 3). The MathQA synthesis protocol is described there as analogous.

The sampling ablation compares temperatures **0.1, 0.5, 0.8, and 1.0**, as well as beam search (Section 4.6, Figure 9). Lower temperature is better when only a single candidate can be checked; more diverse sampling becomes advantageous with a larger budget. Thus the useful decoding policy depends on the number of available evaluations, not just model size.

### 3. Execute candidates and aggregate both metrics

For each MBPP candidate:

1. Recover its proposed solution from the completion.
2. Construct the appropriate task environment, including required setup or imports.
3. Execute the candidate and the evaluation assertions.
4. Mark it successful only if it finishes without disqualifying errors and passes all required assertions.
5. Accumulate both candidate-level successes and whether the task has at least one passing candidate.

These are the logical evaluation steps, not an assertion that the public MBPP directory contains a runnable reference evaluator. It does not: the inspected directory contains the README and two data files, not the authors' complete generation, execution, or training implementation.

For the original **500-task** test split, one standard 80-sample condition involves **40,000 candidate evaluations**; this is arithmetic from the protocol, not a separately reported compute measurement. A score of 59.6% on that split corresponds to **298 tasks** with at least one accepted candidate, not 298 correct first attempts.

**Execution safety:** generated programs are untrusted. A modern reproduction needs a genuinely isolated execution service with time, memory, process, filesystem, and network restrictions. The dataset itself is not a sandbox. The paper does not provide enough harness detail to reconstruct its timeout, dependency environment, output-extraction rules, or all handling of pathological programs exactly. Structural inspection of the released data does not require executing any of its programs.

### 4. Keep generation, verification, and repair separate

The following self-authored diagram reconstructs the study's main paths:

```mermaid
flowchart TD
    A[Pretrained causal Transformer] --> B{Adaptation condition}
    B --> C[Few-shot demonstrations]
    B --> D[Fine-tune on training tasks]
    C --> E[Target description and visible tests]
    D --> E
    E --> F[Sample candidate programs]
    F --> G[External interpreter and assertions]
    G --> H[Task solved by any candidate]
    G --> I[Fraction of passing candidates]
    G --> J{Human-dialogue condition}
    J --> K[Human gives one-sentence correction]
    K --> L[Append feedback to dialogue]
    L --> F
    A --> M[Execution prediction condition]
    M --> N[Code or description or examples]
    N --> O[Greedily predict held-out outputs]
    O --> P[Exact output-string evaluation]
```

The feedback loop is a separate experiment, not an automatic retry-and-repair algorithm used to obtain every main synthesis score. Similarly, the external interpreter in synthesis is not evidence that the language model can itself execute code mentally.

### 5. Turn synthesis into a human-model dialogue

Section 5 evaluates **50 tasks from the edited MBPP set**. The prompt presents collaboration examples as dialogue; the live interaction supplies a task description and example assertions, receives a proposed program, and then allows a human to provide concise corrective feedback.

![Original Figure 12: human-model collaboration flow, including a failed solution, a human correction, and a passing revision.](_assets/benchmark_2021_mbpp-program-synthesis/human-model-dialog-flow.png)

*Original Figure 12. The human identifies a concrete mismatch between the intended string transformation and the candidate's replacement operation. The model then writes a revised function. This is a method diagram: executable feedback establishes failure, but the useful semantic correction comes from a person.*

The intervention rules are important:

- A person can give at most **four hints**, following the initial automated attempt.
- Each hint is limited to **one natural-language sentence**. Python identifiers and expressions are allowed, but full statements and large code snippets are not; lengthy expressions are discouraged.
- Appendix A.2 says each user is assigned **12 problems**, and each problem is tackled by **two people**. The figure reports average solve rates, so its percentages should not be converted into a single integer count out of 50 without the aggregation details.
- Passing the tests at any point counts as success. The initial attempt and each subsequent response use a single sample for the dialogue curve; a separate baseline allows five noninteractive samples.

This is not a controlled claim that the system solves problems inaccessible to humans. It tests whether short human feedback can correct the model's mistakes or supply missing specifications, and whether this helps more than spending the same number of model calls on independent attempts.

### 6. Probe execution rather than source-code generation

Section 6 reverses the direction of the task. Instead of asking for code that produces certain outputs, it asks the model to predict the output of the **reference program** on held-out inputs.

The seven prompt conditions are the nonempty combinations of three information sources: reference **code**, natural-language **description**, and known input-output **examples**. Conditions without code are better described as behavioral induction than literal code execution, a distinction the paper explicitly acknowledges.

There are two held-out-output settings:

- **One held-out test:** configurations with examples receive the other **two** input-output examples.
- **Two held-out tests:** configurations with examples receive the remaining **one** example, and success requires **both** predicted outputs to be correct.

Appendix A.3 formats these as requests to fill output placeholders in test statements. The prompt introduces either the reference function or its name, adds the description and known examples when the condition calls for them, and then asks for the missing held-out outputs. The expected outputs being evaluated must not appear among the supplied examples.

Decoding is **greedy, $T=0$**, and the paper compares the generated output string with the result of actual execution (Sections 3 and 6.1). This is not the 80-candidate synthesis score, nor an execution-based tool call available to the model.

If $H_i$ is the set of held-out test inputs for task $i$, a formalization of this metric is

$$
\operatorname{ExecutionAccuracy}
=\frac{1}{N}\sum_{i=1}^{N}
\prod_{r\in H_i}
\mathbf{1}\{\widehat{o}_{ir}=o_{ir}\},
$$

where $\widehat{o}_{ir}$ is the predicted output string and $o_{ir}$ is the execution-derived expected string. The product captures the requirement that both outputs be correct in the two-test setting. A reduction in accuracy under the stricter setting is not solely an effect of prompt quality: it also changes the success criterion.

### 7. Translate mathematical programs, not just final answers

For MathQA, the original annotation is a sequence of DSL operations with references to input numbers and intermediate results. Conversion replaces those operations with corresponding Python expressions or statements while preserving the dependencies. The model must generate a program whose execution produces the mathematical answer, not merely choose a multiple-choice option.

For example, an arithmetic dataflow can be expressed generically as

$$
t_0=f_0(n_{a_0},n_{b_0}),\qquad
t_1=f_1(t_0,n_{a_1}),\qquad
a=f_2(t_1,n_{a_2}),
$$

where the $n_j$ are numbers extracted from the problem, the $f_j$ are arithmetic/DSL operations, the $t_j$ are intermediate values, and $a$ is the computed answer. Python generation spells out these computations in ordinary code; DSL generation emits the restricted operation sequence.

The [linked conversion notebook](https://github.com/google/trax/blob/b20e4921900c0142348089ad726a5791b22b5916/trax/examples/MathQA_Python_generation_notebook.ipynb) delegates dataset construction to Trax's `CreateMathQAInputs` with `python_code=True`, and exposes the text, Python code, DSL code, reasoning, answer, and generated task ID. Its export routine checks numerical agreement between Python and DSL execution using NumPy's approximate-equality assertion. It also stops its stream when a question repeats; that termination behavior is not a general near-duplicate audit.

The notebook is a useful implementation entry point, not the complete historical training/evaluation system. Its inspected snapshot should not be mistaken for proof that every current dependency reproduces the exact filtered paper split or its answer-comparison tolerance.

## Training / data

### Original MBPP collection

Internal crowdworkers with basic Python knowledge supplied a description, a self-contained reference function, and three tests for each task. Internet references were allowed. The authors checked reference code against the tests using **Python 3.6** (Section 2.1).

Appendix A.1 adds useful collection details. Workers were told to return results rather than print them, reimport libraries so each solution stands alone, avoid global state, and provide clear descriptions and descriptive function names. Testing edge cases was encouraged but **not required**. The latter helps explain why passing all three original tests can still miss a straightforward corner case.

A manually tagged sample of **100 tasks** has these overlapping categories (Section 2.1):

| Category | Share of tagged sample |
|---|---:|
| Mathematical | 58% |
| Lists | 43% |
| Strings | 19% |
| Integer sequences | 9% |
| Other data structures | 2% |

These percentages are **not a partition**: one task can have several tags.

The official ID-based split is:

| Role | Original task IDs | Original count | Sanitized release count |
|---|---|---:|---:|
| Prompting only | 1-10 | 10 | 7 |
| Test | 11-510 | 500 | 257 |
| Validation | 511-600 | 90 | 43 |
| Training | 601-974 | 374 | 120 |
| **Total** | 1-974 | **974** | **427** |

*Original split: Section 2.1 and the official README. Sanitized counts: structural inspection of the pinned released JSON, inheriting the same ID boundaries; these are not counts claimed in the 2021 paper.*

The original prompting pool has ten tasks, while the standard reported prompt uses only IDs **2, 3, and 4**. The inspected sanitized release retains prompting IDs **2, 3, 4, 6, 7, 8, and 9**.

### Edited questions and the current sanitized release are not identical quantities

The paper describes an edited subset of **426 tasks**, created by pruning and revising the original data (Section 2.1). Reviewers were instructed to remove ambiguous or unsuitable questions, eliminate implementation-specific requirements, normalize unusual interfaces, specify return values and ordering, fix incorrect tests, compare floats appropriately, and use set comparisons when order is irrelevant (Appendix A.1, Figure 20).

The public file called `sanitized-mbpp.json` contains **427 records** at the inspected MBPP-directory commit:

```text
f46ca8374b4cddef97ca4208ad986049d74d296a
```

This one-record difference is a **paper/release discrepancy**, not a reason to silently change either number. Also, 427 is the size of that entire released subset, not its test split; the inherited sanitized test split has 257 records.

The release's formats and fields matter for reproduction:

| File | Serialization | Fields |
|---|---|---|
| `mbpp.jsonl` | One JSON object per line | `text`, `code`, `task_id`, `test_setup_code`, `test_list`, `challenge_test_list` |
| `sanitized-mbpp.json` | A JSON array | `source_file`, `task_id`, `prompt`, `code`, `test_imports`, `test_list` |

The README's general JSONL description should not be applied blindly to the sanitized file. Likewise, a loader must handle `text` versus `prompt`, and setup code versus import lists, explicitly.

Structural inspection of the pinned data, without executing its programs, finds:

- All **974 original records** have exactly **three** standard tests. **Two** records have nonempty setup code.
- The sanitized release has **397 records with three tests**, **22 with four**, **4 with five**, **3 with six**, and **1 with seven**. An evaluator must not truncate these lists to three merely because the original collection requested three tests.
- **13 sanitized records** have nonempty import lists.
- The original `challenge_test_list` is nonempty for **11 tasks**, containing **16 tests** in total. These released fields should not be confused with the paper's separate **50-task adversarial-testing audit** in Section 4.4.

For paper-to-paper comparison, report the exact release, subset, prompt demonstrations, visible tests, evaluation tests, sample budget, and metric. Calling all of these conditions simply "MBPP accuracy" is not sufficient.

### MathQA-Python construction and split

The authors translate the MathQA reference DSL programs into Python and retain only problems whose code evaluates to the declared numeric answer. They report removing **45%** of problems during this filtering step, leaving the following counts (Section 2.2):

| Split | Problems |
|---|---:|
| Training | 19,209 |
| Validation | 2,822 |
| Test | 1,883 |
| **Total** | **23,914** |

Both Python and DSL targets are evaluated. Few-shot prompts contain **four solved examples** in the corresponding language (Section 2.2). Fine-tuning has substantially more supervision here than on MBPP, so a larger fine-tuning benefit does not isolate a language-format effect.

Filtering changes the evaluated population. The reported results describe the retained, executable subset, not the entire unfiltered MathQA corpus; the removed examples cannot simply be counted as solved or ignored when comparing a different dataset release.

### Pretraining and model scale

Section 3 studies models with non-embedding parameter counts spanning **244M, 422M, 1B, 4B, 8B, 68B, and 137B**. These are dense autoregressive models, not mixtures of experts.

The pretraining corpus contains **2.97 billion documents** and **2.81 trillion BPE tokens**, with a **32K-token vocabulary** constructed using SentencePiece. Its sources include web documents, dialogue, and Wikipedia. Websites containing code and text, such as tutorials and question-answer pages, contribute approximately **13.8 million documents** and **18.7 billion tokens** (Section 3).

This is **not code-free pretraining**. The distinction is that the authors did not separately add a source-code-file corpus, and do not report the large additional code-specific training stage used in the contemporaneous Codex work. The paper's claim of success without code-dataset fine-tuning must be read with this distinction intact.

For reference, the code-and-text website slice is about **0.67% of the stated corpus tokens** by simple division; that is not an estimate of all code tokens in pretraining, because the slice includes prose and code can occur elsewhere.

### Objectives and adaptation recipes

The standard autoregressive training objective can be written as

$$
\mathcal{L}_{\mathrm{LM}}(\theta)
=-\sum_{s\in\mathcal{D}}\sum_{t=1}^{|s|}
\log p_\theta(s_t\mid s_{<t}),
$$

where $\mathcal{D}$ is a tokenized training corpus and $s$ is one training sequence. Task fine-tuning applies the same next-token prediction principle to task-formatted examples. A conditional target-code formulation is

$$
\mathcal{L}_{\mathrm{synth}}(\theta)
=-\sum_{(x,y)\in\mathcal{D}_{\mathrm{train}}}
\sum_{t=1}^{|y|}
\log p_\theta(y_t\mid x,y_{<t}).
$$

Here $\mathcal{D}_{\mathrm{train}}$ contains training-task prompts and reference solutions. This equation explains the learning problem; the paper does not fully specify prompt-token loss masking or every implementation detail of its historical trainer.

| Experiment | Reported adaptation / decoding recipe |
|---|---|
| MBPP few-shot synthesis | Three solved demonstrations in the standard README setup; 80 samples per test task; temperature 0.5. |
| MBPP synthesis fine-tuning | 374 training tasks; 100 steps; learning rate $3\times10^{-5}$ for the largest model (Section 3). |
| MathQA synthesis | Four solved demonstrations for few-shot prompting; task-specific fine-tuning runs longer than MBPP, without a complete step schedule reported in Section 3; synthesis evaluation is described as analogous to MBPP. |
| Execution prediction | Greedy output prediction; seven information conditions and two held-out-test configurations (Section 6.1). |
| Execution fine-tuning | 100 steps; 8,192 tokens per batch; expanded examples from the same training/validation task split (Section 6.2). |

For execution fine-tuning, each training task contributes **14 examples**: seven information conditions times two held-out-test configurations. Thus the dataset has **$14\times374=5{,}236$ training examples** and **$14\times90=1{,}260$ validation examples** (Section 6.2). This expands the number of formatted examples, not the number of independent underlying programming tasks.

The report does not publish enough model architecture dimensions, optimizer/schedule details, checkpoint artifacts, and execution-harness configuration to reproduce the entire study from scratch exactly. The released benchmarks and conversion entry point are more reproducible than the original proprietary training run.

Section 9 reports pretraining energy use of **451 MWh** and emissions of **26 tCO2e**, with the additional fine-tuning cost characterized as small because the task datasets are small. These are the paper's estimates, not a full accounting of downstream repeated sampling.

## Results

### 1. MBPP scales, but the headline uses many attempts

| Experiment / comparison | Reported result | Interpretation and source |
|---|---|---|
| Largest-model few-shot MBPP | 59.6% of tasks solved | At least one successful program within the synthesis sample budget, not single-sample correctness (abstract; Sections 3-4). |
| Synthesis fine-tuning | About +10 percentage points across most sizes | An approximate trend, not one exact gain guaranteed for every size (abstract; Figure 3). |
| Combining prompt seeds | 59.6% to 66.4% solved | Union of solved tasks across prompts; this uses additional candidates and is not a fixed-budget improvement (Section 4.3). |
| Errors in the largest model | Over 63% of failures are failed assertions | Conditional on failure, not 63% of all generated samples (Section 4.1). |
| Very small models | Around 80% syntactically valid code | Syntax is much easier than semantic correctness; type/runtime errors remain important (Section 4.1). |

![Original Figure 3, left panel: MBPP task solve rate versus model size for few-shot and fine-tuned models.](_assets/benchmark_2021_mbpp-program-synthesis/mbpp-solve-rate-scaling.svg)

*Original Figure 3, left panel. The approximately log-linear trend describes the fraction of tasks solved by any candidate. The fine-tuning curve is above the few-shot curve over the tested range. The plot is evidence about this model family, dataset, and candidate budget, not a universal scaling law or a guarantee of continued gains at arbitrary scale.*

Figure 3's other panel reports the fraction of successful samples, which improves less smoothly with scale. Figure 4 sorts tasks by success frequency and shows that larger models both solve additional tasks and generate passing programs more reliably on easier ones. Many tasks nevertheless have only **one or two successful programs out of 80** (Sections 4.1 and 9).

The curves therefore distinguish **coverage** from **reliability**. A candidate distribution can gain coverage by occasionally finding a new solution without making its typical completion dependable.

### 2. Prompt count, prompt wording, and test visibility

The complete numerical contents of Table 1 are:

| Number of prompt examples, as labeled in Table 1 | Problems solved | Samples solving their task |
|---:|---:|---:|
| 0 | 43.2% | 10.23% |
| 1 | 55.2% | 15.30% |
| 2 | 59.0% | 15.14% |
| 3 | 58.4% | 16.77% |

*Source: Table 1, 137B model, few-shot evaluation. The caption says the zero-example row provides only the function name. It attributes the 59.0% versus 59.6% difference to small run-to-run variance.*

There is a reporting ambiguity worth preserving. Section 4.2 discusses supplying fewer **test assertions** and says that three assertions solve only **three additional problems** compared with one. Table 1 instead labels its varying quantity "prompt examples"; its one-versus-three rows differ by **3.2 percentage points**, or **16 of 500 tasks**, not three tasks. The text, caption, and numbers are insufficient to reconcile this exactly without the missing experimental implementation. They should not be rewritten into an unambiguous demonstration-count or assertion-count sweep.

The defensible qualitative conclusion is narrower: the authors find that supplying more tests is not the dominant source of their gains, while **which solved tasks appear in the few-shot prompt matters greatly** (Sections 4.2-4.3).

In the prompt-seed experiment, one prompt solves tasks that another misses even when its total score is lower. The paper lists **19 tasks** solved by seed 13 but not seed 14, and combining prompt coverage raises the headline **59.6% to 66.4%** (Section 4.3). That is useful evidence of complementary prompt-induced behavior, but the union is allowed more search than one prompt.

Qualitatively, poor prompts can induce references to irrelevant data structures or long repetitive completions. The authors discuss failures under a **512-token** context window that remain pronounced at **1,024 tokens**, and observe that compact examples using external libraries work better (Section 4.3). This observation is not a complete specification of every model's maximum context length.

### 3. Sampling matters more than a generic "decoding" label suggests

Figure 9 compares the number of tasks solved as the budget grows to **80 evaluations**, with temperatures **0.1, 0.5, 0.8, and 1.0**, and beam search (Section 4.6).

- Lower temperatures are preferable with a **single** allowed evaluation.
- Higher-temperature strategies begin to solve more tasks with a budget of roughly **10 samples**.
- Beam search performs worse than the tested sampling settings; the authors attribute this to repeated lines and looping outputs.

These are observations about the tested decoding settings. The paper does not show that every implementation of beam search must fail, or that higher temperature is always better regardless of budget.

Figure 10 compares functional success with BLEU against the reference solution and finds little correlation (Section 4.7). Equivalent programs can use different names or algorithms and have low token overlap; conversely, superficially similar programs can contain a decisive semantic bug. Executable functional tests are therefore a better match to the task, though still limited by their coverage.

### 4. Passing the supplied tests usually, but not always, generalizes

For **50 sampled test problems**, the authors add adversarial challenge tests. They find solutions for **33/50** problems using the normal tests and **29/50** when normal and challenge tests must both pass: **66% versus 58%** (Section 4.4).

The fraction of originally solved tasks lost under the challenge suite is

$$
\frac{33-29}{33}
=\frac{66-58}{66}
\approx 12.12\%.
$$

Equivalently, **29/33, about 87.88%**, remain solved in this small audit. This is a task-level audit of apparent solutions, not proof that 87.88% of every accepted program on all MBPP tasks is semantically correct. Selection of the audit tasks, the adversarial tests, and finite sampling all limit that extrapolation.

One failure is a function intended to remove only the first and last occurrence of a character. The ordinary tests never include more than two occurrences, so removing **all** occurrences passes them. A challenge input with more repetitions exposes the mismatch (Figure 7).

Another example hard-codes an observed positive case rather than implementing a general numerical predicate (Section 4.5, Figure 8). Such behavior is reported as occasional, not the dominant source of successful scores. It is still enough to show why visible tests cannot serve as a complete semantic specification.

### 5. Editing task specifications changes scores substantially

Table 2 compares **100 matched tasks**, each evaluated in its original and edited form using few-shot prompting:

| Model size | Dataset version | Problems solved | Samples solving their task |
|---|---|---:|---:|
| 8B | Original | 35% | 4.46% |
| 8B | Edited | 45% | 7.36% |
| 68B | Original | 48% | 8.02% |
| 68B | Edited | 61% | 12.95% |
| 137B | Original | 63% | 20.78% |
| 137B | Edited | 79% | 31.85% |

*Source: Table 2. These are not a comparison of the full 500-task original test split with the entire edited subset.*

For the 137B model, the matched-task gain is **16 percentage points**, while sample success rises by **11.07 percentage points**. Cleaner specifications and tests can therefore change measured performance substantially without changing the model.

Within those 100 tasks, **56%** have edited text, **30%** have edited tests, and **71%** have at least one of the two edited (Section 4.9). These are properties of the paper's comparison sample, not the entire current sanitized release.

The complete Table 3 gives the disagreement statistics:

| Model size | Problems solved in exactly one version | Of those, solved in edited version | Of those, no text/test edits |
|---|---:|---:|---:|
| 8B | 16% | 81% | 31% |
| 68B | 19% | 84% | 16% |
| 137B | 16% | 100% | 12% |

*Source: Table 3. The second and third percentage columns condition on the disagreement set for that model, not on all 100 tasks. Reported percentages are rounded.*

The authors inspect **38 tasks** that disagree for at least one tested model: **15** have text-only edits, **7** test-only edits, **7** both, and **9** neither (Section 4.9). The unchanged cases are important evidence of stochastic variation; not every change in outcome can be causally assigned to an edit.

Common helpful edits supply missing operations, clarify return types and ordering, remove unnecessary implementation requirements, use conventional function interfaces, and fix fragile float or collection comparisons. The broader lesson is that data quality and specification precision are part of evaluation, not cosmetic preprocessing.

### 6. Error modes and overlap analysis

Section 4.10 and Table 4 identify several recurring patterns:

- **Compositional requirements:** a task may require enumerating substrings, counting two kinds of symbols, taking a difference, and finding a maximum. The model often solves only one subproblem. Easy tasks are more often atomic operations.
- **A more common neighboring problem:** small wording differences can require a different algorithm, but the model emits the familiar version. For example, selecting the largest element is not the same task as arranging digits into the largest number.
- **Specialized mathematical knowledge:** uncommon sequences or formulas can be more difficult than ordinary collection manipulation.
- **Incomplete or mis-scoped solutions:** a candidate can be a skeleton, omit imports, misuse variables, or apply a transformation to each element when the request concerns the container itself.

The pretraining-overlap study searches English, non-dialogue pretraining documents for matching reference-code lines. It strips boundary whitespace and ignores lines appearing more than twice in MBPP, reducing matches from ubiquitous syntax (Section 4.8, Figure 11).

Only **32/974 tasks, reported as 3.3%**, have more than half of their lines matched in one pretraining document; **91.5%** have only one or two overlapping lines (Section 4.8). This supports a limited claim about literal overlap under that procedure. It does not rule out paraphrased solutions, semantically equivalent code, different identifiers, overlap in excluded sources, or familiarity with common task templates.

### 7. Human feedback improves synthesis beyond independent retries

| Dialogue condition | Reported average solved rate | Source |
|---|---:|---|
| Initial response, no human correction | 30% | Section 5.1; Figure 13 |
| After one human correction | 55% | Section 5.1 |
| After up to four corrections | Over 65% | Section 5.1; Figure 13 |
| Additional coverage attributed to human assistance | 10 problems otherwise unsolved by the model in the reported comparison | Section 5.1 |

![Original Figure 13: cumulative average task solve rate as the number of human interventions increases, compared with one-call and five-call noninteractive baselines.](_assets/benchmark_2021_mbpp-program-synthesis/human-feedback-results.svg)

*Original Figure 13. The gain is not just a larger sampling budget: the authors include a five-sample, no-human baseline, and report that one correction already outperforms it. This is a preliminary small-task study, not a calibrated estimate of productivity gains for professional software engineering.*

Moving from 30% solved to 65% solved changes the error rate from 70% to 35%:

$$
\text{relative error reduction}
=\frac{0.70-0.35}{0.70}=0.50.
$$

The figure and main text say **over** 65%; the abstract's "halves the error rate" is an approximate summary, not a claim that the solve rate merely doubles or rises by 50 percentage points.

Qualitative analysis in Section 5.2 shows that humans often:

- infer an underspecified requirement from the tests and explain it;
- point out missing imports, undefined variables, or a reversed Boolean;
- correct an off-by-one or ordering mistake without writing the full function.

However, the model can lose track of earlier versions, struggle to restore a previous solution, or make regressions during a longer conversation. Appendix A.4 provides further interactions illustrating local loop-bound repairs. These are demonstrations of useful feedback sensitivity, not evidence that dialogue guarantees monotonic correctness.

### 8. Predicting execution remains weak

The full Table 5 is reproduced numerically below. Each result is for the **137B model**; the columns differ in both supplied examples and the number of held-out outputs that must be correct.

| Information supplied | One held-out output, few-shot | One held-out output, fine-tuned | Two held-out outputs, few-shot | Two held-out outputs, fine-tuned |
|---|---:|---:|---:|---:|
| Code | 16.4% | 20.8% | 8.6% | 9.0% |
| Code + description + examples | 24.6% | 23.2% | 9.8% | 8.4% |
| Code + description | 15.6% | 20.6% | 9.0% | 8.2% |
| Code + examples | 28.8% | 27.4% | 11.6% | 12.0% |
| Description + examples | 28.6% | 28.2% | 12.8% | 13.0% |
| Description | 17.6% | 18.8% | 8.4% | 8.6% |
| Examples | 27.2% | 26.2% | 10.2% | 13.0% |

*Source: Table 5. When supplied, examples number two in the one-held-out setting and one in the two-held-out setting. These percentages are exact-match greedy output-prediction accuracies, not synthesis best-of-80 scores.*

Several distinctions matter:

1. **Code alone is weak:** 16.4% few-shot accuracy on one held-out output, rising to 20.8% after execution fine-tuning.
2. **Examples help more than source alone:** code plus examples reaches 28.8%, and description plus examples 28.6%, in the one-output few-shot setting.
3. **Source is not consistently additive:** including every information source does not yield the best score.
4. **The stricter two-output criterion is much harder:** even the best table entries reach only 13.0%.
5. **Fine-tuning does not uniformly help:** gains depend on the prompt and evaluation condition, and several entries decline.

The paper's narrative says description plus examples is the best one-output few-shot condition, but Table 5 puts **code plus examples at 28.8%**, slightly above **28.6%**. Likewise, the prose characterization of fine-tuning improvements should not override the individual table entries: description alone also improves from 17.6% to 18.8%, even though the discussion emphasizes code-containing prompts without examples.

This is evidence that the tested models do not consistently recover execution semantics from source text under these prompts. It is not a proof that their representations contain no semantic information, nor that exact string prediction is the only meaningful execution probe.

### 9. Execution training transfers only modestly to synthesis

![Original Figure 15, 137B panel: synthesis success frequencies after no task fine-tuning, synthesis fine-tuning, or execution fine-tuning.](_assets/benchmark_2021_mbpp-program-synthesis/execution-to-synthesis-transfer.svg)

*Original Figure 15, 137B panel. The y-axis measures the fraction of samples passing for a task; the x-axis orders tasks by performance. The plotted comparison asks whether training on predicted execution outcomes transfers back to code generation.*

Section 6.3 reports that execution fine-tuning does not improve the **8B** model's synthesis beyond its few-shot behavior. At **137B**, it improves the fraction of passing samples by about **2.3 percentage points** and task coverage by **3.6 percentage points**, compared with **synthesis fine-tuning**. The comparator is important: these are not described as gains over a different architecture or a newly expanded synthesis training set.

The authors interpret this as possible size-dependent transfer from execution supervision. The effect is modest and the execution task remains weak, so it does not establish that the models have learned a reliable interpreter.

### 10. MathQA strongly benefits from supervised adaptation

The complete Table 6 reports the percentage of test tasks solved by **any sampled program**, under Section 3's synthesis evaluation:

| Model size | MathQA-DSL few-shot | MathQA-DSL fine-tuned | MathQA-Python few-shot | MathQA-Python fine-tuned |
|---|---:|---:|---:|---:|
| 8B | 16.5% | 79.0% | 12.5% | 74.7% |
| 68B | 16.8% | 82.8% | 22.3% | 79.5% |
| 137B | 16.7% | 83.8% | 33.4% | 81.2% |

*Source: Table 6, using the filtered MathQA data; Section 3 describes the MathQA synthesis protocol as analogous to the 80-sample, temperature-0.5 MBPP protocol. These are not single-greedy-program accuracies.*

For the 137B model, Python's few-shot advantage over DSL is **16.7 percentage points**; after fine-tuning, DSL is **2.6 points** ahead. The pattern is consistent with familiarity helping few-shot transfer and a sufficiently large labeled dataset overcoming unfamiliar target syntax.

The 8B few-shot entries are a useful exception to the paper's broad narrative that Python is better in few-shot mode: its DSL score is **16.5%**, above its Python score of **12.5%**. Do not turn the larger-model trend into a statement that every row improves with Python.

**Abstract/table discrepancy:** the abstract attributes **83.8%** to MathQA-Python, but both Section 7's detailed discussion and Table 6 assign that value to **MathQA-DSL**. The Python value in Table 6 is **81.2%**. This recap uses the table's language-specific values rather than silently transferring the maximum to Python.

Figure 18 shows that fine-tuning increases both task coverage and the frequency of passing samples on solved tasks. Many few-shot tasks have only a small fraction of successful candidates, again illustrating why any-sample scores and completion reliability are different.

### 11. Hints and explanations are suggestive, not a measured general capability

The authors also examine isolated MathQA-style interactions. In one example, a short mathematical hint increases the successful-sample fraction from **less than 10% to 40%** (Section 7, Figure 17). Generated line-by-line explanations can be useful but also contain incorrect intermediate interpretations.

Figure 16 gives another warning: a model can generate a correct arithmetic program and then produce an inconsistent natural-language explanation of it. The paper explicitly presents these as preliminary qualitative observations, not a systematic evaluation of explanation faithfulness or a general hint-improvement benchmark.

## Limitations & follow-ups

### What the evidence does and does not establish

**Short functions are not software projects.** The tasks omit much of real development: multi-file context, changing requirements, long-term state, dependency management, integration behavior, maintenance, and code review. The paper explicitly notes that its easiest solved programs are among its shortest and simplest (Section 9).

**Best-of-80 includes substantial external search.** Tests and repeated sampling are essential to the headline. A benchmark score is not a guarantee of correctness when tests are absent or a human accepts the first answer. Prompt ensembling expands search further and should be compared at matched budgets.

**A test pass is not a proof.** The adversarial-test audit, rare hard-coding, original ambiguities, and improvement after editing all show that the evaluation oracle is imperfect. Test visibility makes this distinction especially important.

**Prompt and dataset details are part of the result.** The original 974-task corpus, the paper's 426-task edited subset, the 427-record released sanitized file, the 100-task matched comparison, and the 50-task human study are distinct populations. None can be substituted for another when quoting scores.

**Contamination checks are necessarily partial.** Line matching after whitespace normalization detects only one kind of overlap. It cannot certify that task ideas or transformed implementations were unseen.

**Execution accuracy is a bounded diagnostic.** Poor output prediction weakens a strong claim of reliable program understanding, but a small prompt suite with exact-string scoring cannot exhaustively characterize internal semantic representations. Conditions without source code are induction tasks rather than direct execution tests.

**The human study is preliminary.** It uses a small edited-task sample and constrained hints, not a comprehensive user study of programming productivity or novice learning. It does not quantify the full human time cost, and its averaged interaction scores are not interchangeable with 500-task synthesis coverage.

**Historical reproducibility is incomplete.** Public data and a conversion notebook do not supply the original model weights, complete training recipe, or execution harness. Some caption/text/table discrepancies remain unresolved in v1. A faithful recap preserves these uncertainties instead of inventing missing hyperparameters or correcting the source without notice.

**Safety is outside a test score.** Section 9 notes that the models were not treated for safety and may exhibit biases, expose training information, or create risks when users over-rely on generated code. Interactive use needs separate analysis. Executing code, protecting private context, and reviewing the resulting software require safeguards beyond benchmark correctness.

### Connections and subsequent evaluation directions

- **[Codex/HumanEval](benchmark_2021_codex-humaneval.md)** provides the contemporaneous complementary study of code-specialized language models and a widely used estimator for functional pass@$k$. Its dataset, prompt conditions, training mix, and evaluation budget differ from original MBPP; headline percentages are not directly comparable.
- **[MATH](benchmark_2021_math-problem-solving.md)** and **[GSM8K](benchmark_2021_gsm8k.md)** examine mathematical reasoning with different targets and verification assumptions. MathQA-Python instead uses executable arithmetic programs over a filtered dataset.
- **[Chain-of-thought prompting](reasoning_2022_chain-of-thought.md)** and **[self-consistency](reasoning_2022_self-consistency.md)** later investigate intermediate reasoning and repeated sampling. MBPP's external test-based selection is not the same procedure as voting over sampled final answers.
- **[EvalPlus](https://arxiv.org/abs/2305.01210)** develops more extensive test-based evaluation for generated programs; its stronger-test motivation connects directly to the weak-test failures demonstrated here. Exact benchmark/version details remain necessary when using expanded test suites.
- **[LiveCodeBench](https://arxiv.org/abs/2403.07974)** and **[BigCodeBench](https://arxiv.org/abs/2406.15877)** later broaden code evaluation through different task and evaluation designs. They are follow-up directions, not alternate names for the original MBPP protocol.

## Links

- **arXiv:** [abstract, v1](https://arxiv.org/abs/2108.07732v1) | [HTML, v1](https://arxiv.org/html/2108.07732v1) | [PDF, v1](https://arxiv.org/pdf/2108.07732v1).
- **Code / data:** [official MBPP directory](https://github.com/google-research/google-research/tree/master/mbpp) | [inspected pinned directory](https://github.com/google-research/google-research/tree/f46ca8374b4cddef97ca4208ad986049d74d296a/mbpp) | [original JSONL](https://github.com/google-research/google-research/blob/f46ca8374b4cddef97ca4208ad986049d74d296a/mbpp/mbpp.jsonl) | [sanitized JSON](https://github.com/google-research/google-research/blob/f46ca8374b4cddef97ca4208ad986049d74d296a/mbpp/sanitized-mbpp.json).
- **MathQA conversion:** [official linked Trax notebook](https://github.com/google/trax/blob/master/trax/examples/MathQA_Python_generation_notebook.ipynb) | [inspected pinned notebook](https://github.com/google/trax/blob/b20e4921900c0142348089ad726a5791b22b5916/trax/examples/MathQA_Python_generation_notebook.ipynb).
- **Hugging Face:** [MBPP dataset packaging](https://huggingface.co/datasets/google-research-datasets/mbpp); use its configuration and split documentation rather than assuming every packaging choice reproduces the paper.
- **Project page:** the official dataset repository above; no separate project page used here.
- **Blog posts:** no additional source used.
- **Talks / videos:** no additional source used.
- **OpenReview / venue page:** no separate venue publication verified; this recap covers the arXiv report.
- **Papers-with-Code:** not used as a source.
- **Related / successor papers:** [original MathQA](https://aclanthology.org/N19-1245/); [Codex/HumanEval](benchmark_2021_codex-humaneval.md); [MATH](benchmark_2021_math-problem-solving.md); [GSM8K](benchmark_2021_gsm8k.md); [chain-of-thought](reasoning_2022_chain-of-thought.md); [self-consistency](reasoning_2022_self-consistency.md); [EvalPlus](https://arxiv.org/abs/2305.01210); [LiveCodeBench](https://arxiv.org/abs/2403.07974); [BigCodeBench](https://arxiv.org/abs/2406.15877).
- **BibTeX:**

```bibtex
@misc{austin2021programsynthesislargelanguage,
  title={Program Synthesis with Large Language Models},
  author={Jacob Austin and Augustus Odena and Maxwell Nye and Maarten Bosma
    and Henryk Michalewski and David Dohan and Ellen Jiang and Carrie Cai
    and Michael Terry and Quoc Le and Charles Sutton},
  year={2021},
  eprint={2108.07732},
  archivePrefix={arXiv},
  primaryClass={cs.PL},
  url={https://arxiv.org/abs/2108.07732}
}
```
