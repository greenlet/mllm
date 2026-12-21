# BigCodeBench - Zhuo et al., 2024

> **Paper:** *BigCodeBench: Benchmarking Code Generation with Diverse Function Calls and Complex Instructions*  
> **arXiv:** [2406.15877v5](https://arxiv.org/abs/2406.15877v5), revised **13 November 2026**; first posted **22 June 2024**. This recap uses the latest listed version, while retaining 2024 as the original publication year.  
> **Venue:** ICLR 2025, oral.  
> **Affiliations:** a BigCode community collaboration, led by contributors affiliated with Monash University, CSIRO's Data61, and Singapore Management University, with contributors from universities, research organizations, and industry.  
> **Authors:** Terry Yue Zhuo, Minh Chien Vu, Jenny Chim, Han Hu, Wenhao Yu, Ratnadira Widyasari, Imam Nur Bani Yusuf, Haolan Zhan, Junda He, Indraneil Paul, Simon Brunner, Chen Gong, Thong Hoang, Armel Zebaze, Xiaoheng Hong, Wen-Ding Li, Jean Kaddour, Ming Xu, Zhihan Zhang, Prateek Yadav, Naman Jain, Alex Gu, Zhoujun Cheng, Jiawei Liu, Qian Liu, Zijian Wang, Binyuan Hui, Niklas Muennighoff, David Lo, Daniel Fried, Xiaoning Du, Harm de Vries, and Leandro von Werra.

## TL;DR

BigCodeBench evaluates whether a model can implement realistic **function-level Python tasks that compose multiple library APIs and satisfy detailed behavioral instructions**, rather than merely solve a small isolated algorithm. It contains **1,140 tasks**, **139 libraries**, **723 distinct function calls**, and **seven overlapping domains**, with an average of **5.6 tests** and **99% reference-solution branch coverage** (Sections 1-3, Table 1). The same tasks have a detailed-docstring **Complete** prompt and a shorter natural-language **Instruct** prompt; the historical GPT-4o-2024-05-13 results are **60.2% original / 61.1% setup-calibrated** on Complete and **49.9% / 51.1%** on Instruct (Tables 6-7), while the reported **97% human result is 32 successes on only 33 sampled tasks** (Section 2.3). The paper also introduces a **148-task Hard subset** and later studies casual rephrasings, but neither should be confused with the Full benchmark or a current-model leaderboard.

## Problem & motivation

### From isolated algorithms to library-mediated task automation

[HumanEval](benchmark_2021_codex-humaneval.md) and [MBPP](benchmark_2021_mbpp-program-synthesis.md) made executable functional correctness a practical way to evaluate generated code. Many of their tasks, however, are short and largely self-contained. They do not frequently require composing data-processing libraries, filesystem operations, network clients, plotting objects, cryptographic routines, or time-handling APIs.

Realistic automation often requires several of these capabilities at once. The challenge is not just knowing one API signature: a model must combine calls in the correct order, move data between incompatible representations, preserve return types, respect error behavior, and handle environmental setup.

BigCodeBench treats **library calls inside generated Python as tools**. This is not a benchmark in which a model directly sends structured tool messages to an assistant runtime. The model writes a program, and that program calls the libraries when executed. Correctness concerns the resulting behavior.

### Complex specifications are another source of difficulty

A useful implementation may need to satisfy several simultaneous requirements: how arguments are interpreted, how output objects are structured, what exceptions propagate, how a plot is labeled, and what happens on a failed connection. Omitting one requirement can invalidate an otherwise plausible solution.

The authors therefore use detailed PEP-257-style docstrings, but also ask whether models can solve the same task from a shorter, more conversational instruction. The two prompt variants expose sensitivity to specification format and verbosity, not merely to algorithmic difficulty.

### Why not extract ordinary repository functions?

Repository functions often depend on other files, custom modules, hidden configuration, or application state. Extracting them into independent executable tasks can destroy the context needed for a faithful solution.

The authors instead synthesize tasks from API-use intent seeds, then use extensive human-supervised refactoring and testing. This trades authentic repository context for controllable, self-contained tasks. It is a deliberate compromise: BigCodeBench is closer to practical automation than many isolated puzzles, but it is still not repository-level software engineering.

## Key idea

### A behaviorally specified task, not one mandatory reference implementation

Represent task $i$ as

$$
b_i=(P_i^{C},P_i^{I},H_i,S_i,T_i,e_i,L_i),
$$

where $P_i^{C}$ is its Complete prompt, $P_i^{I}$ its Instruct prompt, $H_i$ its code setup/interface prefix, $S_i$ its canonical solution body, $T_i$ its unit-test suite, $e_i$ its entry point, and $L_i$ its library metadata. This is an explanatory formalization of the released task structure, not a new learned model.

The model generates a program $y$ from one prompt. Let

$$
V_i(y)=\mathbf{1}\{\text{program }y\text{ completes evaluation and passes all tests in }T_i\}.
$$

Tests exercise behavior rather than require literal equality with $S_i$. A different algorithm or combination of APIs can pass if it satisfies the tested contract. However, API and module choices can affect mocked interactions, output-object types, and other observable behavior; the benchmark is not completely implementation-agnostic.

### Complete and Instruct are paired prompt conditions

**Complete** provides a structured code prefix with imports, global constants where needed, a function signature, and a detailed docstring. The docstring can specify behavior, arguments, returns, exceptions, required modules, notes, and interactive examples. The generated output must supply the implementation.

**Instruct** transforms the same task into shorter natural language plus a code/interface prefix. It removes nonessential details such as interactive examples, while attempting to retain the information necessary for a correct implementation.

Thus the two variants share the task and tests. They are not separate training and test splits, nor two unrelated sets of 1,140 problems. Performance differences measure the effect of changed instructions and output conventions on a fixed underlying collection.

### Pass@k, greedy scores, and random sampling

For task $i$, generate $n_i$ candidates, of which $c_i$ pass. The benchmark adopts the HumanEval estimator:

$$
\widehat{\operatorname{pass@}k}_i
=1-\frac{\binom{n_i-c_i}{k}}{\binom{n_i}{k}},
\qquad 1\le k\le n_i.
$$

Here $k$ is the number of attempts whose chance of including a correct candidate is estimated. The dataset score is

$$
\widehat{\operatorname{Pass@}k}
=\frac{100}{N}\sum_{i=1}^{N}
\widehat{\operatorname{pass@}k}_i,
$$

where $N$ is the number of tasks in Full or Hard.

The **main experiments use one greedy, zero-shot generation per task** (Section 4). With $n_i=1$, pass@1 is simply the fraction of tasks solved by that single generation. This is different from [LiveCodeBench](benchmark_2024_livecodebench.md)'s historical estimate from ten sampled outputs.

The supplementary random-sampling condition uses **five samples**, temperature **0.8**, and top-$p$ **0.95**, and reports pass@1 and pass@5 (Section 4; Appendix L). With $n_i=k=5$, pass@5 reduces to whether any of the five candidates passes:

$$
\widehat{\operatorname{pass@}5}_i
=\mathbf{1}\{c_i>0\}.
$$

The estimator being unbiased does not remove finite-sample variance. Five candidates are a small budget, and a random-sampling pass@1 score is not the same experiment as greedy pass@1.

### Setup calibration is not probability calibration

Some instruction-tuned models reproduce the function but omit imports or global constants that were supplied in the prompt. The paper reports both **original** and **calibrated** scores, where calibration restores missing setup before testing (Section 4.1).

Formally, if $K_i(y)$ denotes the setup-restoration transformation,

$$
V_i^{\mathrm{cal}}(y)=V_i(K_i(y)).
$$

This calibration does **not** mean adjusting confidence estimates, calibrating probabilities, or repairing the function's algorithm. It changes the executable candidate by adding task-provided context.

It must still be reported separately. A setup-calibrated result answers whether the generated implementation works with restored context, while the original result also measures whether the model returns sufficiently self-contained code. Setup insertion can interact with scope and name shadowing, so it need not improve every candidate or every aggregate score.

## How it works

### 1. Synthesize a large initial task pool

Section 2.1 uses **ODEX intent/code-skeleton examples**, originally derived from Stack Overflow, as task seeds. GPT-4-0613 receives **two human-crafted demonstrations** and is asked to enrich the intent into a self-contained task using diverse libraries.

Postprocessing obfuscates semantically meaningful entry-point names and perturbs natural-language descriptions through NL-Augmenter's back-translation approach. An AST parser validates the resulting programs' structure. This yields **4,718 function-level samples** (Section 2.1).

Obfuscation and paraphrasing are attempts to reduce model-source bias and superficial matching. They do not prove the generated tasks are independent of the synthesizer's preferences or its training data.

![Original Figure 2: task synthesis, human-guided program/test refinement, and independent human curation.](_assets/benchmark_2024_bigcodebench/annotation_pipeline.png)

*Original Figure 2. GPT-4 expands seed intents, but humans guide execution-based refinement and subsequently inspect the tasks and tests. GPT-3.5-Turbo is used in a dry run to reveal unclear specifications. The benchmark is neither entirely human-written nor an unverified collection of model-generated tests.*

### 2. Refactor programs and generate tests with human supervision

The authors use GPT-4's web Code Interpreter, backed by a Linux Python environment. **Thirteen annotators** each receive **100 randomly selected tasks**, with topic preferences used to guide assignment. A taxonomy of **ten data types/task scenarios** helps organize the work (Section 2.2).

Appendix J.2.1's classification prompt lists ten data-type labels: SQL, CSV, DataFrames, Time, JSON, XML, HTML, Image, Text, and Built-in Data Structure. It also lists six scenario labels: Analysis, Networking, Processing, Visualization, File Storage, and Encryption. Annotators can assign multiple labels; this is a guidance taxonomy, not the seven-domain statistical partition used elsewhere.

The refinement process is:

1. Remove unused libraries and add missing imports.
2. Rewrite docstrings into a consistent PEP-257-style structure.
3. Align the implementation with the specified behavior.
4. Build and execute unit tests, including setup and mocking when needed.
5. Refine the function and tests using execution feedback.
6. Export the corrected program and tests.

Humans intervene when the model misunderstands the task, creates invalid mocks, or gets stuck debugging. The paper identifies two particularly important weaknesses: unreliable mock-based test construction and repeated unsuccessful runtime repair. Exporting long files can also omit content.

After rejecting invalid or incomplete artifacts, the process retains **1,223 refactored tasks with tests** (Section 2.2). The final **1,140** are obtained only after further curation, not by automatically accepting every program that passes its own generated tests.

### 3. Conduct independent human curation

Section 2.3 has three stages:

**Examination.** Annotators check that tasks use at least two libraries, imports are natural and actually used, the docstring agrees with implementation and tests, and required modules match the setup. Tests use `unittest`, remain compatible with pytest workflows, and should be deterministic.

**Pre-evaluation.** GPT-3.5-Turbo-1106 produces solutions from the examined prompts. Failures help annotators identify missing specification details. They may clarify the prompt but avoid turning it into a step-by-step implementation recipe.

**Cross-checking.** Seven additional annotators refine tasks produced by others. They inspect descriptions, parameters, expected returns, exceptions, required modules, examples, and tests. Static analysis removes unused imports; doctest checks interactive examples except those needing system/network access. Automated container workflows check the finalized reference implementations against the tests.

The full process involves **20 annotators**, **75% with more than five years of Python experience**, and approximately **one year** of work (Section 2; Appendix B).

The small human audit assigns **33 finalized prompts** to **11 annotators**, with the lead annotator excluded, and finds **32/33** solutions pass (Section 2.3). This is the basis of the **97%** headline, not a full-dataset human pass rate or a controlled human/model study on all tasks.

### 4. Build the shorter instruction variant

Section 2.4 applies predefined parsing/transformation rules to Complete docstrings. Essential behavior and the interface are retained; redundant structure and detailed interactive examples are omitted.

Five authors not involved in the earlier stages inspect sampled transformed prompts and canonical solutions and agree on their alignment.

The released `doc_struct` field contains:

```text
description, notes, params, returns, reqs, raises, examples
```

This provides a useful representation of the original structured specification. It is not a guarantee that every retained or omitted piece has identical practical importance for every model.

### 5. Exercise behavior with richer unit tests

Tests can create directories, initialize databases, mock external connections, inspect plots, and verify exception behavior. They go beyond a few scalar input-output assertions.

The annotation guidelines ask for manually designed or generated fixtures for HTML, CSV, JSON, XML, SQL, and images, using tools such as Faker and `unittest.mock` when appropriate (Appendix J.2.2). They emphasize checking the observable properties of returned artifacts: for example, a plot's title, axes, and data points. Random state, filesystem setup/cleanup, and mocked services must be controlled rather than left to incidental execution conditions.

For instance, a networking task can test returned content under a mocked successful connection and verify propagation of a specified SSL failure (Appendix N). Plotting tests can inspect the returned object and required labels. Collection or database tasks can verify state and contents after setup and cleanup.

These tests are still a finite oracle. **99% branch coverage of the canonical solution** means the tests execute most branches in that reference code; it does not prove they distinguish every incorrect alternative implementation.

The library requirements also do not mean a grader separately scores whether each reference API was copied. The authors allow different function calls when the behavior passes, while recognizing that more complex alternatives can introduce bugs.

### 6. Generate, normalize, and execute candidate code

A faithful logical evaluation pipeline is:

1. Pin dataset revision, task version, and Full/Hard subset.
2. Choose Complete or Instruct and the model-appropriate prompt wrapper.
3. Generate a greedy candidate, or the specified five-sample random condition.
4. Extract a complete program or combine a completion with the task prefix, depending on the output format.
5. Preserve imports and helper definitions needed by the entry point.
6. If requested, separately apply setup calibration.
7. Execute the candidate and its task's `TestCases` suite in the evaluation environment.
8. Record failures, errors, and timeouts; a candidate succeeds only when the entire suite passes.
9. Aggregate pass metrics over exactly the chosen tasks.

The released task fields are:

```text
task_id, complete_prompt, instruct_prompt, canonical_solution,
code_prompt, test, entry_point, doc_struct, libs
```

The canonical program is formed from the Complete prefix plus the canonical body. Test code is a separate field. Models must not receive the canonical body or hidden test suite as part of the inference prompt.

The self-authored diagram separates construction from evaluation:

```mermaid
flowchart TD
    A[ODEX intent and code-skeleton seeds] --> B[GPT-4 synthesis]
    B --> C[Obfuscate names and perturb descriptions]
    C --> D[AST structural validation]
    D --> E[Human-guided refactoring and test generation]
    E --> F[Execute references and refine mocks]
    F --> G[Manual examination]
    G --> H[GPT-3.5 dry run and clarification]
    H --> I[Independent cross-check and container validation]
    I --> J[Final task with canonical solution and tests]
    J --> K{Prompt condition}
    K --> L[Complete structured docstring]
    K --> M[Instruct shorter natural language]
    L --> N[Generate candidate]
    M --> N
    N --> O[Extract source and helpers]
    O --> P{Scoring condition}
    P --> Q[Original executable candidate]
    P --> R[Restore task-provided setup]
    Q --> S[Run full unit-test suite]
    R --> S
    S --> T[Per-candidate grade]
    T --> U[Full or Hard pass metrics]
```

### 7. Inspect the official implementation without conflating it with the paper run

The repository snapshot inspected for this recap is:

```text
09dd993f46c3fbf3a799465bb96d524edcb0b199
```

It is a current source snapshot, not asserted to be the exact historical commit used for Tables 6-7.

Several implementation details matter:

- The evaluator accepts either full `solution` text or a `completion` to be appended to the Complete prefix.
- Its calibrated local path prepends `code_prompt`, followed by an indented `pass`, before the candidate. This supplies setup/interface context without adding the canonical implementation.
- The sanitizer parses code and keeps the target function and dependencies where possible, with a fenced-code fallback. **Sanitization is code extraction, not a security boundary.**
- The local executor combines candidate source with the test suite, dynamically loads `TestCases`, runs `unittest`, and records failures and errors. A completed test run is not sufficient: nonempty failure details make the final grade fail.
- The shared pass@k helper uses the standard stable combinatorial calculation. Aggregates are emitted as fractions internally, so percentages require an explicit factor of 100.
- Local aggregation averages tasks present in the result mapping. Verify that every intended task has the required number of candidate records: incomplete input must not quietly change the benchmark denominator. The current default requests pass@1, pass@5, and pass@10, but only emits a value when every included task has at least that many samples.
- Reference checking records ground-truth failures and pass rates. A broken environment or failed reference task should not silently be counted as a model inability.
- The current default evaluator can use remote execution. **No model generations or workspace content were submitted to those services while preparing this recap.**

There is a concrete version-handling caveat in the inspected data loader: it accepts a `version` parameter, but its cache metadata and dataset `split` calls use the constant **`v0.1.4`**. Passing a different version string alone therefore does not establish that a different task release was loaded. Pin the actual dataset/revision and inspect the effective records.

Some execution settings also depend on environment variables and per-task limits. The paper does not fully specify every current guard or timeout, so contemporary defaults should not be retroactively described as its exact historical setup.

**Safety:** generated programs, fixtures, and reference programs are executable and can access external packages and operating-system behavior. Process-level reliability guards and time limits are not a complete hostile-code sandbox. Use a genuine isolation boundary, restrict network/filesystem access, and avoid remote evaluation of private code without approval. This recap inspected source and serialized records only; it did not run benchmark programs.

### 8. Construct the smaller BigCodeBench-Hard subset

Appendix F uses Stack Overflow query similarity to select more user-facing tasks, then filters for implementation complexity and low model solve rates.

The procedure starts from an anonymized archive of **10.4 million questions and answers**. It embeds queries and benchmark tasks with **`all-mpnet-base-v2`**, normalizes embeddings, and ranks matches by dot product:

$$
s(q,b_i)
=\frac{u(q)^\top v(b_i)}
{\|u(q)\|_2\|v(b_i)\|_2},
$$

where $u(q)$ and $v(b_i)$ are the query and task embeddings. After normalization, dot product is cosine similarity.

A manually chosen threshold **greater than 0.7** retrieves **6,895 queries** and **626 distinct benchmark tasks**. The authors then retain tasks with:

1. **More than two libraries**.
2. A longer-than-average canonical solution.
3. A model solve rate **below 50%**, where solve rate is the fraction of evaluated leaderboard models that solve the task.

The released Hard subset contains **148 tasks**. This count is verified in the official dataset card/release metadata; Full remains 1,140.

![Original Figure 8: query/task embedding retrieval and filtering for the Hard subset.](_assets/benchmark_2024_bigcodebench/hard-subset-workflow.png)

*Original Figure 8, cropped with caption from the paper. The diagram gives the retrieval-and-filtering structure, but its solve-rate filter is printed as **greater than 50%**, while the text says hard tasks have solve rate **below 50%**. This recap follows the textual hard-task definition and preserves the disagreement.*

A second discrepancy concerns solution length: Appendix F says **426 tokens**, identifying it as the average solution length, but Table 1's **426.0** is explicitly measured in **characters**. The source does not resolve the unit; do not silently substitute a token threshold into a claimed exact reproduction.

Hard is a **selected subset**, not an unbiased miniature of Full. Selection depends on user queries, library/length constraints, and the performance of previously evaluated models. Its ranks can differ deliberately from Full, and the paper allows the selection to evolve.

## Training / data

### No new benchmark-trained model

The contribution is an evaluation dataset, curation method, and harness. The paper does not introduce a new neural architecture, training objective, optimizer schedule, or model trained on BigCodeBench.

GPT-4 and GPT-3.5 are used in **benchmark construction and quality control**, not as a prescribed fine-tuning stage for every evaluated model. The historical model comparisons include both existing base and instruction-tuned checkpoints.

### Construction counts and data quality

| Stage / audit | Reported size or result | Source |
|---|---:|---|
| Initial synthesized, AST-checked tasks | 4,718 | Section 2.1 |
| Refactored tasks with tests | 1,223 | Section 2.2 |
| Final Full tasks | 1,140 | Sections 1-3; Table 1 |
| Annotators in overall construction | 20 | Section 2; Appendix B |
| Annotators with over five years of Python experience | 15/20, 75% | Appendix B |
| Human-audit tasks passing tests | 32/33, about 97% | Section 2.3 |
| Hard tasks | 148 | Official released Hard metadata |

The final-stage reduction is **83 tasks** from 1,223, not a measured model error rate. The human audit's **32/33 = 96.97%** is a small-sample correctness check; it should not be contrasted with all 1,140 model tasks as though the denominators and conditions matched.

The data is English-language Python, and some annotators are not native English speakers (Appendix B). The tasks may contain language imperfections despite curation.

### Core dataset statistics

The BigCodeBench entries of Table 1 are:

| Measure | Complete | Instruct |
|---|---:|---:|
| Tasks | 1,140 | 1,140 |
| Average test cases | 5.6 | 5.6 |
| Average canonical branch coverage | 99% | 99% |
| Average prompt characters | 1,112.5 | 663.2 |
| Average code characters within prompt | 1,112.5 | 124.0 |
| Average prompt lines | 33.5 | 11.7 |
| Average canonical solution characters | 426.0 | 426.0 |
| Average canonical solution lines | 10.0 | 10.0 |
| Average reported cyclomatic complexity | 3.1 | 3.1 |

*Source: Table 1. The paper reports its complexity convention as starting from zero; do not assume another static-analysis package gives directly interchangeable values.*

Compared with Complete, Instruct reduces average prompt length by **449.3 characters**, approximately **40.39%**. This is prompt-statistic arithmetic, not a causal explanation of a particular model's score change.

Useful reference entries from the same table:

| Benchmark | Tasks | Average tests | Coverage | Average solution characters | Solution lines | Complexity |
|---|---:|---:|---:|---:|---:|---:|
| HumanEval | 164 | 7.8 | 98% | 180.9 | 6.8 | 3.6 |
| DS-1000 | 1,000 | 1.6 | 98% | 138.1 | 5.1 | 1.6 |
| DS-1000 original subset | 452 | 1.5 | 98% | 115.5 | 4.2 | 1.4 |
| ODEX | 945 | 1.8 | 96% | 50.4 | 1.9 | 1.4 |
| BigCodeBench | 1,140 | 5.6 | 99% | 426.0 | 10.0 | 3.1 |

*Source: Table 1. BigCodeBench does not have more test cases than HumanEval under this table's counting convention, and its reported complexity is below HumanEval's 3.6. Its broader claim combines longer specifications/solutions with much richer tool composition, not superiority in every individual statistic.*

### Library and domain breadth

| Tool statistic | BigCodeBench value |
|---|---:|
| Standard libraries | 77 |
| External libraries | 62 |
| Total libraries | 139 |
| Standard-library calls | 281 |
| External-library calls | 442 |
| Total distinct calls | 723 |
| Average libraries per task | 2.8 |
| Average calls per task | 4.7 |
| Distinct library combinations | 577 |
| Distinct call combinations | 1,045 |
| Distinct domain combinations | 56 |

*Source: Table 1. Counts describe the curated reference implementations and associated metadata, not a requirement that every passing generated implementation use exactly the same calls.*

![Original Figure 4: libraries and function calls across seven overlapping domains.](_assets/benchmark_2024_bigcodebench/bigcodebench_tool.png)

*Original Figure 4. The percentages indicate the share of tasks with domain-specific library usage. One task can belong to several domains; they are not a partition of the benchmark.*

The domain shares in Figure 4 are **Computation 63%**, **General 44%**, **Visualization 31%**, **System 30%**, **Time 10%**, **Network 8%**, and **Cryptography 5%**.

Computation covers scientific/data APIs; General covers reusable collection, string, random, and iterator utilities. Visualization tasks return or manipulate figures and images. System tasks involve paths, files, serialization, and databases. Time tasks manipulate dates and time zones. Network tasks use clients, servers, parsing, and connection handling. Cryptography tasks use hashing, encoding, encryption, and related APIs.

### Released data and structural inspection

The Full dataset snapshot referenced here is:

```text
bigcode/bigcodebench
b74c0d0bf70d2c0bc459be537895cca163007f1a
```

Its inspected metadata includes a **`v0.1.4`** task release. A read-only dataset-server inspection reports **1,140 total records**; **100 returned records** were structurally checked for the nine fields described above, nonempty prompt/solution/test strings, and parseable structured metadata. This is a structural sample check, not execution verification of all canonical programs.

The Hard dataset snapshot is:

```text
bigcode/bigcodebench-hard
298d2cc7b96612e15e47313c3603ee124cee0c1f
```

Its documented releases, including `v0.1.4`, contain **148 records**. Pin task release, dataset revision, package/evaluator version, and environment independently: they are not one interchangeable version identifier.

### Historical inference and runtime setup

Section 4 reports **60 models** on Complete and **35 instruction-tuned models** on Instruct. Main scores use greedy zero-shot generation; supplementary results use five random samples at temperature 0.8 and top-$p$ 0.95.

Appendix K says open-model inference runs on **A100 GPUs**, while closed models use their official APIs. Execution mainly uses an **Intel Xeon Gold 6150 at 2.70 GHz**, with **two sockets and 18 cores per socket**. The paper does not provide one exhaustive compute budget or training recipe for all evaluated models.

Prompts request a self-contained Python script in a fenced code block, with provider-specific wrappers. Appendix Table 6 notes additional stripping of trailing newlines for StarCoder2 and Granite-Code because of model-specific generation behavior.

The dataset card labels the release **Apache-2.0**. Source intent provenance, external packages, and any redistribution still require their own applicable licensing checks; the benchmark license is not a blanket grant covering every upstream library or source platform.

## Results

### 1. Complete is challenging, and Instruct is harder

![Original Figure 6: greedy original/calibrated results on Complete and Instruct.](_assets/benchmark_2024_bigcodebench/complete-instruct-results.png)

*Original Figure 6, cropped with caption. The top and bottom panels show the same broad historical model comparison under different prompt conditions. Calibration highlights restore omitted setup, not algorithmic repairs. The figure labels historical models, so it is not a December 2026 state-of-the-art leaderboard.*

Selected instruction-model rows from **Table 6** are reproduced as fractions, preserving source precision:

| Model / checkpoint | Greedy original | Greedy calibrated | Random pass@1 | Random pass@5 |
|---|---:|---:|---:|---:|
| GPT-4o / 2024-05-13 | 0.602 | 0.611 | 0.557 | 0.711 |
| GPT-4-Turbo / 2024-04-09 | 0.582 | 0.582 | 0.563 | 0.699 |
| GPT-4 / 0613 | 0.484 | 0.572 | 0.407 | 0.682 |
| GPT-3.5-Turbo / 0125 | 0.506 | 0.506 | 0.504 | 0.657 |
| Claude-3 / Opus | 0.568 | 0.574 | n/a | n/a |
| Claude-3 / Sonnet | 0.534 | 0.538 | n/a | n/a |
| Claude-3 / Haiku | 0.486 | 0.501 | n/a | n/a |
| Mistral / Large | 0.379 | 0.383 | 0.365 | 0.539 |
| Mistral / Small | 0.390 | 0.413 | 0.398 | 0.601 |
| DeepSeek-Chat / V2 | 0.494 | 0.494 | 0.482 | 0.596 |
| DeepSeek-Coder-instruct / 33B | 0.511 | 0.511 | 0.491 | 0.687 |
| DeepSeek-Coder-instruct / 6.7B | 0.432 | 0.438 | 0.426 | 0.624 |
| DeepSeek-Coder-instruct / 1.3B | 0.293 | 0.296 | 0.270 | 0.468 |
| CodeLlama-instruct / 70B | 0.489 | 0.496 | 0.429 | 0.681 |
| CodeLlama-instruct / 34B | 0.351 | 0.356 | 0.266 | 0.518 |
| Llama3-instruct / 70B | 0.539 | 0.545 | 0.522 | 0.650 |
| Llama3-instruct / 8B | 0.368 | 0.369 | 0.338 | 0.562 |
| Qwen2-Instruct / 72B | 0.539 | 0.540 | 0.489 | 0.682 |
| Qwen2-Instruct / 57B-A14B | 0.465 | 0.468 | 0.399 | 0.648 |
| Qwen2-Instruct / 7B | 0.407 | 0.421 | 0.329 | 0.577 |
| CodeQwen1.5-Chat / 7B | 0.437 | 0.443 | 0.408 | 0.632 |
| Yi-1.5-Chat / 34B | 0.433 | 0.428 | 0.411 | 0.622 |
| Mixtral-instruct / 8x22B | 0.496 | 0.502 | 0.458 | 0.677 |
| Magicoder-S-DS / 6.7B | 0.475 | 0.476 | 0.424 | 0.643 |
| StarCoder2-Instruct / 15B | 0.437 | 0.451 | 0.404 | 0.610 |
| Granite-Code-Instruct / 34B | 0.438 | 0.444 | 0.399 | 0.613 |

*Source: Table 6, Complete. Multiply by 100 for percentages. Missing random results remain n/a, not zero.*

The abstract's "up to 60%" summarizes original greedy performance. The calibrated maximum in this table is **61.1%**, and random pass@5 reaches **71.1%** for GPT-4o. These are different output-budget/postprocessing conditions, not contradictory measures of one score.

For GPT-4-0613, calibration raises Complete pass@1 by **8.8 percentage points**, from 48.4% to 57.2%. GPT-4o's gain is **0.9 points**, and GPT-4-Turbo's is **0.0** (Table 6). This isolates a substantial setup-reproduction problem in one historical checkpoint rather than a general assertion that every GPT-4 model is "lazy."

Yi-1.5-Chat-34B decreases from **0.433 to 0.428** after calibration in Table 6. The table should not be rewritten to enforce monotonic improvement. Setup transformations and runtime variance can interact with code; the paper does not establish the exact cause of this row.

### 2. The paired Instruct results

Selected **Table 7** rows:

| Model / checkpoint | Original | Calibrated | Original Instruct minus Complete | Calibrated Instruct minus Complete |
|---|---:|---:|---:|---:|
| GPT-4o / 2024-05-13 | 0.499 | 0.511 | -0.103 | -0.100 |
| GPT-4-Turbo / 2024-04-09 | 0.480 | 0.482 | -0.102 | -0.100 |
| GPT-4 / 0613 | 0.459 | 0.460 | -0.025 | -0.112 |
| GPT-3.5-Turbo / 0125 | 0.382 | 0.391 | -0.124 | -0.115 |
| Claude-3 / Opus | 0.452 | 0.455 | -0.116 | -0.119 |
| Claude-3 / Sonnet | 0.425 | 0.427 | -0.109 | -0.111 |
| Claude-3 / Haiku | 0.392 | 0.394 | -0.094 | -0.107 |
| DeepSeek-Chat / V2 | 0.404 | 0.404 | -0.090 | -0.090 |
| DeepSeek-Coder-instruct / 33B | 0.418 | 0.420 | -0.093 | -0.091 |
| DeepSeek-Coder-instruct / 6.7B | 0.353 | 0.355 | -0.079 | -0.083 |
| DeepSeek-Coder-instruct / 1.3B | 0.227 | 0.228 | -0.066 | -0.068 |
| CodeLlama-instruct / 70B | 0.405 | 0.407 | -0.084 | -0.089 |
| CodeLlama-instruct / 34B | 0.289 | 0.290 | -0.062 | -0.066 |
| Llama3-instruct / 70B | 0.432 | 0.436 | -0.107 | -0.109 |
| Llama3-instruct / 8B | 0.317 | 0.319 | -0.051 | -0.050 |
| Qwen2-Instruct / 72B | 0.382 | 0.385 | -0.157 | -0.155 |
| Qwen2-Instruct / 57B-A14B | 0.357 | 0.361 | -0.108 | -0.107 |
| Qwen2-Instruct / 7B | 0.280 | 0.291 | -0.127 | -0.130 |
| CodeQwen1.5-Chat / 7B | 0.393 | 0.396 | -0.044 | -0.047 |
| Yi-1.5-Chat / 34B | 0.335 | 0.339 | -0.098 | -0.089 |
| Mistral / Large | 0.296 | 0.300 | -0.083 | -0.083 |
| Mistral / Small | 0.318 | 0.321 | -0.072 | -0.092 |
| Mixtral / 8x22B | 0.404 | 0.406 | -0.092 | -0.096 |
| Magicoder-S-DS / 6.7B | 0.360 | 0.362 | -0.115 | -0.114 |
| StarCoder2-Instruct / 15B | 0.367 | 0.376 | -0.070 | -0.075 |
| Granite-Code-Instruct / 34B | 0.358 | 0.361 | -0.080 | -0.083 |

*Source: Table 7, Instruct; scores and differences are fractions. The table excludes Granite-Code-Instruct 8B and 3B because they repeatedly produced empty outputs.*

Section 4.1 reports an average Instruct decrease of **8.5 percentage points** and a **0.982 Pearson correlation** between Complete and Instruct model ranks/scores as described there. Strong correlation does not imply identical performance: the shorter condition consistently exposes additional failures.

The text says the best model solves less than 50% on Instruct; GPT-4o's **original 49.9%** fits that statement, while its **calibrated 51.1%** does not. Report the condition rather than turn the rounded headline into a universal ceiling.

The authors argue that essential information remains after transformation, but shorter prompts can still alter ambiguity, salience, and format-following requirements. This is evidence of instruction sensitivity, not a clean causal proof that verbosity alone explains every difference.

### 3. Instruction tuning and model scale

Representative base-model rows from **Table 6**:

| Base model / size | Greedy original | Random pass@1 | Random pass@5 |
|---|---:|---:|---:|
| CodeLlama / 70B | 0.443 | 0.364 | 0.639 |
| CodeLlama / 34B | 0.371 | 0.297 | 0.570 |
| Llama3-base / 70B | 0.433 | 0.375 | 0.625 |
| Llama3-base / 8B | 0.288 | 0.223 | 0.466 |
| DeepSeek-Coder-base / 33B | 0.466 | 0.401 | 0.661 |
| DeepSeek-Coder-base / 6.7B | 0.418 | 0.343 | 0.599 |
| DeepSeek-Coder-base / 1.3B | 0.223 | 0.174 | 0.412 |
| CodeQwen1.5 / 7B | 0.456 | 0.411 | 0.650 |
| Mixtral-base / 8x22B | 0.455 | 0.355 | 0.633 |
| StarCoder2 / 15B | 0.383 | 0.332 | 0.609 |

*Source: Table 6. Calibration is not reported for these base rows; missing calibrated cells should not be filled with invented values.*

Section 4.1 reports paired instruction/base mean scores of **40.7% and 35.7%**, a five-point gap, and says instruction tuning generally helps follow constraints. But CodeQwen1.5's base greedy **45.6%** exceeds its chat variant's **43.7% original / 44.3% calibrated** (Table 6).

Within many families, larger models perform better. This is a qualitative scale trend, not a fitted universal scaling equation. Mistral-Large underperforms Mistral-Small in these historical conditions, another exception noted in Appendix L.2.

### 4. Task-level success and tool-level agreement differ

Table 2 compares model-generated tool sets with canonical tool sets:

| Candidate outcome | Libraries subset of canonical | Libraries not subset | Calls subset of canonical | Calls not subset |
|---|---:|---:|---:|---:|
| Pass | 79.84% | 20.16% | 40.46% | 59.54% |
| Fail | 71.78% | 28.22% | 22.47% | 77.53% |

*Source: Table 2, mean statistics across the 60 calibrated models on Complete. Each pair describes subset membership, not exact-set equality.*

A passing candidate can use different APIs: **59.54%** of passing candidates have calls not wholly contained in the canonical call set. This supports the benchmark's allowance for alternative implementations.

The failure rows also show more frequent deviations, but this association does not prove that using a new API causes failure. Difficulty, program length, and implementation errors can influence both tool selection and correctness.

The paper evaluates domain performance by assigning successful tasks to their associated libraries/domains. It does not provide an independent correctness oracle for each API call. Strong overall models do well across many domains but remain weaker in some, particularly networking (Section 4.2; Appendix L.2).

### 5. Hard changes both cost and what is being measured

Hard contains **148/1,140 tasks**, approximately **12.98%** of Full. This lowers evaluation cost, but its retrieval and difficulty selection create a different population.

Appendix F compares its ordering with a user-facing private coding leaderboard and argues that the smaller set is more aligned with practical requests. That is a limited external comparison, not proof of representativeness for all real software engineering.

Some strong Full models rank differently on Hard. This is expected from domain reweighting and deliberate selection of low-solve-rate tasks, and should not be framed automatically as model regression or benchmark inconsistency.

### 6. Zero-shot CoT is not a reliable blanket improvement

Table 8 appends a step-by-step reasoning instruction to the ordinary prompt and reports calibrated pass@1:

| Split / subset | GPT-4o-2024-05-13, plain to CoT | Gemini-1.5-Pro-API-0514, plain to CoT |
|---|---|---|
| Full-Complete | 61.1% to 59.4% | 57.5% to 55.9% |
| Full-Instruct | 51.1% to 49.5% | 43.8% to 44.2% |
| Hard-Complete | 29.1% to 34.5% | 31.1% to 27.7% |
| Hard-Instruct | 25.0% to 23.0% | 19.6% to 18.2% |

*Source: Table 8. These are preliminary comparisons of two named historical models, not a comprehensive reasoning-model evaluation.*

GPT-4o gains **5.4 points** on Hard-Complete while declining on the other three cells; Gemini gains only **0.4 points** on Full-Instruct and declines elsewhere. The evidence supports caution about a generic CoT prompt, not a claim that intermediate reasoning can never help.

### 7. Correlations with existing benchmarks

The complete **Table 9**:

| Comparator | Complete Pearson | Complete Spearman | Instruct Pearson | Instruct Spearman |
|---|---:|---:|---:|---:|
| MBPP+ | 0.963 | 0.937 | 0.926 | 0.881 |
| NaturalCodeBench | 0.757 | 0.803 | 0.913 | 0.857 |
| HumanEval+ | 0.849 | 0.861 | 0.864 | 0.894 |
| LiveCodeBench | 0.853 | 0.898 | 0.778 | 0.815 |

*Source: Table 9. The source labels Spearman's column with `p`; these are reported correlation coefficients, not hypothesis-test p-values.*

The strong correlations indicate broad agreement about model quality, especially with MBPP+. They do not make the benchmarks interchangeable: tool breadth, prompt conditions, task populations, test coverage, and model versions differ.

### 8. Casual rephrasing produces much larger failures

Appendix P rephrases the natural-language part of **Hard-Instruct** using Llama-3.1-8B-Instruct. The prompt requests concise casual wording that preserves the core meaning and avoids task-completion markers.

Table 10 reports:

| Model | Original Hard-Instruct | Rephrased | Difference |
|---|---:|---:|---:|
| Qwen2.5-Coder-32B-Instruct | 27.7% | 8.8% | -18.9 points |
| Llama-3.1-70B-Instruct | 23.6% | 11.5% | -12.1 points |
| GPT-4o-mini-2024-07-18 | 23.6% | 10.1% | -13.5 points |
| GPT-4o-2024-05-13 | 25.0% | 12.8% | -12.2 points |

*Source: Table 10 and Appendix P. Despite the caption's broad reference to BigCodeBench-Instruct, the surrounding experiment concerns the Hard subset.*

Rephrasing can remove precise labels or other constraints, so this is not a guaranteed semantics-preserving paraphrase test. The paper acknowledges possible added ambiguity. The result suggests limited robustness to casual instructions, but it cannot attribute the entire decrease to wording alone.

The source describes rephrasing with temperature **0.2** and **`top_k` 0.95**. A fractional `top_k` is unusual; it may be a parameter-name error, but the report does not establish this. Preserve the wording rather than silently claim a verified top-$p$ setting.

### 9. Contamination analysis has limited scope

Table 3 reports lexical overlap between BigCodeBench instructions and three candidate source corpora:

| N-gram length | ODEX | Stack Overflow archive | StarCoderData |
|---|---:|---:|---:|
| 13 | 0.00% | 0.18% | n/a |
| 10 | 0.09% | 1.49% | 2.49% |

*Source: Table 3. The text says the StarCoderData 10-gram run timed out and was omitted, but the table contains **2.49%** in that cell and instead omits the 13-gram cell. This is an unresolved table/text discrepancy.*

Low overlap is useful evidence against simple literal reuse in the tested corpora. It does not rule out paraphrased contamination, solution exposure, semantic overlap, or inclusion in other models' undisclosed training data.

The authors argue that distributing the data on Hugging Face rather than GitHub lowers one historical scraping risk. That distribution choice is **not** a durable contamination guarantee: the data remains public and downloadable, and API providers may retain inference prompts. Unlike LiveCodeBench's date-filtered strategy, BigCodeBench does not make every later model's evaluation fresh by construction.

## Limitations & follow-ups

### Synthetic tasks and human refinement can shape the benchmark

GPT-4 participates in synthesis and refactoring, while human annotators make extensive corrections. The resulting collection can still reflect model-generated task styles, the seed corpus, annotator interests, and pre-evaluation-driven clarification.

The benchmark's controlled specifications help evaluation but are more explicit than many real user requests. The casual-rephrasing experiment reveals this gap rather than fully eliminating it.

### High reference coverage is not complete correctness

Finite behavior tests can miss alternative-program bugs. Mock-based tests can also implicitly favor certain call paths. Passing a suite does not prove production reliability, security, efficiency, or suitability in a changing environment.

The authors acknowledge flaky behavior from random-state setup, cleanup, socket timeouts, and unstable connections. Appendix G.1 says they try to keep uncontrolled pass@1 variation below **0.6 percentage points**. This is an empirical reliability target, not a guarantee that every run or every task is deterministic.

### Human and model headlines have different denominators

The 97% human result comes from 33 audited tasks, while the main model scores cover Full. Human experience, available environment, and time budget are not matched to a single model generation. The comparison demonstrates that sampled tasks are solvable by annotators, not a precise full-population human/model performance gap.

### Full, Hard, original, and calibrated are different score surfaces

Always report:

- Complete or Instruct.
- Full or Hard.
- Original or calibrated.
- Greedy pass@1 or random-sampling pass@1/pass@5.
- Model checkpoint and prompt wrapper.
- Dataset/task release and evaluator revision.
- Effective execution environment, dependencies, and time limits.

A single unlabeled "BigCodeBench score" is insufficient. Calibration restores setup and Hard deliberately changes the population; neither is just a cosmetic reporting choice.

### Python and common APIs limit generalization claims

The tasks focus on widely used Python libraries. Equivalent APIs do not always exist in another language, making faithful multilingual extension difficult (Appendix G.1). Strong performance does not establish generalization to unseen libraries, large repositories, long-running applications, or multi-turn project development.

### Hard's filters and source inconsistencies require caution

The solve-rate arrow in Figure 8 conflicts with the textual definition, and the 426-length threshold mixes tokens and characters. Low-solve-rate selection also depends on which models were previously evaluated. A reproduction should use the released task IDs or inspect the actual construction code rather than invent a resolution.

Other discrepancies, including the StarCoderData overlap cell and rephrasing parameter name, are documented above. They do not invalidate the entire benchmark, but they limit exact reconstruction from prose alone.

### Further directions

- **[HumanEval/Codex](benchmark_2021_codex-humaneval.md)** explains functional pass@k and the original isolated-function benchmark. [EvalPlus](https://arxiv.org/abs/2305.01210) strengthens its tests, while BigCodeBench broadens tasks and environmental behavior.
- **[MBPP](benchmark_2021_mbpp-program-synthesis.md)** provides short Python synthesis and repair/execution analyses. Its original any-of-80 headline must not be directly compared with BigCodeBench greedy pass@1.
- **[LiveCodeBench](benchmark_2024_livecodebench.md)** emphasizes temporal freshness and contest-derived tasks. BigCodeBench instead emphasizes library composition and detailed automation instructions; their correlations do not erase the difference.
- **[DS-1000](https://arxiv.org/abs/2211.11501)** and **[ODEX](https://arxiv.org/abs/2212.10481)** are direct antecedents for library-oriented programming and intent-conditioned task construction.
- **[SWE-bench](https://arxiv.org/abs/2310.06770)** measures repository-level issue resolution, a substantially different task/environment. Its scores are not another scale on which to compare these function-level percentages.
- **[Chain-of-thought](reasoning_2022_chain-of-thought.md)** and **[self-consistency](reasoning_2022_self-consistency.md)** contextualize reasoning and repeated generation; the Table 8 prompt is only one small CoT intervention.
- **[BigCodeArena](https://arxiv.org/abs/2510.08697)**, linked by the current official repository, is a later user-facing evaluation direction. It is outside the historical 60-model experiment recapped here.

## Links

- **arXiv:** [abstract, v5](https://arxiv.org/abs/2406.15877v5) | [HTML, v5](https://arxiv.org/html/2406.15877v5) | [PDF, v5](https://arxiv.org/pdf/2406.15877v5).
- **Code:** [official repository](https://github.com/bigcode-project/bigcodebench) | [inspected snapshot](https://github.com/bigcode-project/bigcodebench/tree/09dd993f46c3fbf3a799465bb96d524edcb0b199).
- **Evaluation implementation:** [candidate evaluation](https://github.com/bigcode-project/bigcodebench/blob/09dd993f46c3fbf3a799465bb96d524edcb0b199/bigcodebench/evaluate.py) | [local execution and pass@k](https://github.com/bigcode-project/bigcodebench/blob/09dd993f46c3fbf3a799465bb96d524edcb0b199/bigcodebench/eval/__init__.py) | [task loader](https://github.com/bigcode-project/bigcodebench/blob/09dd993f46c3fbf3a799465bb96d524edcb0b199/bigcodebench/data/bigcodebench.py) | [sanitizer](https://github.com/bigcode-project/bigcodebench/blob/09dd993f46c3fbf3a799465bb96d524edcb0b199/bigcodebench/sanitize.py).
- **Hugging Face:** [Full dataset](https://huggingface.co/datasets/bigcode/bigcodebench) | [Full snapshot](https://huggingface.co/datasets/bigcode/bigcodebench/tree/b74c0d0bf70d2c0bc459be537895cca163007f1a) | [Hard dataset](https://huggingface.co/datasets/bigcode/bigcodebench-hard) | [Hard snapshot](https://huggingface.co/datasets/bigcode/bigcodebench-hard/tree/298d2cc7b96612e15e47313c3603ee124cee0c1f) | [leaderboard](https://huggingface.co/spaces/bigcode/bigcodebench-leaderboard).
- **Project page:** [BigCodeBench](https://bigcode-bench.github.io/).
- **Blog posts:** [official BigCodeBench-Hard explanation](https://huggingface.co/blog/terryyz/bigcodebench-hard).
- **Talks / videos:** no additional source used.
- **OpenReview / venue page:** the arXiv metadata and v5 PDF identify ICLR 2025; [conference paper search](https://iclr.cc/virtual/2025/papers.html).
- **Papers-with-Code:** not used as a factual source.
- **Related / successor papers:** [HumanEval/Codex](benchmark_2021_codex-humaneval.md); [MBPP](benchmark_2021_mbpp-program-synthesis.md); [LiveCodeBench](benchmark_2024_livecodebench.md); [DS-1000](https://arxiv.org/abs/2211.11501); [ODEX](https://arxiv.org/abs/2212.10481); [EvalPlus](https://arxiv.org/abs/2305.01210); [SWE-bench](https://arxiv.org/abs/2310.06770); [BigCodeArena](https://arxiv.org/abs/2510.08697).
- **BibTeX:** [official repository citation section](https://github.com/bigcode-project/bigcodebench#-citation). Use 2024 for the original arXiv report or 2025 for the conference publication, and record the v5 revision when citing the additional experiments.
