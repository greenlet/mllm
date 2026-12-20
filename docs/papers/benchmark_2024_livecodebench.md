# LiveCodeBench - Jain et al., 2024

> **Paper:** *LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code*  
> **arXiv:** [2403.07974v2](https://arxiv.org/abs/2403.07974v2), revised 6 June 2024; first posted 12 March 2024.  
> **Venue:** subsequently published at [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/94074dd5a072d28ff75a76dabed43767-Abstract-Conference.html). This recap covers the latest listed **arXiv v2**, not the later expanded proceedings dataset.  
> **Affiliations:** UC Berkeley, MIT, and Cornell.  
> **Authors:** Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida I. Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica.

## TL;DR

LiveCodeBench replaces a fixed, potentially memorized coding test with a **continuously updated, date-tagged collection of programming-contest problems**, allowing evaluation on problems released after a model's training cutoff. It evaluates four distinct capabilities: code generation, one-step self-repair with execution feedback, predicting the result of an existing program, and predicting a test's expected output from the problem specification without seeing an implementation. ArXiv v2 reports **511 generation/repair problems**, **479 execution instances from 85 problems**, and **442 test-output instances from 181 problems**, with **52 evaluated models** (Sections 3-4). Its central lesson is that high scores on familiar benchmarks need not transfer to fresh problems or other coding capabilities; "contamination free" describes a date-based evaluation strategy with assumptions, not an unconditional guarantee that every public release remains uncontaminated forever.

## Problem & motivation

### A static benchmark becomes part of the training environment

Widely used datasets such as [HumanEval](benchmark_2021_codex-humaneval.md) and [MBPP](benchmark_2021_mbpp-program-synthesis.md) are public, finite, and repeatedly used to evaluate models. Their problem statements, solutions, and derivatives can enter pretraining or fine-tuning corpora. A score may consequently mix generalization, memorization, and specialization to a familiar benchmark style.

Exact or fuzzy decontamination is imperfect: training data may be unavailable, identifiers may change, and paraphrases can evade a literal match. LiveCodeBench instead uses **the publication time of the problem** to define a fresh evaluation window. If a model's training genuinely ended before a problem existed, it cannot have directly trained on that exact subsequently published problem.

That argument is stronger than checking a few strings, but it is conditional. A reliable training cutoff, the absence of later updates, and no runtime access to solutions are necessary. Common algorithm templates can also predate a new contest problem without constituting exact-problem contamination.

### Code generation is only one component of programming

A coding assistant may need to understand an existing function, derive an expected result, diagnose a failure, and change code in response to feedback. A single natural-language-to-code score cannot distinguish these capabilities.

LiveCodeBench chooses scenarios with **automatically checkable correctness**. It does not attempt to benchmark every aspect of software engineering, such as documentation quality, architecture design, security, maintainability, or multi-file integration. Its "holistic" claim is relative to generation-only coding benchmarks, not a complete measurement of professional programming.

### Why contest problems?

LeetCode, AtCoder, and Codeforces supply a recurring stream of publicly released problems, example tests, timestamps, and difficulty information. Problems have been exposed to many human participants and generally have an unambiguous input-output contract.

Competition problems also offer a useful range of difficulty. But excessively difficult tasks make all models score near zero, so the authors deliberately filter the pool. The resulting benchmark is a curated selection, not a representative sample of all contests or all real-world user requests.

## Key idea

### Date-restricted evaluation

Represent a collected problem as

$$
b_i=(P_i,T_i,S_i,D_i,M_i),
$$

where $P_i$ is its statement, $T_i$ its collected or constructed tests, $S_i$ an available reference or human solution, $D_i$ its contest publication date, and $M_i$ its metadata, such as platform, difficulty, and starter code. This tuple formalizes the paper's collection procedure; it is not a new learned representation.

For model $m$ with a trusted cutoff $C_m$, define a fresh evaluation set

$$
\mathcal{B}_m=\{b_i:D_i>C_m\}.
$$

To compare several models on the **same** fresh population, choose a common lower boundary later than all relevant cutoffs:

$$
\mathcal{B}_{\mathrm{common}}
=\{b_i:D_i>\max_m C_m,\ D_i\le E\},
$$

where $E$ is the evaluation window's end date. Scores on separate model-specific sets are useful diagnostics, but they are not automatically fair head-to-head comparisons.

The paper sometimes substitutes a model's release date when its training cutoff is unavailable (Section 3.1). That can be conservative for a frozen model, but it is not independent verification of what data the model saw.

**Boundary convention:** the inspected official score script accepts inclusive `start_date` and `end_date` bounds. A strict "after cutoff" conceptual rule therefore requires selecting the next appropriate date when translating it into command-line arguments. For the paper's post-August window, the documented lower bound is **1 September 2023**, not an ambiguous instruction to exclude the entire month of September.

### Four scenarios built from related information

| Scenario | Information given to the model | Required output | Grading target |
|---|---|---|---|
| Code generation | Problem statement, public examples, interface requirements | Python solution | Pass all evaluation tests, including unseen tests |
| Self-repair | Statement, failed candidate, and execution feedback | Corrected Python solution | Success of the initial solution or its single repair |
| Code execution | Existing function and a specific input | Predicted output literal | Behavior of that exact program |
| Test output prediction | Statement, function interface, and specific input; no implementation | Expected output / completed assertion | Intended task behavior on that input |

The two output-prediction tasks are not interchangeable. Execution asks **what this program does**, even if its behavior is surprising; test prediction asks **what a correct implementation should do**. Self-repair additionally measures whether the model can use a concrete failure signal to change its program.

![Original Figure 3: the four LiveCodeBench scenarios and the information available to each.](_assets/benchmark_2024_livecodebench/holistic-scenarios.png)

*Original Figure 3. A shared problem can support generation, repair, and expected-output reasoning, while execution consumes an existing solution. The figure is a conceptual overview, not runnable reference Python: some displayed snippets contain simplified or erroneous operations. Reproduction should use the released task and grading interfaces rather than execute the illustration.*

### Pass@1 is estimated from multiple samples

For instance $i$, generate $n_i$ candidates and let $c_i$ be the number that pass its scenario-specific correctness check. The paper uses **10 samples per instance**, temperature **0.2**, and nucleus threshold **0.95** in its common experiment setup (Section 4).

The usual functional pass@$k$ estimator is

$$
\widehat{\operatorname{pass@}k}_i
=1-\frac{\binom{n_i-c_i}{k}}{\binom{n_i}{k}},
\qquad 1\le k\le n_i.
$$

Here $k$ is the number of candidate attempts whose probability of containing a correct answer is being estimated. For $k=1$,

$$
\widehat{\operatorname{pass@}1}_i=\frac{c_i}{n_i},
\qquad
\widehat{\operatorname{Pass@1}}
=\frac{100}{N}\sum_{i=1}^{N}\frac{c_i}{n_i},
$$

where $N$ is the number of retained evaluation instances. This is an average single-attempt success estimate expressed as a percentage, **not** the fraction of tasks solved by any of ten attempts.

For example, if exactly **2 of 10** candidates pass one instance, its estimated pass@1 is **20%**, estimated pass@5 is **$7/9\approx77.78\%$**, and observed any-of-ten success is **100%**. These illustrative numbers are metric arithmetic, not a reported model result.

The distinction is especially important after [MBPP](benchmark_2021_mbpp-program-synthesis.md): the original MBPP paper's headline uses any-of-80 coverage. One cannot compare that headline directly with LiveCodeBench pass@1.

## How it works

### 1. Collect and normalize problems

Section 3.1 describes platform-specific HTML scrapers. The pipeline retrieves statements and metadata, parses mathematical notation, and rejects image-dependent problems. It also excludes tasks that cannot be graded by a single expected input-output behavior, including tasks accepting multiple valid answers or requiring unsuitable constructive outputs.

Each record is assigned a contest date. Dates are not merely labels for plotting: they determine which records are admissible for a model or a comparison window.

The self-authored workflow below reconstructs the method:

```mermaid
flowchart TD
    A[Recurring contests on three platforms] --> B[Parse statements and metadata]
    B --> C[Filter unsupported tasks and difficulty]
    C --> D[Attach contest date and stable IDs]
    D --> E[Collect or construct tests and solutions]
    E --> F{Scenario construction}
    F --> G[Statement and interface to code]
    G --> H[Run public and private tests]
    H --> I{Candidate passes}
    I -->|Yes| J[Keep original success]
    I -->|No| K[Expose error or failing test]
    K --> L[One repaired candidate]
    L --> H2[Regrade complete test suite]
    F --> M[Filtered solution and input]
    M --> N[Predict actual program output]
    F --> O[Statement and fixed input]
    O --> P[Predict intended output]
    J --> Q[Instance-level sample grades]
    H2 --> Q
    N --> Q
    P --> Q
    Q --> R[Filter common date window]
    R --> S[Report pass metrics and subset counts]
```

The repair branch is a separately evaluated scenario. It is not an unlimited autonomous repair loop used secretly to obtain the generation score.

### 2. Respect platform-specific interfaces and difficulty filters

**LeetCode.** The authors collect weekly and biweekly contests after April 2023, along with problem statements, public examples, user solutions, and starter code. The platform's Easy/Medium/Hard labels are retained. Solutions generally use a **functional interface** with named arguments and a returned value. Starter code tells the model which interface to implement.

**AtCoder.** Problems come from beginner `abc` contests, not the more demanding `arc` or `agc` tracks. Numeric ratings above **500** are excluded. Difficulty bins are **$[0,200)$**, **$[200,400)$**, and **$[400,500]$** (Section 3.2). Solutions read standard input and write standard output; the authors obtain public and hidden tests from the platform.

**Codeforces.** The authors use Division 3 and Division 4 contests, retaining only a small pool because these problems remain comparatively difficult. Difficulty bins are **$\{800\}$**, **$(800,1000]$**, and **$(1000,1300]$** (Section 3.2). The final v2 collection has **9** Codeforces problems.

The difficulty labels are platform-dependent mappings, not a universally calibrated ability scale. Equal labels do not guarantee equal difficulty across platforms.

**Paper wording discrepancy:** Section 3.2 says the LeetCode starter code is supplied in "STDIN format," while Section 3.3, the prompt discussion, and the official grader distinguish its functional interface from AtCoder/Codeforces standard input. The latter distinction is what an implementation must honor; the isolated phrase should not be used to convert every LeetCode task into an stdin program.

### 3. Obtain stronger tests when hidden tests are unavailable

When platform tests are available, the authors use them. Where they are not, particularly LeetCode's hidden tests, the authors ask **GPT-4-Turbo to generate input generators**, rather than ask it to enumerate all test cases directly (Section 3.1; Appendix A.2).

The generation process is:

1. Present the problem specification and a one-shot generator-writing example.
2. Generate **two random-input generators**.
3. Generate **four adversarial-input generators**, emphasizing corner cases.
4. Run the generators to sample candidate inputs.
5. Validate sampled inputs using collected correct programs and derive expected outputs.
6. Randomly restrict the collected input pool to at most **100** for efficient grading.

The paper also collects a small fraction of platform-reported failing tests for recent problems, providing targeted adversarial cases. Codeforces generator construction is semi-autonomous because that subset is so small.

This strategy separates **input diversity** from **output correctness**. A language model proposes how to sample inputs, but correct programs provide the expected behavior. It still depends on specification parsing, the validity of generators, and the quality of the reference solutions.

The reported average number of tests is far below the maximum of 100. The cap is a collection rule, not a claim that every task receives 100 tests.

### 4. Generate and grade Python solutions

Instruction-tuned models receive a **zero-shot** prompt asking for a correct Python program, with either starter code or instructions to use stdin/stdout. Model-specific system and delimiter formatting is applied. Base models instead receive a **fixed one-shot example**, with separate examples for functional and stdin tasks (Section 4.1; Appendix C.2).

A useful logical reproduction sequence is:

1. Load a fixed release and identify the problem's required interface.
2. Construct the appropriate prompt without private evaluation outputs.
3. Generate ten source completions with the specified sampling settings.
4. Extract code using the model's formatting convention.
5. Execute the code against all evaluation tests.
6. Record each candidate's success, failure category, and usable error metadata.
7. Compute per-instance pass@1 and aggregate over a specified time window.

The inspected official generation schema has these principal fields:

```text
question_title, question_content, platform, question_id,
contest_id, contest_date, starter_code, difficulty,
public_test_cases, private_test_cases, metadata
```

Tests carry serialized inputs, outputs, and either a `functional` or `stdin` test type. Function names are recovered from metadata. The evaluation payload combines **public and private tests**, although only public examples belong in the original generation prompt.

The official checker is a modified APPS-style evaluator, not plain text comparison of code with a reference solution. Its exact environment, normalization rules, dependency imports, and timeouts are part of the experiment. Code similarity is not the success criterion.

### 5. Repair a failed candidate once

For every original sampled program:

- If it already passes, retain that success and do not need a repair call.
- Otherwise, provide the statement, candidate code, and feedback from its failed execution.
- Ask the model for a short explanation of the defect and the **entire corrected program**, enclosed in code delimiters.
- Grade the revised program on the complete suite.

The prompt asks for an explanation of at most **2-3 sentences**, followed by a complete replacement (Appendix C.3). Feedback can indicate a compilation/syntax error, runtime error, time-limit failure, or wrong answer; wrong-answer feedback includes an input, observed output, and expected output.

This exposes additional information compared with generation: one failed test and its expected behavior can be supplied during repair. The repair score is therefore not a second zero-shot generation score.

Let $g_{ij}\in\{0,1\}$ indicate whether original sample $j$ passes, and $r_{ij}$ indicate whether its repair passes when needed. The combined success indicator is

$$
s_{ij}=g_{ij}+(1-g_{ij})r_{ij}.
$$

Accordingly,

$$
\operatorname{RepairPass@1}
=\frac{100}{N}\sum_i\frac{1}{n_i}\sum_j s_{ij}.
$$

This formalizes the intended preservation of already-correct samples. It measures the complete generate-then-repair trajectory, not accuracy conditional only on initially incorrect programs.

The inspected runner enforces **one repair response per failed original sample** with `--n 1`, while `--codegen_n` identifies the number of original generation samples. Thus one repair response does not mean the whole experiment contains only one trajectory per problem.

For a generation success fraction $a$ and a combined repair success fraction $b$, a conditional repair rate could be calculated as

$$
\frac{b-a}{1-a},
$$

but only for paired candidates on the same population with unchanged grading. Mixing percentages from different table snapshots invalidates this calculation.

### 6. Build a tractable code-execution subset

The authors start from approximately **2,000 correct human-submitted LeetCode solutions**. Many are too complex to trace reasonably, so they apply compile-time and runtime filters (Section 3.3; Appendix A.3).

The stated filters include:

- Code length between **100 and 500 characters**.
- No syntax errors and all necessary imports included.
- No floating-point operations, true division, or exponentiation.
- Other integer operations have at least one argument no greater than **3**.
- String/list operations have at least one argument of length no greater than **3**.
- Completion within **2 seconds** and roughly fewer than **1,000 Python bytecode operations**.

These are deliberately restrictive tracing-task filters, not constraints on the full generation benchmark. The final execution split has **479 samples from 85 distinct problems**, capped at **six samples per problem** and selected uniformly from the retained pool. Different programs/inputs derived from one problem are correlated instances.

Prompts supply the actual function and an assertion with a missing output. The direct condition uses **two demonstrations**; the chain-of-thought condition uses **one demonstration with detailed execution steps** (Section 4.1; Appendix C.4).

The model is asked to predict a literal rather than an unsimplified expression or function call, using `[ANSWER]` delimiters. The benchmark's external evaluator, not a Python tool available to the model, checks the prediction.

### 7. Predict expected test outputs without an implementation

The test-output scenario supplies the LeetCode statement, function signature, and a fixed test input. It asks the model to complete the corresponding assertion. The authors use example test inputs because they are short and human-readable, producing **442 instances from 181 problems** (Section 3.3).

The prompt is **zero-shot** (Section 4.1; Appendix C.5). It does not ask the model to invent input cases; that choice makes correctness easier to evaluate automatically. This is therefore narrower than general test-suite generation.

There is a subtle evaluation distinction: generation is checked on unseen tests, whereas this scenario predicts outputs for example inputs associated with the problem. A reproduction must inspect the selected prompt and confirm whether the statement retains or hides the corresponding example output. Its freshness and meaning cannot be assumed from the phrase "test generation" alone.

### 8. Pin releases and evaluator behavior separately

The official implementation inspected here is pinned to:

```text
28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24
```

This is a **current repository snapshot**, not a claim that it is the exact June 2024 experimental commit. Several details matter:

1. **Default release is moving.** The runner defaults to `release_latest`; explicitly request a historical release such as `release_v2`.
2. **Lite and original datasets differ.** The default generation dataset is `code_generation_lite`, with pruned tests. The `--not_fast` path uses the original dataset; in the inspected loader it does not forward the release argument in the same way as the lite loader.
3. **A release flag is not uniform across scenarios.** The inspected execution loader uses `execution-v2`, and test prediction uses `test_generation`; their functions accept a release parameter but do not forward it as a generation-style `version_tag`. A reproduction must pin the actual dataset revisions too.
4. **Answer extraction affects grades.** Generic instruction-model code extraction takes the last fenced block, while generic base-model extraction accepts stripped source. Test prediction prefers the last line beginning with `assert`. Execution extraction separates the text after `==` and uses the answer tags when present.
5. **Output grading is not raw-string exact match.** The test-output grader extracts the assertion's right-hand side, evaluates it, parses the expected JSON value, and compares values. Execution grading also uses executable Python expressions/equality rather than simply comparing the spelling of two outputs.
6. **Execution candidate handling needs scrutiny.** In the inspected execution grader, predictions containing the input-expression substring are skipped. Unless all are skipped, skipped predictions do not remain in the sample denominator; if all are skipped, the routine constructs all-false grades. This can change the effective per-instance sample count and does not implement a simple "every malformed prediction counts wrong" policy.
7. **Metric units differ across return paths.** The shared generation/test-output helper returns fractions, while the execution helper multiplies its aggregate pass@1 by 100. Per-instance saved grades use fractions. Normalize units explicitly before combining results.

These are implementation observations, not claims that they caused the historical paper results. They are included because reproducing the benchmark's intended metric requires more than running a contemporary default command.

The repository parser currently defaults to **2,000 maximum generation tokens** and a **6-second evaluation timeout**; the execution output checker uses a **3-second** correctness-check call. These current code settings are distinct from the **2-second collection filter** for execution examples. The paper does not fully identify every historical inference cap and runtime setting, so current defaults should not be retroactively labeled as its exact recipe.

**Do not run arbitrary benchmark programs on a shared workstation.** Some serialized private-test formats use a compressed, encoded pickle fallback; unpickling is not a safe structural-inspection step for untrusted data. The repository also evaluates generated expressions and programs. Use a genuinely isolated execution environment, validate dataset provenance, and treat candidate code, input generators, and serialized payloads as untrusted.

## Training / data

### This is an evaluation paper, not a new model-training method

LiveCodeBench evaluates existing models. It introduces no new neural architecture, training objective, optimizer schedule, or benchmark-trained model. The authors state that they do **not train on the collected problems** (Appendix A.1).

Consequently, the relevant recipe is dataset construction, prompting, candidate sampling, checking, and temporal filtering. A model's pretraining and post-training provenance still matters for cutoff selection and interpretation, but the benchmark paper does not provide every evaluated model's complete training corpus.

The study reports **18 base models and 34 instruction-tuned models**, for **52 total** (Sections 1 and 4). Base models are primarily used for generation because the additional tasks require following structured instructions. Appendix Table 6 nevertheless includes some base-model execution entries; do not treat the prose restriction as a guarantee that every appendix row follows it.

### Dataset statistics in arXiv v2

The complete Table 1 is:

| Population | Total | Easy | Medium | Hard | Average tests |
|---|---:|---:|---:|---:|---:|
| LCB, May 2023-May 2024 | 511 | 182 | 206 | 123 | 17.0 |
| LCB, September 2023-May 2024 | 349 | 125 | 136 | 88 | 18.0 |
| AtCoder | 267 | 99 | 91 | 77 | 15.6 |
| LeetCode | 235 | 79 | 113 | 43 | 19.0 |
| Codeforces | 9 | 4 | 2 | 3 | 11.1 |
| LCB-Easy | 182 | 182 | 0 | 0 | 16.1 |
| LCB-Medium | 206 | 0 | 206 | 0 | 17.4 |
| LCB-Hard | 123 | 0 | 0 | 123 | 18.0 |

*Source: Table 1. Average test counts are rounded source values; they should not be multiplied into an asserted exact total test count.*

The first row sums across platforms and difficulty strata. The post-August window removes **162** generation problems from the full collection and retains about **68.30%**; this is arithmetic from Table 1, not a separate model result.

The scenario populations are:

| Scenario | Full v2 population | Final restricted population stated in Section 7 |
|---|---|---|
| Code generation | 511 problems | 349 instances |
| Self-repair | Same 511 problems / generated trajectories | 349 instances |
| Code execution | 479 samples from 85 problems | 188 instances |
| Test output prediction | 442 instances from 181 problems | 254 instances |

*Full counts: Section 3.3 and Appendix A.3. Restricted counts: Section 7. The latter uses "problems" loosely; execution and output-prediction rows are derived instances, not necessarily distinct source problems.*

Do not assume the four scenarios have identical denominators merely because they originate from related contest data.

### Later releases are not the arXiv v2 dataset

The inspected official README lists:

| Generation release tag | Coverage end, starting May 2023 | Problems |
|---|---|---:|
| `release_v1` | March 2024 | 400 |
| `release_v2` | May 2024 | 511 |
| `release_v3` | July 2024 | 612 |
| `release_v4` | September 2024 | 713 |
| `release_v5` | January 2025 | 880 |
| `release_v6` | April 2025 | 1,055 |

*Source: the pinned official README's release list. This is a list of documented releases, not a claim that v6 is the newest available dataset at reading time.*

Later cumulative releases and interval-only tags answer different questions. A score on all of `release_v5` is not the same as a score only on problems newly added in that release, nor is it comparable by name alone with a v2 score.

### Prompting and inference recipe

| Condition | Paper's setup |
|---|---|
| Common sampling | Ten candidates per instance; temperature 0.2; top-$p$ 0.95 (Section 4). |
| Instruction-model generation | Zero-shot; appropriate functional or stdin format (Section 4.1). |
| Base-model generation | One fixed demonstration for the relevant interface (Section 4.1). |
| Repair | Failed original candidate plus feedback; one repair per trajectory; retained original successes (Sections 2 and 4.1; inspected runner). |
| Direct execution prediction | Two-shot prompt (Section 4.1). |
| CoT execution prediction | One-shot prompt with detailed intermediate execution steps (Section 4.1). |
| Test output prediction | Zero-shot assertion completion (Section 4.1). |
| Model inference | API calls for closed models and vLLM for open models (Section 4). |

The CoT comparison changes demonstration content **and count**, not just one sentence in an otherwise identical prompt. An observed difference should not be attributed solely to an abstract property of "reasoning."

Several appendix rows specify **`n=1`** for Gemini-Pro-1.5 April. Preserve this exception instead of saying every individual reported model row necessarily used ten candidates.

### Provenance, access, and reuse

Appendix A.1 discusses the authors' collection of publicly visible contest material for academic use and their rationale for reuse. That discussion is not a blanket license grant from every original platform. A downstream user must check applicable platform terms, dataset licensing, and permitted redistribution independently.

The official repository and dataset cards are useful starting points, but their different age and update cadence can leave stale summaries. In particular:

- The arXiv abstract page says **400** problems, while the v2 PDF abstract says **over 500** and Table 1 gives **511**.
- Section 7 still refers to "over 400" problems and an older May-February coverage description, while elsewhere using the updated 511/349 totals.
- The later ICLR proceedings abstract describes a collection of **over 600** problems through August 2024.

This recap uses the v2 PDF's detailed counts, while retaining those source-version differences explicitly.

## Results

### 1. Temporal evaluation reveals suspicious score discontinuities

![Original Figure 1, generation panel: model scores on LeetCode problems grouped by release month, with release/cutoff boundaries marked.](_assets/benchmark_2024_livecodebench/time-window-contamination.png)

*Original Figure 1, code-generation panel. The plotted months run from May 2023 to February 2024, even though v2's full collection extends through May 2024. The DeepSeek-Instruct curve declines near its release boundary, and GPT-4o declines near its stated cutoff. Monthly cohorts differ in their problems, so the plot is a contamination diagnostic, not a controlled intervention that proves the cause of every score change.*

Section 5.1 reports:

- DeepSeek models show a sharp decline on LeetCode problems after **August 2023**, near their September release.
- GPT-4o shows a decline on problems released since **November 2023**, its stated cutoff boundary.
- DeepSeek-Base-33B goes from approximately **60 pass@1** on May problems to approximately **0** on September LeetCode problems.
- Codestral scores **36.5** on May 2023-January 2024 problems and **28.3** on problems since February 2024, an **8.2-point** difference.

The authors find relatively smoother AtCoder behavior and no similarly dramatic discontinuities for several other models (Figures 11-12). This platform specificity strengthens their suspicion of LeetCode exposure.

However, different monthly problem difficulty, small cohort sizes, model-specific prompting, and training-distribution shifts are alternative contributors. Time-segmented evaluation reduces risk of direct exact-problem exposure; a discontinuity alone does not prove which training examples were used.

**Shared-window caveat:** Section 5.2 uses problems released since September 2023 to address DeepSeek's cutoff. That window is **not necessarily fresh for GPT-4o**, whose stated cutoff is later. A contemporary fair comparison must choose a common window appropriate to all evaluated models, not blindly reuse the paper's September filter.

### 2. Numerical appendix results: generation

The following selected rows reproduce Appendix **Table 3**. All scores are percentages of estimated pass@1; Easy/Medium/Hard are the source table's strata.

| Model | Easy | Medium | Hard | Total |
|---|---:|---:|---:|---:|
| Claude-2 | 61.80 | 4.90 | 0.20 | 22.30 |
| Claude-3-Haiku | 63.00 | 4.30 | 1.10 | 22.80 |
| Claude-3-Opus | 78.80 | 16.30 | 3.20 | 32.80 |
| Claude-3-Sonnet | 67.60 | 6.20 | 1.10 | 25.00 |
| CodeLlama-7b-Base | 19.00 | 0.40 | 0.00 | 6.50 |
| CodeLlama-34b-Base | 32.20 | 1.80 | 0.10 | 11.40 |
| CodeLlama-70b-Ins | 7.80 | 0.60 | 0.00 | 2.80 |
| CodeQwen15-7B | 40.40 | 4.80 | 0.00 | 15.10 |
| CodeQwen15-7B-Chat | 39.20 | 13.10 | 0.50 | 17.60 |
| Codestral-Latest | 69.00 | 18.70 | 0.90 | 29.50 |
| DSCoder-1.3b-Base | 17.30 | 0.70 | 0.00 | 6.00 |
| DSCoder-1.3b-Ins | 22.90 | 1.50 | 0.00 | 8.10 |
| DSCoder-6.7b-Base | 34.30 | 1.40 | 0.10 | 11.90 |
| DSCoder-6.7b-Ins | 46.40 | 5.80 | 0.70 | 17.60 |
| DSCoder-33b-Base | 39.40 | 2.30 | 0.00 | 13.90 |
| DSCoder-33b-Ins | 55.60 | 9.00 | 0.70 | 21.80 |
| GPT-3.5-Turbo-0125 | 56.80 | 10.80 | 0.10 | 22.60 |
| GPT-4-0613 | 78.40 | 21.20 | 2.30 | 33.90 |
| GPT-4-Turbo-1106 | 84.40 | 24.00 | 0.50 | 36.30 |
| GPT-4-Turbo-2024-04-09 | 85.30 | 33.00 | 5.10 | 41.10 |
| GPT-4O-2024-05-13 | 88.30 | 33.20 | 4.20 | 41.90 |
| Gemini-Flash-1.5-May | 68.10 | 12.60 | 2.70 | 27.80 |
| Gemini-Pro-1.5-May | 76.00 | 19.40 | 3.50 | 33.00 |
| LLama3-8b-Base | 32.90 | 1.50 | 0.00 | 11.50 |
| LLama3-8b-Ins | 38.60 | 3.50 | 0.50 | 14.20 |
| LLama3-70b-Base | 52.20 | 3.20 | 0.60 | 18.60 |
| LLama3-70b-Ins | 60.70 | 15.80 | 1.40 | 26.00 |
| MagiCoderS-DS-6.7B | 49.20 | 7.50 | 0.00 | 18.90 |
| Mistral-Large | 60.20 | 10.90 | 0.90 | 24.00 |
| Mixtral-8x22B-Ins | 59.80 | 12.70 | 0.00 | 24.20 |
| Phind-34B-V2 | 53.40 | 4.70 | 0.10 | 19.40 |
| StarCoder2-3b | 28.20 | 0.70 | 0.00 | 9.60 |
| StarCoder2-7b | 29.90 | 1.20 | 0.00 | 10.40 |
| StarCoder2-15b | 37.30 | 2.20 | 0.00 | 13.20 |

*Source: Appendix Table 3. Selected to cover leading API models, representative base/instruction comparisons, model scale, and named comparisons in the main text. These are historical model versions, not current provider rankings.*

The large Easy-to-Hard drop is itself important: good Easy performance does not imply robust solution of hard competition problems. Model scale alone also does not guarantee monotonic improvements across every architecture, prompt, and post-training variant.

**Population inconsistency:** the table's total cannot be reconstructed from its difficulty scores using either Table 1 population. For example, using GPT-4o's rounded strata and the **full 511-task** distribution,

$$
\frac{182(88.3)+206(33.2)+123(4.2)}{511}
\approx 45.844.
$$

Using the **349-task** post-August counts instead gives

$$
\frac{125(88.3)+136(33.2)+88(4.2)}{349}
\approx 45.623.
$$

Neither equals the **41.9** total printed in Table 3. The table does not identify enough population or aggregation detail to resolve this. Treat its values as **Appendix Table 3 values**, not verified fresh-window scores simply because Section 5.2 says later results use the September window. Small per-stratum rounding cannot account for this difference, and this calculation does not establish which population the authors actually used.

### 3. Numerical appendix results: repair

Selected rows of Appendix **Table 4**, using the combined initial-or-repaired correctness metric:

| Model | Easy | Medium | Hard | Total |
|---|---:|---:|---:|---:|
| Claude-2 | 66.20 | 10.30 | 0.40 | 25.60 |
| Claude-3-Haiku | 66.50 | 8.70 | 2.50 | 25.90 |
| Claude-3-Opus | 83.10 | 23.70 | 6.70 | 37.80 |
| Claude-3-Sonnet | 72.60 | 11.80 | 2.20 | 28.90 |
| CodeLlama-34b-Ins | 31.50 | 3.50 | 1.80 | 12.30 |
| Codestral-Latest | 72.50 | 25.90 | 3.30 | 33.90 |
| DSCoder-1.3b-Ins | 29.50 | 2.10 | 0.00 | 10.60 |
| DSCoder-6.7b-Ins | 49.90 | 5.70 | 1.10 | 18.90 |
| DSCoder-33b-Ins | 60.70 | 8.10 | 1.50 | 23.40 |
| GPT-3.5-Turbo-0125 | 59.30 | 11.90 | 0.50 | 23.90 |
| GPT-4-0613 | 79.30 | 25.00 | 2.40 | 35.60 |
| GPT-4-Turbo-1106 | 86.90 | 36.90 | 4.00 | 42.60 |
| GPT-4-Turbo-2024-04-09 | 88.70 | 39.70 | 8.40 | 45.60 |
| GPT-4O-2024-05-13 | 92.60 | 46.40 | 8.20 | 49.10 |
| Gemini-Flash-1.5-May | 73.40 | 16.40 | 4.40 | 31.40 |
| Gemini-Pro | 53.80 | 9.40 | 0.20 | 21.10 |
| Gemini-Pro-1.5-April (n=1) | 71.80 | 19.40 | 5.50 | 32.20 |
| Gemini-Pro-1.5-May | 84.80 | 30.10 | 7.30 | 40.70 |
| LLama3-8b-Ins | 47.10 | 6.10 | 0.00 | 17.70 |
| LLama3-70b-Ins | 69.60 | 19.00 | 1.80 | 30.10 |
| MagiCoderS-DS-6.7B | 50.60 | 8.60 | 0.00 | 19.70 |
| Mistral-Large | 71.20 | 15.60 | 3.60 | 30.10 |
| Phind-34B-V2 | 62.00 | 6.50 | 0.90 | 23.10 |

*Source: Appendix Table 4. Keep the table's population/version ambiguity from the preceding subsection in mind when computing cross-table gains.*

The main text reports GPT-4-Turbo's Medium score increasing **24.5% to 36.9%**, while Gemini-Pro increases **8.5% to 9.4%** (Section 5.2). Table 3's GPT-4-Turbo-1106 Medium entry is instead **24.0%**. The recap preserves both reported values rather than replacing the text with a manufactured matched comparison.

Another warning is CodeLlama-34b-Ins: Table 3 reports **12.4 total**, whereas Table 4 reports **12.3**. Under the intended paired, preserve-original-success repair metric, a lower combined score is impossible without changed grading, population, or run behavior. The small difference may reflect independent evaluations or source inconsistency, but the paper does not establish its exact cause.

The broader trend is that feedback helps many models, with much larger gains for some strong API models. It does not establish a universal repair rate, and it does not mean every initially wrong candidate is fixed.

### 4. Numerical appendix results: predicting test outputs

Selected rows of Appendix **Table 5**:

| Model | Pass@1 |
|---|---:|
| Claude-2 | 32.70 |
| Claude-3-Haiku | 32.90 |
| Claude-3-Opus | 58.70 |
| Claude-3-Sonnet | 34.10 |
| CodeLlama-13b-Ins | 24.40 |
| CodeLlama-34b-Ins | 23.00 |
| CodeLlama-70b-Ins | 16.10 |
| Codestral-Latest | 41.80 |
| DSCoder-1.3b-Ins | 12.50 |
| DSCoder-6.7b-Ins | 26.50 |
| DSCoder-33b-Ins | 28.30 |
| GPT-3.5-Turbo-0125 | 35.40 |
| GPT-4-0613 | 52.90 |
| GPT-4-Turbo-1106 | 55.70 |
| GPT-4-Turbo-2024-04-09 | 66.10 |
| GPT-4O-2024-05-13 | 68.90 |
| Gemini-Flash-1.5-May | 38.10 |
| Gemini-Pro | 29.50 |
| Gemini-Pro-1.5-April (n=1) | 49.60 |
| Gemini-Pro-1.5-May | 44.80 |
| LLama3-8b-Ins | 24.40 |
| LLama3-70b-Ins | 41.40 |
| MagiCoderS-DS-6.7B | 27.10 |
| Mistral-Large | 46.50 |
| Mixtral-8x22B-Ins | 44.70 |
| Phind-34B-V2 | 27.20 |

*Source: Appendix Table 5; percentages, not full-code generation scores.*

These results separate intended-behavior reasoning from source synthesis. For example, Mistral-Large's output-prediction result is relatively strong compared with its generation result. But the tasks have different input information and instance populations, so a larger percentage is not automatically evidence that one task is easier in a controlled sense.

The main text highlights Claude-3-Opus beating GPT-4-Turbo at test prediction; Table 5 supports that against **GPT-4-Turbo-1106** (**58.7 versus 55.7**) but not against the **April 2024** variant (**66.1**). Model-version names must not be collapsed into a generic "GPT-4-Turbo" when repeating the comparison.

### 5. Numerical appendix results: execution with and without CoT

Selected rows of Appendix **Table 6**:

| Model | Direct pass@1 | CoT pass@1 |
|---|---:|---:|
| Claude-2 | 31.50 | 43.80 |
| Claude-3-Haiku | 0.70 | 28.30 |
| Claude-3-Opus | 36.50 | 80.10 |
| Claude-3-Sonnet | 29.30 | 39.40 |
| Cllama-13b-Ins | 23.50 | 14.10 |
| Cllama-34b-Ins | 28.90 | 24.50 |
| Cllama-7b-Ins | 20.60 | 14.20 |
| CodeLlama-70b-Ins | 31.20 | n/a |
| Codestral-Latest | 37.90 | 41.80 |
| DSCoder-1.3b-Base | 19.00 | 13.40 |
| DSCoder-1.3b-Ins | 18.10 | 17.00 |
| DSCoder-6.7b-Base | 23.50 | 25.10 |
| DSCoder-6.7b-Ins | 23.10 | 23.80 |
| DSCoder-33b-Base | 29.90 | 29.10 |
| DSCoder-33b-Ins | 26.60 | 31.70 |
| GPT-3.5-Turbo-0301 | 33.90 | 34.80 |
| GPT-4-0613 | 44.30 | 64.80 |
| GPT-4-Turbo-1106 | 40.50 | 83.60 |
| GPT-4-Turbo-2024-04-09 | 45.90 | 83.80 |
| GPT-4O-2024-05-13 | 39.10 | 91.00 |
| Gemini-Flash-1.5-May | 21.40 | 57.10 |
| Gemini-Pro | 27.70 | 37.40 |
| Gemini-Pro-1.5 (April) (n=1) | 30.30 | 64.40 |
| Gemini-Pro-1.5-May | 42.10 | 72.10 |
| LLama3-8b-Ins | 18.40 | 29.40 |
| LLama3-70b-Ins | 29.60 | 55.50 |
| MagiCoderS-CL-7B | 21.20 | n/a |
| MagiCoderS-DS-6.7B | 27.20 | n/a |
| Mistral-Large | 36.60 | 54.40 |
| Phind-34B-V2 | 26.90 | n/a |

*Source: Appendix Table 6. The table uses the spelling `Cllama` for three rows; retained here to match the source. Cells shown as n/a are printed as **-1.00** in the source table, not valid negative pass rates.*

CoT has a large positive effect for several API models, including GPT-4o's **39.1 to 91.0** and Claude-3-Opus's **36.5 to 80.1**. It can hurt other models: Cllama-13b-Ins decreases **23.5 to 14.1**, and DeepSeek-1.3b-Base decreases **19.0 to 13.4** (Table 6).

The results demonstrate model- and prompt-dependent execution reasoning. They do not show that verbal reasoning invariably improves correctness or that the generated reasoning faithfully describes internal computation.

### 6. Scenario correlations are high, but rankings and gaps change

![Original Figure 13: correlation matrix between generation, repair, test-output prediction, and execution performance.](_assets/benchmark_2024_livecodebench/scenario-correlations.png)

*Original Figure 13. High score correlations indicate related abilities, but they do not make the four scenarios redundant. The repair metric retains initial generation successes by design, so its particularly high correlation with generation is partly structurally expected.*

The six distinct off-diagonal correlations in the figure are:

| Scenario pair | Correlation |
|---|---:|
| Generation / repair | 0.98 |
| Generation / test output prediction | 0.91 |
| Generation / execution | 0.89 |
| Repair / test output prediction | 0.95 |
| Repair / execution | 0.94 |
| Test output prediction / execution | 0.96 |

*Source: Figure 13; Section 5.2 highlights the 0.98, 0.96, and 0.89 entries and says correlations exceed 0.88.*

Correlations do not fix ranking order, nor do they establish causality between capabilities. Distinct task populations and aggregate model quality can also generate strong correlations.

### 7. HumanEval performance transfers imperfectly

![Original Figure 5: model pass@1 on LCB-Easy versus HumanEval+, showing differently aligned model groups.](_assets/benchmark_2024_livecodebench/humaneval-transfer.png)

*Original Figure 5. The benchmark comparison uses **HumanEval+**, with expanded tests, rather than treating original HumanEval scores as identical. Some fine-tuned open models have much better HumanEval+ scores than their LCB-Easy scores. The shaded regions are qualitative groupings, not a formal contamination classifier.*

Section 5.2 reports a correlation of **0.72** between HumanEval+ and LCB-Easy. It cites DeepSeek-Instruct-1.3B scoring **59.8%** on HumanEval+ but **26.3%** on LCB-Easy. Base models and many closed models cluster nearer to the equal-score diagonal, while several fine-tuned open models perform disproportionately well on HumanEval+.

This supports concern about specialization or overfitting to familiar benchmark distributions. It does not independently prove that a particular model trained directly on HumanEval test solutions. Domain difficulty, prompt conventions, and post-training data diversity are also relevant.

The **26.3%** cited in the text differs from Table 3's **22.90%** Easy score for DSCoder-1.3b-Ins. These values should be quoted with their source locations, not merged into one claimed common run.

### 8. Post-training, scale, and model-family comparisons

The main text reports code-generation totals of **28.3**, **23.6**, and **21.0** for Llama3-Instruct-70B, DeepSeek-Instruct-33B, and Phind-34B, with gains over their base models of **8.2**, **7.3**, and **9.5 points** respectively (Section 5.2).

Appendix Table 3 instead reports **26.0**, **21.8**, and **19.4** for those instruction models. This is another reason to preserve **main-text results and appendix-table results as distinct snapshots** rather than fabricate a single clean leaderboard.

The qualitative findings are:

- Llama3 and DeepSeek base models outperform the tested CodeLlama and StarCoder2 base families in many comparisons.
- Good post-training improves generation performance but can create a larger gap between a familiar benchmark and fresh contest problems.
- Larger fine-tuned open models can approach some API models, while the strongest API versions lead many reported scenarios.
- Relative gaps can widen for repair and output reasoning, not just generation.

The paper also observes that GPT-4-Turbo uses **19.5 times** as many comment tokens as GPT-4 in generated code (Section 5.2). This is a descriptive correlation with readable/planned code, not an ablation proving comments cause better solutions.

Other main-text comparisons include DeepSeek-Instruct-33B trailing GPT-4-Turbo by **4.3 points** on HumanEval+ versus **16.2 points** on LCB generation, and relative leads of **96%** and **134%** on test prediction and CoT execution (Section 5.2). These refer to that section's comparison snapshot; they should not be recomputed by mixing newer appendix model variants.

### 9. Statistical resolution and score uncertainty

Section 7 estimates **1-1.5 percentage points** of generation-score variation by bootstrapping sets of **349 problems** from the **511-problem** collection. Newer cutoff dates yield smaller fresh windows, making fine-grained rankings less stable.

The estimate is an empirical sampling-variation statement, not a universal confidence interval for every model pair. Problems can share algorithms, contest structure, and derived instances; execution and output prediction have additional within-problem dependence.

A simple way to describe uncertainty is to bootstrap **source problems**, carrying all their derived instances together, then recompute the score difference on paired model results. This is a methodological recommendation, not an additional reported experiment.

The inspected README separately warns that time limits can produce small score changes, reported as **less than 0.5 points**, and suggests adjusting evaluator parallelism or timeouts when variation is substantial. Runtime variation is different from problem-sampling variation.

## Limitations & follow-ups

### Freshness is a property of a particular evaluation

A public problem set does not remain contamination-free by virtue of its name. Models trained later can see old LiveCodeBench statements and solutions, and benchmarks can become fine-tuning targets. A valid freshness claim requires a pinned model version, a credible cutoff, a suitable window, and controls on retrieval/tool use during inference.

Temporal filters also do not eliminate algorithmic overlap. A new problem can reuse a standard technique, and contamination analysis should not mistake learning that technique for memorizing the exact task.

### Broader than generation, narrower than software engineering

The benchmark evaluates Python contest reasoning. It does not establish ability in other languages or in repository-scale work, user-facing applications, long-term maintenance, or security-sensitive development. Section 7 explicitly recommends domain-specific follow-up evaluations.

Execution is deliberately simplified through length, operation, input, and step-count filters. Test-output prediction uses short example inputs. Success on these subsets should not be extrapolated to arbitrary program execution or comprehensive test generation.

### Test quality and reference correctness remain assumptions

Generated input generators can miss corner cases or misunderstand constraints. Reference solutions can have defects. Stronger tests reduce false acceptance but do not provide a formal proof of correctness, and a lite release's pruned tests can alter which programs pass.

Repair scores additionally depend on which failure is shown and how much expected-output information is exposed. Comparing a repair score with generation without reporting this added information is misleading.

### Prompt and extraction robustness

The authors do little model-specific prompt optimization beyond format adjustments (Section 7). A model can lose points through malformed outputs, missing delimiters, incompatible interfaces, or unsuitable CoT demonstrations rather than purely algorithmic inability.

The current runner, dataset loaders, metric units, and execution-grade denominator differ in important details across scenarios. These should be audited for a reproduction, but this recap does not modify the upstream evaluator or execute its generated code.

### Source-version discrepancies should remain visible

The arXiv page, PDF, project page, later proceedings, current README, main-text comparisons, and appendix tables are not one immutable experiment. The v2 document contains several stale or inconsistent counts and scores.

In particular, the appendix's difficulty-weighted totals raise a concrete population question, and the September-window rule is not universally fresh for all later models. A reliable report should identify which source table it quotes and avoid converting an ambiguous historical table into a claimed strictly uncontaminated leaderboard.

### Related work and useful next directions

- **[Codex/HumanEval](benchmark_2021_codex-humaneval.md)** explains functional pass@$k$ and the static benchmark that LiveCodeBench challenges. Its expanded-test descendant [EvalPlus](https://arxiv.org/abs/2305.01210) strengthens correctness checks without by itself guaranteeing freshness.
- **[MBPP](benchmark_2021_mbpp-program-synthesis.md)** already separates synthesis, dialogue repair, and execution prediction. LiveCodeBench adds recurring temporal refresh and a contest-derived task distribution; the sampling metrics differ.
- **[CRUXEval](https://arxiv.org/abs/2401.03065)** supplies a direct antecedent for execution-based code reasoning. Comparing it with LiveCodeBench requires accounting for different construction and filtering criteria.
- **[CodeT](https://arxiv.org/abs/2207.10397)** connects generated tests to program selection. LiveCodeBench's fixed-input output prediction isolates only part of that broader workflow.
- **[AlphaCodium](https://arxiv.org/abs/2401.08500)** combines reasoning, test generation, code generation, and repair in a workflow. LiveCodeBench instead measures several of those capabilities separately.
- **[BigCodeBench](https://arxiv.org/abs/2406.15877)** is a complementary direction toward broader programming-task demands; its scores should not be presented as interchangeable with contest pass@1.
- **[Chain-of-thought prompting](reasoning_2022_chain-of-thought.md)** and **[self-consistency](reasoning_2022_self-consistency.md)** help contextualize reasoning and sampling. LiveCodeBench's CoT prompt comparison and functional pass metrics are not identical to self-consistency voting.

## Links

- **arXiv:** [abstract, v2](https://arxiv.org/abs/2403.07974v2) | [HTML, v2](https://arxiv.org/html/2403.07974v2) | [PDF, v2](https://arxiv.org/pdf/2403.07974v2).
- **Code:** [official repository](https://github.com/LiveCodeBench/LiveCodeBench) | [inspected pinned snapshot](https://github.com/LiveCodeBench/LiveCodeBench/tree/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24).
- **Metric implementation:** [pass@k helper](https://github.com/LiveCodeBench/LiveCodeBench/blob/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24/lcb_runner/evaluation/pass_k_utils.py) | [date-window scoring](https://github.com/LiveCodeBench/LiveCodeBench/blob/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24/lcb_runner/evaluation/compute_scores.py) | [execution metrics](https://github.com/LiveCodeBench/LiveCodeBench/blob/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24/lcb_runner/evaluation/compute_code_execution_metrics.py) | [test-output metrics](https://github.com/LiveCodeBench/LiveCodeBench/blob/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24/lcb_runner/evaluation/compute_test_output_prediction_metrics.py).
- **Hugging Face:** [generation lite](https://huggingface.co/datasets/livecodebench/code_generation_lite) | [original generation](https://huggingface.co/datasets/livecodebench/code_generation) | [execution](https://huggingface.co/datasets/livecodebench/execution) | [test prediction](https://huggingface.co/datasets/livecodebench/test_generation). The inspected execution loader uses the separately named [execution-v2](https://huggingface.co/datasets/livecodebench/execution-v2).
- **Project page:** [LiveCodeBench](https://livecodebench.github.io/) | [leaderboard](https://livecodebench.github.io/leaderboard.html). Project summaries and leaderboard populations may differ from the arXiv v2 experiment.
- **Blog posts:** no additional blog used as a factual source.
- **Talks / videos:** no additional source used.
- **OpenReview / venue page:** [ICLR 2025 proceedings abstract](https://proceedings.iclr.cc/paper_files/paper/2025/hash/94074dd5a072d28ff75a76dabed43767-Abstract-Conference.html) | [proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/94074dd5a072d28ff75a76dabed43767-Paper-Conference.pdf). The proceedings cover a later expanded collection.
- **Papers-with-Code:** not used as a source.
- **Related / successor papers:** [HumanEval](benchmark_2021_codex-humaneval.md); [MBPP](benchmark_2021_mbpp-program-synthesis.md); [EvalPlus](https://arxiv.org/abs/2305.01210); [CRUXEval](https://arxiv.org/abs/2401.03065); [CodeT](https://arxiv.org/abs/2207.10397); [AlphaCodium](https://arxiv.org/abs/2401.08500); [BigCodeBench](https://arxiv.org/abs/2406.15877); [chain-of-thought](reasoning_2022_chain-of-thought.md); [self-consistency](reasoning_2022_self-consistency.md).
- **BibTeX, arXiv version:**

```bibtex
@misc{jain2024livecodebench,
  title={LiveCodeBench: Holistic and Contamination Free Evaluation of
    Large Language Models for Code},
  author={Naman Jain and King Han and Alex Gu and Wen-Ding Li
    and Fanjia Yan and Tianjun Zhang and Sida I. Wang
    and Armando Solar-Lezama and Koushik Sen and Ion Stoica},
  year={2024},
  eprint={2403.07974},
  archivePrefix={arXiv},
  primaryClass={cs.SE},
  url={https://arxiv.org/abs/2403.07974}
}
```
