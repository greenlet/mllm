# MMLU-Pro: A More Robust and Challenging Benchmark - Wang et al., 2024

> **arXiv:** [2406.01574v6](https://arxiv.org/abs/2406.01574v6), revised 6 November 2024; first posted 3 June 2024.  
> **Venue:** NeurIPS 2024, Datasets and Benchmarks Track, Spotlight.  
> **Authors:** Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, Wenhu Chen.  
> **Affiliations:** University of Waterloo, University of Toronto, Carnegie Mellon University.  
> **Primary sources:** [versioned HTML](https://arxiv.org/html/2406.01574v6), [versioned PDF](https://arxiv.org/pdf/2406.01574v6), [paper-era evaluation code](https://github.com/TIGER-AI-Lab/MMLU-Pro/tree/9d76f910aa77ca94e895871a78cda9e938cd2ae5), and the [official dataset](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro).

## TL;DR

MMLU-Pro rebuilds [MMLU](benchmark_2020_mmlu-multitask-understanding.md) into a harder, more reasoning-oriented examination suite with **12,032 questions across 14 disciplines**, typically offering **ten answer choices** rather than four (Section 3; Table 5). It filters easy questions, adds difficult STEM material, generates additional distractors, and uses model-assisted expert review to remove defective questions and misleadingly valid distractors. In the original study, GPT-4o scores **72.6%**, versus **53.5%** with direct answering, while the best open-weight model in Table 2 reaches **56.2%**; prompt-induced score ranges are usually around **2 percentage points**, compared with **4-5 points** on MMLU (Tables 2-3; Section 6.3). This is a new benchmark and evaluation protocol, not simply MMLU with six extra options: question selection, sources, category boundaries, prompting, parsing, and later dataset corrections all affect comparability.

## Problem & motivation

### MMLU was becoming less discriminative

The original MMLU broadened evaluation from narrow linguistic tasks to many academic subjects. By early-to-mid 2024, frontier model scores were concentrated near the upper end of that benchmark.

The introduction cites GPT-4's **86.4%** result and several subsequent frontier systems around **86-87%**, with GPT-4o at **87.4%** in its cited release evaluation. These are historical motivating figures, not the paper's own matched comparison: its experimental tables and figures contain different values under their own protocols.

When multiple systems occupy a narrow score interval, small differences in instructions, scoring, or dataset noise can influence their ordering. The authors seek an evaluation with more remaining headroom and larger separations between models.

### Four choices permit comparatively easy elimination

A four-option question has three distractors and a **25%** uniform-guess baseline. A model may sometimes answer by eliminating implausible choices without solving the underlying problem.

A ten-option question has nine distractors: **three times as many distractors**, not three times as many total choices. The uniform-guess baseline for that individual question is **10%**.

The paper hypothesizes that a larger set of plausible alternatives makes shallow answer elimination less effective. The quality of those alternatives matters: six nonsensical choices would not create the same challenge as six credible near-misses.

### More factual coverage is not automatically more reasoning

The authors distinguish knowledge-driven questions from questions requiring deliberate multi-step reasoning or calculation. Original MMLU already contains reasoning tasks, but MMLU-Pro deliberately increases their prevalence, especially through added college-level STEM problems.

This is an empirical design goal rather than a clean separation between "knowledge" and "reasoning." Most difficult examination questions require both, and a model can perform well through multiple mechanisms.

### Errors constrain what an evaluation can measure

An incorrect answer key, missing information, or a distractor that is also correct can penalize a capable model. Such errors create an artificial ceiling and make close model comparisons less meaningful.

MMLU-Pro therefore treats question repair and distractor verification as central parts of benchmark construction, not merely post-processing.

## Key idea

### Change the question population and the answer space together

The construction pipeline combines four interventions:

1. **Difficulty filtering:** remove original MMLU questions answered correctly by a majority of an eight-model screening panel.
2. **Question enrichment:** incorporate harder problems from the STEM Website, TheoremQA, and SciBench.
3. **Option augmentation:** expand four-choice questions to ten-choice questions using GPT-4-Turbo.
4. **Expert review:** remove unsuitable questions and eliminate distractors that are actually valid answers.

These are coupled changes. The resulting score decrease cannot be attributed solely to the number of answer options.

### Variable-size multiple choice

Represent item $i$ as

$$
x_i=(q_i,O_i,g_i,s_i),
\qquad
O_i=(o_{i,1},\ldots,o_{i,K_i}),
$$

where $q_i$ is the question, $O_i$ is the option list, $K_i$ is its length, $g_i$ is the discipline, and $s_i$ records the source. Its correct index is $y_i\in\{1,\ldots,K_i\}$.

The target is ten options, but review removes invalid distractors. Section 3.2 reports that **83%** of questions have ten options, **17%** have fewer, and the mean number of options is **9.47**.

Consequently, a uniform guesser's expected pooled accuracy is

$$
B_{\mathrm{guess}}
=
\frac1N\sum_{i=1}^{N}\frac1{K_i},
$$

where $N$ is the number of evaluated items. It is not necessarily 10%, and it is not generally equal to the inverse mean option count:

$$
\frac1N\sum_i\frac1{K_i}
\ge
\frac1{\frac1N\sum_iK_i}.
$$

Equality holds when every item has the same number of options; otherwise the inverse-mean shortcut understates the uniform-guess baseline.

For example, one four-option and one ten-option item give a **17.5%** expected guessing score, not $1/7$. This is a derived illustration, not an observed MMLU-Pro baseline.

### Generate reasoning, then extract the answer

The principal evaluation prompts a frozen language model with discipline-specific worked examples and asks it to reason before producing a final answer letter:

$$
r_i\sim P_\theta(\,\cdot\mid P_i^{(k)}),
\qquad
\widehat y_i=E(r_i),
$$

where $\theta$ is the fixed model, $P_i^{(k)}$ is a prompt containing $k$ demonstrations, $r_i$ is the generated response, and $E$ is the answer-extraction procedure.

In these equations, extraction includes mapping the returned letter to its one-based option index. The evaluator normally stores the equivalent letter representation.

This differs from original MMLU's GPT-3 evaluator, which compares next-token probabilities for A/B/C/D. The reasoning text is not itself graded for correctness in MMLU-Pro's final accuracy score.

![Original Figure 1: MMLU versus MMLU-Pro performance, prompt sensitivity, and CoT benefit](_assets/benchmark_2024_mmlu-pro/benchmark-comparison.png)

*Original Figure 1. The three panels summarize the intended changes: lower and more separated model scores, reduced variability over the tested prompts, and larger benefits from generated chain-of-thought reasoning. Each panel describes the paper's tested systems and settings, not an invariant of every future model.*

## How it works

### 1. Merge 57 subject labels into 14 disciplines

MMLU-Pro consolidates the original MMLU's finer-grained subjects into Biology, Business, Chemistry, Computer Science, Economics, Engineering, Health, History, Law, Math, Other, Philosophy, Physics, and Psychology.

The purpose is to evaluate broad domains without maintaining all the original school-level subject divisions. This also means a category score is not a direct replacement for a similarly named original MMLU subject.

The final dataset is not a balanced sample across disciplines or sources. A pooled score gives larger disciplines more weight.

### 2. Remove questions that are too easy for the screening panel

Section 3.2 uses eight models:

- Llama-2-7B and Llama-2-7B-Chat;
- Llama-2-13B and Llama-2-13B-Chat;
- Mistral-7B;
- Gemma-7B;
- Yi-6B and Yi-6B-Chat.

For original question $i$, define the panel count

$$
h_i
=
\sum_{m=1}^{8}
\mathbf1[\widehat y_i^{(m)}=y_i].
$$

The filter removes the question when

$$
h_i>4,
$$

that is, **at least five of the eight models** answer correctly. It does not remove every question answered correctly by four models.

The authors report **5,886 removed questions** from a **13,937-question intake**, leaving **8,051** before subsequent review (Appendix A.1, Table 4).

Those are this construction stage's counts. They should not be reconstructed by subtracting 5,886 from an arbitrary later MMLU release. The paper does not fully explain the intake's relationship to every published MMLU split.

This selection intentionally conditions the benchmark on particular models' weaknesses. "Difficult" here means difficult for the panel under the screening setup, not universally difficult for all humans or all model families.

### 3. Add problems from three complementary sources

The added sources are:

- **[STEM Website](https://stemez.com/subjects):** problems with worked solutions, often requiring mathematical derivations or multi-step calculation.
- **[TheoremQA](https://arxiv.org/abs/2305.12524):** theorem-driven questions with short answers that must be converted into a multiple-choice interface.
- **[SciBench](https://arxiv.org/abs/2307.10635):** advanced scientific and college-examination problems.

For solution-based problems, GPT-4-Turbo extracts a short answer suitable for an option. It also proposes three incorrect options to form an initial four-choice question.

Humans compare extracted answers with the source solutions and remove incomplete or incorrect extractions. Converting a worked solution into a short answer is not assumed to be error-free.

The generation model is specifically **GPT-4-turbo-2024-04-09** (Section 3.2, footnote 3), not an unspecified future model named GPT-4-Turbo.

### 4. Generate six additional distractors

For a four-choice item, GPT-4-Turbo is given the question, existing options, and correct answer, and asked for six additional plausible but incorrect alternatives (Appendix A.1, Table 6).

Giving the generator the correct answer is part of *dataset construction*. It is not permission to include that answer in the evaluation prompt.

The goal is semantic plausibility: distractors should force a model to distinguish an actual solution from related but wrong alternatives. Added choices can expose a weak derivation, a mistaken assumption, or a near-correct numerical result.

The paper states that GPT-4-Turbo did not gain an additional advantage from this construction role in the authors' experiments (Section 3.2). That observation is not proof of model-family neutrality or the absence of all generation artifacts.

### 5. Conduct two-phase expert review

**Phase 1: correctness and suitability.** Experts verify the answer and remove questions that are not appropriate for text-only multiple choice. Examples include missing contextual information, required images or tables, proof problems, and questions whose answer cannot be represented adequately by a single short option.

**Phase 2: distractor validity.** Gemini-1.5-Pro examines the options for potentially valid alternatives, and experts review its findings.

The paper calls an option a **false negative** when it was labeled as a distractor even though it is actually a correct answer. This is not a model's ordinary false-negative classification error.

Experts remove such options while preserving the correct answer and the remaining valid distractors. That is why the released task has variable option counts rather than exactly ten everywhere.

The model-assisted step is a screening aid, not the final authority: human review is still responsible for deciding whether the distractor is truly incorrect.

![Original Figure 2: question collection, option augmentation, and expert review pipeline](_assets/benchmark_2024_mmlu-pro/dataset-construction.png)

*Original Figure 2. MMLU filtering and new-source collection feed into option augmentation and review. This construction process changes which questions are tested as well as how many alternatives are offered.*

### 6. Build a five-shot worked-example prompt

For each discipline, the standard prompt includes:

1. An instruction identifying the discipline and requesting step-by-step reasoning.
2. Five worked examples from the discipline's validation subset.
3. The test question and all its actual options.
4. A cue to continue reasoning and finish with an answer letter.

The worked-example rationales draw on Chain-of-Thought Hub material, with extended options and representative demonstrations selected per discipline (Section 4; Appendix A.2).

The local evaluator's initial instruction asks the model to finish with `"the answer is (X)"`, where X is the correct letter. A **self-authored schematic**, not an original examination question, is:

```text
The following are multiple choice questions (with answers) about math.
Think step by step and then finish your answer with "the answer is (X)" ...

Question:
[demonstration question]
Options:
A. [option]
...
J. [option]
Answer: Let's think step by step. [worked reasoning] The answer is (D).

[four more worked examples]

Question:
[test question]
Options:
A. [option]
...
I. [option, if this item has nine choices]
Answer: Let's think step by step.
```

In the pinned local evaluator, the five examples are the first matching validation examples in stored order. They are not retrieved adaptively for each test question.

**Exception in the paper:** Table 2 evaluates Gemini-1.5-Pro and Gemini-1.5-Flash with **zero shots**. The other listed models use five. A claim that every row is a five-shot result would be incorrect.

The inspected repository's generic API path assembles validation examples for its supported models. That later snapshot is therefore not, by itself, proof that its default reproduces the paper's zero-shot Gemini rows.

### 7. Respect generation and context budgets

The paper-era local script uses:

| Setting | Inspected local evaluator |
|---|---|
| Inference engine | vLLM |
| Default demonstrations | Five |
| Temperature | 0 |
| Maximum total model length | 4,096 tokens |
| Maximum new tokens | 2,048 |
| Prompt-fit check | Prompt length strictly less than 2,048 tokens |
| Generation stop string | `Question:` |
| Demonstration reduction | Reduce the number if the prompt is too long |

These are **code-snapshot settings**, not an assertion that every closed API run used the same context or output budget.

For example, the inspected GPT and Claude API branches allow **4,000 output tokens**. They also use different input serialization from the local raw-completion path.

The local script does not add a modern model-specific chat template automatically. Adding one, increasing context, or increasing the response budget can change performance and should be reported as a protocol choice.

The demonstration-reduction loop lacks an explicit failure for a zero-shot prompt that still exceeds the budget. A faithful but robust reimplementation should detect that condition and report it, rather than silently truncating the problem or looping indefinitely.

### 8. Extract a letter from generated text

The pinned local and API evaluators try these patterns in order:

```python
r"answer is \(?([A-J])\)?"
r".*[aA]nswer:\s*([A-J])"
r"\b[A-J]\b(?!.*\b[A-J]\b)"  # with DOTALL
```

The first pattern searches for the first explicit lowercase `answer is` phrase. The second looks for an answer cue. The final fallback takes the last standalone capital letter A-J anywhere in the response.

This is more permissive than the two-stage extraction summarized in Section 4. In particular:

- The first match need not be the model's final revised answer.
- A standalone letter in reasoning text can be mistaken for a final selection.
- Lowercase answer letters are not captured by these A-J patterns.
- An extracted letter can be outside an individual item's shorter option list.
- A response containing no extractable letter remains a parsing failure.

For example, `"The answer is (B). On reconsideration, the answer is (D)."` matches B at the first stage. This is a synthetic parser illustration, not a quoted model result.

Answer extraction is therefore part of the measured system. Keep the raw response and parser version, and audit invalid/extraction-failure rates rather than assuming every parsed letter represents the intended conclusion.

### 9. Specify the fallback policy

Section 4 describes selecting a random available option when extraction fails. The inspected local scorer implements that idea by resetting

```python
random.seed(12345)
```

inside every failed item's scoring branch before drawing an index.

Consequently, failures with the same option count receive the same seeded draw, rather than independent random guesses. The score can depend on the answer-position distribution among parsing failures.

There are also differences between evaluation surfaces:

- The local scorer draws from the item's actual option count.
- The standalone `compute_accuracy.py` comparison draws from a fixed A-J list after reseeding, even if an item has fewer than ten choices.
- The API path initially counts a missing extracted answer as wrong, while its result-reloading function applies the seeded fallback. Report the exact scoring path rather than assuming those intermediate summaries are identical.
- Failed API requests can be omitted from saved responses. Verify completeness against the expected item ids before interpreting an accuracy as a full-test score.

A new evaluation may reasonably count all invalid outputs as wrong instead of guessing. That is a different policy and must be stated explicitly.

### 10. Aggregate per-question correctness

For discipline $g$ with $N_g$ questions,

$$
A_g=\frac1{N_g}
\sum_{i:g_i=g}\mathbf1[\widehat y_i=y_i].
$$

The local evaluator pools correct and incorrect counts:

$$
A_{\mathrm{micro}}
=
\frac{\sum_gN_gA_g}{\sum_gN_g}.
$$

This is not the equal-discipline average

$$
A_{\mathrm{macro}}
=
\frac1{14}\sum_gA_g.
$$

The final score evaluates only the extracted answer. A plausible explanation with the wrong letter is incorrect; an accidental correct letter can score as correct.

### 11. Compare prompt sensitivity using score ranges

The robustness experiment varies **24 prompt styles**: the Cartesian product of **four initial instructions and six question/example formats**, as recorded in the released prompt library. For a fixed model and dataset, let $a_p$ be accuracy with prompt style $p$.

A score range is

$$
R=\max_{p=1,\ldots,24}a_p-\min_{p=1,\ldots,24}a_p.
$$

When accuracies are percentages, this range is in **percentage points**. It is not a standard deviation, confidence interval, or relative percentage change.

The released prompt library contains both instruction and layout variants. The experiment does not exhaust all paraphrases, option orderings, adversarial prompts, chat templates, or decoding settings.

```mermaid
flowchart TD
    A["Original MMLU questions"] --> B["Eight-model difficulty filter"]
    B --> C["Retained MMLU questions"]
    D["STEM Website, TheoremQA and SciBench"] --> E["Extract short answers and create MCQs"]
    C --> F["GPT-4-Turbo adds distractors"]
    E --> F
    F --> G["Experts verify answers and text-only suitability"]
    G --> H["Gemini flags potentially valid distractors"]
    H --> I["Experts remove false-negative options"]
    I --> J["14-discipline benchmark with variable option counts"]
    K["Five worked validation examples per discipline"] --> L["CoT evaluation prompt"]
    J --> L
    L --> M["Frozen model generates reasoning and final letter"]
    M --> N["Versioned extraction and fallback policy"]
    N --> O["Per-discipline and pooled question accuracy"]
    L -. "Repeat with 24 instruction variants" .-> P["Prompt-induced score range"]
```

The main evaluation branch is shown; the original Table 2 Gemini rows use zero demonstrations.

## Training / data

### There is no new model training algorithm

MMLU-Pro is a benchmark, not a newly trained foundation model. The evaluation models remain frozen; five-shot demonstrations occupy the prompt rather than updating weights.

GPT-4-Turbo and Gemini-1.5-Pro are used in data construction and quality control. The paper does not introduce a new optimizer, pretraining loss, or common fine-tuning schedule for the evaluated systems.

The objective during evaluation is exact-match answer accuracy, not the likelihood or correctness of every intermediate reasoning sentence.

### Initial MMLU filtering by discipline

The following reproduces the counts in **Appendix A.1, Table 4**. "Remaining" means after the initial easy-question filter, not after the entire review pipeline.

| Discipline | Original intake | Removed as easy | Remaining |
|---|---:|---:|---:|
| Biology | 454 | 225 | 229 |
| Business | 437 | 263 | 174 |
| Chemistry | 303 | 81 | 222 |
| Computer Science | 412 | 127 | 285 |
| Economics | 742 | 275 | 467 |
| Engineering | 145 | 55 | 90 |
| Health | 1,562 | 681 | 881 |
| History | 930 | 526 | 404 |
| Law | 1,763 | 623 | 1,140 |
| Math | 1,063 | 172 | 891 |
| Other | 2,340 | 1,301 | 1,039 |
| Philosophy | 2,012 | 764 | 1,248 |
| Physics | 629 | 169 | 460 |
| Psychology | 1,145 | 624 | 521 |
| Total | 13,937 | 5,886 | 8,051 |

The total filtered proportion is **42.23%** (Table 4). Business, History, Other, and Psychology lose more than half of their intake.

Later quality review further changes the retained population. In particular, 8,051 initially retained MMLU questions should not be confused with the **6,810 MMLU-origin questions** in the final dataset.

### Final question sources and discipline counts

All numbers in this table are **paper counts from Appendix A.1, Table 5**, not a new audit of the full current test file.

| Discipline | Total | MMLU | STEM Website | TheoremQA | SciBench |
|---|---:|---:|---:|---:|---:|
| Math | 1,351 | 846 | 0 | 344 | 161 |
| Physics | 1,299 | 411 | 617 | 104 | 167 |
| Chemistry | 1,132 | 178 | 741 | 0 | 213 |
| Law | 1,101 | 1,101 | 0 | 0 | 0 |
| Engineering | 969 | 67 | 902 | 0 | 0 |
| Other | 924 | 924 | 0 | 0 | 0 |
| Economics | 844 | 444 | 400 | 0 | 0 |
| Health | 818 | 818 | 0 | 0 | 0 |
| Psychology | 798 | 493 | 305 | 0 | 0 |
| Business | 789 | 155 | 560 | 74 | 0 |
| Biology | 717 | 219 | 498 | 0 | 0 |
| Philosophy | 499 | 499 | 0 | 0 | 0 |
| Computer Science | 410 | 274 | 60 | 76 | 0 |
| History | 381 | 381 | 0 | 0 | 0 |
| Total | 12,032 | 6,810 | 4,083 | 598 | 541 |

The paper gives the source shares as **56.60% MMLU, 33.93% STEM Website, 4.97% TheoremQA, and 4.50% SciBench** (Table 5).

Engineering is **93.08% STEM Website** material, while Law, Other, Health, Philosophy, and History are entirely MMLU-origin under the paper's mapping. Source changes are therefore uneven across domains; MMLU-Pro is not a uniform difficulty adjustment applied equally to every subject.

### Issues found during expert review

The original review counts from **Section 3.2, Table 1** are:

| Issue | MMLU | TheoremQA | SciBench | STEM Website |
|---|---:|---:|---:|---:|
| Incorrect answer | 350 | 0 | 11 | 483 |
| False-negative option | 1,953 | 5 | 15 | 293 |
| Bad question | 385 | 1 | 15 | 862 |

These are issue counts at review time. Do not sum them into a guaranteed number of unique removed questions: one row concerns options, and the paper does not establish that all issue types are mutually exclusive at the question level.

### Released splits and schema

The official dataset service inspected for this recap reports:

| Split | Rows | Role |
|---|---:|---|
| Test | 12,032 | Questions used for benchmark accuracy |
| Validation | 70 | Five worked examples in each of 14 disciplines |

The published schema includes `question_id`, `question`, `options`, `answer`, `answer_index`, `cot_content`, `category`, and `src`.

The answer letter and zero-based answer index encode the same selection; the equations above use one-based mathematical indices. `src` records question provenance. `cot_content` supplies worked-example reasoning where present; its existence as a schema field does not imply every test question has an expert reference rationale.

The dataset code removes options equal to the literal `"N/A"` before evaluation. Any new implementation must preserve the correct option-to-letter mapping when filtering or editing choices.

All **70 validation rows** were checked for five-per-discipline grouping, a nonempty rationale, and answer-letter/index consistency. Three test rows were inspected for schema consistency and variable option counts. Those checks are not a full audit of test answers or a recomputation of the paper's statistics.

### Pin both code and data

The code snapshot examined here is:

```text
Repository: TIGER-AI-Lab/MMLU-Pro
Commit: 9d76f910aa77ca94e895871a78cda9e938cd2ae5
Commit date: 24 October 2024
```

It is the latest repository commit returned before 7 November 2024 in the history query used for this recap. It is not a claim that the authors generated every paper result with exactly that checkout.

The separately inspected current dataset revision is:

```text
Dataset: TIGER-Lab/MMLU-Pro
Revision: b189ec765aa7ed75c8acfea42df31fdae71f97be
```

The [dataset card at that revision](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/blob/b189ec765aa7ed75c8acfea42df31fdae71f97be/README.md) records later changes, including:

- **6 April 2025:** correction of 15 medical-domain answers following professional review.
- **25 October 2025:** a note on Health-category issues and category adjustments, which may affect category-level metrics.
- **18 January 2026:** correction of leading spaces in options, a formatting inconsistency that could provide an answer-selection shortcut.

These are later maintenance events, not findings or interventions in the original 2024 paper. A current dataset score need not exactly reproduce a historical result even if the question count is unchanged.

### Compute and licensing

Appendix A.4 reports NVIDIA A100 GPUs and vLLM inference. A seven-billion-parameter model takes approximately **20-30 minutes** to evaluate in the authors' setup.

For closed API evaluations, the appendix reports approximately **20 million input tokens** and **five million output tokens**. These are source-reported approximate workloads, not a universal cost per future model or a complete hardware/price specification.

Appendix A.5 describes MMLU-Pro as MIT-licensed, and the inspected dataset card also declares MIT. The paper describes its source licenses separately, including the STEM Website as "Open-Licensed." Those declarations should not be expanded into an independent legal conclusion about every underlying examination problem or third-party source.

No paid model inference was run for this recap, and no original model accuracy is claimed to have been reproduced.

## Results

### Main results: all models in original Table 2

All values below are **accuracy percentages from Table 2 of v6**. The table shows overall results and six representative disciplines; it is not the complete fourteen-discipline leaderboard.

All rows use **five-shot CoT except Gemini-1.5-Pro and Gemini-1.5-Flash, which use zero-shot CoT**.

| Model | Overall | Math | Physics | Engineering | History | Law | Psychology |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Closed-source models** | | | | | | | |
| GPT-4o | 72.6 | 76.1 | 74.7 | 55.0 | 70.1 | 51.0 | 79.2 |
| Gemini-1.5-Pro | 69.0 | 72.8 | 70.4 | 48.7 | 65.6 | 50.8 | 77.2 |
| Claude-3-Opus | 68.5 | 69.6 | 69.7 | 48.4 | 61.4 | 53.5 | 76.3 |
| GPT-4-Turbo | 63.7 | 62.8 | 61.0 | 35.9 | 67.7 | 51.2 | 78.3 |
| Gemini-1.5-Flash | 59.1 | 59.6 | 61.2 | 44.2 | 53.8 | 37.3 | 70.1 |
| Yi-large | 58.1 | 64.8 | 57.0 | 45.4 | 49.6 | 36.2 | 50.6 |
| Claude-3-Sonnet | 56.8 | 49.0 | 53.1 | 40.5 | 57.2 | 42.7 | 72.2 |
| **Open-weight models** | | | | | | | |
| Llama-3-70B-Instruct | 56.2 | 54.0 | 49.6 | 43.6 | 56.9 | 39.9 | 70.2 |
| Phi-3-medium-4k-instruct | 55.7 | 52.2 | 49.4 | 37.9 | 57.2 | 38.3 | 73.4 |
| DeepSeek-V2-Chat | 54.8 | 53.7 | 54.0 | 31.9 | 45.3 | 40.6 | 66.2 |
| Llama-3-70B | 52.8 | 49.7 | 49.8 | 35.0 | 57.7 | 35.0 | 71.4 |
| Qwen1.5-72B-Chat | 52.6 | 52.3 | 44.2 | 36.6 | 55.9 | 38.5 | 67.7 |
| Yi-1.5-34B-Chat | 52.3 | 56.2 | 49.4 | 34.4 | 52.8 | 34.8 | 64.3 |
| MAmmoTH2-8x7B-Plus | 50.4 | 50.3 | 45.7 | 34.0 | 50.9 | 35.5 | 63.8 |
| Qwen1.5-110B | 49.9 | 50.4 | 41.4 | 35.3 | 54.1 | 35.1 | 66.3 |
| Phi-3-mini-4k-instruct | 45.7 | 41.8 | 41.0 | 28.7 | 41.5 | 28.5 | 65.2 |
| Mixtral-8x7B-Instruct-v0.1 | 43.3 | 36.3 | 39.9 | 29.2 | 44.6 | 32.1 | 63.4 |
| Yi-34B | 43.0 | 31.8 | 35.0 | 32.6 | 52.0 | 32.7 | 62.5 |
| Mixtral-8x7B-v0.1 | 41.0 | 34.1 | 37.2 | 27.9 | 47.5 | 27.1 | 61.0 |
| Llama-3-8B-Instruct | 41.0 | 36.1 | 34.4 | 31.3 | 42.3 | 26.5 | 59.4 |
| Starling-7B | 37.9 | 34.9 | 38.5 | 27.0 | 43.6 | 24.7 | 32.5 |
| c4ai-command-r-v01 | 37.9 | 26.3 | 28.3 | 24.8 | 47.5 | 34.0 | 58.5 |
| Llama-2-70B | 37.5 | 26.8 | 28.2 | 23.5 | 45.9 | 28.6 | 59.0 |
| OpenChat-3.5-8B | 37.2 | 36.2 | 30.5 | 26.9 | 39.9 | 24.6 | 54.5 |
| InternMath-20B-Plus | 37.1 | 56.1 | 24.0 | 30.4 | 20.5 | 15.2 | 42.3 |
| Llama3-Smaug-8B | 36.9 | 33.2 | 37.3 | 19.8 | 42.0 | 26.5 | 28.6 |
| Llama-3-8B | 35.4 | 30.4 | 31.4 | 25.5 | 36.2 | 19.6 | 53.3 |
| Gemma-7B | 33.7 | 25.1 | 27.6 | 22.7 | 36.8 | 21.7 | 51.8 |
| InternMath-7B-Plus | 33.5 | 48.3 | 22.8 | 28.2 | 19.2 | 14.4 | 38.3 |
| Zephyr-7B-Beta | 33.0 | 23.6 | 35.7 | 23.9 | 32.0 | 22.0 | 28.2 |
| Mistral-7B-v0.1 | 30.9 | 23.5 | 24.8 | 22.4 | 32.6 | 20.7 | 48.9 |
| Neo-7B-Instruct | 28.7 | 35.5 | 23.7 | 19.1 | 28.2 | 18.0 | 36.2 |
| Llemma-7B | 23.5 | 21.6 | 25.7 | 23.8 | 15.2 | 14.8 | 29.6 |
| Gemma-2B | 15.9 | 16.3 | 15.6 | 12.7 | 15.4 | 12.3 | 16.1 |

The paper calls the latter group "open-source"; "open-weight" here avoids implying identical software or model licensing across all entries.

GPT-4o leads overall, but not every subject. For example, Claude-3-Opus reaches **53.5% Law**, versus GPT-4o's **51.0%** (Table 2). The source's broad prose about superiority across subjects should not override the actual table.

The gap between GPT-4o and Llama-3-70B-Instruct is **16.4 percentage points**, derived from Table 2. That comparison mixes different model families, training data, and deployment interfaces; it is not an isolated architecture or scale experiment.

### Domain-level behavior

**Math and Physics** show large separations between models. In Table 2, GPT-4o reaches **76.1% Math** and **74.7% Physics**, versus **23.5%** and **24.8%** for Mistral-7B-v0.1.

**Engineering and Law** remain difficult even for the strongest systems. The authors attribute Engineering difficulty partly to the new source problems requiring formula derivation and multi-step calculation; Law contains more intricate alternatives requiring careful distinctions (Section 5.2).

**History and Psychology** generally have higher floors than the most calculation-heavy subjects, but this is a pattern among the tested models, not a universal ranking of domain difficulty.

Specialized reasoning training also does not guarantee uniformly strong performance: InternMath-20B-Plus scores **56.1% Math** but **15.2% Law** in Table 2. A single overall accuracy can conceal these asymmetric profiles.

### Difficulty and separation relative to MMLU

![Original Figure 4: paired MMLU and MMLU-Pro model scores](_assets/benchmark_2024_mmlu-pro/mmlu-performance-gap.svg)

*Original Figure 4. MMLU-Pro lowers the measured accuracies and spreads several closely grouped models farther apart. The comparison combines benchmark and protocol changes; it is not a controlled ablation of distractor count alone.*

The abstract summarizes score decreases of approximately **16-33 percentage points** relative to MMLU. Although the source writes percent signs, these are differences between accuracy percentages, not relative percentage reductions.

Section 6.1 highlights two groups:

- Several models between approximately **78% and 82%** on MMLU occupy a wider interval on MMLU-Pro.
- The separation among GPT-4o, Claude-3-Opus, and GPT-4-Turbo grows from about **two points** to about **nine points**.

GPT-4o's **72.6%** Table 2 score leaves **27.4 percentage points** below 100%, by subtraction. This is available score headroom, not proof that all remaining errors are solvable under the benchmark's annotations.

**Internal source discrepancy:** Figure 4 labels GPT-4o at **72.5%** and Phi-3-medium-4k-instruct at **53.5%** on MMLU-Pro, whereas Tables 2-3 use **72.6%** and **55.7%**. The tables above preserve Table 2 rather than silently reconciling those values or mixing them with the evolving repository leaderboard.

### CoT versus direct answering

The complete comparison from **Section 6.2, Table 3** is:

| Model | MMLU CoT | MMLU direct | Difference, points | MMLU-Pro CoT | MMLU-Pro direct | Difference, points |
|---|---:|---:|---:|---:|---:|---:|
| GPT-4o | 88.7 | 87.2 | +1.5 | 72.6 | 53.5 | +19.1 |
| GPT-4-Turbo | 86.5 | 86.7 | -0.2 | 63.7 | 48.4 | +15.3 |
| Phi3-medium-4k-instruct | 79.4 | 78.0 | +1.4 | 55.7 | 47.5 | +8.2 |
| Llama-3-8B | 62.7 | 66.6 | -3.9 | 35.4 | 31.5 | +3.9 |
| Gemma-7B | 62.4 | 66.0 | -3.6 | 33.7 | 27.0 | +6.7 |

The larger CoT benefit supports the claim that generated intermediate work is useful on MMLU-Pro.

It does not prove that the explanations are faithful accounts of internal computation or that the accuracy gain is purely attributable to a particular reasoning algorithm. Prompt structure, additional generation, answer parsing, and task composition also change the measured outcome.

Nor does the table show that CoT never helps original MMLU: GPT-4o and Phi3-medium both improve modestly there.

### Robustness to instruction wording

![Original Figure 5: model accuracy ranges across 24 prompts on MMLU and MMLU-Pro](_assets/benchmark_2024_mmlu-pro/prompt-robustness.svg)

*Original Figure 5. Each range summarizes a fixed model's scores under the tested instruction variants. Narrower MMLU-Pro ranges support reduced sensitivity to those prompt styles, not immunity to all perturbations.*

Section 6.3 reports:

| Measurement across tested prompts | MMLU | MMLU-Pro |
|---|---:|---:|
| Typical accuracy range | About 4-5 percentage points | About 2 percentage points |
| Maximum reported range | 10.98 percentage points | 3.74 percentage points |
| Prompt-style combinations | 24 | 24 |

The maximum values are source-reported, more precise summaries; rounded endpoint labels in Figure 5 need not subtract to exactly the same hundredth.

Reduced prompt sensitivity makes a leaderboard easier to interpret, but a smaller absolute score range on a harder task is not equivalent to a statistical guarantee of stable rankings. The paper does not establish invariance to every prompt family or provide a universal significance threshold for close scores.

### Human analysis of GPT-4o errors

Section 5.3 and Appendix A.6 review **120 randomly selected erroneous GPT-4o predictions**, not 120 randomly selected questions from the full benchmark.

| Annotated error type | Share of the reviewed errors |
|---|---:|
| Reasoning errors | 39% |
| Lack of specific knowledge | 35% |
| Calculation errors | 12% |
| No selection made | 5% |
| Question understanding errors | 4% |
| Generation issues | 2% |
| Annotation errors | 2% |
| Answer extraction errors | 1% |

Reasoning errors include using an incorrect relationship despite recalling relevant concepts. Knowledge errors include missing a domain-specific condition. Calculation errors are separated because a correct setup followed by arithmetic failure may be addressable by a calculator or code tool.

The remaining types include failing to commit to an option, misunderstanding a qualifier, repetitive generation that hits a limit, defective gold labels, and parser failures.

These percentages are rounded annotations of a small error sample. They are not exact counts recoverable by multiplying by 120, causal measurements of internal model mechanisms, or full-test estimates of the dataset's annotation-error rate.

## Limitations & follow-ups

### Multiple-choice accuracy is not complete professional competence

Section 7 acknowledges that choosing a supplied answer cannot fully assess open-ended comprehension, creativity, or real-world problem solving.

The evaluation does not require the model to produce its own answer space, justify assumptions to an expert, or act safely in a live domain. A high score is not a medical, legal, or engineering qualification.

### Text-only evaluation excludes important information

Questions requiring images or tables are removed during construction. The benchmark therefore does not measure multimodal understanding even when an evaluated model can accept images or other modalities.

This is a deliberate scope boundary, not evidence that the underlying professional tasks are inherently text-only.

### The screening panel shapes what "hard" means

The easy-question filter can favor material on which the selected model panel performs poorly. Models with similar training or weaknesses may be affected differently from unrelated families.

Difficulty filtering improves challenge, but it does not yield an unbiased sample of all knowledge or all professional tasks.

### Model-assisted construction can introduce artifacts

GPT-4-Turbo generates answers and distractors, while Gemini helps flag alternative valid answers. Human review mitigates errors but cannot establish that the dataset is free of stylistic, numerical, or model-specific clues.

The later leading-space correction is concrete evidence that question content is not the only possible source of answer-selection signals. This later issue should not be retroactively presented as a quantified confound of every original paper result.

### More options are not the only intervention

MMLU-Pro simultaneously changes source mix, subject grouping, question difficulty, review, and evaluation protocol. Its lower scores do not estimate the causal effect of adding six distractors in isolation.

Likewise, comparing raw percentages across four-choice and variable-choice tests ignores differences in chance baselines and question populations. A chance-adjusted transformation alone would still not equate the tests.

### Protocol and software differences matter

Prompt lengths, model-specific chat templates, output budgets, zero-shot exceptions, extraction rules, and fallback policies can change the score.

A complete reproduction should record the actual number of demonstrations retained per item, parsing failures, invalid letters, request failures, and completed question ids. Keep the model revision, data revision, raw outputs, and scorer version.

Later scripts or leaderboards can contain new model revisions, different settings, or corrected data. They should not be used to overwrite the original Table 2 without an explicit explanation.

### Public questions remain vulnerable to contamination

Filtering, adding distractors, and mixing sources do not prove that questions or solutions were absent from pretraining. Original MMLU, TheoremQA, SciBench, and source websites are public.

After publication, the benchmark and its demonstrations can themselves enter training corpora. The paper does not provide an item-level pretraining audit certifying that every evaluated model was uncontaminated.

### Expert review does not eliminate every annotation problem

The paper's own error review includes annotation errors, and the dataset card records later corrections. A format-valid question is not necessarily a semantically sound question.

Related work, **[Are We Done with MMLU? / MMLU-Redux](https://arxiv.org/abs/2406.04127)**, independently studies original MMLU annotation quality. It is complementary to MMLU-Pro's harder-question and larger-choice-set design, not another name for the same dataset.

### What to read alongside it

- **[Original MMLU recap](benchmark_2020_mmlu-multitask-understanding.md):** explains the earlier benchmark's construction, answer-token scoring, calibration analysis, and source/release discrepancies. It provides the baseline protocol needed to understand what MMLU-Pro changes.
- **[MTEB recap](benchmark_2022_mteb.md):** studies broad evaluation of text embeddings rather than examination answering. It is a useful comparison for how task coverage and aggregation can shape an overall benchmark score.
- **[MMTEB recap](benchmark_2025_mmteb.md):** broadens embedding evaluation across languages and tasks. Its coverage goals illustrate dimensions not addressed by this English text-only multiple-choice benchmark.

## Links

- **arXiv:** [abs, v6](https://arxiv.org/abs/2406.01574v6); [HTML, v6](https://arxiv.org/html/2406.01574v6); [PDF, v6](https://arxiv.org/pdf/2406.01574v6).
- **Code:** [official repository](https://github.com/TIGER-AI-Lab/MMLU-Pro); [inspected paper-era snapshot](https://github.com/TIGER-AI-Lab/MMLU-Pro/tree/9d76f910aa77ca94e895871a78cda9e938cd2ae5).
- **Evaluation details:** [local evaluator](https://github.com/TIGER-AI-Lab/MMLU-Pro/blob/9d76f910aa77ca94e895871a78cda9e938cd2ae5/evaluate_from_local.py); [API evaluator](https://github.com/TIGER-AI-Lab/MMLU-Pro/blob/9d76f910aa77ca94e895871a78cda9e938cd2ae5/evaluate_from_api.py); [alternative extraction comparison](https://github.com/TIGER-AI-Lab/MMLU-Pro/blob/9d76f910aa77ca94e895871a78cda9e938cd2ae5/compute_accuracy.py); [24 tested instruction styles](https://github.com/TIGER-AI-Lab/MMLU-Pro/blob/9d76f910aa77ca94e895871a78cda9e938cd2ae5/cot_prompt_lib/tested_24_prompt_styles.txt).
- **Hugging Face:** [official dataset](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro); [inspected current dataset revision](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be); [live leaderboard](https://huggingface.co/spaces/TIGER-Lab/MMLU-Pro).
- **Project page:** [author repository](https://github.com/TIGER-AI-Lab/MMLU-Pro).
- **Blog posts:** no separate author blog verified.
- **Talks / videos:** no separate author recording verified.
- **OpenReview / venue page:** [official NeurIPS 2024 proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/ad236edc564f3e3156e1b2feafb99a24-Paper-Datasets_and_Benchmarks_Track.pdf).
- **Papers-with-Code:** no separate record verified; use the official evaluation repository.
- **Related / source papers:** [MMLU recap](benchmark_2020_mmlu-multitask-understanding.md); [TheoremQA](https://arxiv.org/abs/2305.12524); [SciBench](https://arxiv.org/abs/2307.10635); [MMLU-Redux](https://arxiv.org/abs/2406.04127); [MTEB recap](benchmark_2022_mteb.md); [MMTEB recap](benchmark_2025_mmteb.md).

**BibTeX:**

```bibtex
@inproceedings{wang2024mmlupro,
  title = {MMLU-Pro: A More Robust and Challenging Multi-Task
           Language Understanding Benchmark},
  author = {Wang, Yubo and Ma, Xueguang and Zhang, Ge and Ni, Yuansheng
            and Chandra, Abhranil and Guo, Shiguang and Ren, Weiming
            and Arulraj, Aaran and He, Xuan and Jiang, Ziyan
            and Li, Tianle and Ku, Max and Wang, Kai and Zhuang, Alex
            and Fan, Rongqi and Yue, Xiang and Chen, Wenhu},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2024},
  eprint = {2406.01574},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2406.01574}
}
```
