# MMMU: Multidisciplinary Multimodal Understanding and Reasoning - Yue et al., 2023

> **Paper:** *MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark for Expert AGI*  
> **arXiv:** [2311.16502v4](https://arxiv.org/abs/2311.16502v4), revised **13 June 2024**; first posted **27 November 2023**.  
> **Venue:** CVPR 2024, oral, proceedings pages 9556-9567.  
> **Affiliations:** IN.AI Research, University of Waterloo, The Ohio State University, independent researchers, Carnegie Mellon University, University of Victoria, and Princeton University.  
> **Authors:** Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, Cong Wei, Botao Yu, Ruibin Yuan, Renliang Sun, Ming Yin, Boyuan Zheng, Zhenzhu Yang, Yibo Liu, Wenhao Huang, Huan Sun, Yu Su, and Wenhu Chen.

## TL;DR

MMMU evaluates whether multimodal models can combine **expert-level visual interpretation, college-level subject knowledge, and deliberate reasoning** across **11,550 questions, six disciplines, 30 subjects, 183 subfields, and 30 image types** (Table 1; Sections 1 and 3). It includes interleaved text/images and images inside answer options, with **150 development, 900 validation, and 10,500 test questions**, scored by micro-averaged answer accuracy rather than an LLM judge (Sections 3-4). The historical GPT-4V result is **56.8% validation / 55.7% test**, while v4 also includes later author-reported validation scores such as **69.1% for GPT-4o**; the reported best human expert score is **88.6% on validation**, not test (Tables 2 and 4). The benchmark is difficult and broad, but it does not certify "Expert AGI," and both answer extraction and version-specific grading choices affect what its accuracy means.

## Problem & motivation

### Text-only examinations omit an essential part of expertise

[MMLU](benchmark_2020_mmlu-multitask-understanding.md) demonstrates the usefulness of broad subject examinations for evaluating language models. Many real college-level tasks, however, cannot be represented faithfully as text alone.

A chemistry problem may depend on a molecular structure. Electrical engineering requires interpreting circuit diagrams and component labels. Medicine can require reading scans or pathology images. Music questions can require distinguishing intervals on a score. A table or statistical plot can contain the evidence needed for a business question.

MMMU extends the examination-style idea to these cases. The goal is not merely to recognize common objects in photographs, but to understand what visual elements **mean within a discipline** and use that interpretation in reasoning.

### Broad visual question answering can still be shallow

Earlier multimodal benchmarks often concentrate on natural images, everyday knowledge, OCR, or relatively short reasoning. A model can perform well on such tasks while struggling with uncommon visual representations and specialist concepts.

The authors therefore emphasize two axes:

- **Breadth:** different subjects and image representations, rather than one task family.
- **Depth:** questions requiring subject-specific knowledge and reasoning, rather than recognition alone.

For example, detecting a double circle in a diagram is a basic visual operation. Knowing that it denotes an accepting state in a deterministic finite automaton requires computer-science knowledge. Reasoning about which strings that automaton accepts is a further step.

### Interleaving and multiple images create another challenge

An example can refer to several images at different points in the question or use images as answer choices. A correct system must preserve the references and understand which image belongs to which part of the task.

Flattening everything into a caption, ignoring all but the first image, or treating answer-option images as question context changes the task. This input structure is a substantive part of MMMU, not incidental dataset packaging.

### "Expert AGI" is a motivation, not an established score interpretation

The paper relates its design to proposals defining expertise relative to skilled adults. It explicitly cautions that MMMU is **not a sufficient test for Expert AGI**: college exams are not the full range of relevant tasks, and there is no direct mapping from a benchmark score to the proposed skilled-adult percentile (Section 1).

Strong performance would demonstrate useful breadth and depth on these examinations. It would not, by itself, establish professional competence, reliable autonomous practice, or general intelligence.

## Key idea

### Represent each problem as an interleaved multimodal examination item

Write an item as

$$
b_i=(q_i,\mathcal{V}_i,\mathcal{O}_i,y_i,s_i,d_i,\mathcal{T}_i),
$$

where $q_i$ is question text with image references, $\mathcal{V}_i$ is its collection of images, $\mathcal{O}_i$ is an optional answer-choice list, $y_i$ is the reference answer, $s_i$ is the subject, $d_i$ is the annotated difficulty, and $\mathcal{T}_i$ is its image-type metadata.

The model receives the question, all relevant images, and the answer options where applicable. It generates response $r_i$. An answer parser $P$ converts that response into a candidate option letter or a set of candidate short answers:

$$
\hat y_i=P(r_i,\mathcal{O}_i).
$$

A rule-based grader $G$ returns

$$
z_i=G(y_i,\hat y_i)\in\{0,1\}.
$$

This notation explains the pipeline; MMMU is a dataset and evaluation protocol, not a new neural model with this architecture.

### Accuracy is micro-averaged over questions

For a split containing $N$ questions,

$$
\operatorname{Acc}
=\frac{100}{N}\sum_{i=1}^{N}z_i.
$$

If subject $s$ has $N_s$ questions and fractional accuracy $a_s$, the same result is

$$
\operatorname{Acc}
=100\frac{\sum_s N_s a_s}{\sum_s N_s}.
$$

The benchmark therefore does **not** generally average the 30 subject percentages equally. Validation has 30 questions per subject, making those two averaging schemes coincide there, but test subject sizes vary substantially.

Disciplines likewise have different numbers of questions. Six discipline percentages must be weighted by their question counts to reconstruct the overall test result, subject to rounding.

### Multiple-choice parsing is part of the metric

A multiple-choice response can contain reasoning, intermediate candidate letters, or an answer spelled out rather than a letter. MMMU uses a rule-based extraction procedure instead of asking another language model to judge it.

If no valid candidate is found, the official parser **randomly selects an option** (Section 4.1; official evaluator). Thus an unparseable response can still be marked correct.

For a failed parse on a question with $K_i$ choices, uniform fallback has expected correctness

$$
\mathbb{E}[z_i\mid\text{fallback}]=\frac{1}{K_i}.
$$

This is not a universal 25% chance: option counts vary, and open questions do not receive random-choice credit. Reproducible evaluation should record fallback frequency, seed, and processing order.

### Open questions use normalized answer matching, not full semantic equivalence

Open-response parsing extracts likely conclusion phrases and numbers. After normalization, an answer is accepted when at least one candidate matches an allowed reference:

$$
G_{\mathrm{open}}(y_i,\hat{\mathcal Y}_i)
=\mathbf{1}
\left\{
\exists a\in\mathcal{N}(y_i),\
\exists p\in\hat{\mathcal Y}_i:
\operatorname{match}(a,p)
\right\}.
$$

Here $\mathcal{N}$ normalizes one or more reference answers, and $\hat{\mathcal Y}_i$ is the parsed candidate set. The exact string and numeric matching rules depend on evaluator revision.

This is practical for short numeric or factual answers. It is not a proof that a response's reasoning is valid, that units are correct, or that a long descriptive answer is semantically equivalent.

## How it works

### 1. Choose subjects where images carry useful information

Section 3.2 begins by reviewing common university majors and selecting subjects where visual inputs regularly matter. Law and linguistics are excluded because collecting enough suitable multimodal problems was difficult.

The final collection spans six disciplines and 30 subjects. The subject breakdown is given in Training / data below; Appendix D lists the 183 subfields.

The subject taxonomy is not intended as an exhaustive partition of human expertise. It reflects the authors' practical collection criteria and the availability of suitable college-level visual questions.

![Original Figure 1: the four challenges of MMMU: subject breadth, heterogeneous images, interleaved inputs, and expert-level skills.](_assets/benchmark_2023_mmmu/benchmark-overview.png)

*Original Figure 1, cropped with caption from the v4 PDF. It relates breadth and input diversity to the interaction of perception, knowledge, and reasoning. This is a benchmark-design diagram, not a trainable multimodal architecture.*

### 2. Collect questions with specialist student annotators

The authors recruit **more than 50 university students, including coauthors**, specializing in the relevant subjects. They collect questions from textbooks, exams, quizzes, lecture material, and online resources; they can create new examples where needed (Section 3.2).

The initial collection contains approximately **13,000 questions**. The annotation protocol requires:

1. English-language, college-level questions.
2. At least one image per item.
3. An unambiguous answer expressible as a choice or concise open answer.
4. Correct transcription of the question, choices, answer, and any available explanation.
5. Image-type, subject/subfield, and difficulty annotations.
6. Consistent image filenames and references for interleaving.

True/false questions can be included as multiple-choice items. Open questions include factoids, fill-in-the-blank items, calculations, and short descriptions; very long answers are discouraged (Appendix H).

The authors instruct annotators to respect source licenses and avoid material that prohibits copying or redistribution, as well as examples containing private information. These are collection requirements, not an independent legal audit of every source.

### 3. Reduce duplicates, standardize formatting, and remove trivial items

Section 3.2 describes:

- **Duplicate detection:** use lexical overlap and source-URL similarity to flag potential duplicates, then manually review them.
- **Format and typo checks:** redistribute questions among coauthors to correct transcription and enforce consistent structure.
- **Difficulty screening:** label questions very easy, easy, medium, or hard, and remove roughly **10%** judged very easy or otherwise too simplistic.

The paper introduces the cleaning process as two steps but then describes a third difficulty-filtering stage. The substantive procedure includes all three; the final total is **11,550**, not an exact arithmetic derivation from the rounded "13K" starting pool.

Appendix H also specifies secondary review and discussion of ambiguous cases. Available explanations help validate answers but exist for only a minority of items.

### 4. Split the benchmark without introducing a training set

MMMU provides:

| Split | Questions | Intended use |
|---|---:|---|
| Development | 150 | Five examples per subject for few-shot demonstrations or format familiarization |
| Validation | 900 | Thirty examples per subject for model development and evaluation |
| Test | 10,500 | Main large-scale evaluation, with unequal subject sizes |

*Source: Table 1, Section 3.1, and official dataset metadata.*

The main experiments are **zero-shot**: no fine-tuning on MMMU and no demonstrations from its development set (Section 4). Appendix G separately evaluates a few-shot condition for two models.

The development set is not a model-training corpus, and the benchmark does not prescribe a loss function or optimization schedule.

### 5. Preserve every image and its location in the prompt

The released Hugging Face format has:

```text
id
question
options
explanation
image_1 ... image_7
img_type
answer
topic_difficulty
question_type
subfield
```

Not every image slot is populated. Question text can contain markers such as `<image 1>`, and options can also reference images.

The fields `options` and `img_type` can be serialized Python-style lists inside strings. A safe structural reader can use a non-executing literal parser rather than evaluate those strings as arbitrary code.

A faithful implementation should:

1. Load a pinned subject/split revision.
2. Parse the option list safely.
3. Resolve all image references in the question and options.
4. Preserve their order and association with text.
5. Apply the target model's supported multi-image/interleaved input representation.
6. Document any concatenation, resizing, OCR substitution, or unsupported-image fallback.

Discarding additional images is not an equivalent preprocessing choice. Image size and resolution can be crucial for small labels, mathematical notation, scans, or sheet music.

### 6. Use model-appropriate prompts and record generation settings

Section 4 says the authors use each model's default prompt where available. Otherwise, they conduct **prompt engineering on validation** and choose the most effective prompt for their zero-shot experiments. Zero-shot therefore means no demonstrations or fine-tuning, not that prompt selection is independent of validation. The paper does not establish one identical prompt wrapper, image preprocessing policy, or decoding configuration for every model.

The repository includes an illustrative LLaVA configuration requesting an option letter directly for multiple-choice items and a single word or phrase for short answers.

There is an important implementation distinction: the inspected YAML lists **temperature 0**, but its example LLaVA engine calls generation with **sampling enabled, temperature 1, five beams, and 128 maximum new tokens**. Those are source-level settings in an example adapter, not a verified universal recipe for all reported historical results.

The example adapter uses `image_1` and has special handling intended for unsupported option-image cases. It is not a general implementation of MMMU's full multi-image representation. The broader dataset permits up to seven image fields, so a modern reproduction must explicitly wire all relevant inputs rather than assume this sample adapter covers every case.

No model inference was run while preparing this recap.

### 7. Extract a multiple-choice answer with staged heuristics

The inspected official `parse_multi_choice_response` implements this priority:

1. Strip selected punctuation at response boundaries and add surrounding spaces.
2. Search for valid **parenthesized letters**, such as `(A)`.
3. If none are found, search for **space-delimited letters**, such as ` A `.
4. If still none are found and the response has **more than five whitespace-separated tokens**, search case-insensitively for complete option-content substrings.
5. If several candidates are found at the selected priority level, choose the one occurring **last** in the response.
6. If no candidate is found, choose an option at random.

The hierarchy matters. A parenthesized intermediate answer can take precedence over a later unparenthesized conclusion. A short response consisting of option text may miss the content-search branch and fall back randomly.

The evaluator seeds Python's random generator with **42** at module import. This makes a fixed sequence reproducible under a fixed call order, but adding, removing, or reordering earlier fallback cases can change later fallback choices.

The evaluation-only path accepts already parsed letters. It does not automatically apply this multiple-choice parser to raw free-form prose. The parse-and-evaluate path and evaluation-only path therefore require different input preparation.

### 8. Extract and normalize an open answer

The official open parser:

1. Strips surrounding whitespace and trailing periods, then lowercases the response.
2. Divides it into candidate subresponses, especially on newlines.
3. Searches for conclusion indicators such as "could be," "so," "is," "thus," "therefore," "final," "answer," and "result"; the final subresponse also considers `=`.
4. Keeps short trailing spans after those indicators, or the whole response if no likely conclusion is found.
5. Adds numeric candidates extracted by regexes for comma-grouped numbers, scientific notation, decimals, and integers.
6. Normalizes candidates and removes duplicates.

Because lowercasing happens before a sentence-splitting expression containing an uppercase lookahead, that branch does not behave like a general sentence tokenizer. It is a heuristic conclusion extractor, not a robust syntactic analysis.

Numerical normalization removes commas and converts strings to floating-point numbers. The current implementation ordinarily rounds to **two decimal places**; since the December 2026 fix, a nonzero number that would round to zero is instead retained at **two significant figures**.

For example:

```text
"1,234.567" -> 1234.57
"0.00123"   -> 0.0012 in the current evaluator
"0.00123"   -> 0.0 in the previous inspected evaluator
```

This is not a relative/absolute numerical tolerance and not symbolic algebra. Units, equivalent fractions, scientific-notation extraction, and multiple values in an answer can introduce further edge cases.

### 9. Grade short answers and pin the evaluator version

Multiple-choice grading compares the predicted letter with the reference, allowing a reference list if supplied.

Open grading accepts a matching normalized numeric candidate or a matching reference string within a parsed textual candidate. The **current** string matcher:

- Escapes the reference text before regex matching.
- Uses token boundaries instead of arbitrary substring containment.
- Allows simple plural suffixes for certain alphabetic endings.

The previous inspected implementation used plain substring containment. Thus reference `cat` could incorrectly match `concatenate`; the current matcher rejects it.

The current matcher is still not a full semantic judge. It does not establish that a word is asserted rather than negated, nor that an entire explanation is correct.

The source snapshot inspected here is:

```text
MMMU-Benchmark/MMMU
e68841074635dfc9817be17059d747c095427fb7
15 December 2026
```

That commit changes original MMMU open matching and small-number rounding. It is **later than the June 2024 paper**. A score obtained with it must not be presented automatically as reproducing the paper's exact grader.

### 10. Aggregate only after checking coverage

The helper `calculate_ins_level_acc`, despite its name, computes question-count-weighted accuracy across subjects. It does not measure IFEval-style instruction instances.

The evaluation-only script groups predictions by subject and grades IDs present in the prediction file. Missing subjects are skipped, and absent question IDs are not independently filled in as wrong.

Consequently, a plausible-looking percentage can have an incomplete denominator. Verify the expected ID set, uniqueness, subject membership, split, and final question count **before** interpreting a reported accuracy.

The self-authored diagram makes the separation explicit:

```mermaid
flowchart TD
    A[College subjects where images matter] --> B[Specialist student collection]
    B --> C[Questions, choices, images, answers and metadata]
    C --> D[Duplicate review and formatting checks]
    D --> E[Difficulty annotation and trivial-item filtering]
    E --> F[Development, validation and test splits]
    F --> G[Resolve all text and image references]
    G --> H{Evaluation input}
    H --> I[Multimodal model]
    H --> J[Text-only baseline]
    H --> K[Text plus OCR or captions]
    I --> L[Recorded raw response]
    J --> L
    K --> L
    L --> M{Question type}
    M --> N[Choice parser and documented fallback]
    M --> O[Short-answer extraction and normalization]
    N --> P[Version-pinned correctness rule]
    O --> P
    P --> Q[Verify all expected question IDs]
    Q --> R[Micro-averaged overall and subject accuracy]
    R --> S[Difficulty, image-type and error analysis]
```

## Training / data

### No new model architecture or benchmark-specific training

MMMU evaluates existing multimodal and text-only models. It does not introduce a model, training objective, optimizer, or fine-tuning recipe. Section 4 reports using NVIDIA A100 GPUs for the experiments but does not provide a complete per-model compute or inference-cost budget.

The tested families use different visual encoders, language backbones, pretraining data, and instruction-tuning methods. Their descriptions provide context, but MMMU does not control those factors as a training ablation.

The main result is therefore evidence about benchmark behavior of specific model/system configurations, not a causal ranking of architectures or training datasets.

### Core statistics

| Statistic | Reported value |
|---|---:|
| Total questions | 11,550 |
| Disciplines / subjects / subfields | 6 / 30 / 183 |
| Image types | 30 |
| Development / validation / test | 150 / 900 / 10,500 |
| Multiple-choice questions | 10,861, 94.03% |
| Open questions | 689, 5.97% |
| Questions with explanations | 2,035, 17.62% |
| Questions with images in question text | 11,264, 97.52% |
| Questions with images in options | 389, 3.37% |
| Examples with multiple images | 854, 7.39% |
| Average question length | 59.33 |
| Average option length | 9.17 |
| Average explanation length | 107.92 |
| Approximate easy / medium / hard shares | 28% / 45% / 27% |

*Source: Table 1. The table labels the last three quantities as average lengths but does not state a tokenizer convention there; this recap does not relabel them as model tokens.*

Among the 11,264 items with an image in question text, Table 1 lists images at the beginning in **2,006**, in the middle in **4,159**, and at the end in **5,679** items. These position counts overlap; their sum exceeds the number of such questions.

Question-image and option-image shares also need not add to 100%. Every task is required to have an image somewhere, but it need not appear in the question text itself.

### Full subject coverage and released sizes

The following table uses the **pinned official dataset metadata**, with five development and 30 validation questions in every subject. Total therefore equals test plus 35.

| Discipline | Subject | Total | Test |
|---|---|---:|---:|
| Art & Design | Art | 266 | 231 |
| Art & Design | Art Theory | 464 | 429 |
| Art & Design | Design | 204 | 169 |
| Art & Design | Music | 369 | 334 |
| Business | Accounting | 415 | 380 |
| Business | Economics | 302 | 267 |
| Business | Finance | 390 | 355 |
| Business | Management, released as `Manage` | 280 | 245 |
| Business | Marketing | 216 | 181 |
| Science | Biology | 380 | 345 |
| Science | Chemistry | 638 | 603 |
| Science | Geography | 600 | 565 |
| Science | Mathematics, released as `Math` | 540 | 505 |
| Science | Physics | 443 | 408 |
| Health & Medicine | Basic Medical Science | 361 | 326 |
| Health & Medicine | Clinical Medicine | 360 | 325 |
| Health & Medicine | Diagnostics and Laboratory Medicine | 197 | 162 |
| Health & Medicine | Pharmacy | 465 | 430 |
| Health & Medicine | Public Health | 544 | 509 |
| Humanities & Social Science | History | 313 | 278 |
| Humanities & Social Science | Literature | 147 | 112 |
| Humanities & Social Science | Psychology | 340 | 305 |
| Humanities & Social Science | Sociology | 287 | 252 |
| Tech & Engineering | Agriculture | 322 | 287 |
| Tech & Engineering | Architecture and Engineering | 586 | 551 |
| Tech & Engineering | Computer Science | 406 | 371 |
| Tech & Engineering | Electronics | 291 | 256 |
| Tech & Engineering | Energy and Power | 467 | 432 |
| Tech & Engineering | Materials | 493 | 458 |
| Tech & Engineering | Mechanical Engineering | 464 | 429 |

*Source: official `MMMU/MMMU` dataset metadata at revision `876ce5cb130f7f7e290ce4d9984357737d4db5cf`; grouping follows the official evaluator.*

![Original Figure 7: subject distribution and examples of subfields.](_assets/benchmark_2023_mmmu/subject-distribution.png)

*Original Figure 7. It illustrates the breadth within each discipline rather than just six headline categories. One printed count needs caution: Agriculture is shown as **422**, whereas the released metadata contains **322**, and the figure's **2.8%** is consistent with the latter. The table above preserves the verified released counts instead of silently adopting the figure typo.*

Examples of subfield breadth include calculus, linear algebra, and graph theory in mathematics; medical imaging and pathology in diagnostics; signal processing and circuits in electronics; art history and criticism in art theory; and operating systems, networks, and compilers in computer science (Appendix D, Table 12).

### Test-set discipline weighting

| Discipline | Test questions |
|---|---:|
| Art & Design | 1,163 |
| Business | 1,428 |
| Science | 2,426 |
| Health & Medicine | 1,752 |
| Humanities & Social Science | 947 |
| Tech & Engineering | 2,784 |
| Total | 10,500 |

*Source: Tables 2 and 4; verified against the released subject sizes.*

The combined Science and Tech & Engineering portion is **5,210 / 10,500**, approximately **49.62%** of test. A simple mean of six discipline accuracies would therefore measure a materially different distribution.

### Human-expert protocol

Section 4.1 recruits **90 college seniors**, **three per subject**. Each answers the **30 validation questions** in their own subject. They may consult textbooks but may not search the Internet for answers.

Tables 2 and 4 report **Expert (Worst), Expert (Medium), and Expert (Best)** validation scores of **76.2%, 82.6%, and 88.6%**. These are subject-expert baselines, not one person completing all subjects or an evaluation of all 10,500 test questions.

The source labels the middle row "Medium"; it should not be casually rewritten as a formally specified population median. Nor does selecting the best subject-expert performance establish a representative skilled-adult average.

### Data provenance, contamination, and inspection scope

The official dataset revision inspected is:

```text
MMMU/MMMU
876ce5cb130f7f7e290ce4d9984357737d4db5cf
```

Its metadata contains 30 subject configurations with the expected 150/900/10,500 aggregate split sizes. A read-only structural sample checks all **30 Accounting validation records** and their multimodal schema. The separate official validation-answer file contains **900 IDs**, including **847 multiple-choice** and **53 short-answer** labels.

The authors try to reduce contamination by selecting questions whose answers are not immediately adjacent or easily found, such as textbook problems with solutions elsewhere (Section 3.2; Appendix H.7). This is a collection heuristic, not evidence that every training corpus excludes the questions or source materials.

Public textbooks, online sources, and the released benchmark can all be present in later training. A hidden or held-out split is not, by itself, a contamination guarantee.

The Hugging Face metadata labels the dataset Apache-2.0. That label does not remove source-specific copyright obligations for underlying textbook or online materials.

## Results

### 1. Historical headline and the later v4 additions

The rounded abstract headline says GPT-4V and Gemini Ultra achieve approximately **56% and 59%**. The detailed v4 results place **GPT-4V at 55.7% test / 56.8% validation**, while **Gemini 1.0 Ultra's 59.4% is a validation result** (Tables 2 and 4).

Those rounded figures must not be presented as if both came from the same test split. The v4 tables also add newer models and author-provided results, including GPT-4o at **69.1% validation**.

The arXiv abstract page still describes 14 open models, while the v4 PDF and conference abstract say 28. Rather than turn either count into a current leaderboard total, this recap distinguishes the original study and later table additions.

### 2. Selected multimodal results across disciplines

All values below are percentages. These rows come from **Tables 2 and 4**; `*` retains the source's indication of author-provided results.

| Model | Validation | Test | Art & Design | Business | Science | Health & Medicine | Humanities & Social Science | Tech & Engineering |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Choice | 22.1 | 23.9 | 24.1 | 24.9 | 21.6 | 25.3 | 22.8 | 24.8 |
| Frequent Choice | 26.8 | 25.8 | 26.7 | 28.4 | 24.0 | 24.4 | 25.2 | 26.5 |
| OpenFlamingo2-9B | 28.7 | 26.3 | 31.7 | 23.5 | 26.3 | 26.3 | 27.9 | 25.1 |
| Kosmos2 | 24.4 | 26.6 | 28.8 | 23.7 | 26.6 | 27.2 | 26.3 | 26.8 |
| Adept Fuyu-8B | 27.9 | 27.4 | 29.9 | 27.0 | 25.6 | 27.0 | 32.5 | 26.4 |
| MiniGPT4-Vicuna-13B | 26.8 | 27.6 | 30.2 | 27.0 | 26.2 | 26.9 | 30.9 | 27.2 |
| LLaMA-Adapter2-7B | 29.8 | 27.7 | 35.2 | 25.4 | 25.6 | 30.0 | 29.1 | 25.7 |
| Otter | 32.2 | 29.1 | 37.4 | 24.0 | 24.1 | 29.6 | 35.9 | 30.2 |
| CogVLM | 32.1 | 30.1 | 38.0 | 25.6 | 25.1 | 31.2 | 41.5 | 28.9 |
| Qwen-VL-7B-Chat | 35.9 | 32.9 | 47.7 | 29.8 | 25.6 | 33.6 | 45.3 | 30.2 |
| LLaVA-1.5-13B | 36.4 | 33.6 | 49.8 | 28.2 | 25.9 | 34.9 | 54.7 | 28.3 |
| InstructBLIP-T5-XXL | 35.7 | 33.8 | 48.5 | 30.6 | 27.6 | 33.6 | 49.8 | 29.4 |
| BLIP-2 FLAN-T5-XXL | 35.4 | 34.0 | 49.2 | 28.6 | 27.3 | 33.7 | 51.5 | 30.4 |
| InternLM-XComposer2-VL* | 43.0 | 38.2 | 56.8 | 32.8 | 30.1 | 39.8 | 60.7 | 31.8 |
| Yi-VL-34B* | 45.9 | 41.6 | 56.1 | 33.3 | 32.9 | 45.9 | 66.5 | 36.0 |
| LLaVA-1.6-34B* | 51.1 | 44.7 | 58.6 | 39.9 | 36.0 | 51.2 | 70.2 | 36.3 |
| InternVL-Chat-V1.2* | 51.6 | 46.2 | 62.5 | 37.6 | 37.9 | 49.7 | 70.1 | 40.8 |
| VILA1.5* | 51.9 | 46.9 | 62.1 | 40.6 | 37.7 | 51.7 | 74.0 | 39.5 |
| Qwen-VL-MAX* | 51.4 | 46.8 | 64.2 | 39.8 | 36.3 | 52.5 | 70.4 | 40.7 |
| SenseChat-Vision-0423-Preview* | 54.6 | 50.3 | 62.7 | 44.1 | 42.3 | 55.7 | 74.7 | 43.5 |
| GPT-4V, Playground | 56.8 | 55.7 | 65.3 | 64.3 | 48.4 | 63.5 | 76.3 | 41.7 |

The original open baselines around **34% test** trail GPT-4V substantially. Later v4 additions such as LLaVA-1.6 and InternVL narrow the gap but do not erase it under these historical configurations.

The discipline pattern is uneven. GPT-4V scores **76.3%** in Humanities & Social Science but **41.7%** in Tech & Engineering. Similar imbalances occur in other rows.

These are associations with the benchmark's image and reasoning demands, not controlled causal evidence that one discipline is intrinsically easy or that model pretraining frequency alone explains the differences.

### 3. Validation-only additions are not missing test scores to be inferred

Selected rows from **Table 4**:

| Model | Validation | Test |
|---|---:|---|
| Gemini Nano2* | 32.6 | Not reported |
| Gemini 1.0 Pro* | 47.9 | Not reported |
| Claude 3 Haiku* | 50.2 | Not reported |
| Claude 3 Sonnet* | 53.1 | Not reported |
| Gemini 1.5 Flash* | 56.1 | Not reported |
| Reka Core* | 56.3 | Not reported |
| Claude 3 Opus* | 59.4 | Not reported |
| Gemini 1.0 Ultra* | 59.4 | Not reported |
| Gemini 1.5 Pro* | 62.2 | Not reported |
| GPT-4o* | 69.1 | Not reported |

*Source: Table 4. These are the paper revision's historical reported values, not the live leaderboard as of this recap.*

The best expert validation result, **88.6%**, exceeds GPT-4V validation by **31.8 percentage points** and GPT-4o validation by **19.5 points**. Those are same-split arithmetic comparisons, but not matched experiments controlling time, tools, or exposure.

### 4. Text-only, OCR, and caption baselines

| Text-only system | Validation | Test | Test change from its unaugmented backbone |
|---|---:|---:|---:|
| Llama2 7B | 30.1 | 28.7 | n/a |
| FLAN-T5-XXL | 32.1 | 31.2 | Baseline |
| FLAN-T5-XXL + OCR | 34.7 | 31.9 | +0.7 points |
| FLAN-T5-XXL + LLaVA caption | 34.8 | 31.9 | +0.7 points |
| Vicuna-13B | 33.3 | 31.0 | Baseline |
| Vicuna-13B + OCR | 35.4 | 31.9 | +0.9 points |
| Vicuna-13B + LLaVA caption | 33.9 | 32.7 | +1.7 points |
| GPT-4 Text | 34.9 | 33.8 | n/a |

*Source: Tables 2 and 4. OCR uses MMOCR; image captioning uses LLaVA-1.5 (Section 4.1).*

OCR and captions supply limited textual proxies for the images. Their small gains in these settings suggest they do not capture all the visual evidence needed.

At the same time, GPT-4 Text's **33.8% test** shows that some questions can be answered or guessed without direct visual input. A multimodal benchmark containing images does not imply every item strictly requires vision.

The GPT-4V versus GPT-4 Text test difference is **21.9 points**, but the systems differ beyond one isolated visual-input switch. It should not be interpreted as a pure causal estimate of the value of vision.

### 5. Difficulty sharply changes the performance gap

The complete **Table 3**:

| Model | Easy, 2,946 items | Medium, 4,917 items | Hard, 2,637 items | Test overall |
|---|---:|---:|---:|---:|
| Fuyu-8B | 28.9 | 27.0 | 26.4 | 27.4 |
| Qwen-VL-7B | 39.4 | 31.9 | 27.6 | 32.9 |
| LLaVA-1.5-13B | 41.3 | 32.7 | 26.7 | 33.6 |
| InstructBLIP-T5-XXL | 40.3 | 32.3 | 29.4 | 33.8 |
| BLIP-2 FLAN-T5-XXL | 41.0 | 32.7 | 28.5 | 34.0 |
| GPT-4V | 76.1 | 55.6 | 31.2 | 55.7 |

*Source: Table 3. The Qwen label is abbreviated in this table relative to the updated name in Tables 2 and 4.*

GPT-4V drops **44.9 points** from Easy to Hard. Its advantage over the listed open models narrows greatly on Hard.

The exact test counts correspond to about **28.06% easy, 46.83% medium, and 25.11% hard**. Table 1's approximate **28% / 45% / 27%** describes the broader dataset statistics and should not replace the exact test denominators.

The published one-decimal subgroup scores do not always reconstruct the printed total by weighted averaging. For GPT-4V, weighting 76.1/55.6/31.2 by the displayed counts gives approximately **55.224%**, rather than **55.7%**. This difference is too large to explain solely by rounding each subgroup to one decimal. The source does not establish which row population or value differs; this recap preserves both rather than inventing a correction.

### 6. Heterogeneous images expose different weaknesses

![Original Figure 4: performance across common image types.](_assets/benchmark_2023_mmmu/image-type-results.svg)

*Original Figure 4. Historical models perform differently on natural photographs/paintings and specialized diagrams, geometry, music, or chemical structures. The plotted image-type groups are not necessarily disjoint.*

The following preserves the **30 image-type rows of Table 13**, with selected model columns. Sample counts refer to the table's test-set analysis, and images can have multiple type labels.

| Image type | Samples | LLaVA-1.5-13B | BLIP-2 FLAN-T5-XXL | GPT-4V |
|---|---:|---:|---:|---:|
| Diagrams | 3,184 | 30.0 | 32.0 | 46.8 |
| Tables | 2,267 | 27.8 | 27.8 | 61.8 |
| Plots and Charts | 840 | 30.4 | 35.8 | 55.6 |
| Chemical Structures | 573 | 26.7 | 25.5 | 50.6 |
| Photographs | 770 | 44.4 | 42.0 | 64.2 |
| Paintings | 453 | 56.3 | 52.1 | 75.9 |
| Geometric Shapes | 336 | 25.6 | 28.3 | 40.2 |
| Sheet Music | 335 | 35.8 | 34.9 | 38.8 |
| Medical Images | 272 | 36.4 | 29.8 | 59.6 |
| Pathological Images | 253 | 35.2 | 35.6 | 63.6 |
| Microscopic Images | 226 | 36.3 | 32.7 | 58.0 |
| MRI, CT scans, and X-rays | 198 | 39.4 | 29.8 | 50.0 |
| Sketches and Drafts | 184 | 38.0 | 33.7 | 55.4 |
| Maps | 170 | 47.6 | 43.5 | 61.8 |
| Technical Blueprints | 162 | 25.3 | 27.8 | 38.9 |
| Trees and Graphs | 146 | 28.8 | 34.9 | 50.0 |
| Mathematical Notations | 133 | 21.8 | 21.1 | 45.9 |
| Comics and Cartoons | 131 | 54.2 | 51.1 | 68.7 |
| Sculpture | 117 | 51.3 | 53.0 | 76.1 |
| Portraits | 91 | 54.9 | 47.3 | 70.3 |
| Screenshots | 70 | 34.3 | 47.1 | 65.7 |
| Other | 60 | 51.7 | 58.3 | 68.3 |
| Poster | 57 | 61.4 | 64.9 | 80.7 |
| Icons and Symbols | 42 | 59.5 | 59.5 | 78.6 |
| Historical Timelines | 30 | 43.3 | 43.3 | 63.3 |
| 3D Renderings | 21 | 38.1 | 47.6 | 47.6 |
| DNA Sequences | 20 | 25.0 | 45.0 | 55.0 |
| Landscapes | 16 | 31.2 | 62.5 | 68.8 |
| Logos and Branding | 14 | 35.7 | 50.0 | 85.7 |
| Advertisements | 10 | 60.0 | 70.0 | 100.0 |

*Source: Table 13. Its GPT-4V overall cell prints `557`; Tables 2-4 establish the intended overall percentage as 55.7. The per-type values above are preserved as printed.*

A **100%** score on ten advertisement examples is not comparable in reliability to a score on thousands of diagram examples. Rare-type comparisons need uncertainty and sample-size awareness.

### 7. More demonstrations do not reliably help the tested few-shot models

| Model | 0-shot | 1-shot | 3-shot | 5-shot |
|---|---:|---:|---:|---:|
| OpenFlamingo | 0.263 | 0.256 | 0.259 | 0.264 |
| Otter | 0.291 | 0.276 | 0.258 | 0.258 |

*Source: Appendix G, Table 14. These values are fractions, unlike the percentage tables above.*

OpenFlamingo changes only slightly, with a decline at one and three shots and a small rise at five. Otter declines as demonstrations are added.

The adjacent prose says OpenFlamingo drops to 0.256 in both one- and three-shot settings, while Table 14 gives **0.259 at three shots**. The table is reproduced exactly here; the text discrepancy is not silently reconciled.

This is evidence about two historical models under this demonstration setup, not a general result that in-context learning cannot help multimodal reasoning.

### 8. Error analysis separates perception, knowledge, and reasoning

Section 5 analyzes **150 randomly sampled GPT-4V errors**, reviewed by expert annotators using their own knowledge and available reference explanations. The appendix presents 100 notable cases.

![Original Figure 5: annotated causes of 150 GPT-4V errors.](_assets/benchmark_2023_mmmu/gpt4v-error-distribution.png)

*Original Figure 5. It is a distribution conditional on model errors in a sampled historical run, not the distribution of all benchmark questions or a causal decomposition of the model's total error rate.*

| Annotated error category | Figure 5 share |
|---|---:|
| Perceptual error | 35% |
| Lack of knowledge | 29% |
| Reasoning error | 26% |
| Textual understanding | 4% |
| Rejection to answer | 3% |
| Annotation error | 2% |
| Answer extraction error | 1% |

*Source: Figure 5. Section 5's prose says **6%** for textual understanding, rather than the figure's **4%**. The figure's rounded shares sum to 100%; the prose substitution would sum to 102%. Exact counts are not inferred from rounded percentages.*

**Perception.** A model can understand the required concept yet map an answer to the wrong visual element or spatial order. The main-paper example involves correctly understanding a scenario while misidentifying which numbered illustration depicts it.

**Knowledge.** A specialist visual symbol can be recognized physically but misinterpreted conceptually. The automaton accepting-state example illustrates why the authors classify some apparent perception failures as missing domain knowledge.

**Reasoning.** Even after correctly reading the image and recalling relevant knowledge, a model can omit a logical step, apply an equation incorrectly, or make a calculation error.

**Language/vision interaction.** The model sometimes prioritizes a familiar textual narrative over contradicting visual evidence, leading to a plausible but ungrounded answer. Conversely, textual descriptions can help explain visual evidence when used correctly.

These root-cause labels are expert judgments, not independent controlled interventions. Knowledge, perception, and reasoning interact, and a single observed error can admit several plausible explanations.

### 9. What could be checked locally without model inference

The repository's bundled LLaVA-1.5 validation predictions cover **all 900 official validation IDs**. Running the unmodified dependency-free grading functions on those already recorded predictions yields **332/900 = 36.8889%**, both with the current matcher and the previous inspected matcher.

This checks functional interoperability of the stored artifacts and grader. It does **not** reproduce the paper's generation run: Table 4 reports **36.4%**, and the source does not establish identical provenance/settings for that bundled prediction file. The discrepancy is retained rather than attributed speculatively to one cause.

Synthetic fixtures additionally check answer normalization, matching, exact-choice scoring, random fallback behavior on dependency-free parser paths, and weighted aggregation. NumPy was unavailable, so the multiple-candidate parser branch that calls `np.argmax` was inspected but not executed; no replacement NumPy implementation was used. No benchmark questions were sent to model APIs, and no dataset-supplied code was executed.

## Limitations & follow-ups

### Examination performance is narrower than professional competence

MMMU tests concise college-level questions with fixed answers. Real professional work can require problem formulation, tool use, collaboration, longitudinal context, uncertainty communication, and consequences-sensitive decision making.

The human baseline comprises college seniors working within their own subjects, not a globally representative population of licensed experts. No score threshold is validated as a direct measure of "Expert AGI."

### The dataset is broad but selected and imbalanced

Subject inclusion depends on suitable visual questions being available. English-language college material and the curators' choices shape the task distribution.

Test subjects and image types have unequal sizes. Rare categories produce noisy percentages, while micro-averaging gives larger subjects greater influence.

### Text-only answerability and public-source contamination remain

Some visual items can be answered through textual clues, prior knowledge, memorization, or guessing. OCR/caption baselines and text-only results expose this possibility but do not eliminate it.

Selecting sources with less accessible answers reduces one collection risk without proving absence from pretraining. Later public release also permits direct exposure.

### Parsing and fallback can change apparent correctness

Choosing the last candidate, prioritizing parentheses, accepting a reference phrase inside a longer span, or randomly selecting an option can all differ from a human interpretation of the model's final answer.

Numerical rounding can conflate nearby values; the older small-number behavior could conflate different nonzero quantities with zero. The current fixes improve specific cases but do not create a full mathematical equivalence checker.

Report evaluator revision, parse/fallback rates, expected and actual denominators, and any manual answer adjudication.

### Example inference code is not a universal multimodal adapter

Single-image assumptions, unsupported-image handling, and generation settings can alter evaluation conditions materially. A dataset permitting interleaved multiple images needs a compatible model input pipeline.

The sample YAML and engine settings are not identical, and the example code was not executed for this recap. Reproductions should verify their effective runtime settings rather than infer them from one configuration field.

### Human labels and error analysis contain uncertainty

The sampled error study identifies annotation errors as well as model failures. Only **2,035** questions have explanations (Table 1), limiting reference-supported analysis for the rest.

The 150-error taxonomy is diagnostic, not a statistically exhaustive audit of the full dataset, every model, or every discipline.

### Source inconsistencies should remain visible

The Agriculture figure count, the error-text percentage, the few-shot prose, the image-type total typo, and some difficulty-weighted totals do not reconcile exactly. Neither rounding nor assumed dataset updates should be invoked without evidence.

The recap preserves source-specific values and uses pinned released metadata where it explicitly reports release statistics.

### Direct successor: MMMU-Pro

[MMMU-Pro](https://arxiv.org/abs/2409.02813) is a later benchmark, not another name for original MMMU. It filters questions answerable by text-only models, expands answer options, and adds a vision-only setting where questions are embedded within images.

Those changes target shortcuts and input-format robustness. They also change the task population, answer space, and presentation, so MMMU-Pro scores must not be substituted into original MMMU tables.

### Complementary evaluation

- **[MMLU](benchmark_2020_mmlu-multitask-understanding.md), [MMLU-Pro](benchmark_2024_mmlu-pro.md), and [GPQA](benchmark_2023_gpqa.md)** cover subject knowledge and reasoning in primarily text-based settings. MMMU adds visual representations rather than making those protocols interchangeable.
- **[MathVista](https://arxiv.org/abs/2310.02255)** focuses on mathematical reasoning in visual contexts. It has a narrower subject emphasis than MMMU but is complementary for diagnosing mathematical multimodal abilities.
- **[DocVQA](https://arxiv.org/abs/2007.00398)** and **[ChartQA](https://arxiv.org/abs/2203.10244)** emphasize document and chart understanding. They help isolate capabilities that appear among MMMU's heterogeneous inputs.
- **[IFEval](benchmark_2023_ifeval.md)** checks explicit instruction compliance rather than substantive multimodal answer correctness. A model can be strong on one dimension and weak on the other.
- **[Chain-of-thought](reasoning_2022_chain-of-thought.md)** and **[self-consistency](reasoning_2022_self-consistency.md)** concern prompting and inference-time reasoning strategies. MMMU's historical zero-shot results are not automatically results for every such intervention.

## Links

- **arXiv:** [abstract, v4](https://arxiv.org/abs/2311.16502v4) | [HTML, v4](https://arxiv.org/html/2311.16502v4) | [PDF, v4](https://arxiv.org/pdf/2311.16502v4).
- **Code:** [official repository](https://github.com/MMMU-Benchmark/MMMU) | [inspected snapshot](https://github.com/MMMU-Benchmark/MMMU/tree/e68841074635dfc9817be17059d747c095427fb7).
- **Original-MMMU evaluator:** [current pinned grading/parser](https://github.com/MMMU-Benchmark/MMMU/blob/e68841074635dfc9817be17059d747c095427fb7/mmmu/utils/eval_utils.py) | [previous inspected grading/parser](https://github.com/MMMU-Benchmark/MMMU/blob/aa9b70da92c2825b3d544d1a11b36856bd92f6c3/mmmu/utils/eval_utils.py) | [December 2026 fixes](https://github.com/MMMU-Benchmark/MMMU/commit/e68841074635dfc9817be17059d747c095427fb7).
- **Evaluation/data flow:** [official instructions](https://github.com/MMMU-Benchmark/MMMU/tree/e68841074635dfc9817be17059d747c095427fb7/mmmu) | [evaluation-only driver](https://github.com/MMMU-Benchmark/MMMU/blob/e68841074635dfc9817be17059d747c095427fb7/mmmu/main_eval_only.py) | [parse-and-evaluate driver](https://github.com/MMMU-Benchmark/MMMU/blob/e68841074635dfc9817be17059d747c095427fb7/mmmu/main_parse_and_eval.py) | [data and prompt utilities](https://github.com/MMMU-Benchmark/MMMU/blob/e68841074635dfc9817be17059d747c095427fb7/mmmu/utils/data_utils.py).
- **Hugging Face:** [original MMMU dataset](https://huggingface.co/datasets/MMMU/MMMU) | [pinned dataset revision](https://huggingface.co/datasets/MMMU/MMMU/tree/876ce5cb130f7f7e290ce4d9984357737d4db5cf) | [MMMU-Pro dataset](https://huggingface.co/datasets/MMMU/MMMU_Pro).
- **Project page:** [MMMU](https://mmmu-benchmark.github.io/) | [live leaderboard](https://mmmu-benchmark.github.io/#leaderboard).
- **Blog posts:** no additional blog used as a factual source.
- **Talks / videos:** no additional source used.
- **OpenReview / venue page:** [CVPR 2024 official paper page](https://openaccess.thecvf.com/content/CVPR2024/html/Yue_MMMU_A_Massive_Multi-discipline_Multimodal_Understanding_and_Reasoning_Benchmark_for_CVPR_2024_paper.html).
- **Papers-with-Code:** not used as a factual source.
- **Related / successor papers:** [MMLU](benchmark_2020_mmlu-multitask-understanding.md); [MMLU-Pro](benchmark_2024_mmlu-pro.md); [GPQA](benchmark_2023_gpqa.md); [IFEval](benchmark_2023_ifeval.md); [MathVista](https://arxiv.org/abs/2310.02255); [DocVQA](https://arxiv.org/abs/2007.00398); [ChartQA](https://arxiv.org/abs/2203.10244); [MMMU-Pro](https://arxiv.org/abs/2409.02813).
- **BibTeX:**

```bibtex
@inproceedings{yue2024mmmu,
  title={MMMU: A Massive Multi-discipline Multimodal Understanding
         and Reasoning Benchmark for Expert AGI},
  author={Yue, Xiang and Ni, Yuansheng and Zhang, Kai and Zheng, Tianyu
          and Liu, Ruoqi and Zhang, Ge and Stevens, Samuel and Jiang, Dongfu
          and Ren, Weiming and Sun, Yuxuan and Wei, Cong and Yu, Botao
          and Yuan, Ruibin and Sun, Renliang and Yin, Ming and Zheng, Boyuan
          and Yang, Zhenzhu and Liu, Yibo and Huang, Wenhao
          and Sun, Huan and Su, Yu and Chen, Wenhu},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision
             and Pattern Recognition},
  pages={9556--9567},
  year={2024}
}
```
