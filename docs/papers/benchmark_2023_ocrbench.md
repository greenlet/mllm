# OCRBench: The Hidden Mystery of OCR in Multimodal Models - Liu et al., 2023

> **Paper:** *OCRBench: On the Hidden Mystery of OCR in Large Multimodal Models*  
> **arXiv:** [2305.07895v7](https://arxiv.org/abs/2305.07895v7), revised **26 August 2024**; first posted **13 May 2023**.  
> **Venue:** *Science China Information Sciences*, volume 67, issue 12, December 2024; [DOI: 10.1007/s11432-024-4235-6](https://doi.org/10.1007/s11432-024-4235-6). This recap follows arXiv v7 rather than assuming every detail of the journal version is identical.  
> **Authors:** Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai.  
> **Affiliations:** Huazhong University of Science and Technology; Microsoft Research, Redmond; University of Science and Technology Beijing; Chinese Academy of Sciences; South China University of Technology.

## TL;DR

OCRBench investigates whether general-purpose large multimodal models can **read and use visual text reliably**, covering recognition, scene-text questions, document questions, key information extraction, and handwritten mathematical expressions. The paper combines a broad **29-dataset evaluation** with a manually reviewed **1,000-question OCRBench**, scored by checking whether a normalized reference answer occurs in the model response (Sections 3.1 and 3.3). In its original curated-benchmark comparison, Gemini scores **659/1,000**, GPT-4V **645/1,000**, and Monkey **514/1,000**, but formula recognition, handwriting, nonsemantic strings, small text, and exact transcription remain difficult (Table 3; Figures 1-2). The final arXiv version also lists later model scores up to **852**, which are separately sourced historical leaderboard entries, not a rerun of the original comparison or current state of the art (Table 4).

## Problem & motivation

### General visual understanding does not guarantee faithful reading

A model may describe a storefront correctly while misreading its sign, identify a receipt while returning the wrong total, or recognize a formula's general shape while inventing its symbols. OCR-related tasks demand fine-grained evidence that a broad scene description may discard.

The paper distinguishes five capabilities:

1. **Text recognition:** transcribe the actual characters.
2. **Scene text-centric VQA:** answer a question using text in a natural image.
3. **Document-oriented VQA:** locate and interpret information in documents, infographics, or charts.
4. **Key information extraction, KIE:** return the value associated with a requested field.
5. **Handwritten mathematical expression recognition, HMER:** transcribe handwritten symbols and their two-dimensional structure into LaTeX.

These differ in what must be preserved. A text crop may need character-level discrimination; a page may need layout and associations; a formula may need superscripts, fractions, and grouping. Reasoning over a plausible but incorrectly read string does not solve the original task.

### Language priors can help ordinary words and harm literal transcription

A language model can infer a common word from incomplete visual evidence. That can improve natural-word recognition, but can also "correct" a rare name, shuffled character sequence, or arbitrary digit string into something familiar.

The paper explicitly tests this distinction by rendering semantic words and corresponding shuffled-character strings. It finds a large drop for multimodal models when the characters no longer form familiar words (Section 3.2; Table 1).

This is important in practical OCR: identifiers, account codes, serial numbers, and mathematical symbols often have little linguistic redundancy. Correctly reading a word is not sufficient evidence of robust character recognition.

![Original Figure 1: examples of the five OCR-related task families.](_assets/benchmark_2023_ocrbench/task-examples.png)

*Original Figure 1, Section 3.* The examples show errors at several levels: individual characters, word identities, text-grounded questions, document values, and formula structure. The benchmark asks for faithful visual evidence rather than merely a fluent or semantically plausible answer.

### Why a new scoring protocol?

General-purpose models frequently produce explanatory sentences rather than the short outputs expected by traditional OCR or VQA evaluators. Exact whole-response matching would penalize an answer such as "The sign says CENTRE" when the reference is `CENTRE`.

The authors therefore use **reference containment in the response**, after simple task-dependent normalization. This is convenient for conversational outputs but more permissive than conventional exact transcription or task-specific metrics. Understanding that trade-off is central to interpreting OCRBench results.

## Key idea

### One evaluation pipeline, two distinct data products

The paper presents:

- **A broad evaluation suite**, reported in Tables 1-2, covering recognition and text-related tasks across 29 dataset columns.
- **The compact OCRBench**, reported in Table 3, containing 1,000 manually checked questions with corrected and alternative answers.

The broad suite investigates diverse failure modes. The compact benchmark makes repeated evaluation less expensive and reduces annotation problems in the sampled questions. They should not be treated as the same dataset or the same reported score.

For example $i$, define:

$$
x_i=(I_i,q_i,A_i,t_i,d_i),
$$

where $I_i$ is the image, $q_i$ the question or transcription prompt, $A_i$ the set of acceptable reference strings, $t_i$ the task category, and $d_i$ the source-dataset identifier.

The evaluated model generates:

$$
y_i=M_\theta(I_i,q_i).
$$

$M_\theta$ denotes the multimodal model and $y_i$ its response. The score is a binary reference-containment result:

$$
r_i=\max_{a\in A_i}
\mathbf 1\left[\nu_{d_i}(a)\subseteq\nu_{d_i}(y_i)\right].
$$

$\nu_{d_i}$ is the normalization rule selected by dataset, $\mathbf 1$ an indicator, and $\subseteq$ here means **contiguous substring occurrence**, not set inclusion. The maximum implements "any acceptable answer matches"; a question never earns multiple points for multiple matching aliases.

The compact raw score is:

$$
S_{\mathrm{OCRBench}}=\sum_{i=1}^{1000}r_i,\qquad
0\leq S_{\mathrm{OCRBench}}\leq1000.
$$

These equations formalize the described protocol and inspected code. The paper does not propose a new trainable OCR architecture or a benchmark-specific learning objective.

### The aggregate is question-weighted, not task-balanced

The compact benchmark contains **300 recognition**, **200 scene-text VQA**, **200 document VQA**, **200 KIE**, and **100 HMER** questions (Appendix A; Table 5).

Consequently, its implicit family weights are:

$$
(w_{\mathrm{rec}},w_{\mathrm{scene}},w_{\mathrm{doc}},
w_{\mathrm{KIE}},w_{\mathrm{HMER}})
=(0.3,0.2,0.2,0.2,0.1).
$$

Perfect HMER contributes 100 points, while perfect recognition contributes 300. A model can improve its overall score while remaining poor on an important smaller category. Report the component scores as well as the total.

## How it works

### 1. Data and scoring flow

The following diagram reconstructs the method:

```mermaid
flowchart TD
    A["OCR and text-grounded QA sources"] --> F["Broad evaluation: answer-length filtering and dataset sampling"]
    F --> B["FullTest release: Tables 1 and 2"]
    F --> C["Curated 1000-question selection"]
    C --> H["Manual answer verification and acceptable alternatives"]
    H --> O["OCRBench release: Table 3"]
    B --> Q["Image and task-specific question"]
    O --> Q
    Q --> M["Multimodal model inference"]
    M --> P["Saved response in predict field"]
    P --> N{"HME100k source?"}
    N -->|No| T["Lowercase, strip edges, replace newlines with spaces"]
    N -->|Yes| L["Preserve case, strip edges, remove ordinary spaces and newlines"]
    T --> S["Any reference is a substring of the response"]
    L --> S
    S --> R["One point or zero points per question"]
    R --> G["Per-task counts or per-source percentages"]
    G --> V["Report dataset version, coverage, and score scale"]
```

This is an evaluation architecture. It does not introduce a new image encoder, visual-language connector, or model decoder.

### 2. Recognition tasks and prompts

Section 3.1 uses:

- **Regular text:** IIIT5K, SVT, IC13.
- **Irregular text:** IC15, SVTP, CT80, COCOText, SCUT-CTW1500, and Total-Text.
- **Occluded text:** HOST and WOST.
- **Artistic text:** WordArt.
- **Handwriting:** IAM.
- **Chinese text:** ReCTS.
- **Handwritten digit strings:** ORAND-CAR-2014.
- **Synthetic semantic/nonsemantic text:** ST and NST.

The recognition prompts are deliberately simple:

```text
What is written in the image?
What are the Chinese characters in the image?
What is the number in the image?
```

The second is used for Chinese recognition, and the third for digit strings. The actual JSON records retain their own question strings; changing capitalization, extra instructions, or answer formatting is a protocol choice.

The synthetic ST set contains **3,000 rendered dictionary words**. NST contains the corresponding words with shuffled characters, also **3,000 examples** (Section 3.1). This comparison is meant to expose semantic reliance, not to measure all kinds of out-of-vocabulary robustness.

### 3. Scene-text and document questions

Scene-text VQA uses STVQA, TextVQA, OCRVQA, and English/Chinese ESTVQA conditions. These require finding the relevant text in a natural image and connecting it to the question.

Document-oriented VQA uses DocVQA, InfographicVQA, and ChartQA. Here, the difficulty is often dense small text, long-range layout relationships, or chart-label/value associations. The compact benchmark includes both machine-generated and human-written ChartQA questions.

The official OCRBench scorer is used even for these sources. Therefore:

- A DocVQA-column result is not automatically the original benchmark's ANLS.
- A ChartQA-column result is not automatically its relaxed numerical accuracy.
- A TextVQA-column result is not automatically the original soft VQA consensus metric.

The same source name can appear in different evaluations using different subsets and scoring rules. Preserve both when comparing papers.

### 4. Key information extraction is question-conditioned

For SROIE, the authors manually design questions for company, date, address, and total:

```text
What is the name of the company that issued this receipt?
When was this receipt issued?
Where was this receipt issued?
What is the total amount of this receipt?
```

For FUNSD and POIE, the general form is:

```text
What is the value for '{key}'?
```

In the compact benchmark, the prompt additionally requests:

```text
Answer this question using the text in the image directly.
```

This aims to discourage paraphrasing or unit/date conversion. A semantically equivalent date may still fail the literal substring test: `2 February 2018` is not the same string as `02/02/2018`.

KIE here is not a full document parser producing every key-value pair at once. Each question asks for a specific value, and the benchmark scores that requested answer.

### 5. Handwritten formulas require structure, not just words

HMER uses HME100K and asks:

```text
Please write out the expression of the formula in the image using LaTeX format.
```

The underlying source has **74,502 training images**, **24,607 test images**, and **245 symbol classes** (Section 3.1). Those are HME100K source statistics, not the number of formula questions in the compact benchmark.

Fractions, superscripts, subscripts, and grouping are part of the requested transcription. A model that substitutes a familiar quadratic formula for the actual expression is wrong even if it returns syntactically plausible mathematics.

The benchmark's formula matching removes ordinary spaces but does not solve symbolic equivalence. Two algebraically equivalent expressions or different LaTeX macros can therefore score differently.

### 6. Exact normalization in the official implementation

The inspected [official example scorer](https://github.com/Yuliang-Liu/MultimodalOCR/blob/f9545f5ef36a9c7aa2c875464548c01164f38707/OCRBench/example.py) and the [GPT-4V](https://github.com/Yuliang-Liu/MultimodalOCR/blob/f9545f5ef36a9c7aa2c875464548c01164f38707/OCRBench/scripts/GPT4V.py) and [Gemini](https://github.com/Yuliang-Liu/MultimodalOCR/blob/f9545f5ef36a9c7aa2c875464548c01164f38707/OCRBench/scripts/Genimi.py) scripts apply the same matching logic.

**Ordinary sources:**

```text
string.lower().strip().replace("\n", " ")
```

This makes matching case-insensitive and replaces line feeds with spaces. It does **not** collapse repeated interior spaces, remove punctuation, convert units, perform edit-distance matching, or establish word boundaries.

**HME100k:**

```text
string.strip().replace("\n", " ").replace(" ", "")
```

This preserves case and removes ordinary ASCII spaces. It does not generally erase all Unicode whitespace, normalize arbitrary LaTeX syntax, or verify mathematical equivalence.

The rules apply to both the reference and the response. If references are a list, each alternative is checked independently. A record with a missing `predict` field, or the numeric sentinel `0`, is skipped by the scoring loop.

An empty response string is different from the numeric sentinel: it is scored zero against nonempty references. These code details are important when distinguishing missing inference, explicit refusal, and incorrect answers.

#### Matching fixtures

The following cases were executed against the unchanged scoring loops extracted from all three official files:

| Source / reference | Response | Result | Reason |
|---|---|---|---|
| Ordinary / `CENTRE` | `The sign says centre.` | 1 | Case-insensitive substring. |
| Ordinary / `art` | `cartoon` | 1 | No word-boundary constraint. |
| Ordinary / `test` | `This is not test` | 1 | Negation is not interpreted. |
| Ordinary / `New York` | `New` followed by a newline and `York` | 1 | Newline becomes a space. |
| Ordinary / `New York` | `New  York` | 0 | Double interior spaces are retained. |
| Ordinary / `02/02/2018` | `2 February 2018` | 0 | No date-equivalence normalization. |
| Ordinary / alternatives `1100`, `262` | `The value is 262.` | 1 | Any accepted alternative is sufficient. |
| HMER / `x + y` | `x+y` | 1 | Ordinary spaces are removed. |
| HMER / `A` | `a` | 0 | Case is preserved for formulas. |
| Ordinary / `CENTRE` | Empty string | 0 | No reference substring. |

These illustrate the metric, not additional model benchmark results. The short examples such as `art` are synthetic fixtures; the broad suite filters short reference answers to reduce this class of false positive.

#### What substring scoring cannot guarantee

A response can include the reference while also providing contradictory text or a different answer. It can list several guesses and receive credit if one contains an acceptable reference. Conversely, a correct paraphrase, unit conversion, alternate formatting, or equivalent formula can fail.

Thus:

$$
\text{reference containment}
\neq
\text{semantic correctness}
\neq
\text{complete transcription accuracy}.
$$

The metric addresses verbose output formatting, but does not replace a careful analysis of answer validity.

### 7. Aggregation and coverage

For task $t$, define:

$$
S_t=\sum_{i:t_i=t}r_i,\qquad
\operatorname{Acc}_t=100\frac{S_t}{N_t},
$$

where $N_t$ is the number of benchmark questions in that task. The compact total is the sum of the five family counts.

For the broad suite, per-source percentages divide the number of matched answers by the corresponding number of evaluated records. The example script distinguishes compact aggregation by checking whether the data list has **1,000 entries**, not by validating its identity.

A new evaluation should therefore verify:

1. The exact dataset file and all expected record identities.
2. Completion of inference for every question.
3. Missing responses and explicit refusals separately.
4. Component denominators and the raw-score scale.
5. The scoring code and model/prompt versions.

The scripts skip absent result fields during aggregation; their printed raw counts do not by themselves certify complete inference coverage. They also use a generic example file requiring model-specific implementation, not a ready-to-run universal model wrapper.

### 8. Proposed explanation for emergent OCR ability

Section 3.3 suggests that pretrained image encoders and language models can align visual features with language embeddings through a connector, such as a projection layer. Text-rich image-caption pretraining may supply OCR-relevant evidence even without a dedicated OCR task.

This is a plausible explanation, not a controlled causal result. The paper does not isolate all pretraining data, connector choices, or model capacities. In particular, a model's good OCR performance does not establish that it has never encountered text-recognition data.

## Training / data

### 1. No new model-training objective

The contribution is a benchmark and empirical study of existing multimodal systems. It does not train a new OCRBench model or specify one universal optimizer, schedule, training loss, or parameter count.

The comparisons are described as zero-shot task evaluations, but the evaluated models have different pretraining and instruction-tuning histories. "Zero-shot" means no task-specific examples or fine-tuning supplied by this evaluation, not no previous exposure to relevant images or OCR data.

### 2. Broad suite: published filtering versus released records

Section 3.1 filters questions whose answers contain fewer than **four symbols**, aiming to reduce accidental substring matches. It also describes choosing **3,000 question instances from some large datasets**.

The pinned [FullTest JSON](https://github.com/Yuliang-Liu/MultimodalOCR/blob/f9545f5ef36a9c7aa2c875464548c01164f38707/OCRBench/OCRBench/FullTest.json) contains **57,817 records**, **45,376 distinct image paths**, and **30 source identifiers**. Inspection confirms that all of its reference strings have at least four characters and none are empty.

The 30 release identifiers do not negate the paper's 29-dataset statement. Tables 1-2 have 17 recognition columns and 12 other-task columns, while the JSON represents the single ChartQA table column as separate `ChartQA` and `ChartQA_Human` source identifiers. The English/Chinese ESTVQA conditions are also explicitly separated in the evaluation.

Released per-source counts are:

| Source identifier | FullTest records |
|---|---:|
| IIIT5K | 2,134 |
| svt | 566 |
| IC13_857 | 733 |
| IC15_1811 | 1,495 |
| svtp | 570 |
| ct80 | 226 |
| cocotext | 3,000 |
| ctw | 1,318 |
| totaltext | 1,702 |
| HOST | 1,890 |
| WOST | 1,916 |
| WordArt | 1,150 |
| IAM | 3,000 |
| ReCTS | 3,000 |
| ORAND | 3,361 |
| NonSemanticText | 3,000 |
| SemanticText | 3,000 |
| STVQA | 2,121 |
| textVQA | 3,262 |
| ocrVQA | 3,212 |
| ESTVQA | 725 |
| ESTVQA_cn | 869 |
| docVQA | 4,335 |
| infographicVQA | 1,672 |
| ChartQA | 890 |
| ChartQA_Human | 670 |
| FUNSD | 431 |
| SROIE | 1,388 |
| POIE | 3,181 |
| HME100k | 3,000 |

*Source: complete released FullTest metadata at commit `f9545f5`; these are release counts, not a reconstruction of every historical inference run.*

The prose's 3,000-instance sampling description is not a universal release cap: several sources contain more than 3,000 records. Do not silently substitute source-dataset sizes or assume that every table entry used a fixed 3,000-question denominator.

### 3. Compact benchmark composition

Appendix A and Table 5 specify:

| Family | Component / source | Questions |
|---|---|---:|
| Recognition | Regular text | 50 |
| Recognition | Irregular text | 50 |
| Recognition | Artistic text | 50 |
| Recognition | Handwriting | 50 |
| Recognition | Digit strings | 50 |
| Recognition | Nonsemantic text | 50 |
| Scene-text VQA | STVQA | 50 |
| Scene-text VQA | TextVQA | 50 |
| Scene-text VQA | ESTVQA English | 50 |
| Scene-text VQA | OCRVQA | 50 |
| Document VQA | DocVQA | 50 |
| Document VQA | ChartQA augmented | 50 |
| Document VQA | ChartQA human | 50 |
| Document VQA | InfographicVQA | 50 |
| KIE | SROIE | 67 |
| KIE | FUNSD | 66 |
| KIE | POIE | 67 |
| HMER | HME100k | 100 |
| Total | All components | 1,000 |

*Source: Table 5; all counts checked against the compact release.*

The sampled recognition sources are distributed as follows:

- Regular: **15 IIIT5K**, **17 SVT**, and **18 IC13** questions.
- Irregular: **8 IC15**, **9 SVTP**, **9 CT80**, and **8 each COCOText, CTW, and Total-Text** questions.
- WordArt, IAM, ORAND, and NST contribute the other four 50-question recognition components.

*Source: compact JSON metadata.*

The compact file contains **25 source identifiers** and **930 distinct image paths**. It does **not** contain every broad-suite condition: for example, HOST, WOST, ReCTS, SemanticText, and Chinese ESTVQA are absent. Its aggregate therefore should not be presented as a comprehensive multilingual-text or occlusion score.

### 4. Manual correction and alternative answers

The authors manually inspect and correct the 1,000 selected questions and supply alternative correct answers (Section 3.3). The compact file permits either a reference string or a list of strings:

```json
{
  "dataset_name": "IIIT5K",
  "id": 2843,
  "image_path": "IIIT5K/test/918_1.png",
  "question": "what is written in the image?",
  "answers": "CENTRE",
  "type": "Regular Text Recognition"
}
```

This is the first actual compact-release record. Model inference adds `predict`; scoring adds `result`.

The broad suite's strict four-character filter should not be applied blindly to the corrected compact file. The compact references include **eight strings shorter than four characters in six POIE records**, for example `262`, `39`, `6mg`, and `43g`. None are empty.

These alternatives can capture legitimate forms or numerical readings, but they also reintroduce the short-substring sensitivity that the broad filtering aims to reduce. This is a release property, not an assumed annotation mistake.

### 5. Record identity and repeated images

The compact file has **1,000 distinct `(dataset_name, id)` pairs**, but only **857 distinct bare IDs**. IDs are source-local, so using only `id` as a dictionary key would collapse unrelated questions.

Repeated image paths are expected in question-answering settings because one page or scene can support multiple questions. Neither 930 compact image paths nor 45,376 FullTest paths imply a perceptual-duplicate audit.

The compact references were independently reviewed, so one should use the compact file itself rather than attempt to recreate it by taking the same numeric IDs from FullTest. The released files are not guaranteed to share a globally unique or stable ID scheme across all preprocessing steps.

### 6. Models, resolution, and generation

The paper studies **14 model configurations** overall; individual result tables contain different subsets. Table 3 has 12 compact-benchmark entries, while other tables additionally include models such as UniDoc and DocPedia.

Table 6 reports:

| Model | Language-model component | Reported input resolution |
|---|---|---:|
| BLIP2-OPT-6.7B | OPT-6.7B | 224 |
| mPLUG-Owl | LLaMA-2 7B | 224 |
| InstructBLIP | Vicuna-7B | 224 |
| LLaVAR | Vicuna-7B | 336 |
| BLIVA | Vicuna-7B | 224 |
| mPLUG-Owl2 | LLaMA-2 7B | 448 |
| LLaVA1.5-7B | Vicuna-7B | 336 |
| LLaVA1.5-13B | Vicuna-13B | 336 |
| MiniGPT4V2 | Llama2-Chat-7B | 224 |
| Monkey | Qwen-7B | 896 |
| UniDoc | Vicuna | 336 |
| DocPedia | Vicuna | 2,560 |
| GPT4V | `gpt-4-vision-preview` | Not specified in this table |
| Gemini | `gemini-pro-vision` | Not specified in this table |

*Source: Table 6. These are the table's resolution entries, not an exhaustive specification of cropping, aspect ratio, patching, or effective visual-token counts.*

Section 3.2 separately discusses Monkey's **1344 x 896** input. The scalar 896 in Table 6 should not be paraphrased as a fully specified 896-by-896 input policy.

The official GPT-4V script supplies the question and image, requests **500 maximum response tokens**, and does not set an explicit temperature in its payload. The Gemini script uses `gemini-pro-vision` and `generate_content` without an explicit generation configuration in the inspected call.

These details describe released scripts, not a guarantee of reproducibility against changing hosted APIs. Full optimizer, training-compute, inference-cost, and generation-policy specifications for every model are not supplied by this benchmark paper.

## Results

### 1. Original compact OCRBench scores

**These are raw correct-question counts, not percentages.** The component maxima are 300, 200, 200, 200, and 100; the total maximum is 1,000.

| Model | Recognition /300 | Scene VQA /200 | Document VQA /200 | KIE /200 | HMER /100 | Total /1000 |
|---|---:|---:|---:|---:|---:|---:|
| Gemini | 215 | 174 | 128 | 134 | 8 | 659 |
| GPT4V | 167 | 163 | 146 | 160 | 9 | 645 |
| Monkey | 174 | 161 | 91 | 88 | 0 | 514 |
| mPLUG-Owl2 | 153 | 153 | 41 | 19 | 0 | 366 |
| LLaVAR | 186 | 122 | 25 | 13 | 0 | 346 |
| LLaVA1.5-13B | 176 | 129 | 19 | 7 | 0 | 331 |
| LLaVA1.5-7B | 160 | 117 | 15 | 5 | 0 | 297 |
| mPLUG-Owl | 172 | 104 | 18 | 3 | 0 | 297 |
| BLIVA | 165 | 103 | 22 | 1 | 0 | 291 |
| InstructBLIP | 168 | 93 | 14 | 1 | 0 | 276 |
| BLIP2 | 154 | 71 | 10 | 0 | 0 | 235 |
| MiniGPT4V2 | 124 | 29 | 4 | 0 | 0 | 157 |

*Source: Table 3. Every total equals the sum of its five printed components.*

The main findings are:

- **Gemini leads by 14 points overall**, but GPT-4V is stronger on document VQA and KIE.
- **Formula transcription remains weak:** Gemini scores **8/100**, GPT-4V **9/100**, and the remaining entries zero.
- **Recognition alone does not predict document understanding:** LLaVAR has higher recognition than GPT-4V in this table, but much lower document and KIE scores.
- **Monkey is the strongest listed open model on this compact comparison**, at 514, but still trails both proprietary systems.

*Source: Table 3; the 14-point difference is calculated from its totals.*

A score of **659** corresponds to **65.9%** of the 1,000 questions, not 659%. Keep the original raw-score scale when comparing OCRBench entries in model reports.

### 2. GPT-4V coverage includes historical refusals

Section 3.3 reports that GPT-4V refused to answer **84 images** in OCRBench because of its safety-review behavior. This is a historical property of the evaluated interface, not a reason to assume the current model would make the same refusals.

The published **645/1,000** should not be silently converted to a success rate on a smaller non-refused subset. "84 images" also need not mean 84 distinct question records when images can support more than one question. The paper does not give a complete record-level refusal analysis that would justify a new denominator.

### 3. Broad recognition results: ordinary words versus difficult strings

Table 1's regular and irregular recognition percentages:

| Model | IIIT5K | SVT | IC13 | IC15 | SVTP | CT80 | COCO | CTW | Total-Text |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BLIP2-6.7B | 79.1 | 86.7 | 83.4 | 71.2 | 78.8 | 76.5 | 51.4 | 62.4 | 68.7 |
| mPLUG-Owl | 81.1 | 84.3 | 85.9 | 67.5 | 73.9 | 81.4 | 52.3 | 69.2 | 74.4 |
| InstructBLIP | 86.3 | 92.0 | 86.8 | 80.9 | 85.6 | 86.3 | 62.6 | 70.8 | 77.9 |
| LLaVAR | 84.0 | 87.6 | 87.7 | 79.4 | 84.0 | 84.5 | 61.9 | 69.5 | 75.6 |
| BLIVA | 86.5 | 90.6 | 87.3 | 80.9 | 87.7 | 86.7 | 64.8 | 71.2 | 78.1 |
| mPLUG-Owl2 | 80.9 | 69.6 | 79.8 | 53.9 | 53.5 | 74.8 | 52.0 | 59.1 | 60.9 |
| LLaVA1.5-7B | 84.2 | 85.7 | 86.4 | 71.9 | 79.8 | 82.7 | 55.6 | 66.8 | 73.2 |
| UniDoc | 91.9 | 89.2 | 90.9 | 78.0 | 80.3 | 88.2 | 64.1 | 75.3 | 78.2 |
| Monkey | 83.7 | 75.1 | 85.4 | 53.4 | 58.4 | 73.9 | 43.5 | 64.5 | 64.6 |
| Reported supervised SOTA | 96.6 | 93.0 | 96.7 | 85.7 | 89.3 | 89.9 | 64.4 | 78.6 | 80.1 |

*Source: Table 1. Supervised SOTA entries are source-specific reference results, not one jointly trained universal model.*

The remaining recognition conditions:

| Model | HOST | WOST | WordArt | IAM | ReCTS | ORAND | NST | ST |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BLIP2-6.7B | 59.8 | 69.4 | 68.4 | 32.9 | 0 | 1.2 | 13.0 | 82.6 |
| mPLUG-Owl | 49.7 | 62.7 | 72.1 | 34.8 | 0 | 13.5 | 44.7 | 92.3 |
| InstructBLIP | 67.8 | 78.8 | 73.7 | 42.6 | 0 | 18.4 | 25.3 | 89.7 |
| LLaVAR | 61.1 | 71.9 | 67.1 | 49.4 | 0 | 9.8 | 36.2 | 86.5 |
| BLIVA | 67.7 | 77.6 | 73.7 | 45.1 | 0 | 13.8 | 20.4 | 89.4 |
| mPLUG-Owl2 | 32.5 | 50.6 | 60.6 | 23.8 | 0 | 9.9 | 48.2 | 93.9 |
| LLaVA1.5-7B | 61.4 | 70.6 | 68.7 | 55.4 | 0 | 10.4 | 15.2 | 85.3 |
| UniDoc | 52.4 | 68.5 | n/a | n/a | n/a | n/a | n/a | n/a |
| Monkey | 43.3 | 54.9 | 67.7 | 30.3 | 13.1 | 29.1 | 56.5 | 95.5 |
| Reported supervised SOTA | 73.1 | 81.6 | 72.5 | 91.2 | 94.8 | 95.5 | 95.4 | 100.0 |

*Source: Table 1. HOST/WOST: heavily/weakly occluded text; NST/ST: nonsemantic/semantic rendered strings. `n/a` denotes an unreported entry.*

For the eight multimodal rows with both ST and NST entries, the average decline is **56.9625 percentage points**, rounding to the paper's **57.0**; the supervised reference declines **4.6 points**. This verifies the semantic-reliance observation numerically, although it does not isolate every architectural or training-data cause.

InstructBLIP and BLIVA reach **73.7** on WordArt, above the reported supervised **72.5**, but remain far below supervised references on IAM, ReCTS, and ORAND. Local successes do not establish robust transcription across scripts and arbitrary strings.

### 4. Broad text-grounded QA, documents, extraction, and formulas

Table 2's scene-text percentages:

| Model | STVQA | TextVQA | OCRVQA | ESTVQA English | ESTVQA Chinese |
|---|---:|---:|---:|---:|---:|
| BLIP2-6.7B | 20.9 | 23.5 | 9.7 | 40.7 | 0 |
| mPLUG-Owl | 30.5 | 34.0 | 21.1 | 52.7 | 0 |
| InstructBLIP | 27.4 | 29.1 | 41.3 | 48.6 | 0.1 |
| LLaVAR | 39.2 | 41.8 | 24.0 | 58.2 | 0 |
| BLIVA | 32.1 | 33.3 | 50.7 | 51.2 | 0.2 |
| mPLUG-Owl2 | 49.8 | 53.9 | 58.7 | 68.6 | 4.9 |
| LLaVA1.5-7B | 38.1 | 38.7 | 58.1 | 52.3 | 0 |
| UniDoc | 35.2 | 46.2 | 36.8 | n/a | n/a |
| DocPedia | 45.5 | 60.2 | 57.2 | n/a | n/a |
| Monkey | 54.7 | 64.3 | 64.4 | 71.0 | 42.6 |
| Reported supervised SOTA | 69.6 | 73.7 | 68.1 | 43.3 | 43.3 |

*Source: Table 2. The paper reports the same supervised ESTVQA value for both languages because the cited source does not separate them.*

Document, KIE, and HMER percentages:

| Model | DocVQA | InfoVQA | ChartQA | FUNSD | SROIE | POIE | HME100K |
|---|---:|---:|---:|---:|---:|---:|---:|
| BLIP2-6.7B | 3.2 | 11.3 | 3.4 | 0.2 | 0.1 | 0.3 | 0 |
| mPLUG-Owl | 7.4 | 20.0 | 7.9 | 0.5 | 1.7 | 2.5 | 0.1 |
| InstructBLIP | 4.5 | 16.4 | 5.3 | 0.2 | 0.6 | 1.0 | 0 |
| LLaVAR | 12.3 | 16.5 | 12.2 | 0.5 | 5.2 | 5.9 | 0 |
| BLIVA | 5.8 | 23.6 | 8.7 | 0.2 | 0.7 | 2.1 | 0.1 |
| mPLUG-Owl2 | 17.9 | 18.9 | 19.4 | 1.4 | 3.2 | 9.9 | 0 |
| LLaVA1.5-7B | 8.5 | 14.7 | 9.3 | 0.2 | 1.7 | 2.5 | 0 |
| UniDoc | 7.7 | 14.7 | 10.9 | 1.0 | 2.9 | 5.1 | 0.4 |
| DocPedia | 47.1 | 15.2 | 46.9 | 29.9 | 21.4 | 39.9 | n/a |
| Monkey | 50.1 | 25.8 | 54.0 | 24.1 | 41.9 | 19.9 | 0.2 |
| Reported supervised SOTA | 90.16 | 36.8 | 70.5 | 93.1 | 98.7 | 79.5 | 64.3 |

*Source: Table 2. These are the paper's evaluation/reference entries, not fresh evaluations under each original benchmark's official metric.*

The major picture is:

- Document and KIE performance is particularly low for several low-resolution general models.
- Monkey and DocPedia improve on many dense-document tasks, consistent with the paper's interest in higher-resolution input.
- Chinese ESTVQA remains weak for most listed models, while Monkey is substantially stronger.
- HMER remains extremely poor across the general multimodal entries.

Resolution is a plausible bottleneck, but these models also differ in language backbones, pretraining, instruction tuning, and architecture. The tables are not a controlled resolution-only ablation.

### 5. Later historical leaderboard entries in arXiv v7

The updated paper includes a separate Table 4 compiled from external leaderboard/model reports. Selected entries:

| Model | OCRBench score /1000 |
|---|---:|
| MiniCPM-V2.6 | 852 |
| InternVL2-Llama3-76B | 842 |
| CongRong | 827 |
| GLM-4v | 814 |
| MiniMonkey-2B | 802 |
| InternVL2-8B | 794 |
| Claude3.5-Sonnet | 788 |
| GPT-4o-mini-20240718 | 785 |
| Gemini-1.5-Pro | 754 |
| Qwen-VL-Plus | 726 |
| InternVL-Chat-V1.5 | 720 |
| Qwen-VL-Max | 684 |
| Gemini-1.0-Pro | 680 |
| Qwen-VL-Chat | 488 |

*Source: selected entries of Table 4, arXiv v7. They are not the original Table 3 runs.*

The existence of later higher scores demonstrates why the original ranking should not be presented as current state of the art. It also does not justify merging a later model variant into an older row: for example, Table 3's Gemini **659** and Table 4's Gemini-1.0-Pro **680** are separately reported entries.

### 6. Qualitative errors reveal what the score can hide

![Original Figure 2: GPT-4V and Gemini errors on blurry text, handwriting, arbitrary strings, formulas, and direct-answer instructions.](_assets/benchmark_2023_ocrbench/gpt4v-gemini-failures.png)

*Original Figure 2, Section 3.3.* The figure contrasts literal reference strings with fluent but incorrect readings. Its receipt example also shows why semantic paraphrasing can fail the benchmark's requested direct transcription: formatting is part of the task contract.

The failure patterns include:

- **Blurry text:** insufficient visual evidence can trigger guessing or abstention.
- **Handwriting:** letter shapes are interpreted as a different familiar word.
- **Nonsemantic strings:** arbitrary characters are regularized into common words or a familiar digit sequence.
- **Formulas:** the model generates a common mathematical pattern instead of faithfully transcribing the image.
- **Instruction adherence:** it reformats a date despite being asked to use the exact image text.

These examples support a distinction between semantic understanding and faithful transcription. They do not establish that every error has the same cause or that all contemporary models share the same failures.

## Limitations & follow-ups

### 1. Metric permissiveness and formatting sensitivity

Substring scoring is simple and accommodates explanations, but can reward accidental matches, multiple guesses, or contradictions. Short accepted alternatives are especially sensitive. It also rejects many semantically valid paraphrases and equivalent mathematical expressions.

The benchmark should be supplemented with exact transcription, structured-field validation, task-specific metrics, or manual analysis when those properties matter. A high OCRBench score is not a guarantee of complete page parsing or character-level reliability.

### 2. Coverage is uneven and the compact set is not fully multilingual

The broad suite includes Chinese and occluded-text conditions, but the compact benchmark does not include all of them. The paper itself identifies missing multilingual documents, more challenging scenarios, and text detection as future coverage needs (Section 4).

Recognition contributes more weight than HMER. Source sampling, corrected aliases, repeated images, and different task formats also affect what the total measures. Scores on compact OCRBench cannot replace separate evaluations of small text, long documents, handwriting, and multilingual transcription.

### 3. Model comparisons are not controlled causal experiments

Different models use different training data, vision encoders, connectors, language models, resolutions, and instruction tuning. The paper's visual-language alignment hypothesis and resolution explanation are useful directions, not proofs that one factor alone causes the observed ranking.

The supervised-SOTA rows draw on source-specific methods and metrics. Their comparisons provide context, but should not be portrayed as one universal supervised system evaluated under precisely the same conversational-output protocol.

Appendix C makes several differences explicit. PARSeq is trained on the ST and MJ synthetic recognition sources and tested on real recognition datasets; ReCTS uses a TPS-ResNet reference measured by normalized edit distance rather than this substring metric. IAM's supervised reference is obtained from AttentionHTR's reported **8.76 word error rate**, converted in the appendix to **91.24 word accuracy** and printed as **91.2** in Table 1. ESTVQA's reference does not separate English and Chinese. Document, KIE, and HMER references come from different specialized methods, including ERNIE-Layout/DocPrompt, StrucTexT, and a Counting-Aware Network.

### 4. Hosted-model and inference coverage matter

Hosted APIs can change, refuse inputs, or fail. The released scripts have missing-response paths, and the generic example requires implementation work. A successful script exit or a printed score is not enough to show that all expected records were answered.

Preserve raw predictions and record coverage; do not silently drop failures or renormalize the benchmark denominator. Report model identifiers, prompt changes, generation configuration, evaluation date, image preprocessing, and score implementation.

### 5. Dataset provenance and identity need careful handling

Public source data can overlap pretraining material. This benchmark does not establish that every model was evaluated on previously unseen visual text.

Source-local IDs are not globally unique. Repeated images and differences between FullTest and the corrected compact file mean that data assembly should be validated explicitly. The official image and results archives are linked from the repository; this recap inspects metadata and scoring without downloading all source images or rerunning the models.

### 6. Version and source clarifications

- **29 datasets versus 30 identifiers:** the paper's tables and the released JSON represent ChartQA conditions at different granularity.
- **Broad versus compact filtering:** FullTest satisfies the four-character minimum, but corrected compact alternatives include eight shorter strings.
- **Sampling is not a universal 3,000-record cap:** several released source groups exceed that size.
- **14 configurations versus 12 compact rows:** different tables evaluate/report different model subsets.
- **Resolution notation is incomplete:** Monkey's table entry 896 and the prose's 1344 x 896 are not a fully interchangeable preprocessing specification.
- **Historical updates are separate:** later Table 4 entries should not be substituted into the original controlled Table 3 comparison.

These distinctions avoid inventing discrepancies where the paper reports different scopes, while making genuine reproduction details explicit.

### 7. Related and successor work

- **[OCRBench v2](https://arxiv.org/abs/2501.00321)** expands text-centric evaluation to bilingual localization and reasoning, with broader tasks and different evaluation machinery. Its English/Chinese scores are not the original 1,000-point OCRBench scale.
- **[DocVQA](benchmark_2020_docvqa.md)** focuses on document-image questions and ANLS-based answer evaluation. It complements OCRBench's broader OCR diagnosis, but its original metric is not the substring test.
- **[ChartQA](benchmark_2022_chartqa.md)** focuses on chart grounding and numerical reasoning. Its gold-versus-extracted-table settings help separate perception from reasoning, and its relaxed accuracy differs from OCRBench.
- **[MathVista](benchmark_2023_mathvista.md)** studies mathematical reasoning in visual contexts with answer extraction and typed normalization. HMER transcription and mathematical problem solving are different tasks.

## Links

- **arXiv:** [abs, pinned v7](https://arxiv.org/abs/2305.07895v7); [HTML, pinned v7](https://arxiv.org/html/2305.07895v7); [PDF, pinned v7](https://arxiv.org/pdf/2305.07895v7).
- **Code:** [official MultimodalOCR repository](https://github.com/Yuliang-Liu/MultimodalOCR); [original OCRBench folder](https://github.com/Yuliang-Liu/MultimodalOCR/tree/f9545f5ef36a9c7aa2c875464548c01164f38707/OCRBench); [inspected scoring example](https://github.com/Yuliang-Liu/MultimodalOCR/blob/f9545f5ef36a9c7aa2c875464548c01164f38707/OCRBench/example.py).
- **Source pin:** release metadata and code inspected at commit `f9545f5ef36a9c7aa2c875464548c01164f38707`, dated **25 December 2026**. This later repository snapshot must not be assumed identical to every historical evaluation run.
- **Hugging Face:** [officially linked OCRBench leaderboard space](https://huggingface.co/spaces/echo840/ocrbench-leaderboard). The original paper's dataset JSON and image-download links are supplied in the repository.
- **Project page:** [OCRBench README](https://github.com/Yuliang-Liu/MultimodalOCR/tree/main/OCRBench).
- **Data:** [compact OCRBench JSON](https://github.com/Yuliang-Liu/MultimodalOCR/blob/f9545f5ef36a9c7aa2c875464548c01164f38707/OCRBench/OCRBench/OCRBench.json); [FullTest JSON](https://github.com/Yuliang-Liu/MultimodalOCR/blob/f9545f5ef36a9c7aa2c875464548c01164f38707/OCRBench/OCRBench/FullTest.json); [image and saved-result links](https://github.com/Yuliang-Liu/MultimodalOCR/tree/main/OCRBench#data).
- **Blog posts:** no separate blog post was used as technical evidence.
- **Talks / videos:** no separate author video was used as technical evidence.
- **OpenReview / venue page:** [journal article](https://link.springer.com/article/10.1007/s11432-024-4235-6); [DOI](https://doi.org/10.1007/s11432-024-4235-6).
- **Papers-with-Code:** no separate entry was used as evidence; the historical updated results are explicitly sourced to Table 4.
- **Related / successor papers:** [OCRBench v2](https://arxiv.org/abs/2501.00321); [DocVQA](benchmark_2020_docvqa.md); [ChartQA](benchmark_2022_chartqa.md); [MathVista](benchmark_2023_mathvista.md).
- **BibTeX:**

```bibtex
@article{liu2024ocrbench,
  title = {OCRBench: On the Hidden Mystery of OCR in Large Multimodal Models},
  author = {Liu, Yuliang and Li, Zhang and Huang, Mingxin and Yang, Biao
            and Yu, Wenwen and Li, Chunyuan and Yin, Xu-Cheng
            and Liu, Cheng-Lin and Jin, Lianwen and Bai, Xiang},
  journal = {Science China Information Sciences},
  volume = {67},
  number = {12},
  year = {2024},
  month = dec,
  doi = {10.1007/s11432-024-4235-6},
  url = {https://doi.org/10.1007/s11432-024-4235-6}
}
```
