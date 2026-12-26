# MathVista: Mathematical Reasoning in Visual Contexts - Lu et al., 2023

> **Paper:** *MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts*  
> **arXiv:** [2310.02255v3](https://arxiv.org/abs/2310.02255v3), revised **21 January 2024**; first posted **3 October 2023**.  
> **Venue:** ICLR 2024, oral presentation.  
> **Authors:** Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao.  
> **Affiliations:** UCLA; University of Washington; Microsoft Research, Redmond.

## TL;DR

MathVista evaluates whether foundation models can combine **visual interpretation with mathematical reasoning**, rather than solving text-only mathematics or merely reading numbers from an image. It contains **6,141 problems from 31 source datasets**, covering **five tasks, seven overlapping reasoning skills, and 19 visual-context classes**, with a **1,000-example `testmini`** development subset and a **5,141-example `test`** evaluation subset (Section 2; Table 1). In the paper's historical `testmini` evaluation, GPT-4V reaches **49.9%**, versus **34.8%** for Multimodal Bard, **33.9%** for caption/OCR-augmented program-of-thought GPT-4, and **60.3%** for the measured human group (Table 2). The benchmark's important methodological contribution is a three-stage **response generation, answer extraction, and typed normalization/scoring** protocol; its later evaluator changes must be distinguished from the paper-era implementation.

## Problem & motivation

### Mathematical competence is not purely textual

A model can solve an equation when every relevant quantity is written explicitly and still fail when it must first:

- Read a graph's scale and associate a curve with the right legend.
- Recognize an equal-angle mark in a geometry diagram.
- Determine which objects in a scene satisfy a numerical relation.
- Infer a pattern in an abstract puzzle.
- Interpret a scientific illustration before selecting and applying a formula.

These are not interchangeable with OCR. Recognizing the text "12" does not identify which length it labels; reading two axis ticks does not determine the minimum of a plotted function; listing objects does not establish a geometric relationship.

Earlier benchmarks often isolate one visual form, such as charts, geometry diagrams, or synthetic scenes. Text-only math datasets cannot expose perception errors, while broad visual-question answering datasets contain many questions requiring recognition or factual recall rather than mathematical transformation. MathVista consolidates these settings into a more systematic test (Sections 1-2).

### The target is reasoning grounded in the image

The collection guidelines aim for:

1. Multiple tasks and topics.
2. Diverse visual contexts and mathematical skills.
3. Different difficulty levels.
4. Answer formats supporting reproducible accuracy evaluation.

The human filtering instructions distinguish reasoning from simply reading a number, recalling a date, or counting objects without a further operation. Positive examples require mathematical transformations or more abstract inference, such as recognizing a sequence rule (Appendix D.2).

This boundary is an annotation guideline, not a proof that every retained question has the same reasoning depth. Some examples can be partially solved from textual clues or answer distributions, which is why the paper includes question-only and guessing baselines.

![Original Figure 1: historical model and human accuracy across mathematical skills and visual contexts.](_assets/benchmark_2023_mathvista/historical-capability-results.png)

*Original Figure 1, introduction.* The broad performance profile matters as much as the overall score. A model can be relatively strong on geometry or function plots while remaining weak on everyday numerical commonsense or abstract logic. These are the paper's historical models and evaluation conditions, not a current leaderboard.

## Key idea

### Consolidate tasks, but keep the dimensions of evaluation separate

Each problem can be represented as:

$$
x_i=(I_i,q_i,C_i,\tau_i,p_i,u_i,m_i),
$$

where:

- $I_i$ is the image.
- $q_i$ is the question.
- $C_i$ is the optional list of multiple-choice alternatives.
- $\tau_i$ specifies the question and answer types.
- $p_i$ is the requested decimal precision when relevant.
- $u_i$ is an optional unit.
- $m_i$ contains metadata such as source, task, visual context, grade, language, and reasoning skills.

The benchmark evaluates a model response through a pipeline:

$$
r_i=M_\theta(\operatorname{Prompt}(x_i)),\qquad
e_i=E(r_i,q_i,C_i,\tau_i),\qquad
\hat a_i=\mathcal N(e_i,C_i,\tau_i,p_i).
$$

$M_\theta$ is the evaluated model, $r_i$ its response, $E$ the answer extractor, $e_i$ the short extracted answer, and $\mathcal N$ the type-specific normalizer. The final normalized answer $\hat a_i$ is compared with reference $a_i$:

$$
\operatorname{Acc}
=\frac{100}{N}\sum_{i=1}^{N}\mathbf 1[\hat a_i=a_i].
$$

$N$ is the number of evaluated examples and $\mathbf 1$ an indicator. This formalizes the protocol described in Section 3.1; MathVista does not introduce a new neural architecture or a benchmark-specific model-training loss.

The crucial distinction is that **answer extraction is not answer correctness judgment**. The extractor is supposed to recover what the evaluated model answered, even when that answer is wrong. Typed normalization then makes the final comparison deterministic for fixed extractions and a fixed evaluator version.

### Three complementary model conditions

The paper separates:

1. **Question-only LLMs:** receive the question, options, and answer-format instructions, but no image-derived information.
2. **Augmented LLMs:** also receive an image caption and/or OCR output from external visual systems.
3. **Large multimodal models:** receive the image directly alongside the question.

This separation helps distinguish language priors, loss in textual visual descriptions, and actual multimodal perception. An augmented LLM is not a vision-free system: its input depends on an external visual model, including Multimodal Bard for the reported caption-augmented experiments.

## How it works

### 1. Collection and evaluation architecture

The following diagram reconstructs the benchmark pipeline:

```mermaid
flowchart TD
    A["Existing math-targeted visual datasets"] --> D["Curated problem pool"]
    B["General VQA: numeric and quantity-word filtering"] --> C["Three-expert mathematical-reasoning review"]
    C --> D
    N["New IQTest, FunctionQA, and PaperQA problems"] --> D
    D --> M["Task, context, skill, grade, and language metadata"]
    M --> S["Source-aware split: testmini and test"]
    S --> Q["Question, choices, units, and answer-format hint"]
    S --> I["Image"]
    I --> V["Caption and OCR systems"]
    Q --> L["Question-only or augmented LLM"]
    V --> L
    Q --> MM["Multimodal model"]
    I --> MM
    L --> R["Natural-language response or program-assisted result"]
    MM --> R
    R --> E["Short-answer extraction"]
    E --> F["Version-pinned typed normalization"]
    F --> O["Exact answer comparison"]
    O --> P["Overall and metadata-conditioned accuracy"]
```

The benchmark's method is this data and evaluation system. Its figures do not define a new trainable encoder, fusion layer, or decoder that should be recreated as a MathVista model.

### 2. Five tasks are not the same as seven reasoning skills

The **task** labels describe the kind of problem:

| Task | Meaning |
|---|---|
| Figure question answering, FQA | Answer questions about information and relationships in figures, especially charts and plots. The collected figure tasks also include puzzle-style examples, so this label is not synonymous with statistical reasoning. |
| Geometry problem solving, GPS | Infer geometric quantities or relationships from diagrams and mathematical statements. Diagram conventions and constraints can be essential. |
| Math word problem, MWP | Solve numerically grounded everyday problems with accompanying visual information, such as tables or synthetic scenes. |
| Textbook question answering, TQA | Apply subject knowledge and mathematical reasoning to educational or scientific material. |
| Visual question answering, VQA | Answer mathematically relevant questions about more general visual contexts, including natural images and structured scenes. |

*Source: Section 2.1; source assignments in Appendix C.4.*

The **reasoning skills** are overlapping annotations (Table 3):

| Skill | Reported share | What it tests |
|---|---:|---|
| Arithmetic reasoning | 34.1% | Operations on numbers and their properties, including transformations of numerical information. |
| Statistical reasoning | 30.5% | Data analysis, measures such as mean/median/mode, trends, dispersion, and related inferences. |
| Algebraic reasoning | 28.5% | Variables, equations, expressions, functions, and their graphical properties. |
| Geometry reasoning | 23.3% | Spatial relationships and properties of two- and three-dimensional figures. |
| Numeric commonsense | 14.0% | Practical numerical judgments, time, estimates, and everyday quantitative relations. |
| Scientific reasoning | 10.7% | Mathematical relationships, formulas, and quantities in scientific settings. |
| Logical reasoning | 3.8% | Deduction, pattern recognition, sequences, and abstract inference. |

One problem may require several skills, so these percentages must not be added as if they were a partition. Task, skill, and visual context are separate axes: for example, Figure 2's FunctionQA example is labeled TQA, function plot, college level, and algebraic reasoning.

### 3. Visual inputs and information bottlenecks

The dataset includes **19 visual-context classes** (Table 1). Released metadata distinguishes geometry diagrams, synthetic scenes, bar charts, natural images, scientific figures, tables, function plots, abstract scenes, puzzle tests, scatter plots, line plots, pie charts, document images, map charts, medical images, radar charts, violin plots, heatmaps, and word clouds.

This diversity matters because different visual errors require different solutions:

- OCR can recover labels but may miss which line or region they belong to.
- A caption may summarize a plot while omitting precise extrema or geometric constraints.
- A visual model may recognize the general scene but misread a small decimal or symbol.
- A correctly transcribed diagram may still require mathematical knowledge not supplied in the image.

The experiments therefore compare question-only input, textual visual augmentation, and direct image input rather than treating all three as equivalent.

### 4. Query construction

The response-generation prompt includes the question, choices when applicable, units when supplied, and an answer-type hint (Appendix F.3; Table 9).

The main requested output forms are:

| Question / answer type | Expected final answer |
|---|---|
| Multiple choice / text | An option letter, such as `A` or `B`. |
| Free form / integer | An integer value. |
| Free form / one-decimal float | A floating-point value at one-decimal precision. |
| Free form / two-decimal float | A floating-point value at two-decimal precision. |
| Free form / list | A Python-style list representation. |

The [released query builder](https://github.com/lupantech/MathVista/blob/0974c94b76933e5a08e4199afe82b37e96f98d05/evaluation/build_query.py) appends captions under `Image description:` and OCR under `Image detected text:` when the respective conditions are enabled. Few-shot demonstrations can include natural-language solutions or Python programs.

The answer-format hint is public task metadata, not a reference answer. Supplying the unit and requested precision reduces ambiguity about whether the model should return, for example, an integer, a decimal, or a list.

### 5. Chain-of-thought and program-of-thought conditions

The evaluated language models use zero-shot or few-shot prompting. In the paper's terminology:

- **Chain-of-thought, CoT:** demonstrations and responses use natural-language explanations before a final answer.
- **Program-of-thought, PoT:** the model generates a program whose execution supplies a numerical or symbolic result.

Conceptually, a program-assisted condition is:

$$
P_i=M_\theta(q_i,\operatorname{Caption}(I_i),\operatorname{OCR}(I_i)),
\qquad
z_i=\operatorname{Execute}(P_i).
$$

$P_i$ is the generated program and $z_i$ its execution result. The response/execution result still has to enter the benchmark's extraction and normalization process.

Execution can reduce arithmetic mistakes, but it does not repair incorrectly perceived inputs. A perfectly executed program using the wrong bar height still returns the wrong answer. Conversely, an imperfect caption may preserve just enough information to get one question right.

The paper's generated programs are experimental model outputs, not trusted benchmark infrastructure. They should be executed only in an appropriately isolated environment. No released model-generated programs were executed for this recap.

### 6. Answer extraction

Section 3.1 uses an LLM such as GPT-4 to extract a short answer from a longer response. The prompt in Table 8 provides **five examples** covering integers, one- and two-decimal floats, lists, and option letters.

The paper reports **more than 99.5% extraction accuracy on a preliminary 200-example study**. This is the authors' reported extractor check, not an independently established guarantee for every model, response format, language, or later API version.

The pinned [extraction implementation](https://github.com/lupantech/MathVista/blob/0974c94b76933e5a08e4199afe82b37e96f98d05/evaluation/extract_answer.py) also has fast paths:

1. An empty response produces an empty extraction.
2. A multiple-choice response exactly equal to an available choice is returned directly.
3. A response directly parseable as an integer or float can be returned without the extraction LLM.
4. Optional quick extraction recognizes a particular quoted-answer pattern.
5. Otherwise, a few-shot prompt containing the query and response is sent to the extraction model.

These shortcuts describe the inspected release; the paper does not spell out every branch. A successful answer-extraction call is not a certificate that the model's answer is correct, and changing the extractor can change end-to-end benchmark scores even if the answering model is unchanged.

### 7. Typed normalization and exact scoring

MathVista's final evaluation is **not ChartQA's 5% relaxed numerical accuracy**. It compares normalized answers exactly, with floating-point answers rounded to their specified precision.

For a floating-point extraction $e_i$ and precision $p_i$, the released normalizer uses:

$$
\mathcal N_{\mathrm{float}}(e_i,p_i)
=\operatorname{str}\left(
\operatorname{round}(\operatorname{float}(e_i),p_i)
\right).
$$

The actual semantics are Python's floating-point parsing and rounding, including binary floating-point representation and round-to-even behavior. This is not a relative-error threshold.

For multiple choice, the normalizer:

1. Strips surrounding whitespace from string extractions.
2. Looks for the first parenthesized letter, converting it to uppercase.
3. Maps a recognized option letter to the corresponding choice text.
4. Otherwise, chooses the closest choice text by Levenshtein edit distance.

For fallback matching:

$$
j^\star=\operatorname*{arg\,min}_{j}d_{\mathrm{edit}}(e_i,C_{i,j}),
\qquad
\hat a_i=C_{i,j^\star}.
$$

$C_{i,j}$ is choice $j$ and $d_{\mathrm{edit}}$ the insertion/deletion/substitution distance. The implementation uses the first minimum in choice order when distances tie. It does not impose a similarity threshold.

For list answers, the normalizer converts the extraction to a string. It does not implement a general semantic comparison of list elements or ignore differences in string formatting.

#### Historical and current integer handling differ

Two code snapshots are relevant:

- **Paper-era snapshot:** [`ed0d56d`](https://github.com/lupantech/MathVista/blob/ed0d56de2146e75ec9d389ffce6e8af05431e846/evaluation/calculate_score.py), dated **4 October 2023**, before arXiv v3.
- **Current inspected snapshot:** [`0974c94`](https://github.com/lupantech/MathVista/blob/0974c94b76933e5a08e4199afe82b37e96f98d05/evaluation/calculate_score.py), dated **22 December 2026**.

The historical integer branch uses:

```text
str(int(float(extraction)))
```

This truncates noninteger numerical extractions toward zero. The current branch first requires the parsed floating-point value to be integral, otherwise returning no normalized answer.

The current evaluator also offers `--ignore_empty_extractions`, which rejects empty, explicit non-answer, and some out-of-range option-letter extractions instead of forcing them onto a choice. **That flag is opt-in.** With the default fallback, even an empty multiple-choice extraction can map to a shortest choice and accidentally score correctly.

The guard preserves legitimate choice text such as `None` when it is itself an offered answer. Its existence should not be confused with a universally enabled change to the original protocol.

Selected normalization fixtures:

| Supplied extraction and answer type | Paper-era result | Current result | Meaning |
|---|---|---|---|
| `3.0`, integer | `3` | `3` | Integral float spelling is accepted. |
| `1.5`, integer | `1` | No answer | Truncation was removed. |
| `-0.5`, integer | `0` | No answer | Historical truncation also affected negative values. |
| `1.25`, float with precision 1 | `1.2` | `1.2` | Uses Python rounding, not a 5% tolerance. |
| `1,000`, integer | No answer | No answer | No thousands-separator removal in this branch. |
| `(b)`, choices `Yes`, `No` | `No` | `No` | Parenthesized letters are uppercased and mapped. |
| `[1,2]`, list, supplied as a string | `[1,2]` | `[1,2]` | The string is retained; no list canonicalization occurs. |
| `N/A`, choices `Yes`, `No`, current opt-in guard enabled | Not available | No answer | The optional guard avoids nearest-choice assignment. |

These fixtures concern **extracted answers entering normalization**, not every possible full model response. They were checked against the unchanged relevant helper functions; the Levenshtein-dependent fallback and complete API/Hugging Face evaluation pipeline were inspected but not executed.

For reproducible comparisons, retain the response, extracted answer, normalized prediction, reference, evaluator commit, extraction-model configuration, and any normalization flags. A newer implementation should not be assumed to reproduce every historical score.

### 8. Fine-grained accuracy

For skill $s$, the reported subgroup accuracy has the form:

$$
\operatorname{Acc}_s=
100\,
\frac{\sum_i\mathbf 1[s\in S_i]\mathbf 1[\hat a_i=a_i]}
{\sum_i\mathbf 1[s\in S_i]},
$$

where $S_i$ is the set of skills attached to problem $i$. Because skill sets overlap, the seven skill scores cannot be averaged to reconstruct overall accuracy.

Task labels form a different grouping. Their overall contribution is weighted by the number of evaluated examples, not by an unweighted mean of the five task accuracies. Small groups, especially rare source datasets and visual contexts, also have higher sampling variability.

## Training / data

### 1. This is an evaluation benchmark, not a new training recipe

The main study evaluates existing foundation models through prompting and their existing visual interfaces. It does not train a new MathVista network or supply a standard benchmark training split. `testmini` is provided for development and resource-limited evaluation; `test` is the larger evaluation set.

Few-shot demonstrations, generated captions, OCR preprocessing, and program execution are parts of the inference protocol. They should not be described as a new supervised fine-tuning objective or an additional vision encoder trained by this paper.

### 2. Collection from existing datasets

Section 2.2 combines:

- **2,666 problems from nine math-targeted visual datasets.** Existing annotations may include natural-language solutions, programs, parsing structures, or grounded theorems.
- **2,739 problems from 19 general VQA datasets.** The authors review more than 70 datasets, identify usable public sources, and automatically filter for likely mathematical questions using numerical answers or quantity-related words.
- **736 newly annotated problems** from three new collections.

Each source is capped at **400 examples** to reduce domination by one large source.

The general-VQA filtering stage initially yields **4,949 candidates**. Three expert annotators judge whether each problem actually involves mathematical reasoning, and majority voting plus source balancing yields the final collection. The filtering instructions include `Yes`, `No`, and a sparingly used `Unsure` option. Appendix D.2 reports **Fleiss' kappa of 0.775** for this annotation process.

Automatic filtering uses words associated with comparisons, operations, statistics, and shapes, such as maximum, difference, average, ratio, and triangle (Table 6). Such words generate candidates; they are not themselves a sufficient definition of reasoning.

### 3. Newly collected datasets

![Original Figure 2: IQTest, FunctionQA, and PaperQA examples with metadata.](_assets/benchmark_2023_mathvista/new-dataset-examples.png)

*Original Figure 2, Section 2.2.* The three new sources fill different gaps: abstract numerical patterns, mathematical functions shown as curves, and quantitative reasoning over research figures. The metadata beneath each example illustrates the distinction between task, context, grade, and reasoning skill.

- **IQTest:** **228 examples**, involving abstract patterns, inductive reasoning, and numerical relationships in puzzle diagrams. The sources include online learning platforms.
- **FunctionQA:** **400 examples**, emphasizing function plots and reasoning about variables, expressions, equations, and functional properties.
- **PaperQA:** **108 examples in the inspected release**, involving academic figures, charts, and tables. The paper describes sources including papers appearing on Hugging Face in August 2023, but its Section 2.2 prose says **107**; the discrepancy is explained below.

Graduate students in STEM fields annotate the new problems, followed by review. The paper reports **six disagreements among 736 newly collected problems**, corresponding to approximately **99.2% initial answer agreement**, with disagreements resolved through discussion (Section 2.2).

### 4. Dataset statistics

| Statistic | Paper value |
|---|---:|
| Total problems | 6,141 |
| Multiple-choice problems | 3,392, or 55.2% |
| Free-form problems | 2,749, or 44.8% |
| Problems with auxiliary annotations | 5,261, or 85.6% |
| Newly annotated problems | 736, or 12.0% |
| Unique images | 5,487 |
| Unique question texts | 4,746 |
| Unique answers | 1,464 |
| Source datasets | 31 |
| Existing general-VQA sources | 19 |
| Existing math-targeted sources | 9 |
| New sources | 3 |
| Visual-context classes | 19 |
| Maximum question length | 213 |
| Maximum answer length | 27 |
| Maximum number of choices | 8 |
| Average question length | 15.6 |
| Average answer length | 1.2 |
| Average number of choices | 3.4 |

*Source: Table 1. The table's length measures are reproduced as reported; its tokenization is not fully specified.*

The **5,487 unique images** should not be confused with the **6,141 example-specific image paths** in the release. Separate problem IDs can refer to repeated visual content. Likewise, a shared short question such as a request to find an unknown quantity need not represent a duplicated full problem.

The inspected release has **2,461 integer**, **272 float**, and **16 list** free-form answers, plus **3,392 multiple-choice text** answers. These are counts derived from all released problem metadata, not additional paper table entries. The counts sum to 6,141, and the three free-form types sum to 2,749.

### 5. All 31 sources and their released problem counts

The following counts are computed from the pinned `testmini.json` and `test.json`, using the source identities described in Appendix C.4:

| Source group | Dataset | Problems |
|---|---|---:|
| Existing math-targeted | GEOS | 119 |
| Existing math-targeted | Geometry3K | 400 |
| Existing math-targeted | GeoQA+ | 400 |
| Existing math-targeted | UniGeo | 400 |
| Existing math-targeted | CLEVR-Math | 400 |
| Existing math-targeted | IconQA | 400 |
| Existing math-targeted | TabMWP | 400 |
| Existing math-targeted | SciBench | 94 |
| Existing math-targeted | TheoremQA | 53 |
| Existing general VQA | FigureQA | 400 |
| Existing general VQA | DVQA | 400 |
| Existing general VQA | ChartQA | 317 |
| Existing general VQA | PlotQA | 105 |
| Existing general VQA | Super-CLEVR | 400 |
| Existing general VQA | KVQA | 382 |
| Existing general VQA | AI2D | 267 |
| Existing general VQA | VQA2.0 | 188 |
| Existing general VQA | TQA | 85 |
| Existing general VQA | DocVQA | 59 |
| Existing general VQA | ScienceQA | 38 |
| Existing general VQA | MapQA | 30 |
| Existing general VQA | VQA-AS | 26 |
| Existing general VQA | A-OKVQA | 16 |
| Existing general VQA | TextVQA | 14 |
| Existing general VQA | ParsVQA-Caps | 4 |
| Existing general VQA | VQA-RAD | 4 |
| Existing general VQA | VizWiz | 2 |
| Existing general VQA | PMC-VQA | 2 |
| New | IQTest | 228 |
| New | FunctionQA | 400 |
| New | PaperQA | 108 |

*Source: full released [testmini metadata](https://github.com/lupantech/MathVista/blob/0974c94b76933e5a08e4199afe82b37e96f98d05/data/testmini.json) and [test metadata](https://github.com/lupantech/MathVista/blob/0974c94b76933e5a08e4199afe82b37e96f98d05/data/test.json); counts independently checked across both splits.*

The group totals are **2,666**, **2,739**, and **736**, respectively. The cap applies to sources, not to an equal number of examples in each task or skill.

### 6. Metadata, annotation quality, and splits

Each released problem includes an ID, question, image path, choices when applicable, unit, precision, question type, answer type, and metadata. The public development split also includes reference answers; the repository's `test.json` omits them.

Metadata includes:

```text
split, language, image width, image height, source,
category, task, context, grade, skills
```

Reasoning labels are initially obtained from source information and checked by experts. On **1,000 examples**, automatic and human labeling have **94.1% exact agreement on the entire skill set** and **98.79% agreement on individual labels** (Section 2.3). These are different agreement measures and should not be interchanged.

The split is:

| Split | Problems | Intended role | Reference answers in repository JSON |
|---|---:|---|---|
| `testmini` | 1,000 | Development and lower-cost evaluation | Present |
| `test` | 5,141 | Larger standard evaluation | Omitted |

*Source: Section 2.4; checked against the released JSON files.*

The authors describe source-aware sampling, using an initial per-source threshold of **four**, followed by proportional sampling. They report source-distribution **KL divergence 0.008** and **total variation distance 0.035** between `testmini` and the full set (Section 2.4). These statistics support distributional similarity, not a guarantee of identical rankings or identical difficulty for every model.

The released subset includes very small source groups, so the sampling description should not be paraphrased as a guarantee of four development examples from every source. For example, `testmini` contains one PMC-VQA and two ParsVQA-Caps problems.

The full metadata also contains **5,737 English**, **400 Chinese**, and **four Persian** problems. Grade counts are **1,272 elementary-school**, **1,895 high-school**, **661 college**, and **2,313 not-applicable** examples. These are independently counted metadata categories; the four Persian examples do not support broad claims about Persian mathematical capability.

### 7. Baselines and inference settings

The paper evaluates **12 foundation models**, with multiple prompt/input conditions for the language models:

- Three LLM families: ChatGPT, GPT-4, and Claude-2.
- Seven open multimodal baselines: IDEFICS, mPLUG-Owl, miniGPT-4, LLaMA-Adapter-V2, LLaVAR, InstructBLIP, and LLaVA.
- Two proprietary multimodal systems: Multimodal Bard and GPT-4V.

For augmented LLMs, the caption source is Multimodal Bard and OCR comes from EasyOCR. The captioning instruction requests fine-grained image content, including objects, relationships, and text (Appendix F.4).

The LLM settings in Table 11 are:

| Model | Identifier | Temperature | Maximum tokens |
|---|---|---:|---:|
| Claude-2 | `claude-2` | 0 | 1,024 |
| ChatGPT | `gpt-3.5-turbo` | 0 | 1,024 |
| GPT-4 | `gpt-4-0613` | 0 | 1,024 |

The LMM settings in Table 12 vary:

| Model | Reported generation configuration |
|---|---|
| IDEFICS-9B-Instruct | Maximum 256 new tokens; temperature 1.0. |
| mPLUG-Owl-LLaMA-7B | Sampling enabled; top-k 5; maximum length 512. |
| miniGPT4-LLaMA-2-7B | One beam; temperature 1.0; maximum 300 new tokens and length 1,000. |
| LLaMA-Adapter-V2-7B | Maximum generation length 256; temperature 0.1; top-p 0.75. |
| LLaVAR | Sampling enabled; temperature 0.2; maximum 1,024 new tokens. |
| InstructBLIP-Vicuna-7B | Sampling disabled; five beams; length 1-256; top-p 0.9; repetition penalty 1.0; temperature 1. |
| LLaVA-LLaMA-2-13B | Sampling enabled; temperature 0.2; maximum 1,024 new tokens. |
| Multimodal Bard | Web chatbot evaluation, 8-10 September 2023. |
| GPT-4V | Web chatbot evaluation, 7-15 October 2023. |

GPT-4V is manually evaluated because API access was unavailable for this study. Appendix H.1 specifies the same input queries as other LMMs, with responses collected in **one chat round and no additional feedback**. The later interactive and self-consistency examples are separate investigations, not part of the 49.9% single-round score.

The paper does not provide a complete aggregate API-cost or inference-compute budget. No such budget should be inferred from parameter counts or from the presence of program execution.

### 8. Human performance protocol

Appendix F.6 assigns each `testmini` question to **five AMT annotators**, requiring more than **5,000 completed HITs** and acceptance above **99%**. Each task contains **five test questions and two qualification questions**, with a **20-minute** time limit.

Only workers who pass the qualification questions and report at least a high-school education are retained. The reported **60.3%** is the result of this human study, not a claim about the maximum performance of mathematical experts or every individual human (Table 2).

The paper does not fully spell out all aggregation details needed to independently reconstruct the human score from raw worker responses. Its separate **\$18/hour** compensation statement concerns the Bard response-assessment task in Appendix F.7; it should not automatically be assigned to every annotation activity in the paper.

## Results

**All accuracies below are percentages.** Results are from the pinned paper, not contemporary API reruns or the current online leaderboard. `Q` denotes question and formatting information, `C+O` denotes caption plus OCR, and `I` denotes direct image input.

### 1. Complete testmini overall and task results

| Model / condition | Input | Overall | FQA | GPS | MWP | TQA | VQA |
|---|---|---:|---:|---:|---:|---:|---:|
| Random chance | Heuristic | 17.9 | 18.2 | 21.6 | 3.8 | 19.6 | 26.3 |
| Frequent guess | Heuristic | 26.3 | 22.7 | 34.1 | 20.4 | 31.0 | 24.6 |
| Zero-shot ChatGPT | Q | 23.5 | 21.9 | 26.9 | 9.1 | 38.6 | 23.5 |
| Zero-shot GPT-4 | Q | 26.1 | 22.3 | 37.0 | 7.0 | 39.2 | 27.4 |
| Zero-shot Claude-2 | Q | 26.4 | 21.9 | 34.1 | 13.4 | 36.1 | 29.1 |
| Two-shot CoT Claude-2 | Q | 24.4 | 18.6 | 29.8 | 9.7 | 33.5 | 34.1 |
| Two-shot CoT ChatGPT | Q | 26.8 | 20.1 | 36.5 | 8.6 | 44.9 | 28.5 |
| Two-shot CoT GPT-4 | Q | 29.2 | 20.1 | 44.7 | 8.6 | 46.2 | 31.3 |
| Two-shot PoT ChatGPT | Q | 25.1 | 19.0 | 30.8 | 16.1 | 38.0 | 25.7 |
| Two-shot PoT GPT-4 | Q | 26.0 | 20.1 | 33.2 | 8.1 | 44.9 | 28.5 |
| Two-shot CoT Claude-2 | Q + C+O | 33.2 | 26.0 | 31.7 | 35.5 | 48.1 | 30.2 |
| Two-shot CoT ChatGPT | Q + C+O | 33.2 | 27.5 | 29.3 | 36.0 | 49.4 | 29.1 |
| Two-shot CoT GPT-4 | Q + C+O | 33.2 | 27.9 | 31.7 | 31.2 | 51.9 | 28.5 |
| Two-shot PoT ChatGPT | Q + C+O | 26.8 | 24.5 | 26.4 | 23.7 | 33.5 | 27.9 |
| Two-shot PoT GPT-4 | Q + C+O | 33.9 | 30.1 | 39.4 | 30.6 | 39.9 | 31.3 |
| IDEFICS-9B-Instruct | Q + I | 19.8 | 21.6 | 21.1 | 6.5 | 25.9 | 24.0 |
| mPLUG-Owl-LLaMA-7B | Q + I | 22.2 | 22.7 | 23.6 | 10.2 | 27.2 | 27.9 |
| miniGPT4-LLaMA-2-7B | Q + I | 23.1 | 18.6 | 26.0 | 13.4 | 30.4 | 30.2 |
| LLaMA-Adapter-V2-7B | Q + I | 23.9 | 21.2 | 25.5 | 11.3 | 32.3 | 31.8 |
| LLaVAR | Q + I | 25.2 | 21.9 | 25.0 | 16.7 | 34.8 | 30.7 |
| InstructBLIP-Vicuna-7B | Q + I | 25.3 | 23.1 | 20.7 | 18.3 | 32.3 | 35.2 |
| LLaVA-LLaMA-2-13B | Q + I | 26.1 | 26.8 | 29.3 | 16.1 | 32.3 | 26.3 |
| Multimodal Bard | Q + I | 34.8 | 26.0 | 47.1 | 29.6 | 48.7 | 26.8 |
| GPT-4V, playground | Q + I | 49.9 | 43.1 | 50.5 | 57.5 | 65.2 | 38.0 |
| Human study | Q + I | 60.3 | 59.7 | 48.4 | 73.0 | 63.2 | 55.9 |

*Source: Table 2, `testmini`, 1,000 problems. Each model row retains its own prompting and input conditions.*

The main conclusions are:

- **GPT-4V improves substantially but remains below the measured human overall score:** **15.1 points** above Bard and **10.4 points** below humans.
- **The strongest augmented LLM is close to Bard:** PoT GPT-4 reaches **33.9**, compared with Bard's **34.8**. This is a pipeline comparison, not evidence that images are unnecessary.
- **The evaluated open LMMs remain weak:** all seven are below the **26.3** frequent-guess baseline overall, despite receiving images.
- **Visual augmentation can change the task profile rather than uniformly improving every category.** Two-shot CoT GPT-4 rises from **29.2 to 33.2** overall with caption/OCR, but GPS falls from **44.7 to 31.7** while MWP rises from **8.6 to 31.2**.

All differences above are calculated from Table 2 and are **absolute percentage points**, not relative percentage improvements.

The frequent-guess baseline is built from answer frequencies in `testmini` itself (Appendix F.1). For example, it selects an option according to the number of choices, and uses common numerical/list answers for free-form types. It is an answer-prior diagnostic, not a learned general-purpose model or a uniform random-choice baseline.

### 2. Skill results reveal complementary weaknesses

| Model / condition | ALG | ARI | GEO | LOG | NUM | SCI | STA |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random chance | 21.7 | 14.7 | 20.1 | 13.5 | 8.3 | 17.2 | 16.3 |
| Frequent guess | 33.1 | 18.7 | 31.4 | 24.3 | 19.4 | 32.0 | 20.9 |
| Two-shot CoT GPT-4, Q only | 41.6 | 19.3 | 41.0 | 18.9 | 13.9 | 47.5 | 18.9 |
| Two-shot CoT GPT-4, caption/OCR | 33.5 | 30.9 | 32.2 | 13.5 | 12.5 | 58.2 | 37.9 |
| Two-shot PoT GPT-4, caption/OCR | 37.4 | 31.7 | 41.0 | 18.9 | 20.1 | 44.3 | 37.9 |
| InstructBLIP-Vicuna-7B | 21.8 | 27.1 | 20.7 | 18.9 | 20.4 | 33.0 | 23.1 |
| LLaVA-LLaMA-2-13B | 27.3 | 20.1 | 28.8 | 24.3 | 18.3 | 37.3 | 25.1 |
| Multimodal Bard | 46.5 | 28.6 | 47.8 | 13.5 | 14.9 | 47.5 | 33.0 |
| GPT-4V, playground | 53.0 | 49.0 | 51.0 | 21.6 | 20.1 | 63.1 | 55.8 |
| Human study | 50.9 | 59.2 | 51.4 | 40.7 | 53.8 | 64.9 | 63.9 |

*Source: selected rows of Table 2. ALG: algebraic; ARI: arithmetic; GEO: geometry; LOG: logical; NUM: numeric commonsense; SCI: scientific; STA: statistical reasoning.*

GPT-4V is not best on every skill. Its **21.6 logical** and **20.1 numeric-commonsense** scores contrast with human **40.7** and **53.8**; InstructBLIP is slightly higher on numeric commonsense at **20.4**. Conversely, GPT-4V exceeds this human group's algebraic score, **53.0 versus 50.9** (Table 2).

It also exceeds the measured human group on GPS and TQA in the task table. These category-level comparisons do not mean it exceeds mathematical experts generally, nor do they eliminate the overall human gap.

The paper additionally analyzes visual contexts and grade levels in Figures 34-35 and Appendix H. It reports strengths on some structured plots and diagrams alongside weaknesses in abstract scenes, natural images, and intricate visual relationships. The examples identify both perception and reasoning failures, not just one universal bottleneck.

### 3. Larger-test results are similar in scale, not identical

| Model / condition | Overall | FQA | GPS | MWP | TQA | VQA |
|---|---:|---:|---:|---:|---:|---:|
| Random chance | 17.86 | 15.46 | 24.12 | 4.54 | 23.36 | 24.33 |
| Frequent guess | 23.48 | 20.97 | 27.18 | 16.27 | 26.06 | 28.87 |
| Two-shot CoT GPT-4, caption/OCR | 30.50 | 27.21 | 35.91 | 21.30 | 43.13 | 28.17 |
| Two-shot PoT GPT-4, caption/OCR | 31.74 | 27.58 | 37.35 | 23.87 | 43.00 | 30.27 |
| LLaVA-LLaMA-2-13B | 25.40 | 22.86 | 24.57 | 18.15 | 35.82 | 29.69 |

*Source: Table 13, `test`, 5,141 problems.*

For the two augmented GPT-4 conditions, the larger-test overall scores are **2.70** and **2.16 points** below their `testmini` scores, respectively, calculated from Tables 2 and 13. Report the split explicitly: a `testmini` score and a `test` score are not the same measurement.

GPT-4V's headline **49.9% is a `testmini` result**, not a 5,141-question `test` result supplied in Table 13.

### 4. Captions, OCR, and more demonstrations are not interchangeable fixes

![Original Figure 36: LLM accuracy under different visual-information inputs.](_assets/benchmark_2023_mathvista/visual-input-ablation.svg)

*Original Figure 36, Appendix G.5.* The ablation compares the same language-model conditions with different textual visual inputs. It illustrates the importance of what the perception stage preserves: text recognition and scene summaries provide different information, and neither guarantees faithful diagram structure.

Appendix G.6 finds that more demonstrations do not reliably improve all models:

- Question-only GPT-4 gains **1.4 points** from two to four shots.
- Caption/OCR-augmented CoT Claude-2 drops **3.4 points** over the same change.
- Augmented PoT ChatGPT and GPT-4 gain **3.4** and **1.4 points**, respectively.

*Source: Appendix G.6; Figure 37.*

Appendix G.7 reports a modest few-shot improvement for IDEFICS in its initial study, while noting that in-context performance can be unstable for multimodal systems. The evidence supports testing the actual prompting/input combination rather than assuming that a larger shot count is always better.

### 5. Correct answers can be supported by incorrect explanations

The authors ask AMT workers to assess Bard responses on **250 instances**, checking both answer and explanation quality (Section 3.5; Appendix F.7).

![Original Figure 4a: Bard answer and explanation quality categories.](_assets/benchmark_2023_mathvista/bard-answer-explanation-errors.svg)

*Original Figure 4a, Section 3.5.* Final-answer accuracy and explanation quality are different measurements. Some responses receive the correct answer despite incomplete or incorrect reasoning, while others contain useful intermediate reasoning but an incorrect final answer.

The plot reports:

| Answer / explanation category | Reported share |
|---|---:|
| Correct answer, correct explanation | 21.2% |
| Correct answer, partially correct explanation | 6.8% |
| Correct answer, wrong explanation | 8.1% |
| Not applicable | 4.5% |
| Incorrect answer, correct explanation | 3.2% |
| Incorrect answer, partially correct explanation | 11.7% |
| Incorrect answer, wrong explanation | 44.6% |

*Source: Figure 4a. Shares are rounded and concern the assessed responses, not a new full-test accuracy table.*

Figure 4b further categorizes **wrong explanations**: correct reasoning with hallucination **18.6%**, correct reasoning with wrong calculations **19.5%**, incorrect reasoning with hallucination **49.6%**, and incorrect reasoning with wrong calculations **12.4%**. These are conditional explanation-category percentages; **49.6% should not be quoted as an unconditional hallucination rate over every benchmark response**.

The qualitative examples show why this distinction matters. One geometry response reaches the correct option through an invalid description of the diagram and an inappropriate formula. A caption-augmented response can also reach the right answer while repeating fabricated details from the caption (Figures 5-6).

### 6. Released result artifacts support the historical headlines

Inspection of the pinned author-repository artifacts confirms:

- Bard's 1,000 saved `testmini` records contain **348 correct normalized predictions**, matching **34.8%**.
- Caption/OCR-augmented two-shot PoT GPT-4's 1,000 records contain **339 correct normalized predictions**, matching **33.9%**.
- The GPT-4V score summary reports **499 / 1,000**, matching **49.9%**.

*Sources: [Bard saved results](https://github.com/lupantech/MathVista/blob/0974c94b76933e5a08e4199afe82b37e96f98d05/results/bard/output_bard.json), [PoT GPT-4 saved results](https://github.com/lupantech/MathVista/blob/0974c94b76933e5a08e4199afe82b37e96f98d05/results/gpt4/output_gpt4_2shot_code_use_caption_ocr.json), and [GPT-4V score summary](https://github.com/lupantech/MathVista/blob/0974c94b76933e5a08e4199afe82b37e96f98d05/results/gpt4v/scores_gpt4v_playground.json).*

For the first two artifacts, the check compares saved normalized predictions with public reference answers and verifies the stored correctness flags. It is not a new run of the answering model, extraction LLM, or historical program executor, and does not imply that current normalization must produce identical predictions.

### 7. Self-verification, self-consistency, and dialogue are exploratory analyses

Appendix H goes beyond the single-round benchmark:

**Self-verification:** GPT-4V sometimes notices that a candidate or intermediate result violates a constraint, then revises its approach without user feedback. This can reject an impossible quantity or an answer that fails the original conditions. The paper also shows persistent failures and weaker behavior in some non-English examples (Appendix H.5).

**Self-consistency:** obtain multiple responses and select the most common extracted answer:

$$
\hat a_{\mathrm{SC}}
=\operatorname*{arg\,max}_{a}
\sum_{k=1}^{K}\mathbf 1[\hat a^{(k)}=a].
$$

$K$ is the number of sampled responses and $\hat a^{(k)}$ the answer from response $k$. The paper shows examples correcting perception mistakes, arithmetic mistakes, and hallucinations, but also examples where repeated failures do not produce the right answer (Appendix H.6).

**Multi-turn human-AI interaction:** user hints can help the model revise visual interpretations, recheck computations, apply domain knowledge, and combine information across turns. Ambiguous hints and misunderstood abstract shapes can still prevent success (Appendix H.7).

These case studies suggest useful directions; they do not supply a controlled, benchmark-wide improvement estimate at a fixed sampling or interaction budget. They should not be folded into the single-round 49.9% result or described as a guarantee that repeated generation repairs perception.

## Limitations & follow-ups

### 1. Coverage and annotation are broad but incomplete

The benchmark inherits source-specific conventions, visual distributions, and annotation formats. The **85.6% auxiliary-annotation coverage** in Table 1 does not mean every example has a unified, complete step-by-step solution: annotations may instead be programs, logical forms, theorems, or other source-specific material (Appendix B).

The source cap helps balance datasets, but does not equalize tasks, skills, languages, or difficulty. Rare classes and small subgroups provide limited statistical precision. The data also remains costly to expand because high-quality visual mathematics requires careful interpretation and expert review.

The dataset card declares **CC BY-SA 4.0** for the dataset release. Researchers should still examine source provenance and applicable terms when redistributing material from the constituent collections.

### 2. Evaluation has more moving parts than one final accuracy number

- **Extraction dependence:** the answer extractor can fail, reinterpret a response, or change behavior across model versions. Fixed extractions make scoring deterministic; a full LLM-mediated pipeline is not automatically invariant.
- **Normalization dependence:** historical integer truncation differs from the current integral-value requirement. List formatting and nearest-choice fallback can also affect scores.
- **Optional non-answer handling:** the current rejection flag is not enabled by default. Scores with different settings are different protocols.
- **Input dependence:** captions and OCR may contain errors or omit relevant geometry. Augmented LLM results include the capabilities and costs of external visual systems.
- **Interface dependence:** the historical Bard and GPT-4V results use dated chatbot interfaces; current products are not frozen copies of those systems.
- **Human-baseline dependence:** qualified crowdworker performance is not an expert upper bound. Category-level superhuman comparisons must retain that qualification.
- **Budget dependence:** multiple samples, program execution, and interactive hints require additional resources or information. They are not equivalent to single-round image-question answering.

### 3. Public development data and inherited images complicate contamination analysis

`testmini` is explicitly available for development, so repeated prompt selection can overfit it. The hidden `test` references reduce direct answer leakage but do not establish that all constituent images or questions were unseen during foundation-model pretraining.

The paper's unique-image count is lower than the number of examples, and many sources predate the benchmark. Filename separation alone is not a perceptual-duplicate or pretraining-contamination audit. No attempt was made here to reconstruct private `test` answers from source datasets.

### 4. Source inconsistencies and version boundaries

**PaperQA count:** Section 2.2 says **107**, but the released metadata contains **108**. The released source totals then reconcile exactly:

$$
228+400+108=736,\qquad
2666+2739+736=6141.
$$

Table 1's newly annotated total is also 736. This recap preserves the paper's prose discrepancy instead of silently turning 107 into an alleged verified count.

**Bard versus GPT-4V ranking:** Section 3.5 retains wording that Bard has the highest average accuracy, but the updated Table 2 and abstract show GPT-4V at **49.9**, above Bard's **34.8**. The recap follows the updated quantitative table, not that stale sentence.

**Ablation reference:** the text calls the visual-input ablation "Table 36," but the displayed item is **Figure 36**. The local figure and citations use the displayed figure number.

**Image counts:** 6,141 problem-specific image filenames do not contradict 5,487 unique image contents. They measure different things and should not be relabeled interchangeably.

### 5. What to study next

- **[MathVerse](https://arxiv.org/abs/2403.14624)** investigates whether multimodal mathematical systems genuinely use diagrams rather than relying on textual information. It is particularly relevant to the distinction between visual grounding and text-only problem solving exposed by MathVista.
- **[MATH-Vision](https://arxiv.org/abs/2402.14804)** focuses on visually grounded mathematical problems from competitions, providing another difficulty and subject-coverage perspective. Its results are not directly interchangeable with MathVista scores.
- **[ChartQA](benchmark_2022_chartqa.md)** isolates chart interpretation, arithmetic, and visual references. Its gold-versus-extracted-table comparison complements MathVista's caption/OCR-versus-image conditions, but the final numerical scoring rules differ.
- **[DocVQA](benchmark_2020_docvqa.md)** emphasizes document-image information extraction and layout-aware reading. It helps distinguish reading problems from the additional mathematical transformations required here.
- **[MMMU](benchmark_2023_mmmu.md)** broadens expert-level multimodal evaluation across disciplines. It complements MathVista's mathematics-centered organization rather than replacing its detailed visual/numerical diagnostics.

## Links

- **arXiv:** [abs, pinned v3](https://arxiv.org/abs/2310.02255v3); [HTML, pinned v3](https://arxiv.org/html/2310.02255v3); [PDF, pinned v3](https://arxiv.org/pdf/2310.02255v3).
- **Code:** [official repository](https://github.com/lupantech/MathVista); [inspected current snapshot](https://github.com/lupantech/MathVista/tree/0974c94b76933e5a08e4199afe82b37e96f98d05); [paper-era normalizer](https://github.com/lupantech/MathVista/blob/ed0d56de2146e75ec9d389ffce6e8af05431e846/evaluation/calculate_score.py).
- **Hugging Face:** [AI4Math/MathVista dataset and dataset card](https://huggingface.co/datasets/AI4Math/MathVista).
- **Project page:** [MathVista](https://mathvista.github.io/), including leaderboard and example exploration.
- **Blog posts:** the [author announcement](https://twitter.com/lupantech/status/1717313355780964608) is linked from the official repository; primary technical claims here use the paper and code.
- **Talks / videos:** consult the [project page](https://mathvista.github.io/) and ICLR venue materials; no separate video was used as evidence.
- **OpenReview / venue page:** [ICLR 2024 paper entry](https://openreview.net/forum?id=KUNzEQMWU7); venue/oral status is also stated on the official project page.
- **Papers-with-Code:** the dataset card identifies the benchmark as `mathvista`; no separate leaderboard entry was used as evidence.
- **Related / successor papers:** [ChartQA](benchmark_2022_chartqa.md); [DocVQA](benchmark_2020_docvqa.md); [MMMU](benchmark_2023_mmmu.md); [MathVerse](https://arxiv.org/abs/2403.14624); [MATH-Vision](https://arxiv.org/abs/2402.14804).
- **BibTeX:**

```bibtex
@inproceedings{lu2024mathvista,
  title = {MathVista: Evaluating Mathematical Reasoning of Foundation Models
           in Visual Contexts},
  author = {Lu, Pan and Bansal, Hritik and Xia, Tony and Liu, Jiacheng
            and Li, Chunyuan and Hajishirzi, Hannaneh and Cheng, Hao
            and Chang, Kai-Wei and Galley, Michel and Gao, Jianfeng},
  booktitle = {The Twelfth International Conference on Learning Representations},
  year = {2024},
  url = {https://openreview.net/forum?id=KUNzEQMWU7}
}
```
