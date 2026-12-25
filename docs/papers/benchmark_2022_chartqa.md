# ChartQA: Visual and Logical Reasoning over Charts - Masry et al., 2022

> **Paper:** *ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning*  
> **arXiv:** [2203.10244v1](https://arxiv.org/abs/2203.10244v1), posted **19 March 2022**; the only arXiv version.  
> **Venue:** Findings of ACL 2022, pages 2263-2279; [DOI: 10.18653/v1/2022.findings-acl.177](https://doi.org/10.18653/v1/2022.findings-acl.177).  
> **Authors:** Ahmed Masry, Do Xuan Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque.  
> **Affiliations:** York University; Nanyang Technological University; Salesforce Research.

## TL;DR

ChartQA asks models to answer natural-language questions about **real charts**, combining reading, visual grounding, and numerical reasoning rather than merely retrieving a table cell. It introduces **32,719 question-answer pairs over 20,882 distinct charts**, including **9,608 human-written** and **23,111 machine-generated** questions, and evaluates both gold-table and automatically extracted-table settings (Section 3; Table 2). Its new **VisionTaPas** baseline combines a table-language encoder with an image encoder and cross-modal attention, reaching **61.84%** test accuracy with gold tables but **45.52%** with extracted tables; a PlotQA-pretrained VL-T5 reaches **51.84%** in the extracted-table setting (Tables 5-6). These are historical results from this paper, not current state of the art; reproducing them also requires distinguishing the paper's relaxed numerical metric from the exact-match checks in the released model code.

## Problem & motivation

### A chart is more than the numbers printed inside it

A chart-question answering system must connect language to several representations simultaneously:

- **Text:** titles, axis labels, legend entries, category names, and printed values identify the subject and units.
- **Visual encodings:** position, bar length, line color, and pie-slice size determine which data the question refers to.
- **Data relationships:** maxima, minima, comparisons, differences, ratios, counts, and trends require operations over more than one observation.
- **Answer generation:** the correct answer may be a newly computed number that never appears verbatim in the image or table.

For example, "What is the peak value of the orange line?" requires grounding *orange* to a particular series before finding its maximum. "Which year has the most divergent opinions?" can require comparing two series within each year and then finding the year with the largest difference. A table-only model may lose the color cue, while an image-only answer classifier may lack the output vocabulary needed to express a novel arithmetic result.

Earlier chart datasets such as FigureQA and DVQA rely heavily on synthetic charts and constrained question generation. PlotQA increases scale and numerical reasoning, but template-generated questions still do not cover the linguistic and visual references people naturally use. ChartQA's central motivation is to evaluate these missing capabilities on real-world visualizations (Sections 1-2).

### Two input conditions must not be conflated

Let a dataset contain $N$ examples:

$$
\mathcal D=\{(c_i,t_i,q_i,a_i)\}_{i=1}^{N}.
$$

Here $c_i$ is a chart image, $t_i$ its underlying data table, $q_i$ a question, and $a_i$ the reference answer. The paper studies:

1. **Gold-table access:** predict an answer from the chart, question, and correct underlying table. This helps separate reasoning and visual grounding from table reconstruction.
2. **Automatically extracted tables:** first estimate $\hat t_i=E(c_i)$ using a chart-data extraction system, then predict from the chart, question, and $\hat t_i$. This is the more realistic complete pipeline.

These are not equivalent evaluation conditions. The second introduces OCR, calibration, grouping, and numerical estimation errors before the QA model sees the question. Table-only baselines omit the image input, while the multimodal baselines can also inspect image features.

![Original Figure 2: chart-question answering with an extracted table and visual features.](_assets/benchmark_2022_chartqa/chartqa-pipeline.png)

*Original Figure 2, Section 4.* The figure separates the table-extraction path from the visual-feature path. A multimodal answerer can use both, rather than assuming that reconstructing a table preserves every visual attribute. The drawn table is schematic and contains entries that disagree with the displayed chart; the source-figure consistency notes below explain why its individual numbers should not be treated as an execution trace.

## Key idea

### Preserve both the symbolic and visual views

The paper's contribution has two complementary parts:

1. **A benchmark construction strategy:** collect challenging human questions and augment them with questions generated from chart summaries, retaining real chart styles.
2. **A multimodal baseline:** combine an encoder specialized for question-table reasoning with an encoder for chart appearance, then allow the two representations to exchange information before selecting cells and operations.

The high-level prediction problem is:

$$
\hat a=
\begin{cases}
f_\theta(c,t,q), & \text{gold-table condition},\\
f_\theta(c,E(c),q), & \text{extracted-table condition}.
\end{cases}
$$

Here $f_\theta$ is an answerer with learned parameters $\theta$, and $E$ is the separate chart-data extractor. The table supplies an explicit structure for arithmetic; the image supplies information such as color and layout that a numerical table may discard.

For VisionTaPas, write the initial textual-tabular and visual representations as:

$$
H^{(0)}=\operatorname{TaPas}(q,t)\in\mathbb R^{L_t\times d},
\qquad
V^{(0)}=\operatorname{ViT}(c)\in\mathbb R^{L_v\times d}.
$$

$L_t$ is the number of question/table tokens, $L_v$ the number of visual tokens, and $d$ the compatible hidden width; batch dimensions are omitted. Cross-modal layers update both streams so that a phrase such as "the orange line" can influence which table cells are selected.

**Important distinction:** VisionTaPas is not a general executable-program generator. Its answer space is structured around cell selection, a finite operation inventory, and fixed-vocabulary answers. An answer requiring a sum followed by a subtraction can exceed its supported computation even when the relevant cells are visible.

## How it works

### 1. End-to-end data flow

The following is a reconstruction of the paper's system, not an original paper figure:

```mermaid
flowchart TD
    I["Chart image"] --> E["ChartOCR-derived extraction: marks, text, axes, legends"]
    E --> X["Estimated table"]
    G["Gold underlying table"] --> S{"Experimental table condition"}
    X --> S
    S --> T["Question + table tokens"]
    Q["Natural-language question"] --> T
    T --> A["T5: text encoder-decoder"]
    T --> B["TaPas: table-language encoder"]
    T --> C["VL-T5: multimodal encoder-decoder"]
    I --> R["Mask R-CNN chart-region features"]
    R --> C
    I --> V["ViT: image-patch encoder"]
    B --> F["VisionTaPas: four bidirectional cross-modal blocks"]
    V --> F
    B --> H["Cell-selection and aggregation heads"]
    F --> H2["Cell selection + extended operations and fixed answers"]
    A --> O["Generated answer string"]
    C --> O
    H --> O2["Selected or computed answer"]
    H2 --> O2
    O --> M["Relaxed numeric / exact textual evaluation"]
    O2 --> M
```

T5 and TaPas provide table-only comparisons. VL-T5 and VisionTaPas add visual information through different mechanisms. The same gold-versus-extracted table distinction applies independently of whether the answerer also receives visual features.

### 2. Chart image to data table

The extraction module extends [ChartOCR](https://openaccess.thecvf.com/content/WACV2021/html/Luo_ChartOCR_Data_Extraction_From_Charts_Images_via_a_Deep_Hybrid_WACV_2021_paper.html), a hybrid of learned localization and chart-specific rules (Section 4.1; Appendix A.3).

#### Detect chart elements

The system identifies the plot area, text regions, axes, legends, and chart-specific data marks:

- **Bar charts:** corners defining individual bars.
- **Line charts:** characteristic points along lines.
- **Pie charts:** sector boundaries and related geometry.

The paper names CRAFT in its text-processing stage, but does not provide a complete recognizer specification. CRAFT itself is a text detector; naming it is not sufficient to specify every OCR component needed to reproduce the pipeline.

#### Convert geometry to numbers

For bars and lines, positions are interpreted using the scale inferred from axis ticks. On a linear axis, the conceptual calibration is an affine transformation:

$$
v(y)=v_1+\frac{y-y_1}{y_2-y_1}(v_2-v_1).
$$

$y$ is a mark's image coordinate; $(y_1,v_1)$ and $(y_2,v_2)$ are two coordinate-value correspondences. The image's downward-pointing vertical axis is handled by the actual correspondences, not by assuming that larger pixel coordinates mean larger values. This equation makes the calibration principle explicit; it is not a new numbered equation proposed by the paper.

For pie charts, sector angles determine proportions. A full implementation must also handle the chart's stated units and any total needed to convert a proportion into an absolute value.

#### Associate values with labels and series

Recovered numbers are not yet a table. They must be associated with:

- Category labels, typically through proximity or alignment.
- Series names, using legend colors when available.
- Positional relationships when color or explicit legends are insufficient.

The output is a structured table that downstream QA models can serialize or encode. A number can be geometrically accurate but assigned to the wrong category or legend entry, producing an incorrect answer later.

![Original Figure 7: element localization, value estimation, and table reconstruction.](_assets/benchmark_2022_chartqa/chart-data-extraction.png)

*Original Figure 7, Appendix A.3.* The example exposes three distinct error opportunities: detecting the correct marks and text, converting their geometry into values, and assembling rows/columns with the correct labels. The reconstructed values need not exactly equal printed chart labels, motivating numerical tolerance during QA evaluation.

#### What the extraction-quality metric actually measures

Appendix A.4 defines a clipped relative numerical distance:

$$
D(g,p)=\min\left(1,\left|\frac{g-p}{g}\right|\right).
$$

$g$ is a ground-truth numerical value and $p$ a predicted value. A cost matrix compares values from the two tables, and a minimum-cost assignment finds correspondences. The paper normalizes chart cost by $K=\max(N_g,N_p)$, where $N_g$ and $N_p$ are the respective numbers of numerical values, then averages $1-\operatorname{cost}/K$ over charts.

The pinned [released extraction evaluator](https://github.com/vis-nlp/ChartQA/blob/044eabfc306abfe9340c5741f0093aefc5973d06/Data%20Extraction/evaluate_data_extraction.py) makes several implementation choices that matter:

1. It removes `%` characters and attempts floating-point conversion, dropping strings that cannot be converted.
2. It flattens numerical values, so text labels and row/column associations are not part of the score.
3. Its distance uses $g+10^{-15}$ in the denominator, avoiding the paper equation's direct division by zero.
4. It runs SciPy's assignment on a **rectangular** cost matrix, and divides matched cost by the larger list length without adding a separate penalty for unmatched values.
5. If the extracted numerical list is empty, the main evaluation loop assigns zero.

For the nonempty numerical lists handled by that implementation, its score can be written:

$$
S(g,p)=1-\frac{
\displaystyle\min_{\mathcal M}
\sum_{(i,j)\in\mathcal M}
\min\left(1,\left|\frac{g_i-p_j}{g_i+10^{-15}}\right|\right)}
{\max(N_g,N_p)}.
$$

$\mathcal M$ is the minimum-cost one-to-one matching of size $\min(N_g,N_p)$. Because unmatched values contribute no additional cost, gold values `[10]` and predictions `[10, 999]` receive score **1** under this formula. Thus the reported extraction score is neither full-table exact accuracy nor a guarantee that every number and label is correct. The rectangular implementation is more specific than the paper's underspecified assignment notation.

### 3. T5: treat chart QA as text-to-text generation

[T5](backbone_2019_t5-prefix-lm.md) is the text-only encoder-decoder baseline. The table is flattened and concatenated with the question:

```text
Question: <question tokens> Table: <flattened table tokens>
```

The [official input examples](https://github.com/vis-nlp/ChartQA/blob/044eabfc306abfe9340c5741f0093aefc5973d06/Figures%20and%20Examples/T5%20and%20VL-T5%20Input%20File%20Examples.csv) use `|` between entries and `&` between table segments. A distributed example also appends chart type, title, and axis-title metadata. This concrete serialization is more detailed than the minimal input pattern described in Section 4.2.

The encoder processes the whole serialized sequence; the decoder autoregressively generates the answer. There is no restriction that an answer be copied from one cell or chosen from a fixed list. However, the model must learn numerical transformations through sequence modeling, and cannot directly inspect chart color or geometry.

### 4. VL-T5: add chart-specific region features

VL-T5 adapts an existing vision-language extension of T5. It retains the textual question-table input, but also conditions on visual features from a chart-specific Mask R-CNN detector (Section 4.2; Appendix A.5).

The detector uses a ResNet-101 backbone and is trained for **15 chart-element categories**:

```text
Legend, yAxisTitle, ChartTitle, xAxisTitle, LegendPreview,
PlotArea, yAxisLabel, xAxisLabel, LegendLabel, PieLabel,
bar, pie, pieSlice, line, dotLine
```

These are not simply generic natural-image object detections. Text blocks, plot areas, legend symbols, and graphical marks have specialized roles in chart interpretation.

The paper describes zero-padding to **36 regions**. The pinned [data loader](https://github.com/vis-nlp/ChartQA/blob/044eabfc306abfe9340c5741f0093aefc5973d06/Models/VL-T5/src/vqa_data.py) further specifies:

- Region features have width **2,048**, paired with four-coordinate normalized bounding boxes.
- If there are more than 36 regions, it keeps the **first 36** entries.
- Batch assembly uses a 36-region representation, padding shorter inputs.
- Its textual input prepends `chartqa:` and tokenizes to a maximum length of **400**; answer tokenization permits **100** tokens.
- A broad exception around feature-file loading substitutes all-zero visual features and boxes. A reproduction should detect this path explicitly rather than accidentally evaluating a supposedly visual model without usable image features.

The numerical dimensions and truncation rules above describe the inspected release, not extra hyperparameters stated in the paper. They can affect results if a relevant legend entry or table segment falls beyond a truncation boundary.

Like T5, VL-T5 generates an answer string. Its visual stream can help ground a reference such as "dark blue bars," but does not create an explicit symbolic arithmetic program.

### 5. TaPas: table-aware token encoding and structured answers

TaPas encodes the question and table with a BERT-style architecture. Its input begins with `[CLS]`, then the question, a separator, and table content. In addition to ordinary token embeddings, structural embeddings encode row and column information (Section 4.2).

Unlike flattened prose, the model can distinguish the same token occurring in different cells. Its output heads:

1. Select relevant table cells.
2. Choose an aggregation operation from **NONE, SUM, AVERAGE, COUNT**.

If $S$ denotes the selected numerical cells and $x_j$ their values, familiar operations include:

$$
\operatorname{SUM}(S)=\sum_{j\in S}x_j,\qquad
\operatorname{AVERAGE}(S)=\frac{\sum_{j\in S}x_j}{|S|},
\qquad
\operatorname{COUNT}(S)=|S|.
$$

NONE returns selected cell content rather than applying a numerical aggregate. The exact conversion of token selections into cell answers follows TaPas's existing machinery; it is not an arbitrary sequence generator.

TaPas is pretrained on Wikipedia table-text material and then initialized from a WikiTableQuestions-fine-tuned checkpoint for the paper's QA experiments. Answer-only weak supervision can train cell selection and aggregation without supplying a complete reasoning program for every example.

The limitation is that a table does not inherently tell the model which series is orange, which bar is at the far left in the image, or which legend item a particular mark resembles.

### 6. VisionTaPas: connect table reasoning to image patches

VisionTaPas adds a ViT image encoder and cross-modal fusion to the TaPas pathway (Section 4.2; Figure 3b).

![Original Figure 3b: VisionTaPas architecture.](_assets/benchmark_2022_chartqa/visiontapas-architecture.png)

*Original Figure 3b, Section 4.2.* Separate 12-layer ViT and TaPas encoders feed four cross-modal blocks. Each block contains cross-attention, self-attention, and feed-forward processing with residual connections and normalization. Cell-selection and operation heads are attached to the final textual-tabular stream; the image stream influences them through fusion.

#### Encoder initialization

The paper uses **ViT-base** and **TaPas-base**, with **four cross-modal blocks**. The pinned [model implementation](https://github.com/vis-nlp/ChartQA/blob/044eabfc306abfe9340c5741f0093aefc5973d06/Models/VisionTapas/model/vision_tapas.py) names:

- `google/vit-base-patch16-224-in21k`
- `google/tapas-base-finetuned-wtq`

It implements the fusion blocks using the Transformers LXMERT cross-layer module. This is a patch-based visual path, different from VL-T5's Mask R-CNN region path.

#### Bidirectional cross-attention

For query, key, and value matrices $Q,K,U$, attention takes the standard form:

$$
\operatorname{Attn}(Q,K,U)
=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)U,
$$

where $d_k$ is the per-head key width. Multi-head attention applies learned projections in multiple heads and combines their outputs.

At fusion block $\ell$, each stream queries the other in parallel:

$$
\begin{aligned}
\tilde H^{(\ell)}
&=\operatorname{LN}\left(
H^{(\ell)}+
\operatorname{MHA}_{t}\left(H^{(\ell)},V^{(\ell)},V^{(\ell)}\right)
\right),\\
\tilde V^{(\ell)}
&=\operatorname{LN}\left(
V^{(\ell)}+
\operatorname{MHA}_{v}\left(V^{(\ell)},H^{(\ell)},H^{(\ell)}\right)
\right).
\end{aligned}
$$

The subscripts distinguish the two directional attention computations, not a claim that every projection is independently parameterized. $\operatorname{LN}$ denotes layer normalization. Each updated branch then applies residual self-attention and a residual feed-forward sublayer. Repeating this process lets table-question features become visually informed while preserving a separate image representation.

These equations spell out the architecture described in the paper; they are an explanatory reconstruction of standard Transformer operations, not additional paper-specific loss equations.

#### Cell and operation predictions

Conceptually, a cell representation $h_j$ produces a selection probability, while a pooled textual-tabular representation $h_{\mathrm{pool}}$ produces an operation distribution:

$$
s_j=\sigma(w_s^\top h_j+b_s),
\qquad
p(o\mid c,t,q)=
\operatorname{softmax}(W_oh_{\mathrm{pool}}+b_o).
$$

$\sigma$ is the sigmoid function; $w_s,b_s,W_o,b_o$ are learned head parameters; $o$ indexes supported operations or answer classes. The implementation uses TaPas's token/cell and column-selection machinery rather than treating this simplified cell-level expression as a complete decoder specification.

VisionTaPas extends the operation inventory with **difference** and **ratio**. Fixed-vocabulary answers, such as **Yes** and **No**, are also represented as classes in the extended operation head. These allow answers that are neither copied table strings nor the original four TaPas aggregates.

#### Heuristic operand supervision

Difference and ratio are difficult to learn from the final numerical answer alone. The paper therefore searches for plausible operand cells using the training answer.

For example, if the table contains `3, 6, 8` and the reference difference is `5`, it can label cells containing `8` and `3` as the operands. This is **training supervision derived from the answer**, not access to a test answer at inference.

The procedure can select the wrong cells if multiple pairs produce the same result or the question's intended computation is more complex. A manual audit of **100** such questions found **24%** noisy supervision (Section 4.2). The paper does not fully specify every operand-ordering, tie-breaking, or ratio-zero convention; a faithful implementation must retain and inspect its preprocessing and answer-execution conventions rather than assuming that an unordered cell set specifies every arithmetic result.

Crucially, adding DIFF and RATIO does not make the head compositional. It still cannot directly express an arbitrary program such as:

```text
select Indonesia and Ireland
sum their values
subtract Mauritania
```

### 7. QA scoring: paper definition versus released code

#### The paper's relaxed accuracy

Section 5.1 accepts a numerical answer within **5%** of the reference, following PlotQA, and requires exact matching for nonnumerical answers. For a nonzero numerical reference $a_i$ and numerical prediction $\hat a_i$, the intended relative-error rule can be expressed:

$$
r_i=
\mathbf 1\left[
\frac{|\hat a_i-a_i|}{|a_i|}\leq 0.05
\right],
\qquad
\operatorname{Accuracy}=\frac{100}{N}\sum_{i=1}^{N}r_i.
$$

$\mathbf 1[\cdot]$ is an indicator. For textual answers, $r_i$ is instead an exact-match indicator under the evaluator's specified normalization. The paper's short definition does **not** fully define zero-reference handling, percentage parsing, whitespace, case normalization, or every numeric string format.

This is not the extraction-quality assignment score described earlier. One evaluates final answers to questions; the other compares sets of recovered numerical values.

#### The original repository does not make every training-time metric relaxed

At author-repository commit [`044eabf`](https://github.com/vis-nlp/ChartQA/tree/044eabfc306abfe9340c5741f0093aefc5973d06):

- The [T5 README](https://github.com/vis-nlp/ChartQA/blob/044eabfc306abfe9340c5741f0093aefc5973d06/Models/T5/README.md) explicitly warns that `run_T5.py` uses **exact accuracy**, and generated predictions still need relaxed-accuracy evaluation. The script strips strings, sentence-tokenizes them with NLTK, and joins sentences with newlines before comparing predictions and labels.
- VL-T5's [`VQAEvaluator.evaluate_raw`](https://github.com/vis-nlp/ChartQA/blob/044eabfc306abfe9340c5741f0093aefc5973d06/Models/VL-T5/src/vqa_data.py) compares `str(gold).strip()` with `str(prediction).strip()`. That path does not implement a 5% numerical tolerance. Although normalization helpers exist in the file, their presence does not mean this active comparison uses them.

Consequently, a number printed by those training/evaluation paths is not automatically comparable to the paper's relaxed-accuracy tables. This code inspection does not establish which separate scorer produced every published result.

#### A later, explicit implementation: Pix2Struct

The official [Pix2Struct metric implementation](https://github.com/google-research/pix2struct/blob/110d6666e8813936185fa0e9e6c38f35b387012c/pix2struct/metrics.py), pinned here at commit `110d666`, explicitly implements a ChartQA-style `relaxed_correctness`. It is useful for spelling out one widely reused convention, but should **not** be retroactively presented as proof of all the original authors' 2022 scoring choices.

Its behavior is:

1. Attempt Python floating-point parsing.
2. If a string ends in `%`, parse the preceding text and divide by 100.
3. If the prediction parses and the parsed reference is nonzero, compare relative error with `<= 0.05`, using the absolute reference as denominator.
4. Otherwise, compare the original strings after lowercasing, without an explicit whitespace-strip step.

Selected fixtures, executed against the unchanged extracted function:

| Reference | Prediction | Pix2Struct result | Why |
|---|---|---|---|
| `100` | `105` | Correct | Inclusive 5% boundary. |
| `100` | `105.01` | Incorrect | More than 5% error. |
| `0` | `0` | Correct | Zero reference falls back to string comparison. |
| `0` | `0.0` | Incorrect | Numerically equivalent zero strings are not identical in the fallback. |
| `10%` | `0.1` | Correct | Percentage is normalized to a fraction. |
| `10%` | `10` | Incorrect | A fraction and a percentage-point value are different. |
| `Yes` | `yes` | Correct | Text comparison is case-insensitive in this implementation. |
| ` Yes` | `yes` | Incorrect | Text whitespace is not explicitly stripped. |
| `1,000` | `1000` | Incorrect | The parser does not remove thousands separators. |

These are implementation fixtures, not additional benchmark results. Always report the actual scorer, normalization, answer-extraction policy, and dataset version used in a new comparison.

## Training / data

### 1. Chart collection and annotation resources

The charts come from **Statista, Pew Research, Our World in Data, and OECD**. They include bar, line, and pie charts with real publication styles, topics, titles, and legends (Section 3.1).

For Statista, Our World in Data, and OECD, the authors collect underlying tables and other available metadata, including SVGs and summaries. SVG geometry supplies text and element bounding boxes used for chart-element training annotations. Pew provides chart images without underlying tables, requiring additional annotation/reconstruction effort.

The source-specific chart counts are as follows (Table 3):

| Chart type | Statista, human subset | Pew | Our World in Data | OECD | Statista, machine subset |
|---|---:|---:|---:|---:|---:|
| Bar | 1,696 | 783 | 507 | 128 | 15,223 |
| Line | 401 | 249 | 279 | 103 | 1,768 |
| Pie | 387 | 271 | 0 | 0 | 150 |
| Total | 2,484 | 1,303 | 786 | 231 | 17,141 |

The first four source columns constitute the human-question chart collection. The final column is the machine-question collection, which overlaps it; adding all columns does not give the distinct-chart headline count.

The paper distinguishes simple two-column charts from more complex multicolumn ones. Its bar-chart prose contains an inconsistent percentage pair, discussed under limitations rather than silently corrected here.

### 2. Human question collection

Amazon Mechanical Turk workers are asked to write questions emphasizing:

- Mathematical or logical composition, ideally involving at least two operations.
- Visual attributes such as color, size, and position.
- Diverse natural-language formulations, rather than a fixed template list.

Each HIT includes answering/verifying **two previously supplied questions** and producing **two new question-answer pairs**. Workers must have at least a **95% acceptance rate**, **5,000 completed HITs**, and pass a qualification test. Annotators can view chart data labels to support accurate numerical answers (Section 3.2; Appendix A.1).

Independent answering provides a quality check:

- Initial exact agreement is **61.04%**.
- Manual review of a **500-example** sample, allowing spelling and lexical variations, yields **78.55%** agreement.
- Remaining disagreements are manually adjudicated.

These agreement figures concern the annotation process, not a human upper-bound score on the final test protocol.

The paper reports **\$0.60 per HIT** and an estimated **3-5 minutes** per HIT, and discusses compensation relative to a **\$7.25/hour** minimum-wage reference. These are the authors' reported conditions, not an independent audit of workers' realized earnings (Ethical Considerations).

### 3. Machine question generation from summaries

The machine subset is not made by directly templating every table row. Two T5 models, fine-tuned using SQuAD, process human-written Statista summaries:

1. **Answer generation:** take a passage/summary and generate candidate answers separated by `[SEP]`.
2. **Question generation:** condition on a candidate answer and the passage to generate its question.

The second input is formatted as:

```text
Answer: <candidate answer> Context: <human-written summary>
```

A filter rejects generated question-answer pairs whose answer does not occur in the chart table. This helps retain chart-grounded answers, but does not prove that the *question* is complete or that the table contains all information required to answer it.

For example, a summary may say that a country is second-ranked or that growth began in a particular year. A generated question can inherit that reasoning relation; alternatively, it may rely on outside knowledge or omitted context. The paper shows examples in Appendix A.7 and Table 12.

A manual sample of **1,250 generated pairs** finds **86.64%** complete, answerable, and correctly answered. The machine-generated **test set is manually cleaned** (Section 3.2). Do not confuse these question-generation T5 models with the downstream T5 answerer: they have different inputs, targets, and roles.

### 4. Exact split sizes and chart overlap

Table 2 reports:

| Split | Human charts | Human questions | Machine charts | Machine questions |
|---|---:|---:|---:|---:|
| Train | 3,699 | 7,398 | 15,474 | 20,901 |
| Validation | 480 | 960 | 680 | 960 |
| Test | 625 | 1,250 | 987 | 1,250 |
| Total | 4,804 | 9,608 | 17,141 | 23,111 |

The combined question totals are **28,299 train**, **1,920 validation**, and **2,500 test**, for **32,719 overall**. Validation and test are balanced between human and machine questions; training is not.

Inspection of all six question JSON files in the [pinned author release](https://github.com/vis-nlp/ChartQA/tree/044eabfc306abfe9340c5741f0093aefc5973d06/ChartQA%20Dataset) confirms the table's question and per-subset chart counts. Using the released `imgname` identifiers:

- The union contains **20,882 distinct chart filenames**.
- The human and machine collections share **1,063 chart filenames**.
- Therefore, **4,804 + 17,141 - 1,063 = 20,882**.
- There are **no shared chart filenames across train/validation, train/test, or validation/test**.

The overlap calculation reconciles the paper's totals without guessing that the human and machine chart collections are disjoint. The cross-split check establishes filename-level separation; it is not a perceptual near-duplicate or source-publication leakage audit.

The released raw question records have three fields:

```json
{
  "imgname": "10095.png",
  "query": "Is the value of Favorable 38 in 2015?",
  "label": "Yes"
}
```

This is an actual first training-human record from the inspected release. Images and tables live under their respective split folders. Model-specific preprocessing is still required: for example, VisionTaPas's training loader expects a different schema with `image_index`, `question`, and structured `answer` information, not these raw records unchanged.

### 5. What kinds of questions are present?

A **300-question** human-question audit gives the following composition (Table 4):

| Type | Share | Interpretation |
|---|---:|---|
| Data retrieval | 13.0% | Locate a value or label without the other audited reasoning categories. |
| Visual | 10.7% | Interpret a visual reference without the compositional category. |
| Compositional | 43.0% | Combine information or operations. |
| Both visual and compositional | 33.3% | Ground visual references and perform composition. |

Thus approximately **76.3%** involve composition when the overlapping conceptual category is included; the prose reports **76.33%** before rounding. This is an audit of human questions, not a claim that the full generated subset has the same distribution.

The visual-reference analysis lists **color 44.70%**, **length 40.15%**, **size 11.36%**, **position 8.33%**, **counting marks 3.03%**, and **unit 0.76%** (Table 8). These are not a mutually exclusive partition: a question may use multiple attributes.

Table 7 provides complementary language and answer statistics:

| Statistic | Human | Machine |
|---|---:|---:|
| Average question characters | 60.53 | 67.82 |
| Average answer characters | 5.31 | 5.0 |
| Average question tokens | 12.32 | 13.18 |
| Average answer tokens | 1.31 | 1.08 |
| Distinct question tokens | 6,150 | 12,379 |
| Distinct answer tokens | 4,319 | 11,979 |
| Numerical answers | 6,583 | 19,622 |
| Nonnumerical answers | 3,025 | 3,489 |

The short average answer does not imply an easy task: a one-token number can require several grounded reasoning steps. Machine questions have a larger vocabulary, but that is not evidence that they are harder; their test accuracy is substantially higher for the evaluated models.

### 6. Learning objectives

#### Generative baselines

T5 and VL-T5 use the standard autoregressive answer loss:

$$
\mathcal L_{\mathrm{gen}}(\theta)
=-\sum_{i=1}^{N}\sum_{u=1}^{|a_i|}
\log p_\theta(a_{i,u}\mid a_{i,<u},q_i,t_i,z_i).
$$

$a_{i,u}$ is target answer token $u$, $a_{i,<u}$ its prefix, and $z_i$ the optional visual representation. For T5, $z_i$ is absent; for VL-T5, it contains chart-region features. The supplied table is replaced by the estimated table in the extracted-table condition.

This is token-level teacher-forced training, not direct optimization of relaxed accuracy. A model can receive a different generation loss for two number strings that the relaxed metric would accept equally.

#### Structured TaPas-family baselines

TaPas-family learning combines supervision for selecting cells and predicting/using operations. Conceptually, a supervised cell-selection term has binary cross-entropy form:

$$
\mathcal L_{\mathrm{cell}}
=-\sum_j
\left[y_j\log s_j+(1-y_j)\log(1-s_j)\right],
$$

where $y_j$ indicates whether cell $j$ is selected and $s_j$ is its selection probability. A supervised operation label $o^\star$ contributes:

$$
\mathcal L_{\mathrm{op}}=-\log p(o^\star\mid c,t,q).
$$

These expressions explain the supervised components; they are **not** a claim that the complete released TaPas objective is just an unweighted sum of these two equations. The implementation also inherits column/cell constraints, weakly supervised aggregation and numerical regression, answer-dependent masks, and loss-cutoff behavior.

For difference/ratio examples, heuristic operand labels provide more direct selection supervision. Fixed-answer classes are masked and routed through the classification machinery rather than requiring their text to exist in a table cell. The paper does not publish a single complete new closed-form loss or every preprocessing convention, so its original code and inherited TaPas implementation remain necessary reproduction dependencies.

### 7. Training recipes and compute

The main QA-model recipes are reported in Appendix A.5:

| Model | FigureQA | DVQA | PlotQA | ChartQA | Batch size | Learning rate | Beam width |
|---|---|---|---|---|---:|---:|---:|
| T5 | 4 epochs | 4 epochs | 4 epochs | 30 epochs | 40 | `1e-4` | 4 |
| VL-T5 | 20 epochs | 20 epochs | 10 epochs | 30 epochs | 96 | `1e-4` | 5 |
| VisionTaPas | 4 epochs | 4 epochs | 1 epoch | 30 epochs | 64 | `1e-5` | n/a |

The paper identifies T5-base and VL-T5-base as **220M-parameter, 12-layer** models. VisionTaPas combines 12-layer base encoders with four cross-modal blocks; its total parameter count should not be inferred by reusing the T5 figure.

For TaPas:

- DVQA, PlotQA, and ChartQA use a WikiTableQuestions-fine-tuned base checkpoint, **40,000 iterations**, and **batch size 24**.
- FigureQA uses a classification setup for **4 epochs**, **batch size 48**, and learning rate **`1e-5`**.

The chart-element detector is initialized from COCO-trained Detectron2 Mask R-CNN weights, then trained with **batch size 8**, learning rate **`0.00025`**, and **50,000 iterations**. Rectangular annotations supply masks for most elements; pie/slice masks are derived from sector geometry (Appendix A.5).

The authors use one machine with **four V100 GPUs** and another with **four A100 GPUs**. The longest reported run, VL-T5 on PlotQA, takes approximately **64-70 hours on four V100s** (Appendix A.5). These are reported training resources, not independently reproduced timings.

#### Published recipe versus distributed launch examples

The repository includes useful but not identical runnable examples:

- The T5 README shows per-device training batch size **8** and maximum source length **1,024**, rather than simply restating the paper's batch size 40.
- The [VL-T5 launch script](https://github.com/vis-nlp/ChartQA/blob/044eabfc306abfe9340c5741f0093aefc5973d06/Models/VL-T5/scripts/VQA_VLT5.sh) specifies **AdamW**, warmup ratio **0.05**, gradient clipping **5**, mixed precision, **batch size 32**, and **10 epochs**.
- That launch script should not be described as a complete reproduction of the paper's ChartQA setting of 30 epochs and batch size 96. World size and other configuration choices also affect effective batch size.

The paper does not comprehensively specify every model's seed, optimizer schedule, preprocessing dependency, or checkpoint-selection decision. A new experiment needs an explicit configuration rather than a claim that one example command fully reproduces all tables.

## Results

**All QA accuracies below are percentages.** Unless otherwise stated, numbers come from the original 2022 paper, with its experimental settings and stated relaxed numerical metric. They are not scores from rerunning released checkpoints.

### 1. Gold tables reveal reasoning ability; extracted tables expose perception errors

The ChartQA columns of Table 5 give:

| Model | Gold table: validation | Gold table: test | Extracted table: validation | Extracted table: test |
|---|---:|---:|---:|---:|
| TaPas | 49.16 | 51.80 | 39.68 | 41.28 |
| VisionTaPas | 59.32 | 61.84 | 42.60 | 45.52 |
| T5 | 59.11 | 59.80 | 40.15 | 41.04 |
| VL-T5 | 58.80 | 59.12 | 38.43 | 41.56 |
| PReFIL | n/a | n/a | 4.53 | 4.80 |
| PlotQA baseline | n/a | n/a | 36.15 | 38.00 |

*Source: Table 5, ChartQA validation/test columns. `n/a` means no corresponding result is reported there.*

The central comparisons are:

- **Visual fusion helps the TaPas family:** VisionTaPas exceeds TaPas by **10.04 points** with gold tables and **4.24 points** with extracted tables on test, calculated from Table 5.
- **Extraction is a major bottleneck:** VisionTaPas loses **16.32 points** from gold to extracted tables. T5 and VL-T5 lose **18.76** and **17.56 points**, respectively, calculated from Table 5.
- **Adding visual regions is not automatically sufficient:** VL-T5 is slightly below T5 with gold tables and only **0.52 points** higher with extracted tables. Architecture, visual representation, and training all matter.
- **The older baselines transfer unevenly:** PReFIL's fixed-answer approach is particularly poorly matched to this benchmark's open-ended reasoning questions.

These differences are absolute percentage-point differences, not relative percentage improvements.

### 2. Human questions are substantially harder than generated questions

Table 6 breaks down extracted-table test results:

| Model / condition | Human | Machine | Overall |
|---|---:|---:|---:|
| TaPas | 28.72 | 53.84 | 41.28 |
| VisionTaPas | 29.60 | 61.44 | 45.52 |
| VisionTaPas without difference/ratio | 24.84 | 61.60 | 43.72 |
| T5 | 25.12 | 56.96 | 41.04 |
| VL-T5 | 26.24 | 56.88 | 41.56 |
| VisionTaPas trained only on PlotQA | 25.12 | 38.80 | 31.96 |
| VL-T5 trained only on PlotQA | 22.08 | 19.84 | 20.96 |
| VisionTaPas: PlotQA pretraining + ChartQA fine-tuning | 32.56 | 61.60 | 47.08 |
| VL-T5: PlotQA pretraining + ChartQA fine-tuning | 40.08 | 63.60 | 51.84 |

*Source: Table 6. "Trained only on PlotQA" means direct transfer without ChartQA fine-tuning. The difference/ratio ablation row is reproduced as published and has an internal arithmetic inconsistency described below.*

The machine subset is easier for every listed model, despite its greater vocabulary size. This supports reporting human and machine scores separately: a pooled number can obscure weak performance on the benchmark's main source of challenging visual/compositional questions.

The paper reports that removing difference/ratio support lowers VisionTaPas overall accuracy by **1.80 points** and human accuracy by **4.76 points** (Section 5.2). Those are differences between its published entries, but the ablation row's columns are not mutually consistent: **(24.84 + 61.60) / 2 = 43.22**, not **43.72**. Because test has 1,250 questions in each subset, the two subset scores should average to the pooled score under ordinary per-question accuracy. No corrected paper value is assumed here.

PlotQA pretraining raises VL-T5 from **41.56 to 51.84**, a **10.28-point** gain, and VisionTaPas from **45.52 to 47.08**, a **1.56-point** gain (Table 6). The authors associate VisionTaPas's smaller gain with limitations in nested arithmetic. They also note that VL-T5's gains concentrate on compositional questions that do not require nested operations; pretraining alone is not evidence that arbitrary multi-step reasoning has been solved.

### 3. Results on earlier chart benchmarks

To keep OCR access separate from table access, Table 5's other benchmark columns are reproduced in two groups.

**Gold-table condition:**

| Model | FigureQA Val1 | FigureQA Val2 | DVQA familiar | DVQA novel | PlotQA V1 | PlotQA V2 |
|---|---:|---:|---:|---:|---:|---:|
| TaPas | 98.10 | 98.09 | 53.40 | 53.40 | 21.56 | 19.55 |
| VisionTaPas | 97.59 | 97.96 | 99.36 | 99.37 | 80.18 | 58.29 |
| T5 | 95.75 | 95.75 | 94.33 | 81.42 | 93.24 | 85.99 |
| VL-T5 | 96.45 | 96.43 | 98.90 | 80.18 | 96.38 | 84.70 |

*Source: Table 5, gold-table rows. Gold FigureQA test tables were unavailable, so corresponding test results are not reported.*

**Automatically extracted-table condition:**

| Model | FigureQA Val1 | Val2 | Test1 | Test2 | DVQA familiar: oracle / OCR | DVQA novel: oracle / OCR | PlotQA V1 | V2 |
|---|---:|---:|---:|---:|---|---|---:|---:|
| TaPas | 90.32 | 90.43 | 89.52 | 89.57 | 50.28 / 48.82 | 50.24 / 48.68 | 15.09 | 12.90 |
| VisionTaPas | 91.46 | 91.45 | 90.68 | 90.64 | 95.38 / 94.43 | 95.46 / 94.54 | 65.30 | 42.50 |
| T5 | 87.97 | 87.83 | 87.56 | 87.57 | 90.20 / 89.01 | 77.97 / 76.89 | 72.62 | 56.22 |
| VL-T5 | 88.60 | 88.49 | 88.20 | 88.18 | 94.80 / 93.75 | 77.04 / 76.14 | 75.90 | 56.02 |
| PReFIL | 94.84 | 93.26 | 94.88 | 93.16 | 96.37 / 80.88 | 96.53 / 80.04 | n/a | n/a |
| PlotQA baseline | n/a | n/a | n/a | n/a | n/a / 57.99 | n/a / 59.54 | n/a | 22.52 |
| STL-CQA | n/a | n/a | n/a | n/a | 97.35 / n/a | 97.51 / n/a | n/a | n/a |

*Source: Table 5, no-gold-table rows. Familiar/novel are DVQA's test conditions; V1/V2 are PlotQA conditions.*

**DVQA "oracle" means oracle text recognition, not access to a gold table.** It is a different experimental factor from the table-availability grouping. In the novel DVQA condition, VisionTaPas falls from **95.46 to 94.54** when replacing oracle text with OCR, a **0.92-point** drop; PReFIL falls from **96.53 to 80.04**, a **16.49-point** drop (Table 5; Section 5.2).

The much stronger scores on some earlier benchmarks than on human ChartQA questions support the benchmark's difficulty claim. They do not prove that all of the difference is caused by reasoning: chart styles, annotation procedures, output spaces, and input conditions also differ.

### 4. Data extraction is imperfect before QA begins

| Dataset | Reported extraction score |
|---|---:|
| FigureQA | 95.05 |
| DVQA | 89.98 |
| PlotQA | 80.88 |
| ChartQA | 83.85 |

*Source: Table 9, Appendix A.4; scores shown on a 0-100 scale. FigureQA uses Val2 because underlying test tables were unavailable.*

These are the numerical-value assignment scores defined above, **not final QA accuracies** and not percentages of exactly reconstructed tables. The metric ignores text-label correctness, and the released implementation's handling of unmatched values is permissive.

### 5. Chart type and question type expose different weaknesses

Table 10 breaks down extracted-table ChartQA test accuracy by chart type:

| Model | Bar | Line | Pie | Overall |
|---|---:|---:|---:|---:|
| VisionTaPas | 49.80 | 38.20 | 24.41 | 45.52 |
| VL-T5 | 45.82 | 35.40 | 25.00 | 41.56 |

*Source: Table 10, Appendix A.6.*

Pie charts are particularly difficult in this evaluation. They differ in geometry and are less common in the collected training material, but the table alone does not isolate a causal explanation. Its overall column should not be reconstructed by weighting these scores with full-dataset source counts: test chart/question denominators are not given in that table.

A separate **200-question human-test sample** is manually categorized for Table 11:

| Model | Data retrieval | Visual + compositional | Compositional | Visual | Overall sample |
|---|---:|---:|---:|---:|---:|
| VisionTaPas | 60.00 | 29.78 | 34.88 | 16.21 | 34.00 |
| VL-T5 | 50.00 | 19.14 | 24.41 | 21.62 | 26.50 |

*Source: Table 11, Appendix A.6. This is not the 300-question dataset-composition audit used for Table 4.*

Retrieval is substantially easier than the visual and compositional categories in this small sample. VisionTaPas is not uniformly stronger: VL-T5 is higher on the visual-only category. The category results therefore suggest targeted weaknesses, not a universal ranking on every capability.

### 6. Qualitative failures: correct perception is not enough

![Original Figure 4: failures on nested arithmetic and visually grounded comparisons.](_assets/benchmark_2022_chartqa/nested-reasoning-errors.png)

*Original Figure 4, Section 5.3.* The left question requires adding two shares before subtracting another; the right asks for the minimum difference between visually identified series. These illustrate why single-operation heads and incomplete grounding fail. The left example's displayed reference answer is itself inconsistent with the chart's printed numbers; it is retained as an original source image, not endorsed as a verified numerical label.

The error analysis highlights:

- Unsupported nested arithmetic.
- Failure to connect visual references to the correct numerical series.
- Incorrect cell selection despite available values.
- Errors inherited from chart-data extraction.

The discussion motivates stronger joint perception and reasoning, rather than only enlarging the answer vocabulary or adding one more arithmetic class.

## Limitations & follow-ups

### 1. Benchmark and annotation limitations

**Coverage is narrower than arbitrary visual analytics.** The benchmark focuses on bar, line, and pie charts from four source collections. It does not exhaust dashboards, interactive charts, unusual scientific plots, complex infographics, or questions requiring external domain knowledge.

**Human and machine questions have different origins and difficulty.** Summary-conditioned generation inherits the topics, wording, and selected facts of those summaries. Filtering answers against tables cannot guarantee complete or context-independent questions. The manual quality estimates and cleaned machine test split improve reliability but do not imply noise-free training data.

**Chart identity is not the only leakage unit.** Released filenames are disjoint across splits, but charts from the same publication, near-identical renderings, or shared source material require additional checks. The verified human/machine chart overlap is within the dataset's chart collections, not evidence of cross-split leakage.

**Gold-table results are a diagnostic condition.** An application that sees only pixels cannot claim those numbers without supplying an equivalent extraction stage and accounting for its errors.

### 2. Model and metric limitations

**A finite operation head is not a compositional reasoning engine.** Difference/ratio supervision improves useful cases, but cannot represent every nested program. Heuristic cell supervision is noisy and may teach a numerically compatible but semantically wrong selection.

**The modular extractor is brittle.** OCR mistakes, incorrect legend matching, unsupported logarithmic axes, scientific notation, large numerical scales, and chart-specific grouping rules can all corrupt the table before answering begins (Section 5.3; Appendix A.3).

**A table can erase visual meaning.** Even perfect numerical transcription can omit the color or spatial relation mentioned in a question. Conversely, an image representation can miss exact text or fine-grained values.

**Relaxed accuracy rewards approximate numbers, not verified reasoning.** A wrong computation can land within 5%, while an equivalent answer string may fail because of zero formatting, units, or parsing conventions. Report normalization and per-subset results, not just a pooled headline.

**Extraction scores do not certify tables.** The released value-only assignment metric ignores labels and layout, and does not separately penalize unmatched numerical values. A high score can coexist with extra values or incorrect associations.

**Released training metrics and example commands are not the full paper protocol.** The exact-match scoring paths, launch-configuration differences, raw-versus-model-specific schema changes, and VL-T5 zero-feature fallback all require explicit handling in a reproduction.

### 3. Source inconsistencies worth preserving rather than silently repairing

Several paper details should not be repeated as if they were internally verified:

1. **Simple/complex bar percentages:** Section 3.1 states **79.4% simple** and **29.6% complex**, totaling **109%**. The paper does not establish which entry is a typo.
2. **Table 6 difference/ratio ablation:** human **24.84**, machine **61.60**, and overall **43.72** do not agree under the equally sized test subsets. Their subset mean is **43.22**. Both the reported overall drop of **1.80 points** and human drop of **4.76 points** match the printed columns individually, but do not resolve the inconsistency.
3. **Figure 2's illustrative table:** the chart shows a "Very worried" value of **22**, whereas the drawn table places **34%** in the corresponding row/column. The displayed answer **7%** agrees with **22 - 15**, not that table's **34 - 15**.
4. **Figure 4's left reference:** the printed chart values give **3.06 + 2.33 - 4.15 = 1.24**, whereas the figure labels the answer **1.06**. This is a directly checkable discrepancy in the illustration, not proof that every associated dataset annotation is wrong.

The chart-count headline, in contrast, is **not** an inconsistency: the released **1,063-chart overlap** exactly reconciles the human/machine chart totals with **20,882 distinct charts**.

### 4. Follow-up directions

- **[Pix2Struct](https://arxiv.org/abs/2210.03347)** explores image-to-text pretraining through screenshot parsing. It offers a different route to visual-language understanding than the chart-specific detector plus table encoder pipeline, and its official repository supplies the explicit relaxed-correctness implementation discussed above.
- **[DePlot](https://arxiv.org/abs/2212.10505)** decomposes chart reasoning into plot-to-table translation followed by language-model reasoning. It preserves the benefit of a symbolic intermediate representation while shifting extraction toward learned translation and reasoning toward a separate language model.
- **[UniChart](https://arxiv.org/abs/2305.14761)** emphasizes chart-specific vision-language pretraining and the relationships between chart elements. It addresses the mismatch between generic pretraining and the structure required for chart comprehension.
- **[ChartQAPro](https://arxiv.org/abs/2504.05506)** broadens chart sources and question formats, including conversational, hypothetical, and unanswerable cases. It is a successor benchmark rather than an interchangeable version of the original ChartQA test set; results should retain their dataset names and protocols.
- **[DocVQA](benchmark_2020_docvqa.md)** provides the broader document-image QA setting, while **[MMMU](benchmark_2023_mmmu.md)** places chart interpretation among heterogeneous expert-level multimodal tasks. They are complementary diagnostics, not substitutes for ChartQA's focused visual/numerical evaluation.

## Links

- **arXiv:** [abs, pinned v1](https://arxiv.org/abs/2203.10244v1); [HTML, pinned v1](https://arxiv.org/html/2203.10244v1); [PDF, pinned v1](https://arxiv.org/pdf/2203.10244v1).
- **Code:** [official ChartQA repository](https://github.com/vis-nlp/ChartQA); [inspected author-repository snapshot](https://github.com/vis-nlp/ChartQA/tree/044eabfc306abfe9340c5741f0093aefc5973d06).
- **Hugging Face:** [author-maintained ChartQA dataset](https://huggingface.co/datasets/ahmed-masry/ChartQA). The README distinguishes the initial release from a fuller annotation release and warns that some recovered annotations are noisy.
- **Project page:** the [official repository README](https://github.com/vis-nlp/ChartQA#readme) is the main project landing page.
- **Blog posts:** no separate author blog post is needed for the claims in this recap.
- **Talks / videos:** [ACL Anthology presentation video](https://aclanthology.org/2022.findings-acl.177.mp4).
- **OpenReview / venue page:** [Findings of ACL 2022 paper page](https://aclanthology.org/2022.findings-acl.177/).
- **Papers-with-Code:** no separate entry was used as evidence; method, dataset, and result claims are checked against the paper and primary repositories.
- **Evaluation implementation:** [original table-extraction scorer](https://github.com/vis-nlp/ChartQA/blob/044eabfc306abfe9340c5741f0093aefc5973d06/Data%20Extraction/evaluate_data_extraction.py); [later Pix2Struct relaxed-correctness scorer, pinned](https://github.com/google-research/pix2struct/blob/110d6666e8813936185fa0e9e6c38f35b387012c/pix2struct/metrics.py).
- **Related / successor papers:** [T5](backbone_2019_t5-prefix-lm.md); [DocVQA](benchmark_2020_docvqa.md); [MMMU](benchmark_2023_mmmu.md); [Pix2Struct](https://arxiv.org/abs/2210.03347); [DePlot](https://arxiv.org/abs/2212.10505); [UniChart](https://arxiv.org/abs/2305.14761); [ChartQAPro](https://arxiv.org/abs/2504.05506).
- **BibTeX:**

```bibtex
@inproceedings{masry-etal-2022-chartqa,
  title = "{ChartQA}: A Benchmark for Question Answering about Charts
           with Visual and Logical Reasoning",
  author = "Masry, Ahmed and Long, Do Xuan and Tan, Jia Qing
            and Joty, Shafiq and Hoque, Enamul",
  booktitle = "Findings of the Association for Computational Linguistics: ACL 2022",
  month = may,
  year = "2022",
  address = "Dublin, Ireland",
  publisher = "Association for Computational Linguistics",
  url = "https://aclanthology.org/2022.findings-acl.177/",
  doi = "10.18653/v1/2022.findings-acl.177",
  pages = "2263--2279"
}
```
