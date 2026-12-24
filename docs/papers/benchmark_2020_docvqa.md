# DocVQA: Question Answering on Document Images - Mathew et al., 2020

> **Paper:** *DocVQA: A Dataset for VQA on Document Images*  
> **arXiv:** [2007.00398v3](https://arxiv.org/abs/2007.00398v3), revised **5 January 2021**; first posted **1 July 2020**.  
> **Venue:** WACV 2021, pages 2200-2209.  
> **Authors:** Minesh Mathew, Dimosthenis Karatzas, and C. V. Jawahar.  
> **Affiliations:** CVIT, IIIT Hyderabad, India; Computer Vision Center, Universitat Autonoma de Barcelona, Spain.

## TL;DR

DocVQA turns document understanding into **question-conditioned information extraction**: given one document-page image and a natural-language question, return a short answer rather than transcribing or parsing everything indiscriminately. It introduces **50,000 questions over 12,767 page images from 6,071 source documents**, with handwritten, printed, and typewritten material, forms, tables, figures, and varied layouts (Sections 1 and 3). The strongest historical baseline, an OCR-to-BERT-large pipeline initialized from SQuAD and fine-tuned on DocVQA, reaches **0.665 ANLS / 55.77% exact accuracy** on test, versus **0.981 / 94.36%** for humans; the best tested scene-text VQA baseline reaches **0.391 / 24.81%** (Tables 1-3). The gap motivates systems that jointly understand text, layout, and visual structure, while the released baseline files also demonstrate why OCR coverage, span alignment, and evaluation-version details must be checked carefully.

## Problem & motivation

### Recognizing document components is not the same as understanding a request

Document analysis traditionally decomposes a page into tasks such as OCR, table extraction, and key-value extraction. Strong individual components do not necessarily yield a system that can answer an arbitrary user question.

For example, "What date appears on the seal at the top?" requires distinguishing the relevant date from other dates and understanding a spatial reference. "What is the extension number?" requires associating a field label with its value. "What is the underlined heading above the table?" requires both text recognition and structural interpretation.

DocVQA proposes a **purpose-driven** view: the question defines which document information matters, and the system must extract it in the appropriate context.

### Documents are not ordinary natural-image VQA inputs

Natural-image VQA often emphasizes objects, scenes, colors, or simple counts. Scene-text VQA adds reading, but typically involves fewer text instances than a dense document page.

DocVQA's images contain an average of **182.75 OCR tokens**, compared with **117.23 words per SQuAD 1.1 context** and at most approximately **13 OCR tokens per image** in the compared natural-image VQA datasets (Section 3.2; Figure 4f). Long context makes token selection and reading order consequential.

Document semantics also depend on:

- **Layout:** titles, margins, columns, headers, and spatial relations.
- **Structured elements:** forms, lists, and tables.
- **Style:** underlining, font changes, highlighting, and other visual emphasis.
- **Non-prose content:** plots, diagrams, photographs, marks, and illustrations.
- **Recognition difficulty:** old scans, handwriting, typewriting, and degraded printing.

Recognizing text without its organization can lose the relation needed to answer the question.

### The answer space cannot be a small fixed dictionary

Answers include dates, addresses, identifiers, organization names, and personal names. Many are rare or unique.

Section 3.2 reports **63.2% unique answers** and a mean answer length of **2.17 words**. A fixed whole-answer vocabulary therefore excludes many valid responses, while a copy mechanism limited to one OCR token cannot produce many multiword answers.

The paper tests both limitations explicitly through vocabulary upper bounds and LoRRA/M4C variants.

### This paper concerns the original single-page task

The input page is already supplied. The core task is not to retrieve an answer-bearing document from a collection or search across multiple pages.

Later projects also use the DocVQA name for collection, infographic, and multipage tasks. Their protocols and scores are not interchangeable with the dataset introduced here.

## Key idea

### Predict a short answer conditioned on a page and question

Let $I_i$ be a page image, $q_i$ its question, and
$A_i=\{a_{i1},\ldots,a_{iM_i}\}$ the set of accepted answers. A model predicts

$$
\hat a_i=f_\theta(I_i,q_i),
$$

where $\theta$ denotes learned model parameters.

The annotation policy asks workers to use text present in the image and enter it verbatim. This motivates extractive models, but the benchmark's input is an **image**, not a guaranteed-correct digital transcript with gold answer offsets.

A BERT reading-comprehension baseline first computes OCR text

$$
c_i=\operatorname{serialize}(\operatorname{OCR}(I_i)),
$$

then predicts an answer span in $c_i$. A multimodal copy model instead conditions on recognized words together with their image features and locations.

These are baseline strategies, not a new unified architecture proposed by DocVQA.

### Measure exact correctness and tolerance to recognition errors separately

For $N$ evaluated questions, exact accuracy is

$$
\operatorname{Acc}
=\frac{100}{N}\sum_{i=1}^{N}
\mathbf{1}\{\hat a_i\text{ matches at least one }a_{ij}\}.
$$

The benchmark also uses **Average Normalized Levenshtein Similarity**, or ANLS. It gives partial credit to sufficiently close strings instead of treating every OCR character error as entirely wrong.

Let $d_{\mathrm{lev}}(a,b)$ be character-level Levenshtein edit distance, with insertion, deletion, and substitution cost one. For nonempty strings, define

$$
\operatorname{NL}(a,b)
=\frac{d_{\mathrm{lev}}(a,b)}{\max(|a|,|b|)}.
$$

Using the original mathematical definition linked by the challenge,

$$
s_\tau(a,b)=
\begin{cases}
1-\operatorname{NL}(a,b), & \operatorname{NL}(a,b)<\tau,\\
0, & \operatorname{NL}(a,b)\ge\tau,
\end{cases}
\qquad \tau=0.5,
$$

and

$$
\operatorname{ANLS}
=\frac{1}{N}\sum_{i=1}^{N}\max_{1\le j\le M_i}
s_\tau(a_{ij},\hat a_i).
$$

Here $|a|$ is character count, $M_i$ is the number of accepted answers for question $i$, and the maximum gives credit for any accepted wording. ANLS is a fraction in $[0,1]$ in the paper's tables; exact accuracy is reported as a percentage.

**Boundary caveat:** the [linked ST-VQA specification](https://rrc.cvc.uab.es/?ch=11&com=tasks) prints the strict normalized-distance inequality above, but its prose also says similarities "equal or bigger than 0.5" receive credit. These disagree at exactly 0.5 similarity. The equation above follows the displayed mathematical definition; reproductions should pin the actual scorer and test the boundary rather than silently treating all ANLS implementations as identical.

The official DocVQA task states that answers are **case-insensitive but space-sensitive**. It does not license removing punctuation, reformatting dates, collapsing internal spaces, or comparing numbers by numerical value.

### ANLS is string similarity, not semantic answer equivalence

For an illustrative reference `80202`, prediction `802O2` has one substitution in five characters: normalized distance is 0.2 and ANLS contribution is 0.8, while exact accuracy is zero.

For reference `cat`, prediction `at` has normalized distance $1/3$ and receives $2/3$ similarity under the thresholded metric. Prediction `dog` receives zero.

For reference `ab` and prediction `ac`, normalized distance is exactly 0.5. The displayed equation gives zero; an inclusive-similarity implementation would give 0.5.

These examples clarify the metric, not benchmark measurements. Partial credit can be useful for OCR mistakes, but a one-character error in an account number or date may still make an answer operationally unusable.

## How it works

### 1. Select real document-page images

The authors collect pages from the [UCSF Industry Documents Library](https://www.industrydocuments.ucsf.edu/), which hosts documents organized by industry and collection (Section 3.1).

The final pages come from **6,071 documents**, dated from **1900 to 2018**, with most from **1960-2000**. They span tobacco, food, drug, fossil-fuel, and chemical industries.

The collection prioritizes pages with forms, tables, lists, and figures over pages containing only running text. The authors also try to minimize heavily binarized pages, because binarization can damage visual quality and should not be the sole bottleneck.

This selection increases structural diversity but also shapes the benchmark's domain distribution. It is not a random sample of all business documents.

![Original Figure 1: a document image with questions requiring handwritten text recognition, spatial grounding, and address interpretation.](_assets/benchmark_2020_docvqa/document-question-example.png)

*Original Figure 1, cropped with its question-answer examples and caption from the v3 PDF. The page contains several kinds of evidence; the question determines which one should be read.*

### 2. Collect questions and answers in three stages

**Stage 1: question-answer collection.** A remote worker sees a page and may enter up to **ten questions** with answers. Workers are encouraged to provide multiple valid answers where appropriate and may skip pages on which suitable questions cannot be framed.

**Stage 2: independent answering and tagging.** Another worker sees the page and questions, but not the first worker's answers. They provide answers independently and assign one or more question-type labels. Ambiguous, invalid, or seriously ill-formed questions can be flagged and excluded.

**Stage 3: author review.** If no first-stage answer matches any second-stage answer exactly, the item goes to the authors. They can edit the question, edit or add answers, accept the item, or reject it.

Agreement does not prove that every accepted annotation is correct, but the second-stage blindness and targeted mismatch review reduce obvious collection errors (Section 3.1; Appendix A).

![Original Appendix Figure A.1: the question-and-answer annotation interface.](_assets/benchmark_2020_docvqa/annotation-interface.jpeg)

*Original Figure A.1. The interface lets a worker define several questions for the same page. Later stages independently verify the answers and resolve mismatches; this screenshot is the collection interface, not a neural-model diagram.*

### 3. Assign overlapping question types

The nine types describe the evidence or interpretation needed (Section 3.2; Figure 3; Appendix B):

| Type | Meaning and examples |
|---|---|
| Handwritten | The answer depends on handwritten text. It can overlap with a form or layout question. |
| Form | The relevant information is organized as a field or key-value relation rather than a prose passage. |
| Table/list | Answering requires associating rows, columns, or list entries correctly. A linear transcript may obscure those relations. |
| Layout | Spatial or structural position matters, such as a title, an underlined heading, or text at the top-left of a page. |
| Running text | The answer is grounded in sentences or paragraphs, closely resembling conventional reading comprehension after successful OCR. |
| Photograph | The question depends on a photograph or text associated with a photograph, not just ordinary page prose. |
| Figure | A plot, diagram, or illustration must be interpreted, potentially together with labels. |
| Yes/no | The required answer is binary; the supporting evidence can still involve forms or visual structure. |
| Other | Residual questions not adequately covered by the other evidence categories. |

A question can have multiple labels. These groups are not a mutually exclusive partition, so their frequencies or per-type scores should not be added as though they were disjoint.

### 4. Produce OCR text and preserve its limitations

All reported heuristic and learned baselines use OCR tokens from a **commercial OCR application** (Section 5.2). The paper does not identify a fully pinned product/version and configuration sufficient to regenerate exactly the same OCR.

For reading comprehension, recognized words are serialized in top-left-to-bottom-right order and separated by spaces. This produces a context string suitable for NLP models.

That transformation is lossy:

- Table columns can be interleaved or separated incorrectly.
- A field label can be far from its value in the sequence.
- Nearby text blocks may be merged despite different semantic roles.
- A diagram's topology and visual styling are not represented by recognized words alone.
- Missing or incorrect OCR remains missing or incorrect downstream.

![Original Figure 4f: document OCR contexts are substantially longer than scene-text VQA inputs.](_assets/benchmark_2020_docvqa/ocr-context-lengths.svg)

*Original Figure 4f. The context-length distribution helps explain why increasing an OCR-token cap can matter and why a short scene-text pipeline is a poor default for full pages.*

### 5. Establish simple heuristics and representation-dependent upper bounds

Section 4.1 evaluates four heuristics:

1. Pick a random answer from training answers.
2. Pick a random OCR token from the input page.
3. Pick the longest OCR token.
4. Always predict the most frequent training answer.

It also computes three coverage-oriented upper bounds:

- **Vocabulary upper bound:** can the accepted answer be found in a vocabulary of **4,341 whole answers** appearing more than once in training?
- **OCR substring upper bound:** is the answer a character substring of the serialized OCR text?
- **OCR subsequence upper bound:** is the answer recoverable under the more restrictive OCR-token matching condition used by the authors?

The paper notes that the substring test is overly permissive for short answers: answer `2` can match a character inside `2020` or `2pac`. Its "subsequence" terminology should not be read as a license to accept arbitrary character subsequences as actual answers.

These are upper bounds for particular answer representations or matching assumptions, not an upper bound on every possible multimodal model. A model could infer a correct answer from visual evidence even when the commercial OCR misses it.

### 6. Adapt LoRRA: attention plus a one-token copy mechanism

LoRRA combines a conventional VQA representation with recognized text (Section 4.2):

1. Encode question words using GloVe embeddings and an LSTM.
2. Represent image content with ResNet-152 grid features and Faster R-CNN object-region features.
3. Embed OCR words with FastText.
4. Attend over visual features and OCR embeddings.
5. Predict either a whole answer from a fixed vocabulary or one copied OCR token.

The fixed vocabulary contains **4,341 whole answers** in this experiment. The dynamic vocabulary is the page's selected OCR tokens.

Its structural limitation is important: the copy head can copy **one OCR token**, not an arbitrary sequence. If a valid answer is a rare multiword name absent from the fixed vocabulary, recognizing all its words is still insufficient.

The paper tests OCR caps of **50, 150, and 500 tokens**, removes fixed vocabulary in one variant, and removes object-region features in another. "No object features" is an ablation of those visual inputs, not a claim that the system no longer uses OCR or any page-derived information.

### 7. Adapt M4C: multimodal self-attention and iterative copying

M4C uses three sets of entities:

- **Question tokens:** BERT text representations.
- **Detected image objects:** appearance features and bounding-box coordinates.
- **OCR tokens:** FastText embeddings, token-region appearance features, PHOC character-attribute features, and bounding boxes.

Learned projections map these entities to a common hidden dimension $d$. Schematically,

$$
X=[X_q;X_o;X_t]\in
\mathbb{R}^{(L+R+K)\times d},
$$

where $L$ is the number of question tokens, $R$ the number of object regions, and $K$ the OCR-token count. Transformer layers allow attention within and between these entity types.

Unlike LoRRA, its decoder constructs answers autoregressively:

$$
p_\theta(a_{1:T}\mid I,q)
=\prod_{t=1}^{T}
p_\theta(a_t\mid a_{<t},I,q).
$$

Each decoding step can select a common answer word from the fixed vocabulary or copy a page-specific OCR token. The fixed vocabulary contains **5,000 answer words**, not 5,000 complete answers (Section 5.2).

This supports multiword combinations and previously unseen entities. The DocVQA paper reuses the original M4C implementation and training recipe; it does not introduce a new transformer configuration or a distinct M4C training objective.

Its tested OCR caps are **50, 150, 300, and 500**. Larger caps increase available evidence but also change memory, attention cost, and the number of distractor tokens.

### 8. Convert OCR into weak span supervision for BERT

The BERT baselines treat OCR serialization $c$ as the reading-comprehension context and question $q$ as the query (Sections 4.3 and 5.2).

For input sequence

```text
[CLS] question tokens [SEP] OCR-context tokens [SEP]
```

the encoder produces contextual representations $H=(h_1,\ldots,h_n)$. Separate start and end heads produce distributions

$$
p_{\mathrm{start}}(k)=
\frac{\exp(w_s^\top h_k)}
{\sum_{\ell=1}^{n}\exp(w_s^\top h_\ell)},
\qquad
p_{\mathrm{end}}(k)=
\frac{\exp(w_e^\top h_k)}
{\sum_{\ell=1}^{n}\exp(w_e^\top h_\ell)}.
$$

Here $n$ is the encoded sequence length, $h_k$ its hidden vector at position $k$, and $w_s,w_e$ learned head parameters. A standard extractive objective is

$$
\mathcal{L}_{\mathrm{span}}
=-\log p_{\mathrm{start}}(s^\star)
-\log p_{\mathrm{end}}(e^\star),
$$

where $s^\star,e^\star$ are target token boundaries.

These equations explain the inherited extractive QA mechanism; the paper does not propose a new loss.

DocVQA annotations do **not** supply gold OCR-string offsets. The authors approximate them by finding an answer string's **first occurrence** in the serialized text, following the weak-alignment approach used for TriviaQA.

The baseline README adds a special rule for answers of at most **two characters** to avoid the noisy short-substring matches described above. This detail is more specific than the main paper's general first-match account.

Repeated answer strings can align to the wrong occurrence. Answers absent from OCR cannot be assigned a reliable exact span without another policy. A reproduction must audit both cases rather than assume that conversion to SQuAD format creates gold supervision.

### 9. Use windows for long OCR contexts and submit short answers by ID

The released baseline scripts configure **384-token maximum sequences** and a **128-token document stride**, using the question-answering library's long-context handling. The training script also sets maximum answer length **50**.

These are tokenized-model settings, not raw OCR-word counts. The question and special tokens consume part of each sequence, and a document longer than one window requires multiple features and consistent answer-offset mapping.

The original task's submission contract is a JSON list:

```json
[
  {"questionId": 12345, "answer": "example short answer"}
]
```

The ID here is illustrative. Use each official question ID once and return the answer string, not an explanation, bounding box, or option letter.

Before scoring, check expected IDs, duplicates, split membership, and excluded questions. Long conversational responses are not automatically parsed into final answers by the metric.

### 10. Separate the benchmark pipeline from the model choice

The following self-authored diagram reconstructs the full flow:

```mermaid
flowchart TD
    A[UCSF document collections] --> B[Select diverse page images]
    B --> C[Workers write questions and verbatim answers]
    C --> D[Independent answering and multi-label tagging]
    D --> E{Do answer sets agree}
    E -->|No| F[Author review, editing or rejection]
    E -->|Yes| G[Accepted annotations]
    F --> G
    G --> H[Train, validation and test]
    H --> I[Page image and question]
    I --> J[Commercial OCR]
    J --> K[Recognized words and geometry]
    K --> L[LoRRA single-copy answer head]
    K --> M[M4C multimodal iterative copying]
    K --> N[Serialize words into reading order]
    N --> O[Weak answer-span alignment for training]
    O --> P[BERT extractive QA]
    N --> P
    L --> Q[Short answer per question ID]
    M --> Q
    P --> Q
    Q --> R[Coverage checks and versioned exclusions]
    R --> S[Exact accuracy and ANLS]
```

## Training / data

### Dataset sizes and split interpretation

| Split | Questions | Page images |
|---|---:|---:|
| Training | 39,463 | 10,194 |
| Validation | 5,349 | 1,286 |
| Test | 5,188 | 1,287 |
| Total | 50,000 | 12,767 |

*Source: Section 3.2. The paper describes a random approximately 80/10/10 split; the exact counts above take precedence over interpreting that ratio literally.*

The **6,071 source documents** and **12,767 page images** are different units. Multiple pages can come from the same source document.

The paper does not establish a source-document-disjoint guarantee merely by listing these split counts. A study requiring isolation by source document or template should verify it from original identifiers rather than infer it from a page/question split.

### Question and answer statistics

| Statistic | Value |
|---|---:|
| Mean question length | 8.12 words |
| Unique questions | 35,362, reported as 70.72% |
| Mean answer length | 2.17 words |
| Unique answers | 63.2% |
| Mean OCR tokens per page | 182.75 |
| Repeated whole-answer vocabulary | 4,341 answers |
| M4C common-word vocabulary | 5,000 words |

*Source: Sections 3.2 and 5.2. The two vocabulary rows are baseline settings, not restrictions on the benchmark's allowed answers.*

Frequent questions ask for dates, page numbers, titles, totals, and names. The most common answers include many numbers, while common nonnumeric answers include people, institutions, and places (Figures 4-6).

Question repetition does not necessarily mean answer repetition, because the same question can refer to different pages. Conversely, a model can exploit recurring patterns without fully understanding every page.

### Published BERT fine-tuning recipe

| Setting | BERT-base | BERT-large / BERT-large-SQuAD |
|---|---|---|
| Initial checkpoint | `bert-base-uncased` | `bert-large-uncased-whole-word-masking`, with or without prior SQuAD fine-tuning |
| DocVQA epochs | 2 | 6 |
| Batch size | 32 | 8 |
| Learning rate | $5\times10^{-5}$ | $2\times10^{-5}$ |
| Optimizer | Adam | Adam |
| GPUs | Two NVIDIA GeForce GTX 1080 Ti GPUs | Four GPUs |

*Source: Section 5.2. SQuAD refers to SQuAD 1.1. The paper does not report a complete training-time or energy budget.*

The released original scripts use Simple Transformers over Hugging Face Transformers. Their large-model settings additionally specify:

| Released-script field | Value |
|---|---:|
| `max_seq_length` | 384 |
| `doc_stride` | 128 |
| `max_answer_length` | 50 |
| `gradient_accumulation_steps` | 1 |
| `eval_batch_size`, training script | 64 |
| `eval_batch_size`, test script | 256 |
| `fp16` | False |
| `evaluate_during_training` | True |

*Source: original baseline repository at commit `618dee574c98137da83aac857d7b68934618735c`, dated 11 April 2021.*

**Checkpoint caveat:** the paper and README describe uncased BERT checkpoints, but the released fine-tuning script instantiates `bert-large-cased-whole-word-masking-finetuned-squad` while setting `do_lower_case=True`. Its file also contains a stray trailing `~`. These source-level facts prevent treating that script as an unchanged, ready-to-run proof of the paper's exact configuration.

### LoRRA and M4C recipe boundaries

The authors use the official MMF implementations and state that training settings follow the original model papers (Section 5.2). The DocVQA report specifies the answer vocabularies, OCR caps, and object-feature ablations but does not independently enumerate every optimizer, schedule, architecture dimension, seed, and feature-extraction dependency.

A faithful reproduction must recover the historical MMF configuration and features. Using an unpinned modern package with the same model name is not sufficient.

### What the original released span corpus actually contains

The author-maintained baseline repository is pinned here to:

```text
mineshmathew/DocVQA
618dee574c98137da83aac857d7b68934618735c
11 April 2021
```

Its SQuAD-style files contain lists of contexts with question-answer records. They are **derived OCR-text data**, not the original page-image annotation format.

A read-only structural audit gives:

| Released converted file | Context records | Question records | Answer annotations |
|---|---:|---:|---:|
| Training | 9,639 | 31,131 | 42,410 |
| Validation | 1,286 | 5,349 | 6,709 |
| Test | 1,287 | 5,188 | 0 |

*Source: direct counts of the pinned author's `data_in_squad_format` JSON files; these are artifact measurements, not paper-table statistics.*

The README says span conversion succeeded for **32,526 of 39,463 training questions**, but the pinned training JSON contains **31,131**, not 32,526. The source does not explain that difference.

Of its **42,410 training answer annotations**, **42,323** exactly equal the context slice at their stored nonnegative character offset, while **87** do not. All **6,709 validation answer annotations** have `answer_start=-1`; their answer strings can support answer scoring, but those offsets are not valid gold spans for start/end supervision.

Test records contain questions and contexts without reference answers. Merely running an NLP library's test routine on that JSON does not reproduce the challenge's hidden-answer ANLS evaluation.

These discrepancies should be surfaced rather than silently dropping records, repairing spans without recording the policy, or claiming the converted training set equals the full original dataset.

### Current challenge exclusions versus historical table denominators

The [official original-task page](https://rrc.cvc.uab.es/?ch=17&com=tasks) currently excludes **24 ambiguous test questions** from both ANLS and accuracy:

```text
679, 58467, 58715, 58780, 59870, 60015, 61084, 62529,
62530, 62532, 5434, 5462, 5541, 6093, 56626, 56627,
39010, 53693, 65412, 1639, 59950, 60919, 61198, 62419
```

All 24 IDs occur in the author's released 5,188-question test file. Removing them leaves **5,164** evaluated IDs under the current exclusion list.

This is a current-protocol observation, not proof that the paper's historical tables used that exact revised denominator. Preserve the paper's reported results and record the actual exclusion list for any new run.

## Results

### 1. Heuristics are weak, but vocabulary and OCR impose strong constraints

| Baseline / upper bound | Validation ANLS | Validation accuracy, % | Test ANLS | Test accuracy, % |
|---|---:|---:|---:|---:|
| Human | Not reported | Not reported | 0.981 | 94.36 |
| Random answer | 0.003 | 0.00 | 0.003 | 0.00 |
| Random OCR token | 0.013 | 0.52 | 0.014 | 0.58 |
| Longest OCR token | 0.002 | 0.05 | 0.003 | 0.07 |
| Majority answer | 0.017 | 0.90 | 0.017 | 0.89 |
| Vocabulary upper bound | Not reported | 31.31 | Not reported | 33.78 |
| OCR substring upper bound | Not reported | 85.64 | Not reported | 87.00 |
| OCR subsequence upper bound | Not reported | 76.37 | Not reported | 77.00 |

*Source: Table 1. Human answers were collected for all test questions from a few volunteers at the authors' institution (Section 5.2); the paper does not give a demographic sample size or inter-rater confidence interval.*

All four heuristics remain below **1% exact accuracy**. This weakens the idea that an unconditional common answer or a simple OCR-token rule is sufficient.

The whole-answer vocabulary bound of **33.78% test accuracy** shows why unrestricted names and identifiers are difficult for fixed-answer classification. The OCR bounds show much higher recoverability, but an oracle that knows where to look is very different from a model that must select the answer from a long page.

The **87.00% substring bound** is also not a trustworthy universal OCR ceiling: permissive short-string matches inflate it, and some correct visual answers need not be present in OCR at all.

### 2. Complete LoRRA and M4C ablations

In the following table, object features refer to the object-region inputs ablated by the authors. Fixed vocabulary means whole answers for LoRRA and answer words for M4C.

| Model | Object features | Fixed vocabulary | OCR cap | Validation ANLS | Validation accuracy, % | Test ANLS | Test accuracy, % |
|---|---|---|---:|---:|---:|---:|---:|
| LoRRA | Yes | Yes | 50 | 0.110 | 7.22 | 0.112 | 7.63 |
| LoRRA | Yes | No | 50 | 0.041 | 2.64 | 0.037 | 2.58 |
| LoRRA | No | Yes | 50 | 0.102 | 6.73 | 0.100 | 6.43 |
| LoRRA | Yes | Yes | 150 | 0.101 | 7.09 | 0.102 | 7.22 |
| LoRRA | Yes | Yes | 500 | 0.094 | 6.41 | 0.095 | 6.31 |
| M4C | Yes | Yes | 50 | 0.292 | 18.34 | 0.306 | 18.75 |
| M4C | Yes | No | 50 | 0.216 | 12.44 | 0.219 | 12.15 |
| M4C | No | Yes | 50 | 0.294 | 18.75 | 0.310 | 18.92 |
| M4C | No | Yes | 150 | 0.352 | 22.66 | 0.360 | 22.35 |
| M4C | No | Yes | 300 | 0.367 | 23.99 | 0.375 | 23.90 |
| M4C | No | Yes | 500 | 0.385 | 24.73 | 0.391 | 24.81 |

*Source: Table 2, all rows.*

**LoRRA relies heavily on its fixed answer vocabulary.** Removing it drops test ANLS from **0.112 to 0.037**. Increasing OCR coverage does not fix its one-token copy limitation; its 500-token setting is worse than its 50-token setting.

**M4C benefits from iterative copying and more OCR evidence.** With object features omitted, increasing the cap from 50 to 500 changes test ANLS from **0.310 to 0.391**. The larger improvement from the original full 50-token model, **0.306 to 0.391**, also includes the object-feature ablation.

The prose describes this increase as "around 50%." The displayed original-to-best test values imply approximately **27.8% relative improvement**, or **0.085 ANLS** absolute. The validation values, 0.292 to 0.385, imply approximately **31.8%**. Neither is approximately 50%; this recap preserves the table and flags the prose discrepancy.

Removing natural-object features has a small positive effect on M4C at a fixed OCR cap. That supports the limited relevance of these specific natural-image detector features; it does not show that visual layout or document-image features are inherently unhelpful.

### 3. OCR-to-BERT is much stronger than the tested VQA baselines

| Initial BERT checkpoint | DocVQA fine-tuning | Validation ANLS | Validation accuracy, % | Test ANLS | Test accuracy, % |
|---|---|---:|---:|---:|---:|
| BERT-base | Yes | 0.556 | 45.60 | 0.574 | 47.60 |
| BERT-large | Yes | 0.594 | 49.28 | 0.610 | 51.08 |
| BERT-large-SQuAD | No | 0.462 | 36.72 | 0.475 | 38.26 |
| BERT-large-SQuAD | Yes | 0.655 | 54.48 | 0.665 | 55.77 |

*Source: Table 3. BERT-large-SQuAD means the pretrained checkpoint has already been fine-tuned on SQuAD 1.1. "No" means no additional DocVQA fine-tuning, not an untrained model.*

The strongest BERT baseline exceeds the strongest M4C baseline by **0.274 test ANLS** and **30.96 exact-accuracy points**. This demonstrates that reading-comprehension transfer is powerful when OCR text contains the answer.

Adding DocVQA fine-tuning to BERT-large-SQuAD changes test ANLS from **0.475 to 0.665**, an absolute **0.190** gain. Relative to BERT-large fine-tuned on DocVQA without prior SQuAD fine-tuning, the best model gains **0.055 ANLS** and **4.69 accuracy points**.

These comparisons concern complete configurations. They do not prove that image information is unnecessary: BERT receives text extracted from the image, and its reading order, token coverage, and pretraining differ from the VQA baselines.

### 4. A substantial human gap remains

| System | Test ANLS | Test exact accuracy, % |
|---|---:|---:|
| Best LoRRA | 0.112 | 7.63 |
| Best M4C | 0.391 | 24.81 |
| Best BERT | 0.665 | 55.77 |
| Human | 0.981 | 94.36 |

*Source: Tables 1-3.*

The best BERT model remains **0.316 ANLS** and **38.59 exact-accuracy points** below the reported human result. The abstract's **94.36%** is exact accuracy, not ANLS.

The gap between human ANLS and exact accuracy also shows that volunteers sometimes produce near-matches rather than exact strings. ANLS softens those transcription differences without establishing that every near-match is semantically correct.

### 5. Performance depends on question type

![Original Figure 8: best BERT and M4C results compared with humans by question type.](_assets/benchmark_2020_docvqa/question-type-results.svg)

*Original Figure 8. Human performance is comparatively consistent across types, while the historical model curves vary more. The plot is reproduced rather than converting visually estimated bar heights into invented precise table values.*

Sections 5.3 and Appendix C identify several patterns:

- **Running text and straightforward field extraction** suit a strong reading-comprehension model once OCR is adequate.
- **Photograph-associated text** can favor M4C on individual examples because its task resembles scene-text VQA.
- **Layout-dependent headings** can favor a multimodal model even when BERT selects a plausible but unrelated phrase.
- **Figures and illustrations** remain difficult for both baselines; the paper shows a count-of-illustrations example that both answer incorrectly.
- **Handwriting and degraded recognition** can cause wrong answers even when the model attends to the right region.

The qualitative examples also show inconsistent answers to structurally similar questions. Successful examples should not be mistaken for a reliable reasoning algorithm or a complete causal explanation of the per-type curves.

### 6. Validation performed for this recap

All numeric result rows are checked against the paper's structured tables. The released train/validation/test converted JSON files are inspected structurally, with ID counts, answer counts, and character-span alignment checked without executing dataset content.

Synthetic metric fixtures check edit distance, best-of-reference matching, case/space behavior, the threshold boundary, and question-level averaging. They validate the displayed metric definition, not an unavailable reconstruction of the original hidden-answer challenge server.

No models were trained or queried, no hidden test answers were obtained, and no paper score is claimed as newly reproduced.

## Limitations & follow-ups

### The benchmark's page and domain selection is not universal

The source is a historical industry-document archive. The collection favors pages containing structured elements and tries to avoid severely binarized scans.

Performance need not transfer to contemporary mobile photos, unfamiliar languages, unusual scripts, engineering drawings, or proprietary templates. Document-domain claims require evaluation on appropriate held-out data.

### OCR introduces an unpinned upstream dependency

A commercial OCR system is part of every reported baseline pipeline. Its version, reading order, recognition quality, and token filtering can materially affect results.

Training a better answer model cannot recover every missing character or relation. Conversely, replacing OCR with a stronger recognizer changes the pipeline and should be reported as such.

### Weak span alignment is not gold supervision

First-match heuristics can select an irrelevant occurrence. Short strings are particularly error-prone, and an answer may be absent from OCR altogether.

The pinned released corpus has fewer training questions than both the original dataset and the README's claimed converted subset; some stored training offsets do not exactly match their text. Validation offsets are placeholders.

A new training pipeline should explicitly report dropped examples, offset repairs, normalization policies, repeated-answer handling, and window coverage.

### Question and answer biases remain despite weak unconditional baselines

Common questions focus on dates, titles, names, page numbers, and totals. A model can learn those patterns and exploit document templates even though predicting one global majority answer performs poorly.

A weak majority baseline does not prove absence of shortcuts. Splits by source document, template, institution, or time can test different forms of generalization.

### A scalar string metric cannot certify faithful reasoning

ANLS rewards near-matching text without requiring an evidence box or proof that the model used the page. It can partially credit an incorrect numeric value and penalize a semantically valid paraphrase.

Case, whitespace, punctuation, answer formatting, and the exact threshold convention matter. For deployment, exactness requirements may be stricter than benchmark tolerance.

### Current and historical protocols must remain distinct

The current 24-question exclusion list changes the evaluated ID set. The author's original BERT repository also contains configuration and data discrepancies.

Pin the dataset, code, OCR outputs, checkpoint, exclusions, scorer, and normalization behavior. Do not mix the original paper's historical table values with a modern leaderboard score and call them one controlled experiment.

### Follow-up directions and complementary tasks

- **[LayoutLM](https://arxiv.org/abs/1912.13318)** incorporates textual content and document layout into pretraining. It addresses information discarded by a text-only OCR serialization rather than merely increasing the answer vocabulary.
- **[LayoutLMv2](https://arxiv.org/abs/2012.14740)** extends multimodal document pretraining with text, layout, and image information. Its evaluation is later evidence, not part of this paper's baseline tables.
- **[Donut](https://arxiv.org/abs/2111.15664)** explores OCR-free document understanding. It changes the dependency structure by learning from images directly rather than accepting external OCR as a fixed front end.
- **[InfographicVQA](https://arxiv.org/abs/2104.12756)** puts more emphasis on jointly interpreting text, graphics, and layout. Its task is not restricted to the same short extractive single-page protocol.
- **[Multipage DocVQA](https://rrc.cvc.uab.es/?ch=17&com=tasks)** adds page selection and multipage context. A strong single-page answerer does not automatically solve retrieval over a document.
- **[MMMU](benchmark_2023_mmmu.md)** evaluates a broader set of subject-specific visual questions, including non-document images and multiple-choice tasks. It is complementary to document reading, not a drop-in replacement for ANLS-based DocVQA.
- **[ChartQA](https://arxiv.org/abs/2203.10244)** focuses on chart interpretation and reasoning. It isolates one visual-document capability that a generic page benchmark only samples.

## Links

- **arXiv:** [abstract, v3](https://arxiv.org/abs/2007.00398v3) | [HTML, v3](https://arxiv.org/html/2007.00398v3) | [PDF, v3](https://arxiv.org/pdf/2007.00398v3).
- **Code:** [author-maintained baseline repository](https://github.com/mineshmathew/DocVQA) | [pinned snapshot](https://github.com/mineshmathew/DocVQA/tree/618dee574c98137da83aac857d7b68934618735c).
- **Baseline details:** [BERT README and span-conversion account](https://github.com/mineshmathew/DocVQA/blob/618dee574c98137da83aac857d7b68934618735c/BERT_baseline/README.md) | [fine-tuning script](https://github.com/mineshmathew/DocVQA/blob/618dee574c98137da83aac857d7b68934618735c/BERT_baseline/finetune_pretrained_model.py) | [test script](https://github.com/mineshmathew/DocVQA/blob/618dee574c98137da83aac857d7b68934618735c/BERT_baseline/test_model.py) | [converted OCR corpora](https://github.com/mineshmathew/DocVQA/tree/618dee574c98137da83aac857d7b68934618735c/BERT_baseline/data_in_squad_format).
- **Hugging Face:** the paper uses pretrained BERT models from [Transformers](https://huggingface.co/docs/transformers/model_doc/bert); original images and annotations are distributed through the official challenge, not a Hugging Face mirror established by this paper.
- **Dataset / project page:** [original single-page DocVQA dataset](https://www.docvqa.org/datasets/docvqa) | [DocVQA project](https://www.docvqa.org/) | [UCSF source archive](https://www.industrydocuments.ucsf.edu/).
- **Official task, submission format, and exclusions:** [RRC Task 1](https://rrc.cvc.uab.es/?ch=17&com=tasks).
- **Metric source:** [ST-VQA challenge specification linked by DocVQA](https://rrc.cvc.uab.es/?ch=11&com=tasks) | [original ANLS equation image](https://rrc.cvc.uab.es/files/ANLS.png) | [ST-VQA competition report](https://arxiv.org/abs/1907.00490).
- **Downloads / leaderboard:** [official challenge downloads](https://rrc.cvc.uab.es/?ch=17&com=downloads) | [challenge evaluation page](https://rrc.cvc.uab.es/?ch=17&com=evaluation&task=1).
- **Blog posts:** no additional blog used as a factual source.
- **Talks / videos:** no additional source used.
- **OpenReview / venue page:** [WACV 2021 official paper page](https://openaccess.thecvf.com/content/WACV2021/html/Mathew_DocVQA_A_Dataset_for_VQA_on_Document_Images_WACV_2021_paper.html).
- **Papers-with-Code:** not used as a factual source.
- **Related / successor papers:** [MMMU](benchmark_2023_mmmu.md); [LayoutLM](https://arxiv.org/abs/1912.13318); [LayoutLMv2](https://arxiv.org/abs/2012.14740); [Donut](https://arxiv.org/abs/2111.15664); [InfographicVQA](https://arxiv.org/abs/2104.12756); [ChartQA](https://arxiv.org/abs/2203.10244).
- **BibTeX:**

```bibtex
@inproceedings{mathew2021docvqa,
  title={DocVQA: A Dataset for VQA on Document Images},
  author={Mathew, Minesh and Karatzas, Dimosthenis and Jawahar, C. V.},
  booktitle={Proceedings of the IEEE/CVF Winter Conference
             on Applications of Computer Vision},
  pages={2200--2209},
  year={2021}
}
```
