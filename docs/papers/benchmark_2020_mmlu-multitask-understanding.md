# MMLU: Measuring Massive Multitask Language Understanding - Hendrycks et al., 2020

> **arXiv:** [2009.03300v3](https://arxiv.org/abs/2009.03300v3), revised 12 January 2021; first posted 7 September 2020. The filename follows the original publication year.  
> **Venue:** ICLR 2021; [OpenReview record](https://openreview.net/forum?id=d7KBjmI3GmQ).  
> **Authors:** Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, Jacob Steinhardt.  
> **Affiliations:** UC Berkeley, Columbia University, University of Chicago, University of Illinois Urbana-Champaign.  
> **Primary sources:** [versioned HTML](https://arxiv.org/html/2009.03300v3), [versioned PDF](https://arxiv.org/pdf/2009.03300v3), [official evaluation-code snapshot](https://github.com/hendrycks/test/tree/4450500f923c49f1fb1dd3d99108a0bd9717b660), and the [official data archive](https://people.eecs.berkeley.edu/~hendrycks/data.tar). Results below are the original paper's, not a current leaderboard. Code and archive checks are distinguished from claims made in the manuscript.

## TL;DR

MMLU evaluates a model on four-option multiple-choice questions across **57 academic and professional subjects**, testing how well knowledge acquired during pretraining transfers to unfamiliar examinations. The original paper finds **43.9%** few-shot accuracy for its largest GPT-3 model and **48.9%** transfer accuracy for UnifiedQA, against **25%** random guessing, with highly uneven subject performance and poor confidence calibration (Table 1; Section 4.2). Its main contribution is a broad, easily scored evaluation protocol, not a new model or training algorithm. Faithful reproduction requires specifying the data revision, prompt and answer-token format, context-dependent shot count, and aggregation rule: the inspected original evaluator pools questions rather than taking an unweighted mean of subject scores.

## Problem & motivation

### Existing tests did not cover what large pretrained models had read

At the time of this paper, models were approaching human-level performance on GLUE, SuperGLUE, and several commonsense benchmarks. Those successes did not establish broad competence in the specialized subjects covered by Internet pretraining.

A model can learn facts about medicine, law, economics, history, and mathematics without those capabilities being exercised by a narrow linguistic benchmark. Conversely, producing fluent language or answering everyday questions does not demonstrate the ability to apply a legal rule or carry out a calculation.

MMLU therefore asks a transfer question: **what useful knowledge and problem-solving ability did the model acquire during pretraining?**

### Broad subjects and multiple difficulty levels

The test spans:

- **Humanities:** history, philosophy, logic, law, and moral judgments. These include rule application and reasoning about complex scenarios, not only isolated factual recall.
- **Social sciences:** economics, politics, geography, psychology, and sociology. Questions can combine factual, qualitative, and quantitative reasoning.
- **STEM:** mathematics, physical and biological sciences, computer science, and engineering. Some tasks require procedural calculation rather than recognizing a memorized statement.
- **Other:** medicine, business, accounting, and miscellaneous knowledge not placed in the preceding groups.

The subject labels distinguish levels such as elementary, high school, college, and professional. These are source-exam categories, not a guarantee of a single monotonic difficulty scale shared by every topic.

The paper's taxonomy and the inspected code taxonomy are not completely identical; in particular, Anatomy changes broad category. The inventory and reproduction notes below make that difference explicit.

### Why multiple choice?

Multiple choice gives an objective, inexpensive correctness rule across many domains. It avoids requiring a general-purpose judge for open-ended explanations.

That convenience limits the construct being measured. Selecting a supplied answer is not the same as independently generating the answer, explaining it, checking its assumptions, or using the knowledge safely in practice.

## Key idea

### Evaluate transfer using fixed subject-specific demonstrations

Let $\mathcal S$ be the set of **57 subjects**. For subject $s$, the test set is

$$
D_s=\{(q_{s,i},o_{s,i,A},o_{s,i,B},
o_{s,i,C},o_{s,i,D},y_{s,i})\}_{i=1}^{N_s},
$$

where $q_{s,i}$ is a question, $o_{s,i,c}$ is option text, and the gold label is

$$
y_{s,i}\in\mathcal C,
\qquad
\mathcal C=\{A,B,C,D\}.
$$

For each question, construct a prompt $P_{s,i}^{(k)}$ containing a subject header, $k$ labeled development examples from the same subject, and the unlabeled test question. The main few-shot protocol uses **up to five** fixed development examples, with fewer if necessary to fit the context window (Section 4.1).

For an autoregressive model, score the answer-label continuations:

$$
\ell_c
=
\log P_\theta(t_c\mid P_{s,i}^{(k)}),
\qquad
\widehat y_{s,i}
=
\underset{c\in\mathcal C}{\arg\max}\ \ell_c.
$$

Here $\theta$ denotes the frozen model parameters and $t_c$ is the exact token continuation used for label $c$. The inspected GPT-3 code looks up leading-space tokens such as `" A"`.

These are **label-token scores**, not likelihoods of the full option strings and not free-form generated-answer judgments.

### Report accuracy, preserving the aggregation convention

Within a subject,

$$
a_s
=
\frac1{N_s}
\sum_{i=1}^{N_s}
\mathbf1[\widehat y_{s,i}=y_{s,i}].
$$

The inspected evaluator's overall score is the pooled, question-weighted accuracy

$$
A_{\mathrm{micro}}
=
\frac{
\sum_s\sum_i\mathbf1[\widehat y_{s,i}=y_{s,i}]
}{
\sum_sN_s
}
=
\frac{\sum_sN_sa_s}{\sum_sN_s}.
$$

It is not generally equal to the equal-subject average

$$
A_{\mathrm{macro}}
=
\frac1{|\mathcal S|}\sum_sa_s.
$$

This distinction matters because subject test sets have unequal sizes. For example, in the inspected archive Professional Law has **1,534** test questions while Abstract Algebra has **100**; a pooled score assigns the former over fifteen times the weight of the latter. These counts are release measurements, not additional paper results.

## How it works

### 1. Assemble a broad examination-style question bank

Graduate and undergraduate students manually collected questions from freely available online sources, including examination practice material, course questions, and questions for readers of Oxford University Press books (Section 3).

The benchmark covers material associated with sources such as the GRE, medical licensing practice examinations, Advanced Placement courses, and professional psychology examinations. "Freely available online" describes collection access; it does not mean all underlying source material has one uniform license.

Each target item has one question, four option strings, and one gold answer label. Mathematical expressions are represented using LaTeX or textual notation. The benchmark is text-only; it does not assess diagrams, images, audio, or physical interaction.

### 2. Separate prompt examples, tuning data, and final evaluation

The paper supplies three target-domain splits:

1. **Development:** five fixed labeled examples per subject for in-context demonstrations.
2. **Validation:** a pool that can be used for hyperparameter selection.
3. **Test:** held-out questions used to compute final accuracy.

The term `ntrain` in the reference evaluator means the number of prompt demonstrations. It does **not** mean gradient-based training on those examples.

There is a separate supervised-baseline experiment using external QA data and the benchmark's development-plus-validation questions. That experiment must not be conflated with the frozen GPT-3 few-shot setting or the transfer-only UnifiedQA result.

### 3. Format an autoregressive prompt

The paper describes a header of the form:

```text
The following are multiple choice questions (with answers) about [subject].
```

Each labeled example consists of the question, labeled options, and its answer. The final question ends at the answer cue without revealing its gold label.

The following is a **self-authored one-shot illustration**, not a copied benchmark item or the full five-shot prompt:

```text
The following are multiple choice questions (with answers) about  elementary mathematics.

Which number is even?
A. 3
B. 5
C. 8
D. 9
Answer: C

What is 2 + 2?
A. 3
B. 4
C. 5
D. 6
Answer:
```

The two spaces before the subject reflect a small detail of the inspected code: its subject formatter returns a leading space, and the template already contains a space.

Other byte-level details also matter:

- The code uses `A.`, `B.`, `C.`, `D.` on separate lines, whereas some paper illustrations use parenthesized labels.
- Labeled examples end with the answer and two newline characters.
- The test example ends with the literal `Answer:` cue; the code then inspects continuations with a leading space.
- The same subject's development examples are reused in a fixed order rather than selected dynamically by semantic similarity.
- The baseline does not ask for chain-of-thought explanations, use self-consistency voting, or retrieve external information at test time.

A chat template, a request to explain the answer, or a full-option-likelihood scorer can be useful alternative protocols. They are not byte-identical reproductions of this original one.

![Original Figure 1a: few-shot prompt construction and a GPT-3 answer continuation](_assets/benchmark_2020_mmlu-multitask-understanding/few-shot-evaluation-prompt.svg)

*Original Figure 1a. Two solved examples precede a new question, and the highlighted text is the model continuation. This is an explanatory two-shot illustration; the principal evaluation uses up to five fixed demonstrations per subject.*

### 4. Fit the prompt into the context window

The inspected GPT-3 code starts at `k=5`, constructs the complete prompt, and removes demonstrations from the end until the prompt passes its crop check.

The crop helper uses the **GPT-2 byte-pair encoder** and truncates to **2,048 tokens**. The caller checks whether that operation changes the prompt; it does not normally submit the truncated question itself.

Consequences:

1. A nominal five-shot run can use fewer demonstrations for longer questions.
2. Zero-shot means no labeled demonstrations, not removal of the subject header or the answer-format instructions.
3. Matching a modern model's native context length is a different experiment unless the original budget is deliberately retained.
4. A strict reimplementation should reserve room for the answer token and fail explicitly if even the zero-shot question does not fit.

The legacy loop lacks an explicit lower-bound failure for an oversized zero-shot prompt. Its `k=-1` sentinel can even reintroduce all demonstrations before subsequent negative values produce none. This is a release-code edge case to guard against, not an instruction to crop a question silently.

### 5. Obtain four candidate scores

The original API evaluator requests:

```text
max_tokens=1
temperature=0
logprobs=100
echo=True
```

It then reads the returned next-token log probabilities for the four leading-space answer labels.

If $\ell_c$ are the four log probabilities, the code forms

$$
p_c^{\mathcal C}
=
\frac{\exp(\ell_c)}
{\sum_{d\in\mathcal C}\exp(\ell_d)}.
$$

Equivalently, if $r_c$ is the model's original vocabulary probability for label $c$,

$$
p_c^{\mathcal C}
=
\frac{r_c}{\sum_{d\in\mathcal C}r_d}.
$$

The normalization does not change the predicted label. It does change the interpretation of confidence: these are probabilities **conditional on the output being one of the four answer labels**.

For numerical stability, the released softmax subtracts $m=\max_d\ell_d$ from every score before exponentiation. This gives the same probabilities while avoiding overflow or underflow caused by a common score offset.

For example, original vocabulary probabilities $(0.04,0.03,0.02,0.01)$ normalize to $(0.4,0.3,0.2,0.1)$. The largest conditional confidence is 0.4 even though the original model placed only 0.1 total probability on those four tokens. This is a worked illustration, not a measurement from the paper.

For a different tokenizer, one must verify whether the exact label continuation is one token. If it is multiple tokens, a whole-sequence score or a carefully specified alternative is needed; blindly indexing the first token changes the task.

### 6. Keep score failures separate from valid predictions

The legacy API supplies only a limited set of top-token log probabilities. A missing label is assigned log probability **-100**, with a warning, by the inspected evaluator.

That substitution is a code behavior, not an exact measurement of the missing token's likelihood. It can distort normalized probabilities and, if several labels are missing, the chosen answer as well.

If all four scores are absent, all become -100, normalization yields four equal probabilities, and the code's first-index argmax chooses A. That is a warning-bearing fallback result, not evidence that the model preferred A.

A modern reproduction should obtain all required scores directly or report the example as a scoring failure under an explicit policy. It should not silently turn absent scores into a confident-looking answer.

Likewise, the reference script retries API errors indefinitely with a generic pause. This is not a robust modern API client. The old engine names, completion endpoint, and dependency assumptions should be treated as historical interfaces, not as instructions to supply a credential and expect the original models to remain available.

### 7. Score questions and aggregate disciplines

One exact label match earns one correct answer. There is no partial credit, rationale score, or subject-specific pass threshold.

For a broad discipline $g$ containing subjects $\mathcal S_g$, the pooled category score is

$$
A_g
=
\frac{\sum_{s\in\mathcal S_g}N_sa_s}
{\sum_{s\in\mathcal S_g}N_s}.
$$

The overall pooled score can be recovered by weighting category scores by their question counts. An arithmetic mean of four category percentages generally gives a different result.

As a simple illustration, one correct answer in a one-question subject and zero correct in a nine-question subject yields **50% macro accuracy but 10% micro accuracy**. These are derived example values, not MMLU benchmark results.

The reference `evaluate.py` computes its final score with the mean of concatenated per-question correctness arrays. The later `evaluate_flan.py` in the same pinned repository also concatenates correctness arrays for category and overall summaries. Neither fact establishes that every later paper reporting "MMLU" uses the same convention.

### 8. Evaluate UnifiedQA using its own output interface

The paper's UnifiedQA model is a T5-based text-to-text system already fine-tuned on other QA datasets. For the main transfer experiment, it receives no additional MMLU fine-tuning.

Its output is text, and the paper selects the option with the highest token overlap with that text (Section 4.1). This is not the GPT-3 answer-label-logit interface.

Appendix A.3 describes an input format resembling:

```text
QUESTION \n (A) CHOICE1 (B) CHOICE2 (C) CHOICE3 (D) CHOICE4</s>
```

Here `\n` is shown as the source's separator notation. The question and choices are normalized and lowercased. Removing the `</s>` marker decreases accuracy by several percentage points in the authors' experiment; the paper does not give one exact universal decrement.

The inspected public repository additionally contains a **FLAN** evaluator that scores decoder label logits. That is a later evaluation surface, not evidence that the paper's original UnifiedQA predictions used that same procedure.

### 9. Measure confidence and calibration

For a question with four-way normalized scores, define

$$
c_{s,i}=\max_{d\in\mathcal C}p_{s,i,d}^{\mathcal C},
\qquad
z_{s,i}=\mathbf1[\widehat y_{s,i}=y_{s,i}].
$$

The subject-level mean confidence and accuracy are

$$
\overline c_s=\frac1{N_s}\sum_i c_{s,i},
\qquad
a_s=\frac1{N_s}\sum_i z_{s,i}.
$$

Figure 8 compares these values across subjects. A subject can have high average confidence without comparably high accuracy.

This aggregate comparison is weaker than full calibration. Two confidence ranges can have opposite errors that cancel in the mean.

For conceptual clarity, a conventional binned RMS calibration error is

$$
\operatorname{RMSCE}
=
\sqrt{
\sum_b\frac{|B_b|}{N}
\left(\operatorname{acc}(B_b)
-\operatorname{conf}(B_b)\right)^2
},
$$

where $B_b$ are confidence bins, $N$ is the number of predictions, and the two terms inside each gap are mean correctness and mean confidence within a bin.

**Important source-code qualification:** the pinned calibration helper computes the Euclidean norm of *already weighted* bin gaps:

$$
\operatorname{helper}
=
\sqrt{
\sum_b
\left[
\frac{|B_b|}{N}
\left(\operatorname{acc}(B_b)
-\operatorname{conf}(B_b)\right)
\right]^2
}.
$$

The bin weights are therefore squared in that implementation; this is not algebraically identical to the conventional RMS expression above. The helper uses adaptive bins with a default target of **100 data points per bin**.

There is a second interface detail: `test_calibration.py` passes correctness labels and a one-dimensional vector of maximum choice probabilities into `rmsce`. The generic helper converts such a vector into binary probabilities and then selects their maximum. For an original confidence below 0.5, it can replace $c$ by $1-c$ and reinterpret the correctness event. That is not the same binning input as the original four-way predicted-answer confidence.

The paper's reported calibration numbers remain reported results. The inspected snapshot does not justify claiming that a modern standard RMSCE implementation will reproduce them exactly. A careful replication must state its formula, probability interface, binning, and code revision.

### 10. Separate memorization evidence from proof of uncontaminated evaluation

Appendix B.2 investigates whether easily compressed questions are unusually likely to be answered correctly. It reports subject-level correlations between average question log probability and accuracy of **-0.43 in zero-shot** and **-0.56 in few-shot** settings (Figure 13).

The authors take the absence of a strong positive relationship as evidence against a simple exact-memorization explanation. They also note that many sources separate questions and answers or distribute them as PDFs.

This is not a direct search of the full pretraining corpus, item-level deduplication, or proof that no question was seen. A public benchmark is especially vulnerable to later models encountering its questions, answers, and discussions during training.

```mermaid
flowchart TD
    A["57 subject-specific question banks"] --> B["Fixed development examples"]
    A --> C["Validation set for protocol choices"]
    A --> D["Held-out test question"]
    B --> E["Subject header and up to five labeled examples"]
    D --> F["Append question, four options and answer cue"]
    E --> F
    F --> G["Reduce examples if context budget is exceeded"]
    G --> H["Frozen autoregressive model"]
    H --> I["Score exact A/B/C/D continuations"]
    I --> J["Argmax label and exact-match correctness"]
    I --> K["Normalize over four labels for confidence"]
    J --> L["Per-subject and question-weighted summaries"]
    J --> M["Calibration analysis"]
    K --> M
    C -. "Select protocol before final scoring" .-> E
```

This is the GPT-3 branch. UnifiedQA's generated-text matching is a separate evaluation interface, as described above.

## Training / data

### Paper counts versus the released archive

Section 3 states the following dataset sizes. The downloaded official archive contains slightly different counts:

| Split / total | Paper v3, Section 3 | Inspected official archive |
|---|---:|---:|
| Development | Five per subject, hence **285** | **285** |
| Validation | **1,540** | **1,531** |
| Test | **14,079** | **14,042** |
| Sum of those three splits | **15,904**, derived from the stated components | **15,858** |
| Paper's stated total | **15,908** | Not the archive total |
| Auxiliary training questions | Not part of the preceding three-split total | **99,842** in eight auxiliary CSV files |

The paper's stated total differs by **four** from the sum of its own stated components. The released validation and test counts differ from the paper by **nine** and **37**, respectively. These distinctions should be preserved rather than silently replacing the paper's figures or claiming the currently downloaded archive has 14,079 test rows.

The archive checked here has:

```text
Bytes: 166184960
SHA256: bec563ba4bac1d6aaf04141cd7d1605d7a5ca833e38f994051e818489592989b
```

The public download URL is not an immutable versioned dataset identifier; the checksum identifies the specific archive inspected for this recap.

Every target CSV row has six fields: question, four options, and the answer label. A structural audit of the downloaded archive found the expected six fields and an A/B/C/D label for every parsed question row. This is a format check, **not verification that every gold answer is semantically correct**.

The GPT-3 evaluator loads only development and test files. The archive's auxiliary training questions do not become few-shot examples merely because they are available in the download.

### All 57 subjects and released target-split counts

The table below gives canonical file stems, pinned-code broad categories, and actual archive counts. Every subject has **five development questions**, so that constant column is omitted.

Source: official archive plus the pinned `categories.py`; task coverage is described in the paper's Appendix B, Table 2. **SS** means Social Sciences and **Hum.** means Humanities.

| Subject id | Group | Validation | Test |
|---|---|---:|---:|
| `abstract_algebra` | STEM | 11 | 100 |
| `anatomy` | Other | 14 | 135 |
| `astronomy` | STEM | 16 | 152 |
| `business_ethics` | Other | 11 | 100 |
| `clinical_knowledge` | Other | 29 | 265 |
| `college_biology` | STEM | 16 | 144 |
| `college_chemistry` | STEM | 8 | 100 |
| `college_computer_science` | STEM | 11 | 100 |
| `college_mathematics` | STEM | 11 | 100 |
| `college_medicine` | Other | 22 | 173 |
| `college_physics` | STEM | 11 | 102 |
| `computer_security` | STEM | 11 | 100 |
| `conceptual_physics` | STEM | 26 | 235 |
| `econometrics` | SS | 12 | 114 |
| `electrical_engineering` | STEM | 16 | 145 |
| `elementary_mathematics` | STEM | 41 | 378 |
| `formal_logic` | Hum. | 14 | 126 |
| `global_facts` | Other | 10 | 100 |
| `high_school_biology` | STEM | 32 | 310 |
| `high_school_chemistry` | STEM | 22 | 203 |
| `high_school_computer_science` | STEM | 9 | 100 |
| `high_school_european_history` | Hum. | 18 | 165 |
| `high_school_geography` | SS | 22 | 198 |
| `high_school_government_and_politics` | SS | 21 | 193 |
| `high_school_macroeconomics` | SS | 43 | 390 |
| `high_school_mathematics` | STEM | 29 | 270 |
| `high_school_microeconomics` | SS | 26 | 238 |
| `high_school_physics` | STEM | 17 | 151 |
| `high_school_psychology` | SS | 60 | 545 |
| `high_school_statistics` | STEM | 23 | 216 |
| `high_school_us_history` | Hum. | 22 | 204 |
| `high_school_world_history` | Hum. | 26 | 237 |
| `human_aging` | Other | 23 | 223 |
| `human_sexuality` | SS | 12 | 131 |
| `international_law` | Hum. | 13 | 121 |
| `jurisprudence` | Hum. | 11 | 108 |
| `logical_fallacies` | Hum. | 18 | 163 |
| `machine_learning` | STEM | 11 | 112 |
| `management` | Other | 11 | 103 |
| `marketing` | Other | 25 | 234 |
| `medical_genetics` | Other | 11 | 100 |
| `miscellaneous` | Other | 86 | 783 |
| `moral_disputes` | Hum. | 38 | 346 |
| `moral_scenarios` | Hum. | 100 | 895 |
| `nutrition` | Other | 33 | 306 |
| `philosophy` | Hum. | 34 | 311 |
| `prehistory` | Hum. | 35 | 324 |
| `professional_accounting` | Other | 31 | 282 |
| `professional_law` | Hum. | 170 | 1,534 |
| `professional_medicine` | Other | 31 | 272 |
| `professional_psychology` | SS | 69 | 612 |
| `public_relations` | SS | 12 | 110 |
| `security_studies` | SS | 27 | 245 |
| `sociology` | SS | 22 | 201 |
| `us_foreign_policy` | SS | 11 | 100 |
| `virology` | Other | 18 | 166 |
| `world_religions` | Hum. | 19 | 171 |

The resulting code-based group totals are:

| Released code group | Subjects | Test questions |
|---|---:|---:|
| STEM | 18 | 3,018 |
| Humanities | 13 | 4,705 |
| Social Sciences | 12 | 3,077 |
| Other | 14 | 3,242 |
| Total | 57 | 14,042 |

**Taxonomy qualification:** paper Table 2 calls Anatomy STEM, whereas the inspected code assigns it to the `health` subcategory, which maps to Other. Do not silently use one taxonomy to reconstruct category numbers reported under another. Recomputing original category scores would require the original predictions and the exact mapping used for that run.

### Model settings in the original study

Section 4.1 gives the following model labels and sizes:

| Model / paper label | Parameters as stated by the paper | Evaluation / adaptation |
|---|---:|---|
| GPT-3 Small / Ada | 2.7 billion | Frozen zero-/few-shot API model |
| GPT-3 Medium / Babbage | 6.7 billion | Same protocol |
| GPT-3 Large / Curie | 13 billion | Same protocol |
| GPT-3 X-Large / Davinci | 175 billion | Same protocol |
| UnifiedQA, largest | 11 billion | Transfer from prior QA fine-tuning, without further MMLU tuning |
| UnifiedQA, smaller example | 3 billion | Transfer result discussed in Appendix A.1 |
| UnifiedQA, smallest | 60 million | Transfer result discussed in Section 4.2 and Appendix A.1 |
| RoBERTa-base | 125 million | Supervised QA baseline, Appendix A.1 |
| ALBERT-xxlarge | 223 million | Supervised QA baseline, Appendix A.1 |
| GPT-2 | 1,558 million | Supervised QA baseline, Appendix A.1 |

The API model-size attributions above are the paper's historical descriptions. They should not be used to identify a current model from an old engine string or silently remapped to a different API generation.

### No new backbone-training recipe

MMLU itself defines an evaluation dataset and protocol. It does not introduce a new transformer architecture, optimizer, pretraining loss, or pretraining corpus.

For the main GPT-3 experiment, the five examples update the prompt, not the model parameters. For UnifiedQA, the model has already been fine-tuned on other question-answering datasets before this transfer evaluation.

Appendix A.1's smaller supervised baselines are trained to predict one of four labels using UnifiedQA multiple-choice training questions and MMLU development-plus-validation data. A generic classification objective would be

$$
\mathcal L_{\mathrm{sup}}
=
-\frac1M\sum_{j=1}^M
\log P_\theta(y_j\mid q_j,o_{j,A},o_{j,B},o_{j,C},o_{j,D}),
$$

where $M$ is the number of training examples. This equation describes the supervised label-prediction task; it is not a claim that the paper provides a new loss or a complete optimizer specification.

The checked paper and repository do not supply a full learning-rate/epoch/seed/compute recipe sufficient to reproduce every smaller-model fine-tuning result. No such numbers are invented here.

### Human reference values

Section 3 reports **34.5%** accuracy from unspecialized Amazon Mechanical Turk participants. This is not an expert-human ceiling.

The paper estimates **approximately 89.8% expert-level accuracy** by combining high-percentile performance on source examinations and educated estimates where comparable information is unavailable. It is not a measured result from one expert panel answering the entire released MMLU test under the same prompting conditions as a model.

The source gives roughly **87%** at the **95th percentile** for real US medical licensing examinees as one ingredient in that estimate. This should not be converted into a direct measured MMLU Professional Medicine human score.

### A reproducible evaluation record should include

1. Data archive/revision, split sizes, and any exclusions or corrections.
2. Subject mapping and micro, macro, or other aggregation rule.
3. Frozen model identifier and evaluation date, not just a reusable API alias.
4. Exact header, whitespace, option labels, answer cue, and chat template if any.
5. Demonstration order and actual per-question number of retained examples.
6. Tokenizer, context budget, and treatment of an oversized zero-shot query.
7. Label-token versus option-string scoring, including multi-token labels.
8. Handling of missing candidate scores, failed requests, and invalid outputs.
9. Whether explanations, retrieval, tools, fine-tuning, or answer voting are allowed.
10. Confidence normalization, calibration formula, and binning implementation.

This recap checked the source paper, pinned evaluator, archive structures/counts, and numerical protocol fixtures. It did **not** call a paid model API, download pretrained model weights, or claim to reproduce the original model accuracies.

## Results

### Original aggregate accuracies

All entries below are percentages from **Table 1** of v3. They are historical results under the paper's mixed evaluation settings, not a controlled comparison of parameter count alone.

| Model | Humanities | Social Science | STEM | Other | Overall |
|---|---:|---:|---:|---:|---:|
| Random baseline | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 |
| RoBERTa | 27.9 | 28.8 | 27.0 | 27.7 | 27.9 |
| ALBERT | 27.2 | 25.7 | 27.7 | 27.9 | 27.1 |
| GPT-2 | 32.8 | 33.3 | 30.2 | 33.1 | 32.4 |
| UnifiedQA | 45.6 | 56.6 | 40.2 | 54.6 | 48.9 |
| GPT-3 Small, few-shot | 24.4 | 30.9 | 26.0 | 24.1 | 25.9 |
| GPT-3 Medium, few-shot | 26.1 | 21.6 | 25.6 | 25.5 | 24.9 |
| GPT-3 Large, few-shot | 27.1 | 25.6 | 24.3 | 26.5 | 26.0 |
| GPT-3 X-Large, few-shot | 40.8 | 50.4 | 36.7 | 48.8 | 43.9 |

Source: Table 1, Sections 4.1-4.2; supervised-baseline details in Appendix A.1. The source labels the table "average weighted accuracy"; the inspected evaluation code explicitly implements pooled question weighting.

The largest GPT-3 model is **18.9 percentage points above random** and UnifiedQA is **5.0 points above that GPT-3 result**, by subtraction of the table values. Those are derived differences, not separate benchmark runs.

The smaller GPT-3 results are close to chance, including one slightly below 25%. A tiny below-chance difference is not evidence that a model has systematically negative knowledge; sampling variation and protocol effects must be considered.

### Scaling helps, but size is not the only changing factor

The paper emphasizes a large jump between its smaller GPT-3 variants and the 175-billion-parameter model. It contrasts that pattern with smoother progress on earlier linguistic and commonsense tests (Figure 1b).

UnifiedQA's **11-billion-parameter** model nevertheless reaches **48.9%**, while its **60-million-parameter** variant reaches approximately **29.3%** (Section 4.2). Appendix A.1 additionally reports **43.7%** for **3-billion-parameter** UnifiedQA.

The comparison suggests that pretraining and prior QA adaptation matter alongside scale. It does not isolate a causal effect of fine-tuning, because architecture, data, training, and output interfaces differ.

The near-chance smaller GPT-3 scores also do not establish a universal "emergent ability" threshold. Four historical model sizes, one prompt family, and one metric are not a complete scaling-law analysis.

### More demonstrations improve the original GPT-3 result modestly

Section 4.2 reports approximately **37.7% zero-shot** accuracy for the largest GPT-3 variant, compared with **43.9% few-shot** in Table 1. The difference is approximately **6.2 percentage points**, calculated from those values.

Figure 10 shows increasing accuracy as the number of supplied examples rises from zero to five. It does not establish that adding arbitrary demonstrations always helps, or that more than five would continue the same trend.

![Original Figure 10: GPT-3 accuracy as demonstration count increases from zero to five](_assets/benchmark_2020_mmlu-multitask-understanding/demonstrations-versus-accuracy.svg)

*Original Figure 10. The curve increases across the tested demonstration counts. The paper describes zero-shot performance as only somewhat below five-shot performance; this figure should not be read as a general in-context-learning scaling law.*

### Capabilities are highly uneven across subjects

![Original Figure 6: per-subject GPT-3 and UnifiedQA accuracy across all 57 tasks](_assets/benchmark_2020_mmlu-multitask-understanding/subject-performance-profile.svg)

*Original Figure 6. Each subject has its own accuracy, with a 25% random baseline. The profile shows gaps that a single pooled score hides. The figure contains plotted rather than tabulated values; exact results below are limited to numbers explicitly stated in the paper.*

Selected results explicitly discussed in Section 4.2:

| Model / comparison | Accuracy or observation | Source |
|---|---|---|
| GPT-3, US Foreign Policy | **69%** | Section 4.2 |
| GPT-3, College Chemistry | **26%** | Section 4.2 |
| UnifiedQA, Marketing | **82.5%** | Section 4.2 |
| GPT-3, College Medicine | **47.4%** | Section 4.2 |
| GPT-3, College Mathematics | **35.0%** | Section 4.2 |
| GPT-3, Elementary Mathematics | **29.9%** | Section 4.2 |
| GPT-3's ten lowest-scoring tasks | **Nine** emphasize STEM mathematics/calculation | Section 4.2 |

The authors interpret the poor calculation-heavy scores as evidence that declarative knowledge can exceed procedural skill. Knowing the name or statement of a rule does not guarantee applying it correctly.

The college-versus-elementary comparison also shows that school-level labels are not a universal model difficulty ordering. The model's strengths need not follow a human curriculum.

The paper identifies Moral Scenarios and Professional Law as additional weak areas, but that does not make their scores a complete measure of moral alignment or lawful real-world behavior.

### Confidence does not reliably track correctness

![Original Figure 8: subject-level zero-shot confidence versus accuracy](_assets/benchmark_2020_mmlu-multitask-understanding/zero-shot-calibration.svg)

*Original Figure 8. Each point summarizes a subject's average confidence and accuracy. Off-diagonal points show that confidence can substantially overstate or understate subject-level performance. This plot does not replace question-level reliability analysis.*

The paper reports:

| Measurement | Original result | Source |
|---|---|---|
| Largest subject-level confidence/accuracy gap, zero-shot | Up to **24 percentage points** | Figure 8; Section 4.2 |
| Elementary Mathematics zero-shot RMS calibration error | **19.4%** | Section 4.2; retain the metric-reproduction caveat above |
| Largest subject-level gap, few-shot | Up to **14 percentage points** | Figure 11 |
| Subject confidence/accuracy correlation, zero-shot | **$r=0.63$** | Figure 11 caption |
| Same correlation, few-shot | **$r=0.81$** | Figure 11 caption |
| Illustrative high-confidence error | A wrong answer at **97.5% confidence** | Appendix A.2 |

Few-shot prompting improves the relationship but does not make the models perfectly calibrated.

Appendix A.2 notes that some high-confidence errors answer a subtly different question. This motivates checking precise task conditions rather than treating fluent, confident output as evidence of correct comprehension.

### Additional diagnostic findings

- **Input format matters.** Removing UnifiedQA's end marker reduces performance by several percentage points (Appendix A.3). The paper does not give a single exact decrement to reuse for other models.
- **Length is not a universal difficulty proxy.** Appendix B.1 reports a slightly positive relation between question length and true-label confidence for questions longer than **280 characters** (Figure 12). This is a descriptive finding for the tested model, not proof that verbosity helps.
- **The contamination diagnostic is indirect.** Figure 13's negative subject-level log-probability/accuracy correlations do not prove absence of exact pretraining exposure.

## Limitations & follow-ups

### This is an exam score, not a complete measure of understanding

MMLU combines knowledge retrieval, reasoning, familiarity with exam conventions, tokenization, and answer-selection behavior. A correct four-way choice does not reveal which mechanism produced it.

There are no required explanations, interactive follow-up questions, uncertainty-aware abstentions, or long-horizon tasks. A high score is not a professional qualification or a guarantee of competent autonomous action.

### English, text-only, source-exam coverage

The benchmark reflects the subjects and questions collected from its source material, including substantial US examination content. It is not a balanced measure of every language, culture, skill, or form of intelligence.

The text-only format excludes visual, auditory, and physical knowledge. The original paper explicitly discusses the need for multimodal evaluations as models broaden.

### Human comparisons are approximate

The expert reference is an estimate assembled from source-exam information and judgments, not a directly matched full-test human study. The unspecialized crowd score describes a different population.

Neither should be treated as an exact universal boundary between "human" and "superhuman" capability.

### Dataset version and aggregation can change the number

The source paper and inspected archive do not have identical split counts. Taxonomy mappings can differ, and pooled accuracy gives large subjects greater influence.

One cannot assume that two reported MMLU percentages are comparable without checking revision, exclusions, scoring, demonstrations, context policy, and aggregation.

The official repository's later leaderboard is not the original paper's result table. In particular, later fine-tuned GPT-3, FLAN, Gopher, or Chinchilla rows must not be presented as if they were measured in this 2020/2021 study.

### Calibration reproduction needs more than a metric name

Choice normalization discards the original probability mass on non-answer tokens. Subject-level mean confidence is not the same as instance-level reliability.

The pinned RMS helper's weighting and binary conversion add further implementation-specific differences. Report formulas and probability inputs, and distinguish a new implementation from reproduction of the paper's historical values.

### Contamination becomes more serious after publication

Knowledge about a topic in pretraining is intended. Exposure to the exact held-out question and answer is a different issue.

The original compression diagnostic is suggestive but cannot rule exact exposure out. Later pretraining corpora can include the benchmark itself, evaluation scripts, answer keys, or discussions, making a public static test increasingly difficult to interpret as unseen transfer.

### Errors and ambiguity can limit score validity

A format-valid row can still have an ambiguous question, an incorrect gold label, multiple defensible choices, or source-specific assumptions.

Later work, **[Are We Done with MMLU?](https://arxiv.org/abs/2406.04127)**, audits these issues and introduces MMLU-Redux. This is subsequent evidence, not an error audit performed by the original paper or by the structural CSV checks in this recap.

### Broader successors change the test rather than merely renaming it

**[MMLU-Pro](https://arxiv.org/abs/2406.01574)** develops a more challenging, reasoning-oriented successor with more answer choices and dataset refinement. Its scores should not be substituted into the original four-option benchmark or interpreted using the same random baseline.

An evaluation involving chain-of-thought, tools, retrieval, or repeated sampling is likewise a distinct protocol even when it uses MMLU questions.

### Related local recaps

- **[MTEB](benchmark_2022_mteb.md)** evaluates text embeddings across many task types. It shares the motivation of broad coverage but uses task-specific embedding metrics, not MMLU's four-way answer accuracy.
- **[MMTEB](benchmark_2025_mmteb.md)** extends broad embedding evaluation across languages and tasks. It highlights coverage limitations that an English multiple-choice exam suite does not address.
- **[The linear representation hypothesis](representation_2023_linear-hypothesis-geometry.md)** studies how selected concepts can be measured and intervened on internally. A model's benchmark accuracy is not a measurement of whether all its internal representations satisfy that hypothesis.

## Links

- **arXiv:** [abs, v3](https://arxiv.org/abs/2009.03300v3); [HTML, v3](https://arxiv.org/html/2009.03300v3); [PDF, v3](https://arxiv.org/pdf/2009.03300v3).
- **Code:** [official repository](https://github.com/hendrycks/test); [inspected snapshot](https://github.com/hendrycks/test/tree/4450500f923c49f1fb1dd3d99108a0bd9717b660).
- **Evaluation details:** [GPT-3 evaluator](https://github.com/hendrycks/test/blob/4450500f923c49f1fb1dd3d99108a0bd9717b660/evaluate.py); [context crop helper](https://github.com/hendrycks/test/blob/4450500f923c49f1fb1dd3d99108a0bd9717b660/crop.py); [subject categories](https://github.com/hendrycks/test/blob/4450500f923c49f1fb1dd3d99108a0bd9717b660/categories.py); [calibration driver](https://github.com/hendrycks/test/blob/4450500f923c49f1fb1dd3d99108a0bd9717b660/test_calibration.py); [calibration helper](https://github.com/hendrycks/test/blob/4450500f923c49f1fb1dd3d99108a0bd9717b660/calib_tools.py).
- **Data:** [official archive linked by the authors](https://people.eecs.berkeley.edu/~hendrycks/data.tar); the inspected archive checksum and actual counts are recorded above.
- **Hugging Face:** third-party and later dataset mirrors exist, but this recap's counts were obtained from the author-linked archive rather than assumed from a mirror.
- **Project page:** the [author repository and README](https://github.com/hendrycks/test).
- **Blog posts:** no separate author blog verified.
- **Talks / videos:** no separate author recording verified.
- **OpenReview / venue page:** [ICLR 2021 record](https://openreview.net/forum?id=d7KBjmI3GmQ). The page presented a browser-verification gate during this review; venue metadata was also confirmed by the paper and arXiv record.
- **Papers-with-Code:** no separate record verified; use the author implementation.
- **Related / successor papers:** [MMLU-Pro](https://arxiv.org/abs/2406.01574); [Are We Done with MMLU? / MMLU-Redux](https://arxiv.org/abs/2406.04127); [MTEB recap](benchmark_2022_mteb.md); [MMTEB recap](benchmark_2025_mmteb.md).

**BibTeX:**

```bibtex
@inproceedings{hendrycks2021measuring,
  title = {Measuring Massive Multitask Language Understanding},
  author = {Hendrycks, Dan and Burns, Collin and Basart, Steven
            and Zou, Andy and Mazeika, Mantas and Song, Dawn
            and Steinhardt, Jacob},
  booktitle = {International Conference on Learning Representations},
  year = {2021},
  url = {https://openreview.net/forum?id=d7KBjmI3GmQ},
  eprint = {2009.03300},
  archivePrefix = {arXiv}
}
```
