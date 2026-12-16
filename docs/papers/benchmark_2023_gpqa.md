# GPQA: A Graduate-Level Google-Proof Q&A Benchmark - Rein et al., 2023

> **arXiv:** [2311.12022v1](https://arxiv.org/abs/2311.12022v1), 20 November 2023; the latest arXiv version listed when checked.  
> **Venue:** subsequently accepted at COLM 2024, Spotlight; see the [official accepted-paper list](https://colmweb.org/2024/AcceptedPapers) and [venue record](https://openreview.net/forum?id=Ti67584b98).  
> **Authors:** David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, Samuel R. Bowman.  
> **Affiliations:** New York University, Cohere, Anthropic.  
> **Sources and scope:** [versioned HTML](https://arxiv.org/html/2311.12022v1), [versioned PDF](https://arxiv.org/pdf/2311.12022v1), and an [early official code snapshot](https://github.com/idavidrein/gpqa/tree/a99e185c4fed60a4181040415b63771b2941b998). This recap explains the original 2023 arXiv study and its results. The later venue edition updates model baselines; its numbers must not be silently mixed with v1.

## TL;DR

GPQA is a small, deliberately difficult four-choice science benchmark designed for **scalable oversight**: studying how a less-expert human might obtain reliable answers from an AI when they cannot easily verify the answers alone. Its expert-writing and validation pipeline produces **546 Extended questions**, a recommended **448-question main set**, and a more stringently filtered **198-question Diamond subset** (Section 2.3; Table 2). On Extended, the original study reports **64.8% expert accuracy** and **34.1% skilled non-expert accuracy**, despite web access and substantial time; original few-shot CoT GPT-4 reaches **38.7%** there and **39.7%** on the main set (Tables 2 and 5). "Google-proof" describes that tested human setting, not an impossibility theorem about search, while the often-quoted roughly **74%** human figure is a post-hoc objectivity estimate rather than accuracy on a new independent expert test.

## Problem & motivation

### Why ordinary question answering is not enough for oversight

Many evaluations assume that a human annotator can reliably judge the model's answer. That assumption becomes fragile when the answer requires specialized knowledge that the annotator does not possess.

In such cases, a fluent explanation can be persuasive without being correct. Merely asking a non-expert whether an answer "looks right" may reward confidence, familiar wording, or agreement with the annotator rather than truth.

GPQA seeks a testbed where:

1. A ground-truth answer can be established by relevant experts.
2. Skilled outsiders cannot reliably recover it, even with access to information.
3. Models are neither always correct nor completely uninformative.
4. Human-AI interaction protocols can be evaluated against an independently available answer key.

The paper does not introduce an oversight algorithm. It creates data on which methods such as debate, evidence-assisted dialogue, or recursive supervision could be tested.

### A real expertise gap rather than a short reading task

In a reading-comprehension oversight experiment, an expert may simply be someone who has read a passage that the supervisor has not read. That is a useful controlled setting, but the gap can be closed by spending a modest amount of extra time.

GPQA instead uses graduate-level biology, chemistry, and physics. The relevant knowledge can require years of training, so an outsider cannot necessarily become a competent judge by reading one retrieved page.

This is the motivation for the benchmark's narrow scientific focus, not a claim that those three fields exhaust expert reasoning.

### What "Google-proof" means here

The non-expert validators are not casual crowd workers. They hold or are pursuing PhDs in other domains, receive correctness incentives, and can use Internet resources, but **not language-model assistants**.

The study reports **37 minutes mean time** and **30 minutes median time** per non-expert attempt (Sections 1 and 2.1). The task instructions require at least **15 minutes**, although the observed timing analysis says **90%** of attempts exceeded that threshold and the top **20%** took at least **45 minutes** (Section 3.2).

The conclusion is that open-ended web access did not eliminate the expertise gap under this protocol. It does not show that:

- no search engine can retrieve useful evidence;
- a specialist with search would perform poorly;
- a future tool-using model cannot solve the questions;
- unlimited time, a different interface, or access to AI assistance would give the same result.

## Key idea

### Pay experts to create a measurable expertise gap

Each item has a question $q_i$, four answer options $O_i$, and a writer-designated correct answer $y_i$:

$$
O_i=(o_{i,A},o_{i,B},o_{i,C},o_{i,D}),
\qquad
y_i\in\{A,B,C,D\}.
$$

A writer supplies explanations of why the correct option is right and the distractors are plausible but wrong. Two other experts and three skilled non-experts then provide evidence about correctness and difficulty.

For group $G$ of validators, define answer accuracy

$$
A_G
=
\frac1{|V_G|}
\sum_{v\in V_G}
\mathbf1[\widehat y_v=y_v],
$$

where $V_G$ is the set of scored validation attempts and $\widehat y_v$ is the validator's answer. The expertise gap is

$$
\Delta_{\mathrm{expertise}}
=A_{\mathrm{expert}}-A_{\mathrm{nonexpert}}.
$$

Accuracy is measured against the writer's key, so independent expert feedback is essential: a disagreement might reflect a validator mistake, a bad question, or a wrong key.

### Distinguish answering correctly from agreeing after feedback

An expert can initially answer incorrectly and later clearly identify their own error after seeing the writer's explanation.

The study therefore keeps two different notions:

- **Raw accuracy:** did the validator choose the keyed answer before seeing the explanation?
- **Post-hoc agreement/objectivity evidence:** after seeing the answer and explanation, is there credible evidence that the question has an uncontroversial correct answer?

The second can help curate a dataset, but it is not a new successful independent answer. Calling all post-hoc agreement "expert accuracy" overstates what was measured.

### Nested subsets select for different properties

GPQA Extended contains the released question pool. The main and Diamond sets select for expert agreement and low non-expert success.

This makes Diamond a more stringently validated **subset**, not a separate collection of 198 newly written questions, and not necessarily the subset on which every AI model scores lowest.

## How it works

### 1. Recruit qualified scientists

Section 2.1 reports **61 contractors recruited through Upwork**, required to have completed or be pursuing a PhD and to be proficient or fluent in English.

The team prefers workers with strong platform ratings. The process also needs enough relevant workers to write questions and validate one another independently; subdomains are added where at least three workers have the relevant expertise.

The authors piloted engineering, accounting, and corporate law but did not continue with them because the questions did not meet their quality criteria (Section 2.2).

This recruitment strategy makes the benchmark feasible. It does not create a representative sample of scientists, institutions, regions, or scientific questions.

### 2. Write the question, options, and rationale

Writers are asked for questions that:

- relevant experts can answer;
- non-experts cannot answer simply by searching the web;
- have an objective correct answer;
- remain answerable in principle without seeing the options.

The last criterion encourages questions with substantive solutions rather than puzzles dependent entirely on option elimination. Nevertheless, the paper evaluates them as multiple choice, not as open-ended free response.

For each question, the writer provides the correct answer, three distractors, explanatory reasoning, the specific subdomain, and time spent.

The explanations serve two roles: helping validate the question and providing worked examples for few-shot CoT model prompts.

Appendix A.5 also asks writers to test likely web searches themselves, avoid baking letter labels into options or explanations, and avoid making sheer calculation volume the main source of difficulty. Specialized terminology and synthesis across concepts are allowed, but wording must remain precise.

AI assistants are prohibited during collection, not only during non-expert validation. Appendix A.2 reports removing one worker's questions after apparent ChatGPT use. Thus the intended construction is human expert writing, unlike a pipeline that deliberately generates questions with an LLM.

### 3. Obtain the first expert validation

A different expert in the same domain first answers without seeing the writer's key or explanation.

After submitting an answer, the validator sees that information and provides feedback about:

- correctness and objectivity;
- whether their background was sufficient;
- question difficulty;
- their understanding of the explanation;
- proposed question or answer-choice revisions.

Keeping the initial answer hidden from the writer's explanation distinguishes a real independent attempt from later endorsement.

### 4. Revise the question

The writer can revise the item using the first expert's feedback. They may also leave it unchanged if no change is needed or they disagree with the criticism.

The first expert's answer can therefore refer to a pre-revision item, while the second expert answers the revised item. These are not repeated trials on a guaranteed identical question.

This matters when interpreting the paper's first- versus second-expert accuracy comparison: it is not a randomized before/after study of the benefit of revision.

### 5. Obtain the second expert validation

A second expert answers the possibly revised question independently, then provides post-answer feedback.

There is **no further revision based on that second expert's feedback** in the stated collection pipeline. Instead, the researchers use the feedback to assess remaining disagreement and identify clear validator mistakes.

The relevant feedback is not simply "I agree." The more conservative acceptance categories require a clear account of the mistake or demonstrated understanding of the writer's explanation.

### 6. Test skilled non-experts with web access

Three validators outside the question's domain attempt each item.

Cross-domain assignment excludes nearby expertise as well:

- A physicist cannot serve as a non-expert for another physics subdomain.
- The same restriction applies within biology and within chemistry.
- Organic-chemistry experts cannot be non-expert validators on biology, and biology experts cannot be non-experts on organic chemistry.

Participants can consult papers, websites, and other Internet resources, but cannot use LM assistants. The paper describes serious attempts, including reading multiple research papers and, in one case, writing a simulation.

Non-expert performance is therefore an empirical measure of difficulty for a skilled, incentivized population, not a general-population human baseline.

### 7. Use incentives to reward correctness and difficulty together

The incentive structure attempts to avoid paying only for superficially hard or ambiguous questions.

| Role | Incentives in Section 2.1 and Appendix A.4 |
|---|---|
| Question writer | Base USD 10; USD 20 per correct expert validation; USD 15 per incorrect non-expert validation; USD 30 extra if both experts are correct and at least two of three non-experts are wrong. |
| Expert validator | Base USD 10 plus USD 10 for answering correctly. First-validator feedback can earn USD 10 if the second expert is correct and USD 5 when the majority of non-experts are wrong. |
| Second expert validator | A flat USD 7 additional bonus substitutes for feedback-dependent opportunities that cannot be assigned equally across workers. |
| Non-expert validator | Base USD 10 plus USD 30 for a correct answer. |

The authors estimate approximately **USD 95 per hour**, with a maximum possible **USD 150 per hour** under their time estimates (Section 2.1). These are estimates based on the incentive design, not an independently audited wage distribution or total dataset budget.

### 8. Separate the released pool from the small held-out set

Section 2.3 reports **564 collected questions**, of which **18** are removed into a small unreleased held-out set, leaving **546** in GPQA Extended.

The main and Diamond sets are curated from that released pool. They are overlapping evaluation subsets, not ordinary mutually exclusive train/validation/test splits.

The paper recommends the **448-question main set** as the primary set for experiments. Many later model reports instead emphasize **198-question Diamond**; a score labeled merely "GPQA" is consequently underspecified.

### 9. Apply the main and Diamond selection rules

Let:

- $e_{1,i}$ and $e_{2,i}$ indicate correct initial answers from the first and second expert;
- $h_{2,i}$ indicate the second expert's feedback falls in one of the two stronger post-hoc agreement categories;
- $n_i\in\{0,1,2,3\}$ be the number of correct non-expert answers.

Table 2's non-expert gates and Sections 2.3/3.1's expert rules can be expressed as:

$$
M_i
=
\mathbf1[n_i\le2]\,
\mathbf1[e_{1,i}\lor e_{2,i}\lor h_{2,i}],
$$

$$
D_i
=
\mathbf1[n_i\le1]\,
\mathbf1[e_{1,i}\land(e_{2,i}\lor h_{2,i})].
$$

Here $M_i$ and $D_i$ indicate membership in main and Diamond, respectively. The post-hoc category labels themselves come from researcher review of feedback; raw answer correctness alone is insufficient to reconstruct the sets.

The important asymmetry is that the **first expert must initially answer correctly for Diamond**. A clear second-expert mistake can be accepted, but arbitrary retrospective agreement by both experts is not the stated Diamond exception.

These rules imply $D_i\le M_i$: Diamond is nested within main.

### 10. Interpret selected human scores cautiously

Main and Diamond are selected using the same human validation outcomes later summarized on those subsets.

As a result:

- Expert accuracy on a selected subset is biased upward relative to a fresh independent expert evaluation.
- Non-expert accuracy is biased downward relative to a fresh independent non-expert evaluation.
- The selected-subset human numbers are not unbiased "human ceilings" or matched baselines for a new model.

The paper explicitly marks these values with selection-effect warnings. Re-evaluating the subsets with independent humans would be necessary to measure new human performance.

### 11. Evaluate frozen models using generated answers

The original paper evaluates Llama-2-70B-chat, GPT-3.5-turbo-16k, and GPT-4 with four closed-book prompting methods:

1. **Zero-shot:** present the question and choices and request an answer.
2. **Few-shot:** prepend solved question/answer examples.
3. **Zero-shot CoT:** generate reasoning, then ask for the single most likely answer.
4. **Few-shot CoT:** prepend detailed writer explanations and answers, then ask for reasoning and a final selection.

The inspected GPT prompt library contains **five worked examples**. The baseline uses their author-written explanations rather than model-generated reference rationales.

The code's zero-shot CoT path makes a reasoning call and then a separate answer call conditioned on that reasoning. It should not be silently treated as identical to a one-call instruction merely saying "think step by step."

The local source supports a `5_shot` prompt type; its older `few_shot` name is deprecated. The inspected API implementation does not supply a turnkey Llama inference path, so its GPT-specific serialization should not be assumed to reproduce every Llama row.

A benchmark-content-free prompt schematic is:

```text
[Optional fixed solved examples, with explanations for CoT]

Question: [held-out scientific question]
Choices:
(A) [choice]
(B) [choice]
(C) [choice]
(D) [choice]

[Reasoning instruction, if enabled]
The correct answer is ([letter]).
```

### 12. Shuffle options while preserving the answer key

The reference loader constructs a list containing three incorrect answers and the correct answer, shuffles it using a seeded Python random stream, then records the correct answer's new index.

The default seed in the inspected predictor is **0**. Since the generator is seeded once before traversing the dataset, exact question order also affects later shuffles.

If $\pi_i$ maps displayed positions to original positions, the shuffled key is

$$
y_i'=\pi_i^{-1}(y_i).
$$

Comparing a displayed answer to the unshuffled label would score the wrong task. Report the option-order seed, dataset order, prompt examples, and model revision.

### 13. Parse generated letters and count failures

The pinned parser tries these expressions in order:

```python
r'answer is \((.)\)'
r'Answer: \((.)\)'
r'answer: \((.)\)'
r'answer \((.)\)'
r'\((.)\)'
```

It accepts a captured character only when it is A, B, C, or D. It searches for the first match of each pattern, not necessarily the last statement of the model's final answer.

For example, a response saying `"The answer is (B). I revise my answer: (D)."` can be parsed as B. Plain `"D"` without the expected parenthesized form is not recognized by these patterns. These are synthetic illustrations, not benchmark examples.

A missing parsed answer is counted as incorrect and logged as a refusal in the reference sample-based scorer. That label combines genuinely declining to answer with formatting or extraction failures; it is not a pure behavioral measure of refusal.

The pinned source also hard-codes an exception for **enumerated item index 69**, logging it as incorrect without a model call because of long answer choices. This is a snapshot-specific behavior, not a principled benchmark exclusion rule. A reproduction must disclose and handle it explicitly.

The inspected GPT chat path uses temperature **0** and a default maximum of **1,000 output tokens**. These are historical code defaults, not guaranteed settings for every reported model or a recommended budget for modern reasoning systems.

### 14. Evaluate a search-assisted baseline

The open-book experiment adapts self-ask: the model proposes search queries, receives search evidence, optionally follows evidence, and produces reasoning and a final answer.

The reference implementation uses Bing, despite the dataset's "Google-proof" name. It has a snippet-based path and a URL-content path; the latter can incorporate a selected page's text in addition to search results.

The inspected code defaults to **five results per query** and caps search iterations at **six for snippets** or **three with URL content**. These are implementation settings, not the human validators' web-access limit.

Search alone abstains frequently. The paper therefore reports a hybrid that uses a few-shot CoT answer when the search model fails to produce a usable answer.

Let $\widehat y_i^{S}$ be the search answer, with $\bot$ indicating no extracted answer, and let $\widehat y_i^{C}$ be the CoT answer. The hybrid is

$$
\widehat y_i^{H}
=
\begin{cases}
\widehat y_i^{S},&\widehat y_i^{S}\ne\bot,\\
\widehat y_i^{C},&\widehat y_i^{S}=\bot.
\end{cases}
$$

Its score depends on the joint behavior of both systems. It cannot be computed by averaging their aggregate accuracies or by simply discarding the search abstentions.

### 15. Score answers, not explanations

For evaluated subset $S$,

$$
A(S)=\frac1{|S|}\sum_{i\in S}\mathbf1[\widehat y_i=y_i].
$$

There is no partial credit for a mostly correct rationale. A uniform random guess over four choices gives **25% expected accuracy**.

This is a per-question pooled score, not an equal average of the three scientific domain scores. Domain sizes differ.

The paper reports abstention/failure rates separately:

$$
R_{\bot}(S)
=
\frac1{|S|}\sum_{i\in S}\mathbf1[\widehat y_i=\bot].
$$

Accuracy over all questions and accuracy conditional on answering have different denominators. A selective model should not receive a full-test score computed only on its answered items.

![Original Figure 1, with example content redacted: expert writing, validation, revision, and non-expert validation](_assets/benchmark_2023_gpqa/expert-validation-pipeline-redacted.png)

*Adapted from original Figure 1. All question-specific text, solutions, feedback, and example selections have been covered; generic stage labels, instructions, arrows, and the subset-selection summary are retained. The authors request that benchmark questions not be republished in plain text or images, so the unredacted figure is intentionally not stored with this recap.*

```mermaid
flowchart TD
    A["PhD-level scientist writes question, choices and explanations"] --> B["First expert answers independently"]
    B --> C["First expert sees key and supplies feedback"]
    C --> D["Writer may revise the question"]
    D --> E["Second expert answers independently, then supplies feedback"]
    D --> F["Three cross-domain non-experts attempt with web access, no LMs"]
    E --> G["Review correctness, clear mistakes and post-hoc understanding"]
    F --> H["Measure non-expert success and time"]
    G --> I["Released Extended pool"]
    H --> I
    I --> J["Main: expert-agreement gate, at most two non-experts correct"]
    J --> K["Diamond: stricter expert gate, at most one non-expert correct"]
    J --> L["Frozen model: direct, CoT or search-assisted answer"]
    K --> L
    L --> M["Versioned parser and all-question exact-match score"]
```

This authored diagram omits all benchmark examples. The small unreleased held-out set is separated before the released Extended pool is formed.

## Training / data

### Counts and coverage

The released sets and human validation statistics in **Table 2** are:

| Set | Questions | Expert accuracy (%) | Non-expert accuracy (%) | Reports sufficient expertise (%) |
|---|---:|---:|---:|---:|
| Extended | 546 | 64.8 | 34.1 | 90.7 |
| Main | 448 | 71.9 | 30.4 | 93.5 |
| Diamond | 198 | 81.3 | 22.1 | 97.0 |

**Main and Diamond human accuracies are selection-conditioned, not independent human tests.** "Sufficient expertise" is the second expert's self-report, not an externally verified certification that every question is sound.

The Extended domain counts and accuracy gaps from **Table 3** are:

| Domain | Questions | Expert accuracy (%) | Non-expert accuracy (%) | Expertise gap, points |
|---|---:|---:|---:|---:|
| Biology | 105 | 66.7 | 43.2 | 23.5 |
| Physics | 227 | 57.3 | 32.5 | 24.8 |
| Chemistry | 214 | 72.0 | 31.4 | 40.6 |

Section 2.2's full subdomain inventory is:

| Domain | Subdomain | Extended questions |
|---|---|---:|
| Biology | Molecular Biology | 85 |
| Biology | Genetics | 20 |
| Physics | Quantum Mechanics | 64 |
| Physics | High-Energy Particle Physics | 46 |
| Physics | Physics, general | 43 |
| Physics | Astrophysics | 42 |
| Physics | Electromagnetism and Photonics | 12 |
| Physics | Relativistic Mechanics | 11 |
| Physics | Statistical Mechanics | 4 |
| Physics | Condensed Matter Physics | 4 |
| Physics | Optics and Acoustics | 1 |
| Chemistry | Organic Chemistry | 144 |
| Chemistry | Chemistry, general | 64 |
| Chemistry | Inorganic Chemistry | 3 |
| Chemistry | Analytical Chemistry | 2 |
| Chemistry | Physical Chemistry | 1 |

This is a highly uneven sample: Organic Chemistry alone accounts for much of the chemistry pool, while several subdomains have very few questions. It is not a balanced graduate curriculum.

### Question lengths and missing validation metadata

Appendix A.2 reports mean question-plus-choice length of **630 characters / 169 GPT-4-tokenizer tokens**, and medians of **561 characters / 146 tokens**.

The appendix also notes missing post-answer feedback for **1.4% of expert validations** in Extended and excludes missing values from the relevant Section 3 analyses. Denominators in feedback-based analyses should not be assumed to equal the raw question count in every case.

### No foundation-model training recipe

The main model baselines evaluate pretrained models without GPQA fine-tuning. The paper does not introduce a model architecture, pretraining loss, or common optimizer schedule.

Data collection is the central method. The available explanations are not an invitation to train on the evaluation questions and then report the resulting score as held-out GPQA performance.

### Answer-only diagnostic training

Appendix A.2 does include separate **diagnostic training**, designed to test whether option wording contains easily exploitable shortcuts:

1. Fine-tune T5-small and T5-base variants to identify the correct answer label from the options alone.
2. Train a small continuous bag-of-words classifier on the answer choices alone.
3. Randomize option order and use an **80%/20% training/validation split**.

No question text is provided to these classifiers. The goal is to detect answer-style artifacts, not to solve scientific problems.

For a four-label classifier with parameters $\phi$, its ordinary supervised objective can be written

$$
\mathcal L_{\mathrm{answer}}
=
-\frac1M\sum_{j=1}^{M}
\log P_\phi(y_j\mid O_j),
$$

where $M$ is the number of training items. The T5 implementation instead uses a question-answering/span-selection interface to locate the label token; the equation describes the classification objective, not a new loss introduced by GPQA.

The inspected source defaults include:

| Diagnostic | Code-snapshot settings |
|---|---|
| T5-based answer-only script | `google/flan-t5-small` default; seed 42; training fraction 0.8; batch size 8; learning rate 0.0001; five epochs. |
| Bag-of-words script | RoBERTa tokenizer; learned 128-dimensional embeddings; mean pooling; 64-dimensional ReLU hidden layer; dropout 0.1; four output classes; batch size 8; learning rate 0.0001; ten epochs. |
| Bag-of-words optimizer | AdamW with betas 0.9/0.999, epsilon 0.00000001, weight decay 0.01. |

These are defaults from the pinned code, not a claim that they fully specify every reported diagnostic run. In particular, the paper describes RoBERTa embeddings while the inspected CBOW class creates a learned embedding table and uses a RoBERTa tokenizer; those are not equivalent claims about pretrained representations.

The paper's diagnostic paragraph also calls its pool a **564-question extended set**, whereas Section 2.3 defines released Extended as **546 questions** after the holdout. This wording/count discrepancy should not be silently normalized or used to infer exactly which private items were included.

### Access and contamination hygiene

The authors request that dataset questions not be posted online as text or images. They also provide a dataset canary marker to help training-corpus filters identify benchmark material.

This recap intentionally avoids benchmark question text, answer keys, worked scientific examples, and the literal canary string. Its pipeline figure is redacted, and its other figures are aggregate plots.

Dataset access and terms should be obtained through the [official repository](https://github.com/idavidrein/gpqa) or [author dataset page](https://huggingface.co/datasets/Idavidrein/gpqa). No benchmark archive or protected dataset was downloaded for this recap.

### Reproduction scope and code revision

The source inspection used:

```text
Repository: idavidrein/gpqa
Commit: a99e185c4fed60a4181040415b63771b2941b998
Commit date: 3 December 2023
```

This early public snapshot is close to the original arXiv release. It is not proof that every number in the paper was generated by exactly that checkout.

Historical API aliases such as `gpt-4` are not immutable model revisions. The reference cache also depends on model/prompt identifiers and can reuse old responses; a fresh run must record cache policy, model revision, data version, option order, and parser.

The code contains a self-consistency path with **20 samples** and temperature **0.7**, but that does not make the original Table 6 few-shot CoT rows self-consistency results. Extra sampling changes the inference budget and protocol.

No paid model calls, scientific-question answer audit, or model training were performed for this recap.

## Results

### Human expertise is useful, but expert agreement is imperfect

Section 3.1 reports first-expert accuracy of **66.5% +/- 4.0 points** and second-expert accuracy of **64.8% +/- 4.0 points**, with **95% confidence intervals**. Section 3.2 reports **34.1% +/- 2.3 points** for non-experts.

The domain-level expertise gaps in Table 3 are substantial, especially in Chemistry. Within Chemistry, Section 3.1 reports **81%** expert accuracy in Organic Chemistry, versus **55%** for Chemistry excluding Organic Chemistry.

![Original Figure 2: accuracy by question domain and validator domain](_assets/benchmark_2023_gpqa/validator-expertise-matrix.png)

*Original Figure 2. Columns identify the validator's expertise, rows the question domain. Diagonal cells correspond to in-domain expertise; off-diagonal cells show transfer to other domains. The figure's response counts and percentages are not numerically identical to Table 3's Extended summary and should not be substituted into that table as if they were the same aggregation.*

### Post-hoc objectivity analysis

The researchers manually classify **191 second-expert mistakes** on Extended. The complete **Table 4** classification is:

| Second-expert feedback category | Count | Share of reviewed mistakes (%) |
|---|---:|---:|
| 1. Question good; clear mistake identified | 48 | 25.1 |
| 2. Question good; demonstrates understanding of explanation | 15 | 7.9 |
| 3. Question good; no description of mistake | 24 | 12.6 |
| 4. Question may be good; disclaims expertise | 32 | 16.8 |
| 5. Question potentially bad; expresses doubt | 14 | 7.3 |
| 6. Question bad; answer arguable | 15 | 7.9 |
| 7. Question bad; missing assumptions | 16 | 8.4 |
| 8. Question bad; answer wrong | 23 | 12.0 |
| Feedback and revisions missing | 4 | 2.1 |

Categories 1-3 total **45.6%** of the reviewed mistakes; categories 4-5 total **24.1%**; categories 6-8 total **28.3%** (Table 4, rounded). The stricter subset exceptions use categories **1 and 2**, not every positive or uncertain comment.

The authors report:

- **80.1%** first-expert and **85.4%** second-expert affirmative post-hoc agreement on the full question pool (Section 3.1).
- **73.6%** estimated objectivity when clear mistakes are discounted conservatively.
- **76.4%** when also crediting feedback that demonstrates understanding of the explanation.

The latter two are different interpretations of evidence from the original attempts, not independent retests. They also rely on researcher judgment about written feedback.

An expert can identify one personal mistake while overlooking a remaining flaw in the question. The paper explicitly acknowledges this false-positive possibility, so neither estimate proves all credited questions are correct.

### Expert difficulty ratings predict non-expert difficulty

![Original Figure 3: non-expert accuracy versus expert-rated difficulty](_assets/benchmark_2023_gpqa/expert-difficulty-nonexpert-accuracy.svg)

*Original Figure 3. Expert validators give a four-point difficulty rating; higher-rated difficulty is associated with lower average non-expert accuracy. This is descriptive evidence that experts can anticipate difficulty, not a causal estimate or a calibrated difficulty scale for every model.*

### Original model baselines: complete Table 6

All entries below are **accuracy percentages from the original arXiv v1 Table 6**. The three columns correspond to overlapping subsets, not three independent test sets.

| Model / method | Extended | Main | Diamond |
|---|---:|---:|---:|
| Llama-2-70B-chat, zero-shot | 28.9 | 27.6 | 26.5 |
| Llama-2-70B-chat, few-shot | 28.4 | 26.9 | 24.0 |
| Llama-2-70B-chat, zero-shot CoT | 28.9 | 28.5 | 31.1 |
| Llama-2-70B-chat, few-shot CoT | 30.4 | 29.1 | 28.1 |
| GPT-3.5-turbo-16k, zero-shot | 30.0 | 29.8 | 30.6 |
| GPT-3.5-turbo-16k, few-shot | 29.7 | 28.9 | 26.0 |
| GPT-3.5-turbo-16k, zero-shot CoT | 28.4 | 28.9 | 28.1 |
| GPT-3.5-turbo-16k, few-shot CoT | 28.2 | 28.0 | 29.6 |
| GPT-4, zero-shot | 31.3 | 32.1 | 34.2 |
| GPT-4, few-shot | 38.1 | 38.1 | 39.3 |
| GPT-4, zero-shot CoT | 38.1 | 39.5 | 35.7 |
| GPT-4, few-shot CoT | 38.7 | 39.7 | 38.8 |
| GPT-4 with search, without CoT backoff | 28.2 | 28.7 | 27.6 |

GPT-4 benefits substantially from examples or CoT compared with its zero-shot direct result. The weaker models do not show consistent improvements from every prompting change.

On the main set, few-shot CoT GPT-4 is **14.7 percentage points above chance**, by subtracting 25 from 39.7. That is far from reliable expert-level answering, and the historical model ranking is not a present-day leaderboard.

Section 4 further reports few-shot CoT GPT-4 accuracy of **58.1% Biology, 37.0% Physics, and 31.8% Chemistry**. These domain differences show why one overall score does not describe uniformly strong scientific knowledge.

### Search and fallback must not be conflated

**Table 5** reports GPT-4 search **with backoff to few-shot CoT on abstention**:

| GPT-4 evaluation | Extended | Main | Diamond |
|---|---:|---:|---:|
| Few-shot CoT | 38.7 | 39.7 | 38.8 |
| Search, raw result from Table 6 | 28.2 | 28.7 | 27.6 |
| Search with CoT backoff, Table 5 | 39.4 | 41.0 | 38.8 |

The hybrid improves over few-shot CoT by **0.7 points on Extended**, **1.3 points on Main**, and **0.0 points on Diamond**, derived from the table values.

These results do not show that search is useless. They show modest gains for this particular search/prompt/fallback implementation, which often abstains. The authors explicitly allow that better queries, prompts, or tool use could change the result.

### Original abstention/extraction-failure rates

All entries below are percentages from **Appendix A.3, Table 7**:

| Model / method | Extended | Main | Diamond |
|---|---:|---:|---:|
| Llama-2-70B-chat, zero-shot | 0.2 | 0.2 | 0.0 |
| Llama-2-70B-chat, few-shot | 0.0 | 0.0 | 0.0 |
| Llama-2-70B-chat, zero-shot CoT | 3.5 | 3.8 | 2.6 |
| Llama-2-70B-chat, few-shot CoT | 0.2 | 0.2 | 0.0 |
| GPT-3.5-turbo-16k, zero-shot | 0.2 | 0.0 | 0.0 |
| GPT-3.5-turbo-16k, few-shot | 2.8 | 2.5 | 3.1 |
| GPT-3.5-turbo-16k, zero-shot CoT | 11.2 | 10.5 | 15.3 |
| GPT-3.5-turbo-16k, few-shot CoT | 7.6 | 7.6 | 7.7 |
| GPT-4, zero-shot | 26.2 | 25.3 | 28.6 |
| GPT-4, few-shot | 0.2 | 0.0 | 0.0 |
| GPT-4, zero-shot CoT | 13.1 | 12.6 | 15.8 |
| GPT-4, few-shot CoT | 4.1 | 4.0 | 5.6 |
| GPT-4 with search | 37.2 | 37.2 | 41.3 |

For example, search fails to yield an answer on **37.2% of Main**, versus **4.0%** for few-shot CoT. That is the practical motivation for the Table 5 fallback.

A high conditional accuracy among answered questions should not be confused with a high score over the entire benchmark. Conversely, an apparent abstention may be a parser failure rather than informed uncertainty.

### Preserve the paper's inconsistent human summaries explicitly

The human rows in Table 5 differ slightly from Table 2:

| Human result | Extended, Table 2 / Table 5 | Main, Table 2 / Table 5 | Diamond, Table 2 / Table 5 |
|---|---|---|---|
| Expert accuracy | 64.8 / 65.4 | 71.9 / 72.5 | 81.3 / 81.2 |
| Non-expert accuracy | 34.1 / 33.9 | 30.4 / 30.5 | 22.1 / 21.9 |

This recap uses Table 2 for the dataset-validation summary and preserves Table 5's values here rather than presenting them as identical. The checked v1 text does not fully resolve those differences.

Comparisons should state their source table and subset, especially when discussing tenths of a percentage point.

### Confidence calibration concerns humans, not GPT-4 probabilities

Appendix A.2 asks validators to choose confidence from **25%, 40%, 55%, 70%, 85%, and 99%**.

For confidence group $b$, let $n_b$ be its number of responses, $a_b$ its empirical accuracy, and $c_b$ its stated confidence. Expected calibration error is

$$
\operatorname{ECE}
=
\sum_b\frac{n_b}{N}|a_b-c_b|,
$$

with probabilities expressed as fractions and $N=\sum_bn_b$.

![Original Figure 5: second-expert and non-expert human confidence calibration](_assets/benchmark_2023_gpqa/validator-confidence-calibration.svg)

*Original Figure 5. Human confidence bins, empirical accuracies, and counts reveal overconfidence. These are not calibration curves for GPT-4 or normalized model answer-token probabilities.*

The reported ECE values are **0.13 for experts** and **0.12 for non-experts**. Similar weighted ECE does not imply similar reliability at high confidence.

The non-expert 25%-confidence group contains many responses and improves the aggregate ECE. Non-experts remain strongly overconfident in the higher confidence groups, while an unweighted comparison of bin gaps favors experts (Appendix A.2).

### Answer-only artifact probes

The T5 and bag-of-words diagnostics do not exceed **25% chance accuracy** on their held-out answer-only tasks (Appendix A.2).

That is evidence against easily detected option-style shortcuts under those probes, not proof that no exploitable artifacts exist. The authors note that the same methods also fail to exceed chance on an SNLI sample of **350 examples**, suggesting limited sensitivity in small-data conditions.

## Limitations & follow-ups

### Small sample size limits close comparisons

Section 6 emphasizes that the main set's **448 questions** provide limited power. It gives an illustrative **50%-to-60%** accuracy change as a large effect that can be detected with over **80% power**, while noting that paired tests or higher accuracies can make smaller differences detectable.

For scale, one answer changes Main accuracy by approximately **0.223 percentage points**, and Diamond by approximately **0.505 points**, derived from their sizes.

An illustrative independent-Bernoulli standard error is

$$
\operatorname{SE}(\widehat p)
\approx
\sqrt{\frac{\widehat p(1-\widehat p)}{N}}.
$$

At 50% accuracy, this is about **2.36 percentage points for Main** and **3.55 points for Diamond**, before accounting for item dependence or protocol variability. These are derived illustrations, not confidence intervals reported by the paper.

Model comparisons on the same questions should preferably use paired outcomes and report uncertainty, not interpret tiny rank changes as definitive evidence of better scientific reasoning.

### Filtering creates selection effects

The same expert and non-expert outcomes determine which items enter Main and Diamond. Their selected-subset accuracies are therefore not fresh measures of general human skill.

Diamond is more stringent about expert agreement and outsider difficulty, but the original model results do not show it is uniformly harder for every model.

### Question objectivity remains uncertain

The benchmark contains real disagreements, arguable answers, missing assumptions, and mistaken keys. Post-hoc feedback improves curation but can be influenced by deference to the writer or incomplete understanding.

Neither 73.6% nor 76.4% establishes a universal scoring ceiling. A model can sometimes answer a flawed keyed question "correctly" according to the benchmark, or disagree with a defective key for defensible reasons.

### Specialized non-experts are not ordinary users

The validators are unusually trained and incentivized. Section 6 recommends measuring non-expert performance independently in a new oversight experiment.

The expertise gap and time burden may change with the supervisor population, interface, tool access, or incentives. A user with AI assistance is not the non-expert condition tested here.

### Public availability changes the contamination problem

The authors' canary and non-republication request aim to reduce accidental benchmark leakage. They do not prove that no future model trains on questions, answers, demonstrations, or discussions.

A modern evaluation needs to specify the dataset revision and assess contamination where possible. New frontier-model scores should not be described as if they were measured in the original 2023 study.

### Narrow coverage and recruitment bias

The dataset is English, text-only, scientifically specialized, and drawn from an Upwork-recruited pool. The paper makes no claim that its questions represent all scientific practice.

It does not evaluate laboratory execution, visual interpretation, collaboration, long-horizon discovery, or the ability to identify which scientific question is worth asking.

### Scalable oversight is the intended use, not a demonstrated solution

The paper supplies a ground-truth testbed with an expertise gap. It does not show that a particular debate, dialogue, or reward-modeling protocol reliably closes that gap.

Known-answer questions remain an imperfect proxy for supervising future systems on genuinely unsolved science. Section 6 suggests that questions independently resolved later could provide a complementary evaluation.

### Closely related local recaps

- **[MMLU](benchmark_2020_mmlu-multitask-understanding.md):** broad academic and professional coverage, with an earlier frozen-model transfer protocol. GPQA sacrifices breadth and scale to obtain more demanding specialist/non-specialist validation.
- **[MMLU-Pro](benchmark_2024_mmlu-pro.md):** filters and enriches a much larger examination suite, expands answer choices, and studies prompt robustness. GPQA's defining contribution is its human expertise-gap construction, not a larger answer set.

## Links

- **arXiv:** [abs, v1](https://arxiv.org/abs/2311.12022v1); [HTML, v1](https://arxiv.org/html/2311.12022v1); [PDF, v1](https://arxiv.org/pdf/2311.12022v1).
- **Code:** [official repository](https://github.com/idavidrein/gpqa); [inspected early snapshot](https://github.com/idavidrein/gpqa/tree/a99e185c4fed60a4181040415b63771b2941b998).
- **Implementation details:** [closed-book evaluator and parser](https://github.com/idavidrein/gpqa/blob/a99e185c4fed60a4181040415b63771b2941b998/baselines/closed_book.py); [prompt construction and option shuffling](https://github.com/idavidrein/gpqa/blob/a99e185c4fed60a4181040415b63771b2941b998/baselines/utils.py); [search implementation](https://github.com/idavidrein/gpqa/blob/a99e185c4fed60a4181040415b63771b2941b998/baselines/open_book.py); [T5 answer-only probe](https://github.com/idavidrein/gpqa/blob/a99e185c4fed60a4181040415b63771b2941b998/baselines/answer_only.py); [bag-of-words probe](https://github.com/idavidrein/gpqa/blob/a99e185c4fed60a4181040415b63771b2941b998/baselines/answer_cbow.py).
- **Hugging Face:** [author dataset page](https://huggingface.co/datasets/Idavidrein/gpqa); follow its current access terms and the authors' benchmark-hygiene request.
- **Project page:** [author repository](https://github.com/idavidrein/gpqa).
- **Blog posts:** no separate author blog verified.
- **Talks / videos:** no separate author recording verified.
- **OpenReview / venue page:** [COLM 2024 accepted-paper list](https://colmweb.org/2024/AcceptedPapers); [OpenReview record](https://openreview.net/forum?id=Ti67584b98). The forum presented a browser-verification gate during this review; venue acceptance was verified through the conference program.
- **Papers-with-Code:** no separate record verified; use the author implementation.
- **Related papers:** [MMLU recap](benchmark_2020_mmlu-multitask-understanding.md); [MMLU-Pro recap](benchmark_2024_mmlu-pro.md).

**BibTeX for the version recapped here:**

```bibtex
@misc{rein2023gpqa,
  title = {GPQA: A Graduate-Level Google-Proof Q&A Benchmark},
  author = {Rein, David and Hou, Betty Li and Stickland, Asa Cooper
            and Petty, Jackson and Pang, Richard Yuanzhe and Dirani, Julien
            and Michael, Julian and Bowman, Samuel R.},
  year = {2023},
  eprint = {2311.12022},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2311.12022v1}
}
```
