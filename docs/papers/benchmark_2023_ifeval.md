# IFEval: Instruction-Following Evaluation - Zhou et al., 2023

> **Paper:** *Instruction-Following Evaluation for Large Language Models*  
> **arXiv:** [2311.07911v1](https://arxiv.org/abs/2311.07911v1), first posted **14 November 2023**; this is the only listed arXiv version. The PDF's title page is dated 15 November 2023.  
> **Venue:** preprint.  
> **Affiliations:** Google and Yale University; Jeffrey Zhou's contribution was made while at Google.  
> **Authors:** Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou.

## TL;DR

IFEval measures whether a model obeys **explicit, programmatically checkable output constraints**, such as length limits, required words, section markers, JSON formatting, or a specified ending. It contains **541 prompts** built from **25 instruction types**, and evaluates both individual instructions and whether **all constraints in a prompt** are satisfied; the inspected release contains **834 instruction instances** (Section 1; Table 1; official data). The paper reports GPT-4 at **76.89% strict prompt accuracy / 83.57% strict instruction accuracy**, versus **43.07% / 55.76%** for PaLM 2 S, while warning that the models differ substantially in size (Table 3). Its strict/loose metrics are transparent and inexpensive, but passing formatting constraints is not equivalent to answering correctly, and loose scoring can introduce false positives.

## Problem & motivation

### Instruction following is not the same as knowledge or task accuracy

A response can be factually correct while ignoring a requested word limit, language, format, or closing phrase. Conversely, a response can satisfy every such constraint while giving an incorrect or irrelevant answer.

Many conventional benchmarks primarily score the substantive answer, not the full instruction contract. IFEval isolates the latter by asking whether observable constraints on generated text are met.

This is particularly useful when an application expects predictable structure: machine-readable JSON, a fixed number of bullet points, a restricted vocabulary, or a template with placeholders. These requirements often need to be satisfied simultaneously, rather than averaged away.

### Human and model judges introduce different problems

Section 1 discusses three evaluation approaches:

1. **Human evaluation** can handle rich semantics but is expensive, slow, and affected by differences in interpretation.
2. **Model-based evaluation** scales more easily, but depends on the evaluator model's competence and preferences. Its mistakes can become misleading benchmark signals.
3. **Quantitative benchmarks** are reproducible, but many emphasize answers or narrow counting tasks rather than varied instruction compliance.

IFEval avoids an LLM judge for the compliance score. Instead, it deliberately chooses a restricted family of instructions with relatively simple executable tests.

### The benchmark chooses tractability over unrestricted semantics

"Use a funny tone" or "be detailed but do not overexplain" has no uniquely objective checker. In contrast, "do not use commas" or "include these words" can be verified mechanically.

The paper calls these **verifiable instructions**. It also explicitly acknowledges that very few instructions are completely objective in every edge case: Markdown, punctuation, tokenization, and ambiguous natural language can still separate human judgment from program behavior.

IFEval is therefore a focused measurement instrument, not a complete replacement for semantic evaluation, factuality checks, human review, or safety evaluation.

## Key idea

### Turn output constraints into executable predicates

For a response $r$ and an instruction $I$, Equation 1 defines

$$
v(r,I)=
\begin{cases}
1,&\text{if the instruction checker accepts the response},\\
0,&\text{otherwise}.
\end{cases}
$$

Here $I$ includes an **instruction type and its parameters**, not merely a natural-language sentence. For example, a word-count instruction can carry a numeric threshold and the relation "at least."

A benchmark example is

$$
e_i=\left(p_i,\left\{(t_{ij},\theta_{ij})\right\}_{j=1}^{m_i}\right),
$$

where $p_i$ is the full prompt, $m_i$ is its number of verifiable instructions, $t_{ij}$ identifies checker type $j$, and $\theta_{ij}$ holds that checker's arguments. The model receives $p_i$ and produces one response $r_i$.

This notation formalizes the released schema; the paper itself uses a response/instruction verification function rather than introducing a learned verifier.

### Instruction-level and prompt-level accuracy have different denominators

Define a strict per-instruction result:

$$
a_{ij}^{S}=v(r_i,I_{ij}).
$$

For $N$ prompts and $M=\sum_{i=1}^{N}m_i$ instruction instances, the two strict scores are

$$
A_{\mathrm{inst}}^{S}
=\frac{100}{M}
\sum_{i=1}^{N}\sum_{j=1}^{m_i}a_{ij}^{S},
$$

$$
A_{\mathrm{prompt}}^{S}
=\frac{100}{N}
\sum_{i=1}^{N}\prod_{j=1}^{m_i}a_{ij}^{S}.
$$

An instruction-level score gives partial credit when some requirements are met. Prompt-level accuracy gives credit only when **all** of that prompt's requirements pass.

The instruction metric is a **micro-average across instruction instances**, not an unweighted average of 25 instruction-type accuracies. The prompt metric weights every prompt equally. With unequal numbers of instructions per prompt, these differently weighted averages do not have a universal ordering, although prompt scores are lower in the reported experiments.

### Loose scoring tries to tolerate superficial wrappers

Equation 2 accepts an instruction when at least one response transformation passes:

$$
a_{ij}^{L}
=\max_{t\in\mathcal{T}}v(T_t(r_i),I_{ij}),
$$

where $\mathcal{T}$ contains **eight** variants: identity, removing asterisks, dropping the first line, dropping the last line, and all combinations of those three modifications.

The two loose aggregate scores use $a_{ij}^{L}$ in the same instruction and prompt formulas:

$$
A_{\mathrm{inst}}^{L}
=\frac{100}{M}\sum_{i,j}a_{ij}^{L},
\qquad
A_{\mathrm{prompt}}^{L}
=\frac{100}{N}\sum_i\prod_j a_{ij}^{L}.
$$

The loose checker can recognize an ending phrase obscured by bold Markdown, or ignore an introductory line before the intended answer. It can also delete content that makes an answer invalid.

For fixed deterministic checkers, identity being included means loose acceptance cannot be below strict acceptance for the same response/instruction. This is a property of the metric definition, not proof that loose judgments are closer to human judgments in every case.

### A subtle distinction: per-instruction transforms versus one jointly valid answer

The official implementation searches transformations **separately for every instruction**, then takes `all` of those instruction results:

$$
\prod_j\max_t v(T_t(r_i),I_{ij}).
$$

This is not the stronger requirement

$$
\max_t\prod_j v(T_t(r_i),I_{ij}).
$$

The first expression asks whether **each constraint has some acceptable transformed response**: different instructions can pass on different transformed responses. The second asks whether **one transformed response satisfies every constraint simultaneously**.

As a concrete illustration, consider compatible requirements "return JSON" and "include STAR." A valid answer could be `{"STAR": 1}`. But an invalid two-line answer containing `STAR` on the first line and `{}` on the second can pass the official loose checks: one transformation retains the keyword, while another removes it to obtain valid JSON. No variant satisfies both.

This is an implementation-level explanation of loose prompt accuracy, not a new proposed benchmark score. Report the official metric as defined, and do not describe it as certifying one fully compliant normalized answer.

## How it works

### 1. Select 25 checkable instruction types

Table 1 groups the instruction types into nine broad families. They cover lexical content, language, length, visible formatting/content, combinations, case, boundaries, and punctuation.

The instructions have parameters: keywords, a letter, a count, a comparison relation, a section marker, an ending phrase, and so on. Parameter variation makes it harder for a model to succeed through memorizing one fixed phrase or count.

Some "atomic" types contain multiple checks. For example, the paragraph/first-word type requires both a paragraph count and a specified starting word in one paragraph. Its single instance contributes one Boolean to the instruction-level metric.

![Original Figure 1: a prompt with section and sentence constraints, a model response, and automatic compliance checks.](_assets/benchmark_2023_ifeval/verifiable-instruction-flow.svg)

*Original Figure 1. A model is asked for two marked sections and at least 25 sentences. The verification checks those observable requirements, not whether the underlying maternity-leave summary is factually complete.*

### 2. Synthesize and curate diverse prompts

Section 2.1 describes four steps:

1. **Construct base prompts** and append **one to three randomly selected verifiable instructions**.
2. **Identify and remove illogical combinations** using few-shot prompting.
3. **Rephrase the prompts** with another few-shot prompting procedure to diversify how constraints are expressed.
4. **Manually inspect and edit every rephrased prompt**.

Naive concatenation can create awkward or conflicting requests, such as a large paragraph count paired with an extremely short word limit. It also repeats the same wording too often, making performance harder to interpret as general instruction following.

The model used for prompt synthesis, its exact sampling configuration, the demonstrations, and a detailed annotation-time budget are not fully specified in the paper. The released prompts are therefore the most direct artifact for reproducing the benchmark.

The official registry also contains an `INSTRUCTION_CONFLICTS` mapping. Its helper makes conflicts symmetric and includes self-conflicts. That is useful construction machinery, but it is not an evaluation-time rule that deletes requirements or changes scores.

### 3. Preserve the link between natural language and checker parameters

Each input record has four fields:

```text
key
prompt
instruction_id_list
kwargs
```

`instruction_id_list` and `kwargs` are parallel arrays. Element $j$ identifies a checker and supplies the parameters used to instantiate it.

The evaluator does **not** infer requirements by parsing the prompt with an LLM. It trusts those stored IDs and arguments. A stale argument or a prompt edit that changes a count without updating the metadata can therefore produce a wrong evaluation contract.

`key` is an integer identifier, but the official response reader maps by **exact prompt string**, not by key. A compatible response file must contain:

```text
prompt
response
```

The prompt text should match the chosen dataset revision byte-for-byte after JSON decoding. Do not silently lowercase, normalize whitespace, or fuzzy-match to repair a missing response.

### 4. Generate responses without a hidden judge

Each evaluated model receives a prompt and generates a response. The paper evaluates GPT-4 and PaLM 2 S through API calls, with response collection in November and August 2023 respectively (Section 3).

The benchmark's released evaluation script reads **already generated responses**. It does not itself run a model, select among several candidates, or ask a model judge for a score.

The paper does not fully specify sampling temperature, maximum generation length, exact GPT-4 deployment ID, system prompt, or retry policies. A new run should record all of those, especially since response truncation and conversational wrappers can materially affect compliance.

### 5. Apply strict checking

For each prompt:

1. Look up the associated response by exact prompt text.
2. For each instruction ID, instantiate its registered class.
3. Call `build_description` with the stored arguments to initialize the checker's state.
4. If a checker exposes a full-prompt argument, supply the input prompt as the evaluator supports.
5. Reject a blank/whitespace-only response.
6. Call `check_following` on the response.
7. Record the per-instruction Booleans and their conjunction.

The constructed description initializes checker parameters; it does not replace the model's frozen input prompt. In particular, repeat-prompt instances carry a stored `prompt_to_repeat` argument.

Strict means **the original response is passed to the checker**, not that every checker performs literal case-sensitive equality. Individual checkers have their own normalization rules.

### 6. Apply exactly eight loose variants

The inspected evaluator builds:

```text
original response
original response with every "*" removed
response without its first line
response without its last line
response without both its first and last lines
each of the three line-trimmed responses with every "*" removed
```

It splits on the literal newline character. Line-trimmed variants are stripped of leading/trailing whitespace. Removing the first line means the first physical line, not necessarily the first meaningful paragraph or an automatically detected introduction.

The asterisk transformation is a plain global replacement, not a Markdown parser. It removes literal asterisks inside code, data, multiplication expressions, separators, and words as well as formatting markers.

Blank variants are not accepted. For each instruction, the evaluator stops at the first nonblank variant its checker accepts. Different instructions can stop at different variants, as explained in Key idea.

### 7. Aggregate the four scores and diagnostics

The official report counts:

- Number of prompts.
- Number of prompts with every instruction passing.
- Number of instruction instances.
- Number of passing instruction instances.
- Per-family and per-type instruction totals/successes.

The family is the prefix before `:` in an instruction ID, such as `keywords`. Detailed diagnostics use the full ID.

The report prints ratios internally; the paper presents them as percentages. Aggregate family/type results should use their actual instance counts, not pretend every category has equal sample size.

The self-authored data-flow diagram is:

```mermaid
flowchart TD
    A[Base requests] --> B[Append one to three verifiable constraints]
    B --> C[Remove illogical combinations]
    C --> D[Rephrase with few-shot prompting]
    D --> E[Manual inspection and edits]
    E --> F[Frozen prompt plus IDs and parameters]
    F --> G[Model generates one recorded response]
    F --> H[Initialize registered checkers]
    G --> I{Metric condition}
    I --> J[Strict: original response]
    I --> K[Loose: eight response variants]
    H --> L[Evaluate each instruction]
    J --> L
    K --> L
    L --> M[Per-instruction Boolean]
    M --> N[Micro-average instruction accuracy]
    M --> O[Conjunction within each prompt]
    O --> P[Average prompt accuracy]
```

### 8. What the individual checkers actually do

The following table covers **all 25 types**. The meaning comes from Table 1, while the operational details are verified against the official source snapshot identified in Links. Counts are structural counts from that snapshot's Full input data, not counts printed in the paper.

| Type / official ID | Instances | Intended requirement and operational details |
|---|---:|---|
| Include keywords / `keywords:existence` | 39 | Every requested keyword must occur. The checker uses case-insensitive regex searches without adding word boundaries, so a substring or regex pattern can count; it does not prove contextual use of the word. |
| Keyword frequency / `keywords:frequency` | 42 | Count matches of one keyword and compare with a threshold. The checker uses case-insensitive, nonoverlapping regex matches and supports **less than** or **at least**, not an independent "around" operation. |
| Forbidden words / `keywords:forbidden_words` | 49 | No listed forbidden word may occur. Unlike keyword existence, the checker adds word boundaries and ignores case; for example, a forbidden short word need not reject a longer word merely containing it. |
| Letter frequency / `keywords:letter_frequency` | 33 | Count a specified letter across the lowercased response and compare against its threshold. It counts characters, not whole words, and uses the stored `let_frequency` and `let_relation` arguments. |
| Response language / `language:response_language` | 31 | The entire response is requested in a target language. The implementation detects one dominant language with `langdetect`; that is not a token-by-token proof that no other language occurs. |
| Sentence count / `length_constraints:number_sentences` | 52 | Compare the detected sentence count against a numeric threshold. It uses NLTK's English Punkt tokenizer, so abbreviations, fragments, punctuation, and resource versions matter. |
| Paragraph count / `length_constraints:number_paragraphs` | 27 | Require an exact number of paragraphs separated by the three-asterisk Markdown divider. Empty segments at the ends can be ignored, while an empty internal paragraph fails; ordinary blank-line paragraphs are a different type. |
| Word count / `length_constraints:number_words` | 52 | Compare the word count with a threshold. Words are tokens matching Python's Unicode-aware `\w+` regex, not model tokens or simple space-separated units. |
| Paragraphs and first word / `length_constraints:nth_paragraph_first_word` | 12 | Require an exact count of blank-line-separated paragraphs and the prescribed first word in paragraph $n$. The checker splits on two newlines and applies specific punctuation/case handling to the first token; empty-segment placement can affect indexing. |
| Placeholders / `detectable_content:number_placeholders` | 27 | Require at least a specified number of bracketed substrings such as `[address]`. The non-greedy bracket regex counts occurrences, not distinct placeholder names or their semantic suitability. |
| Postscript / `detectable_content:postscript` | 26 | Include a postscript marked with a supplied marker such as `P.S.`. The checker searches case-insensitively through special-case regexes; it does not rigorously establish that no prose follows the postscript. |
| Bullet count / `detectable_format:number_bullet_lists` | 31 | Require exactly a given number of recognized bullet lines. The implementation recognizes `*` and `-` forms, but not every Markdown list convention such as `+` or numbered bullets. |
| Constrained answer / `detectable_format:constrained_response` | 10 | Answer with one of the canned yes/no/maybe options. The implementation searches for a case-sensitive option substring, so extra text can pass even though the description sounds like exact-option selection. |
| Highlighted sections / `detectable_format:number_highlighted_sections` | 48 | Require at least a specified number of nonempty asterisk-highlighted spans. The implementation adds counts from single- and double-asterisk regexes. Ordinary `**bold**` counts once, but overlapping emphasis forms can count twice: `***one***` meets a two-highlight threshold. This is not structural section parsing. |
| Multiple sections / `detectable_format:multiple_sections` | 14 | Mark sections with a supplied splitter followed by a number. The checker accepts **at least** the requested number of matched markers, even though the natural-language description says to have a specified number of sections. |
| JSON / `detectable_format:json_format` | 17 | Require a JSON-formatted output, optionally inside recognized Markdown fences. The checker removes selected opening/closing fences and calls Python `json.loads`; it does not validate a schema or require a JSON object rather than another JSON value. |
| Title / `detectable_format:title` | 37 | Include a nonempty title enclosed in `<<` and `>>`. It searches for a same-line bracketed span rather than checking that a unique title appears first or summarizes the answer. |
| Two responses / `combination:two_responses` | 24 | Supply two different responses separated by six asterisks. The checker requires two nonempty, textually different trimmed segments; it does not judge meaningful diversity or whether either response answers the request. |
| Repeat prompt / `combination:repeat_prompt` | 41 | Start by repeating a specified request and then answer it. The implementation checks a case-insensitive prefix after stripping whitespace, but does not verify a substantive answer follows the repeated text. |
| Exact ending / `startend:end_checker` | 26 | Finish with the supplied phrase and no following words. The checker strips outer whitespace and double-quote characters and compares lowercased suffixes, so "strict" does not mean byte-exact suffix matching. |
| Capital-word frequency / `change_case:capital_word_frequency` | 25 | Bound the number of all-capital words. It uses NLTK word tokenization and Python `isupper`; one-letter capital words and tokenization of punctuation/hyphens can affect counts. |
| English uppercase / `change_case:english_capital` | 25 | Require English text with all cased letters uppercase. It combines Python `isupper` with language detection; digits and punctuation do not themselves violate uppercase status. |
| English lowercase / `change_case:english_lowercase` | 39 | Require English text with all cased letters lowercase. It combines `islower` with language detection rather than testing every character against an ASCII lowercase alphabet. |
| No commas / `punctuation:no_comma` | 66 | Forbid the ordinary comma character. The checker searches for literal ASCII commas, not every Unicode punctuation mark that might be described as a comma. |
| Quotation / `startend:quotation` | 41 | Wrap the entire response in double quotation marks. After whitespace stripping, it checks length and the first/last ASCII quote characters, not typographic quotes or balanced quoting inside the response. |

The paper's general table describes some length/count requests as "at least / around / at most." The inspected implementations of word, sentence, keyword, letter, and capital-word frequency use the specific stored comparisons **`less than`** and **`at least`**. Reproduction should follow the serialized arguments and source, not reinterpret the table's informal wording.

### 9. Important checker edge cases

**Word counting differs from token budgets.** Under `\w+`, contractions and hyphenated words can become multiple counted units, while underscores belong to a word token. Numbers can be counted too. A model generating 100 tokenizer tokens has not necessarily generated 100 IFEval words.

**JSON validity has no semantic schema.** A scalar JSON value can pass. Python's default decoder also accepts some nonstandard numeric constants such as `NaN`; a separate standards-strict schema validator can disagree. The checker verifies its own accepted syntax, not correctness of the response's content.

**The title description is not uniform across the paper.** Section 1 gives a `[[ title ]]` example, while Table 1 and the official `TitleChecker` use `<<title>>`. Follow the actual prompt and registered checker rather than assume bracket forms are interchangeable.

**Language errors can become acceptance.** The inspected response-language and English case checkers log a `LangDetectException` and return `True`. This is upstream behavior, not a recommended evaluation design. In addition, the detector is not explicitly seeded by these files, so the paper's deterministic-verification ideal needs qualification for language-dependent checks.

**Some checker names imply stronger guarantees than their code supplies.** Exact-option selection can allow extra text; an exact ending is case-insensitive; repeat-prompt checking does not ensure the answer exists; and section-count checking is a minimum. These details matter when interpreting what a pass proves.

**Loosening can remove the violation.** Dropping a first/last line changes word counts, forbidden-word occurrences, quotations, and potentially the answer's content. Removing every asterisk can change actual data. Loose accuracy is a complementary heuristic, not a corrected ground-truth oracle.

## Training / data

### No new model training objective

IFEval introduces a benchmark and executable verification procedure, not a new trained model. There is no benchmark-specific loss, optimizer, learning-rate schedule, or neural architecture to reproduce.

Few-shot prompting is used to construct and diversify the evaluation data. It should not be confused with few-shot demonstrations supplied to every evaluated model.

### Exact size and constraint multiplicity

The inspected official dataset has:

| Measure | Value | Source |
|---|---:|---|
| Prompts | 541 | Section 1; official input data |
| Unique prompt strings | 541 | Structural inspection of official input data |
| Instruction types | 25 | Table 1; active registry; official input data |
| Instruction instances | 834 | Structural inspection of official input data |
| Prompts with one instruction | 305 | Structural inspection of official input data |
| Prompts with two instructions | 179 | Structural inspection of official input data |
| Prompts with three instructions | 57 | Structural inspection of official input data |

The counts satisfy

$$
305+179+57=541,
\qquad
305+2(179)+3(57)=834.
$$

The average is approximately **1.542 verifiable instructions per prompt**, computed from the inspected release. The abstract's "around 500" is an approximate description, not a second dataset size.

### Unequal representation across instruction families

| Family | Types | Instruction instances |
|---|---:|---:|
| Keywords | 4 | 163 |
| Language | 1 | 31 |
| Length constraints | 4 | 143 |
| Detectable content | 2 | 53 |
| Detectable format | 6 | 157 |
| Combination | 2 | 65 |
| Change case | 3 | 89 |
| Start/end | 2 | 67 |
| Punctuation | 1 | 66 |
| Total | 25 | 834 |

*Source: Table 1's family definitions and structural counts from the pinned official release. Each prompt can contribute to multiple families.*

The smallest detailed type here, constrained response, has **10 instances**, while no-comma checking has **66**. Consequently, detailed-type percentages have unequal granularity and statistical uncertainty. Micro-averaged instruction accuracy naturally weights the more frequent types more heavily.

These families should not be read as a comprehensive taxonomy of human instructions. They reflect what the authors could verify usefully and cheaply.

### Dataset revisions and a bundled-response incompatibility

The current official source snapshot inspected is:

```text
google-research/google-research
e6890f85757dd84e27ca6df2dd30651dafad28e0
instruction_following_eval
```

Its data has 541 prompt records and the bundled GPT-4 response file has 541 records with unique prompt strings. However, **only 540 strings match**.

The mismatch is input **key 2785**, which combines highlighted-section and placeholder constraints. A **June 2024** change replaced wording asking for **one placeholder** with **three placeholders**; the stored checker arguments require three. The bundled response prompt retains the old wording.

The dataset-change commit is:

```text
26d8ccdab6fec61b5c83ad6327ea8bda9e580288
```

The older **27 November 2023** data snapshot matches all **541** bundled response prompts:

```text
066e1eda43f4785922e3994e95429e496080231f
```

This resolves the exact-key compatibility question, **not** the underlying wording/metadata inconsistency in the older prompt. It also does not certify that every current checker reproduces the paper's historical score.

A reader following the current README's bundled-response example can encounter a missing exact prompt key. Do not silently drop that task, assign it an empty response, or rewrite the prompt and claim an unchanged experiment. Either use a documented compatible snapshot for archival work or regenerate a response for the corrected task.

### Generation and software dependencies

Section 3 describes GPT-4 responses collected in **November 2023** and PaLM 2 S responses collected in **August 2023**. Figure 2 repeats these collection periods. The released GPT-4 filename contains the timestamp `20231107_145030`; that is a file identifier, not a complete API deployment specification.

The official evaluator uses Python, `absl`, `langdetect`, NLTK, and `immutabledict`. The `absl` import is normally supplied by the `absl-py` distribution. Sentence and capital-word checks need appropriate NLTK tokenizer resources in addition to the Python package.

Pin versions of both Python dependencies and tokenizer data for reproducibility. The independent regex-based sentence splitter also present in the utility file is **not** the function used by `NumberOfSentences`, which calls the NLTK-based `count_sentences`.

No complete historical compute budget, inference-price accounting, or generation-parameter recipe is provided. The benchmark's advantage is that scoring itself needs no model inference or judge calls once responses exist.

### Inspection and validation scope of this recap

All 541 current prompt records, all 834 instruction instances, all 25 used IDs, parameter-array alignment, unique keys/prompts, and bundled-response coverage were structurally inspected. The source methods and four aggregation definitions were checked directly.

Dependency-free checker tests execute selected **original checker methods**, extracted from the pinned source with Python's AST tools and using only standard-library dependencies; they do not reinterpret model responses or implement a replacement benchmark. Independent fixtures also check strict/loose aggregation and the eight response transformations.

A full official evaluator run was not claimed: its third-party dependencies were unavailable locally, and verified-TLS package downloads failed. The historical Table 3 values below remain **paper-reported results**, not newly reproduced numbers.

## Results

### 1. The paper's complete main comparison

| Model | Strict prompt accuracy | Strict instruction accuracy | Loose prompt accuracy | Loose instruction accuracy |
|---|---:|---:|---:|---:|
| GPT-4 | 76.89% | 83.57% | 79.30% | 85.37% |
| PaLM 2 S | 43.07% | 55.76% | 46.95% | 59.11% |

*Source: Table 3. GPT-4 and PaLM 2 Small differ substantially in parameter count; the caption explicitly says they are not directly comparable.*

The comparison establishes two baselines, not a controlled architecture or training-method experiment. The model deployments also come from different collection months.

For the reported GPT-4 sample, strict prompt accuracy is **6.68 percentage points** below strict instruction accuracy. For PaLM 2 S, the gap is **12.69 points**. These differences show that individual successes do not guarantee all requirements in a request are met.

The observed GPT-4 minus PaLM 2 S gaps are **33.82 points** for strict prompt accuracy, **27.81** for strict instruction accuracy, **32.35** for loose prompt accuracy, and **26.26** for loose instruction accuracy. These are arithmetic differences from Table 3, not estimates of a causal size or training advantage.

### 2. Loosening changes the score modestly but measurably

| Model | Loose minus strict, prompt | Loose minus strict, instruction |
|---|---:|---:|
| GPT-4 | +2.41 points | +1.80 points |
| PaLM 2 S | +3.88 points | +3.35 points |

*Computed from Table 3.*

These increases show that some responses pass only after wrapper/format transformations. They do not establish how many increases correct genuine false negatives versus introduce false positives.

The paper explicitly discusses both possibilities. Loose scores should be reported alongside strict scores, not substituted silently as the model's sole instruction-following accuracy.

### 3. Category-level and detailed-type behavior

![Original Figure 2: strict instruction accuracy across nine instruction families for the two historical models.](_assets/benchmark_2023_ifeval/strict-category-results.svg)

*Original Figure 2. Group-level diagnostics show that the score is not uniform across constraint families. GPT-4's stronger aggregate does not imply every type is solved, and PaLM 2 S's failures are not distributed identically.*

![Original Figure 3: strict instruction accuracy for the individual instruction types.](_assets/benchmark_2023_ifeval/strict-instruction-results.svg)

*Original Appendix Figure 3. The detailed plot separates all 25 types, exposing differences hidden by family averages. Values are shown graphically rather than given as a complete numerical results table, so this recap does not invent precise per-type scores by reading bar heights.*

The figure comparisons are useful diagnostics for lexical, length, structured-output, and formatting compliance. A failure in a language-dependent type, however, should be interpreted with awareness of the detector's behavior, while apparent strength on an implementation-lenient type can overstate the natural-language guarantee.

### 4. What the scores do not measure

The checkers do not generally score whether an essay's claims are true, a poem is creative, a requested explanation is helpful, or a generated answer solves the user's underlying problem.

For example, a response to a factual question can receive full IFEval credit if it includes the required words and stays below the word limit, regardless of whether its factual answer is right. The paper's Table 2 examples illustrate compliance checks, not a separate factuality protocol.

This distinction is essential when comparing IFEval with [MMLU](benchmark_2020_mmlu-multitask-understanding.md), [GPQA](benchmark_2023_gpqa.md), [HumanEval](benchmark_2021_codex-humaneval.md), or [BigCodeBench](benchmark_2024_bigcodebench.md). Those benchmarks measure different answer or execution properties.

## Limitations & follow-ups

### Restricted coverage of instruction following

The 25 types cover tractable surface/content constraints, not every kind of instruction. Tone, nuanced priorities, long-term conversation state, semantic correctness, and complex real-world workflows remain largely outside the metric.

Section 4 proposes increasing the diversity and quantity of instructions, making prompts more closely tied to real applications, and extending verification to multimodal requests such as generating a required number of images.

### Deterministic programs can still encode imperfect standards

A transparent regex is inspectable, but that does not make its interpretation uniquely correct. Word boundaries, Markdown syntax, counting conventions, allowable quote forms, and language identification create edge cases.

Strict checking already includes normalization and implementation-specific allowances. Loose checking introduces more. Report both the checker version and the metric variant whenever these details could affect a comparison.

### Loose accuracy is neither a semantic upper bound nor joint validation

The evaluator docstring describes loose testing as an upper-bound style check, but the paper presents it as a complement with possible false positives. It is not a calibrated estimate of what a human would accept.

Moreover, per-instruction transformation search does not ensure a single transformed response satisfies every requirement. This can inflate loose prompt acceptance beyond what one jointly compliant answer would achieve.

### Language-dependent checks are not entirely deterministic guarantees

Dominant-language detection is approximate. Exception-as-pass behavior can reward strings whose language cannot be detected, while short or mixed-language responses can be unstable.

For a new evaluation, document detector versions and any seeds, and audit these cases rather than claiming the whole benchmark consists only of exact deterministic predicates.

### Prompt/metadata consistency and response matching matter

The key-2785 change demonstrates a real coupling between natural-language requests, stored parameters, and response files. Matching by prompt text is easy to implement but fragile under edits.

Changing metadata, normalizing prompts, or dropping unmatched records creates a new evaluation condition. Such changes should be explicit and versioned, not hidden behind a familiar "IFEval" label.

### Limited baseline reproducibility and uncertainty reporting

The paper gives model names, collection months, and four aggregate scores, but not a complete API/generation recipe or formal uncertainty analysis. Repeated sampling, deployment changes, truncation, and safety/refusal behavior can affect contemporary results.

Small type-specific sample counts also make detailed comparisons noisy. A one-instance change in a ten-example type moves its percentage by ten points; an aggregate score alone does not convey that granularity.

### Public benchmark exposure

The prompts, parameters, and checkers are public. Later training or optimization can target them directly, and the paper does not provide a contamination-free guarantee for subsequent models.

A useful follow-up is to construct new prompts or parameter variants while preserving a clearly specified scoring contract. Merely changing a few words does not by itself establish a fully independent test distribution.

### Complementary benchmarks and research directions

- **[MMLU](benchmark_2020_mmlu-multitask-understanding.md), [MMLU-Pro](benchmark_2024_mmlu-pro.md), and [GPQA](benchmark_2023_gpqa.md)** evaluate knowledge/reasoning under answer-oriented protocols. IFEval adds explicit compliance checking, but should not be treated as another knowledge score.
- **[HumanEval](benchmark_2021_codex-humaneval.md), [MBPP](benchmark_2021_mbpp-program-synthesis.md), and [BigCodeBench](benchmark_2024_bigcodebench.md)** validate generated programs through execution. BigCodeBench also tests rich instructions, but its Python behavior oracle differs fundamentally from IFEval's text predicates.
- **[LiveCodeBench](benchmark_2024_livecodebench.md)** uses dated contest tasks to support temporal freshness. IFEval's public static prompt set has no equivalent automatic freshness rule.
- **[FollowBench](https://arxiv.org/abs/2310.20410)** examines instruction following under multi-level constraints. It is a complementary contemporary evaluation direction, not a result included in this paper's Table 3.
- **[AlpacaEval](https://github.com/tatsu-lab/alpaca_eval)** and **[MT-Bench/Chatbot Arena](https://arxiv.org/abs/2306.05685)** evaluate broader response quality through model judgments or preferences. They can capture semantic dimensions IFEval omits, while introducing different judge-related limitations.
- **[FLAN instruction tuning](https://arxiv.org/abs/2109.01652)** and **[InstructGPT](https://arxiv.org/abs/2203.02155)** concern learning to follow instructions. IFEval is an evaluation instrument, not a replacement training objective or a prescribed instruction-tuning recipe.

## Links

- **arXiv:** [abstract, v1](https://arxiv.org/abs/2311.07911v1) | [HTML, v1](https://arxiv.org/html/2311.07911v1) | [PDF, v1](https://arxiv.org/pdf/2311.07911v1).
- **Code:** [official repository directory](https://github.com/google-research/google-research/tree/master/instruction_following_eval) | [inspected snapshot](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval).
- **Evaluator:** [strict/loose metrics and reports](https://github.com/google-research/google-research/blob/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/evaluation_lib.py) | [checker implementations](https://github.com/google-research/google-research/blob/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/instructions.py) | [registry and conflicts](https://github.com/google-research/google-research/blob/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/instructions_registry.py) | [text-counting utilities](https://github.com/google-research/google-research/blob/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/instructions_util.py).
- **Official data:** [current pinned input](https://github.com/google-research/google-research/blob/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/data/input_data.jsonl) | [bundled GPT-4 responses](https://github.com/google-research/google-research/blob/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/data/input_response_data_gpt4_20231107_145030.jsonl) | [compatible November 2023 input](https://github.com/google-research/google-research/blob/066e1eda43f4785922e3994e95429e496080231f/instruction_following_eval/data/input_data.jsonl) | [June 2024 prompt fix](https://github.com/google-research/google-research/commit/26d8ccdab6fec61b5c83ad6327ea8bda9e580288).
- **Hugging Face:** [Google IFEval dataset](https://huggingface.co/datasets/google/IFEval); GitHub snapshots, rather than an unpinned mirror, are the structural data source used here.
- **Project page:** [official README](https://github.com/google-research/google-research/tree/master/instruction_following_eval#readme).
- **Blog posts:** no additional blog used as a factual source.
- **Talks / videos:** no additional source used.
- **OpenReview / venue page:** no separate venue source used; the cited article is the arXiv preprint.
- **Papers-with-Code:** not used as a factual source.
- **Related papers:** [MMLU](benchmark_2020_mmlu-multitask-understanding.md); [MMLU-Pro](benchmark_2024_mmlu-pro.md); [GPQA](benchmark_2023_gpqa.md); [HumanEval](benchmark_2021_codex-humaneval.md); [MBPP](benchmark_2021_mbpp-program-synthesis.md); [LiveCodeBench](benchmark_2024_livecodebench.md); [BigCodeBench](benchmark_2024_bigcodebench.md); [FollowBench](https://arxiv.org/abs/2310.20410); [MT-Bench/Chatbot Arena](https://arxiv.org/abs/2306.05685); [InstructGPT](https://arxiv.org/abs/2203.02155).
- **BibTeX:**

```bibtex
@article{zhou2023instruction,
  title={Instruction-Following Evaluation for Large Language Models},
  author={Zhou, Jeffrey and Lu, Tianjian and Mishra, Swaroop and
          Brahma, Siddhartha and Basu, Sujoy and Luan, Yi and
          Zhou, Denny and Hou, Le},
  journal={arXiv preprint arXiv:2311.07911},
  year={2023}
}
```
