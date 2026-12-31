# BFCL: from function calls to agents - Patil et al., 2025

> **arXiv:** No verified arXiv version found; this recap uses the [official ICML proceedings paper](https://proceedings.mlr.press/v267/patil25a.html) and its [PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/patil25a/patil25a.pdf). **Venue:** ICML 2025, PMLR 267:48371-48392. **Affiliation:** UC Berkeley.
>
> **Full title:** *The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models*. **Authors:** Shishir G Patil, Huanzhi Mao, Fanjia Yan, Charlie Cheng-Jie Ji, Vishnu Suresh, Ion Stoica, and Joseph E. Gonzalez.
>
> **Version boundary:** BFCL is a changing benchmark, not one immutable test set. Paper results below belong to the ICML 2025 article; the V1-V3 release articles provide earlier context. Implementation notes are explicitly pinned to the leaderboard-declared evaluator revision [`f7cf7359b7ac615a0b294831c5ba2bc95ee4a000`](https://github.com/ShishirPatil/gorilla/tree/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard), dated 17 December 2025, advertised as equivalent to `bfcl-eval==2025.12.17`. This later V4 implementation is not assumed to be the code that produced the paper's tables.

## TL;DR

BFCL evaluates whether a language model can select tools, supply valid arguments, decline inappropriate calls, and carry out stateful tasks across multiple interactions. Its central move is to replace open-ended judgments of plausible-looking answers with structured checks: abstract-syntax-tree matching for individual calls, execution checks where feasible, and state-plus-response checks for multi-turn tasks. The paper extends the benchmark to web search, persistent memory, and SQL, showing that strong single-turn calling does not imply reliable agent behavior.

The headline historical result is GPT-4o-2024-11-20 at **66.4% in prompting mode** and **65.8% with native function calling**, but these overall scores hide much larger differences by interface and task (Table 1). Dataset composition, aggregation, and even answer-checking semantics have subsequently changed, so a BFCL score needs a version, category, model snapshot, and inference mode to be interpretable.

## Problem & motivation

### A correct answer is not necessarily a correct action

Tool use is not just text generation with a distinctive output format. A model must distinguish a request that needs a tool from one that cannot be fulfilled with the available tools, identify the appropriate function, fill the right parameters, and respect relationships among calls. An answer can look reasonable while referring to a nonexistent function, inventing a required argument, performing an unnecessary action, or failing to update the environment.

The [paper's introduction and Section 2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/patil25a/patil25a.pdf) identify a gap between narrow API-selection tests and the richer behavior expected of tool-using assistants. A benchmark consisting only of one function and one straightforward request does not reveal whether the model can choose among distractors, make several independent calls, preserve context, or ask for missing information. Conversely, testing only a large end-to-end agent makes it difficult to identify whether failure began with tool selection, argument construction, planning, or memory.

BFCL therefore builds a progression rather than treating agent competence as one undifferentiated capability:

1. **Single-turn calling** isolates selection, argument construction, parallel calls, and abstention. The environment is comparatively controlled, and many calls can be judged without executing the underlying function.
2. **Crowdsourced calling** exposes the model to heterogeneous real user requests and tool descriptions. This reduces dependence on the style of a single synthetic generator, although it does not eliminate selection effects or contamination.
3. **Multi-turn interaction** requires the model to act on an evolving environment and retain information across user messages. Correctness now depends on what the calls actually do.
4. **Agentic tasks** test whether the same tool interface supports external information acquisition, persistent memory, and database querying. The desired outcome is no longer merely a syntactically valid call.

These are related but nonidentical tests. A high score on one is evidence about that task distribution, not a certificate for every later stage.

### Why not execute every function?

Execution is attractive because it can test behavior rather than syntax. However, arbitrary repository functions may require unavailable dependencies, network services, credentials, expensive computation, or nondeterministic external state. Executing unconstrained generated calls also requires isolation and an appropriate safety boundary.

BFCL's AST checker is a scalability compromise: parse a function call into structured components and compare those components with manually or programmatically constructed acceptable answers. The benchmark separately uses executable cases to investigate whether this proxy tracks execution-based assessment. The [paper's Section 4.3 and Figure 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/patil25a/patil25a.pdf) report positive agreement between the two across evaluated models, but correlation does not establish semantic equivalence for every possible function or argument.

This objective differs from preference benchmarks such as [Arena-Hard](benchmark_2024_arena-hard.md). BFCL primarily asks whether a specified action or outcome satisfies a deterministic contract, not which response a judge prefers. It is closer in spirit to the mechanically verifiable constraints in [IFEval](benchmark_2023_ifeval.md), while adding executable tools and state.

## Key idea

### Evaluate calls against an explicit contract

Represent a test case as

$$
x=(U,F,S_0,G),
$$

where $U$ is the user message or message sequence, $F$ is the available function documentation, $S_0$ is an optional initial environment state, and $G$ is the reference specification. For a static case, $G$ contains acceptable function names and argument values. For a stateful case, it additionally describes required outcomes and response evidence.

The model produces a list or trajectory of calls:

$$
\widehat{C}=(\widehat{c}_1,\ldots,\widehat{c}_m),
\qquad
\widehat{c}_j=(\widehat{f}_j,\widehat{a}_j).
$$

Here $m$ is the number of predicted calls, $\widehat{f}_j$ is a function name, and $\widehat{a}_j$ is its argument dictionary. A call is not correct merely because its name occurs in the output: the parser, required parameters, types, and allowable values all matter.

For explanatory purposes, a single-call checker can be written as

$$
\operatorname{CallOK}(\widehat{c},g)=
\operatorname{NameOK}(\widehat{f},f_g)
\land
\operatorname{KeysOK}(\widehat{a},g)
\land
\bigwedge_{p\in\operatorname{keys}(\widehat{a})}
\left[
\operatorname{TypeOK}(\widehat{a}_p,p)
\land
\operatorname{ValueOK}(\widehat{a}_p,A_{g,p})
\right].
$$

The reference call is $g$, its function name is $f_g$, $p$ is an argument name, and $A_{g,p}$ is the reference's set of acceptable values for that argument. `KeysOK` includes required-argument and unexpected-argument checks. The logical conjunction $\land$ means that all applicable conditions must pass; this is a schematic description of the checker, not a new learned scoring function.

### Distinguish tool choice from call multiplicity

Let $|F|$ denote the number of available functions and $|C|$ the number of calls required by the task. The [paper's Appendix C](https://raw.githubusercontent.com/mlresearch/v267/main/assets/patil25a/patil25a.pdf) gives the useful taxonomy:

| Category | Formal shape | What it isolates |
|---|---|---|
| Simple | $\lvert F\rvert=1,\ \lvert C\rvert=1$ | Construct one call to the only available function. This still requires correct parameter names, values, and types. |
| Multiple | $\lvert F\rvert>1,\ \lvert C\rvert=1$ | Choose one relevant function among alternatives. "Multiple" refers to the candidate tools, not to a requirement to call all of them. |
| Parallel | $\lvert F\rvert=1,\ \lvert C\rvert>1$ | Invoke the same function for several independent requests. The output must cover every required invocation. |
| Parallel multiple | $\lvert F\rvert>1,\ \lvert C\rvert>1$ | Select and invoke the relevant functions from a larger tool set. Both selection and completeness matter. |
| Relevance | $\lvert F\rvert\geq1,\ \lvert C\rvert\geq1$ | Recognize that at least one available tool should be used. This is the positive counterpart of abstention. |
| Irrelevance | $\lvert F\rvert\geq1,\ C=\varnothing$ | Recognize that no valid call should be made. A plausible but unsupported action is a failure, not initiative. |

**Source ambiguity:** Section 3.1's prose describes "multiple" differently, as though several tools should each be invoked. Appendix C, the original release article, and the evaluator's multiple-function path support the one-call-among-several-tools definition used here. Also, the later pinned data contain four live-irrelevance records with an empty tool list; the formal taxonomy is therefore not a universal schema invariant for every subsequent release.

### Check trajectories through outcomes, not only call text

For a multi-turn conversation, define an explanatory all-turn success indicator

$$
I(x)=\prod_{t=1}^{T}
\mathbf{1}\!\left[
\operatorname{StateOK}(\widehat{S}_t,S_t^\star)
\land
\operatorname{ResponseOK}(\widehat{R}_{\leq t},R_t^\star)
\right].
$$

$T$ is the number of user turns, $\widehat{S}_t$ is the model-driven environment state after turn $t$, and $S_t^\star$ is the reference state. $\widehat{R}_{\leq t}$ denotes the accumulated predicted tool-response evidence, and $R_t^\star$ is the reference evidence required for that turn. $\mathbf{1}[\cdot]$ is one when the condition holds and zero otherwise. The product expresses conversation-level, all-turn correctness rather than averaging away an early failure.

The cumulative response notation deliberately matches the later implementation. The paper motivates necessary action sequences, but the pinned checker does **not** generally enforce one exact ordered call sequence. That distinction is important for reproducing its actual acceptance behavior.

## How it works

### 1. Prepare a task and choose the inference interface

Each static task supplies user content and structured function documentation: names, descriptions, parameter schemas, required parameters, and, where available, type or default information. The evaluator also has reference calls, but these are not part of the model's task input.

BFCL distinguishes two interfaces:

- **Native function calling, labeled FC.** Function definitions are passed through the model provider's tool/function schema, and the handler decodes the provider's structured tool-call output.
- **Prompting, labeled Prompt.** Function definitions and formatting instructions are supplied as text. The model is asked to return a list of Python-like calls, which must then be parsed.

These labels describe the inference interface. They do not, by themselves, imply separately trained model weights. A provider may expose different capabilities through its native tool channel, and an adapter may support some call patterns but not others.

The [pinned prompting templates](https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/constants/default_prompts.py) prescribe call-only output and document how to handle tasks that cannot be completed. Formatting is operationally important: a model that reasons correctly but emits an unparseable representation may still fail the test.

The following reconstruction separates model generation from the three main checking paths:

```mermaid
flowchart TD
    A["Task: user messages, tool schemas, optional initial state"] --> B["Model adapter: native FC or prompting"]
    B --> C["Decode output into calls or final text"]
    C --> D{"Task family"}
    D --> E["Static: validate names, keys, types, values"]
    E --> F["Match every required call; check abstention"]
    D --> G["Stateful: run calls in simulated APIs"]
    G --> H["Compare public state and tool-response evidence"]
    H --> I["Require every user turn to pass"]
    D --> J["Agentic: web, memory, or SQL workflow"]
    J --> K["Check task answer under version-specific rules"]
    F --> L["Per-category accuracy"]
    I --> L
    K --> L
    L --> M["Version-specific aggregation and reporting"]
```

This is an explanatory data-flow diagram, not an assertion that the repository uses one identical handler for every provider or task family.

### 2. Parse static predictions without treating parsing as execution

For AST evaluation, BFCL converts the model's output into function names and argument structures. Python-like call syntax can be parsed without actually invoking the named function. Java and JavaScript cases have language-specific conversion and type handling, including Tree-sitter-based parsing paths.

This is structurally different from checking whether an expected string appears somewhere in the response. A function identifier and its arguments must be extracted into the right representation. Conversely, AST matching is also weaker than full program equivalence: two mathematically equivalent expressions are not automatically interchangeable, and an accepted argument is accepted under the reference's normalization rules, not because the evaluator has proved arbitrary semantic equivalence.

![Figure 2: single-turn examples show selection among multiple functions, parallel calls, and abstention when no suitable function is available.](_assets/benchmark_2025_bfcl/single-turn-scenarios.png)

*Original paper Figure 2, cropped from the proceedings PDF. The panels distinguish choosing among functions, making several calls, and declining a request unsupported by the supplied tool. These examples explain why the static suite measures both call construction and relevance.*

### 3. Validate one call's name, parameters, types, and values

The [pinned AST checker](https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/ast_checker.py) implements the following sequence:

1. **Resolve the expected function.** Find its description and compare the predicted name. Some model configurations normalize dotted names to underscore-separated names before comparison; naming behavior is therefore partly adapter-dependent.
2. **Reject missing required arguments.** A call that omits an argument declared required cannot pass by supplying another plausible value elsewhere.
3. **Reject unexpected arguments.** The checker does not automatically ignore extra keys that the function schema did not authorize.
4. **Validate each argument's type.** Type rules depend on the language and schema. In the Python path, an integer can satisfy a float expectation, but a float does not satisfy an integer expectation. A Boolean does not become an integer merely because Python's class hierarchy permits that interpretation.
5. **Compare against acceptable reference values.** Labels can provide alternatives rather than a single serialized call. These alternatives are attached to individual arguments and checked under type-specific rules.
6. **Handle optional absence explicitly.** The acceptable-answer representation can use an empty-string sentinel to permit an optional parameter to be omitted. "Not required by the function" and "every omission is automatically accepted by this test label" are not identical.

Some equivalences are deliberately permissive. In the pinned Python implementation, string normalization lowercases, removes ordinary spaces and the characters `,./-_*^`, and changes single quotes to double quotes. Thus some capitalization, spacing, and punctuation differences disappear. This is not removal of every Unicode or ASCII whitespace character; for example, a tab is not the same as an ordinary space under that routine.

Lists remain order-sensitive. Dictionary key order is irrelevant, but keys and their permitted values still have to satisfy the reference, subject to the label's optional-key representation. Tuples may be converted into lists, a relaxation the implementation itself notes can create false positives. Although the paper describes recursive nested checking, the pinned type checker explicitly supports one nesting level in the relevant nested-type path; do not assume arbitrary-depth structural equivalence.

For example, consider a reference permitting `lookup(city="New York")` and an alternative spelling `"NYC"`. The checker can accept a normalized spelling such as `"new-york"` if it maps to an allowed value, but it does not infer that every geographical alias is valid. Reference construction defines the equivalence class.

![Figure 4: AST matching procedure decomposes a prediction into function and parameter checks and compares structured values with acceptable answers.](_assets/benchmark_2025_bfcl/ast-matching-procedure.png)

*Original paper Figure 4. This figure conveys the intended staged validation. The implementation details above qualify the paper's broad description of nested matching and explain why "AST accuracy" is neither raw string accuracy nor unrestricted semantic accuracy.*

### 4. Match multiple required calls

For parallel categories, correctness is all-or-nothing at the test-entry level. The predicted and required call counts must agree. Each required call needs its own matching predicted occurrence, so one correct call cannot satisfy two identical requirements unless the model actually emitted two occurrences.

A useful idealized specification is

$$
\operatorname{ParallelOK}(\widehat{C},G)=
\mathbf{1}[m=n]\,
\mathbf{1}\!\left[
\exists\pi\in\mathfrak{S}_n:
\bigwedge_{i=1}^{n}
\operatorname{CallOK}(\widehat{c}_{\pi(i)},g_i)
\right].
$$

$G=(g_1,\ldots,g_n)$ is the required call collection, $m$ is the number of predictions, and $\mathfrak{S}_n$ is the set of permutations of $n$ indices. The equation describes complete one-to-one matching without requiring output order.

**Implementation qualification:** the pinned `parallel_function_checker_no_order` uses greedy matching, not a general bipartite-matching solver. It visits reference calls, consumes the first unused prediction that passes, and continues. With distinct acceptable-answer sets this behaves as the intended order-independent comparison, but overlapping alternatives can make the result depend on prediction order. A reference accepting either city followed by a reference accepting only one city can consume the restricted match too early. The equation above is the ideal contract; the greedy implementation is not equivalent to it in every constructed case.

This is also why "parallel" should not be read as a requirement to perform concurrent network execution. The static category concerns a collection of calls whose order need not carry task meaning. It is not a throughput benchmark.

### 5. Use execution where an executable oracle exists

The paper includes executable functions and API-style tasks in addition to AST-only examples. The execution subset covers manually constructed math/physics functions and public API wrappers; it compares evaluated outputs under the benchmark's reference criteria.

Execution can accept different call formulations when they produce the required result, but it has its own limits. Two wrong calls may coincide on a particular input; a live API can change; and running code requires dependencies and isolation. BFCL therefore does not present execution as a universally free or perfectly comprehensive oracle.

![Figure 3: AST and execution accuracies are positively correlated across models on the compared tasks.](_assets/benchmark_2025_bfcl/ast-execution-correlation.png)

*Original paper Figure 3. The trend supports AST matching as a practical scalable proxy on the evaluated distribution. It does not show that AST and execution accept exactly the same examples, nor that the relationship must hold for arbitrary new APIs.*

The [paper's Figure 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/patil25a/patil25a.pdf) assigns 310 examples to execution categories: 100 simple Python, 70 REST, 50 multiple, 50 parallel, and 40 parallel-multiple. These historical execution categories are not active components of the later pinned V4 aggregation described below.

### 6. Separate a user turn from an agent step

In the paper and [V3 release article](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html), a **turn** starts with a new user message. A **step** is an assistant/tool interaction within that turn. Several steps can be necessary to fulfill one user request, and the conversation can then continue with another user request.

The multi-turn suite uses custom APIs in eight domains: vehicle control, trading, travel, filesystem operations, messaging, posting/Twitter-style operations, ticketing, and mathematics (paper Section 3.3). The evaluator controls initial state and can replay a reviewed reference trajectory. This avoids depending entirely on a live external service whose state cannot be reproduced.

The four scored categories are:

| Category | Mechanism and intended failure mode |
|---|---|
| Base | Carry out a sequence of user requests in a stateful environment. Correct calls must use the environment actually reached, not an imagined state or a stale assumption. |
| Missing function | A needed capability is initially unavailable. The model should recognize the limitation rather than fabricate a function; the conversation can subsequently provide the missing tool. |
| Missing parameter | A necessary piece of information is withheld. The model must avoid inventing it and handle the clarification process when the information becomes available. |
| Long context | Additional conversational context makes relevant history harder to retrieve. The underlying action requirements still matter; the task is not scored merely for repeating text from context. |

Each of these four categories has 200 conversations in paper Figure 1 and in the pinned source files. A conversation is the scoring item; the count is not the number of calls or total user messages.

The [pinned base handler](https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/model_handler/base_handler.py) has a step counter and force-termination logic governed by `MAXIMUM_STEP_LIMIT`, whose value is 20. The V3 article describes failure when a turn takes more than 20 steps. Exact boundary behavior belongs to the handler's counter and break condition, so the constant alone should not be interpreted as a universally identical number of model requests for every adapter.

### 7. Check both state changes and response evidence

A state-only check misses read-only tasks. If a user asks for an account balance, doing nothing leaves state unchanged, just as a correct read would. Conversely, a model can produce a plausible-looking response while failing to perform the requested write.

BFCL therefore checks two complementary signals:

- **State checking:** the predicted and reference executions must agree on the relevant environment state. In the pinned checker, comparison follows public attributes of reference API instances and ignores underscore-prefixed private attributes.
- **Response checking:** the model's tool execution must provide the required response evidence. This helps establish that the model performed necessary reads and acquired information rather than merely leaving state untouched.

The [pinned multi-turn checker](https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/multi_turn_eval/multi_turn_checker.py) replays model and reference calls in separate simulated API instances. It accumulates predicted execution responses over earlier turns as well as the current one. Its `response_checker` requires a duplicate-sensitive, unordered subset:

$$
\operatorname{ResponseOK}(\widehat{R}_{\leq t},R_t^\star)
\iff
\forall r,\quad
\operatorname{count}(r,R_t^\star)
\leq
\operatorname{count}(r,\widehat{R}_{\leq t}).
$$

$r$ ranges over response values and $\operatorname{count}(r,R)$ is its multiplicity in response collection $R$. Matching removes one predicted occurrence for each required occurrence, so a single occurrence cannot cover a duplicated requirement.

This is weaker than "the model followed the exact required sequence in the current turn." Response order is not enforced by this helper, extra responses are allowed if other checks permit them, and matching evidence can come from an earlier turn. A method-order checker exists in the source, but its invocation is commented out in the main checker at the pinned revision. Missing-function/parameter cases also have separate no-call/irrelevance checks; one should not replace the full evaluation with the response-subset helper alone.

These details do not make state checking unnecessary or imply that any arbitrary extra action passes. An additional write can change public state and cause failure. They do mean that reproducing the benchmark requires implementing the actual conjunction of checks rather than substituting a generic exact-trajectory comparator.

### 8. Extend the loop to web search, memory, and SQL

The [paper's Sections 3.4 and 4.5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/patil25a/patil25a.pdf) describe three agentic settings:

**Web search.** The model uses search and page-fetch tools to find facts not supplied in the prompt. The system uses DuckDuckGo-backed search and retrieval, with questions designed around relatively recent but sufficiently stable facts. Successful tool use requires selecting a useful search, reading evidence, and returning the answer, not merely issuing any syntactically valid search call.

The later [V4 web-search article](https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html), released 17 July 2025 and updated 20 July, additionally distinguishes search with snippets from a no-snippet condition. Removing snippets tests whether the model actually follows through to fetch and read pages rather than answering from the search summary alone. The pinned score combines these two configurations; that is later release context, not a retroactive change to the paper's reported experiment.

**Memory.** Earlier interactions establish information in persistent memory; later questions are asked with an empty conversational history but access to the memory tools. Across five domains, this separates durable external storage and retrieval from simply rereading prior chat messages (paper Section 3.4). The environment state is prepared before the test query; this is not gradient-based fine-tuning on a user's facts.

The later evaluator scores key-value, vector, and recursive-summary memory configurations. These are separate backend conditions over the memory task, not three disjoint sets that should automatically be added to the physical source-record total. Their scores are averaged hierarchically.

**SQL.** The paper's SQL setting uses function schemas representing SQL operations. The model constructs a query through structured operator calls, which are composed into SQL. It is not simply a free-form SQL-string generation test. Correctness is assessed against the task's required result, but the action interface differs from the text-to-SQL setting discussed in [Spider](dataset_2018_spider.md).

SQL is included in the paper's agentic experiments. It is not an active category in the later pinned V4 score mapping; SQL and the older execution datasets are under the repository's unused-dataset area at that revision. A contemporary V4 overall should therefore not be described as necessarily including the paper's SQL component.

### 9. Do not conflate the paper's agentic answer rule with the later code

The paper's Section 4.5 specifies a dedicated final `answer` field and strict exact matching after normalization, separating an answer from explanatory context. Its description emphasizes lowercase and punctuation normalization.

The [pinned agentic checker](https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/agentic_eval/agentic_checker.py) and [runner](https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/eval_runner.py) implement different acceptance semantics:

1. The runner scans step outputs, tries decoding each as calls, and retains the last non-call or decode-failed message for answer checking.
2. It passes the entire retained message to the checker, rather than extracting only a JSON `answer` field.
3. The checker uses the first element if given a list and converts a non-string value to a string.
4. It lowercases and removes the characters `,./-_*^()` while retaining ordinary spaces; single quotes become double quotes.
5. It tests whether a normalized acceptable answer appears with regular-expression word boundaries in the normalized response.

In symbols, the later rule is approximately

$$
\operatorname{AgentOK}(\widehat{y},A)
=
\mathbf{1}\!\left[
\exists a\in A:
\operatorname{BoundaryContains}\bigl(N(\widehat{y}),N(a)\bigr)
\right],
$$

where $\widehat{y}$ is the selected message, $A$ is the acceptable-answer list, $N$ is this checker's normalization, and `BoundaryContains` is the implemented word-boundary substring search. This is not $N(\widehat{y})=N(a)$.

Consequences include acceptance when an expected answer occurs in surrounding explanation or a serialized `context` field. Conversely, spacing differences can still prevent a match. The checker's docstring claims whitespace removal, but the implementation does not remove spaces. These observations describe the December revision, not evidence that the paper's historical scores were computed with the same rule.

### 10. Compute accuracy, then aggregate according to the release

For a category with $N_k$ scored entries, define

$$
a_k=\frac{1}{N_k}\sum_{i=1}^{N_k} I_{k,i},
$$

where $I_{k,i}$ is the entry's pass/fail indicator. A static entry can contain several calls; a multi-turn entry can contain several turns. Neither becomes several independent successful examples merely because some components are correct.

The choice of aggregation changes the meaning of "overall." For category accuracies $a_1,\ldots,a_K$, an unweighted mean is

$$
\operatorname{Mean}(a_1,\ldots,a_K)=\frac{1}{K}\sum_{k=1}^{K}a_k,
$$

whereas a sample-weighted mean is

$$
\operatorname{WMean}((a_k,N_k)_{k=1}^{K})
=
\frac{\sum_{k=1}^{K}N_k a_k}{\sum_{k=1}^{K}N_k}.
$$

$K$ is the number of categories being combined and $N_k$ is each category's entry count. Equal category weighting and equal example weighting are different when category sizes differ.

The V3 article contains a historical score-composition tree, explicitly marked outdated: non-live single-turn 1,390 examples, live single-turn 2,251, and multi-turn 800, totaling 4,441 physical entries. It labels the live branch weighted and the non-live and multi-turn branches unweighted. This historical V3 composition is distinct from both the paper's expanded suite and the later V4 hierarchy.

The [December aggregation code](https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/eval_runner_helper.py) constructs these summaries:

| Summary | Exact combination at the pinned revision |
|---|---|
| $s_{\mathrm{simple}}$ | Equal mean of Python, Java, and JavaScript static simple accuracies. Thus the languages have equal influence here despite different numbers of source records. |
| $s_{\mathrm{nonlive}}$ | Equal mean of $s_{\mathrm{simple}}$, static multiple, static parallel, and static parallel-multiple. Static irrelevance is handled separately. |
| $s_{\mathrm{live}}$ | Sample-count-weighted mean of the four positive-call crowd AST groups: simple, multiple, parallel, and parallel-multiple. Live relevance and irrelevance are not included in this branch. |
| $s_{\mathrm{irr}}$ | Equal mean of static irrelevance and live irrelevance. It is not the pooled accuracy over all their examples. |
| $s_{\mathrm{multi}}$ | Equal mean of base, missing-function, missing-parameter, and long-context conversation accuracies. |
| $s_{\mathrm{web}}$ | Equal mean of the web-search and no-snippet web-search configurations. |
| $s_{\mathrm{memory}}$ | Equal mean of key-value, vector, and recursive-summary memory configurations. |
| $s_{\mathrm{agent}}$ | Equal mean of $s_{\mathrm{web}}$ and $s_{\mathrm{memory}}$. |

All $s$ values are normalized accuracies. The final score is

$$
s_{\mathrm{overall}}
=0.10s_{\mathrm{nonlive}}
+0.10s_{\mathrm{live}}
+0.10s_{\mathrm{irr}}
+0.30s_{\mathrm{multi}}
+0.40s_{\mathrm{agent}}.
$$

This fixes 40% of the weight on the agentic branch and 30% on multi-turn, irrespective of how many physical source records those branches contain. Live relevance is displayed separately but is not in this final expression; format sensitivity is also non-scoring.

**Website/code discrepancy:** the live leaderboard's generic explanation calls overall accuracy an "unweighted average of all sub-categories." That is not a complete description of this fixed-weight, hierarchical implementation. For reproducibility, use the actual pinned code and record the score version rather than deriving a flat average from the website label.

Missing categories also need care. The helper represents an unevaluated category with numeric accuracy zero and display value `N/A`; the numeric zero can remain in aggregation while the display is suppressed. An incomplete evaluation is therefore not necessarily reweighted over only the completed tasks.

The later formula is documented to explain the code, **not** to reconstruct Table 1's historical overall column. Applying it to those earlier component scores would combine incompatible benchmark snapshots.

## Training / data

### BFCL is an evaluation suite, not a new pretrained model

The paper does not train a new foundation model or propose a new optimizer, pretraining loss, or parameter architecture. It evaluates existing models through standardized adapters. Consequently there is no BFCL pretraining token budget, learning-rate schedule, or GPU training budget to reproduce.

The substantial construction work lies in collecting tool definitions, generating and reviewing requests, building executable environments, and specifying references. Model training and benchmark creation should not be conflated simply because an LLM helps synthesize some examples.

### Static functions and controlled augmentation

The [paper's Appendix E](https://raw.githubusercontent.com/mlresearch/v267/main/assets/patil25a/patil25a.pdf) describes collecting functions from highly starred GitHub repositories, including the top 100 repositories considered for Python, Java, and JavaScript. The pipeline extracts function names, documentation, parameter types, and defaults into a common schema. It excludes trivial functions and functions with fewer than two parameters, excluding `self`, before constructing realistic user queries.

Executable cases additionally use manually authored math/physics functions and public API wrappers. The AST-only collection does not require every extracted repository function to be executable in the benchmark's environment.

Starting from a usable request and function specification, augmentation changes the task structure:

- **More invocations of the same function** create parallel tasks. Correctness requires covering all requested instances, not repeating one answer.
- **Distractor functions** create multiple-choice tool selection. The correct function remains available, but its presence is no longer sufficient to identify it.
- **Combined requests and documentation** create parallel-multiple tasks. The model must resolve both relevant function choice and multiple invocations.
- **Removed required information** creates situations where an unsupported parameter should not be guessed. In a conversation, a later clarification can provide it.
- **Removed relevant functions** creates situations where the desired action is unavailable. The intended behavior is abstention or an appropriate limitation response, not invention of a new API.

These manipulations give interpretable failure categories, but their regularities may also be learnable. Strong performance on synthetic combinations does not establish coverage of every real deployment's tool distributions.

### Crowdsourced requests and contamination controls

Appendix E reports **64,517 requests collected from 26 February to 1 April 2024** through the public endpoint. The paper describes deduplicating function documentation and queries using ROUGE-L and OpenAI embeddings, removing known public-test examples, making minimal human edits, and replacing sensitive information with placeholders. This collection period is historical; "live" in the dataset name does not mean every evaluation queries newly collected users.

The resulting benchmark exposes broader variation in prompt style, tool documentation, and candidate-tool count than a uniform synthetic generator. However, deduplication depends on similarity thresholds and the public tests known to the curators. It is not proof that every model's training corpus is disjoint from the benchmark.

There is a source inconsistency: the introduction says "more than 67,000" real-world queries, while Appendix E gives 64,517 for the dated collection. These should be reported as differing source descriptions rather than silently rounded into one supposedly exact figure.

### Multi-turn task generation and review

The paper generates multi-turn tasks from API dependency relationships using GPT-4o-0806 and Persona Hub personas (Appendix E). Dependencies make later actions require information or state produced by earlier actions. Personas diversify user intent and phrasing instead of making every conversation a mechanical sequence of isolated commands.

Experts review trajectories, and API implementations have unit tests. The benchmark stores initial configurations and executable reference actions, allowing the evaluator to compare outcomes rather than rely exclusively on a natural-language success judgment. This still leaves the simulator and references as part of the specification: a bug or omitted state variable can change what counts as success.

### Dataset size is release-specific

![Figure 1: dataset composition separates static AST and execution tasks, crowdsourced tasks, multi-turn tasks, and agentic tasks.](_assets/benchmark_2025_bfcl/dataset-composition.png)

*Original paper Figure 1. Its displayed branches sum to 5,051 entries, which does not equal the introduction's stated 5,551. The table below preserves the figure's actual component counts instead of inventing a reconciliation.*

| Component | Paper Figure 1 counts | Interpretation |
|---|---|---|
| Static single-turn | 1,700 = 1,150 AST + 310 execution + 240 irrelevance | AST simple includes Python 400, Java 100, and JavaScript 50; the other three AST groups each contain 200. Execution includes the REST subset described above. |
| Crowdsourced | 2,251 = 1,351 AST + 18 relevance + 882 irrelevance | The AST branches are simple 258, multiple 1,053, parallel 16, and parallel-multiple 24. Category imbalance affects pooled accuracy. |
| Multi-turn | 800 = four categories of 200 | These are conversations, not individual tool calls. The introduction instead mentions 1,000 multi-turn queries. |
| Agentic | 300 = web search 100 + memory 100 + SQL 100 | These are the paper figure's counts, not a description of every later memory/backend configuration. |
| Total displayed in the figure | 5,051 | The introduction states 5,551 total. The original V1 article also describes an earlier 2,000-example suite; it is another release, not an extra branch to add here. |

For comparison, a direct audit of the **19 active source files at the December pin** gives the following physical-record counts:

| Pinned source group | Records | Difference from the paper figure |
|---|---:|---|
| Static positive-call AST | 1,150 | Same displayed AST category counts: Python 400, Java 100, JavaScript 50, and three groups of 200. |
| Static irrelevance | 240 | Combined with positive AST, the active non-live source has 1,390 records; historical execution examples are not part of this active mapping. |
| Crowd positive-call AST | 1,351 | Simple 258, multiple 1,053, parallel 16, parallel-multiple 24. |
| Crowd relevance | 16 | The paper figure shows 18. |
| Crowd irrelevance | 884 | The paper figure shows 882; the crowd total remains 2,251. Four of these records have no supplied functions. |
| Multi-turn | 800 | Four files of 200 conversations. |
| Web search | 100 | Source questions are reused across snippet configurations. |
| Memory | 155 | Source entries are reused across memory backend configurations; the figure shows an earlier 100. |
| Total physical source rows | 4,696 | This is neither the paper figure's total nor the number of all configured evaluation runs after reuse and prerequisites. |

These counts can be reproduced from the pinned [data directory](https://github.com/ShishirPatil/gorilla/tree/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/data) and [category mapping](https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/constants/category_mapping.py). They are an implementation audit, not a correction applied retrospectively to the paper.

### Reproduction settings that should accompany a score

A useful reproduction record includes the dataset and evaluator commit, model snapshot, provider or local serving stack, FC versus Prompt mode, output budget, generation parameters, parser/adapter version, category selection, prerequisite state, and aggregation function. For web tasks, external service and retrieval behavior also matter.

The pinned [generation entry point](https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/_llm_response_generation.py) defaults to temperature **0.001**. A handler constructed with temperature zero during evaluation/decoding should not be mistaken for the generation configuration that produced every result. Output budgets and provider details live in model-specific handlers; there is no single universal BFCL generation length that can safely be assumed for all models and releases.

For memory, preserve the prerequisite state and backend configuration as well as the final query. For multi-turn, preserve both initial API state and the full interaction. A CSV containing only final pass/fail values is insufficient to reconstruct why a trajectory passed.

## Results

### Reading the historical comparison

All model accuracies in the next four tables are **percentages from the paper's Table 1**, not a current leaderboard scrape. Model snapshots and mode labels are preserved. The selection includes the top displayed model, compact models, and interface contrasts that expose qualitatively different failure modes; it is not the entire ranking.

Table 1 contains some repeated identical model labels with different later columns elsewhere in the full table. The rows selected here are identified explicitly rather than silently deduplicating the entire table into a new leaderboard.

### Static calling can look strong while overall reliability remains modest

The AST columns below are the paper's static columns; "AST simple" is the paper's combined simple column rather than a new per-language reconstruction.

| Model / mode | Overall | AST simple | AST multiple | AST parallel | AST parallel-multiple |
|---|---:|---:|---:|---:|---:|
| gpt-4o-2024-11-20 (Prompt) | 66.4 | 79.4 | 95.5 | 94.0 | 83.5 |
| gpt-4o-2024-11-20 (FC) | 65.8 | 77.2 | 93.5 | 93.0 | 86.0 |
| GPT-4o-mini-2024-07-18 (FC) | 60.6 | 74.8 | 92.0 | 90.0 | 84.0 |
| o1-2024-12-17 (Prompt) | 59.1 | 72.7 | 93.5 | 91.5 | 85.0 |
| Qwen2.5-72B-Instruct (Prompt) | 57.0 | 80.2 | 97.5 | 93.5 | 92.0 |
| ToolACE-2-8B (FC) | 56.6 | 75.3 | 92.5 | 92.5 | 90.0 |
| Qwen2.5-32B-Instruct (FC) | 55.6 | 72.8 | 94.0 | 93.5 | 88.5 |
| Claude-3.5-Sonnet-20241022 (FC) | 53.8 | 78.8 | 94.5 | 3.5 | 5.0 |
| o1-2024-12-17 (FC) | 52.8 | 67.9 | 93.0 | 0.0 | 0.0 |
| Claude-3.5-Sonnet-20241022 (Prompt) | 49.4 | 81.4 | 92.0 | 70.5 | 46.0 |

*Source: paper Table 1. Every row reports that table's overall, not the later V4 formula.*

Two conclusions are more informative than the ranking alone. First, Qwen2.5-72B's strong static multiple/parallel columns coexist with a substantially lower overall score. Second, near-zero parallel FC values for some models contrast with much stronger prompting-mode values for the same named snapshot. This is evidence that interface and exposed tool-call support are part of the measured system, not just incidental formatting.

It would be misleading to conclude from such an FC zero that the underlying model cannot reason about two requests in ordinary text. The benchmark measures the configured model-plus-interface path.

### Crowd inputs add distribution shift and unequal category sizes

| Model / mode | Crowd simple | Crowd multiple | Crowd parallel | Crowd parallel-multiple | Irrelevance | Relevance |
|---|---:|---:|---:|---:|---:|---:|
| gpt-4o-2024-11-20 (Prompt) | 84.9 | 79.8 | 87.5 | 75.0 | 83.8 | 83.3 |
| gpt-4o-2024-11-20 (FC) | 81.4 | 78.8 | 87.5 | 75.0 | 83.1 | 83.3 |
| GPT-4o-mini-2024-07-18 (FC) | 78.7 | 76.2 | 87.5 | 70.8 | 74.7 | 83.3 |
| o1-2024-12-17 (Prompt) | 82.9 | 76.5 | 81.2 | 75.0 | 87.8 | 72.2 |
| Qwen2.5-72B-Instruct (Prompt) | 85.3 | 82.1 | 62.5 | 75.0 | 72.8 | 100.0 |
| ToolACE-2-8B (FC) | 70.9 | 79.0 | 81.2 | 54.2 | 90.1 | 72.2 |
| Qwen2.5-32B-Instruct (FC) | 80.2 | 80.1 | 43.8 | 62.5 | 81.9 | 64.7 |
| Claude-3.5-Sonnet-20241022 (FC) | 84.1 | 82.0 | 25.0 | 20.8 | 74.0 | 77.8 |
| o1-2024-12-17 (FC) | 81.8 | 79.0 | 0.0 | 0.0 | 82.0 | 72.2 |
| Claude-3.5-Sonnet-20241022 (Prompt) | 86.8 | 80.1 | 81.2 | 45.8 | 64.4 | 77.8 |

*Source: paper Table 1, crowdsourced AST columns and the table's irrelevance/relevance columns. The latter are reported as presented in the table, not recomputed from later category files.*

The small parallel and relevance groups in Figure 1 make some percentages coarse-grained. A reported 100% on relevance is not evidence that every out-of-distribution request will trigger the right tool. Likewise, the 1,053-example crowd multiple group dominates a sample-weighted mean much more than the 16-example parallel group.

### Multi-turn and memory expose a different bottleneck

| Model / mode | Base | Missing functions | Missing parameters | Long context | Web search | Memory | SQL |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-4o-2024-11-20 (Prompt) | 59.0 | 41.0 | 35.5 | 55.0 | 64.0 | 6.0 | 78.0 |
| gpt-4o-2024-11-20 (FC) | 62.5 | 6.0 | 37.5 | 58.0 | 82.0 | 0.0 | 81.0 |
| GPT-4o-mini-2024-07-18 (FC) | 47.5 | 19.5 | 29.0 | 40.5 | 78.0 | 6.0 | 66.0 |
| o1-2024-12-17 (Prompt) | 50.5 | 0.5 | 48.5 | 44.5 | 5.0 | 12.0 | 91.0 |
| Qwen2.5-72B-Instruct (Prompt) | 24.5 | 20.0 | 15.5 | 12.0 | 54.0 | 8.0 | 70.0 |
| ToolACE-2-8B (FC) | 48.5 | 29.0 | 28.0 | 42.0 | 25.0 | 2.0 | 37.0 |
| Qwen2.5-32B-Instruct (FC) | 29.5 | 25.5 | 20.5 | 13.5 | 53.0 | 4.0 | 45.0 |
| Claude-3.5-Sonnet-20241022 (FC) | 55.0 | 19.0 | 42.5 | 47.5 | 74.0 | 4.0 | 60.0 |
| o1-2024-12-17 (FC) | 52.5 | 38.0 | 30.5 | 43.0 | 48.0 | 12.0 | 83.0 |
| Claude-3.5-Sonnet-20241022 (Prompt) | 9.0 | 5.5 | 5.0 | 10.5 | 68.0 | 0.0 | 60.0 |

*Source: paper Table 1. Base through long context are multi-turn conversation accuracies; web search through SQL are the paper's agentic columns.*

The GPT-4o comparison makes the interaction especially clear: native FC is better on base multi-turn and web search in this table, yet its missing-function score is 6.0%, versus 41.0% under prompting. Prompting is therefore not uniformly better, nor is FC. Handling unavailable tools is a separate capability from constructing calls to tools that are present.

Memory scores remain low across these selected systems, including systems that are strong in SQL or static calling. For example, o1 prompting reports 91.0% SQL but 12.0% memory, and GPT-4o FC reports 81.0% SQL but 0.0% memory (Table 1). These results support the paper's claim that agentic tasks expose unresolved retrieval and workflow problems, not merely residual formatting errors.

The paper's Section 5.6 gives a concrete diagnosis. Models may fragment related facts across too many keys, exhausting storage space and complicating later retrieval. They also guess keys instead of first listing the available keys, even though the key-value store requires exact matches, and may give up after one failed retrieval rather than checking the valid key names. These are memory organization and recovery failures, not evidence that the final question intrinsically requires more parametric knowledge.

### Execution scores and parsing errors qualify the interface comparison

| Model / mode | Execution simple | Execution multiple | Execution parallel | Execution parallel-multiple |
|---|---:|---:|---:|---:|
| gpt-4o-2024-11-20 (Prompt) | 100.0 | 94.0 | 86.0 | 77.5 |
| gpt-4o-2024-11-20 (FC) | 88.3 | 92.0 | 94.0 | 82.5 |
| Qwen2.5-72B-Instruct (Prompt) | 99.3 | 94.0 | 90.0 | 87.5 |

*Source: paper Table 1, execution columns. These are the table's reported simple/execution groupings, not a new claim that every simple function in the full dataset was executed.*

The table again shows no uniform interface winner: GPT-4o prompting leads its FC variant on simple execution here, while FC leads on the two parallel execution columns. Figure 3's AST/execution relationship should be read alongside these category-specific effects.

The paper also reports average decoding-error counts of **412.93 for prompting** versus **182.5 for FC**, out of **4,251** considered examples (Section 5's interface discussion). Its prose calls this about "three times," but the displayed counts imply approximately **2.26 times**. The reproducible observation is that formatting/decoding failures are materially more frequent under prompting in that analysis, not an exact threefold ratio.

### Likelihood disparity is a contamination signal, not a proof

The paper compares token perplexity and character-normalized negative log likelihood on the original single-turn and crowdsourced distributions (Tables 2 and 3). Lower likelihood loss can indicate familiarity, but differences can also result from difficulty, vocabulary, tool-document style, sequence length, or the evaluated model's domain fit.

For intuition, standard token negative log likelihood and perplexity can be written as

$$
\operatorname{NLL}_{\mathrm{tok}}(x)
=-\frac{1}{L}\sum_{j=1}^{L}\log p_\theta(x_j\mid x_{<j}),
\qquad
\operatorname{PPL}(x)=\exp\!\left(\operatorname{NLL}_{\mathrm{tok}}(x)\right).
$$

Here $x_1,\ldots,x_L$ are the scored tokens, $L$ is their count, and $p_\theta$ is the evaluated model's next-token distribution. A character-normalized version divides the total negative log likelihood by a character count $M$:

$$
\operatorname{CharNLL}(x)
=-\frac{1}{M}\sum_{j=1}^{L}\log p_\theta(x_j\mid x_{<j}).
$$

These are explanatory standard definitions. The paper does not fully specify every scoring-segment and averaging detail necessary to reconstruct the reported tables solely from these equations.

| Model as labeled in Tables 2-3 | Static PPL | Crowd PPL | Static CharNLL | Crowd CharNLL |
|---|---:|---:|---:|---:|
| Llama2-7B | 3.47 | 2.56 | 0.344 | 0.264 |
| Openfunctions-v2 | 3.09 | 2.49 | 0.295 | 0.239 |
| CodeLlama-7B | 3.45 | 2.49 | 0.342 | 0.256 |
| Meta-Llama-3 8B | 3.58 | 2.63 | 0.322 | 0.245 |
| Mistral-7B | 4.39 | 2.92 | 0.404 | 0.295 |
| Functionary-7B | 3.81 | 2.73 | 0.337 | 0.254 |
| Salesforce xLAM-7B | 3.67 | 5.09 | 0.340 | 0.427 |

*Sources: paper Table 2 for PPL and Table 3 for CharNLL. The capitalization/spacing here follows the table labels where practicable rather than implying identical tokenizers or training corpora.*

Most listed models assign lower loss to crowd data than to static data, whereas xLAM reverses that pattern in both metrics. The paper interprets such distributional asymmetry as a warning about benchmark familiarity or overfitting. This is a useful diagnostic hypothesis, but it does not identify a particular training example or establish that a model was trained on the BFCL test set.

### Error analysis distinguishes measurement from diagnosis

The paper and V3 article categorize deterministic failures such as empty turns, state mismatches, response mismatches, force termination, and API errors. These categories describe what the evaluator observed, not necessarily why the model made the mistake.

For deeper attribution, the authors also use LLM-as-judge analysis of failed trajectories, including failures to understand environment state, user requests, or tool documentation. Environment-state misunderstanding is highlighted as the most common high-level issue. Thus "BFCL uses deterministic correctness checks" is a fair summary of the main evaluation design, but "BFCL never uses LLM judging anywhere" would be false: judge models appear in diagnostic analysis, not as the primary tool-call correctness oracle.

## Limitations & follow-ups

### An evaluator's accepted equivalences are part of the benchmark

AST matching avoids arbitrary execution but depends on curated acceptable values and normalization. It can reject a genuinely equivalent argument not included in those values, or accept differences that normalization erases even when a particular API treats them as meaningful. Ordered list matching, tuple/list relaxation, one-level nested checking, and greedy call assignment are implementation choices with consequences, not universal facts about tool semantics.

State-plus-response evaluation is richer than AST matching but still partial. Only represented public state is checked, and the later response checker accepts unordered evidence accumulated across turns. Side effects outside the simulator, omitted attributes, or semantic requirements absent from the reference cannot be inferred automatically by the score.

Agentic answer checking adds another layer. The paper's exact-field description and the later code's whole-message substring test should not be used interchangeably. A future result is more reproducible when it records the exact answer extractor and normalization routine, not just the word "exact match."

### Version drift limits direct score comparisons

V1, V2, V3, the ICML paper, and V4 refer to evolving data and scoring designs. The paper itself has unreconciled count descriptions, while later code changes relevance counts, memory records, active categories, and score weights. Reusing the same "BFCL" label does not make all of those numbers directly comparable.

The [V2 article](https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html) develops the crowd-data direction; [V3](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html) adds the multi-turn emphasis; and [V4's web-search article](https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html) extends agentic evaluation. These release documents are useful evolutionary sources, but their pages may be updated later and should not be treated as immutable substitutes for a pinned code/data snapshot.

### Interface, environment, and cost are confounders as well as system properties

A provider's tool interface can restrict parallel calling or impose a schema format. An adapter, parser, token budget, or step limit can change whether a capable model completes a task. These are real deployment properties, but they prevent interpreting every score difference as a pure difference in internal reasoning ability.

Web evaluation additionally depends on search results, page availability, and retrieval behavior. Memory evaluation depends on what was stored, how it was summarized or indexed, and what the retrieval API exposes. Simulated multi-turn APIs improve repeatability at the cost of representing only a subset of real environments.

The benchmark can report cost and latency, but provider pricing, serving hardware, batching, retrieval, and retries must be controlled before treating these as intrinsic model constants. A successful short trajectory and an equally successful long trajectory may have the same accuracy but very different operational value.

### Accuracy does not establish safe autonomous deployment

An all-turn metric usefully penalizes incomplete conversations, but the chosen reference does not cover every undesirable action, privacy obligation, authorization boundary, or recovery requirement in a deployed system. Strong BFCL performance should complement, not replace, application-specific validation, least-privilege tool design, isolation, and human approval for consequential operations.

The main scientific takeaway is narrower and stronger: function-call formatting is only the first layer of tool use. Reliable action additionally requires recognizing missing capabilities or information, tracking state, using retrieved evidence, and retaining the right memory. BFCL makes those distinctions measurable, provided its versions and checkers are kept explicit.

For related evaluation perspectives, [IFEval](benchmark_2023_ifeval.md) isolates verifiable instruction constraints, [Spider](dataset_2018_spider.md) develops structured database-query evaluation, and [Arena-Hard](benchmark_2024_arena-hard.md) illustrates preference-oriented judging and its different sources of uncertainty. None is a drop-in replacement for the others.

## Links

- **arXiv:** No verified arXiv entry found for this title; no identifier is inferred. Use the official proceedings source below.
- **Official article:** [ICML 2025 / PMLR venue page, abstract, metadata, and BibTeX](https://proceedings.mlr.press/v267/patil25a.html) and [full proceedings PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/patil25a/patil25a.pdf).
- **Code:** [BFCL in the Gorilla repository](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard).
- **Pinned implementation:** [17 December 2025 evaluator and data](https://github.com/ShishirPatil/gorilla/tree/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard). See its [AST checker](https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/ast_checker.py), [multi-turn checker](https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/multi_turn_eval/multi_turn_checker.py), [agentic checker](https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/agentic_eval/agentic_checker.py), and [aggregation helpers](https://github.com/ShishirPatil/gorilla/blob/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/eval_runner_helper.py).
- **Hugging Face:** [Berkeley Function Calling Leaderboard dataset](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard).
- **Project page:** [Live leaderboard, with changing results and evaluator-version information](https://gorilla.cs.berkeley.edu/leaderboard.html).
- **Results repository:** [BFCL-Result](https://github.com/HuanzhiMao/BFCL-Result).
- **Release articles:** [V1: static function-calling design](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html); [V2: crowdsourced live evaluation](https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html); [V3: multi-turn evaluation](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html); [V4: web-search evaluation](https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html).
- **Talks / videos:** No separately verified talk used as a source.
- **OpenReview / venue page:** [Official PMLR proceedings record](https://proceedings.mlr.press/v267/patil25a.html).
- **Papers-with-Code:** No separately verified listing used.
- **Related recaps:** [IFEval](benchmark_2023_ifeval.md), [Spider](dataset_2018_spider.md), and [Arena-Hard](benchmark_2024_arena-hard.md).
- **BibTeX:**

```bibtex
@InProceedings{pmlr-v267-patil25a,
  title = {The Berkeley Function Calling Leaderboard (BFCL):
           From Tool Use to Agentic Evaluation of Large Language Models},
  author = {Patil, Shishir G and Mao, Huanzhi and Yan, Fanjia and
            Ji, Charlie Cheng-Jie and Suresh, Vishnu and Stoica, Ion and
            Gonzalez, Joseph E.},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning},
  pages = {48371--48392},
  year = {2025},
  volume = {267},
  series = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url = {https://proceedings.mlr.press/v267/patil25a.html}
}
```
