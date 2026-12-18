# Codex and HumanEval: Evaluating Language Models Trained on Code - Chen et al., 2021

> **arXiv:** [2107.03374v2](https://arxiv.org/abs/2107.03374v2), revised 14 July 2021; first posted 7 July 2021.
> **Venue:** arXiv technical report.
> **Authors / affiliations:** Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, and collaborators; OpenAI, with Anthropic and Zipline affiliations for work performed at OpenAI.
> **Sources:** [versioned HTML](https://arxiv.org/html/2107.03374v2), [versioned PDF](https://arxiv.org/pdf/2107.03374v2), and [official HumanEval snapshot b9453e8](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf). The report studies the original research Codex models, not later products reusing the Codex name. The production version powering GitHub Copilot was distinct. Equations below distinguish the paper's estimator and fitted loss law from explanatory formalizations of its training and ranking procedures.

## TL;DR

**Codex** specializes GPT models for Python by training on a filtered **159 GB** GitHub corpus, while **HumanEval** evaluates function generation through **164 hand-written tasks with executable tests**, rather than similarity to a reference implementation (Sections 2-3). Table 1 reports **28.81% pass@1 and 72.31% pass@100** for Codex-12B; the latter means that a set of candidates contains at least one test-passing program, not that an unaided system can reliably select it. Further supervised adaptation, **Codex-S**, reaches the introduction's **37.7% single-sample and 77.5% 100-sample** results, while ranking 100 candidates by mean log probability yields **44.5%** when only one can be returned (introduction and Figure 1). The paper's other enduring contributions are an unbiased pass@k estimator, evidence that sampling temperature should depend on candidate budget, and a detailed account of functional, alignment, and deployment limitations.

## Problem & motivation

### Textual similarity is not program correctness

A program can implement a specification through loops, comprehensions, recursion, library functions, or other algorithms. Low overlap with one reference implementation does not make it incorrect. Conversely, changing one operator in an otherwise identical implementation can invalidate its behavior.

This makes exact code matching and BLEU incomplete metrics for synthesis. The paper instead asks whether generated code passes a task's tests. This is closer to the software-engineering notion of satisfying a behavioral specification, although finite tests are not a proof of correctness on every input.

The study targets **function synthesis from a function signature and natural-language docstring**. It does not evaluate arbitrary repository modifications, dependency management, long-running software maintenance, or an autonomous development agent.

### Why build a new benchmark?

The models train on a large fraction of public Python code. Existing programming-contest problems often have solutions mirrored in public repositories, so merely holding out the original contest website does not make evaluation contamination-free.

HumanEval therefore uses hand-written tasks that were not programmatically copied from existing sources. Each includes a signature, docstring, reference body, and tests. The problems cover language understanding, simple mathematics, algorithms, and reasoning; some resemble easy programming-interview questions.

Hand-writing mitigates one source of overlap, but is not a guarantee of conceptual novelty. The paper makes this qualification in Figure 2. Once released publicly, HumanEval also becomes available to future training corpora; its original provenance does not establish that later models have never seen it.

### Why evaluate multiple samples?

Code generation is probabilistic. A model may assign appreciable probability to a correct implementation without making it its most likely output. Sampling more candidates can expose useful solutions that one greedy or low-temperature completion misses.

However, two operational questions differ:

1. **Can the generator produce a correct candidate within a budget?**
2. **Can the system select one correct candidate without access to the hidden tests?**

Pass@k addresses the first. Ranking by model likelihood or by a separate docstring model addresses the second. Treating them as the same capability exaggerates what the benchmark demonstrates.

## Key idea

### Evaluate behavior, not a reference code string

For task $i$, let $x_i$ be the prompt, $T_i$ the test suite, and $y_{ij}$ the $j$th generated function-body completion. Define

$$
z_{ij}=\mathbf{1}\!\left[
  \operatorname{Run}(x_i+y_{ij},T_i)=\text{pass}
\right].
$$

A candidate succeeds only if execution finishes under the evaluation constraints and passes the tests. A syntax error, runtime error, failed assertion, or timeout is not a successful candidate.

The plus sign here means textual concatenation, not a numerical operation. Tests and the designated entry-point call are also appended by the evaluator. The reference body is not needed to compare a candidate's source text.

### Pass@k is a probability over candidate sets

If a fixed sampling policy independently produces a successful completion for task $i$ with probability $p_i$, the probability that at least one of $k$ samples succeeds is

$$
q_i(k)=1-(1-p_i)^k.
$$

For $M$ tasks, the target metric is

$$
\operatorname{pass@}k
=\frac{1}{M}\sum_{i=1}^{M}q_i(k).
$$

Here $M=164$ for the main HumanEval evaluation. Percentages in the results multiply this probability by 100.

The independence assumption concerns repeated draws from the same fixed generation policy. Repeating a deterministic greedy output adds no diversity or per-task benefit from a larger budget. Adaptive repair using test feedback or a changing temperature schedule are different procedures and must not be silently treated as the same fixed-policy experiment.

### Estimate it from more than k completions

The paper generates $n\ge k$ completions per task, counts $c$ that pass all tests, and estimates the task's pass probability with

$$
\widehat q(k)
=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}.
$$

This is Equation 1. The numerator counts all-failing subsets of size $k$; the denominator counts all size-$k$ subsets of the sampled pool. If $n-c<k$, every such subset contains a passing candidate, and the estimate is 1.

The reported estimator averages these task-level quantities:

$$
\widehat{\operatorname{pass@}k}
=\frac{1}{M}\sum_{i=1}^{M}
\left[
1-\frac{\binom{n_i-c_i}{k}}{\binom{n_i}{k}}
\right].
$$

The main experiments use **$n=200$ samples per task and $k\le100$** (Section 2.1). Consequently pass@100 is generally estimated using 200 actual samples, not necessarily measured by drawing exactly 100 once.

This is an unbiased estimator for a fixed sampling distribution under independent sampling; it is not a guarantee of zero variance or freedom from temperature-selection bias.

## How it works

### 1. Build the HumanEval task interface

Section 2.2 specifies **164 hand-written problems** with **7.7 tests per problem on average**. A task contains a function signature and docstring, sometimes imports or other prompt context, a reference solution, and a test function.

The official JSONL record fields are:

| Field | Role |
|---|---|
| `task_id` | Stable task identifier used to associate generated completions with problems. |
| `prompt` | Text provided to the model, including the signature, docstring, and any supplied context. |
| `canonical_solution` | Reference implementation used for dataset documentation and analysis, not a required exact string to reproduce. |
| `test` | Executable checks for the candidate function. |
| `entry_point` | Function name passed to the test routine. |

The inspected release contains all 164 unique task IDs with nonempty prompt, reference, test, and entry-point fields. That structural check does not establish that its tests are byte-identical to every internal version used in 2021.

A sample file contains one JSON object per line:

```json
{"task_id": "HumanEval/0", "completion": "    <generated function body>\n"}
```

The angle-bracket text is a placeholder, not runnable Python. The `completion` field contains only newly generated text: not the prompt again, not a Markdown code fence, and not an explanation outside the function.

HumanEval is an evaluation set, not a new supervised training/test split. Codex-S's separate training tasks are described below.

### 2. Continue a GPT-style decoder model

Codex is an autoregressive GPT-family Transformer specialized on code. Given the prompt and previous generated tokens, it predicts the next token:

$$
p_\theta(y\mid x)
=\prod_{t=1}^{L}p_\theta(y_t\mid x,y_{<t}).
$$

Here $\theta$ denotes model parameters, $L$ completion length, and $y_{<t}$ the preceding completion tokens.

For an illustrative batch size $B$, sequence length $S$, hidden width $d$, and vocabulary size $V$, the ordinary decoder computation maps token IDs of shape $B\times S$ to hidden states $B\times S\times d$ and vocabulary logits $B\times S\times V$, with causal attention. This describes the standard computation, not an additional architecture or numeric configuration introduced by the paper.

The publication does not release a complete checkpoint-and-configuration package sufficient to reconstruct every original model. It reports a family up to 12B parameters and relies on the GPT training setup rather than specifying every architecture detail anew.

### 3. Use a code-aware extension of the text tokenizer

The tokenizer begins with the GPT-3 text tokenizer to retain useful text representations. Runs of whitespace are frequent in source code and inefficient under the original vocabulary, so the authors add tokens for whitespace runs of different lengths.

Section 3.2 reports **approximately 30% fewer tokens** to represent code. This is a tokenization-efficiency result, not a direct 30% improvement in correctness or measured inference latency.

Indentation is semantically important in Python. A reproduction must preserve it when preparing prompts, saving completions, and constructing evaluation programs.

### 4. Sample with a budget-appropriate temperature

The paper uses **nucleus sampling with top-p 0.95** throughout its sampling evaluations (Section 3.2). Temperature rescales the next-token distribution before sampling; a useful formalization is

$$
\pi_\tau(v\mid h)
\propto \exp\!\left(\frac{a_v(h)}{\tau}\right),
$$

where $a_v(h)$ is token $v$'s logit given history $h$, and $\tau>0$ the temperature. Nucleus sampling then restricts sampling to a high-probability token set. A zero-temperature setting denotes greedy decoding rather than substituting zero into this formula.

Low temperature concentrates probability on a few plausible implementations. Higher temperature produces more diverse candidates, which can help when many trials are available.

The stopping strings in Section 3.2 are:

```text
\nclass
\ndef
\n#
\nif
\nprint
```

They stop generation before additional top-level definitions or statements. These are literal strings; indentation can affect whether a sequence matches. Modern chat-style formatting and different stop rules are not automatically equivalent to the original completion protocol.

### 5. Execute the candidate against the tests

The reference harness constructs the program schematically as:

```text
problem.prompt
+ completion
+ newline
+ problem.test
+ newline
+ check(problem.entry_point)
```

`check` is the test routine defined in the task's test code. The evaluator does not grade the natural-language elegance or BLEU score of the completion.

The inspected implementation runs each candidate in a child process with a timeout, temporary working directory, redirected I/O, and a reliability guard. The default requested timeout is **3 seconds**, the default worker count is **4**, and results distinguish passed, timed out, and failed executions. Completion IDs retain association with input rows even when workers finish out of order.

The timeout and dependency environment matter. A correct but slow implementation can fail, and unavailable libraries can make otherwise meaningful code fail. Passing the provided tests still does not establish correctness for all inputs, security, efficiency outside those cases, or compatibility with a real repository.

**Do not run untrusted completions on an ordinary host.** Section 2.3's actual isolation design uses gVisor and network restrictions enforced with eBPF-based firewall rules. A Python child process, timeout, temporary directory, or monkey-patched reliability guard is not a substitute for that boundary; the guard's own docstring explicitly says it is not a security sandbox.

The inspected repository also illustrates why implementation inspection matters: its README says the execution call is deliberately commented out, but the pinned `execution.py` has an active execution call. It additionally uses POSIX signal-timer facilities, so the script is not a ready-made cross-platform sandbox. No benchmark or generated programs need to be executed merely to inspect the metric, dataset schema, or method.

### 6. Compute the estimator stably

Direct evaluation of binomial coefficients can create enormous intermediate integers. Figure 3 and the official implementation instead use

$$
\widehat q(k)=
\begin{cases}
1,&n-c<k,\\[3pt]
1-\displaystyle\prod_{j=n-c+1}^{n}
\left(1-\frac{k}{j}\right),&n-c\ge k.
\end{cases}
$$

The product has $c$ terms. For $c=0$, the empty product is 1, giving an estimate of 0. For $k=1$, the estimate reduces to $c/n$.

A language-independent reconstruction is:

```text
require 1 <= k <= n and 0 <= c <= n
if n - c < k:
    return 1
failure_probability = 1
for j from n - c + 1 through n:
    failure_probability *= 1 - k / j
return 1 - failure_probability
```

This is an explanatory reconstruction of the metric, not a replacement evaluator that executes code.

For the main $n=200$ protocol, $M n=164\times200=32{,}800$ candidate outcomes are needed per generation setting. The official harness accepts variable counts per task, averages task-level estimates equally, requires every task to be attempted, and only reports a requested $k$ if **every task** has at least $k$ samples.

Thus omitting difficult tasks or computing a pooled completion success fraction is not the same metric. Nor should duplicate completions be removed silently: they are genuine draws from the model's sampling distribution and affect its success probability.

### 7. Why the estimator is unbiased

Appendix A models $c\sim\operatorname{Binomial}(n,p)$ for one task. The combinatorial identity

$$
\mathbb{E}\!\left[
\frac{\binom{n-c}{k}}{\binom{n}{k}}
\right]=(1-p)^k
$$

implies

$$
\mathbb{E}[\widehat q(k)]=1-(1-p)^k.
$$

Intuitively, choosing $k$ distinct positions from $n$ independently generated samples is equivalent, before observing them, to examining $k$ independent draws. The estimator averages over all such subsets instead of relying on one noisy subset.

The tempting plug-in alternative,

$$
1-\left(1-\frac{c}{n}\right)^k,
$$

is generally downward biased in finite samples for $k>1$ (Appendix A). For example, with $n=200$, $c=1$, and $k=100$, the paper's estimator is exactly **0.5**, while the plug-in value is approximately **0.3942**. These are illustrative calculations, not model results.

A separate mistake is to insert the **aggregate** pass@1 into $1-(1-p)^k$. Tasks have different $p_i$. If two tasks have success probabilities 0 and 1, their mean pass@2 is 0.5, while transforming their mean pass@1 gives 0.75. Finite-sample plug-in bias and aggregation across heterogeneous tasks are distinct issues.

Unbiasedness also does not survive every additional reporting choice automatically. Selecting the best temperature using the same benchmark can introduce selection optimism, and the 164-task benchmark remains a small sample of possible programming tasks.

### 8. Separate oracle success from sample selection

Given $k$ candidates, pass@k behaves as though an oracle selects a test-passing candidate whenever one exists. Without tests, the system needs another selection rule.

The paper compares:

$$
S_{\mathrm{sum}}(y\mid x)
=\sum_{t=1}^{L}\log p_\theta(y_t\mid x,y_{<t}),
$$

$$
S_{\mathrm{mean}}(y\mid x)
=\frac{1}{L}\sum_{t=1}^{L}\log p_\theta(y_t\mid x,y_{<t}).
$$

The first is sequence log probability, while the second divides by completion length. Ranking by the sum tends to favor short sequences; the mean reduces that length effect. Neither score is a calibrated probability that the program is correct.

A third score uses a code-to-docstring model:

$$
S_{\mathrm{back}}(y,x)
=\log p_{\phi}(d\mid \sigma,y),
$$

where $d$ is the desired docstring, $\sigma$ the function signature, and $\phi$ the parameters of Codex-D. This asks whether the generated program would plausibly be described by the requested specification.

### 9. Overall data and evaluation flow

```mermaid
flowchart TD
    A["GPT-family language model"] --> B["Train on filtered GitHub Python"]
    B --> C["Codex"]
    P["HumanEval signature and docstring"] --> G["Sample candidate function bodies"]
    C --> G
    C --> S["Supervised function-task adaptation"]
    F["Contest tasks and CI-traced functions"] --> Q["Quality and determinism filtering"]
    Q --> S
    S --> CS["Codex-S"]
    CS --> G
    G --> R["Candidate pool"]
    R --> X["Isolated test execution for every candidate"]
    X --> K["Passing count per task"]
    K --> U["Unbiased pass@k estimate"]
    R --> L["Mean-log-probability ranking"]
    L --> O["Return one selected completion"]
    Q --> D["Reverse-order docstring training"]
    D --> CD["Codex-D"]
    CD --> BT["Back-translation ranking alternative"]
    R --> BT
```

*Self-authored reconstruction of Sections 2-5. The test-execution branch measures oracle candidate-set success. The ranking branches describe the harder deployment problem of selecting one answer without hidden tests.*

## Training / data

### GitHub collection and filtering

Section 3.1 reports a collection from **May 2020**, covering **54 million public GitHub repositories**. It contains **179 GB of unique Python files smaller than 1 MB** before further filtering.

Files are removed if likely autogenerated, if average line length exceeds **100**, if maximum line length exceeds **1,000**, or if the proportion of alphanumeric characters is small. The final corpus is **159 GB**.

The paper does not fully specify the autogenerated-file detector, the numerical alphanumeric threshold, or a complete reproducible acquisition manifest. "Unique files" is not a comprehensive statement that near-duplicates, algorithmic overlap, or every future benchmark contaminant have been removed.

### Codex objective and optimization

Code specialization uses the standard causal language-model objective:

$$
\mathcal{L}_{\mathrm{code}}(\theta)
=-\mathbb{E}_{w}\sum_{t=1}^{|w|}
\log p_\theta(w_t\mid w_{<t}),
$$

where $w$ is a tokenized code sequence. The model learns ordinary source-code continuations rather than receiving a reinforcement-learning reward for passing HumanEval tests.

| Setting | Reported value | Source / qualification |
|---|---|---|
| Model family | GPT-derived models up to 12B parameters | Sections 1 and 3. |
| Initialization | GPT language-model checkpoints for subsequent experiments | Section 3.2; initialization converged faster, but did not improve final performance in the comparison described. |
| Code-training budget | 100 billion tokens | Section 3.2. |
| Optimizer | Adam; $\beta_1=0.9$, $\beta_2=0.95$, $\epsilon=10^{-8}$ | Section 3.2. |
| Weight decay coefficient | 0.1 | Section 3.2. |
| Learning rate | Same as the corresponding GPT model | Section 3.2; no complete numeric per-model schedule is supplied here. |
| Schedule | 175-step linear warmup, then cosine decay | Section 3.2. |
| Tokenizer modification | Additional tokens for whitespace runs; approximately 30% fewer code tokens | Section 3.2. |
| Sampling | Top-p 0.95; temperature chosen for the target candidate budget | Sections 3.2-3.3. |

The paper does not provide a complete batch-size, context-length, hardware, and per-run wall-clock manifest sufficient for exact reproduction. Section 7.6 states that GPT-3-12B pretraining used hundreds of petaflop/s-days and that Codex-12B code fine-tuning consumed a similar amount. This is broad compute context, not a precise energy or carbon-footprint measurement.

### Codex-S: adapt to standalone function tasks

Generic repository files contain setup code, class definitions, and many fragments unlike a self-contained docstring-to-function problem. Codex-S adapts the code model to that task distribution through two data sources:

1. **Competitive programming and interview tasks.** Section 4.1 curates **10,000 problems** with descriptions, signatures, and correct solutions. Tests come from examples or additional cases recovered through submissions. Public contest data are not equivalent to the separately hand-written HumanEval evaluation set.
2. **Continuous-integration traces.** Section 4.2 curates approximately **40,000 function problems** by running open-source projects' tests and tracing function inputs and outputs with `sys.setprofile`. Projects use Travis or tox, and PyPI packages are also considered. Captured runtime values become tests where they can be serialized and restored.

The CI route is constrained by functions without suitable inputs/outputs, unserializable objects, project dependencies, and state. It tends to collect useful low-level building blocks and command-line utility functions, complementing the puzzle-like contest problems.

All such project execution requires isolation too. The paper's pipeline used its sandbox; copying the idea is not a reason to run unfamiliar repository test suites directly on a shared machine.

### Quality filtering is model-assisted, not perfect certification

For each curated problem, Section 4.3 samples **100 completions from Codex-12B**. A task is discarded if none passes its tests, and verification is repeated to remove stateful or nondeterministic tasks.

This can filter ambiguous and difficult examples, but also biases the retained distribution toward tasks the filtering model can solve. Successful samples do not prove that the docstring uniquely specifies the tests or that the tests cover every behavior.

The reported 10,000 and approximately 40,000 counts describe the collection routes. The paper does not supply a complete final retained-count and deduplication manifest for the supervised mixture.

### Supervised loss, padding, and learning rate

Let $x$ contain a signature and docstring, and $y$ a reference implementation. The supervised objective is

$$
\mathcal{L}_{S}(\theta)
=-\mathbb{E}_{(x,y)}\sum_{t=1}^{|y|}
\log p_\theta(y_t\mid x,y_{<t}).
$$

Prompt tokens are masked out of the loss. Within a batch, shorter prompts are **left-padded** so the first reference-solution tokens align in context (Section 4.4).

Codex-S uses **one tenth of Codex's learning rate**, retains its schedule, and trains until validation loss plateaus, using **fewer than 10 billion tokens**. This is supervised learning on reference bodies, not HumanEval test-driven fine-tuning.

Section 4.5 selects **temperature 0 for pass@1** and **temperature 1 for pass@100** for Codex-S. These are not the same operating points as the principal Codex temperature examples.

### Codex-D: reverse the direction

Codex-D uses the same curated function tasks but rearranges the example as:

```text
<function signature>
<reference implementation>
<docstring target>
```

Its objective is

$$
\mathcal{L}_{D}(\phi)
=-\mathbb{E}_{(\sigma,y,d)}
\log p_\phi(d\mid \sigma,y),
$$

with autoregressive expansion over docstring tokens implicit. Signature and implementation form the context; the docstring is the supervised target.

Because there is no executable test for whether a description uniquely and accurately specifies a function, Section 5 grades **10 sampled docstrings for each of 164 tasks**, totaling **1,640 docstrings**, by hand at **temperature 0.8**.

Generated tests inside a docstring are ignored for this grading; copying the code body into the docstring does not count as a correct description. Omitting important requirements or hallucinating behavior from the function name are common failures.

### APPS is a separate evaluation protocol

Section 3.5 additionally evaluates on APPS, with **5,000 training and 5,000 test problems**. Unlike HumanEval's function bodies, most APPS tasks require complete programs that read standard input and write standard output.

Codex is **not fine-tuned on APPS** here. The authors append one input/output example as a formatting hint and label this **1-shot**. They sample **1,000 programs per task at temperature 0.6**.

Two result types must be distinguished:

- **Raw pass@k** evaluates candidates without public-test filtering.
- **Filtered pass@k** first uses the **three public input/output examples** to filter sampled candidates, then evaluates against the additional tests. This has a 1,000-generation pool even when the reported filtered metric is pass@1.

The paper also reports timeout-tolerant figures in parentheses, considering programs that fail no test but time out on some. The evaluation timeout is **3 seconds** (Section 3.5). These parenthetical figures are not ordinary strict pass rates and should not be added to them.

The description does not fully specify every empty-filtered-pool or implementation detail needed to reproduce this APPS experiment from the released HumanEval harness alone.

## Results

### Complete Table 1: original HumanEval comparisons

All values below are percentages from **Table 1 of arXiv v2**. They concern the original models and their reported sampling settings, not contemporary systems.

| Model | pass@1 | pass@10 | pass@100 |
|---|---|---|---|
| GPT-Neo 125M | 0.75 | 1.88 | 2.97 |
| GPT-Neo 1.3B | 4.79 | 7.47 | 16.30 |
| GPT-Neo 2.7B | 6.41 | 11.27 | 21.37 |
| GPT-J 6B | 11.62 | 15.74 | 27.74 |
| TabNine | 2.58 | 4.35 | 7.59 |
| Codex 12M | 2.00 | 3.62 | 8.58 |
| Codex 25M | 3.21 | 7.10 | 12.89 |
| Codex 42M | 5.06 | 8.80 | 15.55 |
| Codex 85M | 8.22 | 12.81 | 22.40 |
| Codex 300M | 13.17 | 20.37 | 36.27 |
| Codex 679M | 16.22 | 25.70 | 40.95 |
| Codex 2.5B | 21.36 | 35.42 | 59.50 |
| Codex 12B | 28.81 | 46.81 | 72.31 |

Section 3.4 reports temperature selection over 0.2, 0.4, and 0.8 for GPT-Neo and over 0.2 and 0.8 for GPT-J. It compares GPT-Neo 2.7B roughly with Codex 85M, and GPT-J 6B roughly with Codex 300M, emphasizing the parameter efficiency of code specialization.

These are comparisons of model families with different training corpora and procedures, not controlled parameter-count ablations. The Pile used by GPT-Neo and GPT-J includes approximately **8% GitHub code** (Section 3.4).

For Codex-12B, the gap between the reported pass@1 and pass@100 operating points is **43.50 percentage points**. This does not mean returning one arbitrary answer becomes that much more accurate, nor does it isolate sample count while holding temperature fixed.

### Preserve the paper's inconsistent headline values

| Quantity | Abstract / introduction | Detailed source |
|---|---|---|
| Codex-12B pass@1 | 28.8% | 28.81% in Table 1; ordinary rounding is consistent. |
| Codex-12B pass@100 | 70.2% in the abstract | 72.31% in Table 1; not explained by rounding. |
| GPT-J pass@1 | 11.4% in the abstract and introduction | 11.62% in Table 1 and approximately 11.6% in Section 3.4. |
| GPT baseline | 0% in the abstract | Sections 1 and 3.4 use near-zero language for the family; Figure 1 specifically says GPT-12B solves no problems. |

The report does not explain the first two non-rounding discrepancies. This recap uses Table 1 for its complete model table while retaining the abstract's claims explicitly.

There is a further settings ambiguity: Figure 1's caption says its samples are generated at temperature 0.8, while Sections 3.3 and 4.5 describe separately optimized temperatures for pass@1 and pass@100. The figure's overview values should not be treated as a fully consistent, single-temperature run manifest.

### Scaling and supervised adaptation

![Original paper Figure 1: HumanEval performance across model size, code specialization, supervised adaptation, and candidate selection.](_assets/benchmark_2021_codex-humaneval/codex-overview.png)

*Source: Figure 1. The overview separates GPT, Codex, Codex-S, single-return ranking, and oracle test-based selection. Its headline values and temperature-caption caveat are preserved in the surrounding text.*

The introduction and Figure 1 report:

| System / selection procedure | Success | Interpretation |
|---|---|---|
| Codex 12B, one sample | 28.8% | Rounded original Codex headline. |
| Codex-S 12B, one sample | 37.7% | Additional supervised function-task adaptation. |
| Codex-S 12B, highest mean log probability among 100 samples | 44.5% | One candidate returned without using hidden tests to select it. |
| Codex-S 12B, oracle selection among 100 samples | 77.5% | At least one candidate passes the tests. |

At those reported overview points, supervision improves the one-sample score by **8.9 percentage points**. The gap between mean-log-probability selection and the 100-sample oracle remains **33.0 points**. These derived differences describe those source values; they are not separately measured experiments.

Across model sizes, Section 4.5 reports average Codex-S improvements over Codex of **6.5 points for pass@1** and **15.1 points for pass@100**. Those averages are different statistics from the 12B-only comparison.

Code validation loss also follows a smooth fitted power law. Section 3.3 gives

$$
\mathcal{L}(N)
=\left(\frac{N}{5.92\times10^7}\right)^{-0.13},
$$

where $N$ is the number of **non-embedding parameters** and $\mathcal{L}$ the held-out code cross-entropy loss plotted in Figure 4. This is not a formula for pass@k. The paper separately describes functional performance as sigmoid-like in log parameter count.

### Temperature changes the accuracy-diversity trade-off

![Original paper Figure 5: pass@k at different temperatures and the best temperature as a function of sample budget.](_assets/benchmark_2021_codex-humaneval/sampling-temperature.png)

*Source: Figure 5 and Section 3.3. A concentrated distribution is favorable when only one draw is available; diversity becomes useful when any one of many candidates may succeed.*

For Codex 679M, the reported optimum is **temperature 0.2 for pass@1** and **0.8 for pass@100**. Codex-S instead uses **0 for pass@1 and 1 for pass@100** in Section 4.5.

A pass@1 result at one temperature and a pass@100 result at another therefore cannot be combined to infer a single per-task success distribution. Reporting temperature, top-p, stopping conditions, and candidate count is necessary to make the metric interpretable.

### Ranking helps, but does not close the oracle gap

![Original paper Figure 7: returning one candidate after random, likelihood-based, back-translation, or oracle selection.](_assets/benchmark_2021_codex-humaneval/sample-selection.png)

*Source: Figure 7 and Sections 3.3 and 5. The oracle uses prior knowledge of test outcomes. Mean token log probability is a practical heuristic, not an oracle. Candidate pools here are sampled at temperature 0.8.*

Mean-log-probability ranking beats random selection. Sum-log-probability ranking can be slightly worse than random, illustrating how a length preference can be mistaken for confidence in correctness.

Back-translation with Codex-D also beats random selection but underperforms mean-log-probability ranking and appears to overfit quickly (Section 5). A model's ability to describe code is useful but does not automatically produce a better correctness selector.

Section 4.5 reports that, over candidate counts from 1 to 100, Codex-S's mean-log-probability ranking improves over random selection by an average **11.6 percentage points**, more than two points above the corresponding benefit for Codex. This is an average over ranking settings, not the 44.5% endpoint itself.

### BLEU and execution outcomes are not interchangeable

Section 3.3 and Figure 8 compare BLEU distributions for correct and incorrect Codex-12B completions on four randomly selected tasks at temperature 0.8. The distributions overlap substantially.

The qualitative conclusion is that a high-similarity candidate can still fail tests, while a correct alternative algorithm may look different from the reference. The figure does not provide a universal conversion from BLEU to correctness probability.

### Complete Table 2: APPS transfer

All values are percentages from **Table 2**. Codex uses the 1-shot formatting hint and temperature 0.6. Parentheses reproduce the source's timeout-tolerant figures; GPT-Neo rows are fine-tuned APPS baselines cited by the paper.

| Model / procedure | Introductory | Interview | Competition |
|---|---|---|---|
| GPT-Neo 2.7B, raw pass@1 | 3.90 | 0.57 | 0.00 |
| GPT-Neo 2.7B, raw pass@5 | 5.50 | 0.80 | 0.00 |
| Codex 12B, raw pass@1 | 4.14 (4.33) | 0.14 (0.30) | 0.02 (0.03) |
| Codex 12B, raw pass@5 | 9.65 (10.05) | 0.51 (1.02) | 0.09 (0.16) |
| Codex 12B, raw pass@100 | 20.20 (21.57) | 2.04 (3.99) | 1.05 (1.73) |
| Codex 12B, raw pass@1000 | 25.02 (27.77) | 3.70 (7.94) | 3.23 (5.85) |
| Codex 12B, filtered pass@1 | 22.78 (25.10) | 2.64 (5.78) | 3.04 (5.25) |
| Codex 12B, filtered pass@5 | 24.52 (27.15) | 3.23 (7.13) | 3.08 (5.53) |

The large gain from public-test filtering is not free: a filtered pass@1 candidate is selected from a much larger generated pool. Nor does passing three visible examples establish passing the remaining tests.

The interview and competition groups remain difficult, especially with time limits. Full-program synthesis is also a distribution shift relative to Codex-S-style standalone functions.

### Complete Table 3: code-to-docstring generation

These results come from **Section 5 and Table 3**, with **temperature 0.8**, not each model's separately optimized pass@1 setting:

| Model / target | pass@1 | pass@10 |
|---|---|---|
| Codex-S 12B, implementation | 32.2 | 59.5 |
| Codex-D 12B, docstring | 20.3 | 46.5 |

The docstring results use human judgments of whether the description accurately and uniquely specifies the implementation. This is not the same automated criterion as passing Python tests.

In particular, Codex-S's 32.2% in this matched-temperature comparison is not a contradiction of its separately reported 37.7% one-sample headline. Temperature and evaluation context must be retained.

### Composition and variable binding remain weak

![Original paper Figure 11: success deteriorates as more simple string transformations are chained in a specification.](_assets/benchmark_2021_codex-humaneval/compositional-failures.png)

*Source: Section 6, Figure 11, and Appendix C. Each operation is simple, but the model must preserve their order and combined semantics. The paper reports a roughly two- to threefold decline in pass rate per additional component in the tested range.*

The synthetic tasks compose **13 building blocks**. Appendix C defines them through paired descriptions and one-line implementations:

| Component | Operation family |
|---|---|
| 1 | Remove lowercase instances of the letter `e`. |
| 2 | Replace spaces with exclamation marks. |
| 3 | Convert to lowercase. |
| 4 | Drop the first two and last two characters. |
| 5 | Remove vowels. |
| 6 | Drop characters at zero-based indices divisible by three, as implemented by the appendix's predicate. |
| 7 | Keep the first half, measured in characters. |
| 8 | Replace spaces with triple spaces. |
| 9 | Reverse word order. |
| 10 | Keep the second half, measured in words. |
| 11 | Insert the word `apples` after each word. |
| 12 | Uppercase characters at alternating positions, starting at index zero. |
| 13 | Delete exclamation marks, question marks, and periods. |

The table paraphrases the operations, not the benchmark's generated instances. Component 6's exact indexing matters: the prose says "every third character," while the supplied code removes index 0 as well as indices 3, 6, and so on.

The experiment isolates composition rather than simply testing whether a model recognizes individual operations. Section 6 separately illustrates mistakes assigning requested operations to the correct variables. Plausible syntax and a relevant-looking computation are not sufficient for faithfully implementing the specification.

## Limitations & follow-ups

### Scope and statistical limits of HumanEval

HumanEval's tests operationalize functional correctness on a finite sample of inputs. They do not prove total correctness, absence of side effects, freedom from vulnerabilities, scalability, maintainability, or suitability for a larger system.

The benchmark has only 164 tasks. A deterministic one-answer-per-task score changes by approximately **0.61 percentage points per task**. A pass@k estimate from repeated samples can have finer numerical resolution, so a table percentage should not be reverse-engineered into a supposed integer number of solved tasks without knowing the estimator and sampling protocol.

Broader code evaluation must test more than isolated Python function bodies. Appendix D proposes varying specification abstraction, variable dependencies, temporal requirements, concurrency, information-flow properties, nondeterminism, reuse, and architectural reasoning. It is a qualitative evaluation framework, not a fully scored suite proving Codex handles all those capabilities.

The research models are also data-inefficient: their corpus contains far more code than a human learner normally encounters. The paper's comparison with students is an informal capability argument, not a controlled HumanEval study of a representative programmer population.

### Alignment: continuing the distribution is not always helping

Section 7.2 and Appendix E examine whether the model produces worse code after seeing subtly buggy examples, even when it can produce better code after correct examples.

The experiment prepends **three examples**, drawn from **30 manually bugged tasks**, and compares correct-example, buggy-example, and no-example contexts, including an explicit instruction to write correct code despite prior bugs. Sampling uses **temperature 0.2**.

The tendency to follow buggy context persists and becomes more pronounced with model size in the plotted comparisons. The authors interpret this as a gap between capability and behavior, motivating alignment methods rather than assuming next-token prediction always serves user intent.

Important qualifications:

- Appendix E.5 refers to **158 evaluation problems**, whereas the main HumanEval definition has 164. The report does not provide a complete mapping that reconciles these counts; do not silently relabel the alignment experiment as a 164-task result.
- The distinction between misalignment and out-of-distribution robustness failure is explicitly discussed, not definitively eliminated.
- Words such as "deliberately" in the report are an explanatory framing, not evidence that these Transformers possess human-like intentions.
- Explicit correctness instructions help only partly in the reported setting. RLHF, improved curation, code-quality conditioning, formal analysis, and better evaluation are proposed directions, not methods already responsible for the original Codex results.

### Broader impacts are a substantive part of the paper

Sections 7.1-7.8 and Appendices E-H analyze several connected issues:

| Area | Finding or concern | Interpretation / limitation |
|---|---|---|
| Over-reliance | Fluent, plausible code can fail the intended task. | Human review and adequate tests remain necessary, especially for less experienced users. Benchmark success is not a deployment guarantee. |
| Bias and representation | Code structure, classifications, comments, and docstrings can reproduce problematic assumptions. | Appendix F uses targeted probes and co-occurrence analysis; these do not quantify every deployment's prevalence or harms. |
| Insecure generation | The model can choose clearly unsuitable cryptographic configurations and reproduce insecure coding patterns. | Appendix G's narrow checks identify some insecure outputs; outputs not flagged by them are not thereby certified secure. |
| Misuse and capability uncertainty | More capable code models may change offensive and defensive capabilities. | The original authors' conclusions about their tested 2021 models are not current universal assessments. |
| Data and privacy | Public repositories can contain sensitive material, and training data can be untrusted. | Public availability is not a reason to treat data as safe, private, or free of licensing constraints. |
| Labor and productivity | Faster drafting may lower some software costs and widen access, but review, design, coordination, and integration still consume effort. | Appendix H discusses possible substitution and complementarity, not a causal productivity or employment trial. |
| Package ecosystems | Unequal import suggestions could reinforce dominant libraries and influence maintenance incentives. | A small prompt-specific probe is illustrative, not a reliable global market-share estimate. |
| Environment | Training and widespread inference consume compute and have supply-chain effects. | Carbon offsets or renewable procurement do not amount to a complete lifecycle analysis. |
| Legal issues | Training data, generated-code similarity, and authorship raise unresolved questions. | The report's legal interpretations are the authors' position, not a settled legal conclusion or permission to ignore licenses. |

Appendix G's cryptography probe checks RSA keys below **2,048 bits** and AES use of **ECB mode**, with about **30,000 generated samples** from varied prompts before some runtime-related exclusions. These are specific diagnostic criteria, not a complete cryptographic audit; no exact rate is inferred here from the figure.

Section 7.7 cites a separate study reporting **less than 0.1%** of generations matching training snippets. Its definition and sampled conditions do not establish that memorization never occurs, and the authors' interpretation should not be generalized into a universal copyright or privacy guarantee.

Appendix H's import illustration finds **6 TensorFlow and 3 PyTorch suggestions in 100 completions of 100 tokens** for one prompt. It motivates studying model effects on package adoption; it does not demonstrate causal economic effects.

The proposed mitigations include careful documentation, interface design, code review, output controls, access policies, abuse monitoring, and rate limits. They are context-dependent risk-reduction ideas, not a proof that a particular product is safe.

### Reproduction boundaries

The [official repository](https://github.com/openai/human-eval) now labels itself deprecated and unmaintained. The pinned implementation provides useful metric and dataset details, but it does not reproduce the original model training, private corpora, or full production isolation environment.

A reproducible evaluation should specify:

1. Dataset commit, tests, Python and dependency versions, and all 164 attempted task IDs.
2. Exact prompt text, whether public examples or other demonstrations are added, and whether completions are function bodies or full programs.
3. Checkpoint, tokenizer, temperature, top-p, stopping rules, output limits, and number of samples per task.
4. Execution isolation, timeout, resource constraints, and treatment of runtime errors.
5. Requested $k$ values, per-task sample counts, task-level averaging, and whether any sample filtering or selection used tests.
6. Whether a reported score is oracle pass@k, random single-sample success, likelihood-ranked success, public-test-filtered success, or human-rated docstring accuracy.

Do not compare these protocols as though they all returned one equally reliable program at the same compute budget.

### Related and successor work

- **[MATH](benchmark_2021_math-problem-solving.md)** shares the motivation of evaluating problem solving rather than surface similarity, but grades final mathematical answers rather than executable function behavior.
- **[GSM8K and learned verification](benchmark_2021_gsm8k.md)** provide a parallel example where generating multiple candidates and selecting a good one are distinct capabilities.
- **[Self-consistency](reasoning_2022_self-consistency.md)** aggregates answers across reasoning samples rather than relying on an oracle test suite; it is related in its use of sampling, not identical to pass@k.
- **[APPS](https://arxiv.org/abs/2105.09938)** evaluates fuller programming-challenge solutions and is directly tested in this paper. Its I/O format, difficulty groups, and public examples change the evaluation problem.
- **[EvalPlus](https://arxiv.org/abs/2305.01210)** strengthens functional testing of code-generation benchmarks, addressing the gap between passing a limited original suite and broader correctness.
- **[LiveCodeBench](https://arxiv.org/abs/2403.07974)** and **[BigCodeBench](https://arxiv.org/abs/2406.15877)** broaden later code evaluation along different axes. Their scores and task populations must not be presented as interchangeable with original HumanEval.

## Links

- **arXiv:** [abs, v2](https://arxiv.org/abs/2107.03374v2); [HTML, v2](https://arxiv.org/html/2107.03374v2); [PDF, v2](https://arxiv.org/pdf/2107.03374v2).
- **Code / dataset:** [official HumanEval repository](https://github.com/openai/human-eval); [inspected snapshot](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf); [task data](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz).
- **Metric implementation:** [evaluation and estimator](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/human_eval/evaluation.py); [execution harness and warnings](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/human_eval/execution.py); [data schema utilities](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/human_eval/data.py).
- **Alignment evaluation data:** [official code-alignment evaluation repository](https://github.com/openai/code-align-evals-data).
- **Hugging Face:** the official GitHub release above is the dataset source used here; no model checkpoint is implied by a third-party mirror.
- **Project page / blog:** [OpenAI's original research announcement](https://openai.com/index/openai-codex/); distinguish its production demonstration from the paper's research models.
- **Talks / videos:** no separate recording used as a source.
- **OpenReview / venue page:** no separate proceedings venue established for this arXiv technical report.
- **Papers-with-Code:** not used as a source.
- **Related / successor papers:** [MATH](benchmark_2021_math-problem-solving.md); [GSM8K](benchmark_2021_gsm8k.md); [self-consistency](reasoning_2022_self-consistency.md); [APPS](https://arxiv.org/abs/2105.09938); [EvalPlus](https://arxiv.org/abs/2305.01210); [LiveCodeBench](https://arxiv.org/abs/2403.07974); [BigCodeBench](https://arxiv.org/abs/2406.15877).

**BibTeX:** abbreviated author field; the official repository supplies the full author list.

```bibtex
@article{chen2021codex,
  title = {Evaluating Large Language Models Trained on Code},
  author = {Chen, Mark and Tworek, Jerry and Jun, Heewoo
    and Yuan, Qiming and de Oliveira Pinto, Henrique Ponde
    and Kaplan, Jared and others},
  year = {2021},
  eprint = {2107.03374},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2107.03374v2}
}
```
