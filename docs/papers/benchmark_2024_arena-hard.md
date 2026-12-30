# Arena-Hard and BenchBuilder - Li et al., 2024

> **Paper:** *From Crowdsourced Data to High-Quality Benchmarks: Arena-Hard and BenchBuilder Pipeline*
>
> **arXiv:** [2406.11939v2](https://arxiv.org/abs/2406.11939v2), revised **14 October 2024**; first posted **17 June 2024**.
>
> **Original article:** [*From Live Data to High-Quality Benchmarks: The Arena-Hard Pipeline*](https://lmsys.org/blog/2024-04-19-arena-hard/), **19 April 2024**, LMSYS.
>
> **Venue:** **ICML 2025**, PMLR **267**, pp. **34209-34231**; [official proceedings entry](https://proceedings.mlr.press/v267/li25h.html). This recap uses the latest arXiv version for the technical paper and labels the original article's results separately.
>
> **Authors:** Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Tianhao Wu, Banghua Zhu, Joseph E. Gonzalez, and Ion Stoica. Li and Chiang contributed equally.
>
> **Affiliation:** UC Berkeley.

## TL;DR

**BenchBuilder** turns a large collection of real user requests into a smaller evaluation set by clustering requests by topic, scoring them against seven quality criteria, and sampling challenging requests across retained clusters. **Arena-Hard-Auto v0.1** is its released **500-prompt**, single-turn English benchmark: candidate answers are compared with GPT-4-0314 answers, an LLM judge evaluates both answer orders, and weighted pairwise outcomes are converted into Bradley-Terry scores and bootstrap intervals (Sections 4-5). The revised paper reports **87.4% separability** and **90.9% confidence agreement** with the general English Chatbot Arena ranking; its often-quoted **98.6%** belongs to different comparisons involving hard-prompt human rankings or style control, not that general comparison (Tables 1, 3, and 9). The contribution is an inexpensive benchmark-construction and evaluation pipeline, not a new language model or a guarantee that an LLM judge measures objective correctness.

## Problem & motivation

### 1. Good rankings require more than difficult questions

A useful development benchmark must distinguish nearby model checkpoints, not merely put a very strong model above a very weak one. If its intervals overlap for almost every pair, small score differences provide little evidence for choosing a checkpoint.

At the same time, a benchmark that confidently produces the wrong ordering is worse than one that admits uncertainty. Arena-Hard therefore separates two questions:

1. **Separability:** how often does the benchmark distinguish models with non-overlapping score intervals?
2. **Human alignment:** when a human-preference reference distinguishes two models, does the automated benchmark put them in the same order?

The paper adds a probabilistic forecasting criterion, the **Pair Rank Brier Score**, to penalize confident ranking mistakes rather than treating every inversion equally (Section 3; Appendix A.1).

### 2. Existing approaches have different bottlenecks

Fixed multiple-choice or exact-answer datasets are convenient to score, but do not cover the full range of open-ended chatbot requests. Manually authored instruction sets can be small, become familiar to model developers, and fail to separate increasingly capable models.

Live human preference evaluation offers fresh requests and direct judgments, but is expensive and slow for frequent checkpoint selection. Conversely, collecting user requests alone does not produce a useful benchmark: greetings, underspecified questions, repeated requests, and tasks with little scope for a capability difference can dominate a raw sample.

BenchBuilder's objective is to automate the **selection of informative requests**, then use an LLM judge to make evaluation affordable. Its data source is crowdsourced, but its final judgments are not crowd votes.

### 3. Correlation can hide uncertainty

Spearman correlation compares rank orders. It does not distinguish an ordering supported by narrow confidence intervals from the same ordering obtained from noisy scores.

In the revised paper, MT-Bench has **89.9% Spearman correlation**, but only **22.6% separability** and **26.6% confidence agreement** in the general-English comparison (Table 1). Those are three different metrics. The paper's nearby prose mistakenly uses 22.6% as the confidence-agreement value; this recap follows the table rather than silently merging the two.

![Original Figure 5: Arena-Hard-Auto and MT-Bench scores with uncertainty.](_assets/benchmark_2024_arena-hard/arena-hard-vs-mt-bench.svg)

*Original Figure 5.* Arena-Hard's green intervals separate more models than the gray MT-Bench intervals. The figure's plotting scale is not a universal score scale shared by the two benchmarks. GPT-4-0314 is Arena-Hard's reference anchor; a fixed anchor's zero-width relative score is a normalization property, not evidence that its real-world quality is known without uncertainty.

### 4. Three different artifacts must not be conflated

| Artifact | What it is | What a reported number depends on |
|---|---|---|
| **BenchBuilder** | A procedure for selecting prompts from a larger source collection. It can be applied to different datasets. | Source population, deduplication, language and turn filters, topic model, quality annotator, thresholds, and sampling. |
| **Arena-Hard-Auto v0.1** | A particular fixed release of 500 selected prompts and an associated automatic evaluation protocol. | Exact prompt file, candidate generation, baseline answers, judge and prompt, label weights, scoring, and uncertainty estimation. |
| **Chatbot Arena** | A live human-preference evaluation platform used as a reference. Its hard-prompt and style-controlled leaderboards are distinct reference populations. | Human-vote snapshot, model subset, language/category filters, style adjustment, and ranking model. |

The ability to construct fresh benchmark releases does not make an already published v0.1 prompt file continually fresh. Similarly, a score against a hard-prompt human reference is not automatically a score against the entire human-vote population.

## Key idea

### 1. Select for required capabilities, not answer length

For prompt $x$, let $c_k(x)\in\{0,1\}$ indicate whether quality criterion $k$ applies. Its quality score is:

$$
q(x)=\sum_{k=1}^{7}c_k(x).
$$

For topic cluster $C_t$, define:

$$
\bar q_t=\frac{1}{|C_t|}\sum_{x\in C_t}q(x).
$$

Here $t$ indexes a topic and $|C_t|$ is its prompt count. These equations make explicit the scoring described in Section 4; they are not a learned difficulty predictor or a psychometric estimate of item difficulty.

The seven criteria ask whether the request requires:

1. **Specificity:** a clear, sufficiently well-defined output.
2. **Domain knowledge:** substantive knowledge within one or more domains.
3. **Complexity:** multiple components, variables, or reasoning levels.
4. **Active problem-solving:** analysis and a solution rather than simple recall.
5. **Creativity:** a novel or tailored approach.
6. **Technical accuracy:** correctness and precision.
7. **Real-world application:** a practical, applicable result.

The annotation concerns **what the prompt demands**, not whether a candidate answer is correct. A criterion count is also not a taxonomy of seven disjoint task categories: one prompt can satisfy several criteria.

### 2. Preserve topics while concentrating the evaluation budget

Sampling uniformly from a large source can oversample common but uninformative requests. Sampling only the highest-scoring individual prompts can overconcentrate on a few technical domains.

BenchBuilder combines a quality filter with topic-stratified sampling. In the revised paper, the final Arena-Hard set takes **two prompts from each of 250 selected clusters**, giving **500 prompts** (Section 4.2). This balances selected clusters, not all topics in the original population.

### 3. Estimate preference against a common anchor

For candidate model $m$ and reference model $r$, let $\beta_m$ and $\beta_r$ be latent Bradley-Terry strengths. The comparison probability is:

$$
p_{m,r}=\sigma(\beta_m-\beta_r),
\qquad
\sigma(z)=\frac{1}{1+\exp(-z)}.
$$

The displayed relative score is:

$$
s_m=100p_{m,r}.
$$

For v0.1, $r$ is **GPT-4-0314**. Its score is necessarily $s_r=50$, since a model has equal strength to itself. An Arena-Hard score of 80 is a model-based preference percentage against this anchor under the specified judging protocol, **not 80% task accuracy**, and not an Elo rating of 80.

The five judge labels preserve preference strength; a strong win or loss receives more weight than a slight win or loss. Consequently, the reported percentage should not be read as an unweighted count of prompts won.

## How it works

### 1. End-to-end data flow

```mermaid
flowchart TD
    A["Crowdsourced user requests"] --> B["Deduplicate; retain suitable English single-turn requests"]
    B --> C["Embed requests; reduce dimensions; cluster by topic"]
    C --> D["Name clusters and annotate seven prompt qualities"]
    D --> E["Filter individual requests and low-quality clusters"]
    E --> F["Sample two requests from each of 250 clusters"]
    F --> G["Fixed 500-prompt Arena-Hard v0.1 set"]
    G --> H["Generate candidate and GPT-4-0314 baseline answers"]
    H --> I["Judge baseline as A, candidate as B"]
    H --> J["Judge candidate as A, baseline as B"]
    I --> K["Parse verdicts; reverse game-two orientation"]
    J --> K
    K --> L["Expand strong verdicts with weight three"]
    L --> M["Bradley-Terry fit and bootstrap intervals"]
    M --> N["Score relative to baseline; compare benchmark rankings with human reference"]
    L --> O["Optional later style-control regression"]
    O --> N
```

This is a conceptual reconstruction. Several stages operate on offline files, not a single jointly trained neural architecture.

![Original Figure 2: BenchBuilder's topic-aware prompt-selection pipeline.](_assets/benchmark_2024_arena-hard/benchbuilder-pipeline.svg)

*Original Figure 2.* The cluster stage creates coverage across themes, while the quality filter rejects themes dominated by weak requests. The final sampling stage deliberately changes the input distribution: retained technical problem-solving topics receive more weight than they would in an unfiltered sample of casual conversations.

### 2. Embedding and topic discovery

Section 4.1 describes:

1. Encode each prompt with OpenAI **text-embedding-3-small**.
2. Use **UMAP** for dimensionality reduction.
3. Apply **HDBSCAN** through a BERTopic-based pipeline to discover topics.
4. Use an LLM to name or summarize the resulting clusters.

If there are $N$ prompts and the embedding dimension is $d$, the embedding matrix has shape $N\times d$. UMAP maps it into a lower-dimensional space before clustering. The paper does not supply a complete fixed configuration for every UMAP/HDBSCAN option, so exact recreation of the original clustering cannot be inferred from those algorithm names alone.

There are also version differences in the implementation. At the pinned October revision, the topic-clustering script exposes a `min_topic_size` default of **32**, while the curation README shows an example using **8**. The script delegates unprovided topic-model settings to its BERTopic dependency and uses **GPT-4o-mini** to label topics; the original article describes GPT-4-Turbo topic summaries. These are released-code settings, not proof of the settings used for the April dataset.

**Reproduction boundary:** use the released prompt file to reproduce evaluation. Rebuilding the benchmark from the full source population additionally requires the original filtered source, cluster assignments, dependency versions, annotator outputs, and sampling randomness.

### 3. Prompt annotation and filtering: article versus revised paper

The original article starts from **200,000 user queries**, identifies **over 4,000 topics**, selects **250 clusters with mean quality at least 6**, and draws two prompts per cluster (article, "Arena-Hard Pipeline" and "Arena-Hard-Auto-v0.1").

The revised paper describes additional filtering and a different threshold specification:

| Source | Individual-prompt requirement | Cluster requirement | Final sampling |
|---|---|---|---|
| April article | Prompts receive scores from 0 to 7; a separate individual cutoff is not stated in the final-set paragraph. | Mean score at least **6**. | Two prompts from each of **250** high-quality clusters. |
| arXiv v2, Section 4.2 | Discard scores below **6**. | Discard cluster means below **5**, leaving **over 500** high-quality clusters. | Randomly select **250** clusters and draw two prompts from each. |
| October curation README | First-pass GPT-3.5 filter at prompt **5** / cluster **3**; second-pass GPT-4 filter at prompt **6**. | README's second pass specifies cluster mean at least **6**. | Stratified sampling is described, but the README does not define one universal sampling rule. |

The same README also gives a filtering command with prompt threshold 6 and cluster threshold 3, while the filter script's defaults are 5 and 3. These are genuine source differences, not equivalent formulations of the same cutoff. This recap preserves them rather than inventing one consolidated historical recipe.

The revised paper explicitly removes duplicates, multi-turn conversations, and non-English content, and reports screening the final set for personally identifiable information and offensive content (Section 4.2). Topic coverage and quality are still shaped by the selected seven criteria and the annotating model.

### 4. Verify that quality scores relate to discrimination

The authors sample **50 prompts for each quality score from 0 through 7**, then compare model pairs across two-score bins. This corresponds to **400 sampled prompts** before grouping, derived from the sampling rule in Figure 3's caption.

The tested pairs are GPT-4-0613 versus Llama-2-70B-Chat, Claude-3-Sonnet versus Claude-3-Haiku, and Mistral-Large versus Mixtral-8x7B-Instruct. Higher-quality-score bins generally produce a larger preference gap (Figure 3).

![Original Figure 3: model-pair separation rises with prompt quality score.](_assets/benchmark_2024_arena-hard/quality-score-separation.svg)

*Original Figure 3.* Each panel compares a stronger/weaker model pair. The trend motivates quality-based selection, but does not show that every high-scoring prompt is hard for every model, nor that criterion count measures an intrinsic, model-independent difficulty.

![Original Figure 4: topic clusters ordered by mean quality score.](_assets/benchmark_2024_arena-hard/topic-quality-distribution.svg)

*Original Figure 4.* Mathematical, coding, and technical-science topics tend to rank above greetings or casual conversational topics. This explains both the benchmark's discrimination and its technical-domain selection bias.

### 5. Generate one answer per model and prompt

The April evaluation configuration uses:

| Setting | Value | Source |
|---|---|---|
| Benchmark identifier | `arena-hard-v0.1` | Pinned generation configuration |
| Candidate temperature | **0.0** | Pinned generation configuration |
| Candidate maximum tokens | **4096** | Pinned generation configuration |
| Choices per prompt | **1** | Pinned generation configuration |
| Baseline | `gpt-4-0314` | Pinned judge configuration |
| Judge | `gpt-4-1106-preview` | Pinned judge configuration |
| Judge temperature | **0** | Pinned judge configuration |
| Judge maximum tokens | **4096** | Pinned judge configuration |
| Swapped-order comparisons | **2** per prompt | Judge implementation |
| Strong-verdict multiplier | **3** | Scorer default |
| Bootstrap rounds | **100** | Scorer default; paper Section 6.1 |

The generator can apply category-specific temperatures, but every record in the inspected v0.1 release has category `arena-hard-v0.1`, which does not match those overrides. Thus the generation configuration's temperature applies to this file.

Answers are stored as records containing a question identifier, model identifier, choices, and turns. The historical evaluator takes the **first choice** and uses its answer text. Token counts are measured using the GPT-3.5-Turbo tokenizer in this implementation, so the leaderboard's average token count is not necessarily each provider's billing-token count.

The generator also supports provider-specific system prompts and optional tokenizer-aware output-budget calculations. A replication should record its exact system prompt, model snapshot, truncation policy, and whether a context-budget adjustment was enabled; a bare model name and nominal maximum-token setting are insufficient.

### 6. Judge each answer pair in both orders

For every prompt:

- **Game 1:** baseline is assistant A; candidate is assistant B.
- **Game 2:** candidate is assistant A; baseline is assistant B.

The judge is instructed to produce its own solution before comparing the answers, identify errors, and assess instruction following, relevance, concision, and creativity when applicable. It then emits one of:

| Label | Meaning |
|---|---|
| `[[A>>B]]` | A is significantly better. |
| `[[A>B]]` | A is slightly better. |
| `[[A=B]]` | Approximately tied. |
| `[[B>A]]` | B is slightly better. |
| `[[B>>A]]` | B is significantly better. |

This creates **500 answer generations** and **1,000 scheduled judge games** for a candidate, assuming reusable baseline answers and complete coverage (Section 5). A judge continuation can add calls beyond that scheduled game count.

Swapping reduces systematic position preference, but is not equivalent to using two independent expert human labels. The same prompt and answers occur in both games.

### 7. Exact verdict parsing matters

The April parser extracts bracketed labels using:

```text
\[\[([AB<>=]+)\]\]
```

Its behavior is more specific than "read the final answer":

1. It scans the **entire accumulated judge response**, not only the last line.
2. No matching token returns no score and requests a continuation.
3. Repeated copies of one distinct token are accepted.
4. Multiple distinct tokens return no score **without** requesting a continuation.
5. The regex permits strings made from A, B, `<`, `>`, and `=` that are not one of the five valid labels. Such a string can pass parsing but contribute no scored battle.

The judging loop permits at most **two calls per game**, combining the initial response with one continuation. An initial response containing both `[[A>B]]` and `[[B>A]]` therefore does not simply resolve to the later verdict.

The scorer drops games with unsupported or missing labels. It does not automatically convert them to ties or losses. Consequently, a complete report must include valid-game coverage; otherwise a score can describe fewer than the intended 1,000 comparisons.

Appendix C of the paper prints a malformed closing bracket for its last verdict example. The pinned YAML configuration has the correctly closed `[[B>>A]]` token and is the appropriate source for executable label syntax.

### 8. Canonicalize orientation and weight strong decisions

The scorer converts both games into the same orientation: `model_a` is the baseline and `model_b` is the candidate.

| Judge label | Game 1 canonical result | Game 2 canonical result | Weight |
|---|---|---|---|
| `A>>B` | Baseline win | Candidate win | 3 |
| `A>B` | Baseline win | Candidate win | 1 |
| `A=B` | Tie | Tie | 1 |
| `B>A` | Candidate win | Baseline win | 1 |
| `B>>A` | Candidate win | Baseline win | 3 |
| Unsupported / missing | Excluded | Excluded | 0 |

A strong result is implemented as **three duplicate battle rows**, not as a separate probability class. For example, a candidate strong win in game 1 and slight loss in game 2 give three weighted wins and one weighted loss: a **75% weighted empirical win fraction**, an illustrative calculation rather than a reported model result.

The strength weighting helps discriminate models, but also makes scoring sensitive to how readily a judge uses "significantly better." The article observes that Claude-3-Opus tends to use harsh decisions less readily than GPT-4-Turbo; replacing the judge therefore changes both preference direction and effective weighting.

### 9. Fit Bradley-Terry strengths

Let battle $b$ compare models $i_b$ and $j_b$, with weight $w_b$. Define outcome $y_b$ as 1 for an $i_b$ win, 0 for a loss, and $1/2$ for a tie. A convenient mathematical statement of the ordinary weighted fit is:

$$
\hat{\boldsymbol\beta}
=\arg\min_{\boldsymbol\beta}
-\sum_b w_b\left[
y_b\log p_b+(1-y_b)\log(1-p_b)
\right],
\qquad
p_b=\sigma(\beta_{i_b}-\beta_{j_b}).
$$

Here $\boldsymbol\beta$ is the vector of model strengths and $\log$ is the natural logarithm. Only differences are identifiable; one strength can be fixed as the origin.

The historical code realizes ties by duplicating the battle table, assigning one copy of each tie to an A win and the other to a B win. Non-tied outcomes appear twice with the same winner. Up to a common factor, this is equivalent to giving ties a half-win in the likelihood above.

Its design-matrix entries are $+\log 10$ and $-\log 10$. If fitted coefficient $a_m$ is converted to an Elo-like rating:

$$
R_m=400a_m+1000,
$$

the corresponding win probability is:

$$
P(m\succ r)
=\frac{1}{1+10^{(R_r-R_m)/400}}.
$$

$R_m$ and $R_r$ are ratings; the additive rating shift does not affect the probability. The implementation shifts the baseline to rating 1000, then reports its relative probability as 50%.

**Important mathematical qualification:** in an unregularized, finite, baseline-only star comparison graph, each candidate's fitted probability against the anchor equals its own weighted win-plus-half-tie fraction. Pooling multiple models into a Bradley-Terry fit does not by itself create new direct evidence between candidates. The article reports finding the pooled procedure statistically stable; that empirical statement should not be interpreted as a general theorem that fitting the star graph changes each candidate's point estimate. Extreme all-win/all-loss outcomes can also lack a finite unregularized optimum.

### 10. Bootstrap scores and display intervals

The April implementation:

1. Builds the full table of weighted battle rows across included models.
2. Fits the ordinary Bradley-Terry model.
3. Samples the battle rows with replacement and refits.
4. Repeats for **100 rounds**.
5. Uses the **2.5th and 97.5th percentiles** for nominal 95% intervals.
6. Converts rating endpoints to percentages against the fixed baseline.

Its main script seeds NumPy with **42** before bootstrapping. The displayed CI values are **offsets from the score**, not absolute endpoints. For example, a score of 60.4 with offsets -2.5/+2.5 represents an interval from 57.9 to 62.9.

The resampling unit is important: the historical procedure samples **expanded battle rows**, not whole prompts or topic clusters. It therefore does not preserve the paired dependence between answer orders, nor keep the three copies of a strong verdict together as one original observation. The printed intervals describe this released resampling procedure, not a separately established prompt-cluster uncertainty analysis.

### 11. Benchmark-quality metrics

#### Separability

For $M$ models, let $N_p=\binom{M}{2}$ and let $[L_i^A,U_i^A]$ be model $i$'s score interval on benchmark $A$. Define its confident direction:

$$
d_{ij}^{A}=
\begin{cases}
1,&L_i^A>U_j^A,\\
-1,&L_j^A>U_i^A,\\
0,&\text{otherwise}.
\end{cases}
$$

Then:

$$
\operatorname{Sep}(A)
=\frac{1}{N_p}\sum_{i<j}\mathbf{1}[d_{ij}^{A}\ne0].
$$

$\mathbf{1}[\cdot]$ is an indicator. This formalizes the paper's non-overlapping-interval criterion. The notebook instead tests positive overlap length, so exactly touching endpoints are treated as non-overlapping; reproductions should state that boundary convention.

For **20 models**, there are **190 pairs**, derived from the model count. These pairs share models and are not 190 independent experiments.

#### Confidence agreement: three source conventions

The metric's implementation is not fully consistent across the sources.

**The article's definition** conditions on pairs confidently separated by the human reference $H$. Let:

$$
\mathcal P_H=\{(i,j):i<j,\ d_{ij}^{H}\ne0\}.
$$

Its signed conditional agreement is:

$$
\operatorname{Agr}_{\mathrm{article}}(A,H)
=\frac{1}{|\mathcal P_H|}
\sum_{(i,j)\in\mathcal P_H}d_{ij}^{A}d_{ij}^{H}.
$$

Agreement contributes +1, confident reversal -1, and an unresolved candidate-benchmark comparison 0.

**The revised paper's prose** says to assign 0 when either benchmark cannot separate a pair and average over *all* unique model pairs. Taken literally, that gives:

$$
\operatorname{Agr}_{\mathrm{all}}(A,H)
=\frac{1}{N_p}\sum_{i<j}d_{ij}^{A}d_{ij}^{H}.
$$

These are not interchangeable denominators.

**The pinned statistics notebook** skips human-overlapping pairs, gives **1** to a matching confidently separated candidate ordering, **0** to a reversed ordering, and **0.5** when the candidate intervals overlap. It averages over the retained human-separated pairs. This is a conditional, half-credit score rather than the signed formula above.

For identical pair and boundary conventions, the notebook's half-credit quantity equals:

$$
\operatorname{Agr}_{\mathrm{half}}
=\frac{1+\operatorname{Agr}_{\mathrm{article}}}{2}.
$$

This relationship does not establish which exact historical notebook state produced every printed table. The paper's Table 1 agreement of 90.9% also exceeds the human reference's 85.8% separability, so it cannot be the literal all-pairs signed statistic using those same intervals: the latter cannot exceed reference separability.

**Reading rule:** treat the reported agreement values as source-reported metrics and preserve their source/version. An independent reproduction must explicitly specify denominator, unresolved-pair credit, and overlap convention.

#### Pair Rank Brier Score

Let $f_i^{*(b)}$ be model $i$'s benchmark score in bootstrap replicate $b$. The forecast concerns an ordering:

$$
\hat p_{ij}
=\widehat P(f_i^*<f_j^*).
$$

Let the human-reference target be:

$$
o_{ij}
=\mathbf{1}[\text{human-reference strength of }i
<\text{human-reference strength of }j].
$$

Appendix A.1 defines:

$$
\operatorname{Brier}
=\frac{1}{N_p}\sum_{i<j}(\hat p_{ij}-o_{ij})^2.
$$

Lower is better. A confident correct forecast has a small loss; a confident wrong one has a large loss. The target is an ordering from the human-preference reference, not a proof of absolute task correctness.

If the score distributions are approximated as normal with means $\mu_i,\mu_j$ and variances $v_i,v_j$, the pinned notebook uses:

$$
\hat p_{ij}
\approx\Phi\left(
\frac{\mu_j-\mu_i}{\sqrt{v_i+v_j}}
\right),
$$

where $\Phi$ is the standard normal cumulative distribution function. This approximation omits covariance between model scores. Paired bootstrap samples can instead support a direct empirical estimate, but that is not the same numerical procedure as the notebook's independent-normal approximation.

### 12. Style control in the revised paper

Longer answers or extensive Markdown can affect preference without representing a corresponding gain in substantive capability. The paper extends the Bradley-Terry regression with style features (Appendix A.2).

For battle $b$, let $\mathbf x_b\in\mathbb R^M$ contain +1 for the first model, -1 for the second model, and zeros elsewhere. Let $\mathbf z_b\in\mathbb R^S$ contain style differences and $\boldsymbol\gamma\in\mathbb R^S$ their coefficients. The probability becomes:

$$
p_b
=\sigma\left(
\mathbf x_b^\top\boldsymbol\beta+
\mathbf z_b^\top\boldsymbol\gamma
\right).
$$

The joint objective is:

$$
(\hat{\boldsymbol\beta},\hat{\boldsymbol\gamma})
=\arg\min_{\boldsymbol\beta,\boldsymbol\gamma}
\frac{1}{N_b}\sum_{b=1}^{N_b}
\operatorname{BCE}(p_b,y_b),
$$

with:

$$
\operatorname{BCE}(p,y)
=-y\log p-(1-y)\log(1-p).
$$

$N_b$ is the number of battle observations used in the regression. Strength weights can be represented by repeated rows, as in the released scorer.

The paper considers answer token length and Markdown **headers, bold spans, and lists**. Its equations describe normalizing proportional feature differences:

$$
\operatorname{normalize}\left(
\frac{u_{b,A,k}-u_{b,B,k}}
{u_{b,A,k}+u_{b,B,k}}
\right),
$$

where $u_{b,A,k}$ and $u_{b,B,k}$ are the two answers' values for feature $k$.

The October implementation makes several extra choices:

- It counts Markdown elements after removing fenced code blocks with a regex, rather than a full Markdown parser.
- It sums the header/list/bold subcounts, uses answer token counts, and by default computes a ratio with **1 added to the denominator**.
- It standardizes each resulting feature over the comparison dataset.
- Its style fit uses scikit-learn's default **L2-regularized logistic regression**, unlike the ordinary fit's explicitly unregularized regression.

Writing $\mu_k$ and $\sigma_k$ for the feature's dataset mean and standard deviation, its default preprocessing is:

$$
r_{b,k}
=\frac{u_{b,A,k}-u_{b,B,k}}
{u_{b,A,k}+u_{b,B,k}+1},
\qquad
z_{b,k}=\frac{r_{b,k}-\mu_k}{\sigma_k}.
$$

These implementation details matter: an unsmoothed ratio is undefined if both counts are zero, while a zero-variance feature still needs attention during standardization. The pinned code does not make the paper's shorter equation a complete description of every numerical edge case.

The style-controlled ranking uses the fitted **model coefficients** rather than crediting models for the actual style feature differences of a particular answer pair. It is an adjusted preference estimate, not a causal demonstration that all presentation effects have been removed.

### 13. Ensemble-as-Judges

The revised paper combines GPT-4-Turbo and Gemini-1.5-Pro judgments to reduce dependence on a single model family's preferences (Section 6.6; Table 4). This is an evaluation-time ensemble, not training a new judge or using a stronger candidate answer.

The principal evidence is improved ranking alignment and a more balanced family-level rank shift. The paper's main description does not fully specify a universal conflict-resolution or per-judge weighting policy; reproductions should identify the exact aggregation implementation rather than assume that "ensemble" means majority voting.

## Training / data

### 1. No language-model training is introduced

Arena-Hard does not introduce a model pretraining or fine-tuning objective. It uses existing embedding models, topic modeling, LLM annotation, candidate inference, and judge inference.

The optimized components are statistical evaluation models: the ordinary Bradley-Terry likelihood and, optionally, the style-augmented logistic regression. There is therefore no new transformer architecture, batch-size schedule, pretraining corpus, or GPU-training budget to reconstruct.

### 2. Released v0.1 data audit

The inspected prompt file is pinned to official repository revision **`e079ece0f1b7fe8e88e3874d6de742b4897c7f82`**, dated **23 April 2024**. The same file is byte-identical at the inspected October revision **`19412d70c6e05f02740c5ffdf2b0c22795d06637`**, dated **15 October 2024**.

| Property | Inspected release | Interpretation |
|---|---:|---|
| Question records | 500 | Matches the stated evaluation-set size. |
| Unique question identifiers | 500 | No duplicate identifiers. |
| Unique prompt strings | 500 | No exact duplicate prompt text. |
| Distinct cluster labels | 250 | The final set retains topic labels. |
| Records per cluster | Exactly 2 | Matches the stated stratified sampling structure. |
| Turns per record | Exactly 1 | Not a multi-turn conversational test. |
| Distinct category values | 1 | All records use `arena-hard-v0.1`; this is not a semantic domain label. |
| Prompt length | 29-9,140 characters | Character count from released strings, not tokenizer length. |

The record schema is:

```text
question_id: string
category: string
cluster: string
turns: [{content: string}]
```

The fixed prompt file does **not** contain the complete source pool, each prompt's seven criterion annotations, a human-written correct answer, or a full reconstruction of every original cluster. The final file verifies the release's structure; it does not independently verify every historical filtering decision.

No benchmark prompts were executed as programs during this audit.

### 3. Quality-annotation validation

The revised paper labels **200 sampled queries** using a majority vote of GPT-4o, Claude-3-Opus, and Gemini-1.5-Pro, then reports **85.6% agreement** for GPT-4-Turbo's quality annotations against this ensemble (Section 4.2).

Those are **LLM consensus labels**, although the paper calls them "ground truth." They are not independent expert-human annotations of prompt quality. Their role is to test consistency of the annotator, not certify that the seven criteria capture every valuable user interaction.

Appendix Table 11 reports a separate GPT-3.5-Turbo analysis on **75,000** Chatbot Arena queries:

| Minimum quality score | 1+ | 2+ | 3+ | 4+ | 5+ | 6+ | 7+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Share of queries, % | 95.4 | 83.5 | 61.9 | 48.7 | 33.8 | 17.9 | 0.2 |

| Criterion | Specificity | Domain knowledge | Complexity | Problem-solving | Creativity | Technical accuracy | Real-world application |
|---|---:|---:|---:|---:|---:|---:|---:|
| Share of queries, % | 57.3 | 63.4 | 35.0 | 34.9 | 26.1 | 39.0 | 87.9 |

*Source: arXiv v2, Table 11.* The rows describe different marginal statistics: criterion shares overlap and should not sum to 100%. The 75K exploratory population should not be relabeled as the entire 200K curation input.

### 4. WildChat transfer

BenchBuilder is also applied to **150,000 WildChat-1M queries**, yielding **185 high-quality clusters** containing **over 4,500 prompts**. The authors take two prompts from each of the **125 highest-quality clusters**, producing the **250-prompt Wild-Hard-Auto** benchmark (Sections 4.2 and 6.4).

This transfer experiment asks whether quality-aware, topic-diverse selection helps on a different crowdsourced source. It does not establish that the exact same domain distribution or judge reliability applies to every possible source population.

### 5. Cost: distinguish curation from evaluation

The revised paper estimates applying the quality-annotation pipeline to 200K queries at about **\$500 using GPT-4-Turbo**, or **\$45 using Llama-3-70B-Instruct** (Section 4.3). The footnotes calculate these as:

$$
200{,}000\times250\times\frac{\$10}{10^6}=\$500,
$$

$$
200{,}000\times250\times\frac{\$0.9}{10^6}=\$45.
$$

The assumed average is 250 tokens per prompt, with historical per-million-token prices; the Llama price is dated **1 October 2024**. These simple estimates do not itemize every output token, embedding call, topic-labeling call, retry, or infrastructure expense.

**Per-model evaluation** is a different cost: the April article says **\$25**, while the revised paper says **\$20** (article Table 1; paper Table 1). Neither is a timeless budget for evaluating an arbitrary model with contemporary API prices. Candidate generation, reused baseline answers, judge output length, failed calls, and optional additional judges all affect an actual bill.

### 6. Reproduction checklist

A comparable v0.1 evaluation should preserve:

1. **Prompt release:** exact identifiers, text, and all 500 records.
2. **Candidate generation:** snapshot, system prompt, tokenizer, temperature, output budget, and one chosen answer per request.
3. **Anchor answers:** the exact GPT-4-0314 response file, not just the baseline model's name.
4. **Judge configuration:** snapshot, full prompt, own-solution instruction, five verdict labels, and two answer orders.
5. **Parsing and coverage:** continuation policy, ambiguous labels, unsupported labels, and valid-game count.
6. **Scoring:** game-two orientation, strong-verdict weight, tie handling, regularization, and baseline transform.
7. **Uncertainty:** seed, replicate count, resampling unit, and percentile calculation.
8. **Adjustments:** whether style control or multiple judges were used.
9. **Human comparison:** model subset, human-vote snapshot, language/category filter, and exact agreement convention.

Pinning these choices is more meaningful than reporting only "Arena-Hard score."

## Results

### 1. Original April article: historical benchmark comparison

| Metric | Chatbot Arena, English | MT-Bench | AlpacaEval 2.0 LC | Arena-Hard-Auto v0.1 |
|---|---:|---:|---:|---:|
| Agreement to human reference with CI, % | n/a | 26.1 | 81.2 | 89.1 |
| Spearman correlation, % | n/a | 91.3 | 90.8 | 94.1 |
| Separability with CI, % | 85.8 | 22.6 | 83.2 | 87.4 |
| Listed average prompts per model evaluation | 10,000+ | 160 | 800 | 1,000 |
| Listed evaluation cost | Very high | \$10 | \$10 | \$25 |

*Source: original article, Table 1; 20-model comparison against the 13 April 2024 English Chatbot Arena ranking.* The article's Arena-Hard "1,000 prompts" entry corresponds to **500 unique prompts judged twice**, not a 1,000-unique-prompt release.

The article's surrounding prose also mixes some MT-Bench correlation, agreement, and separability figures. The row labels and table values above should not be reconstructed from that prose alone.

### 2. Revised paper: general-English reference

| Metric | Arena-Hard-Auto | MT-Bench | AlpacaEval 2.0 LC | Chatbot Arena |
|---|---:|---:|---:|---:|
| Confidence agreement, % | 90.9 | 26.6 | 82.5 | n/a |
| Separability, % | 87.4 | 22.6 | 83.2 | 85.8 |
| Spearman correlation, % | 93.2 | 89.9 | 91.9 | n/a |
| Kendall tau correlation, % | 80.0 | 64.2 | 77.9 | n/a |
| Pair Rank Brier Score | 0.069 | 0.09 | 0.11 | n/a |
| Listed evaluation cost | \$20 | \$10 | \$10 | Very high |
| Listed prompts per model | 500 | 160 | 800 | 10,000+ |

*Source: arXiv v2, Table 1; Section 6.1.* The reference is the English Chatbot Arena ranking dated **13 April 2024**, using 20 overlapping models also present in AlpacaEval. The comparison uses 100 bootstrap rounds and nominal 95% intervals.

The article's 89.1% and paper's 90.9% agreement are different reported results. Neither should be silently replaced by the abstract's 98.6%.

### 3. Hard-prompt and style-controlled human references

First, restricting the human reference to its **English Hard Prompt** category yields:

| Metric | Arena-Hard-Auto |
|---|---:|
| Confidence agreement, % | 98.6 |
| Spearman correlation, % | 96.7 |
| Kendall tau correlation, % | 87.4 |
| Pair Rank Brier Score | 0.055 |

*Source: arXiv v2, Table 9; Section 6.3.* This is closer to Arena-Hard's selected technical/problem-solving distribution than the general English population.

Second, using the **style-controlled English hard-prompt human ranking** as the reference gives:

| Metric | Arena-Hard, style control | Arena-Hard, unadjusted | AlpacaEval 2.0 LC | MT-Bench |
|---|---:|---:|---:|---:|
| Confidence agreement, % | 98.6 | 94.4 | 83.8 | 30.3 |
| Separability, % | 86.8 | 87.4 | 83.2 | 22.6 |
| Spearman correlation, % | 98.6 | 94.9 | 88.1 | 90.7 |
| Kendall tau correlation, % | 93.7 | 85.3 | 70.5 | 77.9 |

*Source: arXiv v2, Table 3; Section 6.5.* Here both 98.6 values are present in the style-controlled Arena-Hard column, but they name **different statistics**. This table does not mean that ordinary, unadjusted Arena-Hard reaches 98.6% correlation against every version of Chatbot Arena.

### 4. Judge choice and ensembles

| Metric | GPT-4-Turbo | Claude-3-Opus | Gemini-1.5-Pro | Llama-3-70B | GPT-4-Turbo + Gemini ensemble |
|---|---:|---:|---:|---:|---:|
| Confidence agreement, % | 90.9 | 66.7 | 84.8 | 65.6 | 91.5 |
| Separability, % | 87.4 | 83.68 | 82.11 | 81.6 | 89.5 |
| Spearman correlation, % | 93.2 | 77.0 | 95.2 | 70.5 | 96.5 |
| Pair Rank Brier Score | 0.069 | 0.170 | 0.064 | 0.196 | 0.065 |

*Source: arXiv v2, Table 4.* The judge snapshots include `gpt-4-1106-preview`, `gemini-1.5-pro-0514`, and `llama-3-70b-instruct`. The reference is the general English human ranking, not Table 3's style-controlled hard-prompt ranking.

The ensemble improves agreement, separability, and Spearman correlation over GPT-4-Turbo alone, but **Gemini alone has the lowest Brier Score in this table**. "Ensembling wins every metric" would be an inaccurate reading.

Appendix Table 10 gives a targeted family-level analysis. Relative to the hard-prompt human ranking, the mean rank shift is **+0.6 for GPT models / -0.8 for Claude models** with GPT-4-Turbo as judge, versus **-0.4 / +0.4** for the ensemble. The shifts are small and more balanced with the ensemble; they are evidence about the tested families, not proof that all judge self-bias is eliminated.

### 5. Selection versus random sampling

| Metric | Wild-Hard-Auto | Random 250 WildChat prompts |
|---|---:|---:|
| Confidence agreement, % | 88.6 | 36.4 |
| Separability, % | 86.7 | 75.6 |
| Spearman correlation, % | 91.5 | 45.5 |

*Source: arXiv v2, Table 2.* This is the cross-source transfer test using GPT-4-Turbo as judge.

| Metric | Arena-Hard-Auto | Random sample 1 | Random sample 2 |
|---|---:|---:|---:|
| Confidence agreement, % | 84.2 | 57.5 | 66.1 |
| Separability, % | 80.5 | 74.7 | 76.3 |
| Spearman correlation, % | 94.7 | 64.7 | 72.5 |
| Pair Rank Brier Score | 0.069 | 0.215 | 0.162 |

*Source: arXiv v2, Table 7.* Each random set contains **500 prompts from a 75K Chatbot Arena source**, and each answer pair is judged **once, with the baseline first**. These values should not be compared as if they were a rerun of Table 1's two-order protocol.

| Metric | Llama-curated hard set | Random 1 | Random 2 | GPT-4-curated Arena-Hard set |
|---|---:|---:|---:|---:|
| Confidence agreement, % | 86.0 | 55.8 | 58.1 | 88.4 |
| Separability, % | 84.4 | 68.9 | 64.4 | 88.9 |
| Spearman correlation, % | 96.4 | 73.3 | 70.9 | 96.4 |

*Source: arXiv v2, Table 8; **10-model** subset.* This tests Llama-3-70B-Instruct as the **quality annotator**, not as the answer judge. The model subset differs from the 20-model headline comparison.

### 6. Style manipulation and adjustment

| Llama-3.1-70B-Instruct answer style | Unadjusted score | Style-controlled score |
|---|---:|---:|
| Default | 44.5 | 41.7 |
| More detailed | 53.5 | 39.8 |
| More Markdown | 44.9 | 34.9 |
| Chatty | 44.3 | 39.5 |
| No Markdown | 37.5 | 39.9 |

*Source: arXiv v2, Table 5.* The "more detailed" condition gains **9.0 points** unadjusted, but is **1.9 points below default** after adjustment; these differences are calculated from the table. The experiment changes system instructions, not trained weights.

Appendix Table 6 extends the same analysis to Gemini-1.5-Flash and GPT-3.5-Turbo. Selected rows show that this is not only a Llama effect:

| Model / instruction | Unadjusted score | Style-controlled score | Mean tokens |
|---|---:|---:|---:|
| Gemini-1.5-Flash-2, default | 78.6 | 75.5 | 729 |
| Gemini-1.5-Flash-2, detailed | 80.0 | 71.2 | 1,035 |
| GPT-3.5-Turbo-0125, default | 23.1 | 33.2 | 323 |
| GPT-3.5-Turbo-0125, detailed | 25.6 | 28.9 | 416 |

*Source: arXiv v2, Table 6.* Adjusted and unadjusted scores come from different fitted regressions. An increase in the default GPT-3.5 score after adjustment is not an increase in the model's actual answer quality.

| Correlation analysis | Unadjusted Pearson | Adjusted Pearson | Unadjusted Spearman | Adjusted Spearman |
|---|---:|---:|---:|---:|
| Score versus average token length | 0.364 | 0.193 | 0.125 | -0.025 |
| Naive verbose-policy analysis | 0.397 | 0.231 | 0.165 | 0.028 |

*Source: arXiv v2, Table 12.* The reductions support the tested adjustment. They do not prove that verbosity, formatting, content, and usefulness have been perfectly disentangled.

### 7. Historical model leaderboard

The following is the **paper's unadjusted Table 13**, not a current leaderboard. Its baseline is GPT-4-0314. The CI column gives **percentage-point offsets** around the score.

| Model | Score | 95% CI offsets | Mean tokens |
|---|---:|---:|---:|
| Claude-3-5-Sonnet-20240620 | 79.3 | -2.1 / +2.0 | 567 |
| GPT-4O-2024-05-13 | 79.2 | -1.9 / +1.7 | 696 |
| GPT-4-0125-Preview | 78.0 | -2.1 / +2.4 | 619 |
| GPT-4O-2024-08-06 | 77.9 | -2.0 / +2.1 | 594 |
| Athene-70B | 77.6 | -2.7 / +2.2 | 684 |
| GPT-4O-Mini | 74.9 | -2.5 / +1.9 | 668 |
| Gemini-1.5-Pro-API-Preview | 72.0 | -2.1 / +2.5 | 676 |
| Mistral-Large-2407 | 70.4 | -1.6 / +2.1 | 623 |
| LLaMA-3.1-405B-Instruct-FP8 | 69.3 | -2.4 / +2.2 | 658 |
| GLM-4-0520 | 63.8 | -2.9 / +2.8 | 636 |
| Yi-Large | 63.7 | -2.6 / +2.4 | 626 |
| DeepSeek-Coder-V2 | 62.3 | -2.1 / +1.8 | 578 |
| Claude-3-Opus-20240229 | 60.4 | -2.5 / +2.5 | 541 |
| Gemma-2-27B-IT | 57.5 | -2.1 / +2.4 | 577 |
| LLaMA-3.1-70B-Instruct | 55.7 | -2.9 / +2.7 | 628 |
| GLM-4-0116 | 55.7 | -2.4 / +2.3 | 622 |
| GPT-4-0314 | 50.0 | 0.0 / 0.0 | 423 |
| Gemini-1.5-Flash-API-Preview | 49.6 | -2.2 / +2.8 | 642 |
| Qwen2-72B-Instruct | 46.9 | -2.5 / +2.7 | 515 |
| Claude-3-Sonnet-20240229 | 46.8 | -2.3 / +2.7 | 552 |
| LLaMA-3-70B-Instruct | 46.6 | -2.3 / +2.6 | 591 |
| Claude-3-Haiku-20240307 | 41.5 | -2.5 / +2.5 | 505 |
| GPT-4-0613 | 37.9 | -2.8 / +2.4 | 354 |
| Mistral-Large-2402 | 37.7 | -2.1 / +2.6 | 400 |
| Mixtral-8x22B-Instruct-V0.1 | 36.4 | -2.4 / +2.6 | 430 |
| Qwen1.5-72B-Chat | 36.1 | -2.0 / +2.7 | 474 |
| Phi-3-Medium-4K-Instruct | 33.4 | -2.6 / +2.1 | 517 |
| Mistral-Medium | 31.9 | -1.9 / +2.2 | 485 |
| InternLM2.5-20B-Chat | 31.2 | -2.4 / +2.8 | 576 |
| Phi-3-Small-8K-Instruct | 29.8 | -1.8 / +1.9 | 568 |
| Mistral-Next | 27.4 | -2.4 / +2.4 | 297 |
| GPT-3.5-Turbo-0613 | 24.8 | -1.9 / +2.3 | 401 |
| DBRX-Instruct-Preview | 24.6 | -2.0 / +2.6 | 415 |
| InternLM2-20B-Chat | 24.4 | -2.0 / +2.2 | 667 |
| Mixtral-8x7B-Instruct-V0.1 | 23.4 | -2.0 / +1.9 | 457 |
| GPT-3.5-Turbo-0125 | 23.3 | -2.2 / +1.9 | 329 |
| Yi-34B-Chat | 23.1 | -1.6 / +1.8 | 611 |
| Starling-LM-7B-Beta | 23.0 | -1.8 / +1.8 | 530 |
| LLaMA-3.1-8B-Instruct | 21.3 | -1.9 / +2.2 | 861 |
| Snorkel-Mistral-PairRM-DPO | 20.7 | -1.8 / +2.2 | 564 |
| LLaMA-3-8B-Instruct | 20.6 | -2.0 / +1.9 | 585 |
| GPT-3.5-Turbo-1106 | 18.9 | -1.8 / +1.6 | 285 |
| Gemini-1.0-Pro | 17.8 | -1.2 / +2.2 | 322 |
| Command-R | 17.0 | -1.7 / +1.8 | 432 |
| Phi-3-Mini-128K-Instruct | 15.4 | -1.4 / +1.4 | 609 |
| Tulu-2-DPO-70B | 15.0 | -1.6 / +1.3 | 550 |
| Starling-LM-7B-Alpha | 12.8 | -1.6 / +1.4 | 483 |
| Gemma-1.1-7B-IT | 12.1 | -1.3 / +1.3 | 341 |
| LLaMA-2-70B-Chat-HF | 11.6 | -1.5 / +1.2 | 595 |
| Vicuna-33B-V1.3 | 8.6 | -1.1 / +1.1 | 451 |
| Gemma-7B-IT | 7.5 | -1.2 / +1.3 | 378 |
| LLaMA-2-7B-Chat-HF | 4.6 | -0.8 / +0.8 | 561 |
| Gemma-1.1-2B-IT | 3.4 | -0.6 / +0.8 | 316 |
| Gemma-2B-IT | 3.0 | -0.6 / +0.6 | 369 |

*Source: arXiv v2, Table 13.* Nearby models with overlapping intervals should not be declared reliably different based only on score order. In particular, the first two entries are not meaningfully separated by their 0.1-point difference.

The April article contains a different historical leaderboard, including **GPT-4-Turbo-2024-04-09 at 82.6**, **Llama-3-70B-Instruct at 41.1**, and **DBRX-Instruct at 23.9**. The corresponding later paper entries are not necessarily the same answer snapshot or reported model name. The article's and paper's CIs also differ. These differences are preserved as versioned results rather than attributed to an unverified single cause.

### 8. Repeatability is not determinism

The article repeats one GPT-3.5-Turbo-0125 evaluation and reports scores of **23.05**, **22.93**, and **22.75**, despite temperature-zero judging (article Table 6). The inputs and mean token count are unchanged at **328**.

This is a limited repeated-run experiment, not a complete variance decomposition across candidate sampling, API backend changes, judge randomness, and benchmark construction. It nevertheless supports reporting intervals and run metadata rather than treating the final decimal as exact.

## Limitations & follow-ups

### 1. A selected technical distribution is not all human preference

The seven criteria favor well-defined technical and problem-solving requests. Emotional support, conversational skill, clarification, multilingual interaction, and other legitimate user needs can be undervalued by this selection rule.

The paper acknowledges technical-domain bias and the absence of multi-turn and non-English evaluation (Section 7). The very high agreement against the hard-prompt human reference is informative, but should not be generalized to all user populations or tasks.

### 2. The judge remains a model with its own blind spots

Producing an independent answer before judging does not guarantee that the judge's answer is correct. It can reward shared misconceptions, miss subtle mathematical or coding errors, or prefer a style resembling its own outputs.

Swapped positions address one source of bias. Strong-verdict weighting, style adjustment, and ensembles address different sources, and none gives a general correctness guarantee. For objectively checkable tasks, automatic execution or exact checking under a safe evaluation harness can provide a complementary signal; Arena-Hard itself does not require executing each generated solution.

### 3. Statistical definitions need implementation-level pinning

There are material differences between the article's signed agreement, the revised paper's all-pairs prose, and the notebook's conditional half-credit implementation. Thresholds, cost estimates, and some surrounding prose also differ by source.

Non-overlapping marginal score intervals are a particular separation heuristic, not the same test as a confidence interval directly constructed for each pair's score difference. Multiple model pairs share data and parameters, and the historical expanded-row bootstrap does not preserve all prompt-level dependencies.

These details do not erase the qualitative separation improvements, but they limit claims that a single headline percentage is a fully specified, implementation-independent statistic.

### 4. Adjustment changes the evaluation target

Style control asks for preference after adjusting for chosen presentation features. That may be desirable for some model-development decisions, but formatting and explanation detail can also genuinely help a user.

The result is a different estimand, not necessarily a universally superior measure. Residual biases, imperfect feature extraction, regularization, omitted style features, and source-population changes can still affect the ranking. The paper's finite verbosity experiments do not establish that adjusted scores can never be manipulated.

### 5. Fresh releases and benchmark contamination

A dynamic construction pipeline can reduce reliance on old public test sets, but requires fresh source data, repeated curation, and versioned releases. The fixed v0.1 set is public, so familiarity, direct optimization, and contamination remain possible.

The original release also depends on historical proprietary model snapshots. If an API snapshot is unavailable or silently changes, regenerating the exact baseline or judge output may be impossible even when every prompt is preserved.

### 6. Subsequent official version: Arena-Hard v2.0

The official repository announces **Arena-Hard v2.0 on 23 April 2025**, with **500 fresh hard prompts**, an additional **250 creative-writing prompts**, newer GPT-4.1/Gemini-2.5 judges, and updated evaluation configurations ([pinned later README](https://github.com/lmarena/arena-hard-auto/blob/48e797c1eea94d4307f4fe2af00cc2e21cbfd10f/README.md)).

It also uses a different reference in its displayed hard-prompt leaderboard, **o3-mini-2025-01-31**, rather than GPT-4-0314. Those scores are not numerically interchangeable with the 2024 v0.1 table. This recap concerns the original article and its BenchBuilder technical paper; v2.0 is a follow-up, not a retroactive replacement for the historical experiment.

### 7. Complementary reading

- [*Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*](https://arxiv.org/abs/2306.05685) explains the preceding LLM-judge framework and its biases.
- [*Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference*](https://arxiv.org/abs/2403.04132) explains the live human-preference platform used as the reference.
- [*Length-Controlled AlpacaEval*](https://arxiv.org/abs/2404.04475) develops regression-based adjustment for answer-length effects.
- [IFEval](benchmark_2023_ifeval.md) complements preference evaluation with verifiable instruction constraints. Its score answers a different question from whether a judge prefers an answer.
- [GPQA](benchmark_2023_gpqa.md) provides expert-written, objectively scored science questions. It illustrates the contrasting trade-off between controlled answer correctness and broad open-ended preference.

## Links

- **arXiv:** [abstract, v2](https://arxiv.org/abs/2406.11939v2) / [HTML, v2](https://arxiv.org/html/2406.11939v2) / [PDF, v2](https://arxiv.org/pdf/2406.11939v2).
- **Original article:** [LMSYS, 19 April 2024](https://lmsys.org/blog/2024-04-19-arena-hard/).
- **Code:** [official Arena-Hard-Auto repository](https://github.com/lmarena/arena-hard-auto).
  - [April implementation snapshot](https://github.com/lmarena/arena-hard-auto/tree/e079ece0f1b7fe8e88e3874d6de742b4897c7f82), **23 April 2024**.
  - [Original scoring and bootstrap implementation](https://github.com/lmarena/arena-hard-auto/blob/e079ece0f1b7fe8e88e3874d6de742b4897c7f82/show_result.py).
  - [Original judge configuration](https://github.com/lmarena/arena-hard-auto/blob/e079ece0f1b7fe8e88e3874d6de742b4897c7f82/config/judge_config.yaml) and [verdict parser / judgment generation](https://github.com/lmarena/arena-hard-auto/blob/e079ece0f1b7fe8e88e3874d6de742b4897c7f82/gen_judgment.py).
  - [Released 500-prompt file](https://github.com/lmarena/arena-hard-auto/blob/e079ece0f1b7fe8e88e3874d6de742b4897c7f82/data/arena-hard-v0.1/question.jsonl).
  - [October snapshot](https://github.com/lmarena/arena-hard-auto/tree/19412d70c6e05f02740c5ffdf2b0c22795d06637), **15 October 2024**.
  - [Style-control math](https://github.com/lmarena/arena-hard-auto/blob/19412d70c6e05f02740c5ffdf2b0c22795d06637/utils_math.py), [Markdown feature extraction](https://github.com/lmarena/arena-hard-auto/blob/19412d70c6e05f02740c5ffdf2b0c22795d06637/add_markdown_info.py), and [statistics notebook](https://github.com/lmarena/arena-hard-auto/blob/19412d70c6e05f02740c5ffdf2b0c22795d06637/notebook/benchmark_statistics.ipynb).
  - [BenchBuilder curation documentation](https://github.com/lmarena/arena-hard-auto/blob/19412d70c6e05f02740c5ffdf2b0c22795d06637/BenchBuilder/README.md).
- **Hugging Face:** [official resource collection](https://huggingface.co/collections/lmarena-ai/arena-hard-auto-680998796296d1462c729b6c) / [dataset repository](https://huggingface.co/datasets/lmarena-ai/arena-hard-auto) / [viewer](https://huggingface.co/spaces/lmarena-ai/arena-hard-viewer). These are evolving resources, not the immutable prompt pin used for the audit above.
- **Project page:** the [original article](https://lmsys.org/blog/2024-04-19-arena-hard/) and [official repository](https://github.com/lmarena/arena-hard-auto).
- **Blog posts:** [original Arena-Hard announcement](https://lmsys.org/blog/2024-04-19-arena-hard/) / [Chatbot Arena hard-prompt category](https://lmsys.org/blog/2024-05-17-category-hard/) / [style-control background](https://lmsys.org/blog/2024-08-28-style-control/).
- **Talks / videos:** no separate recording used as evidence in this recap.
- **OpenReview / venue page:** [ICML 2025 / PMLR proceedings](https://proceedings.mlr.press/v267/li25h.html).
- **Papers-with-Code:** no separate entry used as evidence; official code and data are linked above.
- **Figures:** original Figures 2, 3, 4, and 5 downloaded from arXiv v2; captions here explain their role. The flowchart in this recap is independently authored.
- **Related / successor papers:** [MT-Bench / LLM-as-a-Judge](https://arxiv.org/abs/2306.05685) / [Chatbot Arena](https://arxiv.org/abs/2403.04132) / [Length-Controlled AlpacaEval](https://arxiv.org/abs/2404.04475) / [IFEval recap](benchmark_2023_ifeval.md) / [GPQA recap](benchmark_2023_gpqa.md) / [official v2.0 follow-up](https://github.com/lmarena/arena-hard-auto/blob/48e797c1eea94d4307f4fe2af00cc2e21cbfd10f/README.md).

**BibTeX:**

```bibtex
@inproceedings{pmlr-v267-li25h,
  title = {From Crowdsourced Data to High-quality Benchmarks:
           Arena-Hard and Benchbuilder Pipeline},
  author = {Li, Tianle and Chiang, Wei-Lin and Frick, Evan and
            Dunlap, Lisa and Wu, Tianhao and Zhu, Banghua and
            Gonzalez, Joseph E. and Stoica, Ion},
  booktitle = {Proceedings of the 42nd International Conference
               on Machine Learning},
  series = {Proceedings of Machine Learning Research},
  volume = {267},
  pages = {34209--34231},
  year = {2025},
  publisher = {PMLR},
  url = {https://proceedings.mlr.press/v267/li25h.html}
}

@misc{li2024crowdsourced,
  title = {From Crowdsourced Data to High-Quality Benchmarks:
           Arena-Hard and BenchBuilder Pipeline},
  author = {Tianle Li and Wei-Lin Chiang and Evan Frick and Lisa Dunlap
            and Tianhao Wu and Banghua Zhu and Joseph E. Gonzalez
            and Ion Stoica},
  year = {2024},
  eprint = {2406.11939},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2406.11939}
}
```
