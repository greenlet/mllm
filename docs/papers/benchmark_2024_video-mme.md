# Video-MME: Comprehensive Video Understanding Evaluation - Fu et al., 2024

> **Paper:** *Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis*  
> **arXiv:** [2405.21075v3](https://arxiv.org/abs/2405.21075v3), revised **30 May 2025**; first posted **31 May 2024**.  
> **Venue:** **CVPR 2025**, pp. 24108-24118. This recap follows the latest arXiv version, including its supplementary experimental settings.  
> **Authors:** Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, Peixian Chen, Yanwei Li, Shaohui Lin, Sirui Zhao, Ke Li, Tong Xu, Xiawu Zheng, Enhong Chen, Caifeng Shan, Ran He, and Xing Sun.  
> **Affiliations:** Nanjing University; State Key Laboratory of Cognitive Intelligence; Xiamen University; University of Hong Kong; Peking University; Chinese University of Hong Kong; East China Normal University; Institute of Automation, Chinese Academy of Sciences.

## TL;DR

Video-MME is a human-curated, four-option video question-answering benchmark with **900 videos**, approximately **254 hours** of content, and **2,700 questions**, spanning **six domains**, **30 subcategories**, and short, medium, and long duration groups (abstract; Sections 3.1-3.2). It evaluates not just sampled visual frames but also the contribution of timestamp-aligned subtitles and audio, while separating perception, reasoning, and information-synthesis tasks. In the paper's historical comparison, Gemini 1.5 Pro scores **75.0% without subtitles** and **81.3% with subtitles**, versus GPT-4o's **71.9% / 77.2%** and VILA-1.5's **59.0% / 59.4%** (Table 4). The main lesson is that longer videos expose both sparse observation and long-context reasoning bottlenecks, but reproducing the score requires preserving frame budgets, subtitle access, answer extraction, and evaluation coverage.

## Problem & motivation

### 1. Image competence is only part of video competence

A model can recognize a person, object, or scene in an individual image yet fail to connect events across a video. Video understanding adds questions such as:

- Which earlier event explains a person's later condition?
- What happened before or after another action?
- Which recurring character corresponds to the description in the question?
- What is the narrative or argument of the whole recording?
- How do visual text, spoken statements, and observed actions combine into an answer?

These tasks require more than repeating image recognition over frames. The model must retain relevant evidence, associate entities over time, distinguish distractors, and sometimes combine multiple modalities.

Video-MME's first highlighted example asks for a departure date derived from a visible starting date, the video's day numbering, and information about the relevant place. The second links a person's later appearance to an earlier event, with incorrect candidate causes distributed across other portions of the video (Figure 1; Sections 3.2 and 8).

![Original Figure 1: two questions whose evidence is distributed across long videos and modalities.](_assets/benchmark_2024_video-mme/contextual-question-examples.jpg)

*Original Figure 1.* The time lines show why a single locally plausible frame is insufficient: identifying the right person or place is only one step, and the decisive evidence can appear much earlier or later. The examples illustrate the intended challenge rather than a formal proof that every benchmark question requires the entire video.

### 2. Earlier benchmarks covered limited portions of the problem

The paper argues that prior video benchmarks often emphasize short clips, narrow domains, automatically generated questions, or a single input modality. Table 1 compares their multiple-choice subsets rather than claiming that every statistic describes each source dataset in full.

For context, the table reports average durations of **16.0 seconds for MVBench**, **56.0 seconds for Video-Bench**, and **180.0 seconds for EgoSchema**, versus **1,017.9 seconds for Video-MME** (Table 1). These are historical dataset-comparison entries, not equal-protocol model evaluations.

Video-MME deliberately combines:

1. **Content diversity:** multiple domains and subcategories.
2. **Duration diversity:** from seconds to close to an hour.
3. **Modality diversity:** frames, subtitles, and audio.
4. **Manual annotation and review:** questions intended to depend on video evidence.

It is a benchmark, not a new model architecture. Its title's "first-ever" claim describes the authors' positioning of this combination, not an independently established priority result for every component.

### 3. A long source video does not automatically mean a long model input

A fixed-budget model may see only a handful of frames from a long recording. Its failure can result from never observing the decisive event, not merely from forgetting it.

Conversely, a model that samples much more densely can observe the event but still fail to relate it to distant information. The benchmark therefore measures a combination of **observation policy**, **visual perception**, **cross-modal evidence use**, and **reasoning over the supplied context**.

The paper's comparison is not matched for frame count or inference cost. Those settings are part of the reported evaluation, not incidental details.

## Key idea

### 1. Factor video evaluation by content, duration, and available evidence

For video $v$, let:

$$
z_v=(V_v,S_v,A_v,d_v,c_v,u_v),
$$

where $V_v$ is the video, $S_v$ its subtitle stream when available, $A_v$ its audio, $d_v$ its duration group, $c_v$ its main domain, and $u_v$ its fine-grained subcategory.

Each video has three questions. For question $j$, let:

$$
x_{v,j}=(q_{v,j},O_{v,j},a_{v,j},t_{v,j}),
$$

where $q_{v,j}$ is the question, $O_{v,j}$ its four options, $a_{v,j}\in\{A,B,C,D\}$ the correct option label, and $t_{v,j}$ the task type.

A model-specific sampler supplies frames $F_v$. Optional subtitle or audio inputs are then combined with the question:

$$
y_{v,j}
=M_\theta\left(F_v,\widetilde S_v,\widetilde A_v,q_{v,j},O_{v,j}\right).
$$

$M_\theta$ denotes the evaluated model, $y_{v,j}$ its generated response, and tildes denote the evidence actually passed to it. For frames-only evaluation, both optional streams are absent. For the subtitle setting, $\widetilde S_v$ contains cues aligned to sampled-frame timestamps, not necessarily the full subtitle file.

This formalization is explanatory notation for the benchmark. The paper does not train a new $M_\theta$ or introduce a benchmark-specific loss.

### 2. Score the selected answer, without an LLM judge

Let $E$ extract an option label from the response. The intended question correctness indicator is:

$$
r_{v,j}
=\mathbf 1\left[E(y_{v,j})=a_{v,j}\right].
$$

For a complete benchmark evaluation, accuracy is:

$$
\operatorname{Acc}_{\mathrm{full}}
=\frac{100}{2700}\sum_{v=1}^{900}\sum_{j=1}^{3}r_{v,j}.
$$

$\mathbf 1$ is an indicator. A malformed or absent answer is incorrect under this full-coverage definition. The paper describes extracting model outputs with regular expressions and comparing them with the reference, without an external judge such as ChatGPT (Sections 4.1 and 7).

**Important implementation distinction:** the officially linked evaluation script increments its denominator only when it extracts a nonempty option label. Its printed result is therefore conditional on successful extraction if malformed outputs occur. This behavior is demonstrated and separated from full-coverage accuracy below; it should not be silently assumed to reproduce the equation above for every output file.

### 3. Certificate length estimates how much evidence a human needs

The paper adopts the **certificate-length** concept from EgoSchema. A certificate is a minimum collection of video subclips sufficient for a human verifier to confirm a question's answer.

If the selected evidence intervals are $[s_k,e_k]$, its length is:

$$
L_{\mathrm{cert}}=\sum_k(e_k-s_k).
$$

$s_k$ and $e_k$ are the start and end times in seconds. Certificate length is not the temporal distance between the first and last evidence pieces, the total source duration, or an exact minimum model frame budget.

The paper estimates it on a sample, not all 2,700 questions. It gives an additional view of temporal difficulty without treating a long source video as proof that every moment is necessary.

## How it works

### 1. Complete benchmark pipeline

```mermaid
flowchart TD
    H["Six domains and thirty subcategories"] --> V["Collect short, medium, and long YouTube videos"]
    V --> Q["Watch complete video and write three four-option questions"]
    Q --> R["Independent annotation review"]
    R --> T["Text-only Gemini screening and question revision"]
    T --> D["900 videos and 2700 validated questions"]
    D --> F["Model-specific frame sampling"]
    F --> I["Frames-only input"]
    F --> S["Optional subtitle cues at sampled timestamps"]
    D --> A["Optional audio for supported models"]
    I --> M["Multimodal model inference"]
    S --> M
    A --> M
    M --> P["Save original response for every question"]
    P --> E["Extract A, B, C, or D"]
    E --> C["Compare extracted label with reference"]
    C --> G["Report duration, domain, subcategory, task, and overall accuracy"]
    P --> X["Audit malformed responses and coverage separately"]
    X --> G
```

This is a reconstruction of the evaluation flow, not an architecture proposed by the authors. Different models use different vision encoders, frame-token compressors, language backbones, and context capacities.

### 2. Source collection and duration groups

Section 3.1 collects videos from YouTube using a domain/subcategory hierarchy. The duration groups are:

| Group | Intended source-video interval | Videos | Questions |
|---|---|---:|---:|
| Short | Less than 2 minutes | 300 | 900 |
| Medium | 4-15 minutes | 300 | 900 |
| Long | 30-60 minutes | 300 | 900 |
| All | Approximately 11 seconds to 1 hour overall | 900 | 2,700 |

*Source: Sections 3.1-3.2 and Table 1; counts confirmed against the public annotations.*

These are deliberately separated bands, not an exhaustive partition of all possible video lengths. There are gaps between short and medium, and between medium and long.

The paper reports **744 subtitle files** and **900 audio files** for the 900 videos (Sections 3.1-3.2). The official README further says that all long videos have subtitles. Subtitle availability does not mean every sampled timestamp has a subtitle cue or that every model sees a full transcript.

### 3. Domain hierarchy and weighting

The complete six-domain hierarchy is:

| Domain | Subcategories | Videos | Questions |
|---|---|---:|---:|
| Knowledge | Humanity & History; Literature & Art; Biology & Medicine; Finance & Commerce; Astronomy; Geography; Law; Life Tip; Technology | 270 | 810 |
| Film & Television | Animation; Movie & TV Show; Documentary; News Report | 120 | 360 |
| Sports Competition | Esports; Basketball; Football; Athletics; Other Sports | 150 | 450 |
| Artistic Performance | Stage Play; Magic Show; Variety Show; Acrobatics | 120 | 360 |
| Life Record | Handicraft; Food; Fashion; Daily Life; Travel; Pet & Animal; Exercise | 210 | 630 |
| Multilingual | Multilingual | 30 | 90 |
| All | 30 subcategories | 900 | 2,700 |

*Hierarchy: Figure 2 and the officially linked evaluator's category lists. Counts: complete public annotation snapshot.*

Each subcategory contains **30 videos**, with **10 per duration group**, and therefore **90 questions**, with **30 per duration group** (public annotation audit).

This balances subcategories, not the six main domains. A global question-weighted score gives Knowledge and Life Record more weight because they contain more subcategories. A simple mean of the six domain accuracies is a different statistic.

The prose in Section 3.1 and the README says "six" but its inline list omits Artistic Performance. Figure 2, the evaluator, and the actual annotations include it; use the complete hierarchy above rather than reconstructing a five-domain benchmark.

![Original Figure 2: domain hierarchy, duration distribution, and task composition.](_assets/benchmark_2024_video-mme/dataset-domains-duration-tasks.png)

*Original Figure 2.* The left panel makes the unequal main-domain sizes visible. The right panels show that long videos are not simply longer copies of the short-video tasks: their questions place more emphasis on reasoning and information synthesis.

### 4. Question creation, independent review, and text-only filtering

The annotation process has three stages (Section 3.1):

1. **Watch the complete video.** Annotators with strong English proficiency and vision-language research experience repeatedly view the content and construct three questions per video.
2. **Write four options.** Each question should be grounded in the recording, with a designated correct answer and logically consistent distractors.
3. **Independent review.** Another annotator checks language clarity, answerability, option consistency, and correctness.

The authors additionally give text-only questions to Gemini 1.5 Pro and return questions answerable without video evidence for revision. Their example is a question whose wording already identifies Argentina's number 10 and his famous 2022 achievement.

The paper reports **less than 15% accuracy** in the resulting text-only setup (Section 3.1). This is the authors' diagnostic result under their screening protocol, not a guarantee that all future language-only systems will score below that threshold.

Filtering against one model introduces a model-dependent selection effect. Manual review and text-only screening reduce obvious shortcuts, but do not prove absence of language priors, memorization, or all answer-option biases.

### 5. Twelve task types

The benchmark labels each question by one of 12 task types. The table below gives their intended interpretation and audited question counts:

| Task type | What it tests | Short | Medium | Long | Total |
|---|---|---:|---:|---:|---:|
| Temporal Perception | Identify an observable time-related property or order without the broader causal inference demanded by temporal reasoning. | 18 | 31 | 6 | 55 |
| Spatial Perception | Read positions or spatial relationships directly from the visual evidence. | 30 | 21 | 3 | 54 |
| Attribute Perception | Identify properties such as appearance, color, or other attributes of relevant entities. | 122 | 73 | 27 | 222 |
| Action Recognition | Identify the action being performed rather than explain its cause or consequences. | 131 | 119 | 63 | 313 |
| Object Recognition | Identify the relevant object or entity in the recording. | 168 | 132 | 54 | 354 |
| OCR Problems | Read visual text needed to answer the question. | 57 | 68 | 14 | 139 |
| Counting Problem | Count objects or occurrences, potentially requiring evidence from multiple frames. | 125 | 95 | 48 | 268 |
| Temporal Reasoning | Infer relationships across events or combine temporal clues to reach an answer. | 13 | 73 | 91 | 177 |
| Spatial Reasoning | Infer spatial relationships beyond directly recognizing a visible position. | 27 | 18 | 11 | 56 |
| Action Reasoning | Explain or infer aspects of actions, including motivations and consequences. | 47 | 58 | 180 | 285 |
| Object Reasoning | Infer relationships or conclusions concerning objects or tracked entities. | 80 | 134 | 240 | 454 |
| Information Synopsis | Synthesize the recording's broader content, purpose, or narrative. | 82 | 78 | 163 | 323 |
| All | Every question | 900 | 900 | 900 | 2,700 |

*Task labels: Figure 2 and official evaluator. Counts: complete public annotations. Descriptions explain the label meanings; the paper does not supply an exhaustive formal labeling decision tree.*

For the four explicitly named reasoning types, the proportion rises from **167/900** short questions to **283/900** medium and **522/900** long questions. Information Synopsis contributes another **82**, **78**, and **163**, respectively (calculated from the audited task counts).

Thus a short-to-long accuracy drop confounds duration with question composition. It is not a controlled experiment that changes only the source length.

### 6. Frame sampling and synchronization

Section 7 provides the most detailed historical frame budgets:

| Model | Frame extraction in the paper |
|---|---|
| Gemini 1.5 Pro | 1 frame per second for short and medium videos; 1 frame every 2 seconds for long videos, for API stability. |
| GPT-4V | 10 uniformly sampled frames. |
| GPT-4o | 384 uniformly sampled frames. |
| Video-LLaVA | 8 uniformly sampled frames. |
| VideoChat2-Mistral | 16 uniformly sampled frames. |
| ShareGPT4Video | 16 uniformly sampled frames. |
| ST-LLM | 64 uniformly sampled frames. |
| Chat-UniVi-V1.5 | 64 uniformly sampled frames. |
| VITA-1.0 | 32 uniformly sampled frames. |
| VITA-1.5 | 16 uniformly sampled frames. |
| LLaVA-NeXT-Video | 32 uniformly sampled frames. |
| VILA-1.5 | 8 uniformly sampled frames. |
| Qwen-VL-Chat | 4 uniformly sampled frames. |
| Qwen-VL-Max | 4 uniformly sampled frames. |
| InternVL-Chat-V1.5 | 10 uniformly sampled frames. |
| Gemini 1.5 Flash | No separate explicit frame-budget entry in this supplementary list. |

*Source: Section 7, Frame Extraction. "Uniformly" refers to the paper's general description for the non-Pro models, following their official settings.*

The README's **15 June 2024** update says GPT-4o was changed from **10** website-sampled frames to **384** frames at **512 x 512** resolution, reaching **71.9%** overall. This is a protocol/history detail, not an isolated frame-budget ablation: the same update also replaces broken or potentially broken videos and reannotates them.

For duration $D$ seconds and a fixed frame budget $K$, the approximate evidence density is:

$$
\rho_{\mathrm{frames}}\approx\frac{K}{D},
\qquad
\Delta t\approx\frac{D}{K}.
$$

$\rho_{\mathrm{frames}}$ is sampled frames per second, and $\Delta t$ an approximate interval. Exact spacing depends on the sampler. With a fixed $K$, longer videos spread observations more sparsely.

For a hypothetical **60-minute video and eight frames**, $\Delta t$ is approximately **450 seconds**, or **7.5 minutes**. This is an illustrative calculation, not an additional reported model experiment.

### 7. What the linked frame/subtitle helper actually does

The official README links [video-slicer](https://github.com/look4u-ok/video-slicer), rather than including a universal extraction implementation in the main repository. Its inspected helper selects the middle of equal index segments:

$$
\delta=\frac{N-1}{K},\qquad
b_i=\operatorname{round}(\delta i),\qquad
f_i=\left\lfloor\frac{b_i+b_{i+1}}{2}\right\rfloor,
\quad i=0,\ldots,K-1,
$$

where $N$ is the source frame count, $K$ the desired sample count, $b_i$ the rounded segment boundary, and $f_i$ the selected frame index.

This formula describes the linked helper, not a guarantee that every evaluated model used exactly that implementation.

The helper converts a selected frame index to a time, finds the **first subtitle cue whose start is strictly before and end strictly after that time**, replaces subtitle line-break markup with spaces, and appends nonempty cue text in sampled-frame order.

Reproduction consequences include:

- A frame at a cue boundary does not match under those strict comparisons.
- A cue can be appended more than once if multiple sampled frames fall within it.
- A sampled frame with no active cue contributes no subtitle text.
- If a requested frame count exceeds available frames, repeated selected indices can occur.

Do not assume the resulting subtitle text equals all speech in the video. The helper also manages output directories and depends on OpenCV, NumPy, and subtitle-processing libraries; only its logic was inspected here, not the full media pipeline executed.

### 8. Prompt and optional modalities

The common prompt asks for only the answer letter:

```text
This video's subtitles are listed below:
[Subtitles]
Select the best answer to the following multiple-choice question based on
the video. Respond with only the letter (A, B, C, or D) of the correct option.
[Question and options]
The best answer is:
```

For the no-subtitle condition, remove the subtitle preamble and content. Section 7 says the model's default multiple-choice prompt is used when available; otherwise the standardized prompt is used.

The modalities should remain distinct:

- **Frames only:** sampled images without subtitle or audio evidence.
- **Frames + subtitles:** text from cues aligned to the selected frames.
- **Frames + audio:** audio provided to an audio-capable system; this is not equivalent to silently giving every model an ASR transcript.

The main cross-model table compares with and without subtitles. The detailed frames/subtitles/audio comparison in Table 5 is for **Gemini 1.5 Pro**. Most historical open models did not support audio, so the paper omits their audio comparisons (Section 4.2).

Section 7 also uses the broad phrase "complete subtitles/audios" when describing the input format. The more specific subtitle rule in that section, Table 4's caption, and the official README says to use timestamp-aligned sampled cues. Full-transcript evaluation is a different evidence budget and should be labeled accordingly.

### 9. Output organization and answer extraction

The evaluator expects a **video-grouped JSON list**: each item has `video_id`, `duration`, `domain`, `sub_category`, and a `questions` list. Each question contains its identifier, task, text, options, answer, and the generated `response`.

The Hugging Face annotations are instead **question-level rows**, with the video fields repeated three times. They must be grouped consistently before feeding this particular evaluator.

The official output template is only an example with **three short videos and nine questions**, not the complete 900-video annotation file. It also contains trailing commas after response values and therefore fails strict JSON parsing as downloaded. A newly generated results file should be valid JSON, not a literal copy of that invalid example.

#### Exact behavior of the officially linked parser

At the inspected revision, `extract_characters_regex`:

1. Strips whitespace at the edges.
2. Performs case-sensitive removal of a fixed set of answer-prefix strings.
3. Returns the **first uppercase `A`, `B`, `C`, or `D` anywhere in the remaining text**.
4. Returns an empty string if no such character is found.

The prefix list has missing commas between some adjacent Python string literals. Consequently, phrases intended to be separate are concatenated: for example, `Best answer:` is not removed as its own entry in that list.

This is not a word-boundary-aware answer extractor and does not reliably interpret explanatory sentences.

| Response fixture | Extracted label | Why |
|---|---|---|
| `B` | B | Requested single-letter format. |
| `Answer: C.` | C | Recognized prefix removed. |
| `The best answer is B.` | B | Recognized prefix removed. |
| `b` | Empty | Lowercase option not accepted. |
| `A or B` | A | First uppercase candidate wins. |
| `Because the person returns, option D is correct.` | B | The initial letter of "Because" matches before the intended option. |
| `Best answer: C` | B | The unremoved prefix itself contains a matching uppercase letter. |
| Empty response | Empty | No option extracted. |
| `I cannot decide.` | Empty | No uppercase option character. |

*Fixtures executed against the unchanged function extracted from the officially linked script. These are parser tests, not benchmark model results.*

Returning exactly one uppercase option label avoids these particular formatting hazards. Replacing the parser with a stricter one can be sensible for a new system, but it changes evaluation behavior and must be disclosed.

### 10. Denominator and missing-response behavior

The inspected script increments `answered` only if the extracted answer is nonempty:

$$
H=\{(v,j):E(y_{v,j})\neq\varnothing\},
\qquad
\operatorname{Acc}_{\mathrm{linked}}
=100\frac{\sum_{(v,j)\in H}r_{v,j}}{|H|}.
$$

$H$ is the extractable-answer subset. If $H$ is empty, the script prints zero rather than dividing by zero.

A fixture with one correct label, one wrong label, and one unextractable response produces **50.0%** in the script, not **33.3%** over all three questions. A file can therefore have complete video records but still obtain a score whose denominator excludes some questions.

With `skip_missing=False`, the evaluator checks that each selected duration group contains **300 video items**. It does not establish unique video IDs, exactly three questions per item, full question-ID coverage, or correspondence with a separate trusted ground-truth file. It reads reference labels from the results file itself.

With `skip_missing=True`, video items marked missing are skipped. That mode is useful for diagnostics but is not a complete-benchmark result.

For a reliable new run:

1. Validate all expected video and question identities against trusted annotations.
2. Preserve reference answers and all metadata unchanged.
3. Save every raw response, including refusals and failures.
4. Report extraction coverage alongside the linked score.
5. Also report a fixed-denominator result if malformed answers occur.
6. Label partial runs and modified parsing policies explicitly.

The code evidence does not establish that these issues caused any particular published Table 4 number; record-level historical predictions would be required to attribute that.

## Training / data

### 1. The contribution is evaluation, not a new training recipe

Video-MME does not train a new benchmark-specific model, loss, optimizer, or schedule. The models in its tables have heterogeneous pretrained backbones, instruction tuning, context windows, visual tokenization, and modality support.

The benchmark's questions and videos are newly collected and annotated rather than assembled from existing video-QA datasets (official README). That does not imply the source YouTube material was absent from every evaluated model's pretraining data.

Frame extraction, resolution, model prompts, and hosted API behavior are part of the inference protocol. The paper does not specify one universal compute budget, temperature, or output-token limit across all systems.

### 2. Released annotation schema and count audit

The [officially linked Hugging Face dataset](https://huggingface.co/datasets/lmms-eval/Video-MME) uses the `videomme` configuration and `test` split. Each of the **2,700 rows** has:

| Field | Meaning |
|---|---|
| `video_id` | Benchmark video identifier, such as a zero-padded numeric string. |
| `duration` | `short`, `medium`, or `long`. |
| `domain` | One of the six main domains. |
| `sub_category` | One of the 30 fine-grained categories. |
| `url` | Source YouTube URL. |
| `videoID` | Source YouTube video identifier. |
| `question_id` | Globally unique question identifier. |
| `task_type` | One of the 12 task labels. |
| `question` | English question text. |
| `options` | Four candidate-answer strings. |
| `answer` | Correct label A, B, C, or D. |

The full public annotation audit found:

- **900 unique benchmark videos and 900 unique source video IDs**.
- **Three questions per video** and **2,700 unique question IDs**.
- **900 questions in each duration group**.
- **30 subcategories**, each represented in all three groups.
- Nonempty question text, four labeled options, and valid uppercase answer labels.

These checks concern metadata structure, not independent reannotation or decoding of every source video.

### 3. Answer-label balance

The released answer counts are:

| Label | Questions | Share |
|---|---:|---:|
| A | 677 | 25.1% |
| B | 735 | 27.2% |
| C | 684 | 25.3% |
| D | 604 | 22.4% |
| All | 2,700 | 100% |

*Counts: complete released annotations. Rounded shares: consistent with Section 3.2.*

Uniform random selection among four labels has expected accuracy **25%**. Always choosing B yields **27.2%** on this released label distribution. The distribution is approximately balanced, not exactly uniform, and label balance alone does not rule out question-text or option-content shortcuts.

### 4. Video and text statistics

Table 1's Video-MME rows:

| Subset | Videos | Questions | Mean video seconds | QA-field statistic | Subtitle-field statistic |
|---|---:|---:|---:|---:|---:|
| Short | 300 | 900 | 80.7 | 28.7 | 198.6 |
| Medium | 300 | 900 | 515.9 | 32.8 | 1,425.6 |
| Long | 300 | 900 | 2,466.7 | 45.6 | 6,515.6 |
| All | 900 | 2,700 | 1,017.9 | 35.7 | 3,086.5 |

*Source: Table 1. Its caption calls the textual fields "tokens"; Table 2 instead calls its analysis average word counts. These are published source statistics, not a specified shared model-tokenizer budget.*

The overall duration statistic corresponds to approximately **254.5 hours** when multiplied by 900 videos, consistent with the abstract's approximately **254 hours**. The printed group means do not exactly reproduce the printed overall mean: their equal-weight average is **1,021.1 seconds**, versus **1,017.9**. The paper does not supply enough raw duration metadata here to resolve that difference; neither value should be silently rewritten.

Table 2's average word counts:

| Subset | Question | Options | Answer | Subtitles |
|---|---:|---:|---:|---:|
| Short | 11.5 | 17.2 | 4.0 | 198.6 |
| Medium | 12.2 | 20.6 | 5.0 | 1,425.6 |
| Long | 14.5 | 31.0 | 7.5 | 6,515.6 |
| All | 12.7 | 22.9 | 5.5 | 3,086.5 |

*Source: Table 2. "Answer" here is a textual-answer-field statistic, not the number of characters in the single-letter evaluation label.*

Long-video subtitles contain much more text than the questions themselves. However, these full-field statistics should not be mistaken for the amount of subtitle text actually passed in the aligned-frame evaluation.

### 5. Certificate-length sampling

The authors randomly sample **three videos from each class** for their certificate analysis (Section 3.2). The paper does not give a complete all-question certificate annotation or sufficient detail to reinterpret that as a population-wide exact minimum.

| Video group | Mean source seconds | Median certificate seconds | Mean certificate seconds |
|---|---:|---:|---:|
| EgoSchema reference | 180.0 | Approximately 100 | n/a |
| Short sampled group | 82.5 | 26.0 | 28.8 |
| Medium sampled group | 562.7 | 164.7 | 160.0 |
| Long sampled group | 2,385.5 | 890.7 | 967.7 |

*Source: Table 3. These source-video means refer to the certificate-analysis sample, unlike Table 1's full-subset statistics.*

The medium and long sampled groups require substantially longer evidence than the short group. A certificate can consist of separated intervals, so even a relatively short total evidence duration may require locating clues spread across a much longer recording.

### 6. Data access and restrictions

The main README restricts Video-MME to academic research, prohibits commercial use, retains video ownership with the original owners, and places restrictions on redistribution and modification.

This recap does not redistribute the video or subtitle archives. Its local images are the paper's explanatory figures, used to explain the method and findings. Users should consult the current dataset terms and source-video rights before collecting, processing, or distributing the underlying media.

## Results

### 1. Historical cross-model comparison

Table 4 reports percentages. Each pair below is **without subtitles / with subtitles**.

| Model | LLM parameters | Short | Medium | Long | Overall |
|---|---|---|---|---|---|
| Qwen-VL-Chat | 7B | 46.9 / 47.3 | 38.7 / 40.4 | 37.8 / 37.9 | 41.1 / 41.9 |
| Qwen-VL-Max | Not disclosed | 55.8 / 57.6 | 49.2 / 48.9 | 48.9 / 47.0 | 51.3 / 51.2 |
| InternVL-Chat-V1.5 | 20B | 60.2 / 61.7 | 46.4 / 49.1 | 45.6 / 46.6 | 50.7 / 52.4 |
| Video-LLaVA | 7B | 45.3 / 46.1 | 38.0 / 40.7 | 36.2 / 38.1 | 39.9 / 41.6 |
| ST-LLM | 7B | 45.7 / 48.4 | 36.8 / 41.4 | 31.3 / 36.9 | 37.9 / 42.3 |
| ShareGPT4Video | 8B | 48.3 / 53.6 | 36.3 / 39.3 | 35.0 / 37.9 | 39.9 / 43.6 |
| VideoChat2-Mistral | 7B | 48.3 / 52.8 | 37.0 / 39.4 | 33.2 / 39.2 | 39.5 / 43.8 |
| Chat-UniVi-V1.5 | 7B | 45.7 / 51.2 | 40.3 / 44.6 | 35.8 / 41.8 | 40.6 / 45.9 |
| VITA-1.5 | 7B | 67.0 / 69.9 | 54.2 / 55.7 | 47.1 / 50.4 | 56.1 / 58.7 |
| VITA-1.0 | 8 x 7B | 65.9 / 70.4 | 52.9 / 56.2 | 48.6 / 50.9 | 55.8 / 59.2 |
| LLaVA-NeXT-Video | 34B | 61.7 / 65.1 | 50.1 / 52.2 | 44.3 / 47.2 | 52.0 / 54.9 |
| VILA-1.5 | 34B | 68.1 / 68.9 | 58.1 / 57.4 | 50.8 / 52.0 | 59.0 / 59.4 |
| GPT-4V | Not disclosed | 70.5 / 73.2 | 55.8 / 59.7 | 53.5 / 56.9 | 59.9 / 63.3 |
| GPT-4o | Not disclosed | 80.0 / 82.8 | 70.3 / 76.6 | 65.3 / 72.1 | 71.9 / 77.2 |
| Gemini 1.5 Flash | Not disclosed | 78.8 / 79.8 | 68.8 / 74.7 | 61.1 / 68.8 | 70.3 / 75.0 |
| Gemini 1.5 Pro | Not disclosed | 81.7 / 84.5 | 74.3 / 81.0 | 67.4 / 77.4 | 75.0 / 81.3 |

*Source: complete Table 4, arXiv v3. The parameter column is the reported language-model size, not a standardized total multimodal parameter count. These are historical results, not the current leaderboard.*

#### What the comparison establishes

- **Gemini 1.5 Pro leads the listed systems**, with a **3.1-point** no-subtitle advantage over GPT-4o and a **15.1-point** advantage over GPT-4V (calculated from Table 4).
- **VILA-1.5 leads the listed open models overall**, while **VITA-1.5** is the strongest listed 7B video model in the no-subtitle comparison (Section 4.2; Table 4).
- **Image models can generalize to multi-frame evaluation:** Qwen-VL-Max and InternVL-Chat-V1.5 are close to LLaVA-NeXT-Video overall, but that does not prove their temporal representations are equivalent.
- **Every listed system declines from short to long** in both subtitle conditions (Table 4). The decline combines a changing task mix, sparser observation for fixed-frame models, and longer-context reasoning.

#### Subtitles are beneficial on average, not universally

GPT-4o improves from **71.9 to 77.2**, ST-LLM from **37.9 to 42.3**, and VITA-1.5 from **56.1 to 58.7** (Table 4).

However, Qwen-VL-Max decreases from **51.3 to 51.2** overall and from **48.9 to 47.0** on long videos. VILA-1.5 decreases from **58.1 to 57.4** on medium videos. These counterexamples matter: extra text can be distracting, incomplete, or difficult to integrate.

The paper's prose says subtitles consistently improve open models. The actual table supports a broader trend, not improvement in every individual row and subset.

### 2. Gemini 1.5 Pro modality comparison by duration

| Duration | Frames | Frames + subtitles | Frames + audio |
|---|---:|---:|---:|
| Short | 81.7 | 84.5 | 83.6 |
| Medium | 74.3 | 81.0 | 79.5 |
| Long | 67.4 | 77.4 | 73.6 |
| Overall | 75.0 | 81.3 | 79.4 |

*Source: Table 5. Percentages; separate modality conditions, not all three streams jointly supplied.*

Table 5 prints overall gains of **+6.2** for subtitles and **+4.3** for audio. Subtracting its rounded overall endpoints instead gives **6.3** and **4.4** points. The differences can arise from rounding underlying values, so retain the reported deltas with their source rather than treating printed endpoints as exact raw results.

The printed subtitle gains by duration are **+2.8**, **+6.7**, and **+10.1**; audio gains are **+1.9**, **+5.2**, and **+6.2** (Table 5). The long subtitle endpoint difference is **10.0** using the rounded scores. Again, distinguish published deltas from subtraction of rounded endpoints.

The pattern supports stronger assistance from extra modalities on longer videos. It does not establish that subtitles always dominate audio for every subcategory or that the same relative gains apply to models with different frame budgets.

### 3. Gemini 1.5 Pro domain-level modality results

Overall domain accuracies:

| Domain | Frames | Frames + subtitles | Frames + audio |
|---|---:|---:|---:|
| Knowledge | 74.1 | 83.2 | 80.9 |
| Film & Television | 77.9 | 81.8 | 82.4 |
| Sports Competition | 68.6 | 77.7 | 74.6 |
| Artistic Performance | 78.8 | 81.5 | 78.8 |
| Life Record | 77.4 | 80.3 | 78.0 |
| Multilingual | 78.2 | 85.9 | 89.7 |

*Source: Table 5's overall rows. The overall benchmark score is not the unweighted average of these six domains.*

Knowledge gains from linguistic evidence, while sports remains relatively difficult in the frame-only condition. Audio is stronger than subtitles for the aggregate Multilingual entry, and Film & Television also slightly favors audio in this table.

Long-video domain accuracies:

| Domain | Frames | Frames + subtitles | Frames + audio |
|---|---:|---:|---:|
| Knowledge | 73.4 | 83.0 | 81.1 |
| Film & Television | 70.1 | 71.4 | 73.2 |
| Sports Competition | 58.3 | 77.5 | 72.6 |
| Artistic Performance | 63.3 | 70.0 | 63.3 |
| Life Record | 65.1 | 74.6 | 66.7 |
| Multilingual | 70.8 | 87.5 | 83.3 |

*Source: Table 5's long rows.*

Long sports questions gain **19.2 points** with subtitles, and long multilingual questions gain **16.7** with subtitles or **12.5** with audio, as printed in Table 5. These are category-specific historical effects, not guaranteed general improvement magnitudes.

Some conditions are negative: for example, short Life Record decreases from **88.1** frame-only to **86.6** with subtitles and **85.6** with audio; medium Multilingual decreases from **87.5** to **83.3** with subtitles but increases to **100.0** with audio (Table 5). Additional modalities can supply missing clues, but can also add noise or compete with visual evidence.

The Multilingual domain contains only **30 questions per duration group** in the released annotations. Such small groups need care when interpreting extreme percentages, especially when the implementation's extractable-answer denominator can vary.

### 4. Task-level performance and qualitative evidence

![Original Figure 3: task-level comparison of Gemini 1.5 Pro, GPT-4o, VILA-1.5, and InternVL-Chat-V1.5.](_assets/benchmark_2024_video-mme/task-performance-radar.png)

*Original Figure 3.* The radar compares task profiles rather than only the overall score. Counting is a shared weakness, while the proprietary systems generally have stronger perception and reasoning coverage. This recap does not estimate additional exact numeric scores from the plot's geometry.

Section 8 analyzes the two Figure 1 cases:

- In the date example, recognizing a displayed date is insufficient; the model must combine day numbering and context correctly.
- In the event example, several models associate the target person with the wrong nearby event. LLaVA-NeXT-Video and Gemini 1.5 Pro connect the relevant event at **03:35** to the later appearance at **27:30**.

*Source: Section 8.*

These cases demonstrate distinct error stages: visual/text recognition, arithmetic or temporal inference, entity association, and locating the relevant cause. The date illustration uses Day 1 as the starting day; Day 10 is nine elapsed days later. Do not convert the appendix's informal "10 days after" wording into a different ground-truth date.

### 5. Interpreting published aggregates carefully

The three duration groups contain equal question counts in the public annotations. Under a complete fixed-denominator evaluation, the overall accuracy would be their equal-weight mean.

Some Table 4 Gemini entries do not satisfy that relationship beyond one-decimal rounding:

| Model / condition | Mean of printed duration percentages | Printed overall |
|---|---:|---:|
| Gemini 1.5 Flash, no subtitles | 69.57 | 70.3 |
| Gemini 1.5 Flash, subtitles | 74.43 | 75.0 |
| Gemini 1.5 Pro, no subtitles | 74.47 | 75.0 |
| Gemini 1.5 Pro, subtitles | 80.97 | 81.3 |

*Calculated from Table 4, not new benchmark runs.*

The officially linked scorer permits varying extractable-response denominators, but the paper does not provide enough record-level evidence to conclude that this is the cause of these differences. Preserve the published values as reported, disclose the mismatch, and do not reverse-engineer exact raw success counts from the printed percentages.

This is different from Table 5's small endpoint-versus-delta differences, which are compatible with rounding of underlying values.

### 6. What was verified for this recap

Validation includes complete annotation metadata, published table values, answer-parser edge cases, and the linked evaluator's denominator behavior. It does not include:

- Rerunning the historical multimodal models or hosted APIs.
- Downloading and decoding all video, subtitle, or audio archives.
- Reproducing the full OpenCV/subtitle extraction pipeline.
- Independently verifying every annotation against its source video.
- Establishing current state of the art from the live leaderboard.

This preserves a clear distinction between source verification and full model-evaluation reproduction.

## Limitations & follow-ups

### 1. Unequal evidence and compute budgets

Four frames, eight frames, hundreds of frames, and variable-rate sampling are materially different observation policies. Model rankings reflect those budgets alongside architecture and training.

Subtitle access is also coupled to the sampled-frame timestamps. A denser frame policy can yield both more visual evidence and more subtitle cues. A full-transcript run or audio-transcription workaround is not automatically comparable with the published aligned-cue setting.

A strong follow-up evaluation would report frame count, effective sampling rate, resolution, token budget, subtitle coverage, audio policy, and inference cost together.

### 2. Duration effects are not isolated causal tests

Long videos contain more reasoning and synopsis questions. Fixed-frame models also see lower evidence density, while large-context models may struggle even after denser sampling.

The paper identifies these three explanations, but does not independently randomize them. Longer source duration is not proof of a specific context-memory failure. Matched task distributions and controlled evidence budgets would help separate perception, retrieval, and reasoning.

### 3. Scoring and coverage can distort comparisons

The linked regular expression can select a letter inside a word, and malformed responses are excluded from its denominator. Video-count assertions alone do not prove complete question coverage.

For future runs, retain raw responses, track extraction failures, validate identities, and specify whether reported accuracy is fixed-denominator or conditional on extraction. A parser change should be versioned and disclosed, not silently retrofitted to the paper's scores.

### 4. Annotation screening is valuable but incomplete

Human review and text-only Gemini screening reduce obvious language-only shortcuts, but only against a particular model/protocol. They do not establish universal video dependence or freedom from memorized source content.

The four-choice format also measures recognition among supplied alternatives, not unconstrained video description, temporal grounding, or open-ended explanation quality. Certificate annotations cover a sample rather than every question.

### 5. Coverage and weighting remain specific to this benchmark

Subcategories are balanced, but main domains and task labels are not. Multilingual is a small domain rather than an exhaustive per-language suite. The selected duration bands omit intermediate intervals.

A single overall percentage should be accompanied by duration, domain, and task breakdowns. It is not a universal score for all real-world video understanding.

### 6. Source availability, licensing, and version drift

YouTube videos can disappear or change availability. The official June 2024 update replaced broken or potentially broken links and reannotated them, demonstrating that data snapshots matter.

Hosted model APIs, repository ownership, datasets, and public leaderboards also evolve. The current dataset resolves from the originally linked `lmms-lab/Video-MME` namespace to `lmms-eval/Video-MME`; the main repository resolves from `BradyFU/Video-MME` to `MME-Benchmarks/Video-MME`.

The current metadata inspection is not a guarantee that every historical paper run used byte-identical annotations. Pin the actual files used in a new run and comply with the dataset's research-only and redistribution restrictions.

### 7. Directions proposed by the authors

Section 5 suggests:

- **Long-context architectures and infrastructure:** reduce the limits imposed by long visual sequences, including efficient attention and context extension.
- **Question-sensitive frame selection or temporal compression:** identify important evidence or reduce video-token cost rather than uniformly spending a tiny fixed budget.
- **Training data for complex temporal reasoning:** move beyond predominantly short video supervision.
- **Improved annotation and synthesis:** use human-in-the-loop and automated assistance to obtain more challenging long-video data.

These are research directions, not methods evaluated as new components in this paper. Compression must preserve decisive events; a lower token count is not useful if the evidence required for the answer is removed.

### 8. Related benchmarks

- **[EgoSchema](https://arxiv.org/abs/2308.09126)** emphasizes long-horizon egocentric video understanding and supplies the certificate-length idea used here. Its videos and question distribution differ from Video-MME's broad domains and three duration groups.
- **[LongVideoBench](https://arxiv.org/abs/2407.15754)** examines long-context interleaved video-language understanding. It offers a complementary view of the interaction between visual input and language evidence.
- **[MMBench-Video](https://arxiv.org/abs/2406.14515)** studies holistic understanding of long-form multi-shot videos. Its task and evaluation choices should not be treated as interchangeable with four-option Video-MME accuracy.
- **[MMMU](benchmark_2023_mmmu.md)** and **[MathVista](benchmark_2023_mathvista.md)** provide complementary visual knowledge/reasoning evaluations, but do not establish video-temporal competence.
- **[OCRBench](benchmark_2023_ocrbench.md)** isolates text-reading and text-grounded capabilities across image/document tasks. It helps contextualize Video-MME's OCR questions, while using a different substring-based metric.

## Links

- **arXiv:** [abs, pinned v3](https://arxiv.org/abs/2405.21075v3); [HTML, pinned v3](https://arxiv.org/html/2405.21075v3); [PDF, pinned v3](https://arxiv.org/pdf/2405.21075v3).
- **Code:** [official repository](https://github.com/MME-Benchmarks/Video-MME); [inspected main-repository revision](https://github.com/MME-Benchmarks/Video-MME/tree/9be3eb1e1d1789259524ee27f2054da538c535c5).
- **Evaluation:** [officially linked evaluator, pinned](https://github.com/thanku-all/parse_answer/blob/afd52cfe3dde5b3685e0d4f760c10c756860c758/eval_your_results.py); [official output template, pinned](https://github.com/MME-Benchmarks/Video-MME/blob/9be3eb1e1d1789259524ee27f2054da538c535c5/evaluation/output_test_template.json); [linked media helper, pinned](https://github.com/look4u-ok/video-slicer/blob/aff7000a2abd9e8a4fe2d345f0595c80cb236fde/slice_and_extract.py).
- **Hugging Face:** [current dataset namespace](https://huggingface.co/datasets/lmms-eval/Video-MME); [inspected dataset revision](https://huggingface.co/datasets/lmms-eval/Video-MME/tree/ead1408f75b618502df9a1d8e0950166bf0a2a0b); [originally linked namespace](https://huggingface.co/datasets/lmms-lab/Video-MME).
- **Source pins:** main repository `9be3eb1e1d1789259524ee27f2054da538c535c5`, **19 December 2026**; linked evaluator `afd52cfe3dde5b3685e0d4f760c10c756860c758`, **23 June 2024**; media helper `aff7000a2abd9e8a4fe2d345f0595c80cb236fde`, **18 June 2024**. Public annotations were fetched through the dataset viewer on **26 December 2026**; the dataset revision was checked unchanged before and after the fetch. The viewer does not attach that revision to each row response, so this is a checked current snapshot rather than a direct immutable-parquet read.
- **Project page:** [Video-MME](https://video-mme.github.io/home_page.html); [live leaderboard](https://video-mme.github.io/home_page.html#leaderboard). The live ranking is distinct from the historical paper results.
- **Blog posts:** no separate blog was used as evidence for the benchmark method or historical tables.
- **Talks / videos:** no separate author talk was used as technical evidence.
- **OpenReview / venue page:** [CVPR 2025 open-access entry](https://openaccess.thecvf.com/content/CVPR2025/html/Fu_Video-MME_The_First-Ever_Comprehensive_Evaluation_Benchmark_of_Multi-modal_LLMs_in_CVPR_2025_paper.html).
- **Papers-with-Code:** no separate entry was used as source evidence.
- **Related / successor papers:** [EgoSchema](https://arxiv.org/abs/2308.09126); [LongVideoBench](https://arxiv.org/abs/2407.15754); [MMBench-Video](https://arxiv.org/abs/2406.14515); [MMMU](benchmark_2023_mmmu.md); [MathVista](benchmark_2023_mathvista.md); [OCRBench](benchmark_2023_ocrbench.md).
- **BibTeX:**

```bibtex
@inproceedings{Fu_2025_CVPR,
  title = {Video-MME: The First-Ever Comprehensive Evaluation Benchmark
           of Multi-modal LLMs in Video Analysis},
  author = {Fu, Chaoyou and Dai, Yuhan and Luo, Yongdong and Li, Lei
            and Ren, Shuhuai and Zhang, Renrui and Wang, Zihan
            and Zhou, Chenyu and Shen, Yunhang and Zhang, Mengdan
            and Chen, Peixian and Li, Yanwei and Lin, Shaohui
            and Zhao, Sirui and Li, Ke and Xu, Tong and Zheng, Xiawu
            and Chen, Enhong and Shan, Caifeng and He, Ran and Sun, Xing},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision
               and Pattern Recognition (CVPR)},
  month = jun,
  year = {2025},
  pages = {24108--24118},
  url = {https://arxiv.org/abs/2405.21075}
}
```
