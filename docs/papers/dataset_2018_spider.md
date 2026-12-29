# Spider: Complex and Cross-Domain Text-to-SQL - Yu et al., 2018

> **Paper:** *Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task*
>
> **arXiv:** [1809.08887v5](https://arxiv.org/abs/1809.08887v5), revised **2 February 2019**; first posted **24 September 2018**.
>
> **Venue:** EMNLP 2018, pp. 3911-3921; [ACL Anthology D18-1425](https://aclanthology.org/D18-1425/).
>
> **Authors:** Tao Yu, Rui Zhang, Kai Yang, Michihiro Yasunaga, Dongxu Wang, Zifan Li, James Ma, Irene Li, Qingning Yao, Shanelle Roman, Zilin Zhang, and Dragomir Radev.
>
> **Affiliation:** Department of Computer Science, Yale University.

## TL;DR

Spider combines **10,181 human-written questions**, **5,693 unique SQL queries**, **200 relational databases**, and **138 domains** to test complex SQL generation on database schemas not seen during training (abstract; Sections 3-5). Its central contribution is the combination of multi-table queries, nested and compositional SQL, and a database-disjoint evaluation, rather than a new parser architecture. In arXiv v5, SQLNet is the strongest tested database-split baseline at **12.4% exact matching**, while TypeSQL reaches **33.0%** on the easier example split but only **8.2%** on the database split (Table 2). Original component/structural matching excludes condition values; later execution and test-suite metrics are separate evaluation developments, not interchangeable versions of that headline score.

## Problem & motivation

### 1. A natural-language database interface must understand both language and schema

A text-to-SQL system receives a question and a relational database schema, then generates a query. The challenge is not just selecting a SQL keyword: it must identify the intended tables and columns, link them through relationships, decide which operations are required, and compose a valid query.

Consider a question asking for departments whose average instructor salary exceeds the overall average. Answering it requires:

1. Identifying instructors, departments, salaries, names, and budgets.
2. Joining the relevant tables through their relationship.
3. Grouping instructors by department.
4. Comparing a group-level average with a global average.
5. Returning the requested department fields.

This illustrates why selecting one column from one table is insufficient for realistic semantic parsing.

![Original Figure 1: a relational schema and a question requiring joining, grouping, and a nested aggregate query.](_assets/dataset_2018_spider/complex-schema-query.svg)

*Original Figure 1.* The question is grounded in table relationships rather than a fixed database-specific template. The SQL combines a join, `GROUP BY`, `HAVING`, and a subquery; a model must recover the relationships and operations from the question and schema.

### 2. Earlier benchmarks often rewarded familiarity with one database

Many older semantic-parsing datasets used one database and multiple paraphrases of a relatively small set of programs. An example-level split could place paraphrases of the same program in both training and test.

A model could therefore perform well by recognizing a familiar template without learning to generate a genuinely new program or interpret an unfamiliar schema. The Spider paper draws on earlier work showing that program-based splits expose this weakness (Section 2).

[WikiSQL](dataset_2017_wikisql.md) already separates tables across train and test, but restricts SQL to single-table selection and filtering. Spider adds multi-table relational structure and substantially richer composition.

The distinction is:

$$
\text{unseen question wording}
\neq
\text{unseen SQL program}
\neq
\text{unseen database schema}.
$$

These are different generalization tests. Database-disjoint splitting removes direct reuse of the same schema and database-specific queries, but does not guarantee that every abstract SQL pattern is absent from training.

### 3. Creating such data requires database expertise

The authors report **11 annotators** and approximately **1,000 hours** of labor (abstract; Sections 1 and 3). Annotators must understand each schema, write plausible questions, implement SQL, execute it, and review both meaning and correctness.

Spider's innovation is partly methodological: database collection, deliberate SQL-pattern coverage, common annotation conventions for equivalent queries, paraphrasing, and several review passes make the richer benchmark feasible.

## Key idea

### 1. Evaluate compositional SQL on held-out databases

For example $i$, let:

$$
x_i=(q_i,\mathcal S_i,D_i),\qquad
\widehat y_i=f_\theta(q_i,\mathcal S_i,D_i),
$$

where $q_i$ is the natural-language question, $\mathcal S_i$ the database schema, $D_i$ optional database contents, $f_\theta$ the parser, and $\widehat y_i$ the predicted SQL. The gold SQL is $y_i$.

The schema contains tables, columns, data types, and primary/foreign-key relationships. Most original baselines use schema names rather than database contents; TypeSQL is the exception in the reported experiments (Section 7).

The database split enforces:

$$
\mathcal B_{\mathrm{train}}\cap\mathcal B_{\mathrm{dev}}
=\mathcal B_{\mathrm{train}}\cap\mathcal B_{\mathrm{test}}
=\mathcal B_{\mathrm{dev}}\cap\mathcal B_{\mathrm{test}}
=\varnothing,
$$

where $\mathcal B$ denotes database identities in each partition. All question examples associated with a database are assigned to the same split.

The parser still receives the test database's schema at inference. "Unseen schema" does not mean "no schema supplied."

### 2. Compare normalized SQL components, not raw text

Let $C_k(y)$ denote the representation of SQL component $k$ after the evaluator's normalization. The paper's exact-set matching can be summarized as:

$$
r_i=\mathbf 1\left[
\forall k,\ C_k(\widehat y_i)\equiv C_k(y_i)
\right],\qquad
\operatorname{EM}=100\frac{1}{N}\sum_{i=1}^{N}r_i.
$$

$\mathbf 1$ is an indicator, $N$ the number of evaluated examples, and $\equiv$ the evaluator's component comparison, not arbitrary semantic equivalence.

Set/bag-oriented comparison can accept different ordering of selected columns or conditions. It also disregards literal condition values in the original structural task and permits some foreign-key-equivalent column references.

This is more meaningful than exact string equality, but it is not a complete theorem prover for SQL. Different syntactic constructions can express the same query and still fail structural matching.

### 3. Diagnose components separately

The paper reports component matching for `SELECT`, `WHERE`, `GROUP BY`, `ORDER BY`, and SQL keywords (Section 6; Table 3).

The important unit is **a whole component that matches**, not fractional credit for each correctly predicted item inside an otherwise wrong clause. For example, predicting one correct select item out of two does not necessarily earn a select-component F1 of one-half.

At the inspected official revision, `get_scores` returns a perfect local score only if predicted and gold component sizes agree and every item matches; otherwise it returns zeros. The corpus-level precision and recall then aggregate these complete-component outcomes.

This nuance is essential when interpreting "partial matching": the partiality is across SQL components, not necessarily within a component.

## How it works

### 1. Construction and evaluation flow

```mermaid
flowchart TD
    A["Collect or construct relational SQLite databases"] --> B["Normalize schema names and inspect relationships"]
    B --> C["Write natural questions and SQL with broad pattern coverage"]
    C --> D["Independent SQL review and execution checks"]
    D --> E["English review and selected paraphrases"]
    E --> F["Final expert review, execution, and parsing"]
    F --> G["Dataset: questions, SQL, schemas, and database files"]
    G --> H["Split by database for cross-domain evaluation"]
    H --> I["Train parser on training databases"]
    I --> J["Question plus held-out database schema"]
    J --> K["Predict SQL"]
    K --> L["Parse and normalize SQL components"]
    L --> M["Exact-set and component matching"]
    K --> N["Separate execution evaluation when values are available"]
    M --> O["Report split, hardness, component scores, and version"]
    N --> O
```

This reconstructs the benchmark pipeline. Spider does not prescribe a single new encoder-decoder architecture.

### 2. Database collection

Section 3.1 constructs the 200 databases from three sources:

| Source | Approximate databases | Construction |
|---|---:|---|
| Courses, tutorials, CSV files, and textbook examples | 70 | Gather existing multi-table schemas and data. |
| DatabaseAnswers data models | 40 | Convert schema-only models to SQLite, populate them, and manually improve important values. |
| Related WikiSQL tables | 90 | Select about 500 tables across about 90 domains, combine related tables into relational schemas, and add linking tables when needed. |
| Total | 200 | Multiple tables and relationships across 138 domains. |

*Source: Section 3.1. The first two source counts are explicitly approximate.*

Annotators correct missing foreign keys and unclear column names. Abbreviations such as `stu id` are expanded to `student id` so that the main task emphasizes semantic parsing rather than deciphering opaque enterprise naming conventions.

This normalization is a deliberate simplification. It does not establish that real database identifiers are always self-explanatory.

### 3. Annotation and review

Section 3 divides construction into five stages:

| Stage | Reported labor hours | Purpose |
|---|---:|---|
| Database collection and creation | 150 | Build and inspect the relational sources. |
| Question and SQL annotation | 500 | Write 20-50 natural questions per database with varied SQL. |
| SQL review | 150 | Check query meaning, executability, and annotation conventions. |
| Question review and paraphrase | 150 | Improve English, confirm meaning, and diversify selected questions. |
| Final review and processing | 150 | Resolve disputed cases and execute/parse SQL labels. |

*Source: Figure 2. The figure's entries sum to 1,100 hours, while the paper describes the total as approximately 1,000 hours; retain the approximation rather than silently changing individual stages.*

Eight SQL-proficient students perform the main question/query writing, while the overall annotation and review effort involves 11 students (Sections 3 and 3.2).

![Original Figure 2: collection, annotation, review, paraphrasing, and final processing.](_assets/dataset_2018_spider/annotation-pipeline.svg)

*Original Figure 2.* The review layers are part of the contribution: questions are not generated by a fixed template, and SQL is checked for both execution and consistency of interpretation.

The annotators use a SQLite web interface to inspect schemas and table contents, execute queries, and inspect returned results. A different annotator reviews SQL; native English speakers review question wording; the most experienced annotator resolves uncertain cases.

### 4. SQL-pattern coverage and annotation conventions

The annotation instructions cover:

- Multiple selected columns and aggregate functions.
- Filtering with conjunctions, disjunctions, membership, negation, and pattern matching.
- Joins across tables.
- `GROUP BY` and `HAVING`.
- `ORDER BY` and `LIMIT`.
- Nested queries, including `NOT IN` and `EXISTS`.
- `INTERSECT`, `EXCEPT`, and `UNION`.

Each table is required to appear in at least one query (Section 3.2). This is coverage guidance, not a guarantee of every possible SQL grammar construction.

When several SQL formulations have the same result, the authors prefer consistent query patterns across similar questions. That helps supervised learning, but introduces a canonicalization preference that a structural evaluator may over-enforce.

Questions should be clear about which fields to return and which criteria to use. For example, "most popular class" is too ambiguous unless popularity is defined as enrollment, rating, or another explicit measure.

The task excludes some questions requiring external knowledge, implicit conventions, or clarification. It is single-turn semantic parsing, not a conversational system for resolving underspecified user requests.

### 5. A representative complex query

The following self-contained reconstruction uses simplified schema names:

```sql
SELECT d.name, d.budget
FROM instructor AS i
JOIN department AS d ON i.department_id = d.id
GROUP BY i.department_id
HAVING AVG(i.salary) > (
  SELECT AVG(salary)
  FROM instructor
);
```

It illustrates the Figure 1 pattern: "Return department names and budgets for departments whose average instructor salary exceeds the overall average."

The parser must select the requested fields, recognize that department-level aggregation is needed, distinguish a group average from a global average, and derive a valid relationship between tables. Merely recognizing the word "average" and emitting `AVG` is insufficient.

This illustrative query follows SQLite-style assumptions and the example's intent; it is not presented as a portable SQL formulation for every database engine or an additional benchmark record.

### 6. Public record and schema representation

Question records include:

| Field | Meaning |
|---|---|
| `db_id` | Database identity used to locate the schema and SQLite file. |
| `question` / `question_toks` | Natural-language question and its tokenization. |
| `query` / `query_toks` | Gold SQL text and SQL tokens. |
| `query_toks_no_value` | SQL-token representation with literal values abstracted. |
| `sql` | Structured SQL representation produced by the official parser. |

The released schema metadata includes:

| Field | Meaning |
|---|---|
| `table_names_original` | Names stored in the actual database. |
| `table_names` | Cleaned names for natural-language/schema encoding. |
| `column_names_original` | Original column names, each paired with its table index. |
| `column_names` | Cleaned column names with the same table-index structure. |
| `column_types` | Column data types. |
| `primary_keys` | Column indices for primary keys. |
| `foreign_keys` | Pairs of column indices defining foreign-key relationships. |

*Source: official README and released example files.*

The special `[-1, "*"]` entry represents the wildcard rather than a column in a real table. Repeated names such as `id` in different tables must be identified by table and column identity, not just their string label.

The structured SQL representation has fields for `select`, `from`, `where`, `groupBy`, `having`, `orderBy`, `limit`, `intersect`, `union`, and `except`. A condition can contain another SQL object, allowing recursive nesting.

Column and table references in released JSON use numeric schema indices, while the text parser/evaluator also uses schema-qualified internal identifiers. Reimplementation must preserve that mapping rather than treating all identifiers as interchangeable strings.

### 7. Original baseline adaptations

Section 7 evaluates five configurations:

1. **Seq2Seq:** a generic sequence generator for SQL.
2. **Seq2Seq + attention:** adds attention over the input.
3. **Seq2Seq + copying:** uses attention-based copying to help emit schema-related tokens.
4. **SQLNet:** a sketch/slot-filling model adapted from WikiSQL to additional components.
5. **TypeSQL:** builds on SQLNet-style structure and adds type information derived from database content.

All receive a "big" column list created by concatenating columns across the database's tables. The output column-selection space is restricted to the current database rather than all columns in the corpus.

The Seq2Seq adaptation uses a vocabulary mask restricting outputs to SQL keywords and the current schema's table/column names. This supplies schema access but does not itself encode the foreign-key graph or ensure a syntactically valid query.

SQLNet's column attention and sketch formulation avoid some order-sensitive sequence-generation issues. The paper extends its `SELECT` and `WHERE` modules to `ORDER BY` and `GROUP BY`.

TypeSQL uses content-derived question/type information and is the only reported baseline using database contents. Its advantage on familiar databases does not imply robust transfer to new schemas.

The original sketch models constrain outputs to predefined structures and cannot fully generate nested queries or set-operation constructions. Generic Seq2Seq can in principle express them, but often produces invalid SQL. This is a trade-off between structural validity and output expressiveness.

### 8. Component matching: exactness inside each clause

The paper's five headline components are diagnosed separately. The inspected official evaluator also has finer variants, including selection without aggregation, conditions without operator distinctions, conjunction/disjunction, grouping with/without `HAVING`, and set operations.

Let $m_{i,k}$ be one if example $i$'s complete component $k$ matches, and zero otherwise. A corpus-level description is:

$$
P_k=\frac{\sum_i m_{i,k}\mathbf 1[\widehat C_{i,k}\neq\varnothing]}
{\sum_i\mathbf 1[\widehat C_{i,k}\neq\varnothing]},
\qquad
R_k=\frac{\sum_i m_{i,k}\mathbf 1[C_{i,k}\neq\varnothing]}
{\sum_i\mathbf 1[C_{i,k}\neq\varnothing]},
$$

$$
F_{1,k}=\frac{2P_kR_k}{P_k+R_k}.
$$

$\widehat C_{i,k}$ and $C_{i,k}$ are predicted and gold components. Empty denominators and the all-empty case require the evaluator's explicit conventions; these equations describe the nonempty aggregation case.

The inspected `get_scores(count, pred_total, label_total)` behaves as follows:

| Matched items | Predicted items | Gold items | Local precision / recall / F1 |
|---:|---:|---:|---|
| 2 | 2 | 2 | 1 / 1 / 1 |
| 1 | 2 | 2 | 0 / 0 / 0 |
| 1 | 1 | 2 | 0 / 0 / 0 |
| 0 | 0 | 0 | 1 / 1 / 1 locally; corpus counting uses component-presence rules. |

*Source: unchanged official function, tested directly.*

These scores are not token-overlap F1. A query can get its `SELECT` right and `WHERE` wrong, receiving component credit without whole-query exact matching.

### 9. Structural normalization and its limits

The official evaluator:

- Parses SQL into component representations.
- Removes literal condition values when value evaluation is disabled.
- Rebuilds selected column references using foreign-key equivalence mappings where applicable.
- Compares clause contents rather than raw SQL text.
- Requires the relevant source-table units to agree for whole-query exact matching.

The inspected revision has both `DISABLE_VALUE=True` and `DISABLE_DISTINCT=True`. Consequently, its structural score does not by itself validate literal values or all `DISTINCT` behavior.

Selection and condition-item comparisons are order-insensitive in important places, but not every part of the SQL object is freely reordered. For example, an ordered list in an `ORDER BY` expression has semantic importance. The metric should not be described as complete semantic equivalence or arbitrary AST equality.

The paper explicitly allows some equivalent key choices when joins/grouping are involved. This is a targeted normalization of relationships, not a general equivalence engine.

### 10. SQL hardness classification

The paper groups queries as easy, medium, hard, and extra-hard according to components, selections, conditions, aggregation, joins, nesting, and set operations (Section 6; Figure 3).

The inspected code makes that classification deterministic. Define:

- $c_1$: count of structural features such as `WHERE`, grouping, ordering, limit, extra joined tables, `OR`, and `LIKE`.
- $c_2$: count of nested SQL objects, including nested conditions and set-operation branches.
- $c_o$: additional flags for multiple aggregate occurrences, multiple selected items, multiple condition entries, or multiple grouping columns.

The code returns the first matching rule:

| Label | Rule in terms of the counters |
|---|---|
| Easy | $c_1\leq1,\ c_o=0,\ c_2=0$. |
| Medium | $(c_o\leq2,\ c_1\leq1,\ c_2=0)$ or $(c_1\leq2,\ c_o<2,\ c_2=0)$. |
| Hard | $(c_o>2,\ c_1\leq2,\ c_2=0)$ or $(2<c_1\leq3,\ c_o\leq2,\ c_2=0)$ or $(c_1\leq1,\ c_o=0,\ c_2\leq1)$. |
| Extra-hard | All remaining cases; the code's label is `extra`. |

*Source: `Evaluator.eval_hardness` at the pinned repository revision. Earlier rules take precedence, so a case matching Easy is not reclassified by a later condition.*

These are SQL-structure heuristics, not a measured human cognitive difficulty score. A linguistically difficult question can have structurally easy SQL and vice versa.

![Original Figure 3: SQL examples for the four hardness levels.](_assets/dataset_2018_spider/hardness-examples.svg)

*Original Figure 3.* The examples progress from a filtered count to grouped joins, `HAVING`, and nested membership reasoning. Hardness refers to the query representation, not merely the number of words in the question.

### 11. Execution accuracy and later test-suite accuracy

Section 6 discusses execution accuracy because two structurally different queries can have the same intended meaning. It also warns that two wrong/different queries can coincidentally return the same result on one database, especially empty or null results.

For database instance $D$, a basic execution indicator is:

$$
r_i^{\mathrm{exec}}
=\mathbf 1\left[
\operatorname{Exec}(\widehat y_i,D)
\equiv\operatorname{Exec}(y_i,D)
\right].
$$

The result-comparison convention, ordering, duplicates, values, and runtime failures are important implementation details. A single execution match does not establish equivalence on all possible database contents.

The original paper **does not report execution accuracy in its results**. Its task description discusses supplying gold values and assigning them to query slots rather than evaluating unrestricted value generation.

Later Spider evaluation requires real values: models may copy them from the question, retrieve them from database contents, or generate numbers such as a limit (official README's January 2020 update).

The **November 2020** README update adopts [test-suite accuracy](https://arxiv.org/abs/2010.02840). It evaluates a prediction across a distilled set of database instances designed to expose semantic differences:

$$
r_i^{\mathrm{suite}}
=\mathbf 1\left[
\forall D\in\mathcal T_i,\quad
\operatorname{Exec}(\widehat y_i,D)
\equiv\operatorname{Exec}(y_i,D)
\right],
$$

where $\mathcal T_i$ is the test suite for example $i$. This improves evidence for semantic correctness but is still finite testing, not a proof over all databases.

Structural exact matching, single-instance execution accuracy, and test-suite accuracy must be reported with their own names and code/data versions.

### 12. Evaluation-file coverage

The inspected legacy CLI reads nonempty gold and prediction lines and pairs them using Python `zip`. It does not first verify equal list lengths; an incomplete prediction file can truncate the evaluated set.

Invalid predicted SQL is caught and replaced with an empty structured prediction, while the script logs the parse-error count. That is different from simply omitting a record.

For a reliable run:

1. Validate exactly one prediction per expected example, in the trusted reference order.
2. Check equal line counts before evaluation.
3. Pin the schema/database and evaluator versions.
4. Preserve parse failures and execution failures explicitly.
5. Do not run untrusted generated SQL against a shared or production database.

This recap tests dependency-free structural/evaluation functions and metadata. It does not execute model-generated SQL or run the original training systems.

## Training / data

### 1. Original corpus statistics

| Property | Spider |
|---|---:|
| Natural-language questions | 10,181 |
| Unique SQL queries | 5,693 |
| Databases | 200 |
| Domains | 138 |
| Mean tables per database | 5.1 |
| SQL queries with `ORDER BY` | 1,335 |
| SQL queries with `GROUP BY` | 1,491 |
| SQL queries with nesting | 844 |
| SQL queries with `HAVING` | 388 |

*Source: Table 1.*

Section 4 additionally reports mean **27.6 columns** and **8.8 foreign keys** per database, and approximate question/SQL lengths of **13 / 21**. These are corpus statistics rather than maximum input lengths or model hyperparameters.

The difference between question and unique-SQL counts reflects multiple natural-language formulations for some queries. It should not be interpreted as 10,181 unique programs.

### 2. Baseline training includes auxiliary datasets

Section 8 adds **1,659 questions and 752 queries** from six earlier datasets: Restaurants, GeoQuery, Scholar, Academic, IMDB, and Yelp.

The paper reports:

| Setting | Train | Development | Test | Partition unit |
|---|---:|---:|---:|---|
| Example split | 8,659 examples | 1,034 examples | 2,147 examples | Individual question examples. |
| Database split | 146 databases | 20 databases | 40 databases | Whole databases; 206 including six auxiliary sources. |

*Source: Section 8.*

The example counts sum to **11,840**, reflecting **10,181 Spider questions plus 1,659 auxiliary questions**. Do not describe the augmented training setup as a 10,181-example total.

The paper's database-split count of 206 also includes the six auxiliary database sources. It does not contradict the headline 200-database Spider corpus.

### 3. Released files inspected for this recap

The repository's public evaluation examples contain:

| File | Records | Distinct database IDs | Scope |
|---|---:|---:|---|
| `train_spider.json` | 7,000 | 140 | Spider-only training questions. |
| `dev.json` | 1,034 | 20 | Public development questions. |
| `tables.json` | 166 schema entries | 166 | Public schemas, including six auxiliary sources. |

*Source: full files at the pinned repository revision.*

The train and development database sets have **zero overlap**. The six additional schemas are `academic`, `geo`, `imdb`, `restaurants`, `scholar`, and `yelp`. Hidden test annotations are not in these public example files.

The released 7,000-question training file is not the paper's augmented 8,659-example training set. Likewise, 166 public schema entries are not a replacement for the headline 200 original databases or 206 augmented experimental databases.

All public question records contain schema references and gold parsed SQL, permitting structural audits without executing queries. The inspected revision is later than the original paper and includes subsequent annotation/parser updates.

### 4. Audited hardness distribution

Applying the unchanged official hardness classifier to every released parsed SQL gives:

| Split | Easy | Medium | Hard | Extra-hard | Total |
|---|---:|---:|---:|---:|---:|
| Spider-only training | 1,694 | 2,777 | 1,461 | 1,068 | 7,000 |
| Public development | 248 | 446 | 174 | 166 | 1,034 |

*Source: complete parsed-SQL metadata and pinned official classifier; calculated for this recap, not a new model result.*

The development set includes substantial hard/extra-hard coverage. These labels are a diagnostic partition and should not be confused with separate datasets or a model's confidence.

### 5. What the paper does not specify as a universal recipe

Spider is a benchmark and baseline study. It does not introduce a shared optimizer, training objective, compute budget, or architecture that every successful parser must use.

The original baseline implementations are linked from the repository. Their historical dependency stacks and model-specific configuration are separate from the benchmark definition. This recap does not infer missing learning rates, training schedules, hardware, or parameter counts.

## Results

### 1. Exact matching on the example split

| Model | Easy test | Medium test | Hard test | Extra-hard test | All test | All dev |
|---|---:|---:|---:|---:|---:|---:|
| Seq2Seq | 22.0 | 7.8 | 5.5 | 1.3 | 9.4 | 10.3 |
| Seq2Seq + attention | 32.3 | 15.6 | 10.3 | 2.3 | 15.9 | 16.0 |
| Seq2Seq + copying | 29.3 | 13.1 | 8.8 | 3.0 | 14.1 | 15.3 |
| SQLNet | 34.1 | 19.6 | 11.7 | 3.3 | 18.3 | 18.4 |
| TypeSQL | 47.5 | 38.4 | 24.1 | 14.4 | 33.0 | 34.4 |

*Source: Table 2, Example Split. Percentages; historical baseline results.*

TypeSQL is substantially strongest when the same databases can appear across partitions. Content-derived type information helps in this setting, but the experiment does not isolate one factor as the sole cause.

### 2. Exact matching on the database split

| Model | Easy test | Medium test | Hard test | Extra-hard test | All test | All dev |
|---|---:|---:|---:|---:|---:|---:|
| Seq2Seq | 11.9 | 1.9 | 1.3 | 0.5 | 3.7 | 1.9 |
| Seq2Seq + attention | 14.9 | 2.5 | 2.0 | 1.1 | 4.8 | 1.8 |
| Seq2Seq + copying | 15.4 | 3.4 | 2.0 | 1.1 | 5.3 | 4.1 |
| SQLNet | 26.2 | 12.6 | 6.6 | 1.3 | 12.4 | 10.9 |
| TypeSQL | 19.6 | 7.6 | 3.8 | 0.8 | 8.2 | 8.0 |

*Source: Table 2, Database Split, arXiv v5. Percentages; no value-prediction or execution score is implied.*

The headline **12.4%** belongs to **SQLNet**, not the attention/copying baselines or TypeSQL.

The same-model all-test declines from example to database split are:

- Seq2Seq: **9.4 to 3.7**, a **5.7-point** decline.
- Attention: **15.9 to 4.8**, an **11.1-point** decline.
- Copying: **14.1 to 5.3**, an **8.8-point** decline.
- SQLNet: **18.3 to 12.4**, a **5.9-point** decline.
- TypeSQL: **33.0 to 8.2**, a **24.8-point** decline.

*Calculated from Table 2.*

These results establish that database generalization is a much more demanding setting for the tested systems. They do not show that all contemporary models remain at these historical accuracies.

### 3. Component matching on the example split

| Model | SELECT | WHERE | GROUP BY | ORDER BY | KEYWORDS |
|---|---:|---:|---:|---:|---:|
| Seq2Seq | 23.3 | 4.9 | 15.3 | 9.2 | 17.9 |
| Seq2Seq + attention | 31.1 | 9.1 | 28.2 | 20.8 | 21.4 |
| Seq2Seq + copying | 28.2 | 8.3 | 25.5 | 21.3 | 19.0 |
| SQLNet | 59.8 | 32.9 | 35.9 | 65.5 | 76.1 |
| TypeSQL | 77.3 | 52.4 | 47.0 | 67.5 | 78.4 |

*Source: Table 3, Example Split. Component F1 scores on the test set, expressed on a 0-100 scale.*

Good component results can coexist with low whole-query exact matching. A query needs all required components correct simultaneously.

### 4. Component matching on the database split

| Model | SELECT | WHERE | GROUP BY | ORDER BY | KEYWORDS |
|---|---:|---:|---:|---:|---:|
| Seq2Seq | 13.0 | 1.5 | 3.3 | 5.3 | 8.7 |
| Seq2Seq + attention | 13.6 | 3.1 | 3.6 | 9.9 | 9.9 |
| Seq2Seq + copying | 12.0 | 3.1 | 5.3 | 5.8 | 7.3 |
| SQLNet | 44.5 | 19.8 | 29.5 | 48.8 | 64.0 |
| TypeSQL | 36.4 | 16.0 | 17.2 | 47.7 | 66.2 |

*Source: Table 3, Database Split. Component F1 on the test set.*

`WHERE` is a shared bottleneck: conditions require choosing the correct fields and operations and combining them properly. The paper reports that column prediction accounts for the largest number of errors within components (Section 8).

The examples also show why generating recognizable SQL keywords is insufficient. SQLNet's **64.0** keyword score is far above its **12.4** whole-query exact matching.

### 5. Schema complexity and foreign keys

![Original Figure 4: exact matching versus the number of foreign keys.](_assets/dataset_2018_spider/foreign-keys-accuracy.png)

*Original Figure 4.* The reported relationship is negative: more complex relational schemas increase candidate-selection and relationship-modeling difficulty. This is an observational analysis across databases, not a controlled intervention that changes only the number of foreign keys.

Section 8 identifies two related problems: selecting columns/tables from larger candidate sets, and representing the relationships required to join them. The analysis motivates schema-aware relational modeling, but does not prove that an extra foreign key alone causes a specific accuracy decline.

### 6. Paper-version and leaderboard distinctions

The ACL Anthology's original abstract reports a best database-split exact match of **9.7%**, whereas arXiv v5 and its Table 2 report **12.4%**. The repository documents an **October 2018** evaluator update involving table checking in `count(*)` cases and corresponding baseline-result updates.

The recap follows **arXiv v5**, so the correct headline here is 12.4%. The earlier 9.7% is source/version context, not an alternative score to combine with Table 2.

Later annotation corrections, value-aware execution evaluation, and test-suite adoption alter the evaluation setting further. A later leaderboard execution score is not a direct replacement for an original structural-match entry.

The live leaderboard is not used here to claim current state of the art. This is a recap of the original benchmark and baseline evidence.

## Limitations & follow-ups

### 1. Structural matching is neither string identity nor complete semantic equivalence

The metric addresses some order invariance and foreign-key choices, but can reject semantically equivalent alternative constructions. It also ignores values and, at the inspected revision, `DISTINCT` for structural matching.

Execution provides complementary evidence but can accept accidentally equal results on one database. Distilled test suites improve coverage of semantic differences; they remain a finite approximation.

Always identify which metric is being reported. "Spider accuracy" alone is underspecified.

### 2. Original task assumptions simplify real database interfaces

Names are cleaned, questions are deliberately clear, and some external-knowledge or ambiguous requests are excluded. The original structural task does not evaluate unconstrained value generation.

Real enterprise workflows add opaque identifiers, large schemas, multiple SQL dialects, documentation, environment state, data cleaning, and interactive clarification. Spider isolates a valuable core problem but is not a complete enterprise SQL-agent benchmark.

### 3. Single-turn and canonical-query annotation

Many user questions require follow-up clarification or depend on previous turns. Spider does not model that conversational state.

Preference for consistent SQL patterns aids learning but can make structural matching stricter than the space of all valid formulations. A production interface should distinguish genuine ambiguity from a failure to reproduce one annotated syntax.

### 4. Split and training-data provenance matter

Example splits can expose the same database across partitions; database splits are substantially harder. Auxiliary examples are part of the paper's baseline training setup.

A held-out database ID prevents direct reuse of that benchmark database in supervised training, but does not prove that every SQL pattern, source table, or domain fact is unknown to a pretrained system. Do not overstate "cross-domain" as absolute freedom from prior exposure.

### 5. Annotation and evaluator versions have changed

The official README records database-file changes, parser corrections, annotation fixes, and schema-name corrections. It states that approximately **4% of development examples** were updated in a 2020 correction (README changelog).

The public files inspected here are a later snapshot. Their full structural audit does not reconstruct the exact bytes of every original experiment, nor does it provide hidden-test annotation validation.

### 6. Reproduction scope

This recap checks the published numerical tables, public question/schema metadata, the unchanged hardness classifier, and dependency-free component/exact-matching functions.

It does not train the historical baselines, execute their predictions, download every original SQLite database, or reproduce value-aware execution/test-suite runs. The SQL text parser depends on its own tokenizer stack; parsed metadata tests are not represented as end-to-end text parsing.

### 7. Related and successor work

- **[Semantic Evaluation with Distilled Test Suites](https://arxiv.org/abs/2010.02840)** addresses structural false negatives and coincidental execution matches. It is the most directly relevant evaluation follow-up.
- **[SParC](https://arxiv.org/abs/1906.02285)** extends cross-domain semantic parsing to context-dependent question sequences. The new difficulty is maintaining conversation state rather than answering every request independently.
- **[CoSQL](https://arxiv.org/abs/1909.05378)** studies conversational database interfaces, including interactions beyond one-shot query generation. It complements Spider's exclusion of ambiguous requests.
- **[Spider 2.0](https://arxiv.org/abs/2411.07763)** evaluates enterprise-style text-to-SQL workflows. Its environment, schemas, and task format are not simply extra original-Spider questions.
- **[WikiSQL / Seq2SQL](dataset_2017_wikisql.md)** provides the simpler single-table predecessor context. Its task and scores should not be conflated with multi-table cross-domain Spider.
- **[ToTTo](dataset_2020_totto.md)** studies grounded table-to-text generation, a complementary structured-data task rather than an SQL-generation successor.

## Links

- **arXiv:** [abs, pinned v5](https://arxiv.org/abs/1809.08887v5); [HTML, pinned v5](https://arxiv.org/html/1809.08887v5); [PDF, pinned v5](https://arxiv.org/pdf/1809.08887v5).
- **Code:** [official repository](https://github.com/taoyds/spider); [inspected revision](https://github.com/taoyds/spider/tree/b7b5b8c890cd30e35427348bb9eb8c6d1350ca7c); [legacy evaluation code](https://github.com/taoyds/spider/blob/b7b5b8c890cd30e35427348bb9eb8c6d1350ca7c/evaluation.py); [SQL parser](https://github.com/taoyds/spider/blob/b7b5b8c890cd30e35427348bb9eb8c6d1350ca7c/process_sql.py).
- **Data:** [official task/data page](https://yale-lily.github.io/spider); [public example files, pinned](https://github.com/taoyds/spider/tree/b7b5b8c890cd30e35427348bb9eb8c6d1350ca7c/evaluation_examples/examples); [schema metadata](https://github.com/taoyds/spider/blob/b7b5b8c890cd30e35427348bb9eb8c6d1350ca7c/evaluation_examples/examples/tables.json).
- **Source pin:** repository `b7b5b8c890cd30e35427348bb9eb8c6d1350ca7c`, **29 May 2024**, inspected **27 December 2026**. This code/data snapshot is later than arXiv v5.
- **Hugging Face:** no third-party mirror was used as evidence; the public files above are from the authors' repository.
- **Project page / leaderboard:** [Spider](https://yale-lily.github.io/spider). Current leaderboard metrics and versions should be checked independently of the original paper tables.
- **Later evaluation:** [test-suite paper](https://arxiv.org/abs/2010.02840); [authors' test-suite evaluator repository](https://github.com/taoyds/test-suite-sql-eval).
- **Blog posts:** no separate blog post was used as technical evidence.
- **Talks / videos:** no separate talk was used as technical evidence.
- **OpenReview / venue page:** [EMNLP 2018, ACL Anthology](https://aclanthology.org/D18-1425/); [DOI](https://doi.org/10.18653/v1/D18-1425).
- **Papers-with-Code:** no separate entry was used as evidence.
- **Related / successor papers:** [SParC](https://arxiv.org/abs/1906.02285); [CoSQL](https://arxiv.org/abs/1909.05378); [Spider 2.0](https://arxiv.org/abs/2411.07763); [WikiSQL](dataset_2017_wikisql.md); [ToTTo](dataset_2020_totto.md); [SQuAD 2.0](dataset_2018_squad2.md).
- **Existing context link:** [mixed-decoder discussion](../mixed_decoder/mixed_decoder.md).
- **BibTeX:**

```bibtex
@inproceedings{yu-etal-2018-spider,
  title = {Spider: A Large-Scale Human-Labeled Dataset for Complex and
           Cross-Domain Semantic Parsing and Text-to-SQL Task},
  author = {Yu, Tao and Zhang, Rui and Yang, Kai and Yasunaga, Michihiro
            and Wang, Dongxu and Li, Zifan and Ma, James and Li, Irene
            and Yao, Qingning and Roman, Shanelle and Zhang, Zilin
            and Radev, Dragomir},
  booktitle = {Proceedings of the 2018 Conference on Empirical Methods
               in Natural Language Processing},
  month = oct # "-" # nov,
  year = {2018},
  address = {Brussels, Belgium},
  publisher = {Association for Computational Linguistics},
  pages = {3911--3921},
  doi = {10.18653/v1/D18-1425},
  url = {https://aclanthology.org/D18-1425/}
}
```
