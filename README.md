
# Potential Talents | Adaptive Candidate Ranking

**Natural Language Processing · Transfer Learning · Learning to Rank · Human-in-the-Loop Feedback**

A machine learning pipeline that ranks potential candidates against recruiter-defined search queries and dynamically updates their rankings through cumulative recruiter feedback.

![Python](https://img.shields.io/badge/Python-3.11.7-blue) ![NLP](https://img.shields.io/badge/NLP-Word2Vec-teal) ![Learning to Rank](https://img.shields.io/badge/Learning%20to%20Rank-RankNet-orange)

## Business problem

Manual candidate screening is time-consuming and depends heavily on recruiter judgment. This project focuses on ranking already-sourced candidates, rather than sourcing new profiles. It supports changing recruitment queries and allows recruiters to star any candidate as a preferred profile, triggering a new ranking after each action.

## Project objectives

- Rank candidates according to their relevance to a recruitment query.
- Reuse pretrained semantic representations to support flexible keyword searches.
- Incorporate successive recruiter preferences through pairwise learning to rank.
- Explore adaptive shortlisting without automatically excluding preferred candidates.
- Maintain an auditable record of feedback and ranking changes.

## Dataset

The supplied dataset contains 104 candidate records, 52 unique job titles and 41 unique location descriptions. Candidate IDs are unique, and all 104 target values are missing.

| Attribute | Description |
|---|---|
| `id` | Unique candidate identifier |
| `job_title` | Professional title used for text-based ranking |
| `location` | Geographic information retained for review |
| `connection` | Reported professional connections, including `500+` |
| `fit` | Desired target; initially unlabeled |

The original dataset and candidate-level exports are intentionally excluded from the public repository. Authorized users must supply their own compatible input file. Location and connection count are not used as ranking features.

## Methodology

The final methodology combines pretrained Word2Vec embeddings, cosine similarity and RankNet to establish a semantic and feedback-driven candidate ranking workflow.

```mermaid
flowchart TD
    A[Candidate job titles] --> B[Text preprocessing]
    Q[Dynamic recruitment query] --> B
    B --> C[Pretrained Word2Vec embeddings]
    C --> D[Cosine similarity and initial ranking]
    D --> E[Recruiter review]
    E --> F[Star a preferred candidate]
    F --> G[Cumulative preference pairs]
    G --> H[RankNet training]
    H --> I[Updated fitness scores and ranking]
    I --> E
    I --> J[Ranking history and Excel export]
```

### Text preprocessing

Candidate job titles and recruitment queries are standardized through lowercase conversion, expansion of standalone HR to human resources, punctuation removal and whitespace normalization.

This ensures consistent text representation before generating semantic embeddings.

### Word2Vec and transfer learning

The final pipeline uses the pretrained `word2vec-google-news-300` model as its semantic backbone. Candidate job titles and recruitment queries are represented using pretrained word embeddings, enabling semantic matching beyond exact keyword overlap.

| Component | Configuration |
|---|---|
| Embedding model | Word2Vec Google News |
| Embedding dimensions | 300 |
| Vector aggregation | Mean pooling |
| Normalization | L2 normalization |
| Transfer learning | Pretrained feature extraction |
| Embedding fine-tuning | None |
| Similarity measure | Cosine similarity |

Pretrained vectors are reused without fine-tuning, allowing the system to leverage existing semantic knowledge despite the limited size of the candidate dataset.

### Cosine similarity and initial ranking

Cosine similarity measures the semantic relevance between candidate job title embeddings and the recruitment query embedding.

Candidates are initially ranked in descending order of similarity, providing a query-specific baseline ranking before recruiter feedback is introduced.

The approach supports dynamic recruitment queries without requiring changes to the underlying ranking implementation.

### Feedback-driven RankNet

The final pipeline combines 300 embedding features with one query-similarity feature. The model uses the following architecture:

| Component | Configuration |
|---|---|
| Input | 301 features |
| Hidden layers | 64 and 32 units, ReLU |
| Dropout | 0.2 |
| Output | Single linear ranking score |
| Optimizer | Adam, learning rate 0.001 |
| Objective | Pairwise logistic loss |
| Interactive training | 15 epochs per feedback action |
| Random seed | 42 |

For each starred candidate, the model constructs preference pairs against unstarred candidates. Training minimizes `softplus(score_unstarred - score_starred)`.

With 104 candidates, one star produces 103 pairs and two stars produce 204 pairs. Model weights are updated cumulatively within a query session. Duplicate stars are ignored; a new query starts a new session.

### Fitness score and updated ranking

The sigmoid-transformed RankNet output is used as the bounded `fit` score between 0 and 1. Candidates are ranked according to their updated scores, with equal scores ordered by candidate ID.

The score is **not a calibrated probability of suitability** because ground-truth labels are unavailable.

## Experimental results

The following results come from the saved controlled HR experiment in the modeling notebook, not a fresh execution of the standalone script.

| Metric | Observed result |
|---|---:|
| First feedback pairwise loss (30 epochs) | 0.2238 |
| Initial vs. updated Spearman rank correlation | 0.8357 |
| Initial top-15 candidates retained | 13 of 15 |
| Candidates moving upward | 48 |
| Candidates moving downward | 46 |
| Candidates unchanged | 10 |
| Mean absolute rank movement | 12.58 |
| Nominal top-20% shortlist | 21 of 104 |
| Starred candidates retained in shortlist | 2 of 2 |

The first preferred candidate remained at rank 7; the second moved from rank 13 to rank 8 after the first feedback action and remained there after the second. This demonstrates adaptive ranking, not guaranteed improvement after every star. Identical titles can yield identical features and scores.

## Shortlisting and responsible automation

The notebook evaluates percentile-based cutoffs and retains starred candidates even when their scores fall below the threshold. This provides a role-adaptive review strategy rather than a universal fitness cutoff. A production system should validate thresholds using independent relevance judgments, recall-oriented metrics and role-specific requirements before excluding candidates.

To reduce bias, the current model excludes geography and connection count from scoring. Further work should incorporate structured job requirements, richer skills evidence, consistent review rubrics, diverse recruiter judgments and fairness audits. Human feedback can itself introduce bias; automation should support, not replace, accountable review.

## Repository organization

The repository separates exploratory analysis, model development, pipeline implementation, environment configuration and project documentation.

```text
Potential-Talents-Candidate-Ranking/
├── notebooks/
│   ├── EDA.ipynb
│   └── PotentialTalentsCandidate.ipynb
├── ranking_pipeline.py
├── config.json
├── setup/
│   └── requirements.txt
├── reports/
│   ├── figures/
│   │   └── Potential_Talents_Visual_Analysis.pdf
│   └── summary/
│       └── Potential_Talents_Summary_Report.pdf
├── README.md
└── .gitignore
```

Local-only files include the input workbook, generated ranking workbook, recruiter feedback JSON (if export is enabled), and any trained model artifacts. These must not be committed. Notebook outputs must also be cleared or anonymized before public publication.

## Installation and execution

Use Python 3.11.7, the environment recorded during development. From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r setup/requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead. The dependency versions reflect the development environment; installation in a fresh environment has not been independently verified.

1. Place an authorized Excel dataset in the local project directory.
2. Set `data.input_file` in `config.json` to its correct path relative to the script directory.
3. Run the standalone pipeline:

```bash
python ranking_pipeline.py
```

Enter a recruitment query, review the initial ranking, enter valid candidate IDs one at a time, and type `done` to finish. The pretrained Word2Vec model may require a large first-time download (approximately 1.6 GB). Existing local ranking exports may be overwritten.

The notebook workflow provides exploratory analysis, model development, feedback experiments and cutoff evaluation. The standalone script focuses on the final interactive ranking workflow.

### Jupyter notebooks

- [Exploratory Data Analysis](notebooks/EDA.ipynb) — candidate dataset exploration and text analysis.
- [Candidate Ranking and Modeling](notebooks/PotentialTalentsCandidate.ipynb) — semantic ranking, RankNet development, recruiter feedback and shortlisting evaluation.

## Generated outputs

The Excel export contains five sheets:

| Sheet | Content |
|---|---|
| Initial Ranking | Query similarity and baseline rank |
| Feedback History | Sequence of recruiter preferences and training loss |
| Updated Ranking | Latest RankNet scores and ranks |
| Ranking History | Candidate ranking snapshots after feedback |
| Combined Results | Initial and updated ranks, rank changes, and starred status |

Feedback JSON export is an optional local extension. It is not required for the core ranking workflow.

## Reports

- [Project Summary Report](reports/summary/Potential_Talents_Summary_Report.pdf) — methodology, experimental evidence, shortlisting and limitations.
- [Visual Analysis Report](reports/figures/Potential_Talents_Visual_Analysis.pdf) — supplementary figures covering model agreement, profile redundancy, feedback effects and auditability.

## Limitations and next steps

- Missing fitness labels prevent supervised accuracy measurement and probability calibration.
- Unstarred candidates are assumed less preferred during pairwise training, not confirmed unsuitable.
- Title-only features cannot reliably distinguish candidates with identical titles.
- Ranking movement does not establish improved hiring outcomes; future evaluation should use independent relevance labels and metrics such as NDCG@K and Recall@K.
- Saved interactive notebook outputs and Excel export previews require reconciliation before final submission. Re-run the export cells in sequence after the final feedback session.
- Update paths and execution instructions when migrating to the planned `data/`, `notebooks/`, `src/` and `setup/` layout.

## Conclusion

This project establishes an end-to-end, feedback-aware candidate ranking workflow that combines semantic search with cumulative pairwise learning.

By integrating pretrained Word2Vec embeddings, cosine similarity and RankNet, the system demonstrates how recruiter preferences can dynamically reshape a candidate shortlist while preserving transparency about the limitations of unlabeled, title-based ranking.
