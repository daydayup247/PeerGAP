# PeerGAP

**Limits of early peer review: Persistent misalignment with later scientific attention and methodological flaws**

This repository contains derived records and statistical analyses for 8,915 ICLR submissions from 2020 through 2022. It covers score-based selection, publication decisions, the correspondence between review concerns and later research gaps, and sensitivity analyses. The source services are [OpenReview](https://openreview.net/), [Semantic Scholar](https://www.semanticscholar.org/) and [OpenAlex](https://openalex.org/).

## Run the analyses

Run these commands from the repository root. The tested environment used Python 3.13.9. After installation, the Python analyses run offline. Each Python analysis writes its outputs to `results/`. Running the same analysis again replaces its previous outputs.

```sh
python -m pip install numpy==2.3.5 pandas==2.3.3 scipy==1.16.3 statsmodels==0.14.5
python analysis/main.py
```

The main analysis gives three-year miss rates of 45.3%, 44.7% and 47.7% in cohort order. Among 855 highly cited submissions with known decisions, 183 were rejected. Of 3,722 gaps from 1,322 submissions, 1,459 matched a review concern.

Run the remaining analyses in the order below. The bootstrap and panel simulations take longer than the main analysis. The strata script reads the output of the diagnostics script. The shared module `cohort.py` loads the original and updated scores. Several analyses import the ranking and partition functions in `splits.py`.

```sh
python analysis/linkage.py
python analysis/robustness.py
python analysis/splits.py
python analysis/panels.py
python analysis/interactions.py
python analysis/diagnostics.py
python analysis/strata.py
python analysis/early_citations.py
python analysis/decisions.py
python analysis/threshold_grid.py
python analysis/deciles.py
python analysis/topics.py
python analysis/text_checks.py
python analysis/venues.py
python analysis/coverage_decisions.py
```

| Manuscript section | Analysis |
| --- | --- |
| S1 | `linkage.py` reconstructs the three cumulative windows and compares citation sources for the five papers affected by the retrieval ceiling. |
| S2 and S6 | `robustness.py` compares withdrawal policies and identifies the two most-cited rejected papers per year. `decisions.py` calculates rejection rates and paired cluster intervals. |
| S3 | `splits.py` evaluates agreement between reviewer halves. `panels.py` varies panel size on common samples. `interactions.py` implements the Spearman–Brown extrapolation and score-by-dispersion models. `diagnostics.py` evaluates score distributions, fixed splits, regressions and subgroup contrasts. `strata.py` compares submissions within mean-score and reviewer-count strata. |
| S4 and S5 | `main.py` computes Gaussian copula expectations for Table S13 using the realized selection and target shares. For a cohort of size N, these shares are floor(0.20 × N) / N and floor(0.10 × N) / N, respectively. `early_citations.py` compares review scores and first-year citations for cumulative citations and new citations in years 2–3. |
| S7 | `threshold_grid.py` compares citation targets of 5%, 10% and 20% with four score-selection shares of 10%, 20%, 30% and the annual acceptance rate among submissions with known decisions (`accept_known`). |
| S8 | `deciles.py` estimates probabilities across score groups, near-threshold composition and the paired 2022 highest-decile contrast. |
| S9 | `robustness.py` examines self-citations, repeat submissions, duplicate corpus IDs and formal publication records. `topics.py` recomputes keyword percentiles with minimum annual group sizes of 5, 10 and 20. |
| S10 | `main.py` reproduces Table 1, keyword controls and weighted model comparisons. `text_checks.py` reconstructs sample flow, matching sensitivities and second-model intervals. `diagnostics.py` includes the separate subgroup bootstrap. |
| S11 | `venues.py` compares pooled and submission-weighted venue shares, exclusion rules, shorter windows and 1,000 year-stratified random draws. |
| S12 | `coverage_decisions.py` computes reviewer coverage, selection at the annual acceptance count, within-group comparisons and annual and cumulative follow-up. It also evaluates the 10%, 20%, 30% and 40% selection shares in the main text. |

### Reproducing Tables S25–S31

The script writes its results to `results/s12/`. The full-cohort rankings in `selection_shares.csv` use the same scores as the main analysis. All random draws use seed 20261218.

- For Tables S25–S27, use `review_subset.csv` and `review_subset_controls.csv`. With n reviewers and m distinct reviewers identifying a match, the probability of coverage by k reports is 1 − C(n − m, k) / C(n, k). The numerator is zero if n − m is smaller than k. The analysis averages over gaps and also reports equally weighted submission means. The gain from a fourth reviewer compares four reports with three on the same submissions.
- For Table S28, use `capacity.csv` with target `h3` and the intervals in `decision.csv`. Each cohort fills its actual acceptance count among submissions with known decisions. The single-reviewer comparison uses 10,000 draws. The alternative target `h23` uses new citations in years two and three.
- For Table S29, `same_score_count.csv` compares observed capture with 10,000 hypergeometric draws within groups sharing year, mean score and reviewer count. Each group retains its acceptance count. The score-six comparison is in `score6.csv`.
- For Table S30, use `correspondence.csv` and `matched_controls.csv`. Panel and subgroup intervals use 3,000 bootstrap draws. The `two_lo` and `two_hi` columns report bounds clustered by both original and control submissions.
- For Table S31, use `citation_timing.csv` and `gap_timing.csv`. The bootstrap stream advances by one draw block for each of the strictly below-cutoff and inside-cutoff groups before the paired timing analysis to preserve the published resampling sequence. The paired year-three minus year-one analysis in `contrasts.csv` gives equal weight to each submission observed in both years.

## Input records

The UTF-8 CSV files in `data/` contain analysis inputs. Use `paper_index` for submission joins and `task_id` for gap comparisons. Work identifiers are local to each citation dataset. Do not join venue and citation records on work ID.

| File | Unit and fields |
| --- | --- |
| `submissions.csv` | One submission. The paper key combines cohort year and OpenReview ID. Work groups link possible resubmissions. The table records original decisions, official status, reviewer count, score mean and sample standard deviation, cumulative citation counts and sample flags. Blank decisions are unknown. |
| `scores.csv` | 32,442 retained scores. Score order is local to a submission. The source fields are rating in 2020–2021 and recommendation in 2022. |
| `earlier_scores.csv` | Two earlier scores for papers 250 and 378, each updated from 6 to 8. The full-cohort ranking uses both recorded versions. Descriptive score fields and reviewer-panel analyses use the latest version. |
| `citation_links.csv` | 409,596 citation links in the three-year window. Lag is the citing year minus the conference year. Use all rows for the primary analysis. For the Semantic Scholar bulk comparison, select rows where `in_scholar_analysis` is True. This restriction affects only the five submissions above the API retrieval limit. |
| `cross_source_counts.csv` | Annual union counts by paper and lag for the five submissions above the API retrieval limit, incorporating OpenAlex. |
| `citation_checks.csv` | Confirmed shared-author citation counts by horizon, formal publication flags and corpus ID multiplicity. The flags support exclusions of 298 and 865 rejected papers. See the S9 SQL queries for publication timing. |
| `keyword_membership.csv` | One submission and normalized keyword per row. IDs represent year-specific non-generic keywords shared by at least five submissions. |
| `matching_tasks.csv` | 255,787 tasks, including two failed requests. Eligibility identifies the 3,723 linked records. The duplicate row points to the retained task. The model field identifies the classifier. |
| `gaps.csv` | The 3,722 retained gaps. A match has y equal to 1. The method flag selects the methodological subset. The matching model identifies the classifier used for each gap. |
| `gap_reviewers.csv` | One row per retained gap. The fields `m` and `m_eq` count distinct reviewers with inclusive and strict matches. The panel size is `n_reviewers` in `submissions.csv`, including reviewers with no extracted concerns. |
| `pair_reviewers.csv` | One row per resolved keyword pair. The prefixes `real_` and `random_` identify original and control panels. The suffixes `m` and `eq_m` count distinct reviewers with inclusive and strict matches. Join by `task_id` and use each panel’s own submission index for its size. |
| `relations.csv` | 22,876 comparisons. Concern IDs are local to a task. Equivalence or containment in either direction counts as a match. |
| `zero_concern_gaps.csv` | The sensitivity analysis counts 51 gaps from 28 submissions without extracted review concerns as unmatched. |
| `keyword_pairs.csv` and `unpaired.csv` | Of 2,000 sampled gaps, 282 lacked an eligible donor and 1,718 received a pairing. One unresolved pairing is excluded from rate calculations. |
| `second_model.csv` | The separate 500-pair sample across 27 strata. Atria-Dawn and deepseek-v4.1-flash labels are weighted by stratum population divided by stratum sample size. |
| `venue_links.csv` | 327,451 links to 202,225 distinct citing works in the venue sample. Ungraded records contribute only to unrestricted denominators. The self flag marks confirmed shared authorship. |
| `venue_draws.csv` | The frozen ordered submission IDs for each cohort and replicate. Each draw uses the prefix matching the annual size of the highly cited group outside the score cutoff. |
| `venue_ties.csv` | The order of the 19 papers tied at nine links in the middle-citation group. It preserves the original top-five exclusion under NumPy 2.4.6 and pandas 3.0.3 across sorting implementations. |

## Measurement and reproducibility

Annual rankings allocate the floor of cohort size times the selection fraction. Boundary ties share remaining places equally. The rejection analysis counts each paper with positive top-decile weight once. Discrete correspondence subgroups place partial top-fifth members outside that group. Follow-up starts in the year after the conference. Four submissions have no linked citation group in the dataset. Their recorded zeros are retained. A zero alone cannot establish absence of citations.

The matching analysis uses stored classifications. The relevance screen covered up to 1,000 citing papers per submission. Citation counts use all links in the corresponding follow-up window. The scripts begin with derived records and do not call model APIs or redistribute review text, abstracts or individual assessor records.

## BigQuery analysis of publication timing (S9)

The optional [BigQuery scripts](analysis/bigquery/) trace the publication history of submissions with an explicit ICLR rejection. The Python analyses above run offline. The SQL workflow requires a BigQuery workspace and bibliographic snapshots that are separate from the CSV release.

For the timing breakdown alone, run [05_versions_timing_counts.sql](analysis/bigquery/05_versions_timing_counts.sql) against a populated `version_labels` table. This read-only query uses one row per submission and the fields `decision`, `publication_status` and `any_formal_candidate`. The S9 analysis identified 865 formal publication candidates among 4,864 rejected submissions. The query combines the two later-year labels and counts each remaining category separately.

| Publication status | Count | Interpretation |
| --- | ---: | --- |
| `OA_supported_later_year` or `S2_unique_title_later_year` | 298 | Publication year later than the ICLR cohort year |
| `same_year_order_unknown` | 406 | Same calendar year, with the order of events unresolved |
| `formal_earlier_or_timing_unclear` | 161 | Earlier publication year or ambiguous timing |

These are bibliographic matches. Same-year and ambiguous matches cannot establish publication after rejection. No comparison of manuscript versions was used to assess substantive revision. Matches depend on the bibliographic snapshot.

### Setup and execution order

Use GoogleSQL in a dedicated dataset in the selected billing project. Replace `peergap_analysis` throughout with the target dataset or a fully qualified project and dataset. Check the input schemas, location and estimated bytes scanned before starting. Scripts 02 and 03 reference the original OpenAlex mirror, `subugoe-collaborative.openalex_walden.works`. Substitute a compatible snapshot if needed. The scripts create or replace intermediate tables with the prefix `version_`. Keep the workspace private because matching uses author names and bibliographic identifiers. Scripts 05, 06 and 09 only read data.

| Order | Purpose and dependencies |
| --- | --- |
| 01 | Prepare Semantic Scholar matching keys from `focal_resolved` and `paper_matches`. The former supplies paper index, cohort year, decision, corpus ID, normalized title, DOI, arXiv ID and snapshot year. The latter supplies the matching corpus ID and query title, title, venue, journal, publication types and author records. |
| 02–03 | Match OpenAlex works by DOI, arXiv ID and normalized title, then add arXiv links from location URLs. Run 02 before 03 because 03 updates the candidate table. |
| 04–06 | Evaluate publication evidence, assign one status per submission, count timing categories and audit ambiguous matches. The classification prioritizes later-year evidence, then same-year evidence, then other formal matches. |
| 07 | Summarize by cohort, horizon and selection group using `analysis_weights`. For the full rejected cohort use `rejected_all` at one horizon. Summing across horizons would count submissions repeatedly. |
| 08–10 | Compare reranked and fixed groups, inspect sensitivity estimates and apply the broad definition. These steps also require `paper_counts` and `analysis_summary`. Assertions check the cohort and analysis design. |

The sensitivity inputs share the original submission index and use one-, two- and three-year horizons. `paper_counts` supplies year, decision, mean score, original citation count and confirmed self-citation count. `analysis_weights` supplies decision, score and citation weights by variant. `analysis_summary` supplies the corresponding baseline miss rate, Spearman correlation and rejection rate. Use `analysis/robustness.py` with the released counts for the manuscript estimates. The SQL sensitivity queries use a separate citation snapshot without the bulk-data adjustment for five submissions.
