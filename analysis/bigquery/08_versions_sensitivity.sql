CREATE OR REPLACE TABLE `peergap_analysis.version_sensitivity_membership` AS
SELECT l.paper_index,l.year,l.decision,h AS horizon,v.specification,
 l.decision='Reject' AND v.flag AS excluded
FROM `peergap_analysis.version_labels` l CROSS JOIN UNNEST([1,2,3]) h,
UNNEST([
 STRUCT('baseline' AS specification,FALSE AS flag),
 STRUCT('exclude_OA_later_elsewhere',l.oa_later_elsewhere),
 STRUCT('exclude_OA_later',l.oa_later),
 STRUCT('exclude_all_later_candidates',l.later_year_formal_candidate),
 STRUCT('exclude_any_formal_candidates',l.any_formal_candidate),
 STRUCT('exclude_later_within_window',
 EXISTS(SELECT 1 FROM `peergap_analysis.version_oa_evidence` e WHERE e.paper_index=l.paper_index AND e.evidence_status='formal_later_year' AND e.publication_year<=l.year+h)
 OR (l.s2_formal AND l.snapshot_year>l.year AND l.snapshot_year<=l.year+h))
]) v;

CREATE OR REPLACE TABLE `peergap_analysis.version_sensitivity_weights` AS
WITH selected AS (
 SELECT p.paper_index,p.year,p.horizon,p.primary_score_mean,p.decision,m.specification,c.citation_measure,c.outcome
 FROM `peergap_analysis.paper_counts` p
 JOIN `peergap_analysis.version_sensitivity_membership` m USING(paper_index,horizon)
 CROSS JOIN UNNEST([
 STRUCT('original' AS citation_measure,p.original_count AS outcome),
 STRUCT('remove_verified_self',p.original_count-p.verified_self_count)
 ]) c WHERE NOT m.excluded
), ranks AS (
 SELECT *,COUNT(*) OVER(PARTITION BY year,horizon,specification,citation_measure) AS n,
 RANK() OVER(PARTITION BY year,horizon,specification,citation_measure ORDER BY primary_score_mean DESC) AS score_rank,
 COUNT(*) OVER(PARTITION BY year,horizon,specification,citation_measure,CAST(primary_score_mean AS STRING)) AS score_ties,
 RANK() OVER(PARTITION BY year,horizon,specification,citation_measure ORDER BY outcome DESC) AS citation_rank,
 COUNT(*) OVER(PARTITION BY year,horizon,specification,citation_measure,outcome) AS citation_ties
 FROM selected
)
SELECT *,GREATEST(0,LEAST(1,SAFE_DIVIDE(FLOOR(n*0.2)-score_rank+1,score_ties))) AS score_weight,
 GREATEST(0,LEAST(1,SAFE_DIVIDE(FLOOR(n*0.1)-citation_rank+1,citation_ties))) AS citation_weight
FROM ranks;

CREATE OR REPLACE TABLE `peergap_analysis.version_sensitivity_summary` AS
WITH stats AS (
 SELECT year,horizon,specification,citation_measure,COUNT(*) AS n,
 COUNTIF(decision='Reject') AS rejected,COUNTIF(decision!='') AS known_decision,
 SUM(citation_weight) AS leader_mass,
 SUM((1-score_weight)*citation_weight) AS missed_mass,
 100*SAFE_DIVIDE(SUM((1-score_weight)*citation_weight),SUM(citation_weight)) AS missed_pct,
 CORR(score_rank+(score_ties-1)/2,citation_rank+(citation_ties-1)/2) AS spearman_rho,
 COUNTIF(citation_weight>0 AND decision!='') AS known_high,
 COUNTIF(citation_weight>0 AND decision='Reject') AS rejected_high,
 100*SAFE_DIVIDE(COUNTIF(citation_weight>0 AND decision='Reject'),COUNTIF(citation_weight>0 AND decision!='')) AS high_rejection_pct,
 100*SAFE_DIVIDE(COUNTIF(decision='Reject'),COUNTIF(decision!='')) AS overall_rejection_pct
 FROM `peergap_analysis.version_sensitivity_weights`
 GROUP BY year,horizon,specification,citation_measure
)
SELECT *,SAFE_DIVIDE(high_rejection_pct,overall_rejection_pct) AS rejection_ratio FROM stats;

CREATE OR REPLACE TABLE `peergap_analysis.version_sensitivity_contrasts` AS
SELECT s.*,b.n-s.n AS removed_n,
 s.missed_pct-b.missed_pct AS missed_change_pp,
 s.spearman_rho-b.spearman_rho AS rho_change,
 s.high_rejection_pct-b.high_rejection_pct AS high_rejection_change_pp
FROM `peergap_analysis.version_sensitivity_summary` s
JOIN `peergap_analysis.version_sensitivity_summary` b USING(year,horizon,citation_measure)
WHERE b.specification='baseline';

CREATE OR REPLACE TABLE `peergap_analysis.version_sensitivity_original_groups` AS
SELECT w.year,w.horizon,m.specification,w.variant,
 COUNTIF(m.excluded) removed_n,
 COUNTIF(m.excluded AND w.citation_weight>0) removed_original_leaders,
 COUNTIF(w.citation_weight>0 AND w.decision='Reject') original_rejected_leaders,
 SUM(IF(m.excluded,w.citation_weight,0)) removed_leader_mass,
 SUM(IF(m.excluded,(1-w.score_weight)*w.citation_weight,0)) removed_missed_mass,
 SUM((1-w.score_weight)*w.citation_weight) original_missed_mass,
 100*SAFE_DIVIDE(SUM(IF(m.excluded,(1-w.score_weight)*w.citation_weight,0)),SUM((1-w.score_weight)*w.citation_weight)) AS original_missed_mass_removed_pct,
 100*SAFE_DIVIDE(SUM(IF(NOT m.excluded,(1-w.score_weight)*w.citation_weight,0)),SUM(IF(NOT m.excluded,w.citation_weight,0))) AS retained_fixed_groups_missed_pct
FROM `peergap_analysis.analysis_weights` w
JOIN `peergap_analysis.version_sensitivity_membership` m USING(paper_index,horizon)
WHERE w.variant IN ('baseline_all','remove_verified_self_all')
GROUP BY w.year,w.horizon,m.specification,w.variant;

CREATE OR REPLACE TABLE `peergap_analysis.version_sensitivity_validation` AS
SELECT 'all_108_summary_cells' AS check_name,COUNT(*)=108 AS passed FROM `peergap_analysis.version_sensitivity_summary`
UNION ALL SELECT 'reproduce_18_original_and_self_removed_cells',COUNT(*)=18 AND MAX(ABS(s.missed_pct-o.missed_pct))<1e-8 AND MAX(ABS(s.spearman_rho-o.spearman_rho))<1e-8 AND MAX(ABS(s.high_rejection_pct-o.rejection_pct))<1e-8
FROM `peergap_analysis.version_sensitivity_summary` s
JOIN `peergap_analysis.analysis_summary` o ON s.year=o.year AND s.horizon=o.horizon AND o.variant=IF(s.citation_measure='original','baseline_all','remove_verified_self_all') WHERE s.specification='baseline'
UNION ALL SELECT 'only_explicit_rejects_excluded',COUNTIF(excluded AND decision!='Reject')=0 FROM `peergap_analysis.version_sensitivity_membership`
UNION ALL SELECT 'nested_exclusion_counts',COUNTIF(c1>c2 OR c2>c3 OR c3>c4)=0 FROM (
 SELECT year,COUNTIF(specification='exclude_OA_later_elsewhere' AND excluded) c1,COUNTIF(specification='exclude_OA_later' AND excluded) c2,COUNTIF(specification='exclude_all_later_candidates' AND excluded) c3,COUNTIF(specification='exclude_any_formal_candidates' AND excluded) c4 FROM `peergap_analysis.version_sensitivity_membership` GROUP BY year)
UNION ALL SELECT 'rank_weight_masses',COUNTIF(ABS(a-FLOOR(n*.2))>1e-7 OR ABS(b-FLOOR(n*.1))>1e-7)=0 FROM (
 SELECT year,horizon,specification,citation_measure,MAX(n) n,SUM(score_weight) a,SUM(citation_weight) b FROM `peergap_analysis.version_sensitivity_weights` GROUP BY year,horizon,specification,citation_measure);

ASSERT (SELECT LOGICAL_AND(passed) FROM `peergap_analysis.version_sensitivity_validation`);

SELECT year,specification,n,removed_n,ROUND(missed_pct,3) missed_pct,ROUND(missed_change_pp,3) missed_change_pp,ROUND(spearman_rho,4) rho,
 ROUND(high_rejection_pct,3) high_rejection_pct,ROUND(overall_rejection_pct,3) overall_rejection_pct,ROUND(rejection_ratio,4) rejection_ratio
FROM `peergap_analysis.version_sensitivity_contrasts` WHERE horizon=3 AND citation_measure='original' ORDER BY specification,year;

SELECT specification,citation_measure,ROUND(MIN(missed_change_pp),3) min_missed_change_pp,ROUND(MAX(missed_change_pp),3) max_missed_change_pp,ROUND(MIN(missed_pct),3) min_missed_pct,ROUND(MAX(missed_pct),3) max_missed_pct,ROUND(MIN(rho_change),4) min_rho_change,ROUND(MAX(rho_change),4) max_rho_change
FROM `peergap_analysis.version_sensitivity_contrasts` GROUP BY specification,citation_measure ORDER BY specification,citation_measure;

SELECT * FROM `peergap_analysis.version_sensitivity_validation`;
