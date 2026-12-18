CREATE OR REPLACE TABLE `peergap_analysis.version_broad_republication_labels` AS
SELECT *,decision='Reject' AND any_formal_candidate AS broad_republication_candidate
FROM `peergap_analysis.version_labels`;

ASSERT (SELECT COUNTIF(broad_republication_candidate)=865 FROM `peergap_analysis.version_broad_republication_labels`);

CREATE OR REPLACE TABLE `peergap_analysis.version_broad_republication_summary` AS
SELECT *
FROM `peergap_analysis.version_sensitivity_contrasts`
WHERE specification='exclude_any_formal_candidates';

SELECT year,COUNTIF(broad_republication_candidate) broad_candidates
FROM `peergap_analysis.version_broad_republication_labels` GROUP BY year ORDER BY year;

SELECT year,removed_n,ROUND(missed_pct,2) missed_pct,ROUND(missed_change_pp,2) change_pp
FROM `peergap_analysis.version_broad_republication_summary`
WHERE horizon=3 AND citation_measure='original' ORDER BY year;
