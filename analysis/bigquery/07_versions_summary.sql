CREATE OR REPLACE TABLE `peergap_analysis.version_summary` AS
SELECT CAST(l.year AS STRING) AS cohort,w.horizon,
 g AS group_name,COUNT(*) AS submissions,
 COUNTIF(l.oa_candidates>0) AS any_oa_match,
 COUNTIF(l.later_year_formal_candidate) AS later_year_formal,
 COUNTIF(l.oa_later) AS oa_supported_later,
 COUNTIF(l.oa_later_elsewhere) AS oa_later_elsewhere,
 COUNTIF(l.publication_status='S2_unique_title_later_year') AS s2_only_later,
 COUNTIF(l.publication_status='same_year_order_unknown') AS same_year_unknown,
 COUNTIF(l.publication_status='formal_earlier_or_timing_unclear') AS timing_unclear,
 COUNTIF(l.any_formal_candidate) AS any_formal,
 COUNTIF(l.publication_status='not_identified') AS not_identified,
 COUNTIF(l.identifier_link_changed_title) AS identifier_title_changed
FROM `peergap_analysis.version_labels` l
JOIN `peergap_analysis.analysis_weights` w USING(paper_index)
CROSS JOIN UNNEST(['rejected_all','rejected_citation_top10','rejected_citation_top10_outside_score_top20']) g
WHERE w.variant='baseline_all' AND l.decision='Reject'
AND (g='rejected_all' OR (w.citation_weight>0 AND (g='rejected_citation_top10' OR w.score_weight<1)))
GROUP BY cohort,horizon,group_name;

CREATE OR REPLACE TABLE `peergap_analysis.version_validation` AS
SELECT 'one_label_per_submission' AS check_name,COUNT(*)=8915 AND COUNT(DISTINCT paper_index)=8915 AS passed FROM `peergap_analysis.version_labels`
UNION ALL SELECT 'reject_denominator_4864',COUNTIF(decision='Reject')=4864 FROM `peergap_analysis.version_labels`
UNION ALL SELECT 'labels_partition',COUNTIF(later_year_formal_candidate)!=0 AND COUNTIF(later_year_formal_candidate)+COUNTIF(publication_status='same_year_order_unknown')+COUNTIF(publication_status='formal_earlier_or_timing_unclear')+COUNTIF(publication_status='not_identified')=COUNT(*) FROM `peergap_analysis.version_labels`
UNION ALL SELECT 'no_substantive_revision_claim',COUNTIF(substantive_revision_status!='not_assessed_no_version_text')=0 FROM `peergap_analysis.version_labels`
UNION ALL SELECT 'later_oa_has_link_formal_and_later_year',COUNTIF(evidence_status='formal_later_year' AND (NOT supported_link OR NOT primary_formal OR publication_year<=cohort_year))=0 FROM `peergap_analysis.version_oa_evidence`;

ASSERT (SELECT LOGICAL_AND(passed) FROM `peergap_analysis.version_validation`);

SELECT * FROM `peergap_analysis.version_summary` WHERE horizon=3 ORDER BY group_name,cohort;

SELECT e.primary_location.source_name,COUNT(DISTINCT e.paper_index) AS rejected_submissions
FROM `peergap_analysis.version_oa_evidence` e
WHERE e.decision='Reject' AND e.evidence_status='formal_later_year'
GROUP BY e.primary_location.source_name HAVING COUNT(DISTINCT e.paper_index)>=5 ORDER BY rejected_submissions DESC LIMIT 12;

SELECT * FROM `peergap_analysis.version_validation`;
