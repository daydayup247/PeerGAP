SELECT type,primary_location.source_type AS source_type,primary_location.version AS version,primary_location.is_published AS is_published,
COUNT(*) links,COUNT(DISTINCT paper_index) papers
FROM `peergap_analysis.version_oa_evidence`
WHERE decision='Reject' AND supported_link AND NOT COALESCE(primary_formal,FALSE)
GROUP BY type,source_type,version,is_published ORDER BY links DESC LIMIT 15;

SELECT COUNT(DISTINCT paper_index) later_changed_title FROM `peergap_analysis.version_oa_evidence`
WHERE decision='Reject' AND evidence_status='formal_later_year' AND identifier_link AND changed_title;

SELECT COUNT(DISTINCT paper_index) multiple_oa_candidates,COUNT(DISTINCT IF(n_formal>1,paper_index,NULL)) multiple_later_formal
FROM (SELECT paper_index,COUNT(*) n,COUNTIF(evidence_status='formal_later_year') n_formal FROM `peergap_analysis.version_oa_evidence` WHERE decision='Reject' GROUP BY paper_index) WHERE n>1;
