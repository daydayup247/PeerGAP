SELECT
  COUNT(*) AS rejected,
  COUNTIF(publication_status IN ('OA_supported_later_year', 'S2_unique_title_later_year')) AS later_year,
  COUNTIF(publication_status = 'same_year_order_unknown') AS same_year,
  COUNTIF(publication_status = 'formal_earlier_or_timing_unclear') AS earlier_or_unclear,
  COUNTIF(any_formal_candidate) AS any_formal,
  COUNTIF(publication_status = 'not_identified') AS not_identified
FROM `peergap_analysis.version_labels`
WHERE decision = 'Reject';
