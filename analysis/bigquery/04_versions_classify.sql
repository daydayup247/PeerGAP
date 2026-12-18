CREATE OR REPLACE TABLE `peergap_analysis.version_oa_evidence` AS
WITH x AS (
 SELECT c.*,f.year AS cohort_year,f.decision,f.query_title,
 c.strongest_match IN ('doi','arxiv') AS identifier_link,
 EXISTS(SELECT 1 FROM UNNEST(c.author_names) a JOIN UNNEST(f.author_names) b ON a=b WHERE LENGTH(a)>2) AS author_agreement,
 COUNT(*) OVER(PARTITION BY c.paper_index) AS oa_candidate_count,
 COALESCE((c.primary_location.source_type IN ('journal','conference') OR (c.type='conference-paper' AND COALESCE(c.primary_location.source_type,'')!='repository')) AND (c.primary_location.is_published OR c.primary_location.version='publishedVersion'),FALSE) AS primary_formal,
 EXISTS(SELECT 1 FROM UNNEST(c.locations) l WHERE (l.source_type IN ('journal','conference') OR (c.type='conference-paper' AND COALESCE(l.source_type,'')!='repository')) AND (l.is_published OR l.version='publishedVersion')) AS any_formal,
 REGEXP_CONTAINS(LOWER(COALESCE(c.primary_location.source_name,'')),r'international conference on learning representations|(^|[^a-z])iclr([^a-z]|$)') AS primary_iclr,
 TRIM(REGEXP_REPLACE(NORMALIZE_AND_CASEFOLD(c.title,NFKC),r'\s+',' '))!=f.query_title AS changed_title
 FROM `peergap_analysis.version_oa_candidates` c
 JOIN `peergap_analysis.version_s2_focal` f USING(paper_index)
)
SELECT *,identifier_link OR author_agreement AS supported_link,
 CASE WHEN NOT(identifier_link OR author_agreement) THEN 'title_only_unverified'
 WHEN primary_formal AND publication_year>cohort_year THEN 'formal_later_year'
 WHEN primary_formal AND publication_year=cohort_year THEN 'formal_same_year_order_unknown'
 WHEN primary_formal AND publication_year<cohort_year THEN 'formal_earlier_year'
 WHEN any_formal THEN 'formal_location_timing_unclear'
 ELSE 'no_confirmed_formal_location' END AS evidence_status
FROM x;

CREATE OR REPLACE TABLE `peergap_analysis.version_labels` AS
WITH oa AS (
 SELECT paper_index,COUNT(*) oa_candidates,COUNTIF(supported_link) oa_supported_candidates,
 COUNTIF(evidence_status='formal_later_year')>0 AS oa_later,
 COUNTIF(evidence_status='formal_later_year' AND NOT primary_iclr AND COALESCE(primary_location.source_name,'')!='')>0 AS oa_later_elsewhere,
 COUNTIF(evidence_status='formal_later_year' AND primary_iclr)>0 AS oa_later_iclr,
 COUNTIF(evidence_status='formal_same_year_order_unknown')>0 AS oa_same_year,
 COUNTIF(evidence_status IN ('formal_earlier_year','formal_location_timing_unclear'))>0 AS oa_formal_unclear,
 COUNTIF(supported_link AND (primary_formal OR any_formal))>0 AS oa_any_formal,
 COUNTIF(identifier_link AND changed_title)>0 AS identifier_link_changed_title,
 COUNTIF(evidence_status='formal_later_year' AND identifier_link)>0 AS oa_later_identifier,
 COUNTIF(evidence_status='formal_later_year' AND NOT(identifier_link))>0 AS oa_later_title_author
 FROM `peergap_analysis.version_oa_evidence` GROUP BY paper_index
), s2 AS (
 SELECT *,corpusid IS NOT NULL AND
 EXISTS(SELECT 1 FROM UNNEST(publicationtypes) t WHERE t IN ('JournalArticle','Conference')) AND
 COALESCE(NULLIF(s2_venue,''),NULLIF(s2_journal,'')) IS NOT NULL AND
 NOT REGEXP_CONTAINS(LOWER(CONCAT(COALESCE(s2_venue,''),' ',COALESCE(s2_journal,''))),r'arxiv|biorxiv|medrxiv|corr|preprint') AS s2_formal
 FROM `peergap_analysis.version_s2_focal`
)
SELECT s2.*,COALESCE(oa_candidates,0) AS oa_candidates,COALESCE(oa_supported_candidates,0) AS oa_supported_candidates,
 COALESCE(oa_later,FALSE) AS oa_later,COALESCE(oa_later_elsewhere,FALSE) AS oa_later_elsewhere,COALESCE(oa_later_iclr,FALSE) AS oa_later_iclr,
 COALESCE(oa_same_year,FALSE) AS oa_same_year,COALESCE(oa_formal_unclear,FALSE) AS oa_formal_unclear,COALESCE(oa_any_formal,FALSE) AS oa_any_formal,
 COALESCE(identifier_link_changed_title,FALSE) AS identifier_link_changed_title,
 COALESCE(oa_later_identifier,FALSE) AS oa_later_identifier,COALESCE(oa_later_title_author,FALSE) AS oa_later_title_author,
 COALESCE(oa_later,FALSE) OR (s2_formal AND snapshot_year>year) AS later_year_formal_candidate,
 COALESCE(oa_any_formal,FALSE) OR s2_formal AS any_formal_candidate,
 CASE WHEN COALESCE(oa_later,FALSE) THEN 'OA_supported_later_year'
 WHEN s2_formal AND snapshot_year>year THEN 'S2_unique_title_later_year'
 WHEN COALESCE(oa_same_year,FALSE) OR (s2_formal AND snapshot_year=year) THEN 'same_year_order_unknown'
 WHEN COALESCE(oa_any_formal,FALSE) OR s2_formal THEN 'formal_earlier_or_timing_unclear'
 ELSE 'not_identified' END AS publication_status,
 'not_assessed_no_version_text' AS substantive_revision_status
FROM s2 LEFT JOIN oa USING(paper_index);

SELECT year,COUNT(*) rejected,COUNTIF(corpusid IS NOT NULL) s2_linked,COUNTIF(oa_candidates>0) oa_found,
 COUNTIF(oa_supported_candidates>0) oa_supported,COUNTIF(later_year_formal_candidate) later_year,
 COUNTIF(oa_later) oa_later,COUNTIF(oa_later_elsewhere) oa_elsewhere,COUNTIF(oa_later_iclr) oa_future_iclr,
 COUNTIF(any_formal_candidate) any_formal,COUNTIF(identifier_link_changed_title) changed_title,
 COUNTIF(oa_later_identifier) oa_later_id,COUNTIF(oa_later_title_author) oa_later_title_author
FROM `peergap_analysis.version_labels` WHERE decision='Reject' GROUP BY year ORDER BY year;

SELECT publication_status,COUNT(*) rejected FROM `peergap_analysis.version_labels` WHERE decision='Reject' GROUP BY publication_status;
