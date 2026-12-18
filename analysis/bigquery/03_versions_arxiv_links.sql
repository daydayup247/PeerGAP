CREATE OR REPLACE TABLE `peergap_analysis.version_oa_arxiv_candidates` AS
SELECT k.paper_index,w.id,w.title,w.doi,w.ids.arxiv_id AS arxiv_id,w.type,w.publication_year,w.publication_date,
 STRUCT(w.primary_location.source.display_name AS source_name,w.primary_location.source.type AS source_type,w.primary_location.version AS version,w.primary_location.is_published AS is_published,w.primary_location.landing_page_url AS url) AS primary_location,
 ARRAY(SELECT AS STRUCT l.source.display_name AS source_name,l.source.type AS source_type,l.version,l.is_published,l.landing_page_url AS url FROM UNNEST(w.locations) l) AS locations,
 ARRAY(SELECT DISTINCT REGEXP_REPLACE(NORMALIZE_AND_CASEFOLD(a.author.display_name,NFKC),r'[^\p{L}\p{N}]','') FROM UNNEST(w.authorships) a WHERE a.author.display_name IS NOT NULL) AS author_names,
 'arxiv' AS strongest_match
FROM `subugoe-collaborative.openalex_walden.works` w,
UNNEST(ARRAY(SELECT DISTINCT REGEXP_REPLACE(REGEXP_EXTRACT(LOWER(l.landing_page_url),r'arxiv\.org/(?:abs|pdf)/([^?#]+)'),r'(?:v\d+)?(?:\.pdf)?$','') FROM UNNEST(w.locations) l WHERE REGEXP_CONTAINS(LOWER(l.landing_page_url),r'arxiv\.org/(abs|pdf)/'))) arxiv_key
JOIN `peergap_analysis.version_keys` k ON k.kind='arxiv' AND k.value=arxiv_key
QUALIFY ROW_NUMBER() OVER(PARTITION BY k.paper_index,w.id ORDER BY w.id)=1;

CREATE OR REPLACE TABLE `peergap_analysis.version_oa_candidates` AS
SELECT * FROM (
 SELECT * FROM `peergap_analysis.version_oa_candidates`
 UNION ALL SELECT * FROM `peergap_analysis.version_oa_arxiv_candidates`
) QUALIFY ROW_NUMBER() OVER(PARTITION BY paper_index,id ORDER BY CASE strongest_match WHEN 'doi' THEN 1 WHEN 'arxiv' THEN 2 ELSE 3 END)=1;

SELECT strongest_match,COUNT(*) candidate_links,COUNT(DISTINCT paper_index) submissions FROM `peergap_analysis.version_oa_candidates` GROUP BY strongest_match;
