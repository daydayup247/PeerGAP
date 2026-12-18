CREATE OR REPLACE TABLE `peergap_analysis.version_s2_focal` AS
SELECT f.paper_index,f.year,f.decision,f.corpusid,f.query_title,f.doi,f.arxiv,f.snapshot_year,p.title AS s2_title,p.venue AS s2_venue,p.journal.name AS s2_journal,p.publicationtypes,
 ARRAY(SELECT DISTINCT REGEXP_REPLACE(NORMALIZE_AND_CASEFOLD(a.name,NFKC),r'[^\p{L}\p{N}]','') FROM UNNEST(p.authors) a WHERE a.name IS NOT NULL) AS author_names
FROM `peergap_analysis.focal_resolved` f
LEFT JOIN `peergap_analysis.paper_matches` p ON f.corpusid=p.corpusid AND f.query_title=p.query_title
QUALIFY ROW_NUMBER() OVER(PARTITION BY f.paper_index ORDER BY p.corpusid)=1;

CREATE OR REPLACE TABLE `peergap_analysis.version_keys` AS
SELECT DISTINCT paper_index,k.kind,k.value FROM `peergap_analysis.version_s2_focal`,
UNNEST([STRUCT('title' AS kind,query_title AS value),
 STRUCT('doi',REGEXP_REPLACE(LOWER(doi),r'^https?://(dx\.)?doi\.org/','')),
 STRUCT('arxiv',REGEXP_REPLACE(REGEXP_REPLACE(LOWER(arxiv),r'^https?://arxiv\.org/(abs|pdf)/',''),r'v\d+$',''))]) k
WHERE COALESCE(k.value,'')!='';

SELECT COUNT(*) papers,COUNTIF(decision='Reject') rejected,COUNTIF(corpusid IS NOT NULL) s2_resolved FROM `peergap_analysis.version_s2_focal`;
