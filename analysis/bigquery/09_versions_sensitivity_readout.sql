SELECT year,specification,removed_n,removed_original_leaders,original_rejected_leaders,
 ROUND(original_missed_mass_removed_pct,2) original_missed_mass_removed_pct,
 ROUND(retained_fixed_groups_missed_pct,2) fixed_groups_missed_pct
FROM `peergap_analysis.version_sensitivity_original_groups`
WHERE horizon=3 AND variant='baseline_all' AND specification IN ('exclude_all_later_candidates','exclude_any_formal_candidates','exclude_later_within_window') ORDER BY specification,year;

SELECT specification,citation_measure,SUM(n) n,ROUND(100*SUM(missed_mass)/SUM(leader_mass),3) pooled_missed_pct,
 ROUND(100*SAFE_DIVIDE(SUM(rejected_high),SUM(known_high)),3) pooled_high_rejection_pct
FROM `peergap_analysis.version_sensitivity_summary`
WHERE horizon=3 GROUP BY specification,citation_measure ORDER BY specification,citation_measure;
