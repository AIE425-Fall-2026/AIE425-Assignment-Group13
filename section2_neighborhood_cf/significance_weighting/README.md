# Significance weighting
Significance weighting (discount factor DS = sim * min(|co-rated|, beta) / beta, beta in {5, 10, 20, 40}) is implemented as Case study 2 inside the user-based and item-based scripts, because it reuses their similarity code and the same test pairs:

- user-based: `../user_based/member3_section2_part1.py` -> `../user_based/results/case2_*.csv/.png`
- item-based: `../item_based/section2_part2_item_based.py` -> `../item_based/results/case2_*.csv/.png`
- consolidated comparison with and without weighting: `../item_based/results/section2_consolidated_comparison_setU.csv`

Consolidating script: `section2_significance_weighting_summary.py` (run after the two scripts above; it only reads their result files and writes `results/weighting_effect_user_vs_item.csv/.png`).
