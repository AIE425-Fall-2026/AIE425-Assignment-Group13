# AIE425 Intelligent Recommender Systems - Assignment 1 (Group 13)

**Neighborhood and Clustering-Based Collaborative Filtering Under Real-World Constraints**
Fall Semester 2026-2027 - Dataset: MovieLens 1M - Language: Python (VS Code, no notebooks)

| Member | Student ID | Track | Parts led |
|---|---|---|---|
| Shahd Eisa | 223105424 | A | Section 1 Part 1; Section 3 Part 3 |
| Farida Hashem | 223104137 | B | Section 1 Part 2; Section 3 Part 2 |
| Karim Mohamed | 223104917 | C | Section 2 Part 1; Section 3 Part 1 |
| Whole group | - | D | Section 2 Part 2; Section 3 Part 4; integration, formatting, final check |

The written report is in [`report/`](report/) (PDF and Word, 15 pages).

## 1. Main results at a glance
| Question | Result (30 target users, 1,258 test ratings) |
|---|---|
| Can raw cosine mislead? | Yes: 70.5% of user pairs with only 2-3 co-rated items have cosine >= 0.95 (11.2% exactly 1.0) |
| Best user-based setup (validation) | Mean-centred cosine, beta = 20, k = 20: test MAE 0.7298, RMSE 0.9409, coverage 100% |
| Best item-based setup | Adjusted cosine, beta = 40, k = 20: test MAE 0.7161, coverage 100% (difference to user-based not significant) |
| Clustering (K-means, K = 15) | 92.2% fewer similarity computations, but only 9.7% of the global top-10 neighbours kept; MAE 0.7467, coverage 99.44% |
| Final recommendation | Global item-based CF with a precomputed item-similarity matrix (about 110 MB, 4.2 s offline) |

## 2. Quick start
```bash
pip install -r requirements.txt          # numpy, pandas, scipy, matplotlib (Python 3.10+)
```
Run every command from the repository root, **in this order** (about 4 minutes in total). Each script prints a console log and writes its tables, figures and logs to the `results/` folder next to it.

| # | Command | What it does |
|---|---|---|
| 1 | `python section1_statistical_analysis/member1_section1.py` | Section 1 Part 1: rating distribution, popularity, user behaviour |
| 2 | `python section1_statistical_analysis/member2_section1_part2.py` | Section 1 Part 2: co-rating evidence; **creates the shared split** in `results/shared/` on first run |
| 3 | `python section2_neighborhood_cf/user_based/member3_section2_part1.py` | Section 2 Part 1: user-based CF; **writes beta and k** to `group_config.json` |
| 4 | `python section2_neighborhood_cf/item_based/section2_part2_item_based.py` | Section 2 Part 2: item-based CF and consolidated comparison; writes the item beta and k |
| 5 | `python section3_clustering_cf/kmeans/member3_section3_part1.py` | Section 3 Part 1: K-means, elbow and silhouette; **writes K** |
| 6 | `python section3_clustering_cf/neighbor_preservation/member2_section3_part2.py` | Section 3 Part 2: NP@10 and boundary relaxation |
| 7 | `python section3_clustering_cf/complexity/member1_section3_part3.py` | Section 3 Part 3: complexity, memory, imbalance |
| 8 | `python section3_clustering_cf/complexity/section3_part4_final_decision.py` | Section 3 Part 4: final comparison, bootstrap, recommendation |
| 9 | `python section2_neighborhood_cf/significance_weighting/section2_significance_weighting_summary.py` | Optional: one combined table and figure for significance weighting |

Scripts 3 to 8 depend on earlier ones: they read the shared split and the chosen parameters from `results/shared/group_config.json` instead of using hard-coded values. If a prerequisite is missing, run the earlier scripts first.
Accuracy, coverage and counts are reproducible (a clean re-run gives identical values); measured run times depend on the machine.

## 3. How the scripts share information
```
utils/data_prep.py  --> results/shared/{train,train_sub,val,test}.csv.gz, target_users.csv   (seed 425, built once)
script 3 (beta, k)  --\
script 4 (item beta, item k) --> results/shared/group_config.json --> scripts 6, 7, 8
script 5 (K)        --/
script 5 cluster assignments --> scripts 6 and 7        script 6 relaxation choice --> script 7
```

## 4. Repository structure
```
AIE425-Assignment-Group13/
  README.md  requirements.txt
  dataset/                      ratings.dat, movies.dat, users.dat (MovieLens 1M)
  utils/                        data_prep.py (split, targets), similarity.py, item_cf.py
  results/shared/               fixed split, 30 target users, group_config.json, split_report.txt
  section1_statistical_analysis/        Part 1 (results/) and Part 2 (results/part2/)
  section2_neighborhood_cf/
      user_based/               Part 1 (includes significance-weighting case study 2)
      item_based/               Part 2 (includes significance-weighting case study 2)
      significance_weighting/   combined summary script and README
  section3_clustering_cf/
      kmeans/                   Part 1
      neighbor_preservation/    Part 2
      complexity/               Parts 3 and 4
  report/                       AIE425_Assignment 1_Group13_Report.pdf / .docx
```
Every code file starts with the member's full name and student ID, and all paths are relative to the code file.

## 5. Dataset
MovieLens 1M (GroupLens Research), https://grouplens.org/datasets/movielens/1m/ : 6,040 users, 3,706 movies, 1,000,209 explicit ratings (integers 1-5), sparsity 95.53%. No sampling was applied. The files are already in `dataset/`; to download them again use https://files.grouplens.org/datasets/movielens/ml-1m.zip and extract the three `.dat` files there. The data is used for research and education under the GroupLens terms.

## 6. Evaluation protocol and conventions
- Seed 425 everywhere. 20% of ratings form the test set; every test user and item is kept represented in the training data (repair moves are logged in `results/shared/split_report.txt`). 20% of the remaining ratings are validation data used to choose beta, k and K; final models are refitted on the full 80% and evaluated once on the test set.
- 30 target users (10 low-, 10 medium-, 10 high-activity) with at least 20 training and 10 test ratings; 20 target items for the item-based study.
- Similarities: raw cosine, mean-centred cosine (user mean over the full training history), Pearson (co-rated mean), adjusted cosine (items). Discount DS = sim * min(|co-rated|, beta) / beta with beta in {5, 10, 20, 40}.
- Only defined, positive (discounted) similarities are used; undefined similarities are NaN, never 0; missing ratings are never zero.
- MAE and RMSE are computed on successful predictions only; coverage is reported separately; methods are compared on common pairs.
- Clustering features and Z-scores come from training data only; silhouettes are exact. Theoretical comparison counts and measured run times are reported separately.

## 7. Where to find the outputs
| Topic | Folder | Main files |
|---|---|---|
| Statistics and co-rating evidence | `section1_statistical_analysis/results/` (`part2/`) | `rating_distribution.png`, `cosine_by_overlap_band.csv`, `five_counterexamples.csv` |
| User-based CF | `section2_neighborhood_cf/user_based/results/` | `case1_*`, `case2_*`, `case3_*`, `section2_part1_best_configurations.csv`, `evidence_*` |
| Item-based CF | `section2_neighborhood_cf/item_based/results/` | `case1_*`, `case2_*`, `section2_consolidated_comparison_setU.csv`, `evidence_*` |
| K-means | `section3_clustering_cf/kmeans/results/` | `task4_wcss_silhouette_by_K.csv`, `task5_*.png`, `task7_cluster_profiles_selectedK.csv` |
| Neighbour preservation | `section3_clustering_cf/neighbor_preservation/results/` | `task4_np10_average_by_K.csv`, `task9_strict_vs_relaxed_vs_global_summary.csv` |
| Complexity | `section3_clustering_cf/complexity/results/` | `task1_4_*`, `task6_*`, `task7_*`, `task8_*`, `task9_*`, `task10_*` |
| Final decision | `section3_clustering_cf/complexity/results/` | `part4_comparison_table.csv`, `part4_bootstrap_mae_differences.csv`, `part4_recommendation.json` |

Each results folder also contains `console_output.txt`, the log of the run that produced the files.
