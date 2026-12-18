# Section 3 Part 4 - decision support (auto-generated numbers; edit the wording for the report)

Rule: keep configurations with coverage >= 99 %; the most accurate one (lowest MAE on common pairs) is the reference; every configuration whose MAE is NOT significantly worse than the reference (paired bootstrap 95 % CI) is acceptable; among the acceptable ones choose the lowest measured online runtime.

**Recommended by the rule - similarities computed on demand: Global user-based CF; similarities precomputed offline: Global item-based CF.**  Cheapest online (on demand): Strict clustering user CF.  Most accurate: Global item-based CF.

Precomputed scenario: online time per request 0.042 ms, offline build 4.2 s (Global item-based CF).

## Three quantitative findings for: 'Is the computationally cheapest solution necessarily the most appropriate?'

1. Accuracy: the cheapest configuration (Strict clustering user CF) has MAE 0.7467 versus 0.7147 for the most accurate (Global item-based CF); difference +0.0320 (95 % CI in part4_bootstrap_mae_differences.csv).
2. Coverage: Strict clustering user CF answers 99.44 % of requests versus 100.00 % for global user-based CF.
3. Absolute saving: the cheapest configuration needs 0.14 ms per request versus 0.73 ms for global user-based CF (80 % less time) - a fraction of a millisecond per recommendation request on this dataset, i.e. the absolute saving per user is negligible.
4. Computations vs time: strict clustering removes 92.2 % of similarity computations but 80.3 % of measured time (fixed costs of slicing and prediction).
5. Memory: dense global user matrix 292 MB, item matrix 110 MB, cluster-restricted 22 MB.

## Dataset-specific versus general (to be argued in the report)

* Dataset-specific: dense-ish MovieLens 1M (95.5 % sparse, 6,040 users, 3,706 items), only 30 target users, k and beta values, absence of a cold-start problem, ratings 1-5 with strong positivity.
* Likely to generalise: raw cosine rewards tiny overlaps; discounting by co-rating count is needed; clusters built from rating statistics do not preserve taste neighbours; theoretical comparison reductions overstate time savings; cost drivers shift to user count m versus item count n.