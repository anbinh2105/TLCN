# Step 4.4 artifact reproduction comparison

Float comparison: absolute tolerance 1e-06; relative tolerance 0.

| file                       |   original_rows |   recreated_rows |   unmatched_keys | value_mismatches   |
|:---------------------------|----------------:|-----------------:|-----------------:|:-------------------|
| feature_statistics.csv     |            1266 |             1266 |                0 | none               |
| feature_correlations.csv   |            1266 |             1266 |                0 | none               |
| high_correlation_pairs.csv |             123 |              123 |                0 | none               |

Feature statistics availability counts and target correlation n_pairs are compared exactly as numeric columns; feature/horizon keys use outer-join matching.
