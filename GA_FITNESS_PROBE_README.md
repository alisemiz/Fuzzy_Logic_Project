# GA fitness precision update and consistency probe

The update changes only `rmse_batch` to evaluate fitness in float64, reducing the shape-dependent rounding observed in the submitted Colab probe. The notebook then checks whether an identical train-only ANFIS chromosome receives the same RMSE under single-candidate and chunked evaluation, and compares the batch evaluator with the ordinary ANFIS forward pass. It performs one FCM+LSE initialization per dataset and does not rerun GA, DenseNet, WOA, the full experiment, or ablations.

## Colab use

1. Keep the original results, feature caches, and diagnostic ZIPs.
2. Replace only `MyDrive/Fuzzy_Pro/src/anfis.py` with the updated file from this package.
3. Add the included `notebooks/probe_ga_fitness_consistency.ipynb` to `MyDrive/Fuzzy_Pro/notebooks/` and open that updated notebook in Colab. Its setup cell reloads the module so it uses the new evaluator.
4. Run every cell from top to bottom.
5. Return the downloaded `ga_fitness_consistency_probe_v2.zip` file.

The notebook verifies and reuses each saved seed-0 split. It fits normalization and the consequent LSE using only outer-training rows, then evaluates repeated copies of one chromosome at chunk sizes 1, 4, and 8. It reports zero test rows used and writes to a new `ga_fitness_consistency_probe_v2/` folder. Do not rerun the GA until this check confirms the updated fitness values are stable across chunk sizes.
