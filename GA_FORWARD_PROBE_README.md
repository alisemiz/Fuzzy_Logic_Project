# GA forward-path consistency probe

The v2 probe confirmed that the float64 `rmse_batch` score is identical across chunk sizes. It also showed a remaining difference between that score and the model's float32 forward pass. This notebook compares the same FCM+LSE model using float32 forward, float64 forward, and float64 batch fitness to isolate the cause.

## Colab steps

1. Keep all existing source files, result folders, and diagnostic ZIPs. The float64 `src/anfis.py` update should already be installed from the previous package.
2. Add `notebooks/probe_ga_forward_consistency.ipynb` from this package to `MyDrive/Fuzzy_Pro/notebooks/`.
3. Open the new notebook in Colab and run all cells from top to bottom.
4. Return the downloaded `ga_fitness_consistency_probe_v3.zip`.

The notebook reuses the saved seed-0 splits and FCM artifacts. It fits LSE only on outer-training rows, does not run GA, and does not read test rows for fitting or selection. It writes to a new `ga_fitness_consistency_probe_v3/` folder.
