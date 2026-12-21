# Float64 A1–A6 ablation continuation (fixed)

This notebook appends seed-0 ablation results to the existing five-seed float64 main output. It does not rerun the five main seeds, lower GA settings, or change the main metrics. It also preserves `metrics/metrics_all.csv` byte-for-byte.

The GA metadata stores `init` as a human-readable description. The notebook maps that description to the supported `run_ga` option `init="anfis"`: the model chromosome is seeded by the training-only FCM plus LSE procedure, and the GA population is initialized around that chromosome. A2's random-initialization arm explicitly overrides it to `random`.

## Drive setup

Replace the earlier `notebooks/complete_float64_ablations.ipynb` in `MyDrive/Fuzzy_Pro/notebooks/` with the notebook in this package. Keep `features/`, `results_paper_aligned/`, and `results_paper_aligned_f64_full/` in place. Do not replace the full output folder with a downloaded archive.

## Run in Colab

Open the notebook in Colab, select a GPU runtime, and run cells from top to bottom. Run A1, A2, A3, A4, A5, and A6 in their separate cells. If the runtime disconnects, reconnect, reopen the same notebook, and rerun from the beginning; cached computations are resumed and ablation rows are keyed to avoid duplicates.

The final cell verifies 40 unchanged main metric rows, 54 unique seed-0 ablation rows, and `figures/sample_images.png`, then downloads `Fuzzy_Pro_results_paper_aligned_f64_full_with_ablations.zip`.
