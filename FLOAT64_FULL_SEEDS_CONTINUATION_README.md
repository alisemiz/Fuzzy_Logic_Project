# Continue the float64 main experiment through all five seeds

This continuation keeps the completed seed-0 folder unchanged, copies its artifacts once into a new `results_paper_aligned_f64_full/` folder, and runs the same fixed main pipeline for seeds 0–4. It reuses seed-0 float64 GA cache and matching WOA/hybrid caches where available; it never copies old float32 GA caches. If non-GA caches are missing, the notebook computes those stages and saves them for resume.

## Drive setup

In `MyDrive/Fuzzy_Pro/`, replace the root `ASSUMPTIONS.md` with the packaged version. Add `notebooks/continue_float64_full_seeds.ipynb` under `notebooks/`. Keep `features/`, `results_paper_aligned/`, and `results_paper_aligned_f64_seed0/` in place. Do not delete or overwrite either prior result folder.

## Colab steps

Open the new notebook from Drive and run its cells top to bottom. It installs/verifies scikit-fuzzy, checks the seed-0 output and all fixed GA values, creates a separate full-run output folder, prepares only WOA/hybrid reusable caches, then runs seeds 0–4 for DB2 and DB1. The final cell validates 40 main metric rows and downloads `Fuzzy_Pro_results_paper_aligned_f64_full.zip`. Ablations are still a separate follow-up.
