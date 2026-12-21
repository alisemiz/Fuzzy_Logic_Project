# Float64 seed-0 rerun update

This update aligns GA fitness and final ANFIS/ANFIS-GA predictions on the same float64 forward arithmetic. Stored parameters and hybrid training remain float32. GA settings are unchanged. The rerun notebook installs and verifies the lightweight `scikit-fuzzy` dependency before calling FCM.

## Update the Drive project

Extract this ZIP. In `MyDrive/Fuzzy_Pro/`, replace these files with the packaged versions:

- `src/anfis.py`
- `src/experiments.py`
- `src/diagnostics.py`
- `ASSUMPTIONS.md`

Add `notebooks/rerun_seed0_float64.ipynb` under the Drive project's `notebooks/` folder.

## If the current Colab run says `No module named skfuzzy`

Run the notebook dependency cell (or enter `%pip install -q "scikit-fuzzy>=0.5"` in a new code cell), confirm the version prints, then rerun only the failed DB2 seed-0 cell. No runtime restart is normally needed. The failed attempt stops during FCM initialization; the notebook resumes from saved caches, and it does not modify the previous results folder.

## Run in Colab

Open the new notebook and run its cells from top to bottom. The new output goes to `results_paper_aligned_f64_seed0/`; the previous `results_paper_aligned/` directory is not changed. The notebook reuses the saved seed-0 WOA mask/curve and matching ANFIS training checkpoint when available. It does not reuse old GA caches. Run DB2 seed 0 first, then DB1 seed 0. Return `Fuzzy_Pro_results_paper_aligned_f64_seed0.zip` when the notebook's validation cell finishes.

The notebook does not run seeds 1–4 or ablations. Those should wait until the two seed-0 GA curves and metrics are reviewed.
