# Float64 seed-0 GA operator diagnostic

This notebook examines why the saved float64 GA cost curves are flat. It replays DB2 seed 0 and DB1 seed 0 using the saved feature masks, FCM premises, and split artifacts. It uses only outer-training samples for normalization, LSE initialization, fitness, and diagnostics. It checks that each replay curve matches the curve in `results_paper_aligned_f64_seed0/`.

## Install in the Drive project

Copy the packaged `src/anfis.py`, `src/ga.py`, and `src/diagnostics.py` into the same locations under `MyDrive/Fuzzy_Pro/`, replacing those files. Add `notebooks/diagnose_ga_operators_f64_seed0.ipynb` under the Drive project `notebooks/` folder.

## Run

Open that notebook in Colab and run all cells from top to bottom. It reads `results_paper_aligned_f64_seed0/` and writes diagnostic artifacts only to `ga_diagnostics_f64_seed0/`; it does not rerun DenseNet, WOA, the main metrics, or ablations. At the end, download and return `ga_diagnostics_f64_seed0.zip`. The GA settings and RNG seed remain unchanged.
