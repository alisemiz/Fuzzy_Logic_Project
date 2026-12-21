# A2-random GA training diagnostic

This Colab notebook runs only the A2-random GA diagnostic on DB2 and DB1, seed 0, with the saved GA parameters (`nPop=25`, `maxit=1000`, `pc=0.4`, `pm=0.7`, `mu=0.1`, `beta=8`, `gamma=0.7`). It uses the saved WOA feature indices, FCM premise parameters, and split artifacts. The diagnostic optimizer receives training rows only. It does not update the main metrics or ablation CSV.

## Before running

- Keep the existing Drive project and the `features/` and `results_paper_aligned_f64_full/` folders in place.
- Upload `notebooks/diagnose_a2_random_ga.ipynb` to `MyDrive/Fuzzy_Pro/notebooks/` and open it in Colab.
- Select a GPU runtime. Kaggle credentials and DenseNet downloads are not needed.

Run the cells from top to bottom. The notebook downloads a separate `ga_diagnostics_A2_random_seed0.zip`. Upload that ZIP here for interpretation. No project result folder is overwritten.
