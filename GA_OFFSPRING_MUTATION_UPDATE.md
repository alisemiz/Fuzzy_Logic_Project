# GA offspring-mutation update

This update follows the agreed interpretation of the paper's GA flow. In `paper_single_point` mode, the unchanged settings produce 10 crossover offspring per generation. `pm=0.7` selects 7 of those children without replacement; each selected child's genes are independently replaced within their parameter bounds with probability `mu=0.1`. Mutation changes the offspring before survivor selection. The existing elitist selection rule and all GA numerical settings remain in place. The legacy blend/Gaussian mode is unchanged.

The paper does not define the `pm` to offspring-count mapping or the survivor policy, and its prose's typical per-gene rate (`<=0.05`) conflicts with Table 3's `mu=0.1`. These remain explicit implementation assumptions in `ASSUMPTIONS.md`.

## Colab steps

1. Keep the previous results folder and `features/` folder in `MyDrive/Fuzzy_Pro/`.
2. Extract this update bundle on your computer. Upload the included paths to Drive, replacing only these existing project files: `src/ga.py`, `src/diagnostics.py`, `src/experiments.py`, `ASSUMPTIONS.md`, and `README.md`. Also upload the two new notebooks under `notebooks/`.
3. Open `notebooks/diagnose_ga_offspring_mutation.ipynb` in Colab and run its cells in order. It replays the main and A2-random GA initializations on DB2/DB1 seed 0, with the full 1000 generations and no outer-test rows in fitting. It writes only a separate diagnostic ZIP. Send that ZIP back for review.
4. After reviewing the diagnostic output, open `notebooks/run_colab_offspring_mutation.ipynb` and run cells in order. It writes to `results_paper_aligned_offspring_mutation/`; previous results remain separate. The notebook reuses DenseNet features and copies only matching WOA/hybrid caches where available. The revised GA uses a versioned checkpoint name so old GA state is not resumed.
5. The full notebook retains the original population size, 1000 iterations, crossover/mutation settings, and all requested experiment stages. If Colab disconnects, reopen the same notebook and continue; its new results folder and revision check allow safe resume.

The local verification was synthetic only. No real-data outcome is claimed until the Colab diagnostic and full-run validation complete.
