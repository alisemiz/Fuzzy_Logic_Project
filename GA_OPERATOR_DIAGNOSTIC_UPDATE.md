# GA operator diagnostic update

This update adds training-only telemetry to the existing GA replay. It records roulette probability concentration, sampled parent diversity, crossover children relative to their paired parents, and mutation changes relative to the source parent. The telemetry does not change GA operators, settings, or random-number consumption.

## Colab steps

1. Keep the original `results_paper_aligned/`, feature cache, first `ga_diagnostics_paper_aligned/`, and all downloaded ZIPs. Do not delete them.
2. Extract this update ZIP on your computer. In Google Drive, open `MyDrive/Fuzzy_Pro/` and replace only `src/ga.py` and `src/diagnostics.py` with the two files from the ZIP. Add `notebooks/diagnose_ga_operators.ipynb` under the Drive project's `notebooks/` folder.
3. Open the new `diagnose_ga_operators.ipynb` in Colab. The code reloads the updated Python modules. Run every cell from top to bottom once. It will replay DB2 seed 0 and DB1 seed 0 with the original 1000-generation settings; it will not rerun DenseNet, WOA, the main experiment, or ablations.
4. The notebook creates a new `MyDrive/Fuzzy_Pro/ga_diagnostics_paper_aligned_v2/` folder and downloads `ga_diagnostics_paper_aligned_v2.zip`. This is separate from and does not overwrite the earlier results.
5. Send back the downloaded v2 ZIP so the selection and operator behavior can be interpreted from actual replay telemetry.

The replay is expected to take roughly tens of seconds on a similar Colab GPU to the previous diagnostics; runtime can vary with the Colab hardware and session load. No test-set values are read or used for fitting or selection.
