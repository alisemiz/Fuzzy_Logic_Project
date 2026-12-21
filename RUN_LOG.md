# Run log

## Environment

- Local environment: Windows, Python 3.13.5, CPU-only PyTorch (CUDA unavailable).
- TensorFlow and ImageNet weights were not installed or used locally.
- Results currently under `results/` are synthetic smoke-test outputs only.

## Completed local checks

- Command: `.\.venv\Scripts\python.exe -m pytest -q --basetemp .codex_tmp\pytest-sample-fix` — **24 passed in 16.58 s**, including image/label sample alignment and simulated extraction resume.
- Notebook validation: valid nbformat 4 JSON; all 12 Python code cells compile after excluding the Colab `%pip` magic. The Colab notebook itself was not executed in this environment.
- Python source compilation: `python -m compileall -q src` completed successfully.
- Stage 2 GA timing benchmark: 143 features, 3 rules, 2633 synthetic training rows; full population/operators and 3 iterations took 0.423 s. Linear projection to 1000 iterations is about 2.4 minutes at this row count; DB1-sized 3659 rows projects to about 3.3 minutes. These are CPU timing estimates, not measured full runs.
- Stage 3 smoke: one DB2-shaped synthetic dataset, 80 rows × 6 columns, seed 0. Stratified split was 56/24. Explicit smoke overrides were WOA population=4/iterations=2, ANFIS epochs=3, GA population=6/iterations=4. The final-code smoke completed in 6.43 s; resume behavior was also exercised successfully. Output metrics are synthetic and must not be interpreted as Kaggle results.
- Dataset-adapter tests use temporary synthetic image folders and a small CSV. They verify label mapping and that a count mismatch is recorded and stops processing.

## Not run

- Real Kaggle downloads, DB1/DB2 image-count confirmation, DenseNet-201 ImageNet inference, full WOA/ANFIS/GA runs, and Colab execution.
- The A1–A6 runner is implemented in `src/ablations.py`, and the Colab notebook includes an optional A1–A5 seed-0 cell. No real-data ablation has been run from this workspace. A6 requires a separately extracted Keras-preprocessed feature matrix.
- `sample_images.png` is absent from the synthetic smoke bundle because the smoke input consists of feature vectors, not raw images. The plotting function writes it when raw images are supplied.

No full-data result is described as validated. If dataset count checks fail in Colab, the experiment stops and records observed counts in `results/data_summary.json`.

## Ablation implementation follow-up

- Command: `\.venv\Scripts\python.exe -m pytest -q --basetemp .codex_tmp\pytest-ablations-final` — **27 passed in 12.36 s**. Includes synthetic A3 classifiers, an A3 end-to-end smoke, the ablation CSV schema, and preservation of ablation rows when main aggregates are exported.
- Notebook JSON parsed; all 12 code cells compiled after removing Colab-only `!`/`%` lines; `compileall` completed successfully.
- Follow-up for the A1 singular-matrix failure: consequent ridge LSE now assembles and solves its normal equations in float64, with augmented least-squares fallback. Full local suite: `\.venv\Scripts\python.exe -m pytest -q --basetemp .codex_tmp\pytest-lse-full` — **28 passed in 13.33 s**; source compilation succeeded. This fix has not yet been run on the user's real Colab arrays.

## User-reported Colab main-run diagnostics (not independently rerun here)

- The user reported that all 10 DB1/DB2 seed runs had 1000 GA cost entries and exactly one distinct cost value per curve.
- The user also reported identical ANFIS and ANFIS-GA parameters and test predictions for all ten dataset/seed runs. This means GA completed its configured iterations but did not find an accepted lower-cost chromosome in those runs; it is not evidence of an accuracy gain from GA.
- These are user-provided Colab outputs, not local reproductions. The ablations are intended to help investigate behavior without changing the test-set tuning policy.

## Paper-aligned rerun preparation (2026-11-10)

- Reviewed the user-provided full article PDF and the previous Colab notebook. The previous notebook imports methods from the Drive `src/` folder, so replacing the notebook alone would not update the algorithm.
- Added the paper-aligned mode to `src/woa.py`, `src/ga.py`, and `src/experiments.py`; the original GA mode remains available for reproducing legacy outputs. The paper-aligned notebook explicitly selects the new mode and writes to a separate output folder.
- Updated A2's main-initialization identifier to `A2-fcm-lse`, so its CSV label reflects the actual initialization.
- Added `notebooks/run_colab_paper_aligned.ipynb` with Drive/Kaggle setup, resumable main-run cells, separate A1–A6 cells, validation, and archive export. Added the corresponding assumptions document.
- Local verification command: `\.venv\Scripts\python.exe -m pytest -q --tb=short --basetemp=.codex_tmp\pytest-paper-aligned` — **32 passed in 19.37 s**. The first attempt without `--basetemp` could not create temp directories under the restricted Windows sandbox; rerunning with a workspace temp folder resolved that environment issue.
- Notebook verification: nbformat 4.5 JSON parsed; 21 Python cells passed AST syntax parsing after removing the Colab `%pip` magic. The Colab notebook was not executed here; no real Kaggle/ImageNet outcome is confirmed.
- Remaining real-data checks: DenseNet cache and label alignment, the full WOA/ANFIS/GA runs, all A1–A6 outputs, exact result counts, and final ZIP validation must be completed in Colab.

## GA flat-curve diagnostic tooling (2026-11-11)

- Added optional generation telemetry to `src/ga.py`. When disabled, it makes no additional random calls and does not change the GA search. Telemetry captures the FCM-LSE base cost, initial population cost, offspring and mutant improvements, and sampled population diversity.
- Added `src/diagnostics.py` and `notebooks/diagnose_ga_dynamics.ipynb`. The replay uses saved WOA feature indices, FCM premise values, and split indices, fits normalization and consequents on training rows only, and leaves the original result archive untouched.
- Added unit checks that telemetry preserves the GA result and that changing only held-out feature rows cannot affect the replay.
- Verification command: `\.venv\Scripts\python.exe -m pytest -q --tb=short --basetemp=.codex_tmp\pytest-ga-diagnostics` — **34 passed in 32.40 s**.
- The new diagnostic notebook was not executed against the user's Drive features. Real-data diagnosis remains pending until its two replay CSVs and summary JSON are returned.

## GA operator diagnostic follow-up (2026-11-12)

- Extended the optional GA telemetry to record roulette probability entropy/effective parent count, distinct sampled parents, crossover-child improvement relative to each paired best parent, mutation changes and improvement relative to each mutation's source parent, and single-point cut locations across ANFIS parameter blocks.
- These are observations only: the operators, paper-aligned settings, and random-number stream are unchanged. The existing result curves remain replayable exactly.
- Added `notebooks/diagnose_ga_operators.ipynb`, which writes a separate `ga_diagnostics_paper_aligned_v2/` directory and ZIP. It does not rerun DenseNet, WOA, the main experiment, or ablations.
- Verification: `.\.venv\Scripts\python.exe -m pytest -q --basetemp=.codex_tmp\pytest_diag_full` — **34 passed in 13.37 s**. The notebook JSON and all code-cell Python syntax were validated. The update ZIP passed its integrity check.
- Real-data operator telemetry has not yet been generated in this workspace because the submitted results ZIP contains saved model/split artifacts but not the Drive feature arrays. It remains pending execution of the v2 notebook in Colab.

## User-provided GA operator telemetry review (2026-11-12)

- Reviewed `ga_diagnostics_paper_aligned_v2.zip`: valid ZIP, two 1001-row CSVs, summary present. Both replays used CUDA, 1000 GA generations, and zero outer-test rows; each replay curve matches its saved curve exactly (`max_abs_difference=0`).
- DB2 seed 0: no accepted best improvements, no offspring better than their paired best parent, and no mutants better than their source parent. The mean best-mutant RMSE across generations was about 1609.56; initial and final best GA RMSE were 0.2939559221. Population snapshots from generation 10 onward contain one unique genome at 7-decimal precision.
- DB1 seed 0: one global-best improvement of about `2.98e-8` at generation 1; no mutant beat its source parent. An offspring beat its paired best parent in 723/1000 generations, but not the global best except that one negligible improvement. Population snapshots from generation 10 onward contain one unique genome at 7-decimal precision.
- Roulette selection was highly concentrated in generation 1 (effective parent count about 1.1), but near-uniform by generation 4 (effective count about 25); the remaining stagnation is not explained by sustained roulette concentration. Selected parent indices later still vary, while the population chromosomes themselves have collapsed.
- The model-forward FCM-LSE RMSE and GA's isolated batch-fitness evaluation differ by about `5.16e-6` (DB2) and `1.13e-6` (DB1). The DB1 global improvement is smaller than this discrepancy, so it is not evidence of a meaningful gain. A training-only repeated-chromosome/chunk-size probe is prepared in `notebooks/probe_ga_fitness_consistency.ipynb`; its Colab result is pending.
- Rechecked the official paper's GA prose: it says gene mutation uses uniform replacement and describes a very low probability (`p_m <= 0.05`). This conflicts with the project's fixed `mu=0.1` per-gene interpretation. No GA values were changed; the ambiguity is now documented in `ASSUMPTIONS.md`.
- Prepared `notebooks/probe_ga_fitness_consistency.ipynb` and `ga_fitness_consistency_probe.zip`. The notebook only repeats the FCM-LSE train chromosome through single and chunked fitness evaluation; it does not rerun GA. Notebook JSON/Python-cell syntax and ZIP integrity passed local checks. Real Colab probe output is pending.

## User-provided float32 fitness consistency probe (2026-11-12)

- Reviewed `ga_fitness_consistency_probe.zip`: valid archive, DB1/DB2 seed 0, CUDA, and zero outer-test rows used.
- DB2's 16 identical chromosomes all scored `0.2939514518` at chunk size 1, but all scored `0.2939559221` at chunk sizes 4 and 8 (range `4.47e-6`). DB1's 16 identical chromosomes had zero range at chunk sizes 1 and 4, but a `2.98e-8` range at chunk size 8. This confirms the fitness evaluator is sensitive to candidate batching in the real Colab GPU run. DB1's reported global-best GA improvement is the same size as that batch-dependent variation and should not be interpreted as an optimization gain.
- Changed `src/anfis.py::rmse_batch` to compute the fitness arithmetic in float64; GA settings and random-number generation are unchanged. Added a synthetic chunk-invariance unit test and updated the Colab consistency probe to v2.
- Local verification: `.\.venv\Scripts\python.exe -m pytest -q --basetemp=.codex_tmp\pytest_fp64_full` — **35 passed in 11.52 s**. The GPU/real-feature v2 probe has not yet been run, so actual Colab invariance and runtime remain unverified.
- User-provided Colab v2 then confirmed exact chunk invariance (range 0 at chunk sizes 1/4/8) for both datasets. However, double batch-fitness RMSE differs from the float32 model-forward RMSE by `1.1093e-4` (DB2) and `8.1274e-5` (DB1). Prepared `notebooks/probe_ga_forward_consistency.ipynb` to compare float32 forward, float64 forward, and batch-fitness paths using only the train split; GPU run remains pending before any GA rerun.
- User-provided Colab v3 confirmed that float64 `ANFIS.forward` and `rmse_batch` agree within `6.6e-15` (DB2) and `2.1e-15` (DB1); repeated identical chromosomes remain exactly equal across chunk sizes 1/4/8. No test data was used.
- Added `ANFIS.forward_double` and switched final experiment metrics/predictions and the GA starting-RMSE report to the same float64 calculation as GA fitness. Parameter storage and training remain float32, and GA settings are unchanged.
- Added `notebooks/rerun_seed0_float64.ipynb` and `float64_seed0_rerun_update_v3.zip`. The notebook writes to a new `results_paper_aligned_f64_seed0/` folder, reuses only matching WOA and hybrid caches when available, verifies the reused feature mask, and never copies the old GA checkpoint.
- Local verification: `.\.venv\Scripts\python.exe -m pytest -q --basetemp=.codex_tmp\pytest_f64_seed0` — **37 passed in 20.67 s**. The Colab notebook parsed as valid JSON and all Python cells passed AST syntax checks; the ZIP integrity check passed. The real-data float64 GA seed-0 reruns have not yet been executed.

## Colab dependency fix (2026-11-12)

- User reported `ModuleNotFoundError: No module named skfuzzy` in FCM initialization during the float64 seed-0 rerun. The source dependency was already declared in `requirements.txt`, but the dedicated rerun notebook lacked a setup cell.
- Added a Colab cell immediately after Drive mounting to install and verify `scikit-fuzzy>=0.5`; documented how to resume the failed DB2 seed-0 cell without restarting the runtime.
- Local notebook JSON and code-cell syntax checks plus the updated ZIP integrity check are recorded with the v4 handoff. The actual Colab retry has not yet been observed.

## User-provided float64 seed-0 GA operator diagnostic (2026-11-12)

- Reviewed `ga_diagnostics_f64_seed0.zip`; the archive passed ZIP integrity checks and contains 1001 diagnostic rows per dataset plus `summary.json`. Both replays use CUDA, 1000 generations, and zero outer-test rows.
- Replayed DB1 and DB2 GA convergence curves match the saved float64 curves exactly (maximum absolute difference 0). In both datasets, initial population best equals the FCM-LSE base and final best; accepted best-improvement generations = 0. No offspring generation or mutant generation produced an improvement under the recorded comparisons.
- At generation 1, roulette effective parent count is 1.0655 (DB2) and 1.1011 (DB1), with maximum probabilities 0.9929 and 0.9881. By the first recorded population snapshot at generation 10, each population has one unique genome. Mean changed genes per mutant are 57.88/578 (DB2) and 129.01/1290 (DB1), consistent with the configured per-gene `mu=0.1`; mutation executes but none of the mutants improves over its source parent.
- Corrected interpretation of the diagnostic summary: `total_crossover_events` double-counts block-boundary cuts because that field is a subset of the center/log-sigma/consequent cut categories. Raw category counts show 5000 actual crossover events for each dataset (5 pairs × 1000 generations), not 5013/5009. This telemetry accounting issue does not affect the GA run or saved curve.
- Expanded `ASSUMPTIONS.md` to state the exact roulette transform, initial perturbation, survivor policy, and unresolved mutation-rate conflict. No GA value or code behavior was changed from these observations.

## GA offspring-mutation revision (2026-11-13)

- Based on the paper flow and the user's approved interpretation, changed `paper_single_point` so `pm` selects `round(pm × number_of_crossover_offspring)` children without replacement; `mu` remains the per-gene uniform replacement probability. At the fixed full-run settings this means 7 of 10 crossover children are mutation candidates per generation. The selected child is mutated in place before survivor selection.
- Preserved the fixed GA values and elitist survivor rule. The legacy blend/Gaussian mode is unchanged. `ASSUMPTIONS.md` documents the table/prose mutation-rate conflict and the under-specified survivor rule.
- Added diagnostic fields for mutation target, number of mutated children, and candidate pool size. GA checkpoints now include an operator-revision suffix so old GA caches cannot be loaded as new results; unchanged WOA/hybrid caches remain reusable.
- Added `notebooks/diagnose_ga_offspring_mutation.ipynb` and `notebooks/run_colab_offspring_mutation.ipynb`. The full notebook writes to a new results directory and does not overwrite earlier results.
- Local synthetic verification: `.venv\Scripts\python.exe -m pytest -q --basetemp .codex_tmp\pytest` — **37 passed in 43.26 s**. The default pytest temp location was inaccessible in this restricted Windows session, so the successful run placed temporary files inside the workspace. Both new Colab notebooks also passed JSON and Python-cell syntax checks.
- Real Kaggle/ImageNet data and the revised full GA have **not** been run in Colab. New real-data results remain pending the user's Colab execution.

## User-provided offspring-mutation diagnostic (2026-11-13)

- Reviewed `ga_offspring_mutation_diagnostic_seed0.zip`: ZIP integrity passed; it contains four 1001-row training-only replays (main FCM-LSE and A2 random, DB1/DB2). Each reports revision `paper-single-point-offspring-mutation-v1`, `mutation_target=offspring`, 10 crossover children, 7 mutation targets, candidate pool size 35, and zero outer-test rows used for fitting. All four best-cost curves are non-increasing.
- Main FCM-LSE initialization: seed-0 best training RMSE remained at 0.2940572232 (DB2) and 0.2879044088 (DB1); no generation produced an offspring or mutation candidate beating the current global best. This is an observed training-only result, not a test-set conclusion.
- A2 random initialization: best training RMSE improved from 1591.0314556 to 791.0975472 (DB2) and from 2896.1558330 to 1728.62070598 (DB1). The final population snapshots contain one unique genome for both variants/datasets, so population collapse remains visible. These values are training fitness, not test metrics.
- Found and corrected a diagnostics-only accounting issue: the reported total crossover count added block-boundary cuts a second time even though they were already included in block totals. The archive's three disjoint block counts each sum to 5000 actual crossover events (5 pairs × 1000 generations); its `total_crossover_events` field was inflated. This did not affect GA or cost curves.
- Follow-up local synthetic verification after the diagnostics counter fix: `.venv\Scripts\python.exe -m pytest -q --basetemp .codex_tmp\pytest_ga_diagfix_20261113` — **37 passed in 23.80 s**. Both Colab notebooks passed JSON/Python-cell syntax checks, and the v2 update ZIP passed its integrity check. The full revised real-data experiment remains pending.
