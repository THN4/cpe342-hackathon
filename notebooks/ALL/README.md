# All five tasks

Open `all_tasks.ipynb` with the repository's `.venv-task4` Python kernel and run the cells in order. Alternatively, run from the repository root:

```powershell
.venv-task4\Scripts\python.exe -u notebooks\ALL\run_experiments.py
```

The notebook contains the same workflow as `all_pipeline.py`. It reads helper definitions from the original task notebooks without modifying them. Rebuild the notebook after changing the implementation with `python notebooks/ALL/build_notebook.py`.

Code and experiment artifacts stay in `notebooks/ALL`. The final CSV goes to:

```text
submissions/predictions/submissionYYYYMMDD_HHMMSS_UTC+7.csv
```

The filename uses the actual time in UTC+7, regardless of the computer's timezone. Existing prediction files are preserved. If two exports occur in the same second, the second export stops instead of overwriting the first.

The default run reuses Tasks 1, 4 and 5, tests Train-only candidates for Tasks 2 and 3, and keeps the reference model if candidates fail the validation criteria. Validation reports and the final source/output hashes are in `runs/validation_first_v1`. A validation improvement does not guarantee a Kaggle improvement.

Change `CONFIG['modes']` in the notebook to enable Task 1 training or the Task 4 B0 + ConvNeXt ensemble. The latter requires a GPU. Task 5 unsupervised fitting is conditional on the previously confirmed TA exception; it is not permitted for the other tasks.

To export again without training, set every mode to `reuse` and set `CONFIG['prediction_overrides']` to the five generated `runs/validation_first_v1/taskN/taskN.csv` files. Each export still validates all IDs and prediction values against the official template.

Verification:

```powershell
.venv-task4\Scripts\python.exe notebooks\ALL\test_all_pipeline.py
```
