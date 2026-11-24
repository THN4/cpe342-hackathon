# All five tasks

## Optuna validation — 23 November 2026

Use the tabular script to tune on the provided `train.csv` for Task 1, 2 or 3.
It keeps a reserved Train split out of the search and returns a run report
under `notebooks/ALL/runs/`. Specify `--data-dir` for a dataset outside the repo.

```powershell
.\.venv\Scripts\python.exe -m pip install -r notebooks/ALL/requirements-optuna.txt
.\.venv\Scripts\python.exe notebooks/ALL/optuna_tabular.py task1 --trials 16
.\.venv\Scripts\python.exe notebooks/ALL/optuna_tabular.py task2 --trials 16 --data-dir "<Task 2 folder>"
.\.venv\Scripts\python.exe notebooks/ALL/optuna_tabular.py task3 --trials 14
```

Task 4 uses [its own script](../task4/optuna_task4.py) and reads either Train
OOF artifacts or the labeled half of the official image archive. Task 5 has no
labeled validation set in the dataset recorded by the team. The current
notebooks require an explicit organizer exception before fitting on its Test
file. Read the [competition rules](https://www.kaggle.com/competitions/player-intelligence-system-cpe-342-ml/rules)
before enabling that mode.

The working metrics are Macro F2, Macro F1, NMAE, Macro F1 and Macro F3,
respectively, as recorded in [ALL_Kaggle.ipynb](ALL_Kaggle.ipynb). The current
competition pages required access unavailable from the local agent, so compare
this record with the organizer's current Evaluation and Rules pages.
The previous team predictions remain recoverable at commit `69bab76`.

The reviewed CSV changes are Task 1's Macro F2 cutoff and Task 3's validated
quantile blend. The production exports are documented in the
[Task 1 README](../task1/README.md) and [Task 3 README](../task3/README.md).
The studies leave the Task 2, 4 and 5 CSVs at their prior versions.

## Existing all-task notebook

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
