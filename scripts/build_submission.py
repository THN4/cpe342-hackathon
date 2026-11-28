"""Validate per-task predictions and assemble the Kaggle submission CSV."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import math
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "submissions" / "sample_submission.csv"
PREDICTIONS = ROOT / "submissions" / "predictions"
OUTPUT = ROOT / "submissions" / "output" / "submission.csv"
HISTORY = ROOT / "submissions" / "output" / "history"
TASKS = ("task1", "task2", "task3", "task4", "task5")
DEFAULTS = {"task1": "0", "task2": "0", "task3": "0.0", "task4": "0", "task5": "0"}
ALLOWED = {
    "task1": {"0", "1"},
    "task2": {"0", "1", "2", "3"},
    "task4": {"0", "1", "2", "3", "4"},
    "task5": {"0", "1"},
}


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"{path.relative_to(ROOT)} is empty or has no header")
        rows = list(reader)
        if any(None in row for row in rows):
            raise ValueError(f"{path.relative_to(ROOT)} contains rows with extra columns")
        return reader.fieldnames, rows


def next_history_path() -> Path:
    """Choose a unique UTC timestamped path for this generated version."""
    HISTORY.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")
    candidate = HISTORY / f"submission_{stamp}.csv"
    suffix = 1
    while candidate.exists():
        candidate = HISTORY / f"submission_{stamp}_{suffix:02d}.csv"
        suffix += 1
    return candidate


def build(*, if_complete: bool = False, fill_missing: bool = False) -> bool:
    missing = [task for task in TASKS if not (PREDICTIONS / f"{task}.csv").is_file()]
    if missing and if_complete and not fill_missing:
        print(f"Predictions not merged yet; waiting for: {', '.join(missing)}")
        if "GITHUB_OUTPUT" in os.environ:
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
                output.write("complete=false\n")
        return False
    if missing and not fill_missing:
        raise ValueError(f"Missing prediction files: {', '.join(missing)}")

    fields, template_rows = read_csv(TEMPLATE)
    expected_fields = ["id", *TASKS]
    if fields != expected_fields:
        raise ValueError(f"Template columns must be {expected_fields}, got {fields}")
    ids = [row["id"] for row in template_rows]
    if not ids or any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Template IDs must be non-empty and unique")
    expected_ids = set(ids)

    predictions: dict[str, dict[str, str]] = {}
    filled: dict[str, int] = {}
    for task in TASKS:
        path = PREDICTIONS / f"{task}.csv"
        if not path.is_file():
            predictions[task] = {row_id: DEFAULTS[task] for row_id in ids}
            filled[task] = len(ids)
            continue
        task_fields, rows = read_csv(path)
        if task_fields != ["id", task]:
            raise ValueError(f"{path.relative_to(ROOT)} columns must be ['id', '{task}']")
        by_id: dict[str, str] = {}
        for row in rows:
            row_id, value = row["id"].strip(), row[task].strip()
            if not row_id or row_id in by_id:
                raise ValueError(f"{path.relative_to(ROOT)} has an empty or duplicate ID: {row_id!r}")
            if not value:
                raise ValueError(f"{path.relative_to(ROOT)} has an empty prediction for {row_id}")
            if task in ALLOWED and value not in ALLOWED[task]:
                raise ValueError(f"{task} prediction for {row_id} must be one of {sorted(ALLOWED[task])}, got {value!r}")
            if task == "task3":
                try:
                    number = float(value)
                except ValueError as error:
                    raise ValueError(f"{task} prediction for {row_id} is not numeric: {value!r}") from error
                if not math.isfinite(number) or number < 0:
                    raise ValueError(f"{task} prediction for {row_id} must be finite and non-negative")
            by_id[row_id] = value

        missing_ids = expected_ids - by_id.keys()
        extra_ids = by_id.keys() - expected_ids
        if extra_ids or (missing_ids and not fill_missing):
            raise ValueError(
                f"{path.relative_to(ROOT)} ID mismatch: {len(missing_ids)} missing, {len(extra_ids)} unexpected"
            )
        if missing_ids:
            for row_id in missing_ids:
                by_id[row_id] = DEFAULTS[task]
            filled[task] = len(missing_ids)
        predictions[task] = by_id

    history_path = next_history_path()
    with history_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=expected_fields, lineterminator="\n")
        writer.writeheader()
        for row_id in ids:
            writer.writerow({"id": row_id, **{task: predictions[task][row_id] for task in TASKS}})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(history_path, OUTPUT)
    print(f"Saved version: {history_path.relative_to(ROOT)}")
    print(f"Updated latest: {OUTPUT.relative_to(ROOT)} with {len(ids)} rows")
    if filled:
        print("Filled missing predictions with baseline defaults:")
        for task, count in filled.items():
            print(f"  {task}: {count} rows -> {DEFAULTS[task]}")
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            output.write("complete=true\n")
            output.write(f"submission_path={OUTPUT.relative_to(ROOT).as_posix()}\n")
            output.write(f"history_path={history_path.relative_to(ROOT).as_posix()}\n")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--if-complete",
        action="store_true",
        help="exit successfully without building while one or more Task files are not merged yet",
    )
    parser.add_argument(
        "--fill-missing",
        action="store_true",
        help="fill absent task files or IDs with simple defaults so a complete CSV can be submitted",
    )
    args = parser.parse_args()
    try:
        complete = build(if_complete=args.if_complete, fill_missing=args.fill_missing)
    except (OSError, ValueError) as error:
        print(f"Submission error: {error}", file=sys.stderr)
        return 1
    return 0 if complete or args.if_complete or args.fill_missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
