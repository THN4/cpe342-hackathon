"""Apply the official Task 4 test CSV and realign cached predictions by image filename.

Examples (from the repository root):
    python scripts/update_task4_test.py --download
    python scripts/update_task4_test.py --archive path/to/task4_images.zip

Cached predictions are reused only after checking that the archive's test images
match the local images byte-for-byte (size and ZIP CRC). Models are never retrained.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile
import zlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/task4/data/raw'
OUTPUT = ROOT / 'data/task4/outputs'
TEAM = ROOT / 'submissions/predictions/task4.csv'
CLASS_MAPPING = {'7-11k': 0, 'fiven': 1, 'freefried': 2, 'pube': 3, 'roblock': 4}
DRIVE_FILE_ID = '1C8csylbBo3Oab24ODGKPVom3_SDUJ_Qw'


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def image_names(frame: pd.DataFrame) -> pd.Series:
    """Read image identity independently from submission IDs."""
    if 'file_name' in frame:
        names = frame['file_name'].astype('string')
    else:
        names = frame['id'].astype('string') + '.jpg'
    if names.isna().any() or not names.is_unique:
        raise ValueError('Image filenames must be non-empty and unique.')
    for name in names:
        relative = PurePosixPath(name.replace('\\', '/'))
        if len(relative.parts) != 1 or relative.is_absolute() or ':' in name or name in {'.', '..'}:
            raise ValueError('Expected plain image filenames in test.csv.')
    return names


def apply_archive(archive: Path) -> dict:
    old_bytes = (RAW / 'test.csv').read_bytes()
    old = pd.read_csv(io.BytesIO(old_bytes), dtype={'id': str})
    old_names = image_names(old)
    template = pd.read_csv(ROOT / 'submissions/sample_submission.csv', dtype={'id': str})
    training_hash = sha256((RAW / 'train.csv').read_bytes())
    with zipfile.ZipFile(archive) as zipped:
        candidates = [m for m in zipped.infolist() if PurePosixPath(m.filename).name == 'test.csv'
                      and not m.filename.startswith('__MACOSX/')]
        if len(candidates) != 1:
            raise ValueError('Archive must have exactly one official test.csv.')
        new_bytes = zipped.read(candidates[0])
        new = pd.read_csv(io.BytesIO(new_bytes), dtype={'id': str})
        if not {'id', 'file_name'} <= set(new.columns):
            raise ValueError('Updated test.csv must include official id and file_name columns.')
        new_names = image_names(new)
        if new.id.isna().any() or not new.id.is_unique or set(new.id) != set(template.id):
            raise ValueError('Updated test IDs must match the submission template exactly.')
        if len(new) != len(old) or set(new_names) != set(old_names):
            raise ValueError('Test image set changed; fresh inference is required instead of cached reindexing.')
        if 'label' in new and new.label.notna().any():
            raise ValueError('Unexpected populated test labels; do not use them.')
        members = {}
        for member in zipped.infolist():
            parts = PurePosixPath(member.filename).parts
            if not member.is_dir() and not member.filename.startswith('__MACOSX/') and len(parts) >= 2 and parts[-2] == 'test':
                if parts[-1] in members:
                    raise ValueError('Duplicate test image member in archive.')
                members[parts[-1]] = member
        if set(members) != set(new_names):
            raise ValueError('Archive test images do not match the updated CSV.')

        def unchanged(name):
            data = (RAW / 'test' / name).read_bytes()
            member = members[name]
            return len(data) == member.file_size and zlib.crc32(data) == member.CRC

        with ThreadPoolExecutor(max_workers=12) as pool:
            if not all(pool.map(unchanged, new_names)):
                raise ValueError('Test image bytes changed; fresh inference is required.')

    cached = pd.read_csv(OUTPUT / 'task4_predictions.csv', dtype={'id': str})
    metadata = json.loads((OUTPUT / 'run_metadata.json').read_text(encoding='utf-8'))
    if metadata.get('label_mapping') != CLASS_MAPPING:
        raise ValueError('Cached predictions must use the datacard class mapping.')
    if not cached.id.is_unique or set(cached.id) != set(old.id):
        raise ValueError('Cached predictions do not match the prior test CSV IDs.')
    if not cached.task4.isin(range(5)).all():
        raise ValueError('Cached class predictions must be integers 0–4.')
    old_by_id = pd.Series(old_names.to_numpy(), index=old.id)
    cached_names = cached.id.map(old_by_id)
    by_filename = pd.Series(cached.task4.to_numpy(), index=cached_names)
    predictions = pd.DataFrame({'id': new.id, 'task4': new_names.map(by_filename).astype(int)})
    team = template[['id']].merge(predictions, on='id', how='left', validate='one_to_one', sort=False)
    if team.task4.isna().any() or not team.id.equals(template.id):
        raise ValueError('Invalid team submission alignment.')
    probabilities = None
    probability_path = OUTPUT / 'test_probabilities.npy'
    if probability_path.exists():
        probabilities = np.load(probability_path, allow_pickle=False)
        if probabilities.shape != (len(cached), 5) or not np.isfinite(probabilities).all():
            raise ValueError('Invalid cached probability array.')
        if not np.array_equal(probabilities.argmax(axis=1), cached.task4):
            raise ValueError('Cached probabilities and class predictions disagree.')
        indexes = pd.Series(np.arange(len(cached)), index=cached_names)
        probabilities = probabilities[new_names.map(indexes).to_numpy()]
        if not np.array_equal(probabilities.argmax(axis=1), predictions.task4):
            raise AssertionError('Probability/class reindexing mismatch.')
    preview = template.copy(deep=True)
    preview['task4'] = preview.id.map(team.set_index('id').task4).astype(int)
    assert preview.drop(columns='task4').equals(template.drop(columns='task4'))
    prior_team = pd.read_csv(TEAM, dtype={'id': str}) if TEAM.exists() else None
    changed_answers = None
    if prior_team is not None and set(prior_team.id) == set(team.id):
        changed_answers = int((team.task4 != team.id.map(prior_team.set_index('id').task4)).sum())

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    raw_backup = RAW / 'releases' / stamp / 'prior'
    result_backup = OUTPUT / 'test_updates' / stamp / 'prior'
    raw_backup.mkdir(parents=True, exist_ok=False)
    result_backup.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(RAW / 'test.csv', raw_backup / 'test.csv')
    targets = ['task4_predictions.csv', 'test_probabilities.npy', 'submission_id_mapping.csv',
               'submission_task4.csv', 'run_metadata.json', 'test_data_update.json',
               'prediction_export_metadata.json']
    for name in targets:
        if (OUTPUT / name).is_file():
            shutil.copyfile(OUTPUT / name, result_backup / name)
    if TEAM.exists():
        shutil.copyfile(TEAM, result_backup / 'team_task4.csv')

    report = dict(updated_at_utc=stamp, source='official Task 4 README Google Drive archive',
        source_file_id=DRIVE_FILE_ID, old_test_sha256=sha256(old_bytes), new_test_sha256=sha256(new_bytes),
        rows=len(new), old_columns=list(old.columns), new_columns=list(new.columns),
        image_set_unchanged=True, verified_test_images=len(new), id_mapping='official id + file_name; join by image filename',
        training_csv_sha256=training_hash, retrained=False, inferred_again=False,
        changed_submission_answers=changed_answers,
        raw_backup=str(raw_backup.relative_to(ROOT)), results_backup=str(result_backup.relative_to(ROOT)))
    metadata.update(test_csv_sha256=report['new_test_sha256'], positional_submission=False,
                    test_rows=len(new), test_id_mapping='official id + file_name',
                    test_predictions_reindexed_from_cached_images=True)
    # All validation finishes before updating active data or predictions.
    (RAW / 'test.csv').write_bytes(new_bytes)
    predictions.to_csv(OUTPUT / 'task4_predictions.csv', index=False)
    team.to_csv(TEAM, index=False)
    if probabilities is not None:
        np.save(probability_path, probabilities)
    pd.DataFrame({'image_id': new_names.map(lambda name: Path(name).stem),
                  'file_name': new_names, 'submission_id': new.id}).to_csv(OUTPUT / 'submission_id_mapping.csv', index=False)
    preview.to_csv(OUTPUT / 'submission_task4.csv', index=False)
    (OUTPUT / 'run_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    (OUTPUT / 'test_data_update.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    export_metadata = dict(source='cached per-image predictions from the prior active test.csv',
        source_predictions=str((result_backup / 'task4_predictions.csv').relative_to(ROOT)),
        label_mapping=CLASS_MAPPING, rows=len(team), id_alignment='official id + file_name',
        test_csv_sha256=report['new_test_sha256'], retrained=False, inferred_again=False)
    (OUTPUT / 'prediction_export_metadata.json').write_text(json.dumps(export_metadata, indent=2)+'\n', encoding='utf-8')
    assert (RAW / 'test.csv').read_bytes() == new_bytes
    assert sha256((RAW / 'train.csv').read_bytes()) == training_hash
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--archive', type=Path)
    source.add_argument('--download', action='store_true')
    args = parser.parse_args()
    archive = args.archive
    if args.download:
        import gdown
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        archive = RAW / 'releases' / stamp / 'task4_images.zip'
        archive.parent.mkdir(parents=True, exist_ok=False)
        if not gdown.download(id=DRIVE_FILE_ID, output=str(archive), quiet=False):
            raise RuntimeError('Official image archive download failed.')
    print(json.dumps(apply_archive(archive), indent=2))


if __name__ == '__main__':
    main()
