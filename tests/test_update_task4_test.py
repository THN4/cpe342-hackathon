import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('task4_update', ROOT / 'scripts/update_task4_test.py')
update = importlib.util.module_from_spec(spec)
spec.loader.exec_module(update)


class TestTask4DataUpdate(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / 'data/task4/data/raw'
        self.output = self.root / 'data/task4/outputs'
        self.team = self.root / 'submissions/predictions/task4.csv'
        for directory in [self.raw / 'test', self.output, self.team.parent]:
            directory.mkdir(parents=True, exist_ok=True)
        for key, value in [('ROOT', self.root), ('RAW', self.raw), ('OUTPUT', self.output), ('TEAM', self.team)]:
            mock = patch.object(update, key, value)
            mock.start()
            self.addCleanup(mock.stop)
        pd.DataFrame({'id': ['a', 'b', 'c'], 'class': [None]*3}).to_csv(self.raw / 'test.csv', index=False)
        self.old_bytes = (self.raw / 'test.csv').read_bytes()
        (self.raw / 'train.csv').write_text('id,class\ntrain1,pube\n', encoding='utf-8')
        for name in ['a.jpg', 'b.jpg', 'c.jpg']:
            (self.raw / 'test' / name).write_bytes(name.encode())
        pd.DataFrame({'id': ['a', 'b', 'c'], 'task4': [0, 1, 2]}).to_csv(self.output / 'task4_predictions.csv', index=False)
        np.save(self.output / 'test_probabilities.npy', np.eye(5)[:3])
        (self.output / 'run_metadata.json').write_text(json.dumps({'label_mapping': update.CLASS_MAPPING}), encoding='utf-8')
        template = pd.DataFrame({'id': ['ANS1', 'ANS2', 'ANS3'], **{f'task{i}': [0, 0, 0] for i in range(1, 6)}})
        template.to_csv(self.root / 'submissions/sample_submission.csv', index=False)
        pd.DataFrame({'id': template.id, 'task4': [0, 1, 2]}).to_csv(self.team, index=False)
        self.new = pd.DataFrame({'id': ['ANS3', 'ANS1', 'ANS2'],
                                 'file_name': ['c.jpg', 'b.jpg', 'a.jpg'], 'label': [None]*3})

    def archive(self, *, changed_image=False, frame=None):
        path = self.root / 'release.zip'
        with zipfile.ZipFile(path, 'w') as zipped:
            zipped.writestr('test.csv', (self.new if frame is None else frame).to_csv(index=False))
            for name in ['a.jpg', 'b.jpg', 'c.jpg']:
                zipped.writestr('test/' + name, b'changed' if changed_image and name == 'a.jpg' else name.encode())
        return path

    def test_reindexes_by_filename_and_exports_in_template_order(self):
        train_bytes = (self.raw / 'train.csv').read_bytes()
        report = update.apply_archive(self.archive())
        team = pd.read_csv(self.team)
        self.assertEqual(team.id.tolist(), ['ANS1', 'ANS2', 'ANS3'])
        self.assertEqual(team.task4.tolist(), [1, 0, 2])
        self.assertEqual(pd.read_csv(self.output / 'task4_predictions.csv').task4.tolist(), [2, 1, 0])
        self.assertEqual(np.load(self.output / 'test_probabilities.npy').argmax(axis=1).tolist(), [2, 1, 0])
        self.assertEqual((self.root / report['raw_backup'] / 'test.csv').read_bytes(), self.old_bytes)
        self.assertEqual((self.raw / 'train.csv').read_bytes(), train_bytes)
        self.assertEqual(report['changed_submission_answers'], 2)
        preview = pd.read_csv(self.output / 'submission_task4.csv')
        self.assertTrue((preview[['task1', 'task2', 'task3', 'task5']] == 0).all().all())
        # The next update starts from official IDs rather than old image IDs.
        self.assertEqual(update.apply_archive(self.archive())['changed_submission_answers'], 0)

    def test_changed_image_rejected_without_modifying_active_files(self):
        original_team = self.team.read_bytes()
        with self.assertRaisesRegex(ValueError, 'image bytes changed'):
            update.apply_archive(self.archive(changed_image=True))
        self.assertEqual((self.raw / 'test.csv').read_bytes(), self.old_bytes)
        self.assertEqual(self.team.read_bytes(), original_team)

    def test_populated_test_labels_rejected(self):
        frame = self.new.copy()
        frame['label'] = [1, 2, 3]
        with self.assertRaisesRegex(ValueError, 'populated test labels'):
            update.apply_archive(self.archive(frame=frame))
        self.assertEqual((self.raw / 'test.csv').read_bytes(), self.old_bytes)

    def test_duplicate_submission_ids_rejected(self):
        frame = self.new.copy()
        frame['id'] = ['ANS1', 'ANS1', 'ANS3']
        with self.assertRaisesRegex(ValueError, 'submission template'):
            update.apply_archive(self.archive(frame=frame))

    def test_probabilities_must_agree_with_cached_classes(self):
        np.save(self.output / 'test_probabilities.npy', np.ones((3, 5)))
        with self.assertRaisesRegex(ValueError, 'probabilities and class predictions disagree'):
            update.apply_archive(self.archive())
        self.assertEqual((self.raw / 'test.csv').read_bytes(), self.old_bytes)


class TestTask4NotebookSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads((ROOT / 'notebooks/task4/task4_game_title_detection.ipynb').read_text(encoding='utf-8'))
        cls.cells = {c.get('id'): ''.join(c.get('source', [])) for c in notebook['cells']}

    def test_train_and_test_image_columns_are_resolved_independently(self):
        tree = ast.parse(self.cells['task4-05'])
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {'choose_column', 'normalize_image_filenames'}]
        scope = dict(pd=pd, ID_COLUMN='id')
        exec(compile(ast.Module(body=functions, type_ignores=[]), '<notebook-schema>', 'exec'), scope)
        train = pd.DataFrame({'id': ['image1'], 'class': ['pube']})
        test = pd.DataFrame({'id': ['ANS00001'], 'file_name': ['actual_screenshot.jpg'], 'label': [None]})
        scope['normalize_image_filenames'](train)
        scope['normalize_image_filenames'](test)
        self.assertEqual(train['_image_filename'].tolist(), ['image1.jpg'])
        self.assertEqual(test['_image_filename'].tolist(), ['actual_screenshot.jpg'])

    def test_export_matches_official_id_even_when_predictions_are_shuffled(self):
        tree = ast.parse(self.cells['task4-11'])
        helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'make_submission')
        scope = dict(pd=pd, ID_COLUMN='id', CLASSES=list(range(5)))
        exec(compile(ast.Module(body=[helper], type_ignores=[]), '<notebook-export>', 'exec'), scope)
        template = pd.DataFrame({'id': ['ANS1', 'ANS2'], 'task1': [1, 0], 'task4': [0, 0]})
        predictions = pd.DataFrame({'id': ['ANS2', 'ANS1'], 'task4': [4, 2]})
        result = scope['make_submission'](template, predictions)
        self.assertEqual(result.task4.tolist(), [2, 4])
        self.assertEqual(result.task1.tolist(), [1, 0])

    def test_old_test_csv_is_rejected_before_inference(self):
        tree = ast.parse(self.cells['task4-04'])
        guard = next(n for n in tree.body if isinstance(n, ast.If) and 'Old Task 4 test.csv detected' in ast.unparse(n))
        with self.assertRaisesRegex(ValueError, 'Old Task 4 test.csv'):
            exec(compile(ast.Module(body=[guard], type_ignores=[]), '<test-schema-guard>', 'exec'),
                 dict(test_df=pd.DataFrame({'id': ['old_image'], 'class': [None]})))


if __name__ == '__main__':
    unittest.main()
