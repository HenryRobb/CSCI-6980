import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hockey_config import ProjectConfig
from scripts.download_models import download, verify
from scripts.prepare_vip import prepare
from scripts.verify_repository import check_inventory, paired_names, validate_label


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.payload = b'known checkpoint fixture'
        self.asset = dict(release_file='v2_best.pt', destination='weights/best.pt',
                          url='https://example.invalid/model', size_bytes=len(self.payload),
                          sha256=hashlib.sha256(self.payload).hexdigest())

    def opener(self, url, timeout):
        return contextlib.closing(io.BytesIO(self.payload))

    def test_download_then_skip_network_for_verified_file(self):
        download(self.asset, self.root, opener=self.opener)
        target = self.root / self.asset['destination']
        self.assertTrue(verify(target, self.asset))
        def unavailable(*args, **kwargs):
            self.fail('A verified file should not use the network')
        download(self.asset, self.root, opener=unavailable)

    def test_corrupt_response_keeps_existing_file_and_removes_temporary_file(self):
        target = self.root / self.asset['destination']
        target.parent.mkdir()
        target.write_bytes(b'preserve this original')
        def corrupt(*args, **kwargs):
            return contextlib.closing(io.BytesIO(b'corrupt'))
        with self.assertRaises(ValueError):
            download(self.asset, self.root, force=True, opener=corrupt)
        self.assertEqual(target.read_bytes(), b'preserve this original')
        self.assertEqual(list(target.parent.glob('*.part')), [])

    def test_invalid_existing_file_requires_explicit_force(self):
        target = self.root / self.asset['destination']
        target.parent.mkdir()
        target.write_bytes(b'incomplete')
        with self.assertRaises(ValueError):
            download(self.asset, self.root, opener=self.opener)
        download(self.asset, self.root, force=True, opener=self.opener)
        self.assertTrue(verify(target, self.asset))

    def test_oversized_or_interrupted_download_is_never_published(self):
        def oversized(*args, **kwargs):
            return contextlib.closing(io.BytesIO(self.payload + b'extra'))
        with self.assertRaises(ValueError):
            download(self.asset, self.root, opener=oversized)
        def broken(*args, **kwargs):
            raise OSError('connection failed')
        with self.assertRaises(OSError):
            download(self.asset, self.root, opener=broken)
        self.assertFalse((self.root / self.asset['destination']).exists())
        self.assertEqual(list(self.root.rglob('*.part')), [])


class IntegrityTests(unittest.TestCase):
    def test_missing_orphan_and_duplicate_stems_are_detected(self):
        paths = ['images/a.jpg', 'images/a.png', 'images/b.jpg', 'labels/a.txt', 'labels/c.txt']
        _, _, errors = paired_names(paths, 'images', 'labels')
        self.assertTrue(any('Duplicate' in e for e in errors))
        self.assertTrue(any('missing' in e for e in errors))
        self.assertTrue(any('orphan' in e for e in errors))

    def test_invalid_classes_nan_and_zero_boxes_fail_but_empty_labels_are_valid(self):
        self.assertEqual(validate_label('', 'empty.txt'), [])
        self.assertEqual(validate_label('4 .5 .5 .1 .2', 'valid.txt'), [])
        for text in ['7 .5 .5 .1 .2', '4 nan .5 .1 .2', '4 .5 .5 0 .2', '4 .5 .5 .1']:
            self.assertTrue(validate_label(text, 'bad.txt'))

    def test_train_val_overlap_fails(self):
        paths = ['SHL/frames/a.jpg', 'SHL/annotations/a.txt']
        for split in ['train', 'val']:
            paths += [f'YOLO_HOCKEY_DATASET/images/{split}/a.jpg',
                      f'YOLO_HOCKEY_DATASET/labels/{split}/a.txt']
        _, errors = check_inventory(paths)
        self.assertTrue(any('leakage' in e for e in errors))


class ConfigurationTests(unittest.TestCase):
    def test_external_data_root_spaced_paths_and_unique_runs(self):
        with tempfile.TemporaryDirectory(prefix='hockey paths ') as tmp:
            root = Path(tmp).resolve()
            env = {'HOCKEY_PROJECT_ROOT': str(root), 'HOCKEY_DATA_ROOT': str(root / 'inputs'),
                   'HOCKEY_OUTPUT_ROOT': str(root / 'outputs')}
            with patch.dict(os.environ, env, clear=True):
                first, second = ProjectConfig('tracking'), ProjectConfig('tracking')
                self.assertNotEqual(first.run_dir, second.run_dir)
                self.assertEqual(first.source('videos/a.mov'), root / 'inputs/videos/a.mov')
                dest = first.output_dir('videos')
                self.assertTrue(dest.is_dir())
                for split in ['train', 'val']:
                    (first.source('YOLO_HOCKEY_DATASET/images') / split).mkdir(parents=True)
                yaml_path = Path(first.dataset_yaml())
                self.assertEqual(json.loads(yaml_path.read_text().splitlines()[0][6:]),
                                 str(first.source('YOLO_HOCKEY_DATASET')))
                self.assertFalse(first.source('YOLO_HOCKEY_DATASET/hockey_data.yaml').exists())

    def test_archived_directory_cannot_be_output_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {'HOCKEY_PROJECT_ROOT': tmp, 'HOCKEY_OUTPUT_ROOT': str(Path(tmp) / 'player_locations/new')}
            with patch.dict(os.environ, env, clear=True), self.assertRaises(ValueError):
                ProjectConfig('tracking')


class VIPPreparationTests(unittest.TestCase):
    def fixture(self, root):
        for split in ['train', 'validation', 'test']:
            seq = root / 'personnel-level-format' / split / split
            (seq / 'gt').mkdir(parents=True)
            (seq / 'img1').mkdir()
            (seq / 'gt/gt.txt').write_text('1,1,0,0,20,30,1,1,1\n')
            (seq / 'img1/000001.jpg').write_bytes(b'frame fixture')

    def test_preparation_preserves_sources_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / 'upstream', Path(tmp) / 'prepared'
            self.fixture(source)
            provenance = prepare(source, dest)
            self.assertEqual(len(provenance), 3)
            self.assertEqual((dest / 'train/img1/000001.jpg').read_bytes(), b'frame fixture')
            self.assertTrue((source / 'personnel-level-format/train/train/gt/gt.txt').exists())
            with self.assertRaises(FileExistsError):
                prepare(source, dest)

    def test_missing_referenced_frame_fails_before_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / 'upstream', Path(tmp) / 'prepared'
            self.fixture(source)
            (source / 'personnel-level-format/train/train/img1/000001.jpg').unlink()
            with self.assertRaises(ValueError):
                prepare(source, dest)
            self.assertFalse(dest.exists())

    def test_duplicate_names_across_splits_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / 'upstream', Path(tmp) / 'prepared'
            self.fixture(source)
            folder = source / 'personnel-level-format/validation'
            (folder / 'validation').rename(folder / 'train')
            with self.assertRaises(ValueError):
                prepare(source, dest)
            self.assertFalse(dest.exists())


if __name__ == '__main__':
    unittest.main()
