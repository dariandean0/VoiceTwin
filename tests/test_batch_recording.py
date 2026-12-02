"""Offline test: grouped takes keep their full transcripts through dataset export.

No microphone is needed; the sounddevice import and captured audio are stubbed.
"""
import csv
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BatchRecorderTest(unittest.TestCase):
    def test_batched_clip_transcript_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompts = [
                {'id': f'train_{i:03d}', 'split': 'train', 'text': f'This is prompt {i}.'}
                for i in range(1, 6)
            ]
            with (root / 'prompts.csv').open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=['id', 'split', 'text'])
                writer.writeheader()
                writer.writerows(prompts)

            sounddevice_stub = types.SimpleNamespace(play=lambda *args: None, wait=lambda: None)
            with patch.dict(sys.modules, {'sounddevice': sounddevice_stub}):
                record = load_module('vt_batch_record', PROJECT / 'scripts' / 'record.py')
            record.ROOT = root
            record.LOG = root / 'data' / 'recording_log.csv'
            record.MANIFEST = root / 'data' / 'recording_manifest.csv'

            def run_recorder(argv, takes):
                response_values = iter(['', 's'] * takes)
                with patch.object(sys, 'argv', ['record.py'] + argv), \
                     patch('builtins.input', side_effect=lambda *args: next(response_values)), \
                     patch.object(record, 'capture', return_value=np.zeros(48000 * 7, dtype=np.float32)):
                    record.main()

            base = ['--speaker', 'speaker_1', '--split', 'train', '--session', 'S1']
            run_recorder(base + ['--max-clips', '2', '--sentences-per-clip', '1'], 2)
            run_recorder(base + ['--max-clips', '3', '--sentences-per-clip', '3'], 1)

            manifest = record.read_rows(record.MANIFEST)
            self.assertEqual(len(manifest), 3)
            self.assertEqual(manifest[-1]['clip_id'], 'train_003__train_005')
            self.assertEqual(manifest[-1]['prompt_ids'], 'train_003;train_004;train_005')
            self.assertEqual(manifest[-1]['text'], 'This is prompt 3. This is prompt 4. This is prompt 5.')
            self.assertEqual(len(list((root / 'data' / 'raw' / 'speaker_1' / 'train').glob('*.wav'))), 3)

            preprocess = load_module('vt_batch_preprocess', PROJECT / 'scripts' / 'preprocess.py')
            preprocess.ROOT = root
            with patch.object(sys, 'argv', ['preprocess.py', '--speaker', 'speaker_1']):
                preprocess.main()

            prepare = load_module('vt_batch_prepare', PROJECT / 'scripts' / 'prepare_dataset.py')
            prepare.ROOT = root
            with patch.object(sys, 'argv', ['prepare_dataset.py', '--speaker', 'speaker_1']):
                prepare.main()

            out = root / 'data' / 'prepared' / 'speaker_1'
            with (out / '1min' / 'metadata.csv').open(newline='') as file:
                rows = list(csv.DictReader(file, delimiter='|'))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[2]['text'], manifest[-1]['text'])
            self.assertEqual(json.loads((out / 'reference.json').read_text())['id'], 'train_001')

            # A deleted take should not leave a stale processed copy / duplicate transcript.
            (root / 'data' / 'raw' / 'speaker_1' / 'train' / 'train_003__train_005.wav').unlink()
            with patch.object(sys, 'argv', ['preprocess.py', '--speaker', 'speaker_1']):
                preprocess.main()
            with patch.object(sys, 'argv', ['prepare_dataset.py', '--speaker', 'speaker_1']):
                prepare.main()
            with (out / '1min' / 'metadata.csv').open(newline='') as file:
                self.assertEqual(len(list(csv.DictReader(file, delimiter='|'))), 2)

    def test_test_split_never_groups_sentences(self):
        sounddevice_stub = types.SimpleNamespace()
        with patch.dict(sys.modules, {'sounddevice': sounddevice_stub}):
            record = load_module('vt_test_rule', PROJECT / 'scripts' / 'record.py')
        with patch.object(sys, 'argv', ['record.py', '--speaker', 'speaker_1',
                                     '--split', 'test', '--session', 'S4',
                                     '--sentences-per-clip', '3']):
            with self.assertRaises(SystemExit) as result:
                record.main()
            self.assertEqual(result.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
