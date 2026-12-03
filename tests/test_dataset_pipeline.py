"""Offline smoke test for manifest generation; run after installing recording requirements."""
import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT = Path(__file__).resolve().parents[1]


class DatasetPipelineTest(unittest.TestCase):
    def test_nested_training_sets_and_held_out_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prompts = []
            for split, n in [('train', 65), ('validation', 4), ('test', 4)]:
                folder = root / 'data' / 'processed' / 'speaker_test' / split
                folder.mkdir(parents=True, exist_ok=True)
                for i in range(1, n + 1):
                    clip_id = f'{split}_{i:03d}'
                    prompts.append({'id': clip_id, 'split': split,
                                    'text': f'Example sentence number {i} for the {split} set.'})
                    duration = 8.0 if split == 'train' else 6.0
                    samples = np.zeros(int(duration * 24000), dtype=np.float32)
                    sf.write(folder / (clip_id + '.wav'), samples, 24000)
            with (root / 'prompts.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=['id', 'split', 'text'])
                writer.writeheader()
                writer.writerows(prompts)

            module_path = PROJECT / 'scripts' / 'prepare_dataset.py'
            spec = importlib.util.spec_from_file_location('vt_prepare_test', module_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.ROOT = root
            old_argv = sys.argv
            try:
                sys.argv = [str(module_path), '--speaker', 'speaker_test']
                module.main()
            finally:
                sys.argv = old_argv
            prepared = root / 'data' / 'prepared' / 'speaker_test'
            def read_metadata(name):
                with (prepared / name / 'metadata.csv').open(newline='', encoding='utf-8') as stream:
                    return list(csv.DictReader(stream, delimiter='|'))
            one, five, fifteen = [read_metadata(name) for name in ('1min', '5min', '15min')]
            self.assertEqual(len(one), 8)
            self.assertEqual(len(five), 38)
            self.assertEqual(len(fifteen), 65)
            self.assertEqual([r['audio_file'] for r in one],
                             [r['audio_file'] for r in five[:len(one)]])
            self.assertEqual([r['audio_file'] for r in five],
                             [r['audio_file'] for r in fifteen[:len(five)]])
            with (prepared / 'test.csv').open(newline='', encoding='utf-8') as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)
            self.assertTrue((prepared / 'reference.json').exists())
            self.assertTrue(all(Path(row['audio_file']).parent.name == 'train' for row in fifteen))


if __name__ == '__main__':
    unittest.main()
