"""Create a blinded listening-test packet from generated samples."""
import argparse
import csv
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clips-per-condition', type=int, default=3)
    parser.add_argument('--raters', type=int, default=15)
    parser.add_argument('--ratings-per-clip', type=int, default=5)
    parser.add_argument('--seed', type=int, default=441)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    source = ROOT / 'results' / 'generated'
    folder = ROOT / 'results' / 'listening'
    audio_dir = folder / 'audio'
    audio_dir.mkdir(parents=True, exist_ok=True)
    key = []
    references = {}
    for model in sorted(source.iterdir() if source.exists() else []):
        if not model.is_dir():
            continue
        for speaker_dir in sorted(x for x in model.iterdir() if x.is_dir()):
            if speaker_dir.name not in references:
                reference_json = ROOT / 'data' / 'prepared' / speaker_dir.name / 'reference.json'
                if not reference_json.exists():
                    continue
                reference = json.loads(reference_json.read_text(encoding='utf-8'))
                reference_name = f'reference_{len(references) + 1:02d}.wav'
                shutil.copyfile(reference['audio_file'], audio_dir / reference_name)
                references[speaker_dir.name] = reference_name
            valid = [clip for clip in sorted(speaker_dir.glob('*.wav'))
                     if (ROOT / 'data' / 'processed' / speaker_dir.name /
                         'test' / clip.name).exists()]
            rng.shuffle(valid)
            for clip in valid[:args.clips_per_condition]:
                code = f'clip_{len(key) + 1:04d}'
                target = audio_dir / (code + '.wav')
                shutil.copyfile(clip, target)
                key.append({'code': code, 'model': model.name,
                            'speaker': speaker_dir.name, 'test_id': clip.stem,
                            'source': str(clip.resolve()), 'blind_audio': str(target)})

    if not key:
        parser.error('No generated clips found; run generation first.')
    rng.shuffle(key)
    assignments = []
    for i, row in enumerate(key):
        for offset in range(args.ratings_per_clip):
            rater = (i * args.ratings_per_clip + offset) % args.raters + 1
            assignments.append({'rater_id': f'rater_{rater:02d}',
                                'clip_code': row['code'],
                                'audio_file': f'audio/{row["code"]}.wav',
                                'reference_file': f'audio/{references[row["speaker"]]}',
                                'naturalness_1_to_5': '',
                                'similarity_1_to_5': ''})
    rng.shuffle(assignments)
    write_csv(folder / 'assignments.csv', assignments,
              ['rater_id', 'clip_code', 'audio_file', 'reference_file',
               'naturalness_1_to_5', 'similarity_1_to_5'])
    write_csv(folder / 'blind_key.csv', key,
              ['code', 'model', 'speaker', 'test_id', 'source', 'blind_audio'])
    print(f'{len(key)} anonymized clips | {len(assignments)} assignments | {args.raters} raters')
    print('Keep blind_key.csv HIDDEN from raters; reference WAVs are included in audio/.')
    print('Share audio/ and filtered assignment rows for each rater (never share real names).')


if __name__ == '__main__':
    main()
