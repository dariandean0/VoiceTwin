"""Make nested 1/5/15-minute speaker sets and F5-TTS pipe-delimited CSVs.

Supports both old single-sentence recordings and the new multi-sentence
recording_manifest.csv, always retaining the full, exact per-WAV transcript.
"""
import argparse
import csv
import json
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {'1min': 60, '5min': 300, '15min': 900}


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fieldnames, delimiter=','):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--speaker', required=True)
    args = parser.parse_args()
    prompts = read_csv(ROOT / 'prompts.csv')
    order = {p['id']: index for index, p in enumerate(prompts)}
    output = ROOT / 'data' / 'prepared' / args.speaker
    clips = {split: [] for split in ('train', 'validation', 'test')}
    processed = ROOT / 'data' / 'processed' / args.speaker
    registered_files = set()
    used_ids = set()

    # The latest valid row takes precedence if a clip was deleted/rerecorded.
    manifest_rows = {}
    for row in read_csv(ROOT / 'data' / 'recording_manifest.csv'):
        if row.get('speaker') == args.speaker:
            manifest_rows[(row['split'], row['clip_id'])] = row

    for (split, clip_id), row in manifest_rows.items():
        if split not in clips:
            continue
        path = processed / split / (clip_id + '.wav')
        if not path.is_file():
            continue
        ids = row['prompt_ids'].split(';')
        if any(id_ in used_ids for id_ in ids):
            parser.error('Overlapping prompt IDs in recorded takes; remove duplicates: '
                         + ', '.join(ids))
        if not row['text'].strip():
            parser.error(f'Missing transcript for {clip_id}')
        used_ids.update(ids)
        registered_files.add((split, clip_id))
        clips[split].append({
            'id': clip_id, 'split': split, 'text': row['text'],
            'audio_file': str(path.resolve()),
            'seconds': round(sf.info(path).duration, 3),
            '_order': min(order.get(i, 10**9) for i in ids),
        })

    # Backward compatibility with old projects that saved single clips but no manifest.
    for prompt in prompts:
        split = prompt['split']
        if split not in clips or prompt['id'] in used_ids:
            continue
        path = processed / split / (prompt['id'] + '.wav')
        if not path.is_file() or (split, prompt['id']) in registered_files:
            continue
        clips[split].append({
            'id': prompt['id'], 'split': split, 'text': prompt['text'],
            'audio_file': str(path.resolve()),
            'seconds': round(sf.info(path).duration, 3),
            '_order': order[prompt['id']],
        })

    for split in clips:
        clips[split].sort(key=lambda r: r['_order'])
        for clip in clips[split]:
            del clip['_order']
    if not clips['train']:
        parser.error('No processed TRAIN files. Run record.py and preprocess.py first.')

    for split in ('validation', 'test'):
        write_csv(output / f'{split}.csv', clips[split],
                  ['id', 'split', 'text', 'audio_file', 'seconds'])

    selected = {}
    for name, target in TARGETS.items():
        picked = []
        total = 0.0
        for clip in clips['train']:
            if total >= target:
                break
            if clip['seconds'] >= 30.0:
                parser.error(f'{clip["id"]} is >=30s and cannot be used by F5-TTS. '
                             'Record shorter takes.')
            picked.append(clip)
            total += clip['seconds']
        if total < target:
            print(f'WARNING: {args.speaker} has only {total:.1f}s for {name} (need {target}s).')
        selected[name] = [clip['id'] for clip in picked]
        write_csv(output / name / 'metadata.csv',
                  [{'audio_file': x['audio_file'], 'text': x['text']} for x in picked],
                  ['audio_file', 'text'], delimiter='|')
        write_csv(output / name / 'manifest.csv', picked,
                  ['id', 'split', 'text', 'audio_file', 'seconds'])
        print(f'{name}: {len(picked)} clips, {total:.1f}s ({total / 60:.2f} min)')

    # Preserve a short dedicated single-sentence clip as zero-shot reference.
    candidates = [x for x in clips['train'] if x['id'] in selected['1min']]
    candidates.sort(key=lambda x: abs(x['seconds'] - 8))
    reference = next((x for x in candidates if 4 <= x['seconds'] <= 12), None)
    if reference is None:
        print('WARNING: No 4–12s reference available in 1min subset. '
              'Record 1–2 single training sentences first.')
        (output / 'reference.json').unlink(missing_ok=True)
    else:
        (output / 'reference.json').write_text(
            json.dumps({'id': reference['id'], 'audio_file': reference['audio_file'],
                        'text': reference['text']}, indent=2), encoding='utf-8')
    (output / 'summary.json').write_text(json.dumps({
        'speaker': args.speaker,
        'counts': {k: len(v) for k, v in clips.items()},
        'training_subsets': selected
    }, indent=2), encoding='utf-8')
    print(f'Validation: {len(clips["validation"])} clips | Test: {len(clips["test"])} clips')
    if len(clips['test']) < 20:
        print('WARNING: Need 20–30 unseen individual test sentences for final evaluation.')
    print(f'Created metadata in {output}')


if __name__ == '__main__':
    main()
