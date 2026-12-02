"""Evaluate generated samples against held-out real audio and exact target text."""
import argparse
import csv
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def cosine(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator else float('nan')


def write(path, items, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(items)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--speaker', required=True)
    parser.add_argument('--skip-wer', action='store_true', help='Only score available voice embeddings')
    parser.add_argument('--whisper-model', default='base.en')
    args = parser.parse_args()
    test_csv = ROOT / 'data' / 'prepared' / args.speaker / 'test.csv'
    with test_csv.open(newline='', encoding='utf-8') as file:
        tests = list(csv.DictReader(file))

    speech_to_text = None
    if not args.skip_wer:
        from jiwer import wer
        import whisper
        speech_to_text = whisper.load_model(args.whisper_model)

    results = []
    models_root = ROOT / 'results' / 'generated'
    for model_dir in sorted(models_root.iterdir() if models_root.exists() else []):
        if not model_dir.is_dir():
            continue
        name = model_dir.name
        for test in tests:
            clip_id = test['id']
            generated = model_dir / args.speaker / (clip_id + '.wav')
            if not generated.exists():
                continue
            real_emb = ROOT / 'results' / 'embeddings' / 'real' / args.speaker / (clip_id + '.npy')
            synthetic_emb = ROOT / 'results' / 'embeddings' / name / args.speaker / (clip_id + '.npy')
            score = ''
            if real_emb.exists() and synthetic_emb.exists():
                score = cosine(np.load(real_emb), np.load(synthetic_emb))
            hypothesis, error = '', ''
            if speech_to_text is not None:
                hypothesis = speech_to_text.transcribe(str(generated), fp16=False)['text'].strip()
                error = wer(test['text'], hypothesis)
            results.append({'speaker': args.speaker, 'model': name,
                            'clip_id': clip_id, 'speaker_cosine': score,
                            'wer': error, 'target_text': test['text'],
                            'whisper_text': hypothesis, 'generated_file': str(generated)})

    if not results:
        parser.error('No generated audio found. Run generate_zero_shot.py first.')
    out_dir = ROOT / 'results' / 'metrics'
    write(out_dir / f'{args.speaker}_per_clip.csv', results,
          ['speaker', 'model', 'clip_id', 'speaker_cosine', 'wer',
           'target_text', 'whisper_text', 'generated_file'])
    overview = []
    for model in sorted({row['model'] for row in results}):
        rows = [row for row in results if row['model'] == model]
        similarities = [float(row['speaker_cosine']) for row in rows if row['speaker_cosine'] != '']
        errors = [float(row['wer']) for row in rows if row['wer'] != '']
        overview.append({'speaker': args.speaker, 'model': model, 'n_clips': len(rows),
                         'mean_speaker_cosine': round(statistics.mean(similarities), 4) if similarities else '',
                         'mean_sentence_wer': round(statistics.mean(errors), 4) if errors else ''})
    write(out_dir / f'{args.speaker}_summary.csv', overview,
          ['speaker', 'model', 'n_clips', 'mean_speaker_cosine', 'mean_sentence_wer'])
    print('Results saved:', out_dir / f'{args.speaker}_summary.csv')
    print('Note: mean_sentence_wer is the macro-average of sentence WERs, not corpus WER.')


if __name__ == '__main__':
    main()
