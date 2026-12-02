"""Record consenting speakers reading 1–3 sentences per take; save exact combined transcripts.

Single-sentence mode remains available (and is required for the held-out test split).
The recorder never combines clips across train/validation/test splits.
"""
import argparse
import csv
from datetime import datetime, timezone
from math import gcd
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / 'data' / 'recording_log.csv'
MANIFEST = ROOT / 'data' / 'recording_manifest.csv'
LOG_FIELDS = ['speaker', 'split', 'session', 'clip_id', 'seconds', 'recorded_utc']
MANIFEST_FIELDS = ['speaker', 'split', 'session', 'clip_id', 'prompt_ids',
                   'text', 'seconds', 'recorded_utc']


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def append_row(path, fieldnames, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open('a', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def capture(sample_rate):
    chunks = []

    def callback(indata, frames, time_info, status):
        if status:
            print(f'Input warning: {status}')
        chunks.append(indata.copy())

    with sd.InputStream(samplerate=sample_rate, channels=1,
                        dtype='float32', callback=callback):
        input('  RECORDING — read ALL displayed sentences, then press Enter to stop... ')

    if not chunks:
        raise RuntimeError('No microphone samples were captured')
    return np.concatenate(chunks, axis=0).flatten()


def used_prompt_ids(speaker, split, folder, all_prompts, manifest_rows):
    """Skip prompts already recorded, including those saved in older one-sentence mode."""
    used = set()
    for entry in manifest_rows:
        if entry.get('speaker') != speaker or entry.get('split') != split:
            continue
        if not (folder / (entry['clip_id'] + '.wav')).exists():
            continue
        used.update(filter(None, entry['prompt_ids'].split(';')))
    for prompt in all_prompts:
        if (folder / (prompt['id'] + '.wav')).exists():
            used.add(prompt['id'])
    return used


def make_batches(prompts, consumed, batch_size):
    """Stable groups of still-unrecorded prompts, keeping their CSV order."""
    remaining = [p for p in prompts if p['id'] not in consumed]
    for i in range(0, len(remaining), batch_size):
        yield remaining[i:i + batch_size]


def main():
    parser = argparse.ArgumentParser(
        description='Record one or more prompt sentences per WAV. '
                    'Training: recommend --sentences-per-clip 3. Test: always 1.')
    parser.add_argument('--speaker', required=True)
    parser.add_argument('--split', required=True, choices=['train', 'validation', 'test'])
    parser.add_argument('--session', required=True, help='Example: S1, S2, S3, S4')
    parser.add_argument('--target-minutes', type=float, default=0)
    parser.add_argument('--max-clips', type=int, default=0)
    parser.add_argument('--sentences-per-clip', type=int, default=1,
                        help='Number of sentences to read in one take. Use 2–3 for train.')
    parser.add_argument('--input-rate', type=int, default=48000)
    args = parser.parse_args()

    if not args.speaker.replace('_', '').isalnum():
        parser.error('Speaker ID must use letters, numbers, and underscores only')
    if not 1 <= args.sentences_per_clip <= 6:
        parser.error('--sentences-per-clip must be between 1 and 6')
    if args.split == 'test' and args.sentences_per_clip != 1:
        parser.error('Keep test clips at one sentence each for matched evaluation')
    prompts = [p for p in read_rows(ROOT / 'prompts.csv') if p['split'] == args.split]
    if not prompts:
        parser.error(f'No prompts for split {args.split}')

    folder = ROOT / 'data' / 'raw' / args.speaker / args.split
    folder.mkdir(parents=True, exist_ok=True)
    existing_log = read_rows(LOG)
    unique = {}
    for entry in existing_log:
        if (entry['speaker'] == args.speaker and entry['split'] == args.split and
                entry['session'] == args.session and
                (folder / (entry['clip_id'] + '.wav')).exists()):
            unique[entry['clip_id']] = entry
    session_seconds = sum(float(x['seconds']) for x in unique.values())
    session_clips = len(unique)

    manifest_rows = read_rows(MANIFEST)
    used = used_prompt_ids(args.speaker, args.split, folder, prompts, manifest_rows)

    print(f'\n{args.speaker} / {args.split} / {args.session}')
    print(f'Already recorded this session: {session_seconds / 60:.2f} min, {session_clips} clips')
    print(f'MODE: {args.sentences_per_clip} sentence(s) per recording; one WAV per take.')
    print('Read exactly what is shown, pausing naturally between sentences.')
    print('Aim for 10–25 seconds per take; F5-TTS training excludes audio over 30 seconds.')
    print('Controls after each take: s = save, r = retry, p = playback, q = quit.')

    for batch in make_batches(prompts, used, args.sentences_per_clip):
        if args.target_minutes and session_seconds >= args.target_minutes * 60:
            break
        if args.max_clips and session_clips >= args.max_clips:
            break
        first_id = batch[0]['id']
        last_id = batch[-1]['id']
        clip_id = first_id if len(batch) == 1 else f'{first_id}__{last_id}'
        dest = folder / f'{clip_id}.wav'
        if dest.exists():
            # Defensive: do not overwrite an existing WAV, even with stale metadata.
            print(f'Already exists; skipping: {dest}')
            continue

        print(f'\n[{clip_id}] READ ALL {len(batch)} SENTENCE(S) IN ONE TAKE:')
        for i, prompt in enumerate(batch, start=1):
            print(f'  {i}. {prompt["text"]}')
        choice = input('Press Enter to begin this take, or q to quit: ').strip().lower()
        if choice == 'q':
            break

        while True:
            audio = capture(args.input_rate)
            if args.input_rate != 24000:
                divisor = gcd(args.input_rate, 24000)
                output = resample_poly(audio, 24000 // divisor,
                                       args.input_rate // divisor)
            else:
                output = audio
            seconds = len(output) / 24000
            peak = float(np.max(np.abs(output))) if output.size else 0.0
            print(f'  Length: {seconds:.1f}s | peak: {peak:.2f}')
            if seconds >= 30.0:
                print('  TOO LONG for F5-TTS training (> 30s). Do NOT save this take.')
                print('  Retry faster/naturally, or quit and rerun with --sentences-per-clip 2.')
            elif seconds > 26.0:
                print('  Close to the 30-second limit; consider a shorter take.')
            decision = input('  [s]ave / [r]etry / [p]lay / [q]uit: ').strip().lower()
            while decision == 'p':
                sd.play(output, 24000)
                sd.wait()
                decision = input('  [s]ave / [r]etry / [p]lay / [q]uit: ').strip().lower()
            if decision == 'q':
                print('Session ended; this take was not saved.')
                print(f'This session: {session_seconds / 60:.2f} minutes.')
                return
            if decision in ('', 's'):
                if seconds >= 30.0:
                    print('  Take not saved. Use retry or quit for smaller batches.')
                    continue
                if seconds < 1.0 or peak > 0.99:
                    print('  Warning: very short audio or possible clipping. Consider retrying.')
                sf.write(dest, output, 24000, subtype='PCM_16')
                timestamp = datetime.now(timezone.utc).isoformat()
                base = {'speaker': args.speaker, 'split': args.split,
                        'session': args.session, 'clip_id': clip_id,
                        'seconds': f'{seconds:.3f}', 'recorded_utc': timestamp}
                append_row(LOG, LOG_FIELDS, base)
                append_row(MANIFEST, MANIFEST_FIELDS, {
                    **base, 'prompt_ids': ';'.join(p['id'] for p in batch),
                    'text': ' '.join(p['text'] for p in batch)
                })
                session_seconds += seconds
                session_clips += 1
                break
            print('  Retrying this take...')

    print(f'Finished {args.session}: {session_clips} clips, '
          f'{session_seconds / 60:.2f} minutes (includes pauses).')
    print('Exact transcripts are saved in data/recording_manifest.csv.')
    print('Review audio and run preprocess.py before counting usable speech.')


if __name__ == '__main__':
    main()
