"""Convert recordings to mono 24 kHz WAV and produce a QC report."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('train', 'validation', 'test')


def maybe_trim(audio, sample_rate, threshold_db=-43.0, pad_ms=200):
    frame = max(1, round(sample_rate * 0.02))
    n = (len(audio) + frame - 1) // frame
    rms = np.array([
        math.sqrt(float(np.mean(audio[i * frame:(i + 1) * frame] ** 2)))
        for i in range(n)
    ])
    hits = np.flatnonzero(rms >= 10 ** (threshold_db / 20))
    if len(hits) == 0:
        return audio
    padding = round(pad_ms / 1000 * sample_rate)
    first = max(0, int(hits[0] * frame) - padding)
    last = min(len(audio), int((hits[-1] + 1) * frame) + padding)
    return audio[first:last]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--speaker', required=True)
    parser.add_argument('--trim-silence', action='store_true',
                        help='Conservative endpoint trimming; listen to every output')
    args = parser.parse_args()
    raw_root = ROOT / 'data' / 'raw' / args.speaker
    if not raw_root.exists():
        parser.error(f'Missing input folder: {raw_root}')
    report = []

    for split in SPLITS:
        # Remove orphaned processed copies when a raw take was deleted for a retake.
        raw_dir = raw_root / split
        processed_dir = ROOT / 'data' / 'processed' / args.speaker / split
        if processed_dir.exists():
            for old in processed_dir.glob('*.wav'):
                if not (raw_dir / old.name).exists():
                    old.unlink()
        for source in sorted(raw_dir.glob('*.wav')):
            signal, sample_rate = sf.read(source, dtype='float32')
            if signal.ndim > 1:
                signal = signal.mean(axis=1)
            if not len(signal):
                continue
            original_peak = float(np.max(np.abs(signal)))
            clip_fraction = float(np.mean(np.abs(signal) >= 0.99))
            if sample_rate != 24000:
                divisor = math.gcd(sample_rate, 24000)
                signal = resample_poly(signal, 24000 // divisor,
                                       sample_rate // divisor)
            if args.trim_silence:
                signal = maybe_trim(signal, 24000)
            rms = math.sqrt(float(np.mean(signal ** 2))) if len(signal) else 0
            rms_dbfs = 20 * math.log10(max(rms, 1e-10))
            seconds = len(signal) / 24000
            flags = []
            if seconds < 1.0:
                flags.append('TOO_SHORT')
            if seconds >= 30.0:
                flags.append('OVER_F5_LIMIT')
            elif seconds > 26.0:
                flags.append('CHECK_LONG')
            if clip_fraction > 0.001:
                flags.append('CLIPPING')
            if rms_dbfs < -40:
                flags.append('QUIET')
            if rms_dbfs > -10:
                flags.append('LOUD')
            destination = ROOT / 'data' / 'processed' / args.speaker / split / source.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            sf.write(destination, signal, 24000, subtype='PCM_16')
            report.append({'speaker': args.speaker, 'split': split,
                           'clip_id': source.stem, 'seconds': f'{seconds:.3f}',
                           'peak_raw': f'{original_peak:.3f}',
                           'clip_fraction': f'{clip_fraction:.5f}',
                           'rms_dbfs': f'{rms_dbfs:.1f}',
                           'flags': ';'.join(flags) or 'OK'})

    if not report:
        parser.error('No recordings found; record first.')
    out = ROOT / 'data' / 'qc' / f'{args.speaker}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)
    total = sum(float(x['seconds']) for x in report)
    flagged = sum(x['flags'] != 'OK' for x in report)
    print(f'Processed {len(report)} clips ({total / 60:.2f} min). Flags: {flagged}')
    print(f'Review the QC spreadsheet: {out}')
    print('Listen to files before declaring them approved for training.')


if __name__ == '__main__':
    main()
