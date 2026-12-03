"""Generate fixed unseen sentences (or a custom sentence) with one pretrained F5-TTS model instance."""
import argparse
import csv
import json
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]


def resolve_audio(path_str):
    """Resolve an audio path that may be absolute Windows, absolute POSIX, or relative."""
    p = Path(path_str)
    if p.exists():
        return p
    # Windows path from another machine: re-root everything from 'data' onward under ROOT
    parts = PureWindowsPath(path_str).parts
    if 'data' in parts:
        candidate = ROOT.joinpath(*parts[parts.index('data'):])
        if candidate.exists():
            return candidate
    candidate = ROOT / path_str
    if candidate.exists():
        return candidate
    raise SystemExit(f'Reference audio not found: {path_str}\n'
                     f'Make sure data/processed exists in {ROOT}, or re-run prepare_dataset.py.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--speaker', required=True)
    parser.add_argument('--max-clips', type=int, default=0)
    parser.add_argument('--seed', type=int, default=441)
    parser.add_argument('--text', help='Custom sentence to generate instead of using test.csv')
    parser.add_argument('--out-name', default='custom',
                        help='Output filename (without .wav) used with --text')
    args = parser.parse_args()

    prepared = ROOT / 'data' / 'prepared' / args.speaker
    reference_file = prepared / 'reference.json'
    if not reference_file.exists():
        parser.error('Missing reference.json. Run prepare_dataset.py first.')
    reference = json.loads(reference_file.read_text(encoding='utf-8'))
    ref_audio = resolve_audio(reference['audio_file'])

    if args.text:
        tests = [{'id': args.out_name, 'text': args.text}]
    else:
        with (prepared / 'test.csv').open(newline='', encoding='utf-8') as file:
            tests = list(csv.DictReader(file))
        if args.max_clips:
            tests = tests[:args.max_clips]
        if not tests:
            parser.error('No test sentences recorded yet.')

    try:
        from f5_tts.api import F5TTS
    except ImportError as exc:
        raise SystemExit('Install the separately managed F5-TTS environment: pip install f5-tts') from exc

    model = F5TTS()
    folder = ROOT / 'results' / 'generated' / 'zero_shot' / args.speaker
    folder.mkdir(parents=True, exist_ok=True)
    for index, item in enumerate(tests, start=1):
        output = folder / f"{item['id']}.wav"
        if output.exists():
            print(f'Skipping existing {output.name}')
            continue
        print(f'[{index}/{len(tests)}] Generating {item["id"]}')
        model.infer(ref_file=str(ref_audio), ref_text=reference['text'],
                    gen_text=item['text'], file_wave=str(output),
                    seed=args.seed)
    print(f'Generated audio folder: {folder}')


if __name__ == '__main__':
    main()
