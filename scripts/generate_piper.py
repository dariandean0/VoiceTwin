"""Optional non-personalized TTS baseline; requires a downloaded Piper voice."""
import argparse
import csv
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--speaker', required=True)
    parser.add_argument('--voice', required=True, help='Path to Piper .onnx voice model')
    parser.add_argument('--max-clips', type=int, default=0)
    args = parser.parse_args()
    voice = Path(args.voice).resolve()
    if not voice.is_file():
        parser.error(f'Missing Piper voice file: {voice}')
    with (ROOT / 'data' / 'prepared' / args.speaker / 'test.csv').open(
            newline='', encoding='utf-8') as stream:
        tests = list(csv.DictReader(stream))
    if args.max_clips:
        tests = tests[:args.max_clips]
    folder = ROOT / 'results' / 'generated' / 'piper' / args.speaker
    folder.mkdir(parents=True, exist_ok=True)
    for row in tests:
        destination = folder / f"{row['id']}.wav"
        if destination.exists():
            continue
        command = ['piper', '--model', str(voice), '--output_file', str(destination)]
        subprocess.run(command, input=row['text'] + '\n', text=True, check=True)
        print('Saved', destination)
    print('Piper is a generic voice baseline; it is not personalized to the speaker.')


if __name__ == '__main__':
    main()
