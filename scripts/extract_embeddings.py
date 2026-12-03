"""Save ECAPA-TDNN voice embeddings for real test audio and generated audio."""
import argparse
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from speechbrain.inference.speaker import EncoderClassifier

ROOT = Path(__file__).resolve().parents[1]


def embedding_for(path, encoder):
    audio, sr = sf.read(path, dtype='float32')
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != 16000:
        divisor = math.gcd(sr, 16000)
        audio = resample_poly(audio, 16000 // divisor, sr // divisor)
    signal = torch.tensor(np.asarray(audio, dtype='float32')).unsqueeze(0)
    with torch.inference_mode():
        result = encoder.encode_batch(signal)
    return result.detach().cpu().flatten().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--speaker', required=True)
    args = parser.parse_args()
    real = ROOT / 'data' / 'processed' / args.speaker / 'test'
    models = ROOT / 'results' / 'generated'
    sources = [('real', real)]
    if models.exists():
        sources.extend((folder.name, folder / args.speaker) for folder in sorted(models.iterdir())
                       if folder.is_dir())
    encoder = EncoderClassifier.from_hparams(
        source='speechbrain/spkrec-ecapa-voxceleb',
        savedir=str(ROOT / 'models' / 'ecapa'))
    for model_name, folder in sources:
        if not folder.exists():
            continue
        for path in sorted(folder.glob('*.wav')):
            output = ROOT / 'results' / 'embeddings' / model_name / args.speaker / (path.stem + '.npy')
            if output.exists():
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            np.save(output, embedding_for(path, encoder))
            print(f'{model_name}/{args.speaker}/{path.stem} -> {output.name}')
    print('Finished embedding extraction.')


if __name__ == '__main__':
    main()
