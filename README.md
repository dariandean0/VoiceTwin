# VoiceTwin

**How much of your own voice does a TTS model need to hear before fine-tuning beats zero-shot cloning?**

The four of us (Darian, Harry, Nick and Ryan) recorded their own speech dataset. We used it to compare **zero-shot voice cloning** with pretrained [F5-TTS](https://github.com/SWivid/F5-TTS) against **LoRA fine-tuning** of F5-TTS on nested 1-, 5- and 15-minute subsets of each speaker's audio. Outputs are scored with a pretrained ECAPA-TDNN speaker encoder (voice similarity) and Whisper (word error rate).

---

## Results

All conditions are scored on the same 30 held-out test sentences per speaker. Those sentences never appear in training or validation.

**Speaker cosine similarity** (ECAPA-TDNN, real vs. generated for the same sentence; higher is closer):

| Speaker | Zero-shot | LoRA 1 min | LoRA 5 min | LoRA 15 min |
|:--|--:|--:|--:|--:|
| Darian | 0.765 | 0.776 | 0.778 | **0.778** |
| Harry  | 0.375 | 0.423 | **0.427** | 0.426 |
| Nick   | 0.673 | 0.700 | **0.701** | 0.696 |
| Ryan   | 0.733 | 0.740 | 0.743 | **0.746** |

**Word error rate** (Whisper `base.en` transcript vs. target text, mean of per-sentence WER; lower is better):

| Speaker | Zero-shot | LoRA 1 min | LoRA 5 min | LoRA 15 min |
|:--|--:|--:|--:|--:|
| Darian | 0.096 | 0.099 | 0.093 | **0.023** |
| Harry  | 0.033 | **0.026** | **0.026** | 0.029 |
| Ryan   | 0.036 | **0.026** | **0.026** | **0.026** |

An extra baseline for Nick, we also ran pitch-matched Piper, a generic TTS voice that does not clone the speaker. It scored 0.04–0.08 cosine, which shows how low a voice that isn't the speaker scores.

Per-clip scores are in [results/metrics/](results/metrics/). Training and validation loss curves are in [results/metrics/learning_curves/](results/metrics/learning_curves/).

---

## Dataset

Each speaker read prompts from a shared, original prompt list ([prompts.csv](prompts.csv)) in four recording sessions.

| Split | Prompts | How recorded | Used for |
|:--|:--|:--|:--|
| train | 280 | 2–3 sentences per take (10–25 s WAVs), plus 2 single-sentence clips | LoRA training; one short clip is the fixed zero-shot reference |
| validation | 35 | 2 sentences per take | Checkpoint selection only |
| test | 30 | 1 sentence per WAV, same sentences for all speakers | Final evaluation only |

The training subsets are **nested**: the 1-minute set is contained in the 5-minute set, which is contained in the 15-minute set. A gain from more data therefore comes from *more* recordings, not *different* ones. Actual processed durations per subset:

| Speaker | 1 min | 5 min | 15 min |
|:--|--:|--:|--:|
| Darian | 62.3 s | 305.8 s | 911.2 s |
| Harry  | 61.0 s | 303.8 s | 906.3 s |
| Nick   | 62.5 s | 309.8 s | 906.1 s |
| Ryan   | 62.0 s | 304.8 s | 903.2 s |

Audio is stored as mono 24 kHz 16-bit PCM WAV. Every speaker in this repository consented to having their voice recorded, trained on and evaluated. Do not use these recordings, or models trained on them, for any other purpose.

---

## Pipeline

```
record.py ─► preprocess.py ─► prepare_dataset.py ─┬─► generate_zero_shot.py ─────────┐
 (raw WAV +    (24 kHz, trim,    (nested 1/5/15 min, │                                   ├─► extract_embeddings.py ─► evaluate.py
  manifest)     QC report)        val/test, ref clip) └─► LoRA notebook (Colab GPU) ──────┘   (ECAPA vectors)            (cosine + WER)
```

| Stage | Where | Output |
|:--|:--|:--|
| Record | [scripts/record.py](scripts/record.py) | `data/raw/<speaker>/<split>/*.wav`, `data/recording_manifest.csv` |
| Preprocess + QC | [scripts/preprocess.py](scripts/preprocess.py) | `data/processed/...`, `data/qc/<speaker>.csv` |
| Build datasets | [scripts/prepare_dataset.py](scripts/prepare_dataset.py) | `data/prepared/<speaker>/{1min,5min,15min}/metadata.csv`, `validation.csv`, `test.csv`, `reference.json` |
| Zero-shot baseline | [scripts/generate_zero_shot.py](scripts/generate_zero_shot.py) | `results/generated/zero_shot/<speaker>/test_XXX.wav` |
| Generic baseline (optional) | [scripts/generate_piper.py](scripts/generate_piper.py) | `results/generated/piper/<speaker>/` |
| LoRA fine-tuning | [notebooks/VoiceTwin_F5TTS_LoRA_FineTuning.ipynb](notebooks/VoiceTwin_F5TTS_LoRA_FineTuning.ipynb) | `results/generated/lora_{1,5,15}min/<speaker>/` |
| Embeddings | [scripts/extract_embeddings.py](scripts/extract_embeddings.py) | `results/embeddings/<model>/<speaker>/*.npy` |
| Scoring | [scripts/evaluate.py](scripts/evaluate.py) | `results/metrics/<speaker>_{per_clip,summary}.csv` |
| Learning curves | [notebooks/VoiceTwin_LoRA_Learning_Curves.ipynb](notebooks/VoiceTwin_LoRA_Learning_Curves.ipynb) | `results/metrics/learning_curves/<speaker>/` |
| Speaker verification analysis | [notebooks/VoiceTwin_Speaker_Verification.ipynb](notebooks/VoiceTwin_Speaker_Verification.ipynb) | Same-/different-speaker comparisons |
| Blind listening test (optional) | [scripts/build_listening_test.py](scripts/build_listening_test.py) | `results/listening/` |

### LoRA fine-tuning setup

Training runs in Google Colab on a GPU, using the community [f5-lora](https://github.com/odunola499/f5-lora) implementation on top of the pretrained F5-TTS checkpoint. The base model stays frozen and only the low-rank adapters are trained. Each duration condition starts from a fresh adapter; no condition continues training from another.

| Setting | Value |
|:--|--:|
| LoRA rank / alpha | 16 / 32 |
| Learning rate | 1e-5 |
| Batch size × gradient accumulation | 1 × 4 |
| Optimizer steps | 200 (`main200`); Darian also ran 1000 (`main1000`) |
| Seed | 441 |
| Checkpoint selection | Lowest flow-matching loss on the validation split |

The fixed reference clip and text from `reference.json` are used for generation in every condition, both zero-shot and LoRA. The only difference between conditions is the adapter.

---

## Getting started

Requires Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-record.txt   # recording + data prep
python -m pip install -r requirements-eval.txt     # embeddings + Whisper + WER
```

### Reproduce the evaluation for one speaker

The processed audio, prepared datasets and generated outputs are already in the repo, so you can rescore without recording or training anything:

```bash
python scripts/extract_embeddings.py --speaker darian
python scripts/evaluate.py --speaker darian --whisper-model base.en
```

### Add a new speaker from scratch

```bash
# 1. Record (resumable: previously recorded prompts are skipped)
python scripts/record.py --speaker NAME --split train --session S1 --max-clips 2 --sentences-per-clip 1
python scripts/record.py --speaker NAME --split train --session S1 --target-minutes 7 --sentences-per-clip 3
python scripts/record.py --speaker NAME --split train --session S2 --target-minutes 6 --sentences-per-clip 3
python scripts/record.py --speaker NAME --split train --session S3 --target-minutes 5 --sentences-per-clip 3
python scripts/record.py --speaker NAME --split validation --session S4 --target-minutes 3.5 --sentences-per-clip 2
python scripts/record.py --speaker NAME --split test --session S4 --max-clips 30 --sentences-per-clip 1

# 2. Clean and build the nested subsets
python scripts/preprocess.py --speaker NAME --trim-silence
python scripts/prepare_dataset.py --speaker NAME

# 3. Zero-shot baseline (needs: pip install f5-tts; a GPU is recommended)
python scripts/check_gpu.py
python scripts/generate_zero_shot.py --speaker NAME

# 4. Fine-tune with the LoRA notebook in Colab, then copy the generated WAVs to
#    results/generated/lora_{1,5,15}min/NAME/

# 5. Score
python scripts/extract_embeddings.py --speaker NAME
python scripts/evaluate.py --speaker NAME --whisper-model base.en
```

Recording tips are in [docs/recording_protocol.md](docs/recording_protocol.md). Keep each take under 30 seconds, because F5-TTS training drops longer clips. Read the displayed sentences exactly, and keep the same microphone and room across sessions. Check `data/qc/<speaker>.csv` for clips flagged `CLIPPING`, `QUIET` or `TOO_SHORT`.

---

## Repository layout

```
VoiceTwin/
├── prompts.csv                 # train / validation / test prompts (non-overlapping)
├── scripts/                    # recording, preprocessing, generation, evaluation
├── notebooks/                  # LoRA fine-tuning, learning curves, speaker verification (Colab)
├── tests/                      # offline pipeline tests
├── docs/recording_protocol.md  # instructions given to each speaker
├── training/experiment_matrix.csv
├── data/
│   ├── raw/<speaker>/          # original recordings
│   ├── processed/<speaker>/    # 24 kHz mono, trimmed
│   ├── prepared/<speaker>/     # 1/5/15-min metadata, val/test manifests, reference clip
│   └── qc/                     # per-clip quality reports
└── results/
    ├── generated/<model>/<speaker>/   # zero_shot, lora_1min, lora_5min, lora_15min, piper_*
    ├── embeddings/                    # ECAPA vectors
    └── metrics/                       # per-clip + summary CSVs, learning curves
```

## Acknowledgements

- [F5-TTS](https://github.com/SWivid/F5-TTS) (pretrained TTS model)
- [f5-lora](https://github.com/odunola499/f5-lora) (LoRA training for F5-TTS)
- [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) (speaker embeddings)
- [OpenAI Whisper](https://github.com/openai/whisper) and [jiwer](https://github.com/jitsi/jiwer) (transcription and WER)
- [Piper](https://github.com/rhasspy/piper) (generic TTS baseline)

## License

Code is released under the [MIT License](LICENSE). The voice recordings and any models trained on them are **not** covered by that license. They belong to the individual speakers and may not be reused without their permission.
