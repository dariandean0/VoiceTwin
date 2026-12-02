# VoiceTwin — CS 441 team starter project

**Start with `VoiceTwin_Guide.html`.** It is a self-contained offline HTML walkthrough with every step, team responsibilities, copyable commands, and the full source of the starter files.

This repository contains original recording prompts, local audio recording code, processing/QC scripts, nested training-subset generation, a zero-shot F5-TTS generation wrapper, speaker embedding extraction, Word Error Rate evaluation, and a blinded listening-test generator.

## What is implemented vs. not implemented

Implemented source files: `record.py`, `preprocess.py`, `prepare_dataset.py`, `generate_zero_shot.py`, `generate_piper.py`, `extract_embeddings.py`, `evaluate.py`, `build_listening_test.py`, `check_gpu.py`, `make_prompts.py`.

**Not shipped as a working one-click component:** GPU fine-tuning and LoRA training. We provide a F5-TTS dataset handoff and validated pointers to the upstream official full-fine-tune commands in `training/README.md`. LoRA requires choosing, pinning, and verifying a compatible external implementation. Training large models without a suitable GPU is not guaranteed to work.

## Quick start for one speaker

1. Use Python 3.11 and create/activate a virtual environment.
2. Install recording requirements: `python -m pip install -r requirements-record.txt`.
3. Record your voice in 4 sessions, with separate splits:

   ```bash
   python scripts/record.py --speaker speaker_1 --split train --session S1 --max-clips 2 --sentences-per-clip 1
   python scripts/record.py --speaker speaker_1 --split train --session S1 --target-minutes 7 --sentences-per-clip 3
   python scripts/record.py --speaker speaker_1 --split train --session S2 --target-minutes 6 --sentences-per-clip 3
   python scripts/record.py --speaker speaker_1 --split train --session S3 --target-minutes 5 --sentences-per-clip 3
   python scripts/record.py --speaker speaker_1 --split validation --session S4 --target-minutes 3.5 --sentences-per-clip 2
   python scripts/record.py --speaker speaker_1 --split test --session S4 --max-clips 30 --sentences-per-clip 1
   ```

   Each multi-sentence WAV stores its full combined transcript in `data/recording_manifest.csv`; the 30 final test clips remain single sentences. Keep clips under 30 seconds. These are raw duration targets. Some pauses are trimmed during processing. Verify actual usable duration is at least 15 minutes for the 15-minute experiment.

4. Preprocess and review:

   ```bash
   python scripts/preprocess.py --speaker speaker_1 --trim-silence
   python scripts/prepare_dataset.py --speaker speaker_1
   ```

5. On a suitable inference machine, install F5-TTS (follow its upstream GPU/PyTorch instructions) and generate a pilot:

   ```bash
   python -m pip install f5-tts
   python scripts/generate_zero_shot.py --speaker speaker_1 --max-clips 2
   ```

6. Install evaluation packages and score a pilot:

   ```bash
   python -m pip install -r requirements-eval.txt
   python scripts/extract_embeddings.py --speaker speaker_1
   python scripts/evaluate.py --speaker speaker_1 --skip-wer
   python scripts/evaluate.py --speaker speaker_1 --whisper-model base.en
   ```

7. Repeat the pipeline for `speaker_2` through `speaker_4`; generate all 30 test sentences, train adaptations when compute is available, and score all methods using identical test sentences.

## Data privacy and experimental validity

- Only record/train the voices of people who have explicitly consented.
- Keep source, processed, and generated identifiable voice audio private.
- Never train on validation or test sentences; validation is for checkpoint selection only.
- All speakers read the same 30 held-out test prompts.
- Keep one fixed reference voice clip for all F5-TTS conditions for a speaker.
- Keep training data nested (1 min inside 5 min inside 15 min).
- Count actual **processed** durations, not merely time spent at a microphone.
- Models and dependencies may change; source code should be sanity-checked in the team's environment.

## Official integration references

- F5-TTS main repository: https://github.com/SWivid/F5-TTS
- F5-TTS custom-data training README: https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/train/README.md
- F5-TTS inference README: https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/infer/README.md
- SpeechBrain speaker verification model: https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb
- Piper generic TTS reference: https://github.com/rhasspy/piper
