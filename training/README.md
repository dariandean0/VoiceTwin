# F5-TTS fine-tuning: experiment handoff

**Status:** data scripts and zero-shot inference are supplied. GPU training and LoRA integration are **not** one-click or verified in this starter kit. The official upstream CLI implements standard fine-tuning, not necessarily LoRA. Do not present full fine-tuning as LoRA.

Sources:
- Official data preparation: https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/train/README.md
- Official fine-tuning CLI: https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/train/finetune_cli.py
- Inference CLI: https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/infer/README.md

## 1. Check the GPU

`python scripts/check_gpu.py`

## 2. Prepare own data

From VoiceTwin-Starter:

`python scripts/prepare_dataset.py --speaker speaker_1`

Generated metadata example: `data/prepared/speaker_1/1min/metadata.csv`, with **absolute paths** and the `audio_file|text` header.

## 3. Clone the upstream training repository (separate directory)

```bash
git clone https://github.com/SWivid/F5-TTS.git
cd F5-TTS
# Follow upstream installation guidance; verify Python, torch and GPU dependencies.
```

From inside the cloned F5-TTS repository, make `data/` there if needed. Substitute the actual absolute path to VoiceTwin-Starter below:

```bash
python src/f5_tts/train/datasets/prepare_csv_wavs.py \
  /ABS/PATH/VoiceTwin-Starter/data/prepared/speaker_1/1min/metadata.csv \
  ./data/speaker_1_1min_pinyin
```

Check that `raw.arrow`, `duration.json`, and a compatible `vocab.txt` were generated at the location expected by the installed F5-TTS revision. Some revisions use additional path conventions; verify first.

## 4. Optional official full-parameter fine-tuning PILOT (GPU required)

This **is not LoRA**. Check CLI flags against your cloned revision, then try a limited pilot with conservative settings:

```bash
accelerate config
accelerate launch src/f5_tts/train/finetune_cli.py \
  --exp_name F5TTS_v1_Base \
  --dataset_name speaker_1_1min \
  --tokenizer pinyin \
  --finetune \
  --epochs 3 \
  --learning_rate 1e-5 \
  --batch_size_per_gpu 1600 \
  --max_samples 8 \
  --grad_accumulation_steps 2 \
  --num_warmup_updates 10 \
  --save_per_updates 100
```

These are tentative starting arguments, **not a tested tuning recipe**. The first run may need parameter, dataset-path or checkpoint adjustments, and could exceed GPU memory. Log peak VRAM and hold validation audio out.

## 5. LoRA: proposed main experiment, not shipped as working integration

- Pick one F5-TTS-compatible LoRA implementation and pin its Git commit.
- Confirm it really trains LoRA weights only (print trainable-parameter count).
- Confirm it can load the desired `F5TTS_v1_Base` pretrained checkpoint.
- Train a **single speaker/1-minute pilot first**.
- Confirm its adapter can be loaded for inference and saved under a unique model condition, e.g. `results/generated/lora_1min/speaker_1/test_001.wav`.
- Only then scale to 1/5/15-minute × four-speaker matrix.
- Record training steps, learning rate, seed, adapter rank, GPU time and peak VRAM.
- If compatible LoRA is not feasible, use official standard fine-tuning as an explicitly labeled alternate experiment.

Do not feed evaluation/test recordings into training. Use validation only for checkpoint selection. Compare all conditions on identical unseen sentences using `scripts/evaluate.py`.
