# VoiceTwin recording protocol (give this to every speaker)

## The faster recording method: 3 sentences per take

**You no longer need to stop after every sentence.** For training, the recorder shows 3 consecutive sentences at once. Read them all naturally, pausing briefly between sentences, then stop and save **one WAV file** for that group. The matching combined transcript is automatically saved in `data/recording_manifest.csv` and used by `prepare_dataset.py`.

Use **2–3 sentences per take, about 10–25 seconds**. F5-TTS's training loader excludes clips longer than 30 seconds; the recorder will refuse to save those. If a group takes too long, quit the take, rerun with `--sentences-per-clip 2`, and resume at the next unrecorded prompt. **Do not change the text** after recording without also checking the audio.

**Exception:** Record 2 short single-sentence training clips at the start; one will be the 4–12-second *zero-shot reference*. Keep **all 30 test sentences as single clips** so each matches a generated output during evaluation.

## Recording schedule

| Day/session | Intended usable speech | Split | Raw target |
|---|---|---|---|
| S1 | ~6 minutes | Training, 3 sentences per take | 7 min |
| S2 | ~5 minutes | Training, 3 sentences per take | 6 min |
| S3 | ~4 minutes | Training, 3 sentences per take | 5 min |
| S4 | ~3 minutes validation + 30 test sentences | Validation in pairs; test singly | 3.5 min + 30 clips |

Spread sessions over 2–3 days if convenient. Recording targets count microphone time including pauses; check **processed** audio duration before claiming 15 minutes of usable training.

## Setup

- Get explicit permission from the person recording.
- Use the same mic, room, gain, and distance (around 15–20 cm) across sessions.
- Speak naturally with a brief pause between sentences, but record each group **in one take**.
- Check no clipping, background sounds, or missing words.
- Read *exactly* the displayed sentences, in order. If you skip, paraphrase, or add words, retry the entire take.
- The recorder saves mono 24-kHz 16-bit PCM WAV and an exact combined text transcript.
- Never mix test/validation data into training.

## Commands (run from the project folder)

First capture two individual training sentences (for the reference voice):

```bash
python scripts/record.py --speaker speaker_1 --split train --session S1 --max-clips 2 --sentences-per-clip 1
```

Then record 3 training sentences in one take (fewer stops and clicks):

```bash
python scripts/record.py --speaker speaker_1 --split train --session S1 --target-minutes 7 --sentences-per-clip 3
python scripts/record.py --speaker speaker_1 --split train --session S2 --target-minutes 6 --sentences-per-clip 3
python scripts/record.py --speaker speaker_1 --split train --session S3 --target-minutes 5 --sentences-per-clip 3
```

Record two validation sentences per take, and keep test sentences individual:

```bash
python scripts/record.py --speaker speaker_1 --split validation --session S4 --target-minutes 3.5 --sentences-per-clip 2
python scripts/record.py --speaker speaker_1 --split test --session S4 --max-clips 30 --sentences-per-clip 1
```

Replace `speaker_1` with your speaker ID. You can stop/resume without overwriting prior takes. The script skips used prompt IDs, including ones inside saved multi-sentence clips.

## After recording

```bash
python scripts/preprocess.py --speaker speaker_1 --trim-silence
python scripts/prepare_dataset.py --speaker speaker_1
```

Check `data/qc/speaker_1.csv`, listen to flagged takes, and confirm `data/prepared/speaker_1/1min/metadata.csv` has the **full text of each multi-sentence recording**. Verify `reference.json` exists and `test.csv` contains 30 *individual* clips. Short clips can be rerecorded; delete only the erroneous raw WAV, rerun the recorder, then rerun preprocessing and dataset preparation.
