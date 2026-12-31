# Hinglish end-of-turn detector

When a caller pauses, decides whether they have finished or are still thinking. It uses both the sound and the words, targets Hindi and Hindi-English speech, and runs on a CPU without calling any outside service.

**Status:** the full pipeline is built and tested on synthesised speech. The model has not been trained on real data yet, so there are no accuracy figures here. They will come from `runs/report_calls_equal/results.md`.

## How it works

| Stage | What happens |
| --- | --- |
| Pause | Silero VAD reports 200 ms of silence |
| Audio branch | Last 8 s as a log-mel, Whisper Tiny encoder, attention pooling |
| Text branch | Transcript so far, multilingual DistilBERT |
| Fusion | A learned gate weighs the two; a small classifier gives the probability |
| Fallback | If the model says "still going", the turn ends anyway after 1.5 s of silence |

If the transcript is late or missing, a learned vector takes its place, so the model still works on sound alone.

## What it learns from

- About 24,000 Hindi and English clips from Smart Turn v3.2. All of the Hindi ones are synthetic.
- Real two-channel calls in English, Russian, Vietnamese, Indonesian and Italian, plus one in Arabic, labelled by the same rule as the test calls. Half of every training batch is real conversation. Calls from countries that appear in the Hindi test set are left out.

At run time the probability can also set how long to wait: reply at once when sure, wait longer when unsure.

## Second round of training

Round-one scores on the Hindi calls were seen before round two was designed (a larger audio encoder, conversation context, and tuning on Hindi calls together). Between round-two models, the choice is made on held-out calls in other languages, not on the Hindi scores.

## What makes the test fair

- **Real calls.** The headline test uses 22 unscripted Hindi phone calls with one channel per speaker. Labels come from who speaks next, by a fixed timing rule. Nobody checked them by ear, so the results are repeated on the clearest clips only.
- **No silence shortcut.** Every clip is cut to 200 ms of trailing silence. Otherwise a model can score well by learning how long the silence is.
- **Same clips, same transcripts** for every system, including Smart Turn v3.2 and Namo v1 Hindi.
- **Thresholds** come from separate calls. Intervals resample whole calls.

## Reproduce

Run the notebooks on Kaggle's free tier with **Save & Run All**. Each clones this repo.

| Notebook | Hardware | Needs | Makes |
| --- | --- | --- | --- |
| `01_prepare_data` | CPU | | Hindi and English clips from Smart Turn v3.2 |
| `02_calls_and_baselines` | GPU | | Test clips from real calls, and how published models score on them |
| `03_transcripts` | GPU | 1 | Transcripts for training and standard test clips |
| `03b_real_calls` | GPU | | Real calls in other languages, to learn from |
| `04_train` | GPU | 1, 2, 3, 3b | Audio, text and fused models, with and without real calls, and the version adapted to Hindi calls |
| `05b_context` | CPU | 2, 3b | Timing of the conversation up to each pause |
| `05c_train_round2` | GPU | 1, 2, 3, 3b, 4, 5b | Larger audio encoder, conversation context, and both tuned on Hindi calls |
| `05_evaluate` | CPU | 1, 2, 3, 4 (and 5c) | Exported model, results tables, chart |

Or run the scripts directly; each starts with a usage note.

## Run the demo

```sh
pip install -r requirements.txt
# put the `model` folder from notebook 5 in serve/model
uvicorn serve.app:app --port 8000
```

Or `docker build -f serve/Dockerfile -t hinglish-turn . && docker run -p 8000:8000 hinglish-turn`. Browsers allow the microphone only on `localhost` or https. `/healthz` and `/metrics` are available for monitoring.

## Use it in a VideoSDK agent

```python
from integrations.videosdk_turn import HinglishTurnDetector
pipeline = Pipeline(stt=..., llm=..., tts=..., vad=..., turn_detector=HinglishTurnDetector("serve/model"))
```

The SDK feeds audio frames and the transcript to the detector. Checked against `videosdk-agents` 1.0.30.

## Tests

```sh
python tests/test_trim.py      # silence trimming and thresholds
python tests/test_calls.py     # labelling of two-channel calls
python tests/test_eval.py      # metrics against scikit-learn
python tests/test_precision.py # features under mixed precision
python tests/test_text.py      # transcript cleaning
MODEL_DIR=serve/model python tests/test_server.py     # streaming server
MODEL_DIR=serve/model python tests/test_videosdk.py   # inside the VideoSDK SDK
```

They use `espeak-ng` to make speech.

## Limits

- Tested on Hindi calls. How much English they contain is not documented, so results may not carry over to heavily mixed speech.
- The source training data has no speaker ids, so validation speakers can overlap with training speakers. Results are reported only on separate test sets.
- Timing-based labels are an approximation and were not checked by a person: someone who takes over the floor may have interrupted.
- The live demo uses the browser's speech recognition for text; training used a Whisper model tuned on spoken Hindi (ARTPARK Vaani) for Hindi and Whisper large-v3-turbo for English.

## Data and credits

- [Smart Turn v3.2 data](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train), Pipecat and contributors, CC BY 4.0
- [Hindi Conversations](https://huggingface.co/datasets/datahiveai/hindi-conversations-sample), DataHive, CC BY 4.0, and its [English](https://huggingface.co/datasets/datahiveai/english-conversations-sample), [US English](https://huggingface.co/datasets/datahiveai/en-us-conversations-sample), [Russian](https://huggingface.co/datasets/datahiveai/russian-conversations-sample), [Vietnamese](https://huggingface.co/datasets/datahiveai/vietnamese-conversations-sample), [Indonesian](https://huggingface.co/datasets/datahiveai/indonesian-conversations-sample), [Italian](https://huggingface.co/datasets/datahiveai/italian-conversations-sample) and [Arabic](https://huggingface.co/datasets/datahiveai/arabic-conversations-sample) samples
- [Whisper](https://github.com/openai/whisper), [DistilBERT multilingual](https://huggingface.co/distilbert/distilbert-base-multilingual-cased), [Silero VAD](https://github.com/snakers4/silero-vad)
- Baselines: [Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn), [Namo v1 Hindi](https://huggingface.co/videosdk-live/Namo-Turn-Detector-v1-Hindi)
