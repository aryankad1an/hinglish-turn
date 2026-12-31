# Hinglish end-of-turn detector

At each pause, decides whether a Hindi-English speaker has finished or is still thinking.

Status: audio-only stage. No model has been trained on real data yet, so there are no results to report.

1. `python data/prepare.py --out data/train` streams [Smart Turn v3.2](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train) (CC BY 4.0) and keeps Hindi plus 12,000 English clips.
2. `python data/prepare.py --repo pipecat-ai/smart-turn-data-v3.2-test --caps '{"hin":1000000,"eng":1000000}' --out data/test`
3. `cd train && python train_audio.py --train ../data/train --test ../data/test --overfit 200 --epochs 30` must reach near-zero loss.
4. `python train_audio.py --train ../data/train --test ../data/test` trains the model and scores Smart Turn v3.2 on the same clips.

5. Real-speech test set: download [DataHive Hindi Conversations](https://huggingface.co/datasets/datahiveai/hindi-conversations-sample) (CC BY 4.0, 22 calls, one channel per speaker), then `python data/cut_calls.py --calls <folder>/preview --out data/calls`. Labels come from who speaks next. Check the 100 exported clips by ear before trusting them.

Results are reported on the clips as published, and again with every clip cut to 200 ms of trailing silence, so silence length cannot give away the label. The source data has no speaker ids, so validation speakers may overlap with training speakers.

Tests: `python tests/test_trim.py`. `tests/make_fake.py` creates synthetic shards in the real schema for a dry run.
