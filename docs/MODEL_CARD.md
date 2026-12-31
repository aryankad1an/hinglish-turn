# Model card: Hinglish end-of-turn detector

| | |
| --- | --- |
| Task | At a pause in speech, estimate the probability that the speaker has finished their turn |
| Input | Up to 8 s of 16 kHz mono audio ending 200 ms after speech stops; optionally a transcript, or the timing of both speakers so far |
| Output | Probability |
| Languages | Hindi, English and their mix |
| Models | Sound + words: Whisper Tiny and multilingual DistilBERT, 143 million parameters, 146 MB as INT8. Sound + timing: Whisper Base encoder plus a small tree model on 12 timing values |
| Speed | Sound + words: 99 ms median, 124 ms p95, on a free Kaggle CPU, 2 threads. Sound + timing: not measured |

**Results on real Hindi calls** (1,298 pauses, 18 calls, 95% intervals)

| System | F1 | AUC | Turns caught at 5% false cutoffs |
| --- | --- | --- | --- |
| Sound + timing, tuned on Hindi calls | 0.443 | 0.724 [0.686, 0.767] | 22.6% |
| Sound + timing, no Hindi calls used | 0.402 | 0.715 [0.677, 0.758] | 18.7% |
| Smart Turn v3.2 | 0.218 | 0.595 [0.544, 0.644] | 10.4% |
| Namo v1 Hindi | 0.062 | 0.476 [0.441, 0.511] | 2.2% |

**Training data:** 12,006 Hindi (all synthetic) and 12,035 English clips from Smart Turn v3.2, and 12,008 clips cut from 103 real calls in other languages (DataHive), less the clips held out for validation. The tuned rows also learn from Hindi calls and are scored on calls held out of that tuning.

**Labels on calls:** made from timing (who speaks next), not checked by a person. On the clearest 1,123 of 1,648 clips the AUC is 0.773, against 0.735 on all of them.

**Intended use:** deciding when a voice agent should reply, together with a voice activity detector and a silence fallback.

**Not for:** judging a speaker's mood, fluency, health or honesty; languages other than Hindi and English.

**Known weak spots:** after very short turns (under 2 s of speech) it cuts off 41% of pauses at the chosen threshold; after long ones (over 6 s) it catches only 12% of finished turns. Casual calls between people who know each other may differ from calls with a voice agent.
