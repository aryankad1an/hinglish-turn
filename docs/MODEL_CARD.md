# Model card: Hinglish end-of-turn detector

Fill every bracket from `runs/report_calls_equal/results.md` and `model/export_report.json`. Do not publish with brackets left in.

| | |
| --- | --- |
| Task | At a pause in speech, estimate the probability that the speaker has finished their turn |
| Input | Up to 8 s of 16 kHz mono audio ending 200 ms after speech stops; optional transcript |
| Output | Probability; end the turn at or above [threshold] |
| Languages | Hindi, English and their mix |
| Size | 143 million parameters, [MB] MB as INT8 ONNX |
| Speed | [p50] ms median, [p95] ms at p95 on [CPU model], 2 threads |

**Results on real Hindi calls** ([N] clips, [N] calls, 95% intervals)

| System | AUC | Turns caught at 5% false cutoffs |
| --- | --- | --- |
| Smart Turn v3.2 | [ ] | [ ] |
| Namo v1 Hindi | [ ] | [ ] |
| This model | [ ] | [ ] |

**Training data:** [N] Hindi and 12,000 English clips from Smart Turn v3.2, and [N] clips from real calls in other languages (DataHive). [If adapted: plus [N] clips from DataHive calls; the figures above are from calls held out of training.]

**Intended use:** deciding when a voice agent should reply, together with a voice activity detector and a silence fallback.

**Not for:** judging a speaker's mood, fluency, health or honesty; languages other than Hindi and English.

**Known weak spots:** [the weakest rows of the breakdown table in results.md].

**Labels:** made from call timing (who speaks next), not checked by a person. On the clearest [N] clips the AUC is [ ] against [ ] on all clips.
