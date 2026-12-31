"""What the conversation so far says about a pause, from the timing of both speakers alone. Only the past is used."""
import numpy as np

NAMES = ["turn_s", "turn_speech_s", "turn_pauses", "last_run_s", "my_pause_med", "my_run_med", "other_last_s", "other_ago_s",
         "my_share_60s", "other_share_60s", "other_reply_med", "my_pause_count"]


def context(a, b, e, start):
    """a, b: speech segments of the speaker and the other person; e: when the speaker stopped; start: when this turn began."""
    a, b = [s for s in a if s[0] < e], [(p, min(q, e)) for p, q in b if p < e]
    a = [(p, min(q, e)) for p, q in a]
    turn = [s for s in a if s[0] >= start - 1e-6]
    gaps, replies = [], []
    for (_, q), (p, _) in zip(a, a[1:]):
        nb = next((s[0] for s in b if s[0] >= q), np.inf)
        if nb > p:
            gaps.append(p - q)                                  # paused and carried on
        else:
            replies.append(nb - q)                              # the other person came in
    share = lambda s: sum(max(0.0, q - max(p, e - 60)) for p, q in s) / min(60.0, max(e, 1.0))
    med = lambda v: float(np.median(v)) if v else 0.0
    v = [e - start, sum(q - p for p, q in turn), len(turn) - 1, a[-1][1] - a[-1][0], med([g for g in gaps if g <= 3]), med([q - p for p, q in a[:-1]]),
         b[-1][1] - b[-1][0] if b else 0.0, e - b[-1][1] if b else 60.0, share(a), share(b), med(replies), len(gaps)]
    return [float(np.log1p(max(0.0, x))) for x in v]
