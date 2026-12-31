"""Everything needed to run the detector: numpy and onnxruntime only (plus `tokenizers` for the text input)."""
import json, time, unicodedata, zlib
import numpy as np

SR, N, TAIL, CHUNK = 16000, 8 * 16000, 3200, 512


def session(path, threads=2):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


class Vad:
    """Silero VAD on a stream of 512-sample (32 ms) chunks."""
    def __init__(self, path):
        self.s = session(path, 1); self.reset()

    def reset(self):
        self.state, self.ctx = np.zeros((2, 1, 128), np.float32), np.zeros((1, 64), np.float32)

    def __call__(self, chunk):
        x = np.concatenate([self.ctx, chunk.reshape(1, -1).astype(np.float32)], 1)
        p, self.state = self.s.run(None, {"input": x, "state": self.state, "sr": np.array(SR, np.int64)})
        self.ctx = x[:, -64:]
        return float(p[0, 0])

    def speech_end(self, x):
        """Last sample of speech in a finished recording, or -1."""
        self.reset()
        end, on = -1, False
        for k in range(0, len(x) - CHUNK + 1, CHUNK):
            p = self(x[k: k + CHUNK])
            on = p >= 0.5 or (on and p >= 0.35)
            if on:
                end = k + CHUNK
        return end


def cut_tail(x, end):
    """Same rule as training (train/common.py trim_tail): exactly 200 ms after speech, last 8 s, padded on the left."""
    if end >= 0:
        have = len(x) - end
        if have >= TAIL:
            x = x[: end + TAIL]
        else:
            k = len(x) // 800
            fr = x[: k * 800].reshape(k, 800)
            q = fr[np.argmin((fr ** 2).mean(1))]
            x = np.concatenate([x, np.resize(np.concatenate([q, q[::-1]]), TAIL - have)])
    x = x[-N:]
    return np.pad(x, (N - len(x), 0)).astype(np.float32)


class LogMel:
    """Whisper log-mel for 8 s, matching the training features."""
    def __init__(self, filters):
        self.fb, self.win = np.load(filters), np.hanning(401)[:-1]

    def __call__(self, x):
        x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        x = np.pad(x.astype(np.float64), 200, mode="reflect")
        s = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, 400)[::160][:-1] * self.win, axis=-1)) ** 2
        m = np.log10(np.maximum(self.fb @ s.T, 1e-10))
        return ((np.maximum(m, m.max() - 8) + 4) / 4)[None].astype(np.float32)


def clean_text(t):
    """Streaming speech-to-text gives no reliable punctuation, and a full stop would hand over the answer.
    Whisper also loops on audio cut mid-word; a phrase said three or more times in a row is kept once."""
    t = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in (t or ""))
    w, k = t.split(), 0
    while k < len(w):
        for n in range(1, 9):
            r = 1
            while w[k + r * n: k + (r + 1) * n] == w[k: k + n] and len(w[k: k + n]) == n:
                r += 1
            if r >= 3:
                del w[k + n: k + r * n]
                while w[k + n:] and len(w[k + n:]) < n and w[k: k + len(w[k + n:])] == w[k + n:]:
                    del w[k + n:]                                # a loop cut off part-way by the length limit
                break
        k += 1
    return " ".join(w)


class TurnModel:
    """p, info = model(audio, text): probability that the speaker has finished."""
    def __init__(self, folder, threads=2):
        self.cfg = json.load(open(f"{folder}/config.json"))
        self.s = session(f"{folder}/{self.cfg['file']}", threads)
        self.inputs = [i.name for i in self.s.get_inputs()]
        self.mel, self.vad = LogMel(f"{folder}/mel.npy"), Vad(f"{folder}/silero_vad.onnx")
        self.threshold, self.uses_text = self.cfg["threshold"], "ids" in self.inputs
        self.tok = None
        if self.uses_text and self.cfg["tokenizer"] == "file":
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(f"{folder}/tokenizer.json")

    def encode(self, text):
        ids, mask, w = np.zeros((1, 64), np.int64), np.zeros((1, 64), np.int64), clean_text(text)
        t = (self.tok.encode(w, add_special_tokens=False).ids if self.tok
             else [1000 + zlib.crc32(x.encode()) % 20000 for x in w.split()])
        t = [101] + t[-62:] + [102]
        ids[0, :len(t)], mask[0, :len(t)] = t, 1
        return ids, mask, np.array([float(bool(w))], np.float32)

    def __call__(self, x, text=None, end=None):
        t0 = time.perf_counter()
        x = np.asarray(x, np.float32)[-(N + SR * 2):]                   # 2 s spare so a long silence can be cut away
        end = self.vad.speech_end(x) if end is None else end
        if end < 0:
            return 0.0, {"ms": 0.0, "reason": "no speech"}
        f = {self.cfg["audio_input"]: self.mel(cut_tail(x, end))}
        if self.uses_text:
            f["ids"], f["mask"], f["has_text"] = self.encode(text)
        out = self.s.run(None, {k: f[k] for k in self.inputs})
        p = float(out[0].reshape(-1)[0])
        info = {"gate": float(out[1].reshape(-1)[0])} if len(out) > 1 else {}
        p = p if self.cfg["output"] == "prob" else 1 / (1 + np.exp(-p))
        return float(p), info | {"ms": round((time.perf_counter() - t0) * 1000, 1), "used_text": bool(self.uses_text and clean_text(text))}


class TurnEngine:
    """Streaming logic. feed() takes 512 samples and returns a list of events.

    pause     200 ms of silence: the model's probability and decision
    turn_end  by "model" at the pause, or by "timeout" after 1.5 s of silence
    timer     an ordinary 800 ms silence timer would have ended the turn here (for comparison only)
    resumed   the caller spoke again; says which of the two had already ended the turn
    """
    def __init__(self, model, vad, timer_ms=800, timeout_ms=1500):
        self.m, self.vad, self.timer, self.timeout = model, vad, timer_ms, timeout_ms
        self.text, self.reset = "", self._reset
        self._reset()

    def _reset(self):
        self.buf, self.speaking, self.silence, self.spoken = [], False, 0, 0
        self.paused = self.timed = self.ended = False
        self.pre = []

    def feed(self, chunk):
        p, ev = self.vad(chunk), []
        speech = p >= 0.5 or (self.speaking and p >= 0.35)
        if speech:
            if self.silence and self.spoken and (self.paused or self.timed):
                ev.append({"type": "resumed", "gap_ms": self.silence * 32, "model_had_ended": self.ended == "model", "timer_had_ended": self.timed})
                if self.ended:                                          # that turn is closed: start a new one
                    self.buf, self.spoken, self.text = list(self.pre), 0, ""
            if not self.spoken:
                self.buf = list(self.pre)                               # keep 200 ms before the first word
            self.speaking, self.silence, self.paused, self.timed, self.ended = True, 0, False, False, False
            self.spoken += 1
        elif self.spoken:
            self.silence += 1
        self.pre = (self.pre + [chunk])[-7:]
        if self.spoken:
            self.buf = (self.buf + [chunk])[-(N + SR * 2) // CHUNK:] if len(self.buf) * CHUNK > N + SR * 2 else self.buf + [chunk]
        ms = self.silence * 32
        if self.spoken >= 5 and ms:                                     # ignore blips under 160 ms
            if ms >= 200 and not self.paused:
                self.paused, x = True, np.concatenate(self.buf)
                pr, info = self.m(x, self.text, end=len(x) - self.silence * CHUNK)
                done = pr >= self.m.threshold
                ev.append({"type": "pause", "p": round(pr, 4), "decision": "COMPLETE" if done else "HOLD", "silence_ms": ms, **info})
                if done:
                    self.ended = "model"; ev.append({"type": "turn_end", "by": "model", "silence_ms": ms})
            if ms >= self.timer and not self.timed:
                self.timed = True; ev.append({"type": "timer", "silence_ms": ms})
            if ms >= self.timeout and not self.ended:
                self.ended = "timeout"; ev.append({"type": "turn_end", "by": "timeout", "silence_ms": ms})
        if ms > 200:
            self.speaking = False
        return ev
