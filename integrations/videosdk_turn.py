"""Drop-in turn detector for the VideoSDK Agents SDK (checked against videosdk-agents 1.0.30).

    from integrations.videosdk_turn import HinglishTurnDetector
    pipeline = Pipeline(stt=..., llm=..., tts=..., vad=..., turn_detector=HinglishTurnDetector("serve/model"))

The SDK passes audio to any detector that sets `consumes_audio_stream`, and the transcript through the chat context,
so the model gets both, runs on the agent's own CPU, and calls no outside service.
"""
import logging, threading
import numpy as np
from videosdk.agents import EOU, ChatContext, ChatMessage, ChatRole
from videosdk.agents import audio_format
from serve.runtime import N, SR, TurnModel

log = logging.getLogger(__name__)


class HinglishTurnDetector(EOU):
    consumes_audio_stream = True

    def __init__(self, model_dir="serve/model", threshold=None, sample_rate=None, channels=None):
        self.model = TurnModel(model_dir)
        super().__init__(threshold=self.model.threshold if threshold is None else threshold)
        self._fmt, self._pcm, self._lock = (sample_rate, channels), bytearray(), threading.Lock()

    def _format(self):
        rate, ch = audio_format.get()
        return int(self._fmt[0] or rate or audio_format.DEFAULT_SAMPLE_RATE), max(1, int(self._fmt[1] or ch or audio_format.DEFAULT_CHANNELS))

    def on_audio_frame(self, frame: bytes) -> None:
        rate, ch = self._format()
        with self._lock:
            self._pcm += frame
            extra = len(self._pcm) - (N // SR + 2) * rate * ch * 2       # keep the last 10 s
            if extra > 0:
                del self._pcm[: extra // (2 * ch) * (2 * ch)]

    def reset_turn(self) -> None:
        with self._lock:
            self._pcm.clear()

    def _audio(self):
        rate, ch = self._format()
        with self._lock:
            b = bytes(self._pcm)
        x = np.frombuffer(b[: len(b) // (2 * ch) * (2 * ch)], np.int16).reshape(-1, ch).mean(1).astype(np.float32) / 32768
        if rate != SR and len(x):
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(rate, SR); x = resample_poly(x, SR // g, rate // g).astype(np.float32)
        return x

    @staticmethod
    def _text(ctx: ChatContext) -> str:
        for m in reversed(ctx.items):
            if isinstance(m, ChatMessage) and m.role == ChatRole.USER:
                c = m.content
                return " ".join(getattr(p, "text", p if isinstance(p, str) else "") for p in c) if isinstance(c, list) else str(c)
        return ""

    def get_eou_probability(self, chat_context: ChatContext) -> float:
        try:
            x = self._audio()
            if len(x) < SR // 5:
                return 0.0
            p, info = self.model(x, self._text(chat_context))
            log.debug("p=%.3f %s", p, info)
            return p
        except Exception as e:                                           # never take the call down with us
            log.error("turn detection failed: %s", e)
            self.emit("error", f"turn detection failed: {e}")
            return 0.0
