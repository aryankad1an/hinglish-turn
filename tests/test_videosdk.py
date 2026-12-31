"""Run our detector through the real videosdk-agents base classes.  MODEL_DIR=... python tests/test_videosdk.py"""
import asyncio, io, os, subprocess, sys
import numpy as np, soundfile as sf
sys.path.insert(0, ".")
from videosdk.agents import EOU, ChatContext, ChatRole
from videosdk.agents.utils import TurnState
from integrations.videosdk_turn import HinglishTurnDetector
def say(t, rate):
    x, sr = sf.read(io.BytesIO(subprocess.run(["espeak-ng", "-v", "hi", "--stdout", t], capture_output=True, check=True).stdout), dtype="float32")
    return np.interp(np.arange(0, len(x), sr / rate), np.arange(len(x)), x).astype(np.float32)
d = HinglishTurnDetector(os.environ["MODEL_DIR"], threshold=.5)
assert isinstance(d, EOU) and d.consumes_audio_stream
ctx = ChatContext(); ctx.add_message(role=ChatRole.USER, content="मुझे कल की फ्लाइट बुक करनी है")
assert d.get_eou_probability(ctx) == 0.0                                  # no audio yet
RATE = 48000                                                               # the SDK default: 48 kHz, two channels, 20 ms frames
x = np.concatenate([say("मुझे कल की फ्लाइट बुक करनी है", RATE), np.zeros(int(.6 * RATE), np.float32)])
pcm = np.repeat((x * 32767).astype(np.int16)[:, None], 2, 1).tobytes()
for k in range(0, len(pcm), 960 * 4): d.on_audio_frame(pcm[k:k + 960 * 4])
d.on_speech_end()
p = d.get_eou_probability(ctx)
y = say("मुझे कल की फ्लाइट बुक करनी है", 16000)
q, _ = d.model(np.concatenate([y, np.zeros(9600, np.float32)]), "मुझे कल की फ्लाइट बुक करनी है")
assert abs(p - q) < .15, (p, q)                                            # resampled 48 kHz stereo agrees with native 16 kHz
r = asyncio.run(d.aget_turn_result(ctx))
assert r.state is (TurnState.COMPLETE if p >= .5 else TurnState.INCOMPLETE) and r.eou_probability == p
for _ in range(1500): d.on_audio_frame(b"\0" * 3840)                       # 30 s: memory must stay bounded
assert len(d._pcm) <= 10 * RATE * 4 and len(d._pcm) % 4 == 0
d.reset_turn(); assert d.get_eou_probability(ctx) == 0.0
errs = []; d.on("error", lambda e: errs.append(e)); d.on_audio_frame(pcm); d.model.s = None
assert d.get_eou_probability(ctx) == 0.0 and errs                          # a broken model must not crash the call
print(f"VideoSDK plugin test passed (p={p:.3f}, native 16 kHz {q:.3f})")
