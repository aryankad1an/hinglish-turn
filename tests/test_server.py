"""Stream real-time-shaped audio into the running app and check every event.  MODEL_DIR=... python tests/test_server.py"""
import io, json, os, subprocess, sys
import numpy as np, soundfile as sf
sys.path.insert(0, ".")
from fastapi.testclient import TestClient
import serve.app as A
SR = 16000
def say(t, v="hi"):
    x, sr = sf.read(io.BytesIO(subprocess.run(["espeak-ng", "-v", v, "--stdout", t], capture_output=True, check=True).stdout), dtype="float32")
    x = np.interp(np.arange(0, len(x), sr / SR), np.arange(len(x)), x); k = np.flatnonzero(abs(x) > .01); return x[k[0]:k[-1]]
r = np.random.default_rng(0)
quiet = lambda s: r.normal(0, .001, int(s * SR)).astype(np.float32)
audio = np.concatenate([quiet(.5), say("मुझे कल की फ्लाइट बुक करनी है और"), quiet(1.0), say("मेरा दोस्त भी साथ में जाएगा"), quiet(2.0), say("क्या आप मेरी मदद करेंगे"), quiet(.4), say("जल्दी बताइए"), quiet(2.0)])
def run(c, thr, step=700):
    A.model.threshold = thr; ev = []
    with c.websocket_connect("/ws") as w:
        w.send_text("not json"); w.send_text("[1]"); w.send_text(json.dumps({"text": "मुझे कल की फ्लाइट बुक करनी है और"})); w.send_bytes(b"\x01")
        pcm = (audio.clip(-1, 1) * 32767).astype(np.int16).tobytes()
        for k in range(0, len(pcm), step * 2): w.send_bytes(pcm[k:k + step * 2])
        w.send_bytes(np.zeros(SR // 2, np.int16).tobytes()); w.send_text('{"reset": true}')
        end = say("हाँ"); w.send_bytes((np.concatenate([quiet(.3), say("मेरा काम हो गया है"), quiet(2.5)]) * 32767).astype(np.int16).tobytes())
        while not (ev and ev[-1]["type"] == "turn_end" and sum(e["type"] == "turn_end" for e in ev) == want): ev.append(w.receive_json())
    return ev
with TestClient(A.app) as c:
    assert c.get("/").status_code == 200 and c.get("/healthz").json()["ok"] and c.get("/clips").json() == []
    want = 3; ev = run(c, 1.1)                                   # never satisfied: only the 1.5 s fallback may end a turn
    kinds = [(e["type"], e.get("by")) for e in ev]
    assert all(b != "model" for _, b in kinds) and sum(k == "pause" for k, _ in kinds) == 5, kinds
    res = [e for e in ev if e["type"] == "resumed"]
    assert [bool(e["timer_had_ended"]) for e in res] == [True, True, False], res        # 1.0 s pause fools the timer, 0.4 s does not
    assert 900 <= res[0]["gap_ms"] <= 1150 and not any(e["model_had_ended"] for e in res)
    want = 5; ev = run(c, -1)                                    # always satisfied: every pause ends the turn
    assert all(e["by"] == "model" and 200 <= e["silence_ms"] <= 256 for e in ev if e["type"] == "turn_end")
    ms = [e["ms"] for e in ev if e["type"] == "pause"]
    print("server test passed; compute per decision", ms, "ms;", c.get("/metrics").text.split("\n")[1])
