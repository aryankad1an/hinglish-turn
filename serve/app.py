"""Live demo server. ws://host/ws takes 16 kHz mono int16 audio (any chunk size) and JSON messages {"text": "..."} / {"reset": true}."""
import asyncio, collections, glob, json, os
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
try:
    from .runtime import CHUNK, TurnEngine, TurnModel, Vad
except ImportError:
    from runtime import CHUNK, TurnEngine, TurnModel, Vad

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("MODEL_DIR", f"{HERE}/model")
MAX_CLIENTS = int(os.environ.get("MAX_CLIENTS", 4))
app, model = FastAPI(title="Hinglish end-of-turn detector"), TurnModel(MODEL)
stats, clients = collections.deque(maxlen=1000), set()
lock = asyncio.Lock()


@app.get("/")
def index():
    return FileResponse(f"{HERE}/static/index.html")


@app.get("/healthz")
def health():
    return {"ok": True, "mode": model.cfg["mode"], "uses_text": model.uses_text, "threshold": model.threshold}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    s = list(stats) or [0.0]
    return (f"turn_inference_ms_p50 {np.percentile(s, 50):.1f}\nturn_inference_ms_p95 {np.percentile(s, 95):.1f}\n"
            f"turn_decisions_total {len(stats)}\nturn_clients {len(clients)}\n")


@app.get("/clips")
def clips():
    p = f"{HERE}/static/clips/clips.json"
    return json.load(open(p)) if os.path.exists(p) else []


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    if len(clients) >= MAX_CLIENTS:
        await sock.send_json({"type": "busy"}); await sock.close(); return
    clients.add(sock)
    eng, left = TurnEngine(model, Vad(f"{MODEL}/silero_vad.onnx")), np.zeros(0, np.float32)
    try:
        while True:
            m = await sock.receive()
            if m["type"] == "websocket.disconnect":
                break
            if m.get("text"):
                try:
                    d = json.loads(m["text"])
                except ValueError:
                    continue
                if isinstance(d, dict):
                    if isinstance(d.get("text"), str):
                        eng.text = d["text"][-1000:]
                    if d.get("reset"):
                        eng.reset(); eng.vad.reset(); eng.text, left = "", left[:0]
                continue
            b = m.get("bytes") or b""
            if len(b) > 640000:                                        # 20 s in one message is not live audio
                continue
            left = np.concatenate([left, np.frombuffer(b[: len(b) // 2 * 2], np.int16).astype(np.float32) / 32768])
            while len(left) >= CHUNK:
                c, left = left[:CHUNK], left[CHUNK:]
                async with lock:                                       # one model, shared by all clients
                    ev = await asyncio.to_thread(eng.feed, c)
                for e in ev:
                    if "ms" in e:
                        stats.append(e["ms"])
                    await sock.send_json(e)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        clients.discard(sock)


app.mount("/static", StaticFiles(directory=f"{HERE}/static"), name="static")
