"""Stream Smart Turn v3.2, keep Hindi + English, save the last 8 s of each clip.

Each source file is downloaded, filtered and deleted, so 41 GB never sits on disk.
Audio is stored untrimmed, plus `speech_end`: the sample where speech stops.
Training can then cut every clip to the same trailing silence.
"""
import argparse, io, json, math, os
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd, pyarrow.compute as pc, pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

SR, N = 16000, 8 * 16000
META = ["id", "language", "endpoint_bool", "midfiller", "endfiller", "synthetic", "dataset"]
_vad = None


def speech_end(x):
    """Last speech sample according to Silero VAD, or -1 if no speech is found."""
    global _vad
    import torch
    from silero_vad import load_silero_vad, get_speech_timestamps
    if _vad is None:
        torch.set_num_threads(1)
        _vad = load_silero_vad(onnx=True)
    ts = get_speech_timestamps(torch.from_numpy(x), _vad, sampling_rate=SR,
                               min_silence_duration_ms=100, speech_pad_ms=0)
    return int(ts[-1]["end"]) if ts else -1


def decode(b):
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        g = math.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def process(i, src, caps, out):
    done = f"{out}/meta_{i:03d}.parquet"
    if os.path.exists(done):
        return i, len(pd.read_parquet(done))
    if src.startswith("hf://"):
        from huggingface_hub import hf_hub_download
        repo, name = src[5:].split("::")
        path = hf_hub_download(repo, name, repo_type="dataset", local_dir=f"/tmp/hf_{i}")
    else:
        path = src
    left, audio, rows = dict(caps), [], []
    f = pq.ParquetFile(path)
    for batch in f.iter_batches(batch_size=256, columns=["audio"] + META):
        batch = batch.filter(pc.is_in(batch["language"], value_set=__import__("pyarrow").array(list(caps))))
        for r in batch.to_pylist():
            if left[r["language"]] <= 0:
                continue
            x = decode(r["audio"]["bytes"])
            if len(x) < SR // 5:
                continue
            left[r["language"]] -= 1
            x = x[-N:]
            pad, end = N - len(x), speech_end(x)
            audio.append((np.pad(x, (pad, 0)).clip(-1, 1) * 32767).astype(np.int16))
            rows.append({k: r[k] for k in META} | {"n": len(x), "speech_end": end + pad if end >= 0 else -1})
    if path != src:
        os.remove(path)
    np.save(f"{out}/audio_{i:03d}.npy", np.stack(audio) if audio else np.zeros((0, N), np.int16))
    pd.DataFrame(rows, columns=META + ["n", "speech_end"]).to_parquet(done)   # written last = finished
    return i, len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="pipecat-ai/smart-turn-data-v3.2-train")
    p.add_argument("--local", nargs="*", help="local parquet files, for tests")
    p.add_argument("--out", required=True)
    p.add_argument("--caps", default='{"hin": 1000000, "eng": 12000}', help="max clips per language")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.local:
        src = a.local
    else:
        from huggingface_hub import HfApi
        src = [f"hf://{a.repo}::{f}" for f in sorted(HfApi().list_repo_files(a.repo, repo_type="dataset"))
               if f.endswith(".parquet")]
    caps = {k: math.ceil(v / len(src)) for k, v in json.loads(a.caps).items()}
    print(f"{len(src)} files, per-file caps {caps}", flush=True)
    total = 0
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = [ex.submit(process, i, s, caps, a.out) for i, s in enumerate(src)]
        for k, j in enumerate(as_completed(jobs), 1):
            total += j.result()[1]
            print(f"{k}/{len(src)} files, {total} clips", flush=True)


if __name__ == "__main__":
    main()
