"""The features must be identical inside mixed precision, where most of training happens."""
import sys; sys.path.insert(0, "train")
import numpy as np, torch
from transformers import WhisperFeatureExtractor
from common import LogMel, N
x = np.random.default_rng(0).normal(0, .1, (2, N)).astype(np.float32); x[0, :60000] = 0; x[1] *= 1e-3
ref = WhisperFeatureExtractor(chunk_length=8)(list(x), sampling_rate=16000, return_tensors="np", padding="max_length", max_length=N, truncation=True, do_normalize=True).input_features
m = LogMel()
for amp in (False, True):
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        y = m(torch.from_numpy(x))
    assert y.dtype == torch.float32 and np.abs(y.numpy() - ref).max() < 1e-4, (amp, y.dtype, np.abs(y.float().numpy() - ref).max())
if torch.cuda.is_available():
    with torch.autocast("cuda"):
        assert np.abs(m.cuda()(torch.from_numpy(x).cuda()).cpu().numpy() - ref).max() < 1e-3
print("features match Whisper with and without mixed precision")
