"""Shared data loading, features and metrics."""
import glob, unicodedata
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from transformers.audio_utils import mel_filter_bank

SR, N, TAIL = 16000, 8 * 16000, 3200          # TAIL = 200 ms of trailing silence


N_CTX = 12                                      # values per pause, see data/context.py


class Clips(torch.utils.data.Dataset):
    def __init__(self, *folders, with_text=True):
        self.audio, metas = [], []
        for m in [m for f in folders for m in sorted(glob.glob(f"{f}/meta_*.parquet"))]:
            d = pd.read_parquet(m)
            d["part"], d["row"] = len(self.audio), np.arange(len(d))
            metas.append(d)
            self.audio.append(np.load(m.replace("meta_", "audio_").replace(".parquet", ".npy"), mmap_mode="r"))
        self.meta = pd.concat(metas, ignore_index=True)
        assert self.meta.id.is_unique, "two clips share an id"
        self.trim, self.augment, self.offset = True, False, 0
        self.meta["text"] = ""
        t = [t for f in folders for t in sorted(glob.glob(f"{f}/text*.parquet"))] if with_text else []
        self.has_text = bool(t)
        if t:
            t = pd.concat(map(pd.read_parquet, t)).drop_duplicates("id").set_index("id").text
            self.meta["text"] = self.meta.id.map(t).fillna("")
            need = self.meta.language.isin(["hin", "eng"])
            missing = (~self.meta.id[need].isin(t.index)).mean()
            assert missing < 0.01, f"{folders}: {missing:.1%} of Hindi and English clips have no transcript row"

        c = [c for f in folders for c in sorted(glob.glob(f"{f}/ctx*.parquet"))]
        if c:                                   # state of the conversation at the pause; missing for clips that are not from calls
            c = pd.concat(map(pd.read_parquet, c)).drop_duplicates("id").set_index("id")
            self.meta = self.meta.drop(columns=[k for k in c if k in self.meta]).join(c, on="id")
            if "call" in self.meta:
                got = self.meta[self.meta.call.notna()][list(c)].notna().all(axis=1).mean()
                assert got > 0.99, f"{folders}: context for only {got:.1%} of the call clips"

    def ctx(self):
        k = [c for c in self.meta if c.startswith("ctx_")]
        return self.meta[k].values.astype(np.float32) if k else np.full((len(self.meta), N_CTX), np.nan, np.float32)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        m = self.meta.iloc[i]
        x = self.audio[m.part][m.row].astype(np.float32) / 32767
        if self.trim:
            x = trim_tail(x, int(m.speech_end), N - int(m.n))
        if self.augment:
            x = augment(x)
        return torch.from_numpy(x.astype(np.float32)), np.float32(m.endpoint_bool), i + self.offset


def trim_tail(x, end, start):
    """Give every clip exactly 200 ms after speech stops, so silence length carries no label."""
    if end < 0:
        return x
    have = len(x) - end
    if have >= TAIL:
        y = x[: end + TAIL]
    else:                                      # extend with the clip's own quietest 50 ms, not digital zero
        body = x[start:]
        k = len(body) // 800
        fr = body[: k * 800].reshape(k, 800)
        q = fr[np.argmin((fr ** 2).mean(1))]
        y = np.concatenate([x, np.resize(np.concatenate([q, q[::-1]]), TAIL - have)])
    return np.pad(y, (max(0, N - len(y)), 0))[-N:]


def augment(x, rng=np.random):
    if rng.random() < 0.5:                     # noise at 5 to 20 dB SNR
        p = (x ** 2).mean() + 1e-9
        x = x + rng.randn(len(x)) * np.sqrt(p / 10 ** (rng.uniform(5, 20) / 10))
    if rng.random() < 0.3:                     # 8 kHz telephone band
        f = np.fft.rfft(x)
        hz = np.fft.rfftfreq(len(x), 1 / SR)
        f[(hz < 300) | (hz > 3400)] = 0
        x = np.fft.irfft(f, len(x))
    return x * 10 ** (rng.uniform(-6, 6) / 20)


class LogMel(torch.nn.Module):
    """Same output as WhisperFeatureExtractor(chunk_length=8, do_normalize=True), but batched on GPU."""
    def __init__(self):
        super().__init__()
        fb = mel_filter_bank(201, 80, 0.0, 8000.0, SR, norm="slaney", mel_scale="slaney")
        self.register_buffer("fb", torch.tensor(fb.T, dtype=torch.float32), persistent=False)
        self.register_buffer("win", torch.hann_window(400), persistent=False)

    @torch.no_grad()
    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):       # half precision would turn quiet bins into log(0)
            return self.compute(x.float())

    def compute(self, x):
        x = (x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-7)
        s = torch.stft(x, 400, 160, window=self.win, return_complex=True)[..., :-1].abs() ** 2
        m = torch.clamp(self.fb @ s, min=1e-10).log10()
        m = torch.maximum(m, m.amax((1, 2), keepdim=True) - 8)
        return (m + 4) / 4


def threshold_at(y, p, fcr=0.05):
    """Lowest threshold that cuts off at most `fcr` of the HOLD clips."""
    h = np.sort(p[y == 0])[::-1]
    return float(np.nextafter(h[int(np.floor(fcr * len(h)))], np.inf))


def quick_metrics(y, p, thr=0.5):
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=np.float64)
    hat = p >= thr
    return {"n": len(y), "acc": round(accuracy_score(y, hat), 4), "f1": round(f1_score(y, hat), 4),
            "auc": round(roc_auc_score(y, p), 4), "false_cutoff": round(float(hat[y == 0].mean()), 4),
            "catch@5%": round(float((p[y == 1] >= threshold_at(y, p)).mean()), 4)}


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


class HashTokenizer:
    """Stand-in for dry runs without a download: each word becomes a stable id."""
    def __call__(self, texts, max_length=64, **_):
        import zlib
        ids, mask = np.zeros((len(texts), max_length), np.int64), np.zeros((len(texts), max_length), np.int64)
        for i, t in enumerate(texts):
            w = [101] + [1000 + zlib.crc32(x.encode()) % 20000 for x in t.split()][-(max_length - 2):] + [102]
            ids[i, :len(w)], mask[i, :len(w)] = w, 1
        return {"input_ids": ids, "attention_mask": mask}


def get_tokenizer(random_init=False, name="distilbert-base-multilingual-cased"):
    if random_init:
        return HashTokenizer()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name, truncation_side="left")          # keep the end of the sentence


def encode(tok, texts, max_length=64):
    e = tok([clean_text(t) for t in texts], max_length=max_length, truncation=True, padding="max_length", return_tensors="np")
    return e["input_ids"].astype(np.int64), e["attention_mask"].astype(np.int64)
