"""Three models with one interface: forward(mel, ids, mask, has_text) -> logit, where a logit above 0 leans COMPLETE.
WithContext adds what the timing of the conversation so far says."""
import torch, torch.nn as nn


def trim_encoder(enc, frames=400):
    """Whisper expects 30 s (1500 positions). Keep the first 400, which cover 8 s."""
    if enc.embed_positions.num_embeddings == frames:
        return enc
    old = enc.embed_positions.weight.data[:frames].clone()
    enc.embed_positions = nn.Embedding(frames, old.shape[1])
    enc.embed_positions.weight.data.copy_(old)
    enc.embed_positions.requires_grad_(False)
    enc.config.max_source_positions = enc.max_source_positions = frames
    return enc


def head(d):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))


class AudioTurn(nn.Module):
    def __init__(self, audio_enc, text_enc=None):
        super().__init__()
        d = audio_enc.config.d_model
        self.audio, self.attn, self.head = trim_encoder(audio_enc), nn.Linear(d, 1), head(d)

    def embed(self, mel):
        h = self.audio(mel).last_hidden_state                   # [B, 400, 384]
        return (torch.softmax(self.attn(h), 1) * h).sum(1)      # [B, 384]

    def forward(self, mel, ids=None, mask=None, has_text=None):
        return self.head(self.embed(mel)).squeeze(-1)


class TextTurn(nn.Module):
    def __init__(self, audio_enc, text_enc, d=384):
        super().__init__()
        self.text, self.proj, self.head = text_enc, nn.Linear(768, d), head(d)

    def embed(self, ids, mask):
        return self.proj(self.text(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])

    def forward(self, mel, ids, mask, has_text=None):
        return self.head(self.embed(ids, mask)).squeeze(-1)


class FusedTurn(nn.Module):
    def __init__(self, audio_enc, text_enc, p_drop_text=0.2):
        super().__init__()
        d = audio_enc.config.d_model
        self.audio, self.attn = trim_encoder(audio_enc), nn.Linear(d, 1)
        self.text, self.proj = text_enc, nn.Linear(768, 384)
        self.widen = nn.Identity() if d == 384 else nn.Linear(384, d)
        self.norm_a, self.norm_t = nn.LayerNorm(d), nn.LayerNorm(d)      # the two vectors arrive on different scales
        self.no_text = nn.Parameter(torch.zeros(d))
        self.gate, self.head, self.p = nn.Linear(2 * d, d), head(d), p_drop_text

    def fuse(self, mel, ids, mask, has_text):
        a = self.norm_a(AudioTurn.embed(self, mel))
        t = self.norm_t(self.widen(TextTurn.embed(self, ids, mask)))
        if self.training:
            has_text = has_text * (torch.rand_like(has_text) > self.p).float()
        t = has_text[:, None] * t + (1 - has_text[:, None]) * self.no_text
        g = torch.sigmoid(self.gate(torch.cat([a, t], -1)))
        return self.head(g * a + (1 - g) * t).squeeze(-1), g.mean(-1)    # g near 1 = the decision leans on audio

    def forward(self, mel, ids, mask, has_text):
        return self.fuse(mel, ids, mask, has_text)[0]


class WithContext(nn.Module):
    """Adds a small correction from the state of the conversation. Clips without it (NaN) fall back to the base model."""
    def __init__(self, base, n=12, p_drop=0.2):
        super().__init__()
        self.base, self.p = base, p_drop
        self.register_buffer("mean", torch.zeros(n)); self.register_buffer("std", torch.ones(n))
        self.net = nn.Sequential(nn.Linear(n, 32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, 1))

    def set_scale(self, x):
        x = x[~torch.isnan(x).any(1)]
        self.mean.copy_(x.mean(0)); self.std.copy_(x.std(0).clamp_min(1e-3))

    def fuse(self, mel, ids, mask, has_text, ctx):
        out, g = self.base.fuse(mel, ids, mask, has_text) if hasattr(self.base, "fuse") else (self.base(mel, ids, mask, has_text), torch.zeros(len(mel), device=mel.device))
        has = (~torch.isnan(ctx).any(1)).float()
        if self.training:
            has = has * (torch.rand_like(has) > self.p).float()
        return out + has * self.net((torch.nan_to_num(ctx) - self.mean) / self.std).squeeze(-1), g

    def forward(self, mel, ids, mask, has_text, ctx):
        return self.fuse(mel, ids, mask, has_text, ctx)[0]


MODES = {"audio": AudioTurn, "text": TextTurn, "fused": FusedTurn}


def build(mode, random_init=False, encoder="openai/whisper-tiny", ctx=False):
    from transformers import WhisperModel, WhisperConfig, DistilBertModel, DistilBertConfig
    from transformers.models.whisper.modeling_whisper import WhisperEncoder
    d, n, h = {"tiny": (384, 4, 6), "base": (512, 6, 8)}[encoder.split("-")[-1]]
    a = t = None
    if mode != "text":
        a = (WhisperEncoder(WhisperConfig(d_model=d, encoder_layers=n, encoder_attention_heads=h, encoder_ffn_dim=4 * d))
             if random_init else WhisperModel.from_pretrained(encoder).encoder)
        a = a.float()
        a.config.apply_spec_augment = False                      # we do our own augmentation on the waveform
    if mode != "audio":
        t = (DistilBertModel(DistilBertConfig(vocab_size=119547, n_layers=2)) if random_init
             else DistilBertModel.from_pretrained("distilbert-base-multilingual-cased")).float()
    m = MODES[mode](a, t)
    return WithContext(m) if ctx else m


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build(ck["args"]["mode"], ck["args"]["random_init"], ck["args"].get("encoder", "openai/whisper-tiny"), ck["args"].get("ctx", False)).to(device)
    m.load_state_dict(ck["model"])
    return m.eval(), ck
