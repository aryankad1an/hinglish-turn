import torch, torch.nn as nn


def trim_encoder(enc, frames=400):
    """Whisper expects 30 s (1500 positions). Keep the first 400, which cover 8 s."""
    old = enc.embed_positions.weight.data[:frames].clone()
    enc.embed_positions = nn.Embedding(frames, old.shape[1])
    enc.embed_positions.weight.data.copy_(old)
    enc.embed_positions.requires_grad_(False)
    enc.config.max_source_positions = enc.max_source_positions = frames
    return enc


class AudioTurn(nn.Module):
    def __init__(self, enc, d=384):
        super().__init__()
        self.audio, self.attn = trim_encoder(enc), nn.Linear(d, 1)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def embed(self, mel):
        h = self.audio(mel).last_hidden_state
        return (torch.softmax(self.attn(h), 1) * h).sum(1)

    def forward(self, mel):
        return self.head(self.embed(mel)).squeeze(-1)
