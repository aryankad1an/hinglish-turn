"""Export a fused model with random weights, so the server can be tested without downloads: python tests/make_untrained.py OUT"""
import subprocess, sys, tempfile
sys.path.insert(0, "train")
import torch
from model import build
torch.manual_seed(0)
with tempfile.TemporaryDirectory() as d:
    torch.save({"model": build("fused", True).state_dict(), "thr": .5, "args": {"mode": "fused", "random_init": True}}, f"{d}/m.pt")
    subprocess.run([sys.executable, "serve/export.py", "--ckpt", f"{d}/m.pt", "--out", sys.argv[1]], check=True)
