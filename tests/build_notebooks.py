import json
W = "/kaggle/working"
def nb(cells, gpu):
    c = [{"cell_type": k, "metadata": {}, "source": s.splitlines(True), **({} if k == "markdown" else {"execution_count": None, "outputs": []})} for k, s in cells]
    return {"cells": c, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4" if gpu else "none", "isInternetEnabled": True, "isGpuEnabled": gpu, "language": "python", "sourceType": "notebook"}}, "nbformat": 4, "nbformat_minor": 5}
wf = lambda dst, src: ("code", f"%%writefile {dst}\n" + open(src).read())
json.dump(nb([
 ("markdown", "# 1. Prepare data\nCPU only, internet on. Then use **Save Version > Save & Run All**, so the output can feed notebook 2."),
 ("code", "!pip install -q silero-vad"),
 wf(f"{W}/prepare.py", "data/prepare.py"),
 ("code", f"caps = '{{\"hin\": 1000000, \"eng\": 1000000}}'\n!python {W}/prepare.py --repo pipecat-ai/smart-turn-data-v3.2-test --caps '{{caps}}' --out {W}/test"),
 ("code", f"!python {W}/prepare.py --out {W}/train"),
 ("code", f"import glob, pandas as pd\nfor s in ('train', 'test'):\n    m = pd.concat(map(pd.read_parquet, glob.glob(f'{W}/{{s}}/meta_*.parquet')))\n    print(s, len(m), 'no speech found:', round((m.speech_end < 0).mean(), 4))\n    print(m.groupby(['language', 'endpoint_bool', 'synthetic'], dropna=False).size())\n!du -sh {W}/train {W}/test"),
], False), open("notebooks/01_prepare_data.ipynb", "w"), indent=1)
F = "import glob\nD = glob.glob('/kaggle/input/**/train/meta_000.parquet', recursive=True)[0].split('/train/')[0]\nprint(D)"
json.dump(nb([
 ("markdown", "# 2. Audio-only model\nGPU T4 x2, internet on. Add the output of notebook 1 as input."),
 ("code", F), wf(f"{W}/common.py", "train/common.py"), wf(f"{W}/model.py", "train/model.py"), wf(f"{W}/train_audio.py", "train/train_audio.py"),
 ("markdown", "Smoke test: loss must fall close to zero on 200 clips."),
 ("code", f"!cd {W} && python train_audio.py --train {{D}}/train --test {{D}}/test --out smoke --overfit 200 --epochs 30"),
 ("code", f"!cd {W} && python train_audio.py --train {{D}}/train --test {{D}}/test --out audio --epochs 4"),
], True), open("notebooks/02_train_audio.ipynb", "w"), indent=1)
