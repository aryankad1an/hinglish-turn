"""Generate the Kaggle notebooks from the tested scripts: python tests/build_notebooks.py"""
import json

W, R = "/kaggle/working", "/kaggle/working/repo"


def nb(name, cells, gpu):
    c = [{"cell_type": k, "id": f"c{i}", "metadata": {}, "source": s.splitlines(True),
          **({} if k == "markdown" else {"execution_count": None, "outputs": []})} for i, (k, s) in enumerate(cells)]
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4" if gpu else "none", "isInternetEnabled": True, "isGpuEnabled": gpu, "language": "python", "sourceType": "notebook"}}
    json.dump({"cells": c, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}, open(f"notebooks/{name}.ipynb", "w"), indent=1, ensure_ascii=False)


def files(*fs):
    mk = f"import os\nfor d in ('data', 'train', 'eval', 'serve', 'tests'):\n    os.makedirs(f'{R}/{{d}}', exist_ok=True)"
    return [("code", mk)] + [("code", f"%%writefile {R}/{f}\n" + open(f).read()) for f in fs]


LINK = """# Kaggle inputs are read-only, so link every prepared file into one writable folder
import glob, os
D = '/tmp/D'
for s in ('train', 'test', 'calls'):
    os.makedirs(f'{D}/{s}', exist_ok=True)
    for f in glob.glob(f'/kaggle/input/**/{s}/*', recursive=True):
        to = f'{D}/{s}/{os.path.basename(f)}'
        if os.path.basename(f).startswith(('meta_', 'audio_', 'text')) and not os.path.exists(to):
            os.symlink(f, to)
    print(s, len(os.listdir(f'{D}/{s}')), 'files')"""

GO = f"""# stop at the first failure instead of carrying on with half a result
import subprocess
def run(cmd):
    print('$', cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd='{R}')
    for line in p.stdout:
        print(line, end='', flush=True)
    assert p.wait() == 0, 'step failed'"""

nb("01_prepare_data", [
    ("markdown", "# 1. Prepare data\nCPU only, internet on. **Save Version > Save & Run All**, so the output can feed the next notebook."),
    ("code", "!pip install -q silero-vad onnxruntime"), *files("data/prepare.py"), ("code", GO),
    ("code", f"""caps = '{{"hin": 1000000, "eng": 1000000}}'
run(f"python data/prepare.py --repo pipecat-ai/smart-turn-data-v3.2-test --caps '{{caps}}' --out {W}/test")
run('python data/prepare.py --out {W}/train')"""),
    ("code", f"""import glob, pandas as pd
for s in ('train', 'test'):
    m = pd.concat(map(pd.read_parquet, glob.glob(f'{W}/{{s}}/meta_*.parquet')))
    print(s, len(m), 'no speech found:', round((m.speech_end < 0).mean(), 4))
    print(m.groupby(['language', 'endpoint_bool', 'synthetic'], dropna=False).size())
!du -sh {W}/train {W}/test"""),
], False)

nb("02_calls_and_transcripts", [
    ("markdown", "# 2. Real calls and transcripts\nGPU T4 x2, internet on. Add the output of notebook 1 as input. Save & Run All."),
    ("code", "!pip install -q silero-vad onnxruntime"), *files("data/cut_calls.py", "data/check.html", "data/transcribe.py", "train/common.py"), ("code", GO), ("code", LINK),
    ("code", f"""import shutil
from huggingface_hub import snapshot_download
calls = snapshot_download('datahiveai/hindi-conversations-sample', repo_type='dataset', allow_patterns='preview/*.mp3')
run(f'python data/cut_calls.py --calls {{calls}}/preview --out {W}/calls')
for f in ('meta_000.parquet', 'audio_000.npy'):
    shutil.copy(f'{W}/calls/{{f}}', f'{{D}}/calls/{{f}}')"""),
    ("markdown", "One process per GPU."),
    ("code", f"""import torch
n = max(1, torch.cuda.device_count())
ps = [subprocess.Popen(f'python data/transcribe.py --shard {{i}}/{{n}} --folders {{D}}/calls {{D}}/test {{D}}/train', shell=True, cwd='{R}') for i in range(n)]
assert [p.wait() for p in ps] == [0] * n, 'transcription failed'"""),
    ("code", f"""import pandas as pd
for s in ('train', 'test', 'calls'):
    os.makedirs(f'{W}/{{s}}', exist_ok=True)
    for f in glob.glob(f'{{D}}/{{s}}/text*'):
        shutil.copy(f, f'{W}/{{s}}/')
    t = pd.concat(map(pd.read_parquet, glob.glob(f'{W}/{{s}}/text*.parquet')))
    m = pd.concat(map(pd.read_parquet, glob.glob(f'{{D}}/{{s}}/meta_*.parquet'))).merge(t, on='id')
    print('\\n', s, len(t), 'empty:', round((t.text == '').mean(), 4))
    print(m.sample(min(8, len(m)), random_state=0)[['language', 'endpoint_bool', 'text']].to_string())"""),
    ("markdown", "Download `check.zip`, unzip it and open `index.html` to label 100 clips by ear."),
    ("code", f"shutil.make_archive('{W}/check', 'zip', '{W}/calls/check')"),
], True)

nb("03_train", [
    ("markdown", "# 3. Train\nGPU T4 x2, internet on. Add the outputs of notebooks 1 and 2 as inputs. Save & Run All."),
    ("code", "!pip install -q silero-vad onnxruntime"),
    *files("train/common.py", "train/model.py", "train/train.py", "train/adapt.py", "tests/test_precision.py"),
    ("code", GO), ("code", LINK),
    ("code", f"""X = os.environ.get('EXTRA', '')            # only used for dry runs
C = f'--train {{D}}/train --tests std={{D}}/test calls={{D}}/calls --out {W}/runs {{X}}'
assert all(glob.glob(f'{{D}}/{{s}}/text*') for s in ('train', 'test', 'calls')), 'add the output of notebook 2'"""),
    ("markdown", "Smoke test: each model must be able to memorise 200 clips."),
    ("code", """if not X:
    run('python tests/test_precision.py')
    for m in ('audio', 'text', 'fused'):
        run(f'python train/train.py --mode {m} --overfit 200 --epochs 30 --lr 1e-4 --train {D}/train --tests std={D}/test --out /tmp/smoke')"""),
    ("code", "run(f'python train/train.py --mode audio {C}')\nrun(f'python train/train.py --mode text {C}')"),
    ("code", f"for s in (0, 1, 2):\n    run(f'python train/train.py --mode fused --seed {{s}} --init {W}/runs/audio_s0.pt {W}/runs/text_s0.pt {{C}}')"),
    ("markdown", "Adapt to real calls, always testing on calls the model has not heard."),
    ("code", f"""run(f"python train/adapt.py --ckpt {W}/runs/fused_s0.pt --train {{D}}/train --calls {{D}}/calls --out {W}/runs {{X.replace('--random_init', '')}}")"""),
], True)

nb("04_evaluate", [
    ("markdown", "# 4. Export and evaluate\nCPU only, internet on. Add the outputs of notebooks 1, 2 and 3 as inputs. Save & Run All.\n\nNo GPU, so it can be repeated freely."),
    ("code", "!pip install -q silero-vad onnxruntime onnx"),
    *files("train/common.py", "train/model.py", "train/train.py", "eval/baselines.py", "eval/evaluate.py", "serve/runtime.py", "serve/export.py"),
    ("code", GO), ("code", LINK),
    ("code", f"""import shutil
src = os.path.dirname(glob.glob('/kaggle/input/**/runs/fused_s0.pt', recursive=True)[0])
shutil.copytree(f'{{src}}/scores', '{W}/runs/scores', dirs_exist_ok=True)
run(f'python serve/export.py --ckpt {{src}}/fused_s0.pt --out {W}/model')"""),
    ("markdown", "Score the published models and our INT8 file on the same clips."),
    ("code", f"""B, ri = os.environ.get('BASE', ''), '--random_init' if 'random_init' in os.environ.get('EXTRA', '') else ''
run(f'python eval/baselines.py --tests calls={{D}}/calls std={{D}}/test --out {W}/runs --onnx fused-int8={W}/model/model_int8.onnx {{ri}} {{B}}')"""),
    ("code", f"""import json
from IPython.display import Image, Markdown, display
lat = json.load(open('{W}/model/export_report.json'))['model_int8.onnx']['p50_ms']
for test, folder, view in (('calls', 'calls', 'equal'), ('std', 'test', 'equal'), ('std', 'test', 'raw')):
    run(f'python eval/evaluate.py --runs {W}/runs --test {{test}} --view {{view}} --folder {{D}}/{{folder}} --latency {{lat}}')
    display(Markdown(open(f'{W}/runs/report_{{test}}_{{view}}/results.md').read()))
display(Image('{W}/runs/report_calls_equal/delay_vs_interruptions.png'))"""),
], False)
